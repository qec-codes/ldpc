// simd/sector_lanes.hpp
//
// The scalar vocabulary of the sector kernels: ScalarLanes<T> has one lane and
// defines what each vector operation must do. The kernels compile against it
// where no vector object serves a call, and the parity tests hold the vector
// objects to it.
//
// - ScalarLanes<T>: the members that the kernels use of V128, V256 and V512
//   (bp/cpu/simd/simd_lanes_*.hpp). blend is `m ? b : a`, negate_where flips
//   the sign bit, nonpos is `x <= 0`, abs clears the sign bit.
// - ScalarLanesFma<float, IsaTag>: the same for the single-shot table of a
//   vector object. Its comment gives the linkage rule.
// - PredicateOps: the predicates of the iterations, as bit masks or, where a
//   vocabulary sets kVectorPredicates, as compare vectors (AVX2:
//   sector_predicates_avx2.hpp).
// - below_word, nonpositive_word, list_positions: sixty-four compares as a
//   word, and the positions of the set bits of a row of words. The scans of
//   the local check, of the checkpoints' screens, of a decision row (set_bytes)
//   and of a tile's lane masks (nonzero_masks) are lists of such words.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_LANES_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_LANES_HPP

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../../bp/cpu/support/decision_parity.hpp"
#if defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_AVX512)
#include "../../bp/cpu/simd/simd_lanes.hpp"
#endif

namespace ldpc {
namespace sector_simd {

template <typename T>
struct ScalarLanes {
    using v = T;
    using mask = std::uint8_t;
    static constexpr int W = 1;
    static constexpr mask kAll = 1U;
    static v load(const T* p) { return *p; }
    static void store(T* p, v x) { *p = x; }
    static v bcast(T x) { return x; }
    static v zero() { return T(0); }
    static v sub(v a, v b, T) { return a - b; }
    static v adddelta(v a, v g, v o, T) { return a + (g - o); }
    static v add(v a, v b) { return a + b; }
    static v abs(v a) { return std::fabs(a); }
    static v vmin(v a, v b) { return (a < b) ? a : b; }
    static v vmax(v a, v b) { return (a < b) ? b : a; }
    static mask eq(v a, v b) { return a == b ? 1U : 0U; }
    static mask nonpos(v a) { return a <= T(0) ? 1U : 0U; }
    static mask lt(v a, v b) { return a < b ? 1U : 0U; }
    static mask le(v a, v b) { return a <= b ? 1U : 0U; }
    static v blend(mask m, v a, v b) { return m ? b : a; }
    static v negate_where(mask m, v a) { return m ? -a : a; }
    static v scale(v a, std::int32_t, double f) { return a * static_cast<T>(f); }
};

// ScalarLanesFma<float, IsaTag>: the same W = 1 definition, member for
// member, for the width-1 float table a flagged ISA object carries beside its
// vector table (sector_simd_avx2.cpp, _avx512.cpp, _neon.cpp). Compiled under
// that object's flags, the phi polynomial's fused multiply-adds and its
// nearest-integer step become single instructions instead of the baseline
// object's libm fmaf / nearbyintf calls; each is still one IEEE rounding, so
// the table is byte-identical to the ScalarLanes<float> body (the decoder
// probe holds them).
//
// Why a distinct type. ScalarLanes<float> has external linkage: a flagged TU
// that instantiated its members would emit ISA-shaped weak COMDAT copies
// under the baseline object's mangled names, which the linker may keep for
// the baseline call graph (the hazard isa_neutral_std.hpp describes and
// tools/lint/run_isa_comdat_gate.sh rejects). IsaTag is a type declared in
// the flagged TU's anonymous namespace, so every instantiation of this
// template has internal linkage. For the same reason the
// members call GNU builtins (the flagged objects are
// built by GNU-style frontends only).
#if defined(__GNUC__)
template <typename T, typename IsaTag>
struct ScalarLanesFma {
    static_assert(std::is_same_v<T, float>, "the width-1 FMA table is a float table");
    using v = T;
    using mask = std::uint8_t;
    static constexpr int W = 1;
    static constexpr mask kAll = 1U;
    static v load(const T* p) { return *p; }
    static void store(T* p, v x) { *p = x; }
    static v bcast(T x) { return x; }
    static v zero() { return T(0); }
    static v sub(v a, v b, T) { return a - b; }
    static v adddelta(v a, v g, v o, T) { return a + (g - o); }
    static v add(v a, v b) { return a + b; }
    static v abs(v a) { return __builtin_fabsf(a); }
    static v vmin(v a, v b) { return (a < b) ? a : b; }
    static v vmax(v a, v b) { return (a < b) ? b : a; }
    static mask eq(v a, v b) { return a == b ? 1U : 0U; }
    static mask nonpos(v a) { return a <= T(0) ? 1U : 0U; }
    static mask lt(v a, v b) { return a < b ? 1U : 0U; }
    static mask le(v a, v b) { return a <= b ? 1U : 0U; }
    static v blend(mask m, v a, v b) { return m ? b : a; }
    static v negate_where(mask m, v a) { return m ? -a : a; }
    static v scale(v a, std::int32_t, double f) { return a * static_cast<T>(f); }
};
#endif  // __GNUC__

// Keep comparisons as native lane predicates where the shared BP vocabulary
// requests them (NEON, the AVX2 int32 form of the integer local state) or
// where this header supplies them (the AVX2 float and double forms below).
// Integer masks remain the representation elsewhere.
// No edge-wise movemask/expand round trip is needed for
// a comparison followed by a blend.
template <typename L, typename = void>
struct PredicateOps {
    using p = typename L::mask;
    using v = typename L::v;
    static p unpack(typename L::mask m) { return m; }
    static typename L::mask pack(p m) { return m; }
    static p nonpos(v x) { return L::nonpos(x); }
    static p equal(v a, v b) { return L::eq(a, b); }
    static p parity(p a, p b) { return static_cast<p>(a ^ b); }
    static p either(p a, p b) { return static_cast<p>(a | b); }
    static v blend(p m, v a, v b) { return L::blend(m, a, b); }
    static v negate(p m, v a) { return L::negate_where(m, a); }
};

template <typename L>
struct PredicateOps<L, std::enable_if_t<L::kVectorPredicates>> {
    using p = typename L::pred;
    using v = typename L::v;
    static p unpack(typename L::mask m) { return L::bits_to_pred(m); }
    static typename L::mask pack(p m) { return L::pred_bits(m); }
    static p nonpos(v x) { return L::nonpos_p(x); }
    static p equal(v a, v b) { return L::eq_p(a, b); }
    static p parity(p a, p b) { return L::pred_xor(a, b); }
    static p either(p a, p b) { return L::pred_or(a, b); }
    static v blend(p m, v a, v b) { return L::blend_p(m, a, b); }
    static v negate(p m, v a) { return L::negate_where_p(m, a); }
};

namespace {

// The scans over the rows of one shot and over the lane masks of a tile: sixty-four compares as the bits of a word
// (below_word, nonpositive_word), and the list of the positions whose bit is set. They are exact, so every object lists
// the same positions. Internal linkage: each ISA object owns its form.

#if defined(LDPC_SIMD_ISA_NEON)
// One bit per byte of four compare registers, in byte order.
inline std::uint64_t byte_mask64(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) noexcept {
    const uint8x16_t weight = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
    const uint8x16_t low = vpaddq_u8(vandq_u8(a, weight), vandq_u8(b, weight));
    const uint8x16_t high = vpaddq_u8(vandq_u8(c, weight), vandq_u8(d, weight));
    const uint8x16_t all = vpaddq_u8(low, high);
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(all, all)), 0);
}
#endif

// Bit i set where a[i] < b[i], over n <= 64 codes. Without load masks, thirty-two and more positions are the first and the
// last thirty-two, whose answers agree where they overlap.
template <typename Q>
LDPC_ALWAYS_INLINE std::uint64_t below_word(const Q* a, const Q* b, int n) noexcept {
#if defined(LDPC_SIMD_ISA_AVX512)
    const std::uint64_t take = n >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1U;
    if constexpr (sizeof(Q) == 1) {
        return _mm512_mask_cmplt_epi8_mask(take, _mm512_maskz_loadu_epi8(take, a), _mm512_maskz_loadu_epi8(take, b));
    } else {
        const auto half = [&](int at) noexcept -> __mmask32 {
            const auto k = static_cast<__mmask32>(take >> at);
            return _mm512_mask_cmplt_epi16_mask(k, _mm512_maskz_loadu_epi16(k, a + at), _mm512_maskz_loadu_epi16(k, b + at));
        };
        return _mm512_kunpackd(half(32), half(0));
    }
#else
#if defined(LDPC_SIMD_ISA_AVX2)
    if (n >= 32) {
        const auto below = [&](int at) noexcept {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + at));
            const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + at));
            return sizeof(Q) == 2 ? _mm256_cmpgt_epi16(y, x) : _mm256_cmpgt_epi8(y, x);
        };
        const auto half = [&](int at) noexcept {
            if constexpr (sizeof(Q) == 1) return static_cast<std::uint32_t>(_mm256_movemask_epi8(below(at)));
            else  // the pack interleaves the 128-bit lanes; the permute restores the order
                return static_cast<std::uint32_t>(_mm256_movemask_epi8(
                    _mm256_permute4x64_epi64(_mm256_packs_epi16(below(at), below(at + 16)), 0xD8)));
        };
        return half(0) | static_cast<std::uint64_t>(half(n - 32)) << (n - 32);
    }
#elif defined(LDPC_SIMD_ISA_NEON)
    if (n >= 32) {
        const auto below = [&](int at) noexcept {
            if constexpr (sizeof(Q) == 1) return vcltq_s8(vld1q_s8(a + at), vld1q_s8(b + at));
            else return vuzp1q_u8(vreinterpretq_u8_u16(vcltq_s16(vld1q_s16(a + at), vld1q_s16(b + at))),
                                  vreinterpretq_u8_u16(vcltq_s16(vld1q_s16(a + at + 8), vld1q_s16(b + at + 8))));
        };
        const std::uint64_t halves = byte_mask64(below(0), below(16), below(n - 32), below(n - 16));
        return n == 64 ? halves : (halves & 0xFFFFFFFFU) | (halves >> 32) << (n - 32);
    }
#endif
    std::uint8_t one[64] = {};
    for (int i = 0; i < n; ++i) one[i] = a[i] < b[i];
    std::uint64_t word = 0, eight;
    for (int i = 0; i < n; i += 8) {  // the product gathers the low bits of eight bytes in its top byte
        std::memcpy(&eight, one + i, 8);
        word |= (eight * 0x0102040810204080ULL >> 56) << i;
    }
    return word;
#endif
}

// Sixty-four times one code, a row for below_word.
template <typename Q, int kCode>
struct CodeRow {
    alignas(64) Q at[64];
    constexpr CodeRow() noexcept : at{} { for (Q& x : at) x = kCode; }
};
template <typename Q, int kCode>
inline constexpr CodeRow<Q, kCode> kCodeRow{};

// Bit i set where p[i] <= 0, over n <= 64 posteriors.
template <typename P>
LDPC_ALWAYS_INLINE std::uint64_t nonpositive_word(const P* p, int n) noexcept {
#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
    if constexpr (std::is_same_v<P, std::int16_t>) return below_word(p, kCodeRow<P, 1>.at, n);
#endif
    std::uint64_t word = 0;
    int i = 0;
    for (; n - i >= 16; i += 16) word |= static_cast<std::uint64_t>(bp_detail::nonpositive_mask16(p + i)) << i;
    for (; i < n; ++i) word |= static_cast<std::uint64_t>(bp_detail::decides_one<bp_detail::DecisionRule::Strict>(p[i])) << i;
    return word;
}

// The positions i < n whose bit is set, in ascending order, to `out` (capacity n); returns their count. `word_at(at, m)`
// gives the bits of the positions at + [0, m), m <= 64. The words that hold a bit are found first, and four positions are
// written at a time, so that hardly a branch depends on where the bits are.
template <typename WordAt>
LDPC_ALWAYS_INLINE int list_positions(int n, int* out, const WordAt& word_at) noexcept {
    constexpr std::uint64_t kLast = std::uint64_t{1} << 63;  // keeps an empty word from counting past its bits
    const int whole = n / 64, rest = n % 64;
    int count = 0;
    for (int first = 0; first < whole; first += 64) {
        std::uint64_t live[64], some = 0;
        const int words = std::min(64, whole - first);
        for (int i = 0; i < words; ++i) {
            live[i] = word_at(64 * (first + i), 64);
            some |= static_cast<std::uint64_t>(live[i] != 0U) << i;
        }
        for (; some; some &= some - 1U) {
            const int i = std::countr_zero(some), base = 64 * (first + i);
            std::uint64_t bits = live[i];
            const int end = count + std::popcount(bits);
            do {
                for (int k = 0; k < 4; ++k, bits &= bits - 1U) out[count + k] = base + std::countr_zero(bits | kLast);
                count += 4;
            } while (bits);
            count = end;
        }
    }
    // The last positions, in a word with those before them where there are any.
    if (rest)
        for (std::uint64_t bits = whole ? word_at(n - 64, 64) >> (64 - rest) : word_at(0, n); bits; bits &= bits - 1U)
            out[count++] = 64 * whole + std::countr_zero(bits);
    return count;
}

// The nonzero bytes of a row of zeros and ones, listed.
inline int set_bytes(const std::uint8_t* f, int n, int* out) noexcept {
    return list_positions(n, out, [&](int at, int m) noexcept {
        return below_word(kCodeRow<std::int8_t, 0>.at, reinterpret_cast<const std::int8_t*>(f + at), m);
    });
}

// The nonzero lane masks, listed: a mask with the top lane is a negative code.
inline int nonzero_masks(const std::uint16_t* mask, int n, int* out) noexcept {
    const std::int16_t* const zero = kCodeRow<std::int16_t, 0>.at;
    return list_positions(n, out, [&](int at, int m) noexcept {
        const auto* const code = reinterpret_cast<const std::int16_t*>(mask + at);
        return below_word(zero, code, m) | below_word(code, zero, m);
    });
}

}  // namespace

}  // namespace sector_simd
}  // namespace ldpc

#if defined(LDPC_SIMD_ISA_AVX2)
#include "sector_predicates_avx2.hpp"
#endif

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_LANES_HPP
