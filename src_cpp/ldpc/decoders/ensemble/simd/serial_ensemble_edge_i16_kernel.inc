// serial_ensemble_edge_i16_kernel.inc
//
// The body of the three kernels of serial_ensemble_edge_i16.hpp, which states
// what they must do. Each unit (_avx512.cpp, _avx2.cpp, _neon.cpp) chooses the
// vector width of i16_lane_vector.hpp and includes this file once. What differs
// between them is the five helpers above the body: the gather of the columns,
// the load and store of a partial block, the stores of the posterior and the
// search for the two minima.
//
// Why it equals ScalarHorizontalMember<int16_t>::run_row (bp_fixed_point.hpp
// has the scalar steps): every step is one saturating 16-bit operation, without
// widening.
//
// - message = max(subs(posterior, c2b), -32767), so abs() never meets -32768.
// - The two minima are a min/max fold from the seed 32767, and an empty lane
//   carries +32767, which changes neither minimum nor the parity. The order of
//   the edges does not matter.
// - The parity is the XOR of the lanes with `message <= 0` (`1 > message`).
// - The second pass takes on_min1 where |message| == min1. A tie has min2 ==
//   min1, so this is the scalar's rule by edge. It negates by (m ^ s) - s,
//   exact on [0, 32767], and clamps symmetrically.
// - The posterior is i16v_adddelta: one saturation of the exact posterior + new
//   - old, widened only for a register whose new - old overflows a word.
//
// A row names each column once, so the second pass uses the posteriors that the
// first one gathered, and the stores need no conflict check.

#include "serial_ensemble_edge_i16.hpp"

#include "../../bp/cpu/simd/i16_lane_vector.hpp"

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr int kLanes = kI16CrossShotWidth;
#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
constexpr int kRowCopyFloor = INT_MAX;
#else

// From this many edges on, the row's posteriors are loaded one by
// one into the row cache, which is faster there. A shorter row is
// gathered, because a vector load right after scalar stores has
// to wait for them. NEON has no gather and needs no floor.
constexpr int kRowCopyFloor = 40;
#endif

// The lanes [0, count) of a block, count < kLanes.
inline I16Mask tail_lanes(int count) noexcept {
    return i16m_lane((std::uint32_t{1} << count) - 1U);
}

#if defined(LDPC_ENSEMBLE_I16_AVX512_W32)

// GCC's unoptimised gathers are macros passing the mask (all ones for the
// unmasked form) as a signed short; the conversion is the intrinsic's.
#if defined(__GNUC__) && !defined(__clang__)
#define LDPC_EDGE_I16_MASK_BEGIN \
    _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wsign-conversion\"")
#define LDPC_EDGE_I16_MASK_END _Pragma("GCC diagnostic pop")
#else
#define LDPC_EDGE_I16_MASK_BEGIN
#define LDPC_EDGE_I16_MASK_END
#endif

// The even words of two dword vectors: each gathered dword's low half is the
// posterior word (the gathers read at byte offset 2 * column).
inline __m512i even_words(__m512i lo, __m512i hi) noexcept {
    const __m512i even = _mm512_set_epi16(
        62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    return _mm512_permutex2var_epi16(lo, even, hi);
}

inline __m512i gather_words(const std::int16_t* posterior, const int* columns) noexcept {
    LDPC_EDGE_I16_MASK_BEGIN
    const __m512i lo = _mm512_i32gather_epi32(
        _mm512_loadu_si512(columns), posterior, 2);
    const __m512i hi = _mm512_i32gather_epi32(
        _mm512_loadu_si512(columns + 16), posterior, 2);
    LDPC_EDGE_I16_MASK_END
    return even_words(lo, hi);
}

// Lanes past `count` read zero.
inline __m512i gather_words(const std::int16_t* posterior, const int* columns,
                            int count) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __mmask16 low = count >= 16 ? static_cast<__mmask16>(0xFFFFU)
                                      : static_cast<__mmask16>((1U << count) - 1U);
    const __mmask16 high = count > 16 ? static_cast<__mmask16>((1U << (count - 16)) - 1U)
                                      : static_cast<__mmask16>(0U);
    LDPC_EDGE_I16_MASK_BEGIN
    const __m512i lo = _mm512_mask_i32gather_epi32(
        zero, low, _mm512_maskz_loadu_epi32(low, columns), posterior, 2);
    const __m512i hi = high == 0 ? zero
        : _mm512_mask_i32gather_epi32(
              zero, high, _mm512_maskz_loadu_epi32(high, columns + 16), posterior, 2);
    LDPC_EDGE_I16_MASK_END
    return even_words(lo, hi);
}

inline __m512i load_words(const std::int16_t* words) noexcept {
    return _mm512_loadu_si512(words);
}
inline __m512i load_words(const std::int16_t* words, int count) noexcept {
    return _mm512_maskz_loadu_epi16((std::uint32_t{1} << count) - 1U, words);
}
inline void store_words(std::int16_t* words, __m512i value) noexcept {
    _mm512_storeu_si512(words, value);
}
inline void store_words(std::int16_t* words, __m512i value, int count) noexcept {
    _mm512_mask_storeu_epi16(words, (std::uint32_t{1} << count) - 1U, value);
}

// -value where `negate` is set.
inline __m512i negate_where(__mmask32 negate, __m512i value) noexcept {
    return _mm512_mask_sub_epi16(value, negate, _mm512_setzero_si512(), value);
}

// The two-minima merge, M1 = min(a1, b1), M2 = min(max(a1, b1), min(a2, b2)):
// the two smallest with multiplicity, commutative and associative on
// integers, as a butterfly (lane i with i^16, i^8, i^4, i^2, i^1).
inline void merge_two_minima(__m512i m1v, __m512i m2v, int& m1, int& m2) noexcept {
    const auto step = [&](__m512i b1, __m512i b2) noexcept {
        const __m512i n2 = _mm512_min_epi16(_mm512_max_epi16(m1v, b1), _mm512_min_epi16(m2v, b2));
        m1v = _mm512_min_epi16(m1v, b1);
        m2v = n2;
    };
    step(_mm512_shuffle_i64x2(m1v, m1v, 0x4E), _mm512_shuffle_i64x2(m2v, m2v, 0x4E));
    step(_mm512_shuffle_i64x2(m1v, m1v, 0xB1), _mm512_shuffle_i64x2(m2v, m2v, 0xB1));
    step(_mm512_shuffle_epi32(m1v, _MM_PERM_BADC), _mm512_shuffle_epi32(m2v, _MM_PERM_BADC));
    step(_mm512_shuffle_epi32(m1v, _MM_PERM_CDAB), _mm512_shuffle_epi32(m2v, _MM_PERM_CDAB));
    step(_mm512_rol_epi32(m1v, 16), _mm512_rol_epi32(m2v, 16));
    m1 = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm512_castsi512_si128(m1v)));
    m2 = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm512_castsi512_si128(m2v)));
}

#elif defined(LDPC_ENSEMBLE_I16_NEON_W8)

// NEON has no gather: one lane load per column, no read past the array. A
// vector load of a row staged by scalar stores would wait for them, so the
// partial forms join words in registers too.
inline int16x8_t gather_words(const std::int16_t* posterior, const int* columns) noexcept {
    const auto half = [posterior](const int* c) noexcept {
        int16x4_t x = vld1_dup_s16(posterior + c[0]);
        x = vld1_lane_s16(posterior + c[1], x, 1);
        x = vld1_lane_s16(posterior + c[2], x, 2);
        return vld1_lane_s16(posterior + c[3], x, 3);
    };
    return vcombine_s16(half(columns), half(columns + 4));
}

// The lanes [first, kLanes) moved down to lane 0; the lanes above them read zero.
inline int16x8_t lanes_from(int16x8_t value, int first) noexcept {
    const uint8x16_t bytes = vcombine_u8(vcreate_u8(0x0706050403020100ULL), vcreate_u8(0x0F0E0D0C0B0A0908ULL));
    return vreinterpretq_s16_u8(vqtbl1q_u8(vreinterpretq_u8_s16(value),
                                           vaddq_u8(bytes, vdupq_n_u8(static_cast<std::uint8_t>(2 * first)))));
}

// The row's last `count` words, 0 < count < kLanes: a row holds at least one
// whole register, so the eight columns that end with them are its own.
inline int16x8_t gather_words(const std::int16_t* posterior, const int* columns, int count) noexcept {
    return lanes_from(gather_words(posterior, columns + count - kLanes), kLanes - count);
}

inline int16x8_t load_words(const std::int16_t* words) noexcept { return vld1q_s16(words); }
inline int16x8_t load_words(const std::int16_t* words, int count) noexcept {
    const auto word = [words](int at) noexcept {
        return std::uint64_t{static_cast<std::uint16_t>(words[at])} << (16 * at);
    };
    std::uint64_t low = 0, high = 0;
    if (count >= 4) {
        std::memcpy(&low, words, sizeof(low));
        std::memcpy(&high, words + count - 4, sizeof(high));
        high = high >> 16 >> (16 * (kLanes - 1 - count));
    } else {
        low = word(0) | word(count / 2) | word(count - 1);
    }
    return vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(low), vcreate_u64(high)));
}
inline void store_words(std::int16_t* words, int16x8_t value) noexcept { vst1q_s16(words, value); }
inline void store_words(std::int16_t* words, int16x8_t value, int count) noexcept {
    if (count & 4) {
        vst1_s16(words, vget_low_s16(value));
        words += 4;
        value = vextq_s16(value, value, 4);
    }
    if (count & 2) {
        vst1_lane_s16(words, vget_low_s16(value), 0);
        vst1_lane_s16(words + 1, vget_low_s16(value), 1);
        words += 2;
        value = vextq_s16(value, value, 2);
    }
    if (count & 1) vst1q_lane_s16(words, value, 0);
}

inline int16x8_t negate_where(uint16x8_t negate, int16x8_t value) noexcept {
    return vbslq_s16(negate, vnegq_s16(value), value);
}

// The merge of the AVX-512 object over eight lanes (i^4, i^2, i^1).
inline void merge_two_minima(int16x8_t m1v, int16x8_t m2v, int& m1, int& m2) noexcept {
    const auto step = [&](int16x8_t b1, int16x8_t b2) noexcept {
        const int16x8_t n2 = vminq_s16(vmaxq_s16(m1v, b1), vminq_s16(m2v, b2));
        m1v = vminq_s16(m1v, b1);
        m2v = n2;
    };
    const auto pairs = [](int16x8_t v) noexcept {
        return vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v)));
    };
    step(vextq_s16(m1v, m1v, 4), vextq_s16(m2v, m2v, 4));
    step(pairs(m1v), pairs(m2v));
    step(vrev32q_s16(m1v), vrev32q_s16(m2v));
    m1 = vgetq_lane_s16(m1v, 0);
    m2 = vgetq_lane_s16(m2v, 0);
}

#else  // AVX2, sixteen words

// Each gathered dword's low word to the low half of its 128-bit lane, then
// the two vectors' halves into lane order.
inline __m256i low_words(__m256i lo, __m256i hi) noexcept {
    const __m256i pick = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    return _mm256_permute4x64_epi64(
        _mm256_unpacklo_epi64(_mm256_shuffle_epi8(lo, pick), _mm256_shuffle_epi8(hi, pick)),
        0xD8);
}

inline __m256i dword_lanes(int count) noexcept {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(count),
                              _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

inline __m256i gather_words(const std::int16_t* posterior, const int* columns) noexcept {
    const int* const base = reinterpret_cast<const int*>(posterior);
    return low_words(
        _mm256_i32gather_epi32(base, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns)), 2),
        _mm256_i32gather_epi32(base, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(columns + 8)), 2));
}

// Lanes past `count` read zero.
inline __m256i gather_words(const std::int16_t* posterior, const int* columns,
                            int count) noexcept {
    const int* const base = reinterpret_cast<const int*>(posterior);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i low = dword_lanes(count);
    const __m256i lo = _mm256_mask_i32gather_epi32(
        zero, base, _mm256_maskload_epi32(columns, low), low, 2);
    __m256i hi = zero;
    if (count > 8) {
        const __m256i high = dword_lanes(count - 8);
        hi = _mm256_mask_i32gather_epi32(
            zero, base, _mm256_maskload_epi32(columns + 8, high), high, 2);
    }
    return low_words(lo, hi);
}

inline __m256i load_words(const std::int16_t* words) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words));
}
// AVX2 has no masked word load or store: a partial block goes through a small
// buffer, so neither reads nor writes a word past the row.
inline __m256i load_words(const std::int16_t* words, int count) noexcept {
    alignas(32) std::int16_t staged[kLanes] = {};
    std::memcpy(staged, words, static_cast<std::size_t>(count) * sizeof(std::int16_t));
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(staged));
}
inline void store_words(std::int16_t* words, __m256i value) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(words), value);
}
inline void store_words(std::int16_t* words, __m256i value, int count) noexcept {
    alignas(32) std::int16_t staged[kLanes];
    _mm256_store_si256(reinterpret_cast<__m256i*>(staged), value);
    std::memcpy(words, staged, static_cast<std::size_t>(count) * sizeof(std::int16_t));
}

inline __m256i negate_where(__m256i negate, __m256i value) noexcept {
    return _mm256_sub_epi16(_mm256_xor_si256(value, negate), negate);
}

// The merge of the AVX-512 object over sixteen lanes (i^8, i^4, i^2, i^1).
inline void merge_two_minima(__m256i m1v, __m256i m2v, int& m1, int& m2) noexcept {
    const auto step = [&](__m256i b1, __m256i b2) noexcept {
        const __m256i n2 = _mm256_min_epi16(_mm256_max_epi16(m1v, b1), _mm256_min_epi16(m2v, b2));
        m1v = _mm256_min_epi16(m1v, b1);
        m2v = n2;
    };
    const auto words = [](__m256i v) noexcept {
        return _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(v, 0xB1), 0xB1);
    };
    step(_mm256_permute2x128_si256(m1v, m1v, 0x01), _mm256_permute2x128_si256(m2v, m2v, 0x01));
    step(_mm256_shuffle_epi32(m1v, 0x4E), _mm256_shuffle_epi32(m2v, 0x4E));
    step(_mm256_shuffle_epi32(m1v, 0xB1), _mm256_shuffle_epi32(m2v, 0xB1));
    step(words(m1v), words(m2v));
    m1 = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(m1v)));
    m2 = static_cast<std::int16_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(m2v)));
}

#endif

// One block's staged posterior stores; `count` lanes are the row's.
inline void store_posterior(std::int16_t* posterior, const int* columns,
                            I16Vector value, int count) noexcept {
    alignas(64) std::int16_t staged[kLanes];
    store_words(staged, value);
    for (int lane = 0; lane < count; ++lane)
        posterior[static_cast<std::size_t>(columns[lane])] = staged[lane];
}

// message_offset_and_normalization<int16_t> on a magnitude in [0, 32767].
inline int transform(int magnitude, const EdgeRowI16& row) noexcept {
    if (row.default_transform) return magnitude;
    int value = magnitude;
    if (row.offset > 0) {
        value -= row.offset;
        if (value < 0) value = 0;
    }
    if (row.normalization_q15 != 0) value = (value * row.normalization_q15 + 0x4000) >> 15;
    return value;
}

// `Initial` is the member's first round (EdgeRowI16::initial): every old
// message is taken as 0 without loading `c2b`. Whole blocks first, then the
// row's one partial block.
template <bool Initial>
void edge_row_words(const EdgeRowI16& row) noexcept {
    const I16Vector ceiling = i16v_set1(32767);
    const I16Vector floor = i16v_set1(-32767);
    const I16Vector zero = i16v_zero();
    const I16Vector one = i16v_set1(1);
    const int whole = row.degree - row.degree % kLanes;
    const int tail = row.degree - whole;

    // ---- pass one: the two minima and the row parity --------------------
    I16Vector m1v = ceiling;
    I16Vector m2v = ceiling;
    I16Mask nonpositive = i16m_none();
    const auto fold = [&](I16Vector message) noexcept {
        const I16Vector magnitude = i16v_abs(message);
        m2v = i16v_min(m2v, i16v_max(magnitude, m1v));
        m1v = i16v_min(m1v, magnitude);
        nonpositive = i16m_xor(nonpositive, i16v_cmpgt(one, message));
    };
    const bool copied = row.degree >= kRowCopyFloor;
    if (copied) {
        for (int k = 0; k < row.degree; ++k) {
            row.row_cache[k] = row.posterior[static_cast<std::size_t>(row.columns[k])];
        }
    }
    for (int offset = 0; offset < whole; offset += kLanes) {
        I16Vector posterior;
        if (copied) {
            posterior = load_words(row.row_cache + offset);
        } else {
            posterior = gather_words(row.posterior, row.columns + offset);
            store_words(row.row_cache + offset, posterior);
        }
        const I16Vector old_c2b = Initial ? zero : load_words(row.c2b + offset);
        fold(i16v_max(i16v_subs(posterior, old_c2b), floor));
    }
    if (tail != 0) {
        I16Vector posterior;
        if (copied) {
            posterior = load_words(row.row_cache + whole, tail);
        } else {
            posterior = gather_words(row.posterior, row.columns + whole, tail);
            // The cache is rounded up to whole registers.
            store_words(row.row_cache + whole, posterior);
        }
        const I16Vector old_c2b = Initial ? zero : load_words(row.c2b + whole, tail);
        // A padding lane is +32767: neutral for both minima and the parity.
        fold(i16v_blend(ceiling, i16v_max(i16v_subs(posterior, old_c2b), floor),
                        tail_lanes(tail)));
    }
    int m1 = 0;
    int m2 = 0;
    merge_two_minima(m1v, m2v, m1, m2);
    const bool parity =
        row.syndrome != ((std::popcount(i16m_bits(nonpositive)) & 1) != 0);
    const I16Vector on_minimum = i16v_set1(static_cast<short>(transform(m2, row)));
    const I16Vector otherwise = i16v_set1(static_cast<short>(transform(m1, row)));
    const I16Vector min1 = i16v_set1(static_cast<short>(m1));
    const I16Mask flip = parity ? i16m_lane(kI16AllLaneBits) : i16m_none();
    const bool clamped = row.clamp > 0;
    const I16Vector clamp_hi = i16v_set1(row.clamp);
    const I16Vector clamp_lo = i16v_set1(static_cast<short>(-row.clamp));

    // ---- pass two: emit and the posterior update ------------------------
    const auto emit = [&](I16Vector posterior, I16Vector old_c2b) noexcept {
        const I16Vector incoming = i16v_max(i16v_subs(posterior, old_c2b), floor);
        I16Vector message =
            i16v_blend(otherwise, on_minimum, i16v_cmpeq(i16v_abs(incoming), min1));
        // `parity != (incoming <= 0)` negates.
        message = negate_where(i16m_xor(i16v_cmpgt(one, incoming), flip), message);
        if (clamped) message = i16v_min(i16v_max(message, clamp_lo), clamp_hi);
        return message;
    };
    for (int offset = 0; offset < whole; offset += kLanes) {
        const I16Vector posterior = load_words(row.row_cache + offset);
        const I16Vector old_c2b = Initial ? zero : load_words(row.c2b + offset);
        const I16Vector message = emit(posterior, old_c2b);
        store_words(row.c2b + offset, message);
        store_posterior(row.posterior, row.columns + offset,
                        i16v_adddelta(posterior, message, old_c2b), kLanes);
    }
    if (tail != 0) {
        const I16Vector posterior = load_words(row.row_cache + whole);
        const I16Vector old_c2b = Initial ? zero : load_words(row.c2b + whole, tail);
        const I16Vector message = emit(posterior, old_c2b);
        store_words(row.c2b + whole, message, tail);
        store_posterior(row.posterior, row.columns + whole,
                        i16v_adddelta(posterior, message, old_c2b), tail);
    }
}

}  // namespace
}  // namespace ldpc::ensemble_simd::detail
