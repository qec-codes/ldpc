// simd/sector_quantized_lanes_avx512.hpp
//
// The AVX-512 loads, stores, conversions and table reads of the sector decoder's integer lanes, and PairLanesI16Avx512,
// the 16-bit lanes in which the horizontal iteration takes two edges at a time (horizontal_iteration_pairs in
// sector_kernels.inc). sector_quantized_lanes.hpp includes this file and holds the scalar definition that each member
// must match.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX512_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX512_HPP
#include "sector_quantized_lanes.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ldpc::sector_simd {
#if defined(LDPC_SIMD_ISA_AVX512)
namespace quantized_detail {
// Internal linkage: every ISA header names these helpers with the same
// parameters (only the vector return type differs, and a return type is not
// mangled), so external inline copies would be one COMDAT group across the
// ISA objects and an out-of-line call could reach another ISA's body.
namespace {
// as the AVX2 form: vmaxps returns its second operand on a NaN, and a
// nonzero x that rounds to 0 takes +-1 by its sign
inline __m512i quantize_ps(const float* p, float scale, std::int32_t cap) {
    const __m512 c = _mm512_set1_ps(static_cast<float>(cap));
    const __m512 nc = _mm512_set1_ps(-static_cast<float>(cap));
    __m512 y = _mm512_mul_ps(_mm512_loadu_ps(p), _mm512_set1_ps(scale));
    y = _mm512_min_ps(_mm512_max_ps(y, nc), c);
    const __m512i code = _mm512_cvtps_epi32(y);
    const __m512i sign = _mm512_or_si512(_mm512_srai_epi32(_mm512_castps_si512(y), 31), _mm512_set1_epi32(1));
    const __mmask16 lost = _mm512_cmpeq_epi32_mask(code, _mm512_setzero_si512()) &
                           _mm512_cmp_ps_mask(y, _mm512_setzero_ps(), _CMP_NEQ_OQ);
    return _mm512_mask_mov_epi32(code, lost, sign);
}
inline __m512 dequantize_ps(__m512i x, float scale) {
    return _mm512_mul_ps(_mm512_cvtepi32_ps(x), _mm512_set1_ps(scale));
}

// A 64-bit chunk holds four 16-bit indices into Phi, Inv or the threshold table.
// Each pair of loads forms one half of the result independently.
template <typename Word>
inline __m128i table_words_four(std::uint64_t q, const Word* table) {
    const auto lo = _mm_insert_epi32(_mm_cvtsi32_si128(table[q & 0xFFFFU]), table[(q >> 16) & 0xFFFFU], 1);
    const auto hi = _mm_insert_epi32(_mm_cvtsi32_si128(table[(q >> 32) & 0xFFFFU]), table[q >> 48], 1);
    return _mm_unpacklo_epi64(lo, hi);
}
// table[index] of sixteen 16-bit indices, in lane order
template <typename Word>
inline __m512i table_words(__m256i index, const Word* table) {
    const __m128i a = _mm256_castsi256_si128(index), b = _mm256_extracti128_si256(index, 1);
    const __m256i lo = _mm256_inserti128_si256(
        _mm256_castsi128_si256(table_words_four(static_cast<std::uint64_t>(_mm_cvtsi128_si64(a)), table)),
        table_words_four(static_cast<std::uint64_t>(_mm_extract_epi64(a, 1)), table), 1);
    const __m256i hi = _mm256_inserti128_si256(
        _mm256_castsi128_si256(table_words_four(static_cast<std::uint64_t>(_mm_cvtsi128_si64(b)), table)),
        table_words_four(static_cast<std::uint64_t>(_mm_extract_epi64(b, 1)), table), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
}  // namespace
}  // namespace quantized_detail

template <typename FloatLanes>
struct NarrowIo<std::int16_t, bpsimd::V512<std::int32_t>, FloatLanes> {
    using v = __m512i;
    static v load(const std::int16_t* p) {
        return _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    }
    static void store(std::int16_t* p, v x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(x));
    }
    static v quantize(const float* p, const sector_detail::Quantization<std::int16_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static __m512 dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }

    // The AVX2 object's whole kernels in 16-bit lanes (sector_quantized_lanes_avx2.hpp), at sixteen shots.
    // belief_hard: the lane bits of lambda + n_x + n_z < 0, two parents a register; the saturating adds keep the
    // exact sum's sign (see the AVX2 form).
    LDPC_ALWAYS_INLINE
    static void belief_negative(const std::int16_t* lambda, const std::int16_t* n_x, const std::int16_t* n_z,
                                int parents, std::uint16_t* out) {
        int j = 0;
        for (; j + 1 < parents; j += 2) {
            const std::size_t o = static_cast<std::size_t>(j) * 16U;
            const __m512i l = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(lambda[j])),
                                                 _mm256_set1_epi16(lambda[j + 1]), 1);
            const __m512i b = _mm512_adds_epi16(_mm512_adds_epi16(l, _mm512_loadu_si512(n_x + o)), _mm512_loadu_si512(n_z + o));
            const std::uint32_t bits = _cvtmask32_u32(_mm512_movepi16_mask(b));
            out[j] = static_cast<std::uint16_t>(bits & 0xFFFFU);
            out[j + 1] = static_cast<std::uint16_t>(bits >> 16);
        }
        if (j < parents) {
            const std::size_t o = static_cast<std::size_t>(j) * 16U;
            const __m256i b = _mm256_adds_epi16(
                _mm256_adds_epi16(_mm256_set1_epi16(lambda[j]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(n_x + o))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(n_z + o)));
            out[j] = static_cast<std::uint16_t>(_cvtmask32_u32(_mm512_movepi16_mask(_mm512_zextsi256_si512(b))) & 0xFFFFU);
        }
    }
    // code_threshold_initial's lane bounds: out[g][l] = bound[max(-E, 0)], read without a gather
    // (quantized_detail::table_words; an evidence code is at least -cap, so -E is a 16-bit index).
    static void threshold_bounds(const std::int16_t* evidence, int groups, const std::int32_t* bound, std::int32_t* out) {
        const __m256i zero = _mm256_setzero_si256();
        for (int g = 0; g < groups; ++g) {
            const std::size_t o = static_cast<std::size_t>(g) * 16U;
            const __m256i e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(evidence + o));
            const __m256i index = _mm256_max_epi16(_mm256_sub_epi16(zero, e), zero);
            _mm512_storeu_si512(out + o, quantized_detail::table_words(index, bound));
        }
    }
};

template <typename FloatLanes>
struct NarrowIo<std::int8_t, bpsimd::V512<std::int32_t>, FloatLanes> {
    using v = __m512i;
    static v load(const std::int8_t* p) {
        return _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static void store(std::int8_t* p, v x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm512_cvtepi32_epi8(x));
    }
    static v quantize(const float* p, const sector_detail::Quantization<std::int8_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static __m512 dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }
};

// The i8 interface's tables in sixteen lanes. Phi: the 128 words are four
// 32-word quarters; one vpermi2w per half selects word k mod 64 into the low
// word of each dword lane (the upper word zeroed), and bit 6 of k picks the
// half. Inv: the scalar bucket(), s itself below 8, else 8 (e - 2) plus the
// three bits below the leading one (e = floor(log2 s), from the leading-zero
// count z), which with d = e - 3 = 28 - z is (s >> d) + 8 d; the bucket's base
// and step are gathered, as one step << 8 | base word when the table is packed
// (the step a logical shift, the word may exceed 2^31) and from inv_base and
// inv_step otherwise, and the step compared once.
template <>
struct CodeTables<bpsimd::V512<std::int32_t>> {
    // floor(log2 x) - k of each positive lane: 31 - k less the leading-zero count (AVX512CD).
    static __m512i log2_less(__m512i x, int k) {
        return _mm512_sub_epi32(_mm512_set1_epi32(31 - k), _mm512_lzcnt_epi32(x));
    }
    static __m512i phi(__m512i k, const sector_detail::SectorPhiTable& t) {
        const auto* q = reinterpret_cast<const __m512i*>(t.phi);
        const __mmask32 low = 0x55555555U;
        const __m512i lo = _mm512_maskz_permutex2var_epi16(low, _mm512_loadu_si512(q), k, _mm512_loadu_si512(q + 1));
        const __m512i hi = _mm512_maskz_permutex2var_epi16(low, _mm512_loadu_si512(q + 2), k, _mm512_loadu_si512(q + 3));
        return _mm512_mask_blend_epi32(_mm512_test_epi32_mask(k, _mm512_set1_epi32(64)), lo, hi);
    }
    // `packed` is t.packed, read once per kernel call so the member loops unswitch on it.
    static __m512i inv(__m512i s, const sector_detail::SectorPhiTable& t, bool packed) {
        const __m512i d = log2_less(s, 3);
        const __m512i b = _mm512_mask_blend_epi32(_mm512_cmplt_epi32_mask(s, _mm512_set1_epi32(8)),
            _mm512_add_epi32(_mm512_srlv_epi32(s, d), _mm512_slli_epi32(d, 3)), s);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
        __m512i word, step;
        if (packed) {
            word = _mm512_i32gather_epi32(b, t.inv_packed, 4);
            step = _mm512_srli_epi32(word, 8);
        } else {
            word = _mm512_i32gather_epi32(b, t.inv_base, 1);
            step = _mm512_i32gather_epi32(b, t.inv_step, 4);
        }
#pragma GCC diagnostic pop
        const __m512i base = _mm512_and_si512(word, _mm512_set1_epi32(0xFF));
        return _mm512_mask_sub_epi32(base, _mm512_cmpge_epi32_mask(s, step), base, _mm512_set1_epi32(1));
    }
    // Both int16 tables use the sixteen-word read. Each inverse word
    // includes the last sum at the bucket base (SectorPhiTable16::inv_word).
    static __m512i phi(__m512i k, const sector_detail::SectorPhiTable16& t) {
        // (a magnitude is at most the cap code, 32767)
        return quantized_detail::table_words(_mm512_cvtepi32_epi16(k), t.phi.data());
    }
    LDPC_ALWAYS_INLINE
    static __m512i inv(__m512i s, const sector_detail::SectorPhiTable16& t, bool) {
        const int B = t.B;
        // The leading-zero count and 31 - B fit the low word of each lane.
        const __m512i d = _mm512_subs_epu16(_mm512_set1_epi32(31 - B), _mm512_lzcnt_epi32(s));
        const __m512i b = _mm512_add_epi32(_mm512_srlv_epi32(s, d), _mm512_sll_epi32(d, _mm_cvtsi32_si128(B)));
        // The bucket index is below (32 - B) * 2^B, under 2^13 for B <= 8.
        const __m512i word = quantized_detail::table_words(_mm512_cvtepi32_epi16(b), t.inv_word.data());
        return _mm512_srlv_epi32(_mm512_sub_epi32(word, s), d);
    }
};

// The vocabulary of the int16 tile's pair iteration at sixteen shots (sector_kernels.inc, horizontal_iteration_pairs; the
// AVX2 object's is PairLanesI16, and this one has its own name because the two are different types in different
// objects): thirty-two int16 lanes in a zmm (AVX-512BW), the tile's shots for edge e in the low half and for edge
// e + 1 in the high half. Predicates are mask registers, one bit a lane, so a select, a negation and a parity fold
// are one instruction each. The arithmetic is PairLanesI16's, lane for lane, under the same admission
// (SectorDecoder::pair_iteration_admitted): saturating subtract and add with -32768 repaired to -32767.
struct PairLanesI16Avx512 {
    using v = __m512i;
    using p = __mmask32;
    static __m256i half(const std::int16_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); }
    static v load(const std::int16_t* q) { return _mm512_loadu_si512(q); }
    static v pair(const std::int16_t* lo, const std::int16_t* hi) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(half(lo)), half(hi), 1);
    }
    // the low half from q, every high lane `high`
    static v low(const std::int16_t* q, std::int16_t high) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(half(q)), _mm256_set1_epi16(high), 1);
    }
    static v twice(const std::int16_t* q) { return _mm512_broadcast_i64x4(half(q)); }
    static void store(std::int16_t* q, v x) { _mm512_storeu_si512(q, x); }
    static void store_low(std::int16_t* q, v x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), _mm512_castsi512_si256(x));
    }
    static void store_pair(std::int16_t* lo, std::int16_t* hi, v x) {
        store_low(lo, x);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi), _mm512_extracti64x4_epi64(x, 1));
    }
    static v bcast(std::int16_t x) { return _mm512_set1_epi16(x); }
    static v zero() { return _mm512_setzero_si512(); }
    static v sub(v a, v b) { return _mm512_max_epi16(_mm512_subs_epi16(a, b), bcast(-32767)); }
    static v adddelta(v a, v g, v o) {
        return _mm512_max_epi16(_mm512_adds_epi16(a, _mm512_sub_epi16(g, o)), bcast(-32767));
    }
    static v abs(v a) { return _mm512_abs_epi16(a); }
    static v vmin(v a, v b) { return _mm512_min_epi16(a, b); }
    static v vmax(v a, v b) { return _mm512_max_epi16(a, b); }
    static v scale(v a, std::int16_t q15) { return _mm512_mulhrs_epi16(a, bcast(q15)); }
    static p nonpos(v a) { return _mm512_cmple_epi16_mask(a, zero()); }
    static p eq(v a, v b) { return _mm512_cmpeq_epi16_mask(a, b); }
    static p pxor(p a, p b) { return _kxor_mask32(a, b); }
    // (values: the parity a row keeps in its lanes' sign bits)
    static v pxor(v a, v b) { return _mm512_xor_si512(a, b); }
    static v blend(p m, v a, v b) { return _mm512_mask_blend_epi16(m, a, b); }
    static v negate(p m, v a) { return _mm512_mask_sub_epi16(a, m, zero(), a); }
    // a mask predicate as words, -1 where set
    static v vector(p m) { return _mm512_movm_epi16(m); }
    // PairLanesI16's forms the pair iteration reads (see there): the saturated difference before its repair, unsigned
    // word minima, and a zero-lane test
    static v sub_raw(v a, v b) { return _mm512_subs_epi16(a, b); }
    static v vminu(v a, v b) { return _mm512_min_epu16(a, b); }
    static v vmaxu(v a, v b) { return _mm512_max_epu16(a, b); }
    static bool any_zero(v a) { return _mm512_testn_epi16_mask(a, a) != 0; }
    // a where b is positive, -a where b is negative. (PairLanesI16's psignw also zeroes a where b is zero; the pair
    // iteration calls this only on a row with no zero value in any lane, horizontal_iteration_pairs' `zeros`.)
    static v sign(v a, v b) { return _mm512_mask_sub_epi16(a, _mm512_movepi16_mask(b), zero(), a); }
    // a lane mask (bit l = shot l) in both halves; in the low half only
    static p lanes(std::uint32_t bits) {
        const std::uint32_t low = bits & 0xFFFFU;
        return static_cast<p>(low | (low << 16));
    }
    static p low_only(p x) { return static_cast<p>(x & 0xFFFFU); }
    // the halves' two minima merged by value: min1 = min(a1, b1) low, min2 = min(max(a1, b1), a2, b2) high
    static v minima(v min1, v min2) {
        const __m256i a1 = _mm512_castsi512_si256(min1), b1 = _mm512_extracti64x4_epi64(min1, 1);
        const __m256i m2 = _mm256_min_epi16(_mm256_max_epi16(a1, b1),
            _mm256_min_epi16(_mm512_castsi512_si256(min2), _mm512_extracti64x4_epi64(min2, 1)));
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_min_epi16(a1, b1)), m2, 1);
    }
    static v low_both(v x) { return _mm512_shuffle_i64x2(x, x, 0x44); }
    static v high_both(v x) { return _mm512_shuffle_i64x2(x, x, 0xEE); }
    // the halves' parities merged, as lane bits (bit l = shot l); in both halves
    static std::uint32_t parity_bits(p x) {
        const std::uint32_t bits = x;
        return (bits ^ (bits >> 16)) & 0xFFFFU;
    }
    static p parity(p x) { return lanes(parity_bits(x)); }
    // the same from a parity kept in sign bits
    static p parity(v x) { return parity(static_cast<p>(_mm512_movepi16_mask(x))); }
};

// The int16 interface's group bodies in 16-bit lanes at sixteen shots (the AVX2 object's NarrowCodeBodies, a tile's
// shots one ymm of codes; the table reads stay in the int32 lanes). Each is the vocabulary body's bytes for the
// reason its AVX2 form gives.
template <>
struct NarrowCodeBodies<std::int16_t, bpsimd::V512<std::int32_t>> {
    using Codes = CodeTables<bpsimd::V512<std::int32_t>>;
    // The 16-bit pair lanes for the bodies that only read a tile (the syndrome check): no admission is needed.
    using ReadPair = PairLanesI16Avx512;
    static __m256i half(const std::int16_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); }
    // code_aggregate's group: the cavities clip(lambda + other) of the members ind[k0..k1), their Phi and the
    // group's least cavity stored, and the group's alpha returned.
    template <typename Table>
    LDPC_ALWAYS_INLINE
    static __m512i aggregate(const int* ind, int k0, int k1, const std::int16_t* lambda, const std::int16_t* other,
                             std::int16_t cap, const Table& t, bool packed, std::int16_t* cavity,
                             std::int32_t* cavity_phi, std::int32_t* group_min) {
        // A group none of whose members has a message from the other sector yet (every `other` row all zero) is
        // the same in all sixteen lanes: its cavities are the members' clipped priors, so one table read a member
        // and one Inv, broadcast, are the lanes' values (the scalar reads the vector reads are held to), and no
        // gather runs. The scan leaves at the first row with a message, which in a mixed pass is usually the
        // group's first.
        bool uniform = true;
        for (int k = k0; k < k1 && uniform; ++k) {
            const __m256i row = half(other + static_cast<std::size_t>(ind[k]) * 16U);
            uniform = _mm256_testz_si256(row, row) != 0;
        }
        if (uniform && k1 > k0) {
            std::int32_t sum = 0, m = 0, least = 32767, sign = 0, least_magnitude = 65535;
            for (int k = k0; k < k1; ++k) {
                const int j = ind[k];
                const std::size_t o = static_cast<std::size_t>(j) * 16U;
                m = lambda[j] < -cap ? -cap : (lambda[j] > cap ? cap : lambda[j]);
                const std::int32_t magnitude = m < 0 ? -m : m;
                const auto ph = static_cast<std::int32_t>(t.phi.data()[static_cast<std::size_t>(magnitude)]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(cavity + o), _mm256_set1_epi16(static_cast<std::int16_t>(m)));
                _mm512_storeu_si512(cavity_phi + o, _mm512_set1_epi32(ph));
                sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum) + static_cast<std::uint32_t>(ph));
                least = m < least ? m : least;
                sign ^= m;
                least_magnitude = magnitude < least_magnitude ? magnitude : least_magnitude;
            }
            if (group_min) _mm512_storeu_si512(group_min, _mm512_set1_epi32(least));
            if (k1 - k0 == 1) return _mm512_set1_epi32(m);
            if (least_magnitude == 0) return _mm512_setzero_si512();
            const std::int32_t inverse = t.inv(sum);
            return _mm512_set1_epi32(sign < 0 ? -inverse : inverse);
        }
        const __m256i hi = _mm256_set1_epi16(cap), lo = _mm256_set1_epi16(static_cast<std::int16_t>(-cap));
        __m512i sum = _mm512_setzero_si512();
        __m256i m = _mm256_setzero_si256(), least = _mm256_set1_epi16(32767), sign = _mm256_setzero_si256();
        __m256i least_magnitude = _mm256_set1_epi16(-1);
        for (int k = k0; k < k1; ++k) {
            const int j = ind[k];
            const std::size_t o = static_cast<std::size_t>(j) * 16U;
            m = _mm256_adds_epi16(_mm256_set1_epi16(lambda[j]), half(other + o));
            m = _mm256_min_epi16(_mm256_max_epi16(m, lo), hi);
            const __m256i magnitude = _mm256_abs_epi16(m);
            // (the magnitudes are the indices as they stand: no widening before the table read)
            const __m512i ph = quantized_detail::table_words(magnitude, t.phi.data());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cavity + o), m);
            _mm512_storeu_si512(cavity_phi + o, ph);
            sum = _mm512_add_epi32(sum, ph);
            least = _mm256_min_epi16(least, m);
            sign = _mm256_xor_si256(sign, m);
            least_magnitude = _mm256_min_epu16(least_magnitude, magnitude);
        }
        if (group_min && k1 > k0) _mm512_storeu_si512(group_min, _mm512_cvtepi16_epi32(least));
        if (k1 - k0 == 1) return _mm512_cvtepi16_epi32(m);
        const __mmask16 negative = _mm256_movepi16_mask(sign);
        const __mmask16 nonzero = _mm256_test_epi16_mask(least_magnitude, least_magnitude);
        const __m512i inverse = Codes::inv(sum, t, packed);
        return _mm512_maskz_mov_epi32(nonzero, _mm512_mask_sub_epi32(inverse, negative, _mm512_setzero_si512(), inverse));
    }
    // code_extrinsic_initial's group over the interface's runs of equal exclusions, the AVX2 object's initial_runs
    // at sixteen lanes (see there): a run's row is Inv(Phi[|E|] + exclusion) per lane (the prepared Inv(exclusion)
    // where every lane's Phi is zero), as codes under the evidence's sign by one psignw, and its negative; each
    // member copies the row the interface named (row 0 the zero row).
    static constexpr int kInitialRuns = 31;
    template <typename Table>
    LDPC_ALWAYS_INLINE
    static void initial_runs(const std::int16_t* evidence, const int* members, const std::int32_t* row_of, int count,
                             const std::int32_t* run_phi, const std::int32_t* run_inv, int runs, const Table& t,
                             bool packed, std::int16_t* out) {
        const __m256i ev = half(evidence);
        const __m512i ephi = Codes::phi(_mm512_cvtepu16_epi32(_mm256_abs_epi16(ev)), t);
        alignas(32) __m256i rows[1 + 2 * kInitialRuns];
        rows[0] = _mm256_setzero_si256();
        if (_mm512_test_epi32_mask(ephi, ephi) == 0) {
            for (int r = 0; r < runs; ++r) {
                const __m256i row = _mm256_sign_epi16(_mm256_set1_epi16(static_cast<std::int16_t>(run_inv[r])), ev);
                rows[1 + 2 * r] = row;
                rows[2 + 2 * r] = _mm256_sub_epi16(_mm256_setzero_si256(), row);
            }
        } else {
            for (int r = 0; r < runs; ++r) {
                // (every inverse is a magnitude within the code type: the narrowing is exact)
                const __m512i inverse = Codes::inv(_mm512_add_epi32(ephi, _mm512_set1_epi32(run_phi[r])), t, packed);
                const __m256i row = _mm256_sign_epi16(_mm512_cvtepi32_epi16(inverse), ev);
                rows[1 + 2 * r] = row;
                rows[2 + 2 * r] = _mm256_sub_epi16(_mm256_setzero_si256(), row);
            }
        }
        for (int k = 0; k < count; ++k)
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(members[k]) * 16U),
                                rows[row_of[k]]);
    }
    // code_threshold_initial whole, the AVX2 object's threshold_initial at sixteen lanes (see there for the marks
    // and their order): a group's lane bounds as codes, thirty-two bytes a group at the head of the sector's
    // scratch ([columns][16] int32), then one zero row and the list of the groups with a negative lane; only the
    // listed groups read their bounds (table_words, bound[max(-E, 0)], no gather) and test their members, each
    // member's outcome a mask folded into a word, so only a hit takes a branch.
    // False, nothing done: a sector of fewer than two groups (the scratch would not hold the rows and the list).
    template <typename Args>
    LDPC_ALWAYS_INLINE
    static bool threshold_initial(Args& a) {
        if (a.columns[0] < 2 || a.columns[1] < 2) return false;
        const __m256i zero_bound = _mm256_set1_epi16(static_cast<std::int16_t>(a.bound[0]));
        int* negatives[2];
        int negative_count[2];
        for (int s = 0; s < 2; ++s) {
            const int columns = a.columns[s];
            const std::int16_t* evidence = a.evidence[s];
            __m256i* rows = reinterpret_cast<__m256i*>(a.scratch[s]);
            int* list = a.scratch[s] + (static_cast<std::size_t>(columns) + 1U) * 8U;
            _mm256_storeu_si256(rows + columns, _mm256_setzero_si256());
            int count = 0;
            for (int g = 0; g < columns; ++g) {
                const __m256i e = half(evidence + static_cast<std::size_t>(g) * 16U);
                _mm256_storeu_si256(rows + g, zero_bound);
                list[count] = g;
                count += _mm256_movepi16_mask(e) != 0;
            }
            const __m256i zero = _mm256_setzero_si256();
            for (int i = 0; i < count; ++i) {
                const int g = list[i];
                const __m256i e = half(evidence + static_cast<std::size_t>(g) * 16U);
                const __m256i index = _mm256_max_epi16(_mm256_sub_epi16(zero, e), zero);
                // (each bound is at most the cap code: the narrowing is exact)
                _mm256_storeu_si256(rows + g, _mm512_cvtepi32_epi16(quantized_detail::table_words(index, a.bound)));
            }
            negatives[s] = list;
            negative_count[s] = count;
        }
        const auto mark = [&](int s, int g) {
            if (a.marked[s][g]) return;
            a.marked[s][g] = 1U;
            a.list[s][a.count[s]++] = g;
        };
        for (int s = 0; s < 2; ++s) {
            const int* ptr = a.group_parent_ptr[s];
            const int* ind = a.group_parent_ind[s];
            const int* other = a.other_group[s];
            const std::int16_t* evidence = a.evidence[s];
            const __m256i* mine = reinterpret_cast<const __m256i*>(a.scratch[s]);
            const __m256i* theirs = reinterpret_cast<const __m256i*>(a.scratch[1 - s]);
            const unsigned none = static_cast<unsigned>(a.columns[1 - s]);  // the other sector's zero row
            const std::int16_t* lambda = a.lambda;
            for (int i = 0; i < negative_count[s]; ++i) {
                const int g = negatives[s][i];
                const __mmask16 negative = _mm256_movepi16_mask(half(evidence + static_cast<std::size_t>(g) * 16U));
                const __m256i limit = _mm256_loadu_si256(mine + g);
                for (int k = ptr[g], end = ptr[g + 1]; k < end;) {
                    const int chunk = end - k < 64 ? end - k : 64;
                    std::uint64_t hits = 0;
                    for (int m = 0; m < chunk; ++m) {
                        const int j = ind[k + m];
                        const unsigned row = std::min(static_cast<unsigned>(other[j]), none);
                        const __m256i d = _mm256_subs_epi16(_mm256_set1_epi16(lambda[j]), limit);
                        const __mmask16 hit = _mm256_mask_cmpgt_epi16_mask(negative, _mm256_loadu_si256(theirs + row), d);
                        hits |= static_cast<std::uint64_t>(hit != 0) << m;
                    }
                    for (; hits; hits &= hits - 1U) {
                        const int b = other[ind[k + std::countr_zero(hits)]];
                        mark(s, g);
                        if (b >= 0) mark(1 - s, b);
                    }
                    k += chunk;
                }
            }
        }
        return true;
    }
    // export_codes from the posterior: clip(posterior - prior, cap), the prior per lane or one code a column; two
    // columns a register.
    LDPC_ALWAYS_INLINE
    static void evidence(const std::int16_t* posterior, const std::int16_t* prior, bool prior_lanes, int columns,
                         std::int16_t cap, std::int16_t* out) {
        const __m512i hi = _mm512_set1_epi16(cap), lo = _mm512_set1_epi16(static_cast<std::int16_t>(-cap));
        int c = 0;
        for (; c + 1 < columns; c += 2) {
            const std::size_t o = static_cast<std::size_t>(c) * 16U;
            const __m512i pr = prior_lanes ? _mm512_loadu_si512(prior + o)
                : _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(prior[c])), _mm256_set1_epi16(prior[c + 1]), 1);
            const __m512i e = _mm512_subs_epi16(_mm512_loadu_si512(posterior + o), pr);
            _mm512_storeu_si512(out + o, _mm512_min_epi16(_mm512_max_epi16(e, lo), hi));
        }
        if (c < columns) {
            const std::size_t o = static_cast<std::size_t>(c) * 16U;
            const __m256i pr = prior_lanes ? half(prior + o) : _mm256_set1_epi16(prior[c]);
            const __m256i e = _mm256_subs_epi16(half(posterior + o), pr);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o),
                                _mm256_min_epi16(_mm256_max_epi16(e, _mm512_castsi512_si256(lo)), _mm512_castsi512_si256(hi)));
        }
    }
    // export_hard: one 0/1 byte per lane, posterior <= 0, two columns a register.
    static void hard(const std::int16_t* posterior, int columns, std::uint8_t* out) {
        int c = 0;
        for (; c + 1 < columns; c += 2) {
            const std::size_t o = static_cast<std::size_t>(c) * 16U;
            const __mmask32 h = _mm512_cmple_epi16_mask(_mm512_loadu_si512(posterior + o), _mm512_setzero_si512());
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o), _mm256_maskz_set1_epi8(h, 1));
        }
        if (c < columns) {
            const std::size_t o = static_cast<std::size_t>(c) * 16U;
            const __mmask16 h = _mm256_cmple_epi16_mask(half(posterior + o), _mm256_setzero_si256());
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + o), _mm_maskz_set1_epi8(h, 1));
        }
    }
};
#endif  // LDPC_SIMD_ISA_AVX512
}  // namespace ldpc::sector_simd

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_AVX512_HPP
