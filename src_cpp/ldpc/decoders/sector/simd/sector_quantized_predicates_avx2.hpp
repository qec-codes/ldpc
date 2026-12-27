// simd/sector_quantized_predicates_avx2.hpp
//
// The AVX2 predicates of the integer sector iterations, as compare vectors.
// sector_quantized_lanes.hpp includes this file and holds the scalar definition
// that each member must match.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_PREDICATES_AVX2_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_PREDICATES_AVX2_HPP
#include "sector_quantized_lanes.hpp"

namespace ldpc::sector_simd {
#if defined(LDPC_SIMD_ISA_AVX2)
template <>
struct QuantizedPredicates<bpsimd::V256<std::int32_t>> : bpsimd::V256<std::int32_t> {
    static constexpr bool kVectorPredicates = true;
    using pred = __m256i;
    // a <= 0  <=>  1 > a for integers: one compare, the lanes of nonpos
    static pred nonpos_p(v a) { return _mm256_cmpgt_epi32(_mm256_set1_epi32(1), a); }
    static pred eq_p(v a, v b) { return _mm256_cmpeq_epi32(a, b); }
    static pred bits_to_pred(mask m) { return bpsimd::avx2_detail::expand8(m); }
    static mask pred_bits(pred p) {
        return static_cast<mask>(_mm256_movemask_ps(_mm256_castsi256_ps(p)));
    }
    static pred pred_xor(pred a, pred b) { return _mm256_xor_si256(a, b); }
    static pred pred_or(pred a, pred b) { return _mm256_or_si256(a, b); }
};
#endif  // LDPC_SIMD_ISA_AVX2
}  // namespace ldpc::sector_simd

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_PREDICATES_AVX2_HPP
