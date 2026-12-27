// simd/sector_predicates_avx2.hpp
//
// The AVX2 predicates of the float and double sector iterations, as compare vectors. sector_lanes.hpp includes this
// file and holds the scalar definition that each member must match.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_PREDICATES_AVX2_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_PREDICATES_AVX2_HPP
#include "sector_lanes.hpp"

namespace ldpc::sector_simd {
#if defined(LDPC_SIMD_ISA_AVX2)
// The sector iterations' own AVX2 float predicate vocabulary (the AVX2 object
// only): a compare result stays an __m256 of all-ones / all-zeros lanes, the
// sign parity folds with vxorps, a select is vblendvps on the compare and a
// conditional negation XORs the sign bit under it. Packed masks are expanded
// only on entry: the active lanes, and the syndrome bits of a row as the start
// of its sign parity.
// Exactness: a compare is canonical per lane, expand8(movemask(c)) == c bit
// for bit and vblendvps reads only each selector's sign bit, so every select
// and negation equals the bitmask form of V256<float> on every input, NaN
// and signed zeros included; the bits packed at the boundaries are the same
// movemask the bitmask members produce.
template <>
struct PredicateOps<bpsimd::V256<float>, void> {
    using L = bpsimd::V256<float>;
    using p = __m256;
    using v = __m256;
    static p unpack(L::mask m) { return _mm256_castsi256_ps(bpsimd::avx2_detail::expand8(m)); }
    static L::mask pack(p m) { return static_cast<L::mask>(_mm256_movemask_ps(m)); }
    static p nonpos(v x) { return _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OQ); }
    static p equal(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
    static p parity(p a, p b) { return _mm256_xor_ps(a, b); }
    static v blend(p m, v a, v b) { return _mm256_blendv_ps(a, b, m); }
    static v negate(p m, v a) {
        return _mm256_xor_ps(a, _mm256_and_ps(m, _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000U)))));
    }
};

// The same form for the four double lanes of the float64 table: vcmppd
// results, vxorpd parities, vblendvpd selects, and packed masks expanded only
// on entry. Exact for the same reasons (expand4(movemask(c)) == c,
// vblendvpd reads each selector's sign bit alone).
template <>
struct PredicateOps<bpsimd::V256<double>, void> {
    using L = bpsimd::V256<double>;
    using p = __m256d;
    using v = __m256d;
    static p unpack(L::mask m) { return _mm256_castsi256_pd(bpsimd::avx2_detail::expand4(m)); }
    static L::mask pack(p m) { return static_cast<L::mask>(_mm256_movemask_pd(m)); }
    static p nonpos(v x) { return _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_LE_OQ); }
    static p equal(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static p parity(p a, p b) { return _mm256_xor_pd(a, b); }
    static v blend(p m, v a, v b) { return _mm256_blendv_pd(a, b, m); }
    static v negate(p m, v a) {
        return _mm256_xor_pd(a, _mm256_and_pd(m, _mm256_castsi256_pd(
            _mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ULL)))));
    }
};
#endif  // LDPC_SIMD_ISA_AVX2
}  // namespace ldpc::sector_simd

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_PREDICATES_AVX2_HPP
