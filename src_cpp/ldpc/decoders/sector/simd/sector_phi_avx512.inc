// simd/sector_phi_avx512.inc
//
// The AVX-512 operations of phi: PhiOps over sixteen float lanes. A fragment of sector_phi.inc.

template <>
struct PhiOps<::ldpc::bpsimd::VLanes<float>> {
    using v = __m512;
    using mask = __mmask16;
    static v set(float x) noexcept { return _mm512_set1_ps(x); }
    static v mul(v a, v b) noexcept { return _mm512_mul_ps(a, b); }
    static v add(v a, v b) noexcept { return _mm512_add_ps(a, b); }
    static v sub(v a, v b) noexcept { return _mm512_sub_ps(a, b); }
    static v div(v a, v b) noexcept { return _mm512_div_ps(a, b); }
    static v fma(v a, v b, v c) noexcept { return _mm512_fmadd_ps(a, b, c); }
    static v vmin(v a, v b) noexcept { return _mm512_min_ps(a, b); }
    static v vmax(v a, v b) noexcept { return _mm512_max_ps(a, b); }
    // GCC's unoptimised intrinsic macro converts its unsigned all-lanes mask
    // to the builtin's signed mask.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
    static v nearest(v a) noexcept { return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    static v pow2(v n) noexcept {
        const __m512i i = _mm512_cvtps_epi32(n);
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(i, _mm512_set1_epi32(127)), 23));
    }
    static v exponent(v y) noexcept {
        const __m512i b = _mm512_castps_si512(y);
        const __m512i e = _mm512_and_si512(_mm512_srli_epi32(b, 23), _mm512_set1_epi32(0xFF));
        return _mm512_cvtepi32_ps(_mm512_sub_epi32(e, _mm512_set1_epi32(126)));
    }
    static v mantissa(v y) noexcept {
        const __m512i b = _mm512_castps_si512(y);
        return _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(b, _mm512_set1_epi32(static_cast<int>(0x807FFFFFU))),
                                                   _mm512_set1_epi32(0x3F000000)));
    }
    static mask lt(v a, v b) noexcept { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static v blend(mask m, v a, v b) noexcept { return _mm512_mask_blend_ps(m, a, b); }
};
