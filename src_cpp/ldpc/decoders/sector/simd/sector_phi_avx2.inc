// simd/sector_phi_avx2.inc
//
// The AVX2 operations of phi: PhiOps over eight float lanes. A fragment of sector_phi.inc.

template <>
struct PhiOps<::ldpc::bpsimd::VLanes<float>> {
    using v = __m256;
    using mask = __m256;
    static v set(float x) noexcept { return _mm256_set1_ps(x); }
    static v mul(v a, v b) noexcept { return _mm256_mul_ps(a, b); }
    static v add(v a, v b) noexcept { return _mm256_add_ps(a, b); }
    static v sub(v a, v b) noexcept { return _mm256_sub_ps(a, b); }
    static v div(v a, v b) noexcept { return _mm256_div_ps(a, b); }
    static v fma(v a, v b, v c) noexcept { return _mm256_fmadd_ps(a, b, c); }
    static v vmin(v a, v b) noexcept { return _mm256_min_ps(a, b); }
    static v vmax(v a, v b) noexcept { return _mm256_max_ps(a, b); }
    static v nearest(v a) noexcept { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
    static v pow2(v n) noexcept {
        const __m256i i = _mm256_cvtps_epi32(n);
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(i, _mm256_set1_epi32(127)), 23));
    }
    static v exponent(v y) noexcept {
        const __m256i b = _mm256_castps_si256(y);
        const __m256i e = _mm256_and_si256(_mm256_srli_epi32(b, 23), _mm256_set1_epi32(0xFF));
        return _mm256_cvtepi32_ps(_mm256_sub_epi32(e, _mm256_set1_epi32(126)));
    }
    static v mantissa(v y) noexcept {
        const __m256i b = _mm256_castps_si256(y);
        return _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi32(static_cast<int>(0x807FFFFFU))),
                                                   _mm256_set1_epi32(0x3F000000)));
    }
    static mask lt(v a, v b) noexcept { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static v blend(mask m, v a, v b) noexcept { return _mm256_blendv_ps(a, b, m); }
};
