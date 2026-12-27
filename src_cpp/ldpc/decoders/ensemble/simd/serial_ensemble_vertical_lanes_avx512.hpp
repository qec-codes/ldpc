// serial_ensemble_vertical_lanes_avx512.hpp
//
// The AVX-512 part of serial_ensemble_vertical_lanes.hpp, which includes it inside its namespace.

#ifndef LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512_HPP
#define LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512_HPP

// ---------------------------------------------------------------------------
// AVX-512: float32 at sixteen lanes, float64 at eight.
// ---------------------------------------------------------------------------
//
//  wrapper        | float32 (W16)                | float64 (W8)
//  ---------------|------------------------------|---------------------------
//  zero/set1      | _mm512_setzero_ps/set1_ps    | ..._pd
//  load/store     | _mm512_load_ps/store_ps      | ..._pd
//  mask_store     | _mm512_mask_store_ps         | ..._pd
//  blend          | _mm512_mask_blend_ps         | ..._pd
//  add/sub/mul    | _mm512_add/sub/mul_ps        | ..._pd
//  xor_/mask_xor  | _mm512_xor_ps/mask_xor_ps    | ..._pd            (DQ)
//  maskz_mov      | _mm512_maskz_mov_ps          | ..._pd
//  cmp<P>         | _mm512_cmp_ps_mask           | _mm512_cmp_pd_mask
//  sign_mask      | _mm512_movepi32_mask         | _mm512_movepi64_mask   (DQ)
//  iload          | _mm512_load_si512            | _mm512_maskz_loadu_epi32
//  imask_store    | _mm512_mask_store_epi32      | _mm512_mask_storeu_epi32
//  iset1/imin/... | _mm512_*_epi32 (512-bit, all AVX512F, both widths)
//  imovepi_mask   | _mm512_movepi32_mask (DQ, both widths)

template <typename Scalar>
struct VerticalAvx512Lanes;

template <>
struct VerticalAvx512Lanes<float> {
    static constexpr int kWidth = 16;
    using Scalar = float;
    using v = __m512;
    using vi = __m512i;
    using mask = __mmask16;
    static constexpr __mmask16 kActiveInt = 0xFFFF;

    static v zero() { return _mm512_setzero_ps(); }
    static v set1(float x) { return _mm512_set1_ps(x); }
    static v load(const float* p) { return _mm512_load_ps(p); }
    static void store(float* p, v x) { _mm512_store_ps(p, x); }
    static void mask_store(float* p, mask m, v x) {
        _mm512_mask_store_ps(p, m, x);
    }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_ps(m, a, b); }
    static v add(v a, v b) { return _mm512_add_ps(a, b); }
    static v sub(v a, v b) { return _mm512_sub_ps(a, b); }
    static v mul(v a, v b) { return _mm512_mul_ps(a, b); }
    static v xor_(v a, v b) { return _mm512_xor_ps(a, b); }
    static v mask_xor(v src, mask m, v a, v b) {
        return _mm512_mask_xor_ps(src, m, a, b);
    }
    static v maskz_mov(mask m, v a) { return _mm512_maskz_mov_ps(m, a); }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        return _mm512_cmp_ps_mask(a, b, kPredicate);
    }
    static mask sign_mask(v a) {
        return _mm512_movepi32_mask(_mm512_castps_si512(a));
    }

    static vi iload(const int* p) {
        return _mm512_load_si512(reinterpret_cast<const __m512i*>(p));
    }
    static void imask_store(int* p, mask m, vi x) {
        _mm512_mask_store_epi32(p, m, x);
    }
    static vi iset1(int x) { return _mm512_set1_epi32(x); }
    static vi iblend(mask m, vi a, vi b) {
        return _mm512_mask_blend_epi32(m, a, b);
    }
    static vi imaskz_set1(mask m, int x) {
        return _mm512_maskz_set1_epi32(m, x);
    }
    static vi imask_add(vi src, mask m, vi a, vi b) {
        return _mm512_mask_add_epi32(src, m, a, b);
    }
    static vi imask_sub(vi src, mask m, vi a, vi b) {
        return _mm512_mask_sub_epi32(src, m, a, b);
    }
    static vi iadd(vi a, vi b) { return _mm512_add_epi32(a, b); }
    static vi imin(vi a, vi b) { return _mm512_min_epi32(a, b); }
    static vi ixor(vi a, vi b) { return _mm512_xor_si512(a, b); }
    static mask icmpgt(vi a, vi b) {
        return static_cast<mask>(_mm512_cmpgt_epi32_mask(a, b) & kActiveInt);
    }
    static mask icmpeq(vi a, vi b) {
        return static_cast<mask>(_mm512_cmpeq_epi32_mask(a, b) & kActiveInt);
    }
    static mask imovepi_mask(vi a) {
        return static_cast<mask>(_mm512_movepi32_mask(a) & kActiveInt);
    }
};

template <>
struct VerticalAvx512Lanes<double> {
    static constexpr int kWidth = 8;
    using Scalar = double;
    using v = __m512d;
    // See the header note: __m512i with the low eight lanes live, because the
    // 256-bit masked integer forms are AVX512VL and this TU has F + DQ.
    using vi = __m512i;
    using mask = __mmask8;
    static constexpr __mmask16 kActiveInt = 0x00FF;

    static v zero() { return _mm512_setzero_pd(); }
    static v set1(double x) { return _mm512_set1_pd(x); }
    static v load(const double* p) { return _mm512_load_pd(p); }
    static void store(double* p, v x) { _mm512_store_pd(p, x); }
    static void mask_store(double* p, mask m, v x) {
        _mm512_mask_store_pd(p, m, x);
    }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_pd(m, a, b); }
    static v add(v a, v b) { return _mm512_add_pd(a, b); }
    static v sub(v a, v b) { return _mm512_sub_pd(a, b); }
    static v mul(v a, v b) { return _mm512_mul_pd(a, b); }
    static v xor_(v a, v b) { return _mm512_xor_pd(a, b); }
    static v mask_xor(v src, mask m, v a, v b) {
        return _mm512_mask_xor_pd(src, m, a, b);
    }
    static v maskz_mov(mask m, v a) { return _mm512_maskz_mov_pd(m, a); }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        return _mm512_cmp_pd_mask(a, b, kPredicate);
    }
    static mask sign_mask(v a) {
        return _mm512_movepi64_mask(_mm512_castpd_si512(a));
    }

    // Masked and unaligned: one item is eight int32 = 32 bytes, so a full
    // aligned load would read past it.
    static vi iload(const int* p) {
        return _mm512_maskz_loadu_epi32(kActiveInt, p);
    }
    static void imask_store(int* p, mask m, vi x) {
        _mm512_mask_storeu_epi32(p, static_cast<__mmask16>(m), x);
    }
    static vi iset1(int x) { return _mm512_set1_epi32(x); }
    static vi iblend(mask m, vi a, vi b) {
        return _mm512_mask_blend_epi32(static_cast<__mmask16>(m), a, b);
    }
    static vi imaskz_set1(mask m, int x) {
        return _mm512_maskz_set1_epi32(static_cast<__mmask16>(m), x);
    }
    static vi imask_add(vi src, mask m, vi a, vi b) {
        return _mm512_mask_add_epi32(src, static_cast<__mmask16>(m), a, b);
    }
    static vi imask_sub(vi src, mask m, vi a, vi b) {
        return _mm512_mask_sub_epi32(src, static_cast<__mmask16>(m), a, b);
    }
    static vi iadd(vi a, vi b) { return _mm512_add_epi32(a, b); }
    static vi imin(vi a, vi b) { return _mm512_min_epi32(a, b); }
    static vi ixor(vi a, vi b) { return _mm512_xor_si512(a, b); }
    static mask icmpgt(vi a, vi b) {
        return static_cast<mask>(_mm512_cmpgt_epi32_mask(a, b) & kActiveInt);
    }
    static mask icmpeq(vi a, vi b) {
        return static_cast<mask>(_mm512_cmpeq_epi32_mask(a, b) & kActiveInt);
    }
    static mask imovepi_mask(vi a) {
        return static_cast<mask>(_mm512_movepi32_mask(a) & kActiveInt);
    }
};

#endif  // LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512_HPP
