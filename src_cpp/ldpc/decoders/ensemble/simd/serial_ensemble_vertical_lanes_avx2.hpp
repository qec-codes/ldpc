// serial_ensemble_vertical_lanes_avx2.hpp
//
// The AVX2 part of serial_ensemble_vertical_lanes.hpp, which includes it inside its namespace.

#ifndef LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2_HPP
#define LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2_HPP

// ---------------------------------------------------------------------------
// AVX2: float32 at eight lanes, float64 at four.
// ---------------------------------------------------------------------------
//
// AVX2 has no store masking and no opmask registers, so a "mask" here is a
// value vector of all-ones/all-zeros lanes and every store is a blend
// followed by a full store, at both lane scalars.
//
// The one wrapper that differs by precision is `icmpgt` / `icmpeq`. At float32
// an int32 comparison result is already lane-aligned with the float lanes and
// becomes a value mask by `castsi256_ps`. At float64 there are four int32
// results and four 64-bit value lanes, so the comparison must be widened
// (`_mm256_cvtepi32_epi64`, which is exact because the operands are 0 or -1)
// before the cast.

template <typename Scalar>
struct VerticalAvx2Lanes;

template <>
struct VerticalAvx2Lanes<float> {
    static constexpr int kWidth = 8;
    using Scalar = float;
    using v = __m256;
    using vi = __m256i;   // eight int32, lane-aligned with the value lanes
    using mask = __m256;  // a value mask; AVX2 has no opmasks

    static v zero() { return _mm256_setzero_ps(); }
    static v set1(float x) { return _mm256_set1_ps(x); }
    static v load(const float* p) { return _mm256_load_ps(p); }
    static void store(float* p, v x) { _mm256_store_ps(p, x); }
    static v blendv(v a, v b, mask m) { return _mm256_blendv_ps(a, b, m); }
    static v add(v a, v b) { return _mm256_add_ps(a, b); }
    static v sub(v a, v b) { return _mm256_sub_ps(a, b); }
    static v mul(v a, v b) { return _mm256_mul_ps(a, b); }
    static v xor_(v a, v b) { return _mm256_xor_ps(a, b); }
    static v and_(v a, v b) { return _mm256_and_ps(a, b); }
    static v or_(v a, v b) { return _mm256_or_ps(a, b); }
    static v andnot(v a, v b) { return _mm256_andnot_ps(a, b); }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        return _mm256_cmp_ps(a, b, kPredicate);
    }
    static int movemask(mask m) { return _mm256_movemask_ps(m); }

    static vi iload(const int* p) {
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void istore(int* p, vi x) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(p), x);
    }
    static vi iset1(int x) { return _mm256_set1_epi32(x); }
    static vi iadd(vi a, vi b) { return _mm256_add_epi32(a, b); }
    static vi isub(vi a, vi b) { return _mm256_sub_epi32(a, b); }
    static vi imin(vi a, vi b) { return _mm256_min_epi32(a, b); }
    static vi ixor(vi a, vi b) { return _mm256_xor_si256(a, b); }
    static vi izero() { return _mm256_setzero_si256(); }
    static vi iblendv(vi a, vi b, mask m) {
        return _mm256_blendv_epi8(a, b, _mm256_castps_si256(m));
    }
    // The raw integer compare, 0 / -1 per int32 lane, used arithmetically
    // (the prefix-length ladder sums them). No widening: it never meets a
    // value lane.
    static vi icmpgt_raw(vi a, vi b) { return _mm256_cmpgt_epi32(a, b); }
    // int32 compare -> value mask. At float32 the widths already agree.
    static mask icmpgt(vi a, vi b) {
        return _mm256_castsi256_ps(_mm256_cmpgt_epi32(a, b));
    }
    static mask icmpeq(vi a, vi b) {
        return _mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b));
    }
    static mask int_to_mask(vi a) { return _mm256_castsi256_ps(a); }
    static vi mask_to_int(mask m) { return _mm256_castps_si256(m); }
    // One lane-selection mask from a lane bitmask: lane i live when bit i is
    // set. The constant is the width's own power-of-two ladder.
    static mask lane_bits_mask(uint32_t bits) {
        const vi ladder = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        return icmpgt(
            _mm256_and_si256(iset1(static_cast<int>(bits)), ladder), izero());
    }
    // All-ones where the value's sign bit is set. At float32 an arithmetic
    // right shift of 31 broadcasts it.
    static mask sign_mask(v a) {
        return _mm256_castsi256_ps(
            _mm256_srai_epi32(_mm256_castps_si256(a), 31));
    }
};

template <>
struct VerticalAvx2Lanes<double> {
    static constexpr int kWidth = 4;
    using Scalar = double;
    using v = __m256d;
    // Four int32: half a 256-bit register, so the companions are __m128i.
    using vi = __m128i;
    using mask = __m256d;

    static v zero() { return _mm256_setzero_pd(); }
    static v set1(double x) { return _mm256_set1_pd(x); }
    static v load(const double* p) { return _mm256_load_pd(p); }
    static void store(double* p, v x) { _mm256_store_pd(p, x); }
    static v blendv(v a, v b, mask m) { return _mm256_blendv_pd(a, b, m); }
    static v add(v a, v b) { return _mm256_add_pd(a, b); }
    static v sub(v a, v b) { return _mm256_sub_pd(a, b); }
    static v mul(v a, v b) { return _mm256_mul_pd(a, b); }
    static v xor_(v a, v b) { return _mm256_xor_pd(a, b); }
    static v and_(v a, v b) { return _mm256_and_pd(a, b); }
    static v or_(v a, v b) { return _mm256_or_pd(a, b); }
    static v andnot(v a, v b) { return _mm256_andnot_pd(a, b); }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        return _mm256_cmp_pd(a, b, kPredicate);
    }
    static int movemask(mask m) { return _mm256_movemask_pd(m); }

    static vi iload(const int* p) {
        return _mm_load_si128(reinterpret_cast<const __m128i*>(p));
    }
    static void istore(int* p, vi x) {
        _mm_store_si128(reinterpret_cast<__m128i*>(p), x);
    }
    static vi iset1(int x) { return _mm_set1_epi32(x); }
    static vi iadd(vi a, vi b) { return _mm_add_epi32(a, b); }
    static vi isub(vi a, vi b) { return _mm_sub_epi32(a, b); }
    static vi imin(vi a, vi b) { return _mm_min_epi32(a, b); }
    static vi ixor(vi a, vi b) { return _mm_xor_si128(a, b); }
    static vi izero() { return _mm_setzero_si128(); }
    static vi iblendv(vi a, vi b, mask m) {
        return _mm_blendv_epi8(a, b, narrow_mask(m));
    }
    static vi icmpgt_raw(vi a, vi b) { return _mm_cmpgt_epi32(a, b); }
    // The widening wrapper. Four int32 comparison results become four 64-bit
    // value lanes: `_mm256_cvtepi32_epi64` sign-extends, and 0 / -1 widen to
    // 0 / -1 exactly, so the mask is the same predicate at the other width.
    static mask icmpgt(vi a, vi b) {
        return _mm256_castsi256_pd(
            _mm256_cvtepi32_epi64(_mm_cmpgt_epi32(a, b)));
    }
    static mask icmpeq(vi a, vi b) {
        return _mm256_castsi256_pd(
            _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(a, b)));
    }
    static mask int_to_mask(vi a) {
        return _mm256_castsi256_pd(_mm256_cvtepi32_epi64(a));
    }
    // The inverse, for the two sites that blend int lanes under a value mask:
    // take the low dword of each 64-bit lane back down to four int32.
    static vi narrow_mask(mask m) {
        const __m256i wide = _mm256_castpd_si256(m);
        return _mm_packs_epi32(_mm256_castsi256_si128(wide),
                               _mm256_extracti128_si256(wide, 1));
    }
    static vi mask_to_int(mask m) { return narrow_mask(m); }
    static mask lane_bits_mask(uint32_t bits) {
        const vi ladder = _mm_setr_epi32(1, 2, 4, 8);
        return icmpgt(_mm_and_si128(iset1(static_cast<int>(bits)), ladder),
                      izero());
    }
    // AVX2 has no `_mm256_srai_epi64`, so the float32 spelling does not carry.
    // A signed 64-bit compare against zero broadcasts the sign bit instead,
    // and it is AVX2: `0 > x` is true exactly when x's sign bit is set.
    static mask sign_mask(v a) {
        return _mm256_castsi256_pd(_mm256_cmpgt_epi64(
            _mm256_setzero_si256(), _mm256_castpd_si256(a)));
    }
};

#endif  // LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2_HPP
