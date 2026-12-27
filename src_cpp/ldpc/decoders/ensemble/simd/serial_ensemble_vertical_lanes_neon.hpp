// serial_ensemble_vertical_lanes_neon.hpp
//
// The NEON part of serial_ensemble_vertical_lanes.hpp, which includes it inside its namespace.

#ifndef LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON_HPP
#define LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON_HPP
// The AArch64 vocabulary: the AVX2 one at four f32 (two f64) lanes, with the
// same value-mask convention (an all-ones lane is true). `cmp<kPredicate>`
// takes the four ordered predicates the vertical body uses; every one is
// false on a NaN operand exactly as its _CMP_*_OQ twin is. `sign_mask`
// reads the sign bit (so -0.0 and negative NaNs count), as the AVX2 shift
// and the AVX2 64-bit compare do. The predicate constants are spelled here
// because <immintrin.h> is not included on this architecture.
#ifndef _CMP_EQ_OQ
#define _CMP_EQ_OQ 0x00
#define _CMP_LT_OQ 0x11
#define _CMP_LE_OQ 0x12
#define _CMP_GT_OQ 0x1e
#endif

template <typename Scalar>
struct VerticalNeonLanes;

template <>
struct VerticalNeonLanes<float> {
    static constexpr int kWidth = 4;
    using Scalar = float;
    using v = float32x4_t;
    using vi = int32x4_t;   // four int32, lane-aligned with the value lanes
    using mask = uint32x4_t;

    // NEON predicates are unsigned vectors, distinct from floating values.
    // Keep their bitwise operations in the mask type throughout the body.
    static mask xor_(mask a, mask b) { return veorq_u32(a, b); }
    static mask and_(mask a, mask b) { return vandq_u32(a, b); }
    static mask or_(mask a, mask b) { return vorrq_u32(a, b); }
    static mask andnot(mask a, mask b) { return vbicq_u32(b, a); }

    static v zero() { return vdupq_n_f32(0.0F); }
    static v set1(float x) { return vdupq_n_f32(x); }
    static v load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, v x) { vst1q_f32(p, x); }
    static v blendv(v a, v b, mask m) { return vbslq_f32(m, b, a); }
    static v add(v a, v b) { return vaddq_f32(a, b); }
    static v sub(v a, v b) { return vsubq_f32(a, b); }
    static v mul(v a, v b) { return vmulq_f32(a, b); }
    static v xor_(v a, v b) {
        return vreinterpretq_f32_u32(
            veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static v and_(v a, v b) {
        return vreinterpretq_f32_u32(
            vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static v or_(v a, v b) {
        return vreinterpretq_f32_u32(
            vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    static v andnot(v a, v b) {
        return vreinterpretq_f32_u32(
            vbicq_u32(vreinterpretq_u32_f32(b), vreinterpretq_u32_f32(a)));
    }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        if constexpr (kPredicate == _CMP_EQ_OQ) {
            return vceqq_f32(a, b);
        } else if constexpr (kPredicate == _CMP_LT_OQ) {
            return vcltq_f32(a, b);
        } else if constexpr (kPredicate == _CMP_LE_OQ) {
            return vcleq_f32(a, b);
        } else {
            static_assert(kPredicate == _CMP_GT_OQ, "unsupported predicate");
            return vcgtq_f32(a, b);
        }
    }
    // The lane bits of a value mask (its lanes are all-ones or zero).
    static int movemask(mask m) {
        const uint32x4_t weights = {1U, 2U, 4U, 8U};
        return static_cast<int>(vaddvq_u32(vandq_u32(m, weights)));
    }

    static vi iload(const int* p) { return vld1q_s32(p); }
    static void istore(int* p, vi x) { vst1q_s32(p, x); }
    static vi iset1(int x) { return vdupq_n_s32(x); }
    static vi iadd(vi a, vi b) { return vaddq_s32(a, b); }
    static vi isub(vi a, vi b) { return vsubq_s32(a, b); }
    static vi imin(vi a, vi b) { return vminq_s32(a, b); }
    static vi ixor(vi a, vi b) { return veorq_s32(a, b); }
    static vi izero() { return vdupq_n_s32(0); }
    static vi iblendv(vi a, vi b, mask m) { return vbslq_s32(m, b, a); }
    static vi icmpgt_raw(vi a, vi b) {
        return vreinterpretq_s32_u32(vcgtq_s32(a, b));
    }
    static mask icmpgt(vi a, vi b) { return vcgtq_s32(a, b); }
    static mask icmpeq(vi a, vi b) { return vceqq_s32(a, b); }
    static mask int_to_mask(vi a) { return vreinterpretq_u32_s32(a); }
    static vi mask_to_int(mask m) { return vreinterpretq_s32_u32(m); }
    static mask lane_bits_mask(uint32_t bits) {
        const int32x4_t ladder = {1, 2, 4, 8};
        return icmpgt(vandq_s32(iset1(static_cast<int>(bits)), ladder),
                      izero());
    }
    static mask sign_mask(v a) {
        return vreinterpretq_u32_s32(
            vshrq_n_s32(vreinterpretq_s32_f32(a), 31));
    }
};

template <>
struct VerticalNeonLanes<double> {
    static constexpr int kWidth = 2;
    using Scalar = double;
    using v = float64x2_t;
    using vi = int32x2_t;   // two int32 in a D register, as the AVX2 f64
                            // vocabulary keeps four in an xmm
    using mask = uint64x2_t;

    static mask xor_(mask a, mask b) { return veorq_u64(a, b); }
    static mask and_(mask a, mask b) { return vandq_u64(a, b); }
    static mask or_(mask a, mask b) { return vorrq_u64(a, b); }
    static mask andnot(mask a, mask b) { return vbicq_u64(b, a); }

    static v zero() { return vdupq_n_f64(0.0); }
    static v set1(double x) { return vdupq_n_f64(x); }
    static v load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, v x) { vst1q_f64(p, x); }
    static v blendv(v a, v b, mask m) { return vbslq_f64(m, b, a); }
    static v add(v a, v b) { return vaddq_f64(a, b); }
    static v sub(v a, v b) { return vsubq_f64(a, b); }
    static v mul(v a, v b) { return vmulq_f64(a, b); }
    static v xor_(v a, v b) {
        return vreinterpretq_f64_u64(
            veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static v and_(v a, v b) {
        return vreinterpretq_f64_u64(
            vandq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static v or_(v a, v b) {
        return vreinterpretq_f64_u64(
            vorrq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static v andnot(v a, v b) {
        return vreinterpretq_f64_u64(
            vbicq_u64(vreinterpretq_u64_f64(b), vreinterpretq_u64_f64(a)));
    }
    template <int kPredicate>
    static mask cmp(v a, v b) {
        if constexpr (kPredicate == _CMP_EQ_OQ) {
            return vceqq_f64(a, b);
        } else if constexpr (kPredicate == _CMP_LT_OQ) {
            return vcltq_f64(a, b);
        } else if constexpr (kPredicate == _CMP_LE_OQ) {
            return vcleq_f64(a, b);
        } else {
            static_assert(kPredicate == _CMP_GT_OQ, "unsupported predicate");
            return vcgtq_f64(a, b);
        }
    }
    static int movemask(mask m) {
        return static_cast<int>((vgetq_lane_u64(m, 0) >> 63) |
                                ((vgetq_lane_u64(m, 1) >> 63) << 1));
    }

    static vi iload(const int* p) { return vld1_s32(p); }
    static void istore(int* p, vi x) { vst1_s32(p, x); }
    static vi iset1(int x) { return vdup_n_s32(x); }
    static vi iadd(vi a, vi b) { return vadd_s32(a, b); }
    static vi isub(vi a, vi b) { return vsub_s32(a, b); }
    static vi imin(vi a, vi b) { return vmin_s32(a, b); }
    static vi ixor(vi a, vi b) { return veor_s32(a, b); }
    static vi izero() { return vdup_n_s32(0); }
    static vi iblendv(vi a, vi b, mask m) {
        return vbsl_s32(narrow_mask_u(m), b, a);
    }
    static vi icmpgt_raw(vi a, vi b) {
        return vreinterpret_s32_u32(vcgt_s32(a, b));
    }
    // A 32-bit lane compare widened to the 64-bit value lanes, as the AVX2
    // vocabulary's vpmovsxdq of a 32-bit compare.
    static mask widen(uint32x2_t narrow) {
        return vreinterpretq_u64_s64(
            vmovl_s32(vreinterpret_s32_u32(narrow)));
    }
    static mask icmpgt(vi a, vi b) { return widen(vcgt_s32(a, b)); }
    static mask icmpeq(vi a, vi b) { return widen(vceq_s32(a, b)); }
    static mask int_to_mask(vi a) {
        return vreinterpretq_u64_s64(vmovl_s32(a));
    }
    static uint32x2_t narrow_mask_u(mask m) { return vmovn_u64(m); }
    static vi mask_to_int(mask m) {
        return vreinterpret_s32_u32(narrow_mask_u(m));
    }
    static mask lane_bits_mask(uint32_t bits) {
        const int32x2_t ladder = {1, 2};
        return icmpgt(vand_s32(iset1(static_cast<int>(bits)), ladder),
                      izero());
    }
    static mask sign_mask(v a) {
        return vreinterpretq_u64_s64(
            vshrq_n_s64(vreinterpretq_s64_f64(a), 63));
    }
};
#endif  // LDPC_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON_HPP
