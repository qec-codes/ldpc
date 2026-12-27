// simd/sector_phi_neon.inc
//
// The NEON operations of phi: PhiOps over four float lanes. A fragment of sector_phi.inc.

template <>
struct PhiOps<::ldpc::bpsimd::VLanes<float>> {
    using v = float32x4_t;
    using mask = uint32x4_t;
    static v set(float x) noexcept { return vdupq_n_f32(x); }
    static v mul(v a, v b) noexcept { return vmulq_f32(a, b); }
    static v add(v a, v b) noexcept { return vaddq_f32(a, b); }
    static v sub(v a, v b) noexcept { return vsubq_f32(a, b); }
    static v div(v a, v b) noexcept { return vdivq_f32(a, b); }
    static v fma(v a, v b, v c) noexcept { return vfmaq_f32(c, a, b); }
    static v vmin(v a, v b) noexcept { return vminq_f32(a, b); }
    static v vmax(v a, v b) noexcept { return vmaxq_f32(a, b); }
    static v nearest(v a) noexcept { return vrndnq_f32(a); }
    static v pow2(v n) noexcept {
        const int32x4_t i = vcvtq_s32_f32(n);
        return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(i, vdupq_n_s32(127)), 23));
    }
    static v exponent(v y) noexcept {
        const uint32x4_t b = vreinterpretq_u32_f32(y);
        const int32x4_t e = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(b, 23), vdupq_n_u32(0xFFU)));
        return vcvtq_f32_s32(vsubq_s32(e, vdupq_n_s32(126)));
    }
    static v mantissa(v y) noexcept {
        const uint32x4_t b = vreinterpretq_u32_f32(y);
        return vreinterpretq_f32_u32(vorrq_u32(vandq_u32(b, vdupq_n_u32(0x807FFFFFU)), vdupq_n_u32(0x3F000000U)));
    }
    static mask lt(v a, v b) noexcept { return vcltq_f32(a, b); }
    static v blend(mask m, v a, v b) noexcept { return vbslq_f32(m, b, a); }
};
