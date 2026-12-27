// i16_lane_vector_neon.hpp
//
// The NEON part of i16_lane_vector.hpp, which includes it inside its namespace:
// eight int16 lanes in a 128-bit register.

#ifndef LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_NEON_HPP
#define LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_NEON_HPP

// The AArch64 vocabulary: eight int16 lanes per 128-bit register, a value
// mask (all-ones or zero per lane) exactly as the AVX2 vocabulary keeps one.
// Same operation set, same semantics per operation: vabsq_s16 wraps -32768
// as _mm256_abs_epi16 does, the saturating pack in adddelta_wide is the same
// saturation as vpackssdw, and vqrdmulhq_s16 rounds as vpmulhrsw does for
// every operand this store multiplies (the Q15 normalisation is never
// -32768, the one operand pair on which the two differ).
using I16Vector = int16x8_t;
using I16Mask = uint16x8_t;
inline constexpr int kI16CrossShotWidth = 8;
inline constexpr HorizontalBackendKind kI16CrossShotBackend =
    HorizontalBackendKind::Neon;
inline constexpr std::uint32_t kI16AllLaneBits = 0xffU;

[[nodiscard]] static inline I16Vector i16v_zero() noexcept {
    return vdupq_n_s16(0);
}

[[nodiscard]] static inline I16Vector i16v_set1(short value) noexcept {
    return vdupq_n_s16(value);
}

[[nodiscard]] static inline uint16x8_t i16_lane_weights() noexcept {
    const uint16x8_t weights = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    return weights;
}

[[nodiscard]] static inline I16Mask i16m_lane(
    std::uint32_t bits) noexcept {
    const uint16x8_t weights = i16_lane_weights();
    return vceqq_u16(
        vandq_u16(vdupq_n_u16(static_cast<std::uint16_t>(bits)), weights),
        weights);
}

[[nodiscard]] static inline I16Mask i16m_none() noexcept {
    return vdupq_n_u16(0);
}

[[nodiscard]] static inline I16Vector i16v_from_mask(I16Mask mask) noexcept {
    return vreinterpretq_s16_u16(mask);
}

[[nodiscard]] static inline I16Mask i16m_from_vector(
    I16Vector value) noexcept {
    return vreinterpretq_u16_s16(value);
}

[[nodiscard]] static inline I16Vector i16v_load(
    const I16Vector* ptr) noexcept {
    return vld1q_s16(reinterpret_cast<const std::int16_t*>(ptr));
}

static inline void i16v_store(I16Vector* ptr, I16Vector value) noexcept {
    vst1q_s16(reinterpret_cast<std::int16_t*>(ptr), value);
}

[[nodiscard]] static inline I16Vector i16v_xor(I16Vector left,
                                                I16Vector right) noexcept {
    return veorq_s16(left, right);
}

[[nodiscard]] static inline I16Mask i16m_and(I16Mask left,
                                              I16Mask right) noexcept {
    return vandq_u16(left, right);
}

// ~left & right, the operand order of _mm256_andnot_si256.
[[nodiscard]] static inline I16Mask i16m_andnot(I16Mask left,
                                                 I16Mask right) noexcept {
    return vbicq_u16(right, left);
}

[[nodiscard]] static inline I16Mask i16m_or(I16Mask left,
                                             I16Mask right) noexcept {
    return vorrq_u16(left, right);
}

[[nodiscard]] static inline I16Mask i16m_xor(I16Mask left,
                                              I16Mask right) noexcept {
    return veorq_u16(left, right);
}

// `right` where the mask lane is set, `left` elsewhere: the operand order of
// _mm256_blendv_epi8(left, right, mask).
[[nodiscard]] static inline I16Vector i16v_blend(I16Vector left,
                                                  I16Vector right,
                                                  I16Mask mask) noexcept {
    return vbslq_s16(mask, right, left);
}

[[nodiscard]] static inline I16Mask i16v_cmpeq(I16Vector left,
                                                I16Vector right) noexcept {
    return vceqq_s16(left, right);
}

[[nodiscard]] static inline I16Mask i16v_cmpgt(I16Vector left,
                                                I16Vector right) noexcept {
    return vcgtq_s16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_abs(I16Vector value) noexcept {
    return vabsq_s16(value);
}

// Sums and differences wrap by definition, so they are taken on the unsigned lanes.
[[nodiscard]] static inline I16Vector i16v_add(I16Vector left,
                                                I16Vector right) noexcept {
    return vreinterpretq_s16_u16(vaddq_u16(vreinterpretq_u16_s16(left), vreinterpretq_u16_s16(right)));
}

[[nodiscard]] static inline I16Vector i16v_sub(I16Vector left,
                                                I16Vector right) noexcept {
    return vreinterpretq_s16_u16(vsubq_u16(vreinterpretq_u16_s16(left), vreinterpretq_u16_s16(right)));
}

[[nodiscard]] static inline I16Vector i16v_adds(I16Vector left,
                                                 I16Vector right) noexcept {
    return vqaddq_s16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_subs(I16Vector left,
                                                 I16Vector right) noexcept {
    return vqsubq_s16(left, right);
}

// The difference can exceed a word even when the updated posterior fits.
// The node scatter consumes the two halves directly in its int32 staging.
[[nodiscard]] static inline int32x4x2_t i16v_adddelta_sums(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const int32x4_t lo = vsubl_s16(vget_low_s16(new_c2b), vget_low_s16(old_c2b));
    const int32x4_t hi = vsubl_high_s16(new_c2b, old_c2b);
    return {{vaddw_s16(lo, vget_low_s16(posterior)), vaddw_high_s16(hi, posterior)}};
}

[[nodiscard]] static inline I16Vector i16v_adddelta_wide(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const auto sums = i16v_adddelta_sums(posterior, new_c2b, old_c2b);
    return vcombine_s16(vqmovn_s32(sums.val[0]), vqmovn_s32(sums.val[1]));
}

[[nodiscard]] static inline I16Vector i16v_adddelta(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const I16Vector delta = vqsubq_s16(new_c2b, old_c2b);
    const I16Vector wrapped = i16v_sub(new_c2b, old_c2b);
    const uint16x8_t overflow =
        vreinterpretq_u16_s16(veorq_s16(delta, wrapped));
    const I16Vector updated =
        vmaxvq_u16(overflow) == 0U
            ? vqaddq_s16(posterior, delta)
            : i16v_adddelta_wide(posterior, new_c2b, old_c2b);
    return vmaxq_s16(
        updated,
        vdupq_n_s16(static_cast<short>(-kFixedPointMagnitudeMax)));
}

[[nodiscard]] static inline I16Vector i16v_min(I16Vector left,
                                                I16Vector right) noexcept {
    return vminq_s16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_max(I16Vector left,
                                                I16Vector right) noexcept {
    return vmaxq_s16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_mulhrs(I16Vector left,
                                                   I16Vector right) noexcept {
    return vqrdmulhq_s16(left, right);
}

[[nodiscard]] static inline std::uint32_t i16m_bits(I16Mask mask) noexcept {
    return vaddvq_u16(vandq_u16(mask, i16_lane_weights()));
}

#endif  // LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_NEON_HPP
