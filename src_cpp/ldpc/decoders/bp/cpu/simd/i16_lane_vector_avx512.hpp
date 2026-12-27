// i16_lane_vector_avx512.hpp
//
// The AVX-512 part of i16_lane_vector.hpp, which includes it inside its
// namespace.

#ifndef LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX512_HPP
#define LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX512_HPP

using I16Vector = __m512i;
using I16Mask = __mmask32;
static constexpr int kI16CrossShotWidth = 32;
static constexpr HorizontalBackendKind kI16CrossShotBackend =
    HorizontalBackendKind::Avx512;
static constexpr std::uint32_t kI16AllLaneBits =
    std::numeric_limits<std::uint32_t>::max();

[[nodiscard]] static inline I16Vector i16v_zero() noexcept {
    return _mm512_setzero_si512();
}

[[nodiscard]] static inline I16Vector i16v_set1(short value) noexcept {
    return _mm512_set1_epi16(value);
}

[[nodiscard]] static inline I16Mask i16m_lane(
    std::uint32_t bits) noexcept {
    return static_cast<I16Mask>(bits);
}

[[nodiscard]] static inline I16Mask i16m_none() noexcept {
    return I16Mask{0};
}

[[nodiscard]] static inline I16Vector i16v_from_mask(I16Mask mask) noexcept {
    return _mm512_movm_epi16(mask);
}

[[nodiscard]] static inline I16Mask i16m_from_vector(
    I16Vector value) noexcept {
    return _mm512_movepi16_mask(value);
}

[[nodiscard]] static inline I16Vector i16v_load(
    const I16Vector* ptr) noexcept {
    return _mm512_load_si512(ptr);
}

static inline void i16v_store(I16Vector* ptr, I16Vector value) noexcept {
    _mm512_store_si512(ptr, value);
}

[[nodiscard]] static inline I16Vector i16v_xor(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_xor_si512(left, right);
}

[[nodiscard]] static inline I16Mask i16m_and(I16Mask left,
                                              I16Mask right) noexcept {
    return static_cast<I16Mask>(left & right);
}

[[nodiscard]] static inline I16Mask i16m_andnot(I16Mask left,
                                                 I16Mask right) noexcept {
    return static_cast<I16Mask>(~left & right);
}

[[nodiscard]] static inline I16Mask i16m_or(I16Mask left,
                                             I16Mask right) noexcept {
    return static_cast<I16Mask>(left | right);
}

[[nodiscard]] static inline I16Mask i16m_xor(I16Mask left,
                                              I16Mask right) noexcept {
    return static_cast<I16Mask>(left ^ right);
}

[[nodiscard]] static inline I16Vector i16v_blend(I16Vector left,
                                                  I16Vector right,
                                                  I16Mask mask) noexcept {
    return _mm512_mask_blend_epi16(mask, left, right);
}

[[nodiscard]] static inline I16Mask i16v_cmpeq(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_cmpeq_epi16_mask(left, right);
}

[[nodiscard]] static inline I16Mask i16v_cmpgt(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_cmpgt_epi16_mask(left, right);
}

[[nodiscard]] static inline I16Vector i16v_abs(I16Vector value) noexcept {
    return _mm512_abs_epi16(value);
}

[[nodiscard]] static inline I16Vector i16v_add(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_add_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_sub(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_sub_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_adds(I16Vector left,
                                                 I16Vector right) noexcept {
    return _mm512_adds_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_subs(I16Vector left,
                                                 I16Vector right) noexcept {
    return _mm512_subs_epi16(left, right);
}

// Match fp_adddelta(): one wide `posterior + new_c2b - old_c2b`
// expression and one final saturation. Usually `new_c2b - old_c2b` fits in
// int16, in which case one native saturating add is exact. Widen only a
// register containing a genuine subtract overflow; nested saturated
// subtract/add is not equivalent when the posterior cancels that overflow.
[[nodiscard]] static inline I16Vector i16v_adddelta_wide(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const __m256i posterior_lo = _mm512_castsi512_si256(posterior);
    const __m256i new_lo = _mm512_castsi512_si256(new_c2b);
    const __m256i old_lo = _mm512_castsi512_si256(old_c2b);
    const __m256i posterior_hi = _mm512_extracti64x4_epi64(posterior, 1);
    const __m256i new_hi = _mm512_extracti64x4_epi64(new_c2b, 1);
    const __m256i old_hi = _mm512_extracti64x4_epi64(old_c2b, 1);
    const __m512i lo = _mm512_add_epi32(
        _mm512_cvtepi16_epi32(posterior_lo),
        _mm512_sub_epi32(_mm512_cvtepi16_epi32(new_lo),
                         _mm512_cvtepi16_epi32(old_lo)));
    const __m512i hi = _mm512_add_epi32(
        _mm512_cvtepi16_epi32(posterior_hi),
        _mm512_sub_epi32(_mm512_cvtepi16_epi32(new_hi),
                         _mm512_cvtepi16_epi32(old_hi)));
    const __m256i packed_lo = _mm512_cvtsepi32_epi16(lo);
    const __m256i packed_hi = _mm512_cvtsepi32_epi16(hi);
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(packed_lo), packed_hi, 1);
}

[[nodiscard]] static inline I16Vector i16v_adddelta(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const I16Vector delta = _mm512_subs_epi16(new_c2b, old_c2b);
    const I16Vector wrapped = _mm512_sub_epi16(new_c2b, old_c2b);
    const I16Mask overflow =
        _mm512_cmp_epi16_mask(delta, wrapped, _MM_CMPINT_NE);
    const I16Vector updated =
        overflow == 0 ? _mm512_adds_epi16(posterior, delta)
                      : i16v_adddelta_wide(posterior, new_c2b, old_c2b);
    return _mm512_max_epi16(
        updated,
        _mm512_set1_epi16(static_cast<short>(-kFixedPointMagnitudeMax)));
}

[[nodiscard]] static inline I16Vector i16v_min(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_min_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_max(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm512_max_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_mulhrs(I16Vector left,
                                                   I16Vector right) noexcept {
    return _mm512_mulhrs_epi16(left, right);
}

[[nodiscard]] static inline std::uint32_t i16m_bits(I16Mask mask) noexcept {
    return static_cast<std::uint32_t>(mask);
}

template <typename Link>
[[nodiscard]] static inline I16Vector staged_words(const std::int16_t* words, const Link* p) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(staged_sixteen(words, p)), staged_sixteen(words, p + 16), 1);
}

#endif  // LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX512_HPP
