// i16_lane_vector_avx2.hpp
//
// The AVX2 part of i16_lane_vector.hpp, which includes it inside its namespace.

#ifndef LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX2_HPP
#define LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX2_HPP

using I16Vector = __m256i;
using I16Mask = __m256i;
static constexpr int kI16CrossShotWidth = 16;
static constexpr HorizontalBackendKind kI16CrossShotBackend =
    HorizontalBackendKind::Avx2;
static constexpr std::uint32_t kI16AllLaneBits = 0xffffU;

[[nodiscard]] static inline I16Vector i16v_zero() noexcept {
    return _mm256_setzero_si256();
}

[[nodiscard]] static inline I16Vector i16v_set1(short value) noexcept {
    return _mm256_set1_epi16(value);
}

[[nodiscard]] static inline I16Mask i16m_lane(
    std::uint32_t bits) noexcept {
    // Isolated selector bits avoid a signed compare on lane 15's 0x8000.
    const I16Vector lane_bits = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        256, 512, 1024, 2048, 4096, 8192, 16384,
        static_cast<short>(0x8000));
    const I16Vector selected = _mm256_and_si256(
        _mm256_set1_epi16(static_cast<short>(bits)), lane_bits);
    return _mm256_cmpeq_epi16(selected, lane_bits);
}

[[nodiscard]] static inline I16Mask i16m_none() noexcept {
    return _mm256_setzero_si256();
}

[[nodiscard]] static inline I16Vector i16v_from_mask(I16Mask mask) noexcept {
    return mask;
}

[[nodiscard]] static inline I16Mask i16m_from_vector(
    I16Vector value) noexcept {
    return value;
}

[[nodiscard]] static inline I16Vector i16v_load(
    const I16Vector* ptr) noexcept {
    return _mm256_load_si256(ptr);
}

static inline void i16v_store(I16Vector* ptr, I16Vector value) noexcept {
    _mm256_store_si256(ptr, value);
}

[[nodiscard]] static inline I16Vector i16v_xor(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_xor_si256(left, right);
}

[[nodiscard]] static inline I16Mask i16m_and(I16Mask left,
                                              I16Mask right) noexcept {
    return _mm256_and_si256(left, right);
}

[[nodiscard]] static inline I16Mask i16m_andnot(I16Mask left,
                                                 I16Mask right) noexcept {
    return _mm256_andnot_si256(left, right);
}

[[nodiscard]] static inline I16Mask i16m_or(I16Mask left,
                                             I16Mask right) noexcept {
    return _mm256_or_si256(left, right);
}

[[nodiscard]] static inline I16Mask i16m_xor(I16Mask left,
                                              I16Mask right) noexcept {
    return _mm256_xor_si256(left, right);
}

[[nodiscard]] static inline I16Vector i16v_blend(I16Vector left,
                                                  I16Vector right,
                                                  I16Mask mask) noexcept {
    return _mm256_blendv_epi8(left, right, mask);
}

[[nodiscard]] static inline I16Mask i16v_cmpeq(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_cmpeq_epi16(left, right);
}

[[nodiscard]] static inline I16Mask i16v_cmpgt(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_cmpgt_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_abs(I16Vector value) noexcept {
    return _mm256_abs_epi16(value);
}

[[nodiscard]] static inline I16Vector i16v_add(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_add_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_sub(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_sub_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_adds(I16Vector left,
                                                 I16Vector right) noexcept {
    return _mm256_adds_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_subs(I16Vector left,
                                                 I16Vector right) noexcept {
    return _mm256_subs_epi16(left, right);
}

// The AVX2 spelling of fp_adddelta()'s one-saturation rule
// (bp_fixed_point.hpp). The pack interleaves 128-bit halves, so restore the lane order.
[[nodiscard]] static inline I16Vector i16v_adddelta_wide(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const __m256i lo = _mm256_add_epi32(
        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(posterior)),
        _mm256_sub_epi32(
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(new_c2b)),
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(old_c2b))));
    const __m256i hi = _mm256_add_epi32(
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(posterior, 1)),
        _mm256_sub_epi32(
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(new_c2b, 1)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(old_c2b, 1))));
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
}

[[nodiscard]] static inline I16Vector i16v_adddelta(
    I16Vector posterior,
    I16Vector new_c2b,
    I16Vector old_c2b) noexcept {
    const I16Vector delta = _mm256_subs_epi16(new_c2b, old_c2b);
    const I16Vector wrapped = _mm256_sub_epi16(new_c2b, old_c2b);
    const I16Vector overflow = _mm256_xor_si256(delta, wrapped);
    const I16Vector updated =
        _mm256_testz_si256(overflow, overflow) != 0
            ? _mm256_adds_epi16(posterior, delta)
            : i16v_adddelta_wide(posterior, new_c2b, old_c2b);
    return _mm256_max_epi16(
        updated,
        _mm256_set1_epi16(static_cast<short>(-kFixedPointMagnitudeMax)));
}

[[nodiscard]] static inline I16Vector i16v_min(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_min_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_max(I16Vector left,
                                                I16Vector right) noexcept {
    return _mm256_max_epi16(left, right);
}

[[nodiscard]] static inline I16Vector i16v_mulhrs(I16Vector left,
                                                   I16Vector right) noexcept {
    return _mm256_mulhrs_epi16(left, right);
}

[[nodiscard]] static inline std::uint32_t i16m_bits(I16Mask mask) noexcept {
    const __m128i packed = _mm_packs_epi16(_mm256_castsi256_si128(mask),
                                           _mm256_extracti128_si256(mask, 1));
    return static_cast<std::uint32_t>(
        static_cast<unsigned>(_mm_movemask_epi8(packed)));
}

template <typename Link>
[[nodiscard]] static inline I16Vector staged_words(const std::int16_t* words, const Link* p) noexcept {
    return staged_sixteen(words, p);
}

#endif  // LDPC_BP_CPU_SIMD_I16_LANE_VECTOR_AVX2_HPP
