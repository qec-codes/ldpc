// serial_ensemble_i16_exports_avx2.inc
//
// Converts int16 posteriors to float or double and counts the saturated ones, with AVX2. A fragment of
// serial_ensemble_horizontal_i16_kernel.inc, included in its namespace.
//
// The conversion is exact: cvtepi32_ps and cvtepi32_pd widen an int16 without rounding, and `step` is a power of two.
// The vector body, its scalar tail and the baseline loop in serial_ensemble_dispatch.cpp write the same bits. The count
// of saturated values is an entry of its own, because the conversion runs row by row on demand and the count covers the
// whole published block.

namespace {

// One 128-bit half of int16 codes -> eight floats.
inline __m256 dequantise_eight(const std::int16_t* source,
                               __m256 scale) noexcept {
    const __m128i codes =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(source));
    return _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(codes)), scale);
}

// The ceiling test the telemetry counts: |code| == mag_max, as one compare on
// the magnitude.
inline uint32_t saturation_bits_sixteen(I16Vector codes,
                                        I16Vector ceiling) noexcept {
    const I16Vector magnitude = i16v_abs(codes);
    return static_cast<uint32_t>(_mm256_movemask_epi8(
        i16v_cmpeq(magnitude, ceiling)));
}

}  // namespace

void fixed_point_dequantise_avx2(const std::int16_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept {
    const __m256 scale = _mm256_set1_ps(step);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        _mm256_storeu_ps(destination + index,
                         dequantise_eight(source + index, scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<float>(source[index]) * step;
    }
}

void fixed_point_dequantise_avx2(const std::int16_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept {
    const __m256d scale = _mm256_set1_pd(step);
    size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const __m128i codes =
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source + index));
        _mm256_storeu_pd(
            destination + index,
            _mm256_mul_pd(
                _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(codes)), scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<double>(source[index]) * step;
    }
}

uint64_t fixed_point_saturated_count_avx2(const std::int16_t* source,
                                          size_t count) noexcept {
    const I16Vector ceiling = i16v_set1(kFixedPointMagnitudeMax);
    uint64_t saturated = 0;
    size_t index = 0;
    for (; index + 16 <= count; index += 16) {
        const I16Vector codes = _mm256_loadu_si256(
            reinterpret_cast<const I16Vector*>(source + index));
        // Two bytes per matched lane, so the population count is halved.
        saturated += static_cast<uint64_t>(std::popcount(
                         saturation_bits_sixteen(codes, ceiling))) /
                     2U;
    }
    for (; index < count; ++index) {
        const std::int16_t code = source[index];
        if (code == kFixedPointMagnitudeMax ||
            code == -kFixedPointMagnitudeMax) {
            ++saturated;
        }
    }
    return saturated;
}


// The int8 store's boundary (the AVX2 owner): its codes dequantised (an int8
// widens without rounding and `step` is a power of two, so exact as above)
// and its strict signs packed LSB first, eight codes a byte, a bit set where
// the code is <= 0 (the dequantised value's sign). Thirty-two codes per load.
void fixed_point_dequantise_avx2(const std::int8_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept {
    const __m256 scale = _mm256_set1_ps(step);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const __m128i codes =
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source + index));
        _mm256_storeu_ps(destination + index,
                         _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)), scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<float>(source[index]) * step;
    }
}

void fixed_point_dequantise_avx2(const std::int8_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept {
    const __m256d scale = _mm256_set1_pd(step);
    size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        std::int32_t four = 0;
        std::memcpy(&four, source + index, sizeof(four));
        _mm256_storeu_pd(destination + index,
                         _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(four))), scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<double>(source[index]) * step;
    }
}

void pack_nonpositive_avx2(const std::int8_t* source,
                           size_t count,
                           std::uint8_t* packed) noexcept {
    const __m256i one = _mm256_set1_epi8(1);
    size_t index = 0;
    for (; index + 32 <= count; index += 32) {
        const __m256i codes =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + index));
        const auto bits = static_cast<std::uint32_t>(
            _mm256_movemask_epi8(_mm256_cmpgt_epi8(one, codes)));
        std::memcpy(packed + index / 8U, &bits, sizeof(bits));
    }
    for (; index < count; index += 8) {
        std::uint8_t value = 0;
        for (size_t bit = 0; bit < 8 && index + bit < count; ++bit) {
            value |= static_cast<std::uint8_t>((source[index + bit] <= 0 ? 1U : 0U) << bit);
        }
        packed[index / 8U] = value;
    }
}
