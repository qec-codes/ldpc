// serial_ensemble_i16_exports_neon.inc
//
// serial_ensemble_i16_exports_avx2.inc with NEON: four values a register to float, two to double, and eight for the
// count of saturated values. A fragment of serial_ensemble_horizontal_i16_kernel.inc, included in its namespace.

void fixed_point_dequantise_neon(const std::int16_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept {
    const float32x4_t scale = vdupq_n_f32(step);
    size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const int16x4_t codes = vld1_s16(source + index);
        vst1q_f32(destination + index,
                  vmulq_f32(vcvtq_f32_s32(vmovl_s16(codes)), scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<float>(source[index]) * step;
    }
}

void fixed_point_dequantise_neon(const std::int16_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept {
    const float64x2_t scale = vdupq_n_f64(step);
    size_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const int32x4_t codes = vmovl_s16(vld1_s16(source + index));
        vst1q_f64(destination + index,
                  vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(codes))),
                            scale));
        vst1q_f64(destination + index + 2,
                  vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_high_s32(codes))),
                            scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<double>(source[index]) * step;
    }
}

uint64_t fixed_point_saturated_count_neon(const std::int16_t* source,
                                          size_t count) noexcept {
    const I16Vector ceiling = i16v_set1(kFixedPointMagnitudeMax);
    uint64_t saturated = 0;
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const I16Vector codes = vld1q_s16(source + index);
        const uint16x8_t hit = vceqq_s16(vabsq_s16(codes), ceiling);
        saturated += vaddvq_u16(vshrq_n_u16(hit, 15));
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

// The int8 store's boundary (the AArch64 twins of the AVX2 forms): eight codes
// per dequantising step, sixteen per packing step, each element the scalar
// expression.
void fixed_point_dequantise_neon(const std::int8_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept {
    const float32x4_t scale = vdupq_n_f32(step);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const int16x8_t codes = vmovl_s8(vld1_s8(source + index));
        vst1q_f32(destination + index,
                  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes))), scale));
        vst1q_f32(destination + index + 4,
                  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(codes))), scale));
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<float>(source[index]) * step;
    }
}

void fixed_point_dequantise_neon(const std::int8_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept {
    const float64x2_t scale = vdupq_n_f64(step);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const int16x8_t codes = vmovl_s8(vld1_s8(source + index));
        const int32x4_t halves[2] = {vmovl_s16(vget_low_s16(codes)), vmovl_s16(vget_high_s16(codes))};
        for (size_t half = 0; half < 2; ++half) {
            vst1q_f64(destination + index + 4 * half,
                      vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_low_s32(halves[half]))), scale));
            vst1q_f64(destination + index + 4 * half + 2,
                      vmulq_f64(vcvtq_f64_s64(vmovl_s32(vget_high_s32(halves[half]))), scale));
        }
    }
    for (; index < count; ++index) {
        destination[index] = static_cast<double>(source[index]) * step;
    }
}

void pack_nonpositive_neon(const std::int8_t* source,
                           size_t count,
                           std::uint8_t* packed) noexcept {
    static const std::uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                              1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t weights = vld1q_u8(kWeights);
    size_t index = 0;
    for (; index + 16 <= count; index += 16) {
        const uint8x16_t flags =
            vandq_u8(vcleq_s8(vld1q_s8(source + index), vdupq_n_s8(0)), weights);
        packed[index / 8U] = vaddv_u8(vget_low_u8(flags));
        packed[index / 8U + 1U] = vaddv_u8(vget_high_u8(flags));
    }
    for (; index < count; index += 8) {
        std::uint8_t value = 0;
        for (size_t bit = 0; bit < 8 && index + bit < count; ++bit) {
            value |= static_cast<std::uint8_t>((source[index + bit] <= 0 ? 1U : 0U) << bit);
        }
        packed[index / 8U] = value;
    }
}
