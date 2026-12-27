// bsimd_spread_lane_bits_neon.inc
//
// Turns one lane's bit of each decision word into a byte, with NEON. A fragment of bp_simd_kernels.inc, included inside
// spread_lane_bits.
//
// Each step takes four 64-bit words: a negative vshl shifts them right by the lane, three narrowing steps make bytes,
// and one 32-bit store writes the four.

    const int64x2_t cnt = vdupq_n_s64(-lane);
    const uint64x2_t one = vdupq_n_u64(1);
    for (; ::ldpc::bp_simd::full_row_block(b, count, 4); b += 4) {
        const uint64x2_t v0 =
            vandq_u64(vshlq_u64(vld1q_u64(words + b), cnt), one);
        const uint64x2_t v1 =
            vandq_u64(vshlq_u64(vld1q_u64(words + b + 2), cnt), one);
        const uint32x4_t d = vcombine_u32(vmovn_u64(v0), vmovn_u64(v1));
        const uint16x4_t h = vmovn_u32(d);
        const uint8x8_t bytes = vmovn_u16(vcombine_u16(h, vdup_n_u16(0)));
        const uint32_t four = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
        std::memcpy(out + b, &four, 4);
    }
