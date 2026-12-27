// bsimd_spread_lane_bits_avx2.inc
//
// Turns one lane's bit of each decision word into a byte, with AVX2. A fragment of bp_simd_kernels.inc, included inside
// spread_lane_bits.

    const __m128i cnt = _mm_cvtsi32_si128(lane);
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i dword_sel = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    const __m128i byte_sel = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1,
                                           -1, -1, -1, -1, -1, -1, -1);
    for (; ::ldpc::bp_simd::full_row_block(b, count, 4); b += 4) {
        __m256i v = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(words + b));
        v = _mm256_and_si256(_mm256_srl_epi64(v, cnt), one);
        const __m256i d = _mm256_permutevar8x32_epi32(v, dword_sel);
        const __m128i packed =
            _mm_shuffle_epi8(_mm256_castsi256_si128(d), byte_sel);
        uint32_t four = static_cast<uint32_t>(_mm_cvtsi128_si32(packed));
        std::memcpy(out + b, &four, 4);
    }
