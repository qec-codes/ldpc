// bsimd_spread_lane_bits_avx512.inc
//
// Turns one lane's bit of each decision word into a byte, with AVX-512. A fragment of bp_simd_kernels.inc, included
// inside spread_lane_bits.

    const __m128i cnt = _mm_cvtsi32_si128(lane);
    const __m512i one = _mm512_set1_epi64(1);
    for (; ::ldpc::bp_simd::full_row_block(b, count, 8); b += 8) {
        __m512i v = _mm512_loadu_si512(
            reinterpret_cast<const void*>(words + b));
        v = _mm512_and_si512(_mm512_srl_epi64(v, cnt), one);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + b),
                         _mm512_cvtepi64_epi8(v));
    }
