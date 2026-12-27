// simd/sector_group_lanes_avx512.inc
//
// The AVX-512 loads and stores of the kernels that put groups in the lanes. A
// fragment of sector_kernels.inc, inside SectorBody.
//
// A chunk is one sixteen-lane vector, read
// whole, padding indices included (the layouts pad them to valid slots): float
// lanes by one gather, code lanes by sixteen loads, which Zen 5 runs faster
// than its microcoded VPGATHERDD. One masked scatter stores only the `live`
// lanes.
    // GCC's unoptimised gather / scatter macros hand the unsigned mask to a
    // signed builtin parameter; both carry the same 16 bits.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
    static gv gather(const float* base, const int* idx) noexcept {
        return _mm512_i32gather_ps(_mm512_loadu_si512(idx), base, 4);
    }
    static void scatter(float* base, const int* idx, gv x, int live) noexcept {
        const __mmask16 m = live >= 16 ? __mmask16(0xFFFF) : __mmask16((1U << live) - 1U);
        _mm512_mask_i32scatter_ps(base, m, _mm512_loadu_si512(idx), x, 4);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    static __m512i igather(const std::int32_t* base, const int* idx) noexcept {
        const auto four = [base](const int* i) {
            const __m128i lo = _mm_insert_epi32(_mm_cvtsi32_si128(base[i[0]]), base[i[1]], 1);
            return _mm_unpacklo_epi64(lo, _mm_insert_epi32(_mm_cvtsi32_si128(base[i[2]]), base[i[3]], 1));
        };
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(four(idx)), four(idx + 4), 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(four(idx + 8)), four(idx + 12), 1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    }
