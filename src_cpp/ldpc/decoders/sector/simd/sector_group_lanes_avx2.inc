// simd/sector_group_lanes_avx2.inc
//
// The AVX2 loads and stores of the kernels that put groups in the lanes. A fragment of sector_kernels.inc, inside
// SectorBody.
//
// A chunk is two halves of eight lanes. A gather reads every lane of its half; padding indices are valid by the layout.
// AVX2 has no scatter, so the `live` lanes are stored one by one.

    static gv gather(const float* base, const int* idx) noexcept {
        return _mm256_i32gather_ps(base, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx)), 4);
    }
    static void scatter(float* base, const int* idx, gv x, int live) noexcept {
        alignas(32) float t[8];
        _mm256_store_ps(t, x);
        for (int l = 0; l < live; ++l) base[idx[l]] = t[l];
    }
    static __m256i igather(const std::int32_t* base, const int* idx) noexcept {
        return _mm256_i32gather_epi32(base, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx)), 4);
    }
