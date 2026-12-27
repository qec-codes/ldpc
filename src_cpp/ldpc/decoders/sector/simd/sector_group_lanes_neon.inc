// simd/sector_group_lanes_neon.inc
//
// The NEON loads and stores of the kernels that put groups in the lanes. A
// fragment of sector_kernels.inc, inside SectorBody.
//
// NEON has no gather or scatter, so each lane is one scalar load or store by
// index, and the arithmetic between them uses four float or int32 lanes. Every
// lane of a quarter is read; padding indices are valid by the layout. Only the
// `live` lanes are stored.

    static gv gather(const float* base, const int* idx) noexcept {
        float32x4_t x = vld1q_dup_f32(base + idx[0]);
        x = vld1q_lane_f32(base + idx[1], x, 1);
        x = vld1q_lane_f32(base + idx[2], x, 2);
        return vld1q_lane_f32(base + idx[3], x, 3);
    }
    static void scatter(float* base, const int* idx, gv x, int live) noexcept {
        alignas(16) float t[4];
        vst1q_f32(t, x);
        for (int l = 0; l < live; ++l) base[idx[l]] = t[l];
    }
    static int32x4_t igather(const std::int32_t* base, const int* idx) noexcept {
        int32x4_t x = vld1q_dup_s32(base + idx[0]);
        x = vld1q_lane_s32(base + idx[1], x, 1);
        x = vld1q_lane_s32(base + idx[2], x, 2);
        return vld1q_lane_s32(base + idx[3], x, 3);
    }
