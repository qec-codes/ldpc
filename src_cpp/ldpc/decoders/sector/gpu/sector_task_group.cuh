// gpu/sector_task_group.cuh
//
// SectorTaskGroup, the threads that run one complete path of one shot together: a warp, one whole block, or (2048
// lanes) a cluster of four 512-thread blocks joined through distributed shared memory. It holds their barriers, sums
// and broadcasts.
//
// A task wider than a warp never shares its block with another path.

#pragma once
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>

#include "../../core/gpu/cluster.cuh"

namespace ldpc::gpu {
template<int Width> struct SectorTaskGroup {
    static_assert(Width == 32 || Width == 64 || Width == 128 || Width == 256 || Width == 512);
    static constexpr int width = Width;
    __device__ static int rank() { return int(threadIdx.x) & (Width - 1); }
    // The task a CTA runs (its (shot, path) slot) and the CTA holding a task's shared scratch.
    __device__ static std::size_t task() { return blockIdx.x; }
    template<class T> __device__ static T *leader(T *shared) { return shared; }
    __device__ static void sync() {
        if constexpr (Width == 32) __syncwarp(0xffffffffU);
        else __syncthreads();
    }
    __device__ static bool any(bool value) {
        if constexpr (Width == 32) return __ballot_sync(0xffffffffU, value) != 0;
        else return __syncthreads_or(value) != 0;
    }
    __device__ static bool all(bool value) {
        if constexpr (Width == 32) return __all_sync(0xffffffffU, value);
        else return __syncthreads_and(value) != 0;
    }
    template<class T> __device__ static T broadcast(T value, int source = 0) {
        if constexpr (Width == 32) return __shfl_sync(0xffffffffU, value, source);
        else {
            __shared__ T published;
            if (rank() == source) published = value;
            __syncthreads();
            const T result = published;
            // A later publication cannot overwrite a value another warp is
            // still reading. Calls and their source rank must be uniform.
            __syncthreads();
            return result;
        }
    }
    __device__ static std::uint64_t sum(std::uint64_t value) {
        for (int delta = 16; delta; delta /= 2)
            value += __shfl_down_sync(0xffffffffU, static_cast<unsigned long long>(value), delta);
        if constexpr (Width > 32) {
            __shared__ std::uint64_t partial[Width / 32];
            const int lane = rank();
            if (!(lane & 31)) partial[lane / 32] = value;
            __syncthreads();
            if (!lane) for (int warp = 1; warp < Width / 32; ++warp) value += partial[warp];
            __syncthreads();
        }
        return value; // Only rank zero consumes the complete sum.
    }
};
// A cluster task: lane = CTA rank x 512 + thread. Every primitive's result is
// order-free (booleans, a broadcast, an integer sum), so it equals the CTA
// task's; scratch lives in the leader CTA's shared memory, and each read is
// fenced by cluster barriers as the CTA form fences its own.
template<> struct SectorTaskGroup<2048> {
    static constexpr int width = 2048, block = 512, blocks = width / block;
    __device__ static int rank() {
        return int(shot_cluster().block_rank()) * block + int(threadIdx.x);
    }
    __device__ static std::size_t task() { return blockIdx.x / blocks; }
    template<class T> __device__ static T *leader(T *shared) {
        return shot_cluster().map_shared_rank(shared, 0);
    }
    __device__ static void sync() { shot_cluster().sync(); }
    __device__ static bool any(bool value) {
        __shared__ int partial;
        const int mine = __syncthreads_or(value);
        if (threadIdx.x == 0) partial = mine;
        const auto cluster = shot_cluster();
        cluster.sync();
        int result = 0;
        for (int b = 0; b < blocks; ++b) result |= *cluster.map_shared_rank(&partial, b);
        cluster.sync();
        return result != 0;
    }
    __device__ static bool all(bool value) {
        __shared__ int partial;
        const int mine = __syncthreads_and(value);
        if (threadIdx.x == 0) partial = mine;
        const auto cluster = shot_cluster();
        cluster.sync();
        int result = 1;
        for (int b = 0; b < blocks; ++b) result &= *cluster.map_shared_rank(&partial, b);
        cluster.sync();
        return result != 0;
    }
    template<class T> __device__ static T broadcast(T value, int source = 0) {
        __shared__ T published;
        if (rank() == source) published = value;
        const auto cluster = shot_cluster();
        cluster.sync();
        const T result = *cluster.map_shared_rank(&published, unsigned(source / block));
        cluster.sync();
        return result;
    }
    __device__ static std::uint64_t sum(std::uint64_t value) {
        for (int delta = 16; delta; delta /= 2)
            value += __shfl_down_sync(0xffffffffU, static_cast<unsigned long long>(value), delta);
        __shared__ std::uint64_t partial[block / 32];
        if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = value;
        const auto cluster = shot_cluster();
        cluster.sync();
        if (!rank())
            for (int b = 0; b < blocks; ++b)
                for (int warp = b ? 0 : 1; warp < block / 32; ++warp) value += cluster.map_shared_rank(partial, unsigned(b))[warp];
        cluster.sync();
        return value; // Only rank zero consumes the complete sum.
    }
};
using SectorWarpGroup = SectorTaskGroup<32>;
} // namespace ldpc::gpu
