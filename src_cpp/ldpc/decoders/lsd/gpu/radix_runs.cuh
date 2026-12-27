// gpu/radix_runs.cuh
//
// The first step of the CUDA LSD sort: it cuts the bits into tiles and sorts
// each by LLR with a stable radix sort. The input is in cyclic-rank order, so
// equal keys keep that order. cooperative_merge.cuh then merges the tiles. The
// scratch belongs to one block.

#pragma once
#include <cub/block/block_load.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdint>
#include "../shared/lsd_key_order.hpp"

namespace ldpc::gpu::lsd_detail {
// The shared order's integer image (signed zeros tied, NaN keys last).
template <class T> using RadixBits = ::ldpc::lsd_detail::KeyBits<T>;
template <class T> __device__ RadixBits<T> radix_key(T value) {
    return ::ldpc::lsd_detail::key_bits(value);
}
__host__ __device__ inline int cyclic_bit(int rank, int n, int shift) {
    return rank < shift ? n - (shift - rank) : rank - shift;
}
template <class T> struct CyclicLlr {
    const T* llrs;
    int n, shift;
    __host__ __device__ T operator()(int rank) const {
        return llrs[cyclic_bit(rank, n, shift)];
    }
};
template <class T, int Threads, int Items = 4>
__device__ void radix_runs(int* order, int n, const T* llrs, int shift) {
    using Load = cub::BlockLoad<T, Threads, Items, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using Sort = cub::BlockRadixSort<RadixBits<T>, Threads, Items, int>;
    __shared__ union Storage {
        typename Load::TempStorage load;
        typename Sort::TempStorage sort;
    } temp;
    constexpr int tile = Threads * Items;
    // size_t keeps the final partial-tile increment valid for every int shape.
    for (size_t begin = 0; begin < size_t(n); begin += tile) {
        const int count = int(min(size_t(tile), size_t(n) - begin));
        const auto input = thrust::make_transform_iterator(
            thrust::make_counting_iterator(int(begin)), CyclicLlr<T>{llrs, n, shift});
        T values[Items]; RadixBits<T> keys[Items]; int indices[Items];
        Load(temp.load).Load(input, values, count, T(0));
        __syncthreads(); // End the load lease before radix uses the same bytes.
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int pos = int(threadIdx.x) * Items + i;
            keys[i] = pos < count ? radix_key(values[i]) : ~RadixBits<T>(0);
            indices[i] = pos < count ? cyclic_bit(int(begin) + pos, n, shift) : -1;
        }
        // Input is in global cyclic-rank order. Stability supplies ties, and
        // valid NaNs precede the padded tail even in an all-NaN partial tile.
        Sort(temp.sort).SortBlockedToStriped(keys, indices);
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int pos = int(threadIdx.x) + i * Threads;
            if (pos < count) order[begin + pos] = indices[i];
        }
        __syncthreads(); // Publish the run and end the sort lease.
    }
}
} // namespace ldpc::gpu::lsd_detail
