// gpu/cooperative_merge.cuh
//
// The merge sort of CUDA LSD: the threads of a block merge sorted runs of bit indices until one is left. The caller
// supplies the key order (key_order.cuh) and the collective that joins the threads.

#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace ldpc::gpu::lsd_detail {
// All lanes enter with initialised, disjoint order/scratch buffers. Small runs
// use serial merges; long runs share each output diagonal across the CTA.
// sorted_run is a power-of-two run width already sorted by the caller.
// No key conversion, extra allocation, shared storage or final output copy.
template <class Sync, class Less>
__device__ void cooperative_merge(int*& order, int*& scratch, int count, Less less, size_t sorted_run = 1) {
    const size_t n = size_t(count);
    for (size_t width = sorted_run; width < n; width *= 2) {
        if (width < 32 || n > size_t(blockDim.x - 1) * 2 * width) {
            for (size_t begin = size_t(threadIdx.x) * 2 * width; begin < n;
                 begin += size_t(blockDim.x) * 2 * width) {
                const size_t mid = min(begin + width, n), end = min(begin + 2 * width, n);
                size_t a = begin, b = mid, dest = begin;
                while (a < mid || b < end) {
                    const bool left = b == end || (a < mid && !less(order[b], order[a]));
                    scratch[dest++] = left ? order[a++] : order[b++];
                }
            }
        } else {
            for (size_t dest = threadIdx.x; dest < n; dest += blockDim.x) {
                const size_t begin = dest & ~(2 * width - 1);
                const size_t mid = min(begin + width, n), end = min(begin + 2 * width, n);
                const size_t diagonal = dest - begin, left_count = mid - begin;
                const size_t right_count = end - mid;
                size_t low = diagonal > right_count ? diagonal - right_count : 0;
                size_t high = min(diagonal, left_count);
                while (low < high) {
                    const size_t a = (low + high) / 2, b = diagonal - a;
                    // Equal keys belong to the left run first, as in the
                    // serial stable merge. Bounds precede every source read.
                    if (a < left_count && b && !less(order[mid + b - 1], order[begin + a]))
                        low = a + 1;
                    else
                        high = a;
                }
                const size_t a = begin + low, b = mid + diagonal - low;
                const bool left = b == end || (a < mid && !less(order[b], order[a]));
                scratch[dest] = left ? order[a] : order[b];
            }
        }
        Sync::join();
        int* old = order;
        order = scratch;
        scratch = old;
    }
}
} // namespace ldpc::gpu::lsd_detail
