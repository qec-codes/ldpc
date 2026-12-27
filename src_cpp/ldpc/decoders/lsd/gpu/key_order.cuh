// gpu/key_order.cuh
//
// The order in which CUDA LSD takes bits, for the minimum of a cluster's
// boundary and for sorted lists alike: the growth key shared with the CPU
// (../shared/lsd_key_order.hpp, NaN last), then the cyclic rank of the bit.

#pragma once
#include <cuda_runtime.h>
#include "../shared/lsd_key_order.hpp"

namespace ldpc::gpu::lsd_detail {
template <class T>
__host__ __device__ bool cheaper(int a, int b, T x, T y, int n, int shift) {
    // Float-to-double promotion is an exact order embedding, but costs device
    // conversions and FP64 comparisons. Compare in T; do not narrow double.
    if (ldpc::lsd_detail::key_cheaper(x, y)) return true;
    if (ldpc::lsd_detail::key_cheaper(y, x)) return false;
    using ::ldpc::lsd_detail::cyclic_rank;
    return cyclic_rank(a, n, shift) < cyclic_rank(b, n, shift);
}
template <class T>
__host__ __device__ bool cheaper(int a, int b, const T* llrs, int n, int shift) {
    return cheaper(a, b, llrs[a], llrs[b], n, shift);
}
} // namespace ldpc::gpu::lsd_detail
