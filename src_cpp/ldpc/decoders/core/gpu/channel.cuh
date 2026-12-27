// channel.cuh
//
// The device side of the integer channel input (host side: channel.hpp).
#pragma once
#include "device_types.hpp"
namespace ldpc::gpu {
// An integer BP owner's prior quantisation remainder per repair column:
// `residual` holds the double master prior of each column's parent and leaves
// as master - code * step, so posterior + residual restores the master's rank
// distinctions for a floating repair tail. `parents` maps repair columns to BP
// columns; null is the identity.
template <class T>
__global__ void prepare_prior_residual(BpDevicePlan<T> bp, const int* parents,
                                       double* residual, int columns) {
  const int c = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < columns) {
    const int parent = parents ? parents[c] : c;
    const int code = bp.message_bits == 8 ? int(bp.quantized_prior_i8[parent]) : int(bp.quantized_prior[parent]);
    residual[c] -= double(code) * double(bp.dequant_step);
  }
}
}  // namespace ldpc::gpu
