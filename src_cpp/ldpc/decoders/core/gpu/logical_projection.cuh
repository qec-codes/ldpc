// logical_projection.cuh
//
// Projects a correction to its logical observables on the device, over the sparse rows of L. Every CUDA decoder uses
// it.
//
// The warps of a block share a long row. A new partition must keep the XOR over each row.
#pragma once
#include <cstdint>
namespace ldpc::gpu {
// Collective on a one-dimensional CTA whose size is a positive multiple of 32.
// Synchronises within each warp only; this helper is not a CTA barrier.
// Each complete warp owns an independent row; all lanes enter every shuffle.
// CSR repetitions remain XOR repetitions, including cancellation over GF(2).
// An optional immutable row shift accounts for fixed physical corrections.
// from_top deals the rows from the last warp down, so a caller whose own rows
// fill the first threads overlaps the two; each row keeps one owner either way.
// `hard` indexes a shot's decisions: a byte a column, or a view of packed bits.
template <class Row>
__device__ inline void project_hard_logicals(Row hard, uint8_t* output,
    const int* ptr, const int* ind, int logical_count,
    const uint8_t* shift = nullptr, bool from_top = false) {
  if (!logical_count) return;
  // Short-row matrices use one thread per row.
  // The immutable CSR-size decision is uniform across the whole CTA.
  if (uint64_t(ptr[logical_count] - ptr[0]) <= uint64_t(logical_count) * 32) {
    const int first = from_top ? int(blockDim.x) - 32 - (int(threadIdx.x) & ~31) + (int(threadIdx.x) & 31)
                               : int(threadIdx.x);
    for (int r = first; r < logical_count; r += blockDim.x) {
      uint8_t value = shift ? shift[r] : 0;
      for (int k = ptr[r]; k < ptr[r + 1]; ++k) value ^= hard[ind[k]];
      output[r] = value;
    }
    return;
  }
  const int lane = int(threadIdx.x) & 31;
  const int warps = int(blockDim.x) >> 5;
  const int warp = from_top ? warps - 1 - (int(threadIdx.x) >> 5) : int(threadIdx.x) >> 5;
  for (int r = warp; r < logical_count; r += warps) {
    unsigned value = 0;
    for (int k = ptr[r] + lane; k < ptr[r + 1]; k += 32)
      value ^= hard[ind[k]];
    for (int delta = 16; delta; delta >>= 1)
      value ^= __shfl_down_sync(0xffffffffu, value, delta);
    if (!lane) output[r] = uint8_t(value) ^ (shift ? shift[r] : 0);
  }
}
} // namespace ldpc::gpu
