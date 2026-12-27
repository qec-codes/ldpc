// gpu/kernels/cutoff.cuh
//
// The cutoff of the CUDA ensemble: min(budget, the round in which the K-th member converged), as
// SerialScheduleEnsemble<T> has it on the CPU. A warp finds it together. The members' live bound (publish_member_bound)
// and the finaliser both use it.
//
// - The caller must supply all 32 lanes: the search uses ballots and shuffles over the full warp.
// - candidate_teams, the finaliser's gate, is also compiled for the host, so that a test can check a boundary that the
//   output does not show.

#pragma once

#include "../../../../core/platform.hpp"

namespace ldpc::ensemble_gpu_detail {
// The candidate teams' gate: the join's warps share an admitted candidate in
// teams only where the block has at least two warps a member, decided from the
// cohort before any rank scan, and only where a candidate is live; otherwise a
// warp takes a candidate. Both rules publish the same bytes.
LDPC_HOST_DEVICE constexpr bool candidate_teams(int warps, int members, int live) {
  return live && warps >= 2 * members;
}
// All 32 lanes participate; lane l holds the values of members l, l + 32, ...
// Missing or unconverged members supply the budget; clamping before selection
// implements min(budget, K-th convergence round). This is the same selection
// for live atomic snapshots and joined finalisers.
template<bool GeneralK, int Slots>
__device__ __forceinline__ int warp_cutoff_round(const int (&value)[Slots], int limit, int budget) {
  if constexpr (!GeneralK) {
    int least = value[0];
    for (int slot = 1; slot < Slots; ++slot) least = min(least, value[slot]);
    for (int offset = 16; offset; offset /= 2)
      least = min(least, __shfl_down_sync(0xffffffffu, least, offset));
    return __shfl_sync(0xffffffffu, least, 0);
  } else {
    // Select: only bits present in the bounded round domain
    // need a ballot. All lanes keep the same candidate sets and residual rank.
    unsigned candidates[Slots];
    for (int slot = 0; slot < Slots; ++slot) candidates[slot] = 0xffffffffu;
    for (unsigned bit = budget ? 1u << (31 - __clz(unsigned(budget))) : 0;
         bit; bit >>= 1) {
      unsigned lower[Slots];
      int count = 0;
      for (int slot = 0; slot < Slots; ++slot) {
        lower[slot] = candidates[slot] &
            __ballot_sync(0xffffffffu, (unsigned(value[slot]) & bit) == 0);
        count += __popc(lower[slot]);
      }
      int remaining = 0;
      for (int slot = 0; slot < Slots; ++slot) {
        if (limit <= count) candidates[slot] = lower[slot];
        else candidates[slot] &= ~lower[slot];
        remaining += __popc(candidates[slot]);
      }
      if (limit > count) limit -= count;
      if (remaining == 1) break;
    }
    for (int slot = 0; slot < Slots; ++slot)
      if (candidates[slot])
        return __shfl_sync(0xffffffffu, value[slot], __ffs(candidates[slot]) - 1);
    return budget;
  }
}
template<bool GeneralK>
__device__ __forceinline__ int warp_cutoff_round(int value, int limit, int budget) {
  const int values[1] = {value};
  return warp_cutoff_round<GeneralK, 1>(values, limit, budget);
}
} // namespace ldpc::ensemble_gpu_detail
