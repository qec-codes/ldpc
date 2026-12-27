// gpu/kernels/bp_history.cuh
//
// The round-minimum LLR history on the device: for each bit, the minimum of its posterior over the completed
// iterations, which a repair may read in place of the last posterior. decoders/core/llr_history.hpp states the rule and
// the hand-off for every backend. The direct decoder keeps a plane of it in the history twins of its kernels
// (bp_decoder.cu); the ensembles have planes of their own.
//
// - The fold comes before the convergence check of the iteration, as on the CPU. The plane of a converged shot is never
//   read.
// - The fold is history_min. Never use fminf or fmin, which do not specify the sign for two equal zeros.
// - The first round stores the posterior, so a fresh plane is never read uninitialised.

#pragma once
#include "../../../core/llr_history.hpp"
#include "bp_device.cuh"
namespace ldpc::gpu {
// A lane folds the bits it strides over (c = lane, lane + width, ...). The last join of a round has published its
// posteriors, so the fold reads them directly. The next round's writes must stay behind the reads of every lane:
// through the vote of the convergence check where one follows, otherwise through the fold's own join (`join`). The join
// of a clustered shot spans the cluster (bp_barrier at the cluster's width).
template <class T>
__device__ __forceinline__ void bp_history_fold(const T* posterior, T* history, int n, int lane, int width,
                                                bool first, bool join) {
    if (first)
        for (int c = lane; c < n; c += width) history[c] = posterior[c];
    else
        for (int c = lane; c < n; c += width) history[c] = history_min(history[c], posterior[c]);
    if (join) bp_barrier(width);
}

// The plane of an integer route holds codes, folded from the round's stored codes in natural column order. It stays in
// global memory even for a staged entry, where it would take the room of the shots that staging is for. Dequantisation
// is non-decreasing and the pipeline's prior residual is constant for a column, so both commute with the minimum
// (llr_history.hpp, integer stores): a failed shot writes this row once, at the exit of the kernel, and the pipeline
// adds the residual as it does to the final posterior.
template <class Code, class T>
__device__ __forceinline__ void bp_history_dequantise(const Code* codes, T* history, int n, T step, int lane,
                                                      int width) {
    for (int c = lane; c < n; c += width) history[c] = T(codes[c]) * step;
}
}  // namespace ldpc::gpu
