// node_lane_backend.hpp
//
// The node lane: one shot of one update order with several check rows in the
// vector lanes (sixteen on x86, on AArch64 four float32 or eight int16 rows),
// chosen so that no two share a column. BP's horizontal wave
// (horizontal_wave.hpp) and the ensemble's drivers for one shot run the same
// kernels, serial_ensemble_nodelane_*.cpp in this directory. This header
// gathers its public parts:
//
//     node_lane_vocabulary.hpp   schedule flags, backend kinds, capability
//                                record, vector widths
//     node_lane_batch_input.hpp  HorizontalBatchInput, the input of every
//                                horizontal route
//     node_lane_policy.hpp       whether a layout is worth running, and why not
//     node_lane_entry.hpp        capability checks and the float32 round
//
// - The ensemble's serial_ensemble_backend.hpp includes the same parts one by
//   one. Nothing here may include an ensemble header.
// - The capability checks, the round entry, the policy, the tiler and the CPU
//   checks are defined in the ensemble's serial_ensemble_dispatch.cpp. Keep
//   them there: its drivers inline them, and a unit of their own would change
//   the compiled code.
// - The namespace is ldpc::ensemble_simd, shared with the ensemble's own
//   declarations.
// - No intrinsic type may appear in these headers, so that the layout is the
//   same in every build.
//
// A new declaration goes into the part of its concern. A new part is added here
// and, if the ensemble needs it, in the ensemble's header.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_HPP

// The shared arithmetic headers first, in the order the ensemble's boundary
// reaches them, then the parts in their declaration order.
#include "../../../../runtime/backend_registry.hpp"
#include "../../shared/bp_fixed_point.hpp"

#include "node_lane_vocabulary.hpp"
#include "node_lane_batch_input.hpp"
#include "node_lane_policy.hpp"
#include "node_lane_entry.hpp"

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_HPP
