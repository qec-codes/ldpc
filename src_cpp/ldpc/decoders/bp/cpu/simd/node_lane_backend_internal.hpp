// node_lane_backend_internal.hpp
//
// The private parts of the node lane (node_lane_backend.hpp), for its kernels
// for BP's horizontal wave and for the ensemble's int16 vertical wave:
//
//     aligned_lane_storage.hpp   AlignedVector
//     node_lane_layout.hpp       the tile layout, the tiler, the working sets
//                                and the entry of every kernel
//     node_lane_isa_probes.hpp   the checks of what the CPU can run
//
// The ensemble's private header includes the same parts.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_INTERNAL_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_INTERNAL_HPP

#include "node_lane_backend.hpp"
#include "aligned_lane_storage.hpp"
#include "node_lane_layout.hpp"
#include "node_lane_isa_probes.hpp"

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BACKEND_INTERNAL_HPP
