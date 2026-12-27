// node_lane_vocabulary.hpp
//
// The names that every horizontal vector route shares: the schedule flags of a
// HorizontalBatchInput, HorizontalBackendKind (which kernel ran), the
// capability record, and the number of lanes of every kernel for each message
// size. Nothing here depends on compiler flags.
//
// A part of node_lane_backend.hpp; the ensemble's serial_ensemble_backend.hpp
// includes it directly. Append a new kernel at the end of
// HorizontalBackendKind, because recorded integers must keep their meaning, and
// add its lanes to the widths.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_VOCABULARY_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_VOCABULARY_HPP

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_simd {

// Raw schedule flags of the cross-shot ABI. Zero means no refill;
// kScheduleRefill enables refill. The ensemble always sets kScheduleRefill,
// and the parity suites drive both states through this raw ABI in one
// process. Bits 0, 2, 3 and 4 are unassigned and stay unassigned: a flag added
// to this set takes a fresh bit, so a recorded integer never changes its
// meaning. Each flag below names its bit, and kScheduleFlagsPacked (zero) is
// the no-refill state the parity suites drive.
inline constexpr uint32_t kScheduleRefill = 1U << 1U;

// kScheduleVerticalReferenceSummary: test only. The vertical AVX2 object keeps
// its row summaries with the slow reference rule (V2: full masked rebuild after
// every changed edge) instead of the default incremental top-3 prefix (V1);
// exact by construction, an independent second oracle for V1, much slower,
// reachable only through this raw-ABI bit. Bit 5 because bit 4 is
// unassigned (an alias would make one recorded integer mean two
// things).
inline constexpr uint32_t kScheduleVerticalReferenceSummary = 1U << 5U;

// kScheduleAsyncCohort: the call is partitioned as an asynchronous member
// cohort (one worker stream per (member, coarse shot block)). Contract:
// SerialEnsembleExecutionPolicy::AsyncMemberCohort. At this ABI it is
// an execution partition (it composes with kScheduleRefill
// unchanged). It is not state-neutral (a
// non-candidate's raw `iterations` may overshoot the final cutoff) while the
// finaliser's payload is unchanged. Work-counter carve-out: with
// this bit set active_lane_iterations, tile_iterations and
// post_cutoff_member_rounds are opt-in telemetry (see the counter block of
// HorizontalBatchReport in serial_ensemble_backend.hpp), so the one work statement is
// one-sided (every member converged or completed at least the final cutoff).
// Bit 6.
inline constexpr uint32_t kScheduleAsyncCohort = 1U << 6U;

// kScheduleArrival: under kScheduleAsyncCohort, the shared per-shot cutoff is
// the arrival rule (`member_cutoff='arrival'`) instead of the complete-round
// order statistic: each convergence takes the shot's next ticket, tickets
// below `correction_limit` are the shot's candidates, and the K-th ticket
// stops every other member of the shot at its next round. On a batch-one
// member team of two or more workers (the member-parallel node lane and the
// int16 teams) it is the same rule on the team's member pace
// (detail::MemberPace); the single-worker entries ignore it. Timing-dependent
// by construction, so no parity cell sets it. Bit 7.
inline constexpr uint32_t kScheduleArrival = 1U << 7U;

// kScheduleRoundMinimumHistory: the cross-shot span stream keeps members 0
// and 1's round-minimum planes (core/llr_history.hpp) in a per-worker tile,
// folded after every completed round, and the compact retirement payload
// hands a failed lane's plane where it would hand its final posterior row
// (`llr_history='round_minimum'`). Floating and int16 lanes (whose plane
// holds codes) under an in-engine finaliser that asks for the compact payload
// only; the driver refuses it anywhere else. Bit 8.
inline constexpr uint32_t kScheduleRoundMinimumHistory = 1U << 8U;

inline constexpr uint32_t kScheduleFlagsPacked = 0U;
inline constexpr uint32_t kScheduleFlagsPackedRefill = kScheduleRefill;

// Additive enumerators are appended so a recorded integer never changes
// meaning.
enum class HorizontalBackendKind {
    Scalar,
    Avx2,
    Neon,
    Avx512,
    // A lane is a check row of one commuting wave of a single
    // member's own permutation, not a shot. Reachable only at shot_count == 1
    // and only through the documented adoption policy (node_lane_policy.hpp). Never
    // returned by horizontal_selected_backend_kind(), which answers the
    // cross-shot width question.
    Avx512NodeLane,
    // The same node-as-lane geometry at the same sixteen lanes, run
    // by the 256-bit objects (f32, int16 and int8). A process or a
    // decoder capped away from AVX-512 has a node lane by them. A
    // separate name, because a route witness must say which object
    // ran: an AVX2 kernel is never reported as an AVX-512 one.
    Avx2NodeLane,
    // The same node-as-lane geometry on AArch64: four f32, two f64, eight int16 or
    // four int8 check rows of one commuting wave per 128-bit register. A separate
    // name for the same reason: the witness names the object that ran.
    NeonNodeLane,
};

struct HorizontalBackendCapabilities {
    bool avx2_compiled = false;
    bool avx2_runtime = false;
    bool neon_compiled = false;
    bool neon_runtime = false;
    // AVX-512: the width-16 cross-shot object. avx512_runtime additionally
    // requires the OS to have enabled opmask and ZMM state
    // in XCR0 beside the CPUID feature bits.
    bool avx512_compiled = false;
    bool avx512_runtime = false;
};

// Vector width policy (runtime). ISA selection is output-neutral (every backend
// is byte-identical to the scalar oracle), so a width can only change speed,
// work counters and the reported backend. The process
// default on x86 is width 8; AVX-512 is not the
// process default, because widening the
// tile does not widen the supply of simultaneously undecoded shots, so a
// width-16 tile idles proportionally more lanes and the two effects nearly
// cancel. Objects are admitted through the typed LDPC_SIMD_BACKEND process cap
// only.
inline constexpr size_t kHorizontalVectorWidthAvx2 = 8;
inline constexpr size_t kHorizontalVectorWidthAvx512 = 16;

// The same two registers at eight bytes per lane. A width is a register width
// divided by the scalar size, so the f64 route carries half the shots per
// tile and its occupancy model reads the same way at half the numbers.
inline constexpr size_t kHorizontalVectorWidthAvx2F64 = 4;
inline constexpr size_t kHorizontalVectorWidthAvx512F64 = 8;

// The same two registers at two bytes per lane: the opt-in int16 message
// store. The AVX2 object carries sixteen shots and the AVX-512BW twin carries
// thirty-two; both instantiate the same dense span-stream body.
inline constexpr size_t kHorizontalVectorWidthAvx2I16 = 16;
inline constexpr size_t kHorizontalVectorWidthAvx512I16 = 32;
// The NEON node-lane widths: one 128-bit register of nodes per precision.
inline constexpr size_t kHorizontalVectorWidthNeon = 4;
inline constexpr size_t kHorizontalVectorWidthNeonF64 = 2;
// The NEON cross-shot int16 width: eight shots per 128-bit register.
inline constexpr size_t kHorizontalVectorWidthNeonI16 = 8;

// Each slot in a padded layout issues width positions. The last position may equal INT_MAX.
inline constexpr bool lane_positions_fit(std::size_t slots, std::size_t width) noexcept {
    return width && slots <= (static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U) / width;
}

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_VOCABULARY_HPP
