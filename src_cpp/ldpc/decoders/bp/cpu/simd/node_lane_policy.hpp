// node_lane_policy.hpp
//
// Decides whether the node lane is worth running for a layout: the limits on
// the mean size of a wave and on padding, as exact fractions, the reasons for a
// refusal, the shape that a layout reports, and horizontal_node_lane_policy().
// BP's horizontal wave and the ensemble use this one function.
//
// A part of node_lane_backend.hpp; the ensemble's serial_ensemble_backend.hpp
// includes it directly. The function is defined in
// serial_ensemble_dispatch.cpp. A new precision passes its own limit in
// HorizontalNodeLanePolicyInput and does not add a second policy.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_POLICY_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_POLICY_HPP

#include "node_lane_vocabulary.hpp"

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd {

// Batch-one node-as-lane backend. At batch one there is
// one shot, so the shot-per-lane backends have nothing to fill a tile with;
// this object fills it from the other axis: sixteen check rows of one
// commuting wave of a single member's own permutation share one register.
// Byte-neutral because rows inside a wave are pairwise column-disjoint, so
// they touch disjoint posterior and c2b words and commute exactly with no
// reassociation; the member's trace is unchanged. Consequences: the
// gather/scatter is conflict-free (vscatterdps needs no conflict detection);
// ragged degrees are masked, so a wave costs max-degree slots and the padding
// is the whole cost model; sorting a wave by descending degree before tiling
// is mandatory. Adoption policy, all four clauses required: a compatible
// node-lane object compiled and usable; shot_count == 1; mean commuting wave
// at least twice the vector width; post-degree-sort lane padding at most
// kNodeLanePaddingCeiling. These geometry clauses apply at the selected
// object's width; a free permutation is subject to the same checks.
inline constexpr size_t kNodeLaneMeanWaveWidthMultiple = 2;

// Padding ceiling as an exact rational so the gate is integer arithmetic and
// cannot drift with the compiler's floating-point model.
inline constexpr size_t kNodeLanePaddingCeilingNumerator = 13;
inline constexpr size_t kNodeLanePaddingCeilingDenominator = 10;

// Int16 uses its own padding ceiling and mean-wave waiver because it
// competes against the integer member round. The two constants are set
// together, against that round.
inline constexpr size_t kNodeLaneI16PaddingCeilingNumerator = 37;
inline constexpr size_t kNodeLaneI16PaddingCeilingDenominator = 20;

// The x86 f32 objects' row-length ceiling, a clause of its own. The AVX2
// object (serial_ensemble_nodelane_avx2.cpp) runs each eight-row half of a
// tile through both passes, so between an edge's gather in pass one and its
// lane store in pass two it keeps eight rows' posterior lines live: about
// 8 x mean-degree cache lines, which fits a 48 KiB L1D up to a mean check-row
// degree of 96. The edge-as-lane row it replaces keeps one row's lines live
// and amortises its lane reduction over a longer row the longer the row is,
// so past that point the edge row wins. The ceiling sits where the L1
// argument puts it. The
// ensemble's zmm object keeps sixteen rows' lines live and
// takes the same ceiling: superdense d9 (mean degree 196) runs the edge
// row, a d13 surface code (63) the node lane.
// Integer form of `total_edges <= ceiling x total_units`; zero waives the
// clause, which every other object passes.
inline constexpr size_t kNodeLaneAvx2MeanRowDegreeCeiling = 96;

// The int16 node lane's row-length ceiling, taken where the int16 member team
// runs its rows on the word-lane edge-row object (serial_ensemble_edge_i16.hpp):
// the same 96, for the same reason as the f32 objects'; a tile keeps sixteen
// rows' posterior lines live between its two passes, while the edge row keeps
// one row's and fills every word lane of its register however long the row is.
// Without an edge-row tier (a scalar cap, `node_lane_mode=Off`) the int16 node
// lane keeps only its padding rule.
inline constexpr size_t kNodeLaneI16MeanRowDegreeCeiling = 96;

// Stable decline reasons, reported through
// HorizontalNodeLanePolicyDecision::decline_reason (thrown word for word by
// run_horizontal_batch_node_lane_f32() for the capability and batch-one
// clauses). In the ensemble they surface on
// SerialEnsembleCounters::node_lane_decline_reason, not auto_fallback_reason
// (which carries the cross-shot route's own declines).
inline constexpr const char* kNodeLaneNotCompiledReason =
    "no batch-one node-lane SIMD object was compiled for this architecture";
// Published for both causes the runtime probe folds together: a CPU without
// the ISA and a process whose LDPC_SIMD_BACKEND cap withholds it.
inline constexpr const char* kNodeLaneNoRuntimeReason =
    "the required SIMD ISA is unavailable to the node-lane backend in this "
    "process (the CPU lacks it or LDPC_SIMD_BACKEND caps it)";
inline constexpr const char* kNodeLaneNotBatchOneReason =
    "the node-lane backend requires exactly one shot";
inline constexpr const char* kNodeLaneShapeReason =
    "the node-lane graph or member shape is ineligible";
inline constexpr const char* kNodeLaneMeanWaveReason =
    "the mean commuting wave is below twice the vector width";
inline constexpr const char* kNodeLanePaddingReason =
    "post-degree-sort node-lane padding exceeds the adoption ceiling";
inline constexpr const char* kNodeLaneRowDegreeReason =
    "the mean check-row degree exceeds the f32 node lane's measured "
    "ceiling";
// The int16 store's sentence for the same clause: its alternative is
// the member team's word-lane edge row, and its ceiling is
// the f32 objects' (kNodeLaneI16MeanRowDegreeCeiling).
inline constexpr const char* kNodeLaneI16RowDegreeReason =
    "the mean check-row degree exceeds the int16 node lane's row-length "
    "ceiling, taken from the f32 node lane's measured one";
inline constexpr const char* kNodeLaneDisabledReason =
    "the batch-one node-lane backend is disabled by configuration";
// The kernel reports convergence at the round boundary and does not implement
// the opt-in checkpoint policy, so a configuration asking for it declines.
inline constexpr const char* kNodeLaneCheckpointPolicyReason =
    "the node-lane backend does not implement the opt-in checkpoint policy";
// The int16 node-lane object's own capability sentences. They are separate
// from the two above because the int16 objects ask for other ISAs than the
// f32 object (AVX-512BW/VL or AVX2 on x86, NEON on AArch64), so a build or a
// CPU can perfectly well carry one and not the other, and a configuration
// told "no AVX-512" when the machine has AVX-512 would send the reader looking
// in the wrong place.
inline constexpr const char* kNodeLaneI16NotCompiledReason =
    "no batch-one int16 node-lane SIMD object was compiled for this "
    "architecture";
// Named the way the f32 twin is (kNodeLaneNoRuntimeReason): the probe behind
// this sentence folds the process cap into the CPU answer, so a capped
// process on a capable host reaches it too.
inline constexpr const char* kNodeLaneI16NoRuntimeReason =
    "no int16 node-lane SIMD ISA (AVX-512BW/VL, AVX2 or NEON) is available "
    "to the int16 node-lane backend in this process (the CPU lacks it or "
    "LDPC_SIMD_BACKEND caps it)";

// Structural facts measured from the member orders themselves. Everything the
// policy reads is a function of construction-time inputs (graph + member
// orders + width), so a caller may evaluate it once and cache the answer; the
// ensemble does exactly that.
// Lane occupancy of a prepared node-lane layout set, per round, summed over
// members, computed before anything is built. A function of the layouts
// alone: the kernel issues one full register per tile per edge slot, so
// `issued` is what it does every round, `live` the lanes that carried an
// edge, and the loss splits into `padding` (lanes of a sub-width tail tile: a
// wave whose row count is not a multiple of the width) and `degree_tail` (a
// real row that ran out of edges before its tile's widest row, a row
// retired early from the slot loop). Tiles with no edge slot are skipped as
// the kernel skips them. Computed on demand under the statistics gate;
// nothing per shot.
struct NodeLaneOccupancy {
    uint64_t issued = 0;
    uint64_t live = 0;
    uint64_t padding = 0;
    uint64_t degree_tail = 0;
    // A cohort's occupancy is its members' summed, and every lane object sums
    // it the same way; written once here so the three scratch classes cannot
    // drift.
    void add(const NodeLaneOccupancy& other) noexcept {
        issued += other.issued;
        live += other.live;
        padding += other.padding;
        degree_tail += other.degree_tail;
    }
};

struct HorizontalNodeLaneShape {
    // Summed over members: commuting waves, padded lane slots, real edges.
    size_t total_waves = 0;
    size_t total_padded_lanes = 0;
    size_t total_edges = 0;
    size_t total_units = 0;
    // The true median over every member's every wave
    // pooled. The adoption model prices the mean (a total over a count), which
    // is a different number and a different question: a cohort with one
    // enormous wave and many tiny ones has a comfortable mean and a hopeless
    // median. The route policy's layer-geometry input
    // exists to see that, so it is measured.
    size_t median_units = 0;
};

struct HorizontalNodeLanePolicyInput {
    bool compiled = false;
    bool runtime_available = false;
    bool enabled = true;
    size_t shot_count = 0;
    size_t member_count = 0;
    size_t check_count = 0;
    size_t vector_width = kHorizontalVectorWidthAvx512;
    HorizontalNodeLaneShape shape;
    // The two clauses as rationals, defaulted to the float32 rule. The gate is
    // the same integer arithmetic whichever pair is supplied; the int16 caller
    // passes its own ceiling and waives the mean-wave clause, because
    // the alternative it is priced against is a different kernel (see
    // kNodeLaneI16PaddingCeilingNumerator). A zero denominator on either pair
    // waives that clause.
    size_t mean_wave_width_multiple = kNodeLaneMeanWaveWidthMultiple;
    size_t mean_wave_denominator = 1;
    size_t padding_ceiling_numerator = kNodeLanePaddingCeilingNumerator;
    size_t padding_ceiling_denominator = kNodeLanePaddingCeilingDenominator;
    // The largest mean check-row degree (total_edges / total_units) the
    // object that would run admits; zero waives the clause. The ensemble's
    // x86 f32 objects and the direct device's 256-bit one set it
    // (kNodeLaneAvx2MeanRowDegreeCeiling).
    size_t mean_row_degree_ceiling = 0;
};

struct HorizontalNodeLanePolicyDecision {
    bool adopt = false;
    // Reported for provenance; the gates themselves are integer.
    double mean_wave_size = 0.0;
    double lane_padding = 0.0;
    const char* decline_reason = "";
};

// Pure function of the input; no CPUID, no allocation, no ordering.
HorizontalNodeLanePolicyDecision horizontal_node_lane_policy(
    const HorizontalNodeLanePolicyInput& input) noexcept;

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_POLICY_HPP
