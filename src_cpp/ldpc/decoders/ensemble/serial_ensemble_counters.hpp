// serial_ensemble_counters.hpp
//
// What an ensemble reports about a call: SerialEnsembleBackend (the executor
// that ran) with its widths, SerialEnsembleCounters, and the two functions that
// combine the workers' records, merge_worker_counters for the counts and
// adopt_worker_backend_provenance for the executor. The composed pipelines
// combine their first-stage clones with the same functions.
//
// - Append enumerators and counter fields; never reorder them. A recorded
//   integer must keep its meaning.
// - A new counter is combined in merge_worker_counters(), or noted there as not
//   combined, in the same change.
// - A new executor adds an enumerator and its row in the width map.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_COUNTERS_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_COUNTERS_HPP

#include "../bp/cpu/bp_decoder.hpp"
#include "../core/path_capacity.hpp"
#include "serial_ensemble_options.hpp"
#include "simd/serial_ensemble_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

namespace ldpc {

// Additive enumerators are appended so a recorded integer never changes
// meaning. On ensemble-owned routes Avx512 is the 512-bit cross-shot object:
// width 16 at float32 and width 32 at int16. On a maintained-member route
// (the M=1 bypass or a scalar/member-team fallback), the same backend values
// name an executor that actually ran within a shot: the horizontal edge
// object (f32 AVX2/W8 or NEON/W4, f64 AVX2/W4).
// Which cross-shot object a SIMD request resolves to is the runtime width
// policy in runtime/backend_registry.cpp, and is output-neutral within one
// message precision either way.
enum class SerialEnsembleBackend {
    Scalar,
    Avx2,
    Neon,
    Avx512,
    // The batch-one node-as-lane width-16 object: a lane is a check
    // row of one commuting wave of a single member's own
    // permutation. Reported only for the calls that
    // actually ran it; never returned by serial_ensemble_selected_backend(),
    // which answers the cross-shot width question.
    Avx512NodeLane,
    // The 256-bit f32, int16 and int8 twins of the object above: same geometry,
    // same sixteen lanes, same published bytes, reported separately so a
    // capped process's witness names the object it actually ran.
    Avx2NodeLane,
    // The AArch64 twin: four f32, two f64, eight int16 or four int8 lanes
    // per 128-bit register, under its own name for the same reason.
    NeonNodeLane,
};

// The plain ISA an executor's report names: AVX-512, AVX2 or NEON, and
// Scalar for the scalar body and for the node-lane kinds (whose callers
// publish those under their own names).
inline SerialEnsembleBackend serial_ensemble_plain_backend(
    ensemble_simd::HorizontalBackendKind kind) noexcept {
    switch (kind) {
        case ensemble_simd::HorizontalBackendKind::Avx512:
            return SerialEnsembleBackend::Avx512;
        case ensemble_simd::HorizontalBackendKind::Avx2:
            return SerialEnsembleBackend::Avx2;
        case ensemble_simd::HorizontalBackendKind::Neon:
            return SerialEnsembleBackend::Neon;
        case ensemble_simd::HorizontalBackendKind::Avx512NodeLane:
        case ensemble_simd::HorizontalBackendKind::Avx2NodeLane:
        case ensemble_simd::HorizontalBackendKind::NeonNodeLane:
        case ensemble_simd::HorizontalBackendKind::Scalar:
            break;
    }
    return SerialEnsembleBackend::Scalar;
}

// The backend a SIMD request resolves to on this build and CPU, and its lane
// count. Both are reported: the width policy is a runtime
// decision (ensemble_simd::horizontal_selected_backend_kind()) and every
// backend is byte-identical, so a caller must never branch on which one ran.
inline SerialEnsembleBackend serial_ensemble_selected_backend() noexcept {
    return serial_ensemble_plain_backend(
        ensemble_simd::horizontal_selected_backend_kind());
}

// The cross-shot backend a call that tiles at `vector_width` lanes really
// executes. On this route the width is the ISA (there is one object per
// (ISA, scalar type) and the driver runs the one the call's width names), so
// a call the width policy widened must publish the wider object's name.
// serial_ensemble_selected_backend() answers the other question, what a
// caller that prices no width of its own gets, and would name AVX2 for a call
// that ran AVX-512.
inline SerialEnsembleBackend serial_ensemble_backend_for_width(
    size_t vector_width, size_t scalar_bytes) noexcept {
    const SerialEnsembleBackend selected = serial_ensemble_selected_backend();
    if (selected != SerialEnsembleBackend::Avx2 &&
        selected != SerialEnsembleBackend::Avx512) {
        return selected;
    }
    const size_t widest =
        scalar_bytes == sizeof(double)
            ? ensemble_simd::kHorizontalVectorWidthAvx512F64
            : ensemble_simd::kHorizontalVectorWidthAvx512;
    return vector_width >= widest ? SerialEnsembleBackend::Avx512
                                  : SerialEnsembleBackend::Avx2;
}

// The int16 cross-shot backend a forced call really executed. Its lane count
// is twice the float32 one at either ISA, so the generic helper above cannot
// infer this mapping from `sizeof(T)`: T remains the decoder's float type
// while only the message store is integer.
inline SerialEnsembleBackend serial_ensemble_int16_backend_for_width(
    size_t vector_width) noexcept {
    return vector_width >= ensemble_simd::kHorizontalVectorWidthAvx512I16
               ? SerialEnsembleBackend::Avx512
           : vector_width == ensemble_simd::kHorizontalVectorWidthNeonI16
               ? SerialEnsembleBackend::Neon
               : SerialEnsembleBackend::Avx2;
}

// The backend an any-axis SIMD request resolves to by process default.
// Not the function above: that one answers the all-horizontal
// width question, and the two routes' defaults are separate decisions. The
// width-8 vertical object is this route's default wherever it is usable, and
// the AVX-512 opt-in lever does not move it; a call reaches the width-16
// vertical object only by pricing itself into it, which is what
// serial_ensemble_any_axis_backend_for_width() below publishes.
inline SerialEnsembleBackend
serial_ensemble_any_axis_selected_backend() noexcept {
    switch (ensemble_simd::any_axis_selected_backend_kind()) {
        case ensemble_simd::HorizontalBackendKind::Avx2:
            return SerialEnsembleBackend::Avx2;
        case ensemble_simd::HorizontalBackendKind::Avx512:
            return SerialEnsembleBackend::Avx512;
        case ensemble_simd::HorizontalBackendKind::Neon:
            return SerialEnsembleBackend::Neon;
        default:
            break;
    }
    return SerialEnsembleBackend::Scalar;
}

// The vertical cross-shot object a call that tiles at `vector_width` lanes
// really executes: the any-axis twin of serial_ensemble_backend_for_width().
// On this route too the width is the ISA: there is one vertical object per
// ISA and the driver runs the one the call's width names.
inline SerialEnsembleBackend serial_ensemble_any_axis_backend_for_width(
    size_t vector_width,
    // The lane's own byte count. The width alone does not name the ISA: a lane
    // is a shot, so the same AVX-512 register holds sixteen float32 shots or
    // eight float64 ones, and a width-8 call is the wide object at f64 while
    // it is the narrow one at f32. Asking with the lane bytes is how the
    // published name stays the object that ran.
    size_t scalar_bytes = sizeof(float)) noexcept {
    const SerialEnsembleBackend selected =
        serial_ensemble_any_axis_selected_backend();
    if (selected == SerialEnsembleBackend::Scalar ||
        selected == SerialEnsembleBackend::Neon) {
        // One object at one width: the answer is the name.
        return selected;
    }
    const size_t lanes_per_zmm =
        ensemble_simd::kHorizontalVectorWidthAvx512 * sizeof(float) /
        (scalar_bytes == 0 ? sizeof(float) : scalar_bytes);
    return vector_width >= lanes_per_zmm ? SerialEnsembleBackend::Avx512
                                         : SerialEnsembleBackend::Avx2;
}

struct SerialEnsembleCounters {
    uint64_t adopted_shots = 0;
    // Compacted nonzero-syndrome SIMD tiles (sum over chunks of
    // ceil(chunk_nonzero / width)). Partition-dependent: never comparable
    // across thread counts or builds whose chunk sizing differs.
    uint64_t dense_tiles = 0;
    // Executed vector iterations: the number of complete iterations the
    // kernel ran over a lane group. This is the quantity lane refill reduces,
    // and under refill a worker streams its whole span through one
    // lane group, so it is not "rounds x tiles".
    // Partition-dependent for the same reason dense_tiles is.
    uint64_t tile_iterations = 0;
    // Sum over (shot, member) of executed BP iterations. Invariant under refill,
    // packing and chunk partition at a fixed member processing order,
    // compaction membership and member schedule (the one partition-stable
    // work counter); not invariant under a processing-order change nor across
    // the member-major and round-major families.
    uint64_t active_lane_iterations = 0;
    // Lane re-seed events: (shot, member) pairs that
    // entered a lane at a complete-round boundary.
    // Zero in every non-refill schedule, and partition-dependent like
    // tile_iterations. Diagnostic: it prices the refill overhead against
    // the rounds it saved.
    uint64_t refill_events = 0;
    uint64_t zero_syndrome_fastpath_shots = 0;
    // The one-scan observable: how many times this call decided "is this
    // shot's syndrome all zero?" by reading syndrome bytes. Every ensemble
    // route classifies each shot exactly once (the batch boundary does it
    // in the same pass that validates the rows, and hands the answer to the
    // policy, the cross-shot compaction, the backends and the finaliser), so
    // this equals the call's shot count on scalar, Force, Auto, the
    // asynchronous cohort, the member team and the node-lane route alike.
    // Statistics-gated like every other work counter.
    //
    // The one-member bypass is exempt, and every counter in this struct is
    // exempt with it: that object is a maintained BpDecoder bypass. It
    // runs no member loop, no selection and no proof, so it reports
    // zeros here, which is why `zero_syndrome_fastpath_shots` and
    // this counter are both
    // 0 for such a call, zero shot or not. The single shot is still
    // classified once (the bypass hands its own answer to the maintained
    // decoder); the batch bypass delegates the whole call, and the maintained
    // decoder classifies each row once itself. A one-member `Force` object is
    // not that bypass (it owns a member set and runs the ensemble's own
    // routes), so it reports its work like every other count.
    uint64_t zero_classification_shot_scans = 0;
    uint64_t scalar_fallback_shots = 0;
    uint64_t bp_success_shots = 0;
    uint64_t all_members_failed_shots = 0;
    // Actual full-N writes to SerialScheduleEnsemble::output_ on
    // multi-member routes. Logical-only calls must report zero; composed
    // physical pipelines count BP-success rows but not rows a repair solver
    // overwrites. The maintained one-member bypass is exempt with every other
    // ensemble counter: its maintained BP engine may retain the intrinsic
    // full-N hard-decision state needed for convergence and syndrome checks.
    // Statistics-gated.
    uint64_t physical_output_rows_materialised = 0;
    // Member-processing-order waste metric, read out of the shared finaliser
    // on every route at no hot-loop cost: `total_member_rounds` is the sum
    // over members of executed rounds; `post_cutoff_member_rounds` the sum of
    // rounds strictly past the shot's canonical cutoff R (what an
    // oracle-optimal visit order would not have done, an upper bound on any
    // static order's saving). Processing-order dependent by design.
    uint64_t total_member_rounds = 0;
    uint64_t post_cutoff_member_rounds = 0;
    // Policy diagnostics, zero in every default configuration.
    // `serial_step_early_stops`:
    // (shot, member) pairs that stop mid-iteration under
    // convergence_check = EveryLayer (a stop on the final wave is not
    // counted).
    uint64_t serial_step_early_stops = 0;
    // Integer message stores only, and purely
    // observational. Both are zero at the default
    // float precision.
    //
    // `quantised_prior_saturations` is a configuration property, counted once
    // when the channel priors are quantised: how many of the N priors clipped
    // to the format's magnitude ceiling. `saturated_member_posteriors` is a
    // batch property, counted at the member-posterior boundary the
    // dequantisation already walks: how many (shot, member, bit) posteriors
    // sat at +/-mag_max. Counting inside the round body would put a compare
    // and a horizontal reduction on the hot edge loop; this measures the same
    // saturation on the walk the format has to pay anyway. The census is
    // telemetry and is priced as telemetry: the boundary has a counted
    // conversion and an uncounted one, and a call that collects no statistics
    // runs the uncounted one and issues no ceiling compare at all.
    //
    // It counts the block its own route produced, which below
    // correction_limit = member_count is not the same block on both routes:
    // the per-shot loop stops every member at the K-th proven round, while
    // the cross-shot route runs each member to its own convergence and the
    // K admission restores that member's records without rewinding its
    // posterior row. Nothing published reads the row (the finaliser selects
    // among converged members, and the two routes' corrections, iterations
    // and selected members are identical at every K), so this census is the
    // one number the two routes may report differently, and the cross-shot
    // one is the larger.
    //
    // Under AsyncMemberCohort it is not reproducible between identical calls
    // below correction_limit = member_count, for the reason
    // post_cutoff_member_rounds is not: a member that has not converged when
    // the shot's cutoff is proven retires at the round its stream next
    // observes the shared cutoff, which is a matter of timing, and its
    // exported row is the one counted. No published byte reads that row (a
    // member past the proven cutoff is never a candidate), the tally runs
    // after the cohort's join, and at correction_limit = member_count no
    // member retires on another's cutoff and the count is repeatable.
    uint64_t quantised_prior_saturations = 0;
    uint64_t saturated_member_posteriors = 0;
    // The int8 store's round-minimum planes at the ceiling, the same kind of
    // census: how many (failed shot, member 0 or 1, bit) plane codes a
    // failed shot handed to the repair sat at +/-mag_max, counted at the
    // hand-off; zero at every other store and under llr_history = Final.
    // Observational telemetry, under collect_statistics.
    uint64_t saturated_history_codes = 0;
    // The rank-preserving prior quantiser's record, also a configuration
    // property counted once with the quantisation. `prior_rank_groups` is how
    // many identical-column groups carried more than one distinct float
    // prior; `prior_rank_collisions` how many adjacent distinct priors the
    // nearest-value rule failed to separate: the defect the split repairs,
    // and the number to look at when an integer run loses accuracy on a
    // degenerate graph; `prior_rank_groups_adjusted` /
    // `prior_rank_bits_adjusted` how many groups and bits actually received a
    // moved code. All four are zero at a float precision, and zero on a
    // matrix with no structurally identical columns.
    uint64_t prior_rank_groups = 0;
    uint64_t prior_rank_collisions = 0;
    uint64_t prior_rank_groups_adjusted = 0;
    uint64_t prior_rank_bits_adjusted = 0;
    // The executed partition record of the cross-shot path (and, for the two
    // worker fields, the batch-one member-parallel node-lane route).
    // Partition-dependent like `dense_tiles`, a "work" field.
    // `horizontal_chunk_capacity()` says what a chunk may hold; these
    // say what the batch executed:
    //   executed_chunks       chunks run through the cross-shot backend (zero
    //                         on non-SIMD calls); ungated provenance, like
    //                         `selected_backend`: a statistics-off call
    //                         reports the partition it ran (1 = the whole
    //                         batch in one chunk);
    //   executed_chunk_shots  each executed chunk's shot count in order
    //                         (statistics on only; then size
    //                         `executed_chunks`, all but the last equal to the
    //                         capacity);
    //   effective_workers     maximum over chunks of the worker count actually
    //                         partitioned by (after the thread/OpenMP/
    //                         physical-core/tile min-chain);
    //   effective_workers_min minimum of the same (usually the batch tail).
    // The WorkerFloor starvation signature is `effective_workers` below the
    // request on a full chunk. The batch-one node-lane team publishes the
    // derived `min(execution_worker_count, member_count)` in both worker
    // fields (comparable across runs; `executed_chunks` stays zero), with
    // `collect_statistics` on; a non-zero count beside `selected_backend =
    // Avx512NodeLane` separates the composed route from the single-worker one.
    // The scalar member team publishes the same derived width, which is the
    // only observable of the batch-one default
    // `min(omp_get_max_threads(), hardware worker budget, M)`: see
    // resolve_member_team_threads(); it is a property of the call, so a shot
    // that team answers algebraically publishes it too.
    uint64_t executed_chunks = 0;
    // Of those chunks, how many ran with a caller-supplied bit-packed mirror
    // on the `syndromes_packed` ABI: it answers whether the packed
    // buffer reached the driver, since the mirror changes no output
    // byte. Partition-dependent (it counts chunks); a "work" field.
    uint64_t packed_syndrome_chunks = 0;
    std::vector<uint64_t> executed_chunk_shots;
    int effective_workers = 0;
    int effective_workers_min = 0;
    SerialEnsembleBackend selected_backend = SerialEnsembleBackend::Scalar;
    int selected_vector_width = 1;
    // The authoritative statement of this field. Every other site
    // (`serial_ensemble_options.hpp`'s two enumerators, the binding docs)
    // states the same rule scoped to one request
    // and points here.
    //
    // This field names the executor that ran the call; `execution_policy` is
    // the request.
    //   * `AsyncMemberCohort` is gated: the partition, the worker floor, the
    //     nesting rule and the residency ceiling can each refuse it: the
    //     cohort publishes `AsyncMemberCohort`, the route it declines to
    //     publishes `ShotParallel`, and its batch-one delegate publishes
    //     `PathParallelLatency`.
    //   * Every call the batch-one member team runs publishes
    //     `PathParallelLatency`.
    //   * Every other call publishes `ShotParallel`.
    //
    // It is also the call-shape witness of the asynchronous cohort: a multi-shot
    // call it runs reads `AsyncMemberCohort` here, the batch-one member team
    // reads `PathParallelLatency`, and a cohort call whose gate refused runs its
    // delegate, so it reads
    // `ShotParallel` with a reason on `auto_fallback_reason`. Route
    // provenance, not gated on collect_statistics.
    SerialEnsembleExecutionPolicy selected_execution_policy =
        SerialEnsembleExecutionPolicy::ShotParallel;
    // Why a documented policy declined something on the cross-shot route
    // (collect_statistics only): Auto's decline reason; the force-floor
    // reason when a Force chunk fell below the active lane floor
    // (`scalar_fallback_shots` counts them; `selected_backend` still names
    // Force's choice); or an executor decline, so this can be non-empty on a
    // call the AVX2 backend ran end to end; `selected_backend` /
    // `adopted_shots` say what executed. Stable call-shaped reason codes
    // emitted outside hot loops.
    std::string auto_fallback_reason;
    // Why the last call did not use the batch-one node-as-lane backend
    // (ensemble_simd's stable kNodeLane*Reason set; empty when it ran and with
    // statistics off). A batch of two or more shots reports
    // kNodeLaneNotBatchOneReason (kNodeLaneDisabledReason when node_lane_mode
    // is Off) whatever an earlier call decided. A separate field from
    // auto_fallback_reason (the cross-shot Auto/force-floor surface, compared
    // build-to-build); the two are orthogonal.
    std::string node_lane_decline_reason;
    // Lane occupancy of the node-lane route that ran the last call, per round
    // summed over members (ensemble_simd::NodeLaneOccupancy's
    // contract): lanes issued, lanes carrying a live edge, and the loss split
    // into sub-width-tail padding lanes and rows retired early from their
    // tile's slot loop. Statistics-gated and set per call (a property of the
    // prepared layouts), so the worker reducer does not sum it; zero when the
    // node lane did not run.
    uint64_t node_lane_lanes_issued = 0;
    uint64_t node_lane_lanes_live = 0;
    uint64_t node_lane_lanes_padding = 0;
    uint64_t node_lane_lanes_degree_tail = 0;
    // The construction-time calibration's two timings, in nanoseconds for
    // the fixed number of rounds it ran on one member of this store's own
    // matrix. Both are published whenever the calibration ran, whichever route
    // it chose, so a caller can see the margin the choice was made on.
    // Zero when no calibration ran: another precision,
    // a declined geometry, `node_lane_mode=Off`, or statistics off.
    uint64_t node_lane_calibration_lane_ns = 0;
    uint64_t node_lane_calibration_iteration_ns = 0;
    // How many times the measurement ran for this call's decoder and every
    // worker clone it built, so the contract "the store times both routes
    // once, at construction, and every worker of a batch takes that answer"
    // is readable. One on a store that took it; zero
    // where no calibration was reachable. Published outside the statistics
    // gate, like the rest of the route witness.
    uint64_t node_lane_calibrations = 0;
    // The same measurement on the other axis. The vertical wave tiles bit
    // columns of one commuting wave, so a lane is a column and a slot is one
    // of that column's edges; the four fields mean exactly what the node-lane
    // four mean, with "row" and "column" exchanged. The int16 store alone
    // has the wave. Summed over the members whose plan the wave adopted: a
    // member the gate declined runs the scalar round and contributes nothing.
    // Statistics-gated, set per call from the prepared layouts, so the worker
    // reducer does not sum it; zero when no vertical wave ran.
    uint64_t vertical_wave_lanes_issued = 0;
    uint64_t vertical_wave_lanes_live = 0;
    uint64_t vertical_wave_lanes_padding = 0;
    uint64_t vertical_wave_lanes_degree_tail = 0;

    // Why a declined wave needs a sentence of its own. The four counters above
    // read zero both when the wave declined and when no vertical member ran at
    // all, and the node lane's reason cannot speak for them: there is no node
    // lane on this axis, so on a vertical call that field is legitimately
    // empty. This field separates a vertical route that declined from an
    // object that was never built: it is the clause that fired, and empty
    // exactly when a wave ran or when the call had no vertical int16 member
    // to ask.
    std::string vertical_wave_decline_reason;
    // The batch-one member team's shape: how many threads each member's rounds
    // ran on in the last call the member team ran. `T'` >= 2 when the layer
    // split adopted (each member's commuting waves dealt over `T'` threads,
    // `effective_workers` then reads `M x T'`), 1 when the team ran one thread
    // a member (the node lane, the integer kernels, or a split that declined
    // with its reason on `auto_fallback_reason`), 0 when no member team ran.
    // Route provenance, published without collect_statistics.
    int member_split_width = 0;
    // The path capacity record of the last call a batch-one member team or a
    // member cohort ran (decoders/core/path_capacity.hpp): the members of one
    // shot, the threads they asked for at once (one a member: the layer
    // split's threads are never counted) and the threads that ran them at
    // once (the member team's width as the runtime granted it, or the
    // cohort's worker streams when fewer than the members). All zero where a
    // shot's members ran in turn on its worker and before any call: the
    // owner's last_path_capacity() reads the in-turn record there. Route
    // provenance, published without collect_statistics.
    PathCapacity path_capacity{};

    // Every field back to its default, in place. The single-shot routes reset
    // the record on every call: destroying and default-constructing it skips
    // the move assignment that `= {}` runs, whose string and vector storage
    // handling is code a per-shot reset fetches and never needs.
    void reset() noexcept {
        this->~SerialEnsembleCounters();
        ::new (static_cast<void*>(this)) SerialEnsembleCounters();
    }
};

namespace ensemble_detail {

// The two batch-one sentences Auto publishes on `auto_fallback_reason`: a
// single-shot decode, and a batch of one the member team runs. Named once
// because the member team's layer split replaces either with the clause that
// declined it.
inline constexpr const char kSingleShotAutoReason[] =
    "single-shot decode does not use cross-shot SIMD";
inline constexpr const char kMemberTeamAutoReason[] =
    "PathParallelLatency uses member parallelism instead of cross-shot SIMD";

// One route witness: the pair `counters.selected_backend` /
// `selected_vector_width` carry. The helpers that compute one are shared by
// the decode-side publishers and the prepared route readback.
struct BackendWitness {
    SerialEnsembleBackend backend = SerialEnsembleBackend::Scalar;
    int width = 1;
};

// The enumerator a float/int16 node-lane run publishes for the object that
// reported `kind`: the capped int16 AVX2 object and the NEON object under
// their own names, every other node-lane object under Avx512NodeLane.
inline SerialEnsembleBackend node_lane_witness_backend(
    ensemble_simd::HorizontalBackendKind kind) noexcept {
    return kind == ensemble_simd::HorizontalBackendKind::Avx2NodeLane
               ? SerialEnsembleBackend::Avx2NodeLane
           : kind == ensemble_simd::HorizontalBackendKind::NeonNodeLane
               ? SerialEnsembleBackend::NeonNodeLane
               : SerialEnsembleBackend::Avx512NodeLane;
}

// Publish the maintained decoder's configured within-shot executor on the
// ensemble counter surface used by a one-member bypass. The maintained
// horizontal edge kernel is the object this build carries for the message
// type (f32 AVX2/W8 on x86-64 or NEON/W4 on AArch64, f64 AVX2/W4) read
// from the decoder's own width witness, its ISA from the object's backend
// (a lane count alone does not name it: four lanes are f32 NEON and f64
// AVX2). A vertical decoder's round runs one column at a time.
template <typename MaintainedDecoder>
inline void publish_maintained_single_shot_backend(
    SerialEnsembleCounters& counters,
    const MaintainedDecoder& decoder,
    SerialEnsembleAxis axis) noexcept {
    if (axis == SerialEnsembleAxis::HorizontalChecks &&
        decoder.serial_horizontal_edge_simd_active()) {
        const int width = decoder.serial_horizontal_edge_simd_width();
        counters.selected_backend =
            bp_simd::horizontal_edge_backend() == runtime::CpuSimdBackend::Neon
                ? SerialEnsembleBackend::Neon
                : SerialEnsembleBackend::Avx2;
        counters.selected_vector_width = width;
    } else {
        counters.selected_backend = SerialEnsembleBackend::Scalar;
        counters.selected_vector_width = 1;
    }
}

// Publish the backend that actually executed an eligible maintained flat
// batch.  This is shared by the bare M=1 bypass and both one-member repair
// facades so `simd_mode=Off` remains Scalar/W1 while Auto/Force
// report the native executor. A call that ran
// no message kernel (empty, all-zero, zero-budget or edgeless) stays scalar.
inline void publish_maintained_flat_batch_backend(
    SerialEnsembleCounters& counters,
    bool used_native,
    std::size_t vector_bytes,
    std::size_t lane_bytes) noexcept {
    if (!used_native || vector_bytes == 0 || lane_bytes == 0) {
        return;
    }
    counters.selected_vector_width =
        static_cast<int>(vector_bytes / lane_bytes);
    if (vector_bytes >= std::size_t{64}) {
        counters.selected_backend = SerialEnsembleBackend::Avx512;
    } else if (vector_bytes >= std::size_t{32}) {
        counters.selected_backend = SerialEnsembleBackend::Avx2;
    } else if (vector_bytes >= std::size_t{16}) {
        counters.selected_backend = SerialEnsembleBackend::Neon;
    }
}

// The one-member bypass's batch route, shared by the bare ensemble and both
// repair pipelines: under Auto (any mode but Off) the maintained decoder's
// native flat batch where that batch runs a vector object, and otherwise the
// per-shot loop Off takes (the scalar engine is slower per shot than it).
template <class Maintained>
inline bool maintained_bypass_takes_native_batch(SerialEnsembleSimdMode mode,
                                                 const Maintained& decoder) {
    return mode != SerialEnsembleSimdMode::Off &&
           decoder.prepared_flat_batch_vector_bytes(2) != 0;
}

// The prepared route readback of a one-member bypass, shared by the bare
// ensemble and both repair pipelines' one-member route so the three owners
// cannot drift. `Route` is SerialScheduleEnsemble<T>::PreparedWithinShotRoute;
// `decoder` is the maintained object the bypass decodes on (BpDecoder,
// BpLsdDecoder or BpOsdDecoder), and `members` the configured member list.
// The bypass never asks the ensemble's node lane or vertical wave. A
// multi-shot flat batch compacts and bands per block, so only a one-shot call
// names its object: a batch entry under simd_mode Auto/Force whose maintained
// flat batch is native names that executor at the one-shot band (the witness
// publish_maintained_flat_batch_backend publishes); a single-shot decode,
// simd_mode Off, a batch outside the native subset, or a native batch below
// the maintained decoder's per-shot crossover, which decodes its row on the
// maintained single-shot route, names the configured single-shot kernel
// (publish_maintained_single_shot_backend).
template <typename Route, typename Maintained>
inline Route maintained_bypass_route(
    const Maintained* decoder,
    const std::vector<SerialEnsembleMember>& members,
    SerialEnsembleSimdMode simd_mode,
    std::size_t shots,
    bool batch_entry) {
    Route out;
    out.maintained_bypass = true;
    out.cross_shot = shots > 1;
    if (shots != 1 || decoder == nullptr || members.empty()) {
        return out;
    }
    SerialEnsembleCounters witness;
    // A maintained BpDecoder runs a one-shot native batch on its single-shot
    // route (runtime/call_shape.hpp), which the else-branch names.
    bool per_shot = false;
    if constexpr (requires { decoder->prepared_per_shot_route(shots); }) {
        per_shot = decoder->prepared_per_shot_route(shots);
    }
    if (batch_entry && simd_mode != SerialEnsembleSimdMode::Off &&
        decoder->prepared_native_batch() && !per_shot) {
        const std::size_t bytes = decoder->prepared_flat_batch_vector_bytes(1);
        publish_maintained_flat_batch_backend(
            witness, bytes != 0, bytes,
            sizeof(typename Maintained::message_type));
    } else {
        publish_maintained_single_shot_backend(witness, *decoder,
                                               members.front().axis);
    }
    out.object_prepared = true;
    out.backend = witness.selected_backend;
    out.width = witness.selected_vector_width;
    return out;
}

}  // namespace ensemble_detail

// The per-worker reduction, in one place: SerialScheduleEnsemble's scalar
// worker loop and the pipelines' stage-one BP loop both sum per-thread clone
// counters into the call's totals here. Adding a field to
// SerialEnsembleCounters means adding it here once. Not reduced here:
// `refill_events`
// (architecturally zero on the scalar worker route); `selected_backend` /
// `selected_vector_width` (provenance, published outside the statistics gate,
// see adopt_worker_backend_provenance); the cross-shot `executed_*` /
// `effective_workers*` record and `packed_syndrome_chunks` (filled by the
// SIMD chunk loop); and the two lane-occupancy groups
// (`node_lane_lanes_*`, `vertical_wave_lanes_*`), which are set per call from
// the prepared layouts of a batch-one route and would be counted once per
// worker if they were summed.
inline void merge_worker_counters(SerialEnsembleCounters& total,
                                  const SerialEnsembleCounters& worker) {
    total.adopted_shots += worker.adopted_shots;
    total.dense_tiles += worker.dense_tiles;
    total.tile_iterations += worker.tile_iterations;
    total.active_lane_iterations += worker.active_lane_iterations;
    total.zero_syndrome_fastpath_shots += worker.zero_syndrome_fastpath_shots;
    total.zero_classification_shot_scans +=
        worker.zero_classification_shot_scans;
    total.scalar_fallback_shots += worker.scalar_fallback_shots;
    total.bp_success_shots += worker.bp_success_shots;
    total.all_members_failed_shots += worker.all_members_failed_shots;
    total.physical_output_rows_materialised +=
        worker.physical_output_rows_materialised;
    // The member-order harvest metric.
    total.total_member_rounds += worker.total_member_rounds;
    total.post_cutoff_member_rounds += worker.post_cutoff_member_rounds;
    // The member-posterior boundary's saturation telemetry. An
    // integer batch that runs shot by shot has its boundary on
    // the worker clones, whose counts are summed here.
    //
    // Every other route publishes it on the object that decodes and
    // leaves zero on every clone, so this sum adds nothing for them.
    total.saturated_member_posteriors += worker.saturated_member_posteriors;
    // The int8 planes' census, counted where a failed shot's hand-off runs:
    // on the deciding object at batch one, on the finalising clone on the
    // member tasks.
    total.saturated_history_codes += worker.saturated_history_codes;
    // Both policies run on the scalar worker route only, so this is
    // the one place their counters can be reduced from.
    total.serial_step_early_stops += worker.serial_step_early_stops;
    // Summed, because the question it answers is about the workers: a batch
    // whose clones inherited the store's construction-time measurement reads
    // zero here however wide the team is, and a batch whose clones each timed
    // their own routes reads one per worker.
    total.node_lane_calibrations += worker.node_lane_calibrations;
    // First non-empty reason wins: every worker on a given call
    // declines for the same call-shape
    // reason, so this is a carry-up.
    if (total.node_lane_decline_reason.empty()) {
        total.node_lane_decline_reason = worker.node_lane_decline_reason;
    }
    if (total.vertical_wave_decline_reason.empty()) {
        total.vertical_wave_decline_reason = worker.vertical_wave_decline_reason;
    }
    // Not reduced: member_split_width and path_capacity describe a batch-one
    // member team or the owner's cohort, which no worker clone runs.
}

// Backend and vector width are provenance: observable with
// collect_statistics off, so the carry-up from a worker clone that routed to
// a node-lane/wave/edge backend sits outside the flag. Scalar or narrower
// workers never erase a wider vector executor another shot ran. A Force call
// below its active-lane floor carries up the same way: the pair names the
// kernel that executed, and the floor is the reason sentence.
//
// adopt_wider_backend is the rule itself, for a single executed pair: the
// worker reduction below applies it per clone, and a per-shot route that
// accumulates across the shots of one worker applies it per shot, so a zero
// shot (which runs no kernel and reads Scalar/W1) never erases the witness of
// a nonzero shot the same worker ran earlier in the call.
inline void adopt_wider_backend(SerialEnsembleCounters& total,
                                SerialEnsembleBackend backend,
                                int vector_width) {
    if (backend != SerialEnsembleBackend::Scalar &&
        vector_width > total.selected_vector_width) {
        total.selected_backend = backend;
        total.selected_vector_width = vector_width;
    }
}

inline void adopt_worker_backend_provenance(
    SerialEnsembleCounters& total, const SerialEnsembleCounters& worker) {
    adopt_wider_backend(total, worker.selected_backend,
                        worker.selected_vector_width);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_COUNTERS_HPP
