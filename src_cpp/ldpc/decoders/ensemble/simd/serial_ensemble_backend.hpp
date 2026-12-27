// serial_ensemble_backend.hpp
//
// The interface between SerialScheduleEnsemble and the kernels that decode many
// shots of an ensemble at once, one shot in each vector lane. It holds the
// input and output records, the scratch and the entries of every backend. It is
// internal: use SerialScheduleEnsemble.
//
// - No intrinsic type appears here, so the records have the same layout in
//   every build.
// - An entry takes its input as it is. SerialScheduleEnsemble has checked the
//   graph, the channel, the orders and the syndromes before it calls one.
// - A backend returns the state of BP for each shot and member and stops there.
//   The cutoff, the selection, the aggregate, the observables and the repair
//   stay in SerialScheduleEnsemble, so that every backend shares them.
// - Each concurrent call needs its own scratch. A scratch may be used again and
//   keeps its largest size, except the storage of the asynchronous cohort,
//   which is sized exactly and released by horizontal_release_priced_scratch()
//   on any entry that does not run it.
// - Splitting a call into chunks must never change an output.
//
// Three parts are in files of their own: the choice of width, chunks and memory
// (serial_ensemble_sizing_policy.inc), the vertical int16 routes
// (serial_ensemble_vertical_i16_backend.inc), and the declarations shared with
// BP's node lane (the parts of bp/cpu/simd/node_lane_backend.hpp). The last are
// included one by one at the place where this header needs them, with the
// namespace closed around each. The
// ensemble depends on BP there.
//
// Symbols used in the files of this directory:
//
//     Scalar         the type of a lane value: float (f32), double (f64),
//                    int16_t (i16)
//     w4 ... w32     width of a vector over shots, in shots a register
//     M / K          the number of members / correction_limit
//     T / B          workers of a call / shots of a batch
//     N / C / E      bits / checks / edges of the matrix
//     nnz            shots of a call whose syndrome is not all zero
//     c2b / b2c      message from check to bit / from bit to check, one an
//                    edge and lane
//     min1 / min2    the two smallest |message| of a row
//     argmin         the edge that holds min1; the last one wins a tie
//     pair           {on_min1, otherwise}: the two magnitudes that a row
//                    sends, after the transform and the clamp
//     R = 2          the plan that runs two commuting rows together
//     CSR / CSC      the matrix compressed by rows / by columns
//     L2 / LLC       the cache sizes that the host reports, per core and last
//                    level
//     NLL            negative log-likelihood under the channel prior
//     ISA            instruction set (AVX2, AVX-512, NEON)

#ifndef LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_HPP
#define LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_HPP

#include "../../../runtime/backend_registry.hpp"
#include "../../../runtime/cpu_topology.hpp"
#include "../../core/detail/smt_worker_rule.hpp"
#include "../serial_ensemble_secs.hpp"
#include "../serial_ensemble_member_mask.hpp"
#include "../serial_ensemble_failure_aggregation.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../core/error.hpp"
#include "../../bp/shared/bp_fixed_point.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {
// The vertical int16 route's prepare() takes the matrix as well as the graph
// view, because the tiler it shares with the f32 vertical object is written
// against `PCM`. Declared here: this boundary stays free of the
// core headers.
class PCM;
}  // namespace ldpc

namespace ldpc::ensemble_detail {
// Grows a vector without a fill: a value-less construct default-initialises.
// For a block whose every read row is written first (the int8 member-major
// posterior planes, the compact retirement payload's posterior and hard rows).
template <typename U>
struct DefaultInitAllocator : std::allocator<U> {
    template <typename V>
    struct rebind {
        using other = DefaultInitAllocator<V>;
    };
    using std::allocator<U>::allocator;
    template <typename V>
    void construct(V* p) noexcept {
        ::new (static_cast<void*>(p)) V;
    }
    template <typename V, typename... Args>
    void construct(V* p, Args&&... args) {
        ::new (static_cast<void*>(p)) V(std::forward<Args>(args)...);
    }
};
}  // namespace ldpc::ensemble_detail

namespace ldpc::ensemble_simd {

// The raw schedule flags, HorizontalBackendKind, the capability record
// and the vector-width constants: part of the node-lane boundary.
}  // namespace ldpc::ensemble_simd

#include "../../bp/cpu/simd/node_lane_vocabulary.hpp"

namespace ldpc::ensemble_simd {

// The narrow cross-shot width of this build at a message size: the 256-bit
// object's lane count on x86 (8 f32, 4 f64, 16 int16), the 128-bit object's
// on AArch64 (4, 2, 8). Every "narrow" default in the width
// policy reads this, so the policy prices the object the
// build actually has.
size_t horizontal_narrow_vector_width(size_t scalar_bytes) noexcept;

// Is there a NEON cross-shot object for this message size on this axis?
// One probe per object: they are separate TUs.
bool serial_ensemble_neon_cross_shot_compiled(size_t scalar_bytes,
                                              bool vertical) noexcept;

// The cross-shot vector width of one ISA for one scalar type, in one place so
// the policy, the byte model and the executed kernel cannot disagree.
template <typename Scalar>
inline constexpr size_t horizontal_vector_width_avx512 =
    sizeof(Scalar) == sizeof(float)    ? kHorizontalVectorWidthAvx512
    : sizeof(Scalar) == sizeof(double) ? kHorizontalVectorWidthAvx512F64
                                      : kHorizontalVectorWidthAvx512I16;

// The process-level width, what a raw-ABI caller that states no width of its
// own gets, is the narrow object: the process default of the route policy in
// runtime/backend_registry.cpp, which
// horizontal_selected_backend_kind() and any_axis_selected_backend_kind()
// both ask. A call that prices itself is a different question and is
// answered by horizontal_resolve_vector_width().

#include "serial_ensemble_sizing_policy.inc"

// HorizontalBatchInput<Scalar>, the input view every route reads, and
// its F32/F64/I16 aliases: part of the node-lane boundary. Its
// `span_finaliser` field points at the HorizontalSpanFinaliser below.
}  // namespace ldpc::ensemble_simd

#include "../../bp/cpu/simd/node_lane_batch_input.hpp"

namespace ldpc::ensemble_simd {

// Dense result state: posterior_llrs [shot][member][bit], iterations and
// converged [shot][member]. Zero-syndrome shots publish the maintained
// decoder's exact zero-iteration state (converged=true, iterations=0) and their
// `posterior_llrs` rows are unspecified: the cross-shot backends do not write
// them because nothing on that path reads them (finalise_dense_member_states()
// classifies from the syndrome first, finalise_member_states()'s zero branch
// answers algebraically, lowest member ID wins, and a zero shot never
// reaches the all-failed aggregate). The batch-one node-lane backend still
// writes them: run_multi_member_node_lane() republishes the
// selected member's row into last_posterior_llrs(), a gated public output, and
// on a zero syndrome that is member zero. The posterior and
// hard planes grow without a fill, so any dense comparison
// (both parity suites) must compare
// nonzero shots' posterior rows only;
// `iterations`/`converged` stay fully specified for every shot. Raw calls
// retain the dense posterior-only result as their representation oracle. An
// installed finaliser may request the compact retirement payload documented
// below: packed hard corrections for successful candidates, and dense posterior
// rows only for failures that the configured aggregate may consume.
template <typename Scalar>
struct HorizontalBatchOutput {
    std::vector<Scalar, ensemble_detail::DefaultInitAllocator<Scalar>> posterior_llrs;
    std::vector<int> iterations;
    std::vector<uint8_t> converged;
    // The compact retirement payload, installed only by an in-engine span
    // finaliser that explicitly asks for it. One bit-packed hard-decision row
    // per (shot, member), plus the candidate-finiteness result, which the dense
    // tail derives by scanning that member's posterior. A converged member's
    // dense posterior row is then unspecified: selection, prior-NLL and
    // publication read the packed row instead. Only the members a failed
    // shot's rows read (failure_posterior_member_count) have posterior storage,
    // then the final-posterior tail where it applies (kFinalPosteriorTailRows);
    // a failed shot's rows read those rows in member order. A row is
    // written only for a member that ran max_iterations rounds without
    // converging: a member the shot's cutoff retired earlier is a
    // non-candidate on a shot with K candidates, which no reader asks for, so
    // its row is unspecified too. Finiteness and saturation metadata still
    // cover every member, including members with no posterior storage.
    //
    // Raw ABI calls and finalisers that do not opt in keep the dense payload
    // byte for byte; these vectors are empty there and remain the parity oracle
    // for this representation.
    std::vector<uint8_t, ensemble_detail::DefaultInitAllocator<uint8_t>> hard_decisions;
    std::vector<uint8_t> posterior_finite;
    // INT16 statistics only: saturated terminal values per state. The dense
    // route counts the published block at the member-posterior boundary; the
    // compact route must carry the same fact because a successful row itself
    // is intentionally absent. Empty for floating lanes and whenever
    // statistics are disabled.
    std::vector<uint32_t> posterior_saturations;
    bool compact_retirement = false;
    size_t hard_row_stride = 0;
    // the SECS row (ensemble_detail::secs_row; null: off), each member's terms
    // (serial_ensemble_secs.hpp) at the end of its round
    // secs_round(max_iterations) unless it converged: a batch-one route
    // overwrites member m's snapshot row `secs_posteriors[m * bit_count ...]`
    // with its round-s posterior in this output's format
    // (ensemble_detail::secs_snapshot; the owner turns a failed shot's rows
    // into deficits), a cross-shot route adds deficits into its shot's row
    // `secs_sums[shot * bit_count ...]` (cleared by the caller).
    // `secs_fraction`: an integer lane's codes' fractional bits, -1 floating.
    Scalar* secs_posteriors = nullptr;
    std::int32_t* secs_sums = nullptr;
    int secs_fraction = -1;
    // The round-minimum planes of the batch-one executors: the node lane,
    // and at int16 the member team, the scalar oracle and the vertical
    // executors (`llr_history='round_minimum'`; null: off): [member 0 |
    // member 1] rows of bit_count values in this output's format (physical
    // LLRs, or int16 codes), folded after every round the member did not
    // converge in, the first round copying (core/llr_history.hpp). One shot:
    // a batch-one executor's. The cross-shot routes keep theirs in the
    // worker tile (kScheduleRoundMinimumHistory) and never read this.
    Scalar* history_rows = nullptr;
    // Physical posterior extent, independent of the full member-state extent.
    // Raw dense output keeps M rows; a compact payload keeps the rows a failed
    // shot's rows read (ensemble_detail::compact_posterior_rows). Resizing
    // down retains previous vector capacity, as every other output plane does.
    size_t posterior_member_count = 0;

    void resize(size_t shot_count,
                int member_count,
                int bit_count,
                bool compact = false,
                bool collect_statistics = false,
                size_t compact_posterior_members = 0);

    size_t state_index(size_t shot, int member, int member_count) const {
        return shot * static_cast<size_t>(member_count) +
               static_cast<size_t>(member);
    }

    size_t bit_index(size_t shot,
                     int member,
                     int member_count,
                     int bit_count) const {
        return (shot * static_cast<size_t>(member_count) +
                static_cast<size_t>(member)) *
                   static_cast<size_t>(bit_count);
    }

    // The compact and dense row address. bit_index() is the dense coordinate;
    // raw exporters and oracles use it. Validate
    // once per retained row, before any pointer is formed. The
    // division also bounds all offset arithmetic.
    // Defined with resize() in the baseline unit: the per-ISA units call it and
    // emit no body of it (decoders/isa_neutral_std.hpp).
    size_t posterior_index(size_t shot, int member, int bit_count) const;

    // The kept slots of a compact payload. A retained row is written where
    // the shot's slot puts it: the first retained row of a shot claims the
    // next slot, so the rows a call keeps fill the front of the block in the
    // order they are kept, and a call touches (and the failed-shot
    // aggregate reads) a few hot rows.
    // posterior_index() reads the same
    // slot. One claim per shot (a CAS to a claimed marker, then the slot), so
    // at most one slot per shot is ever taken and the block bounds them; a
    // writer that finds the shot being claimed waits for the slot.
    static constexpr uint32_t kKeptSlotClaimed = ~uint32_t{0};
    std::vector<uint32_t> kept_slot;
    uint32_t kept_slots_used = 0;

    // In the baseline unit, as posterior_index() is.
    size_t kept_row_index(size_t shot, int member, int bit_count);

    size_t hard_index(size_t shot, int member, int member_count) const {
        return (shot * static_cast<size_t>(member_count) +
                static_cast<size_t>(member)) *
               hard_row_stride;
    }
};

// Growth above the compact payload's projected element counts: what resizing
// each output plane to this chunk allocates beyond the chunk's own bytes.
// Capacity retained from an earlier call costs nothing here. The public Auto
// route uses this for its float output. Int16 is Force-only; its
// allocation/accounting probes use the same per-buffer rule directly.
template <typename Scalar>
size_t horizontal_compact_output_growth_bytes(
    const HorizontalBatchOutput<Scalar>& output, size_t shots,
    size_t members, size_t bits, bool collect_statistics,
    size_t posterior_members) noexcept {
    using chunk_sizing_detail::saturating_add;
    using chunk_sizing_detail::saturating_multiply;
    const size_t states = saturating_multiply(shots, members);
    const size_t posterior_values = saturating_multiply(
        saturating_multiply(shots,
            ensemble_detail::compact_posterior_rows(members, posterior_members)), bits);
    const size_t hard_stride = bits / size_t{8} +
        static_cast<size_t>(bits % size_t{8} != 0);
    size_t extra = 0;
    const auto add = [&](const auto& buffer, size_t required) {
        using Value = typename std::decay_t<decltype(buffer)>::value_type;
        extra = saturating_add(extra,
            chunk_sizing_detail::resize_growth_extra_bytes(
                required, buffer.size(), buffer.capacity(), sizeof(Value)));
    };
    add(output.posterior_llrs, posterior_values);
    add(output.iterations, states);
    add(output.converged, states);
    add(output.hard_decisions, saturating_multiply(states, hard_stride));
    add(output.posterior_finite, states);
    add(output.posterior_saturations,
        std::is_same_v<Scalar, std::int16_t> && collect_statistics ? states : 0);
    return extra;
}

using HorizontalBatchOutputF32 = HorizontalBatchOutput<float>;
using HorizontalBatchOutputF64 = HorizontalBatchOutput<double>;
// Posterior rows in the message format. The caller dequantises them at the
// member-posterior boundary; nothing downstream of that boundary is integer.
using HorizontalBatchOutputI16 = HorizontalBatchOutput<std::int16_t>;

// Tile-local finalisation, the caller's half. A cross-shot caller that
// installs one on HorizontalBatchInputF32 is handed every span by the worker
// that decoded it, from inside the decode team, as soon as every member's
// state for those shots has been published, so the caller's second
// full-width pass over the chunk disappears and the rows are consumed while
// they are still that worker's own.
//
// Contract. (1) the tile is one `stream()` call: the worker's whole span under
// the refill schedule, one lane group under the Packed one. (2) The
// member-major partition finalises inside the stream team; the asynchronous
// member cohort splits a shot's members across workers, so no worker owns a
// complete shot and it finalises in a pass of its own after the join,
// through the same object, so a caller has one implementation and never a
// silently unfinalised shot. (3) Spans arrive in ascending compacted order
// within a worker and worker ids are assigned ascending tile ranges, so
// concatenating the workers' records in id order is ascending shot order.
// (4) Both hooks are `noexcept`: an exception crossing an OpenMP structured
// block terminates the process, so an implementation parks its own failures
// and the caller rethrows after the batch returns. (5) `finalise_zero_shot` is
// called for every shot the compaction skipped, partitioned across the same
// team; a zero shot's posterior rows are unspecified (see above) and it is
// handed none. (6) the cohort can publish a non-converged member's state
// without its posterior row: that row is whatever the last call left there.
template <typename Scalar>
class HorizontalSpanFinaliser {
public:
    virtual ~HorizontalSpanFinaliser() = default;

    // Dense is the compatibility default and the raw-ABI parity oracle. The
    // shipped tile finaliser overrides this only after teaching its complete
    // semantic tail to consume the packed hard row and the exact metadata.
    // The default body is owned by the baseline-ISA dispatch translation unit:
    // leaving it inline makes every span-stream ISA object emit the same weak
    // virtual function and lets archive order select an EVEX-bearing copy for
    // an AVX2-only process.
    virtual bool compact_retirement_payload() const noexcept;
    // The posterior rows a compact payload stores per shot: the rows the
    // owner's failed-shot aggregate reads. The default keeps every member.
    virtual size_t compact_posterior_members(size_t member_count) const noexcept;

    virtual void finalise_span(int worker_id,
                               const size_t* shots,
                               size_t shot_count,
                               const HorizontalBatchOutput<Scalar>& output)
        noexcept = 0;

    virtual void finalise_zero_shot(
        int worker_id,
        size_t shot,
        const HorizontalBatchOutput<Scalar>& output) noexcept = 0;
};

// Suppress member instantiation in every ISA-flagged span-stream object. The
// three supported lane types are explicitly instantiated once in
// serial_ensemble_dispatch.cpp under the package baseline ISA.
extern template bool
HorizontalSpanFinaliser<float>::compact_retirement_payload() const noexcept;
extern template bool
HorizontalSpanFinaliser<double>::compact_retirement_payload() const noexcept;
extern template bool HorizontalSpanFinaliser<
    std::int16_t>::compact_retirement_payload() const noexcept;

// Counter meanings and what may be compared with what. On Avx512NodeLane a
// "tile" is `vector_width` check rows of one wave of one member (not shots),
// so dense_tiles counts row tiles built per member and tile_iterations
// executed row-tile iterations; active_lane_iterations keeps its meaning and is
// the only one of the three comparable across backends.
//
// One carve-out overrides every row below: under kScheduleAsyncCohort the
// three work counters (active_lane_iterations, tile_iterations,
// post_cutoff_member_rounds) are opt-in telemetry (not partition-, thread-
// or repeat-stable) because every member of a shot advances concurrently
// against one shared cutoff. The invariances below are about the member-major
// families only.
//
//   active_lane_iterations  sum over (shot, member) of executed rounds.
//       Invariant under refill, packing and chunk partition at a fixed member
//       processing order, compaction membership and member schedule (the
//       cutoff trajectory is per-shot state). Not invariant under a
//       processing-order change.
//   tile_iterations         executed vector rounds (the quantity refill
//       reduces). Partition-dependent (a function of (batch, chunk sizing,
//       effective workers)), so no gate may compare it across thread counts,
//       chunk sizings or builds whose chunking differs. Under refill it counts
//       a worker's stream rounds, drain tail included.
//   dense_tiles             sum over chunks of ceil(chunk_nonzero / width);
//       partition-dependent, unchanged by refill.
//   effective_workers       the worker count actually partitioned by, after
//       the thread_count/OpenMP/tile_count min-chain; always populated (not
//       statistics-gated) because the parity suite's schedule simulator needs
//       it and cannot replicate the min-chain from a test TU.
struct HorizontalBatchReport {
    HorizontalBackendKind selected_backend = HorizontalBackendKind::Scalar;
    int selected_vector_width = 1;
    uint64_t adopted_shots = 0;
    // Compacted nonzero-syndrome tiles executed, final partial tile included.
    uint64_t dense_tiles = 0;
    uint64_t tile_iterations = 0;
    uint64_t active_lane_iterations = 0;
    uint64_t zero_syndrome_fastpath_shots = 0;
    uint64_t scalar_fallback_shots = 0;
    // Lane re-seed events: (shot, member) pairs that entered a lane at a
    // complete-round boundary. Zero in every non-refill schedule.
    uint64_t refill_events = 0;
    // Partition-dependent; in [1, max(1, tile_count)] on the cross-shot
    // routes. The batch-one member-parallel node-lane entry has no tiles (its
    // unit is a member) and reports the width its team ran at; a shot that
    // enters no team reports the resolved request.
    int effective_workers = 0;
    // The asynchronous member cohort as executed: `async_cohort_selected` is
    // set before any early return; `async_cohort_streams` is the team size it
    // ran (zero when nothing executed).
    bool async_cohort_selected = false;
    int async_cohort_streams = 0;
    // A batch-one member team that raced its members (kScheduleArrival on a
    // team of two or more): the members whose proofs arrived first, to which
    // the owner's finaliser restricts its candidates. Empty and false on
    // every other call.
    bool arrival_raced = false;
    ensemble_detail::MemberMask128 arrival_admitted{};
    // Why a documented policy declined something: Auto chose scalar, or the
    // configured cross-shot executor was refused and the default ran (the
    // vector backend still ran every adopted shot, so non-empty is not by
    // itself a scalar-execution flag). Force rejects and leaves this alone; the
    // applicability floor is an ensemble policy applied before this
    // ABI and never populates it either.
    std::string fallback_reason;
};

// The entry transition: hand back every priced body from an earlier call.
// Priced storage (the asynchronous member cohort's) is admitted for the
// call that runs it, so a team that outlives it is resident and unpriced;
// every entry that does not itself run a priced team (single shot, empty or
// all-zero batch, `Auto` decline, `Force` under the lane floor, a repair
// pipeline's tiny call) performs this after validating its input and before
// it grows anything. Allocation-free, idempotent, a no-op for the grow-only
// member-major storage.
void horizontal_release_priced_scratch(
    HorizontalBatchScratchF32& scratch) noexcept;
void horizontal_release_priced_scratch(
    HorizontalBatchScratchF64& scratch) noexcept;
void horizontal_release_priced_scratch(
    HorizontalBatchScratchI16& scratch) noexcept;

// The dispatch TU reaches a scratch object's body through this one accessor,
// which spares a friend list with every entry point twice (once per scalar
// type). Declared here, defined there; nothing else can
// reach `impl_`.
struct HorizontalScratchAccess;

template <typename Scalar>
class HorizontalBatchScratch {
public:
    HorizontalBatchScratch();
    ~HorizontalBatchScratch();
    HorizontalBatchScratch(HorizontalBatchScratch&&) noexcept;
    HorizontalBatchScratch& operator=(HorizontalBatchScratch&&) noexcept;

    HorizontalBatchScratch(const HorizontalBatchScratch&) = delete;
    HorizontalBatchScratch& operator=(const HorizontalBatchScratch&) = delete;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    friend struct HorizontalScratchAccess;
};

// Any-axis (horizontal + vertical) cross-shot backend. The struct above is
// all-H by construction; a set with a vertical (bit-column) member needs a
// per-member axis, the CSC view and bit-permutation orders, so this is a
// sibling input: `HorizontalBatchInputF32` and the all-H
// entries keep their exact layout, validation, arithmetic and counters.
// Everything shared is reached through the embedded `horizontal` member (one
// graph, syndrome block, transform, processing order and cutoff rule);
// `member_orders` keeps a uniform stride wide enough for the widest axis.
// Execution is a vertical object, always, and the call picks the width: the
// route defaults to the width-8 AVX2 vertical object (even on an AVX-512
// process, independently of the process-level default-width preference) and reaches the width-16
// AVX-512 vertical one only where any_axis_resolve_vector_width() prices this
// call into it. Either way it reports the object it ran (`Avx2` / width 8 or
// `Avx512` / width 16, a pair that never crosses). It never routes vertical
// state through the horizontal traits at either width, and it never silently
// answers a Force with the scalar reference.
enum class BatchMemberAxis : uint8_t {
    // One complete check-row update per unit, in the member's own check
    // permutation. Identical arithmetic to HorizontalBatchInputF32.
    HorizontalChecks = 0,
    // One complete bit-column update per unit, in the member's own bit
    // permutation: the maintained serial-vertical fused-parking iteration.
    VerticalBits = 1,
};

// The any-axis batch view, over the lane's own scalar; `AnyAxisBatchInputF32`
// and `AnyAxisBatchInputF64` are its aliases. Nothing about the shape is
// precision-dependent (the CSC view is int either way, and the axis vector is
// bytes), so the parameter travels only to `horizontal`.
template <typename Scalar>
struct AnyAxisBatchInput {
    // Graph, syndromes, channel, transform, member count/orders/processing
    // order, correction limit, iteration budget, statistics, threads and
    // schedule flags. `member_order_stride` must be at least the widest axis
    // dimension any member uses.
    HorizontalBatchInput<Scalar> horizontal;

    // [member_count] BatchMemberAxis values. nullptr means all-horizontal,
    // which is legal but pointless: the all-H entry points are faster and
    // this ABI answers identically.
    const uint8_t* member_axes = nullptr;

    // The CSC view of the same graph, required as soon as one member is
    // vertical: csc_ptr is [bit_count + 1]; csc_ind[i] is the row and
    // csc_edge[i] the CSR edge id of the i-th edge in column order. This must
    // be the exact transpose core/pcm.hpp builds.
    const int* csc_ptr = nullptr;
    const int* csc_ind = nullptr;
    const int* csc_edge = nullptr;

    // D = the widest column, i.e. max over bits of csc_ptr[b+1] - csc_ptr[b].
    // It sizes the two [D][lane] column temporaries. Supplied so the
    // caller's byte model and the kernel price the same shape.
    int max_column_degree = 0;
};

using AnyAxisBatchInputF32 = AnyAxisBatchInput<float>;
// The float64 any-axis view. Same shape, same driver; only the lane value type
// and the objects it selects differ.
using AnyAxisBatchInputF64 = AnyAxisBatchInput<double>;

// Dense output, report and request types are shared with the all-H boundary:
// a lane is still a shot, published state is still [shot][member][bit], and
// the zero-syndrome rule is unchanged.

// An AVX-512 process runs any-axis work on the width-8 vertical object by
// default (the process default of runtime/backend_registry.cpp is narrow on
// this route as on the horizontal one) and reaches the width-16 vertical object only
// where a call prices itself into it through any_axis_resolve_vector_width().

// True when a vertical cross-shot object exists in this build / is usable
// here, at either width. The runtime answer reuses the same cached
// CPUID + XSAVE/OSXSAVE + XGETBV probes the horizontal dispatch uses, so no
// AVX or AVX-512 instruction is executed before it returns true.
bool any_axis_vertical_compiled() noexcept;
bool any_axis_vertical_runtime_available() noexcept;

// The backend an any-axis SIMD request resolves to by process default, and its
// lane count: Avx2 / 8 where the width-8 object is usable, Avx512 / 16 where
// only the width-16 object is usable (an AVX-512-only build), Scalar / 1
// otherwise. A call that prices itself is a different question:
// any_axis_resolve_vector_width() answers that one.
HorizontalBackendKind any_axis_selected_backend_kind() noexcept;
size_t any_axis_selected_vector_width() noexcept;

// The widest cross-shot width the any-axis route could execute at on this
// process: the AVX-512 width where the width-16 vertical object is compiled,
// usable at runtime and admitted by the typed process cap, and the width-8
// answer otherwise. This is the twin of horizontal_widest_vector_width().
size_t any_axis_widest_vector_width() noexcept;

// What the any-axis call-shape width rule reads. The supply half is the
// horizontal rule's, unchanged and for the same reason (a wider tile with one
// lane group per worker pays its drain tail on every worker). The cache half
// prices this axis's hot state, because the
// vertical member holds more of it: on top of the shared posterior and message
// columns it keeps eight lane-contiguous [check][lane] row-summary fields and
// two [D][lane] column temporaries, which is exactly the payload
// horizontal_auto_policy() already charges a vertical member for. Pricing the
// horizontal expression here would let a graph whose row summaries alone
// overflow L2 widen on the strength of its posterior and messages fitting.
struct AnyAxisWidthPolicyInput {
    size_t nonzero_shots = 0;
    size_t worker_count = 0;
    size_t bit_count = 0;
    size_t edge_count = 0;
    size_t check_count = 0;
    // D, the widest CSC column: the two per-column temporaries' first extent.
    size_t max_column_degree = 0;
    size_t narrow_width = kHorizontalVectorWidthAvx2;
    size_t widest_width = kHorizontalVectorWidthAvx2;
    // Zero means no L2 capacity was reported; the cache half then cannot be
    // shown to pass, and the rule keeps the narrower width.
    size_t reported_l2_bytes = 0;
    // The reported last-level cache and the planned occupancy of one L3
    // domain, as in HorizontalWidthPolicyInput.
    size_t reported_l3_bytes = 0;
    size_t cache_worker_count = 0;
    // The lane's own byte count, for the cache half: an f64 team's hot state is
    // twice the bytes per lane, so the rule must be asked about the store it is
    // deciding for. Defaults to float32.
    size_t scalar_bytes = sizeof(float);
    // The M bound of the horizontal rule's members half: whether it applies
    // and the cohort size.
    bool member_clause = true;
    size_t member_count = 0;
};

// The width one any-axis call runs at: `widest_width` when both halves of the
// rule above and its member bound pass, `narrow_width` otherwise. Pure, so the ensemble's pricing
// and its execution ask the same function with the same numbers.
size_t any_axis_resolve_vector_width(
    const AnyAxisWidthPolicyInput& input) noexcept;

template <typename Scalar>
class AnyAxisBatchScratch;

// Runs the vector object at the width the call states (the narrow one when it
// states none) and throws when no vertical object is reachable.
template <typename Scalar>
HorizontalBatchReport run_any_axis_batch_prevalidated_force(
    const AnyAxisBatchInput<Scalar>&,
    HorizontalBatchOutput<Scalar>&,
    AnyAxisBatchScratch<Scalar>&);

// The opaque any-axis worker team, over the lane's own scalar;
// `AnyAxisBatchScratchF32` and `AnyAxisBatchScratchF64` are its aliases.
template <typename Scalar>
class AnyAxisBatchScratch {
public:
    AnyAxisBatchScratch();
    ~AnyAxisBatchScratch();
    AnyAxisBatchScratch(AnyAxisBatchScratch&&) noexcept;
    AnyAxisBatchScratch& operator=(AnyAxisBatchScratch&&) noexcept;

    AnyAxisBatchScratch(const AnyAxisBatchScratch&) = delete;
    AnyAxisBatchScratch& operator=(const AnyAxisBatchScratch&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    template <typename S>
    friend HorizontalBatchReport run_any_axis_batch_prevalidated_force(
        const AnyAxisBatchInput<S>&,
        HorizontalBatchOutput<S>&,
        AnyAxisBatchScratch<S>&);
};

using AnyAxisBatchScratchF32 = AnyAxisBatchScratch<float>;
using AnyAxisBatchScratchF64 = AnyAxisBatchScratch<double>;

// The batch-one node-as-lane adoption policy: clauses, ceilings,
// decline reasons, NodeLaneOccupancy, HorizontalNodeLaneShape and
// horizontal_node_lane_policy(): part of the node-lane boundary, which
// BP's horizontal wave device prices through as well.
}  // namespace ldpc::ensemble_simd

#include "../../bp/cpu/simd/node_lane_policy.hpp"

namespace ldpc::ensemble_simd {

// The int8 node lane's own capability sentences. Separate from the int16
// pair because the objects are separate: a build or a CPU can carry one and
// not the other, and a caller told "no AVX-512" when the machine has AVX-512
// would look in the wrong place.
inline constexpr const char* kNodeLaneI8NotCompiledReason =
    "no batch-one int8 node-lane SIMD object was compiled for this "
    "architecture";
// Named the way the f32 twin is (kNodeLaneNoRuntimeReason): the probe behind
// this sentence folds the process cap into the CPU answer, so a capped
// process on a capable host reaches it too.
inline constexpr const char* kNodeLaneI8NoRuntimeReason =
    "AVX-512BW/VL is unavailable to the int8 node-lane backend in this "
    "process (the CPU lacks it or LDPC_SIMD_BACKEND caps it)";
// The calibration's own two sentences. The int8 node lane is adopted by
// measurement at construction
// (SerialScheduleEnsemble::calibrate_int8_node_lane() says why): the store
// times both routes on the caller's actual matrix before its first decode and
// takes the lane only where it wins by the adoption margin
// (kNodeLaneI8CalibrationAdoptMargin); these say what it found when it did not
// take the lane. Output is unaffected either way: the two routes are
// bit-identical (the registered parity suite holds the lane to the direct
// family's own row body per round), so only the route witness moves.
// `node_lane_mode` has auto and off and no force, so `Off` is the only explicit
// lever.
inline constexpr const char* kNodeLaneI8CalibrationIterationReason =
    "the construction-time calibration measured the int8 per-member iteration "
    "faster than the node lane, or within the adoption margin of it, on this "
    "graph; the iteration runs and both timings are published";
inline constexpr const char* kNodeLaneI8CalibrationNoisyReason =
    "the construction-time calibration did not resolve the two int8 routes on "
    "this graph (its repetitions disagreed by more than the threshold, or "
    "the rounds were too short to time), so the incumbent per-member iteration "
    "runs";

// The calibration's own bounds. Eight rounds is enough that a round's cost
// dominates the loop overhead; three repetitions is what makes a scatter
// computable at all; the budget stops a large matrix from paying an unbounded
// construction cost.
//
// The guard is relative: the margin between the two routes must
// exceed the scatter within them, and the scatter must itself stay
// under the ceiling. A loaded host fails the second test; a graph
// too small for the two routes to differ fails the first; and a
// real difference on a quiet host passes both. The ceiling alone
// would believe a margin of one per cent measured with a scatter
// of five. One sentence covers both failures, because either way
// the measurement did not resolve the two routes.
inline constexpr int kNodeLaneI8CalibrationRounds = 8;
// Below this only the clock is measured. A floor in
// absolute time is the only part of the guard that is not relative.
inline constexpr uint64_t kNodeLaneI8CalibrationFloorNs = 5000ULL;
inline constexpr int kNodeLaneI8CalibrationReps = 3;
inline constexpr uint64_t kNodeLaneI8CalibrationBudgetNs = 200000000ULL;
inline constexpr double kNodeLaneI8CalibrationSpreadCeiling = 1.25;
// The adoption margin: the lane is taken only when its median beats the
// iteration's by this factor. Nearer a tie the choice would follow the
// construction's own timing noise from process to process, so the member
// iteration keeps it.
inline constexpr double kNodeLaneI8CalibrationAdoptMargin = 1.03;

// The int8 lane's padding ceiling, and why it is the int16 constant:
// what a lane is priced against decides the clause, and
// the alternative here is the same kind of object the int16 lane's
// alternative is (a per-member kernel whose row body is scalar below
// sixteen edges), not the float32 one, whose declined route still composes
// an AVX2 edge kernel inside every member. The mean-wave clause is waived for
// the same reason.
inline constexpr size_t kNodeLaneI8PaddingCeilingNumerator =
    kNodeLaneI16PaddingCeilingNumerator;
inline constexpr size_t kNodeLaneI8PaddingCeilingDenominator =
    kNodeLaneI16PaddingCeilingDenominator;

// The graph facts one int8 node-lane preparation reads. The int8 store has no
// `HorizontalBatchInput` of its own (its members run the direct family's
// kernels on their own permuted graphs), so the tiler is handed the shared
// graph and the member orders
// directly.
struct NodeLaneI8Graph {
    int check_count = 0;
    int bit_count = 0;
    int edge_count = 0;
    int member_count = 0;
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    const int* member_orders = nullptr;
    size_t member_order_stride = 0;
};

// The direct family's per-round quantisation, carried to the kernel.
struct NodeLaneI8Transform {
    int offset_q = 0;
    int norm_q15 = 0;
    int mag_max = 127;
    int degree_one_mag = 0;
    int post_max = 0;
    bool transform = false;
    bool sticky = true;
};

// The asynchronous member cohort's live cutoff table, for the int8 member
// store: one word per chunk shot holding the K-th convergence round any
// member has reached so far (unknown until K have), published by the tasks
// as they converge and read by every task as its lanes' round budget
// (bp_simd_engine.hpp, `EngineArgs::shot_cutoff`). The same table and the
// same K-smallest rule the cross-shot cohort streams share, behind an opaque
// handle so the ensemble template does not carry the internal layout.
// Grow-only, like every other scratch here; one per concurrent invocation.
namespace detail {
struct AsyncCohortCutoffState;
}
class AsyncCohortCutoffTable {
public:
    AsyncCohortCutoffTable();
    ~AsyncCohortCutoffTable();
    AsyncCohortCutoffTable(AsyncCohortCutoffTable&&) noexcept;
    AsyncCohortCutoffTable& operator=(AsyncCohortCutoffTable&&) noexcept;
    AsyncCohortCutoffTable(const AsyncCohortCutoffTable&) = delete;
    AsyncCohortCutoffTable& operator=(const AsyncCohortCutoffTable&) = delete;

    // Size the table for `shots` shots at `correction_limit` and reset every
    // word to unknown; `arrival` adds the arrival rule's tickets. Allocates;
    // called once per chunk, outside the team.
    void begin_chunk(std::size_t shots, int correction_limit,
                     bool arrival = false);
    // The engine's budget words, indexed by chunk-local shot id.
    const std::atomic<int>* words() const noexcept;
    // Admit one member's convergence round for a shot; the engine hook.
    static void publish(void* table, int shot, int round) noexcept;
    // The arrival rule's engine hook (`member_cutoff='arrival'`): `arrival`
    // points at an Arrival naming the table and the member its task decodes;
    // the convergence takes the shot's next ticket, whatever its round.
    struct Arrival {
        AsyncCohortCutoffTable* table = nullptr;
        int member = 0;
    };
    static void arrive(void* arrival, int shot, int round) noexcept;
    // The members holding a ticket below the correction limit at `shot`,
    // read after the join that ends the tasks.
    ensemble_detail::MemberMask128 admitted(std::size_t shot) const noexcept;

private:
    std::unique_ptr<detail::AsyncCohortCutoffState> state_;
};

// Per-member layouts and message blocks for the int8 node lane. Grow-only,
// like every other scratch here; each concurrent invocation needs its own.
class HorizontalNodeLaneScratchI8 {
public:
    HorizontalNodeLaneScratchI8();
    ~HorizontalNodeLaneScratchI8();
    HorizontalNodeLaneScratchI8(HorizontalNodeLaneScratchI8&&) noexcept;
    HorizontalNodeLaneScratchI8& operator=(
        HorizontalNodeLaneScratchI8&&) noexcept;
    HorizontalNodeLaneScratchI8(const HorizontalNodeLaneScratchI8&) = delete;
    HorizontalNodeLaneScratchI8& operator=(
        const HorizontalNodeLaneScratchI8&) = delete;

    bool prepared() const noexcept;
    HorizontalBackendKind backend() const noexcept;
    // Owned heap, including opaque records and retained capacities; excludes
    // this wrapper object and allocator metadata. Never allocates or probes.
    std::size_t retained_bytes() const noexcept;
    // Internal parity seam: export slot-major messages in canonical CSR order.
    void export_messages(int member, const int* csr_ptr, std::int8_t* output) const;
    NodeLaneOccupancy occupancy() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    friend HorizontalNodeLanePolicyDecision node_lane_i8_prepare(
        const NodeLaneI8Graph&, bool, HorizontalNodeLaneScratchI8&, bool);
    friend void node_lane_i8_begin_shot(HorizontalNodeLaneScratchI8&, int,
                                        const std::uint8_t*);
    friend void node_lane_i8_round(HorizontalNodeLaneScratchI8&, int,
                                   std::int32_t*,
                                   const NodeLaneI8Transform&);
};

// True when this build has a compiled and runtime-usable int8 node-lane
// object. A batch-one acceleration: the direct
// family's own per-member iteration always exists.
bool node_lane_i8_available(bool avx2_permitted = false) noexcept;
// The 256-bit sibling (sixteen layout lanes as two AVX2 dword halves): true
// where it is compiled and the CPU has AVX2. The process cap is the caller's
// question, asked through the decoder's own `backend=` cap.
bool node_lane_i8_avx2_available() noexcept;
// Primary object: AVX-512 on x86, NEON on AArch64, with its native lane width.
runtime::CpuSimdBackend node_lane_i8_backend() noexcept;
size_t node_lane_i8_vector_width() noexcept;

// Builds one layout at the selected native width per member and answers the
// pooled geometry gate. The primary object is AVX-512 or NEON for this build;
// the AVX2 sibling is taken only where the primary is not permitted and the
// caller admits it (`avx2_permitted`: the store's member iteration is the AVX2
// one). Scratch retains the selected ISA and round entry.
HorizontalNodeLanePolicyDecision node_lane_i8_prepare(
    const NodeLaneI8Graph& graph,
    bool primary_permitted,
    HorizontalNodeLaneScratchI8& scratch,
    bool avx2_permitted = false);

// Seeds one member for one shot: clears its message block, where the store
// clears its edge-major one, and folds the shot's syndrome into the per-tile
// lane masks the rounds read. `syndrome` is in canonical row order (the
// layout carries the member's own row ids, so the permutation is already
// inside it) and it is read here,
// off the hot path.
void node_lane_i8_begin_shot(HorizontalNodeLaneScratchI8& scratch,
                             int member,
                             const std::uint8_t* syndrome);

// One member's round on its own int32-staged posterior.
void node_lane_i8_round(HorizontalNodeLaneScratchI8& scratch,
                        int member,
                        std::int32_t* posterior,
                        const NodeLaneI8Transform& transform);


// The f32 and int16 node-lane capability probes and the f32 round entry,
// run_horizontal_node_lane_round_f32(): part of the node-lane boundary.
// Their definitions are the node-lane driver fragment of the dispatch
// unit.
}  // namespace ldpc::ensemble_simd

#include "../../bp/cpu/simd/node_lane_entry.hpp"

namespace ldpc::ensemble_simd {

// Opaque, reusable per-decoder state: one degree-sorted layer-blocked layout
// per member plus aligned posterior/c2b storage. Building it is O(member_count
// x edge_count) and is done once, never per decode.
class HorizontalNodeLaneScratchF32 {
public:
    HorizontalNodeLaneScratchF32();
    ~HorizontalNodeLaneScratchF32();
    HorizontalNodeLaneScratchF32(HorizontalNodeLaneScratchF32&&) noexcept;
    HorizontalNodeLaneScratchF32& operator=(
        HorizontalNodeLaneScratchF32&&) noexcept;

    HorizontalNodeLaneScratchF32(const HorizontalNodeLaneScratchF32&) = delete;
    HorizontalNodeLaneScratchF32& operator=(
        const HorizontalNodeLaneScratchF32&) = delete;

    // True once horizontal_node_lane_prepare_f32() has built layouts.
    bool prepared() const noexcept;
    // Owned opaque records and vector capacities, excluding this wrapper.
    std::size_t retained_bytes() const noexcept;
    // Per-round lane occupancy of the prepared layouts (zeros when none).
    NodeLaneOccupancy occupancy() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    friend HorizontalNodeLaneShape horizontal_node_lane_prepare_f32(
        const HorizontalBatchInputF32&,
        size_t,
        HorizontalNodeLaneScratchF32&);
    friend HorizontalBatchReport run_horizontal_batch_node_lane_f32(
        const HorizontalBatchInputF32&,
        HorizontalBatchOutputF32&,
        HorizontalNodeLaneScratchF32&,
        bool);
    friend HorizontalBatchReport
    run_horizontal_batch_node_lane_parallel_f32(
        const HorizontalBatchInputF32&,
        HorizontalBatchOutputF32&,
        HorizontalNodeLaneScratchF32&,
        bool);
};

// Builds every member's degree-sorted layer-blocked layout and returns the
// shape the policy consumes. `input.shot_count` and the syndromes are ignored
// here: the layout depends only on the graph, the member orders and the width.
HorizontalNodeLaneShape horizontal_node_lane_prepare_f32(
    const HorizontalBatchInputF32& input,
    size_t vector_width,
    HorizontalNodeLaneScratchF32& scratch);

// The batch-one entry point: byte for byte run_horizontal_batch_scalar's
// semantics (member-major, running complete-round cutoff, zero-syndrome fast
// path, same min-sum transform, strict `<= 0` sign rule). Requires
// shot_count == 1 and a scratch prepared for this exact graph, member set and
// width; throws otherwise (adoption belongs to the caller's policy). Every
// node-lane entry checks the shot count and the prepared shape, and leaves the
// rest to its owner. `avx512_permitted` is the caller's own `backend=` cap, as
// at int16: false runs the two-halves AVX2 object even on a host whose zmm
// object may run.
HorizontalBatchReport run_horizontal_batch_node_lane_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    HorizontalNodeLaneScratchF32& scratch,
    bool avx512_permitted);

// The member-parallel sibling: the same kernel and layouts, run by a member
// team with one slab per member. The members advance on the member pace
// (detail::MemberPace, core/detail/spin_wait.hpp, which states the cutoff and
// what it admits); the team meets once, before it publishes its rows. The raw
// per-member state is the round-major state; `member_processing_order` is inert;
// `thread_count` is a worker request and `effective_workers` reports the width
// that ran. Same guards and capability reasons as the entry above.
HorizontalBatchReport run_horizontal_batch_node_lane_parallel_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    HorizontalNodeLaneScratchF32& scratch,
    bool avx512_permitted);

// ---------------------------------------------------------------------------
// The FLOAT64 node-as-lane object (the width-8 twin)
// ---------------------------------------------------------------------------
//
// The same geometry and layouts as the f32 object, tiled at width 8: the layout
// is precision-independent, so the shape one precision measures is the shape
// the other executes. The lane arithmetic is the f32 kernel's vocabulary port
// to __m512d/__mmask8 (same F+DQ requirement, same flag group, same runtime
// probe). There is no AVX2 sibling: a 256-bit f64 object would halve eight
// lanes to four over identical per-element gather/scatter traffic.
//
// The member-parallel sibling exists for the reason it exists at f32:
// `PathParallelLatency` composes the node-lane object under its member team.
class HorizontalNodeLaneScratchF64 {
public:
    HorizontalNodeLaneScratchF64();
    ~HorizontalNodeLaneScratchF64();
    HorizontalNodeLaneScratchF64(HorizontalNodeLaneScratchF64&&) noexcept;
    HorizontalNodeLaneScratchF64& operator=(
        HorizontalNodeLaneScratchF64&&) noexcept;

    HorizontalNodeLaneScratchF64(const HorizontalNodeLaneScratchF64&) = delete;
    HorizontalNodeLaneScratchF64& operator=(
        const HorizontalNodeLaneScratchF64&) = delete;

    // True once horizontal_node_lane_prepare_f64() has built layouts.
    bool prepared() const noexcept;
    // Owned opaque records and vector capacities, excluding this wrapper.
    std::size_t retained_bytes() const noexcept;
    // Per-round lane occupancy of the prepared layouts (zeros when none).
    NodeLaneOccupancy occupancy() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    friend HorizontalNodeLaneShape horizontal_node_lane_prepare_f64(
        const HorizontalBatchInputF64&,
        size_t,
        HorizontalNodeLaneScratchF64&);
    friend HorizontalBatchReport run_horizontal_batch_node_lane_f64(
        const HorizontalBatchInputF64&,
        HorizontalBatchOutputF64&,
        HorizontalNodeLaneScratchF64&);
    friend HorizontalBatchReport
    run_horizontal_batch_node_lane_parallel_f64(
        const HorizontalBatchInputF64&,
        HorizontalBatchOutputF64&,
        HorizontalNodeLaneScratchF64&);
};

// The f64 object's build/runtime probes: the same F+DQ facts the f32 pair
// answers (one flag-tested group ships both objects), asked separately so a
// capability sentence can name the precision it is about.
bool horizontal_node_lane_f64_compiled() noexcept;
bool horizontal_node_lane_f64_runtime_available() noexcept;
// Is there an f64 node-lane object for this width? Only the build's own
// width (horizontal_node_lane_f64_vector_width()) answers true.
bool horizontal_node_lane_f64_width_available(int width) noexcept;
// The f64 twin's lane count in this build: eight per zmm, two per NEON
// register.
size_t horizontal_node_lane_f64_vector_width() noexcept;

// The f64 twins of the three f32 entries above, contract for contract.
HorizontalNodeLaneShape horizontal_node_lane_prepare_f64(
    const HorizontalBatchInputF64& input,
    size_t vector_width,
    HorizontalNodeLaneScratchF64& scratch);
HorizontalBatchReport run_horizontal_batch_node_lane_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    HorizontalNodeLaneScratchF64& scratch);
HorizontalBatchReport run_horizontal_batch_node_lane_parallel_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    HorizontalNodeLaneScratchF64& scratch);

// The f64 round dispatcher, the sibling of run_horizontal_node_lane_round_f32.
void run_horizontal_node_lane_round_f64(
    const HorizontalBatchInputF64& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    double* posterior,
    double* c2b,
    double* pass_one_posterior,
    bool initial_round);

// ---------------------------------------------------------------------------
// The INT16 node-as-lane object
// ---------------------------------------------------------------------------
//
// The same geometry and layouts as the f32 object above: the layout is a
// function of the graph, member orders and width alone, so the shape one
// precision measures is the shape the other executes. The policy function is
// shared, but its parameters are not: Int16 waives the mean-wave clause and
// uses its own 37/20 padding ceiling because its alternative member
// kernel has a different cost. The message arithmetic is saturating epi16
// with an int32-staged posterior (AVX-512 has no 16-bit gather), and the object
// additionally needs AVX512BW + AVX512VL.
//
// The member-parallel sibling exists at this precision too, and for the same
// reason it exists at f32: `PathParallelLatency` composes the node-lane object
// under its member team, so the minimum-latency configuration is ensembling
// plus a vector kernel inside every member thread.
class HorizontalNodeLaneScratchI16 {
public:
    HorizontalNodeLaneScratchI16();
    ~HorizontalNodeLaneScratchI16();
    HorizontalNodeLaneScratchI16(HorizontalNodeLaneScratchI16&&) noexcept;
    HorizontalNodeLaneScratchI16& operator=(
        HorizontalNodeLaneScratchI16&&) noexcept;

    HorizontalNodeLaneScratchI16(const HorizontalNodeLaneScratchI16&) = delete;
    HorizontalNodeLaneScratchI16& operator=(
        const HorizontalNodeLaneScratchI16&) = delete;

    // True once horizontal_node_lane_prepare_i16() has built layouts.
    bool prepared() const noexcept;
    // Owned opaque records and vector capacities, excluding this wrapper.
    std::size_t retained_bytes() const noexcept;
    // Per-round lane occupancy of the prepared layouts (zeros when none).
    NodeLaneOccupancy occupancy() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    friend HorizontalNodeLaneShape horizontal_node_lane_prepare_i16(
        const HorizontalBatchInputI16&,
        size_t,
        HorizontalNodeLaneScratchI16&);
    friend HorizontalBatchReport run_horizontal_batch_node_lane_i16(
        const HorizontalBatchInputI16&,
        HorizontalBatchOutputI16&,
        HorizontalNodeLaneScratchI16&,
        bool);
    friend HorizontalBatchReport
    run_horizontal_batch_node_lane_parallel_i16(
        const HorizontalBatchInputI16&,
        HorizontalBatchOutputI16&,
        HorizontalNodeLaneScratchI16&,
        bool);
};

// The int16 twin of horizontal_node_lane_prepare_f32(): identical layouts,
// identical returned shape, int16/int32 storage. `input.shot_count` and the
// syndromes are ignored here.
HorizontalNodeLaneShape horizontal_node_lane_prepare_i16(
    const HorizontalBatchInputI16& input,
    size_t vector_width,
    HorizontalNodeLaneScratchI16& scratch);

// The int16 batch-one entry point: byte for byte
// run_horizontal_batch_scalar<int16_t>'s semantics (member-major, running
// complete-round cutoff, zero-syndrome fast path, the same quantised min-sum
// transform, strict `<= 0` sign rule). Posterior rows are published in the
// message format, exactly as the cross-shot int16 object publishes them; the
// caller dequantises at the member-posterior boundary. Requires
// shot_count == 1 and a scratch prepared for this exact graph, member set and
// width; throws otherwise (adoption belongs to the caller's policy).
// `avx512_permitted` is the caller's own `backend=` cap: false narrows this
// call to the 256-bit object even on a host that has the wider one, which is
// what makes a per-decoder cap reach the kernel. It defaults true (no cap).
HorizontalBatchReport run_horizontal_batch_node_lane_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalNodeLaneScratchI16& scratch,
    bool avx512_permitted = true);

// The int16 twin of run_horizontal_batch_node_lane_parallel_f32(), with the
// same team, pace and contract. Same guards and capability reasons as the
// entry above, and the same message-format publication.
HorizontalBatchReport run_horizontal_batch_node_lane_parallel_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalNodeLaneScratchI16& scratch,
    bool avx512_permitted = true);

HorizontalBackendCapabilities horizontal_backend_capabilities() noexcept;

// The backend a SIMD request resolves to on this process, after compile-time
// availability, runtime CPUID/XCR0 detection and the width policy above.
// Returns HorizontalBackendKind::Scalar when no SIMD object is reachable. The
// result is process-stable: capabilities and the typed process cap are
// cached.
HorizontalBackendKind horizontal_selected_backend_kind() noexcept;

// Lanes per tile for horizontal_selected_backend_kind(). Returns
// kHorizontalVectorWidthAvx2 when no SIMD object is reachable, so a caller that
// prices tiles before checking availability still prices a sane shape; the
// eligibility checks that follow are what actually decline.
size_t horizontal_selected_vector_width() noexcept;

// The process-default backend resolution: the typed process cap.
struct HorizontalRuntimeLevers {
    HorizontalBackendKind selected_backend = HorizontalBackendKind::Scalar;
    size_t selected_vector_width = 0;
    HorizontalBackendCapabilities capabilities;
};

HorizontalRuntimeLevers horizontal_runtime_levers() noexcept;

// The float32 cross-shot entry. It runs the object of the width the call states
// (`input.vector_width`; zero means the process-selected width) where this
// runtime provides it, and throws when no SIMD backend is available. The caller,
// SerialScheduleEnsemble, has checked the graph, the channel, the member set
// and the syndromes.
HorizontalBatchReport run_horizontal_batch_prevalidated_force_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    HorizontalBatchScratchF32& scratch);

// The f64 twin of the entry above. It routes the same driver at half the
// lanes per register (AVX2 w4, AVX-512 w8).
HorizontalBatchReport run_horizontal_batch_prevalidated_force_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    HorizontalBatchScratchF64& scratch);

// The int16 cross-shot entry. Same driver, same span stream, same seeding and
// accounting; the lane value type selects the saturating arithmetic of
// bp_fixed_point.hpp. A register holds 16 shots with AVX2, 32 with AVX-512BW
// and 8 with NEON.
// The wide object uses a separate uint32_t decision-mask slab, so the float
// and AVX2 worker layouts keep uint16_t hot storage.
HorizontalBatchReport run_horizontal_batch_prevalidated_force_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalBatchScratchI16& scratch);


// The int16 scalar oracle, exported so the parity suites can hold the lanes
// to it directly. Byte-identical to what the lanes publish, by construction:
// both execute the primitives of bp_fixed_point.hpp.
HorizontalBatchReport run_horizontal_batch_scalar_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output);

// The member-parallel int16 scalar team's state: one posterior row and one
// c2b block per member, so each member of the team owns its working arrays
// outright and the team shares only the fixed member-indexed status words.
// Grow-only, like every other scratch here: sized off the call that needs
// it and kept, so a steady decoder allocates exactly once.
struct HorizontalScalarMemberScratchI16 {
    // One slab of `bits + 1` values per member: the edge-row object reads each
    // posterior value as the low half of a dword, so a slab's last column
    // reads the slab's own trailing value and never the next member's.
    std::vector<std::int16_t> posterior;
    std::vector<std::int16_t> c2b;
    // Rows of at least kEdgeRowI16Width edges run the int16 edge-row object
    // (serial_ensemble_edge_i16.hpp) where this host has one: the widest tier
    // this cap admits, Scalar for none. The engine sets it from node_lane_mode
    // (Off is the literal scalar control) and its own cap; the per-worker row
    // caches (int16 words) are sized by the team.
    runtime::CpuSimdBackend edge_lanes = runtime::CpuSimdBackend::Scalar;
    std::vector<std::int16_t> edge_row_cache;
    std::vector<std::uint8_t> member_converged;
    std::vector<int> member_rounds;
    std::vector<std::exception_ptr> worker_exceptions;

    // Grow to what this shape needs and keep it. A shape change re-sizes;
    // repeated calls at one shape touch nothing: the vectors' own sizes are
    // the shape, so there is no stored count that could disagree with them.
    void prepare(int members, int bits, int edges, int workers);
};

// The member-parallel int16 scalar team. One shot on the member pace
// (detail::MemberPace, core/detail/spin_wait.hpp), as the f32 scalar member
// team and the int16 node-lane team run it.
//
// The per-member arithmetic is the same code the int16 scalar oracle runs, so
// a round of this executor and a round of the batch-one tile publish the same
// bytes; what differs is the schedule and the partition. The raw per-member
// state is therefore the round-major state.
//
// `member_processing_order` is inert, as it is on the node-lane team;
// `input.thread_count` is the worker request, capped at the member count;
// `effective_workers` reports the partition that ran.
HorizontalBatchReport run_horizontal_batch_scalar_member_parallel_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalScalarMemberScratchI16& scratch);

// The member-posterior boundary's bulk conversion, where the integer route
// stops being integer: `count` Q-format codes scaled by `step` (a power of
// two) into the caller's float block. It is a separate entry
// because the call site is compiled at the baseline
// ISA, while this one dispatches to the same AVX2 object the decode ran on.
//
// Exact at every width. An int16 widens to float and to double without rounding
// and a power-of-two scale is exact, so the vector and scalar
// forms are the same bytes. The saturation tally is
// fixed_point_saturated_count() below. `forced`/`cap` are the decoder's own
// `backend=` cap, which bounds the object the conversion runs on as the process
// cap does.
void fixed_point_dequantise(const std::int16_t* source,
                            float* destination,
                            size_t count,
                            float step,
                            bool forced,
                            runtime::CpuSimdBackend cap) noexcept;
void fixed_point_dequantise(const std::int16_t* source,
                            double* destination,
                            size_t count,
                            double step,
                            bool forced,
                            runtime::CpuSimdBackend cap) noexcept;
// The saturation tally on its own: how many of `count` codes sit exactly at the
// format's symmetric ceiling. The tally is a property of the whole published
// block and must not depend on which rows a caller happened to read, while the
// conversion is per row and on demand; keeping them separate is what lets the
// member-posterior boundary convert lazily. It counts the block its route
// produced (SerialEnsembleCounters::saturated_member_posteriors says when two
// routes, or two AsyncMemberCohort calls, produce different blocks).
uint64_t fixed_point_saturated_count(const std::int16_t* source,
                                     size_t count,
                                     bool forced,
                                     runtime::CpuSimdBackend cap) noexcept;

// The int8 store's boundary on the same objects: its codes dequantised (exact
// as above: an int8 widens without rounding), and its strict signs packed
// LSB first into ceil(count / 8) bytes, a bit set where the code is <= 0
// (the dequantised value's sign, so a projection of the packed row reads the
// member's hard decision without the dequantised memo).
void fixed_point_dequantise(const std::int8_t* source,
                            float* destination,
                            size_t count,
                            float step,
                            bool forced,
                            runtime::CpuSimdBackend cap) noexcept;
void fixed_point_dequantise(const std::int8_t* source,
                            double* destination,
                            size_t count,
                            double step,
                            bool forced,
                            runtime::CpuSimdBackend cap) noexcept;
void pack_nonpositive(const std::int8_t* source,
                      size_t count,
                      std::uint8_t* packed,
                      bool forced,
                      runtime::CpuSimdBackend cap) noexcept;

// True when this build has a compiled and runtime-usable int16 cross-shot
// object admitted by the typed process cap. It is the all-horizontal Int16
// Force capability: construction
// rejects when false.
bool horizontal_i16_available() noexcept;

// The f64 route's capability answer: true when a compiled and runtime-usable
// f64 cross-shot object exists on this process. Separate from the f32 answer
// because the widths differ, and a caller that prices tiles must price the
// right ones.
bool horizontal_f64_available() noexcept;

// The backend kind and lanes per tile an f64 SIMD request resolves to; the
// f64 twins of horizontal_selected_backend_kind() / _vector_width().
HorizontalBackendKind horizontal_selected_backend_kind_f64() noexcept;
size_t horizontal_selected_vector_width_f64() noexcept;

// The reason an f64 call has no cross-shot SIMD route at all, for the
// ensemble's Force rejection and Auto decline.
inline constexpr const char* kHorizontalF64NoObjectReason =
    "no float64 cross-shot SIMD object is usable on this runtime";

}  // namespace ldpc::ensemble_simd

#include "serial_ensemble_vertical_i16_backend.inc"

namespace ldpc::ensemble_simd {

// The one f64 combination the node lane refuses, with the reason the
// ensemble reports: the INT16 store on the f64 lane,
// whose node-lane objects exist on the f32 lane only and whose route stays the
// integer member team.
inline constexpr const char* kNodeLaneF64Reason =
    "the int16 message store's node-lane objects serve the float32 lane; an "
    "f64 int16 ensemble keeps the integer member team";

// The int8 store's structural node-lane decline. The store has batch-one
// node-lane objects (AVX-512, AVX2 and NEON) and times the one its member iteration
// pairs with wherever the shared adoption policy admits the shape. Two
// things refuse it structurally, and this sentence is for
// those: the lane gathers and scatters the posterior the direct family's vector
// per-member kernel stages as int32, so without a kernel of the lane's own ISA
// there is nothing for it to address; and its lanes are check rows, so a
// vertical member set has no rows of its own to tile. A geometry decline
// carries the shared node-lane vocabulary instead, not this.
inline constexpr const char* kNodeLaneInt8StoreReason =
    "the int8 member store's node lane needs the direct family's vector "
    "per-member kernel of its own ISA to stage a posterior in and a "
    "horizontal member set to tile check rows from; without both the member "
    "team runs that family's int8 serial iteration per member";
// The same store's answer to the cross-shot Auto pricing when its own
// cross-shot route (the direct family's int8 inter-frame engine run
// member-major, on the layered engine for a horizontal member set and on the
// vertical engine for a bit-permuted one) is not reachable: no vector
// object in this build or none under this cap. Then the batch runs the member
// loop per shot and says so. The float tile is never priced for the store.
inline constexpr const char* kInt8StoreNoCrossShotReason =
    "the int8 member store's cross-shot route is unavailable under this "
    "build, cap or graph; the batch runs the int8 member loop per shot";
// The repair pipelines' answer for the same store, published only where the
// member-major engine is not reachable for this call: fewer active shots than
// the store's per-shot crossover, `simd_mode=Off`, or no vector int8 object
// under this build, cap and graph.
// The route itself exists on these classes: their stage-one loop is replaced
// by the whole-batch driver, which leaves them the compacted failure pair
// their repair stage consumes. Where it is not taken, stage one runs the int8
// member loop per shot, which decodes in int8 exactly as the store's
// single-shot route does. The float cross-shot tile is never entered either
// way, because answering an int8 request through it would publish a float
// ensemble's bytes under the user's `precision='i8'`.
inline constexpr const char* kInt8StorePipelineNoCrossShotReason =
    "the int8 member store's cross-shot route is not reachable for this "
    "call; stage one runs the int8 member loop per shot";
// The int8 store's `simd_mode=Force` refusal, in the capability voice the
// int16 store uses for the same fact.
inline constexpr const char* kInt8StoreForceUnavailableReason =
    "the int8 cross-shot route is unavailable in this build or CPU: "
    "simd_mode=force names the direct family's int8 inter-frame engine and no "
    "vector object is reachable under this cap or for this graph; use auto or "
    "off";

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_HPP
