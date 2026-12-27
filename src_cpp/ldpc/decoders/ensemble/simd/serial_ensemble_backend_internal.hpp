// serial_ensemble_backend_internal.hpp
//
// What the baseline dispatcher and the units for each instruction set share
// behind serial_ensemble_backend.hpp: the workers' state (posteriors, c2b
// messages and the packed syndromes) and the entries of the kernels. It
// contains no intrinsic type.
//
// The parts that belong to BP's node lane
// (bp/cpu/simd/aligned_lane_storage.hpp, node_lane_layout.hpp and
// node_lane_isa_probes.hpp) are included one by one at the place where this
// header needs them. serial_ensemble_dispatch.cpp defines their tiler and
// probes.
//
// The symbols are explained in serial_ensemble_backend.hpp; min3 is the third
// smallest |message| of a row.

#ifndef LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_INTERNAL_HPP
#define LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_INTERNAL_HPP

#include "serial_ensemble_backend.hpp"

#include "../../bp/shared/bp_row_cache.hpp"
#include "../../bp/shared/bp_numerics.hpp"
#include "../../bp/cpu/support/decision_parity.hpp"
#include "../../../runtime/cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

// AlignedAllocator / AlignedVector: part of the node-lane boundary.
#include "../../bp/cpu/simd/aligned_lane_storage.hpp"

namespace ldpc::ensemble_simd::detail {

// The vertical row summary keeps three argmin edge ids, a trusted-prefix
// length and a sign parity per check row per lane, all as 32-bit integers in
// the same lane-contiguous layout the float state uses. They are loaded and
// stored with aligned vector moves, so they need the
// same allocator the float vectors use.
using AlignedIntVector = AlignedVector<int>;

// The width of one vertical summary index lane, and
// it is a property of the message store.
//
//   * float32 / float64: a 32-bit lane holding the global CSR edge id, which
//     is what the maintained scalar kernel keeps and what the two float
//     vertical objects compare against;
//   * int16: a 16-bit lane holding the edge's position in its row. A
//     two-byte lane cannot hold an arbitrary edge id, while a row's degree
//     fits one (the ensemble's routes decline a longer row), and pairing the
//     indices with the magnitudes at the same lane width is the whole point of
//     the format: a 32-bit index block would put the summary's bytes back
//     where the float object has them. Position and id differ by the row's
//     constant `start`, so `edge == min1_edge` and
//     `position == min1_position` are the same predicate and "the later edge
//     wins an exact tie" is the same relation under both.
template <typename Scalar>
using VerticalIndex =
    std::conditional_t<std::is_integral_v<Scalar>, std::int16_t, int>;

template <typename Scalar>
using AlignedVerticalIndexVector = AlignedVector<VerticalIndex<Scalar>>;

// Per-shot convergence-cutoff state for one worker's span, indexed by position
// in the span, not by lane. Sized to correction_limit ints
// per shot: 13 bytes per shot at K=1, 21 at K=3, so
// a 1104-shot chunk costs at most ~23 KB.
struct SpanCutoffState {
    // [span_position * correction_limit + k], ascending.
    std::vector<int> earliest_rounds;
    std::vector<int> earliest_counts;
    std::vector<int> cutoff_round;
    std::vector<uint8_t> cutoff_known;

    // ISA linkage discipline: prepare()/reset() are free functions in the
    // baseline dispatch TU (as members they would be COMDAT and each per-ISA
    // TU would emit its own vector-growth/fill bodies, the AVX-512 copy with
    // EVEX); called once per span, so the out-of-line call is free.
};

// Grow this span's cutoff arrays to hold `span_capacity` shots.
void prepare_span_cutoff(SpanCutoffState& cutoff,
                         std::size_t span_capacity,
                         int correction_limit);

// Member 0's empty state, and the only legitimate reset point.
void reset_span_cutoff(SpanCutoffState& cutoff,
                       std::size_t span_size,
                       int max_iterations);

// Unknown, for the shared table below: a value no lane round can reach, so
// `retired()` is false while the cutoff is unestablished and the stream's own
// budget branch ends the lane instead, in the same round and with the same
// published `iterations` a max_iterations cutoff would give.
// A sentinel because it also makes "this shot's cutoff
// is proven" readable from the packed word alone, which is what lets the
// K = 1 table drop its guard and its K-smallest list entirely.
inline constexpr int kAsyncCohortCutoffUnknown =
    std::numeric_limits<int>::max();

// The asynchronous member cohort's shared per-shot cutoff state.
// SpanCutoffState is private to one worker and indexed by span position; the
// cohort gives each member its own worker, so the same K-smallest rule is
// published across workers in one table for the whole call, indexed by
// position in the compacted `nonzero_shots`. Layout: `cutoff` is
// packed (one 4-byte atomic per shot; eight lanes of a tile share a line)
// because it is read once per active lane per round and written at most
// `member_count` times per shot.
//
// Two regimes, one rule. At `correction_limit == 1` the K-smallest list is a
// single slot and its K-th entry is the minimum convergence round of the
// shot's members, so the whole insertion is a monotone atomic-min CAS on the
// packed word: no guard, no list, no counts, and no write to a shared
// `atomic_flag` line that 64 unrelated shots sit on. K > 1 keeps the guarded
// K-smallest table, whose `guard` serialises the O(correction_limit)
// insertion while the read path never takes it. Both publish the same
// monotone non-increasing sequence, which is the contract the retirement rule
// rests on. The arrival rule (kScheduleArrival) is a third writer on the
// same word: tickets instead of the order statistic, and a single drop to 0 at
// the K-th ticket (non-increasing too).
struct AsyncCohortCutoffState {
    // [position], packed. `kAsyncCohortCutoffUnknown` until `correction_limit`
    // convergences have been admitted; only ever decreasing afterwards.
    std::unique_ptr<std::atomic<int>[]> cutoff;
    // [position]. Guards `earliest_rounds`/`earliest_counts` for this shot.
    // Empty at `correction_limit == 1`, where the CAS above is the insertion.
    std::unique_ptr<std::atomic_flag[]> guard;
    // [position * correction_limit + k], ascending: the same K-smallest list
    // the span stream keeps per worker, under the guard above. Both empty at
    // `correction_limit == 1`.
    std::vector<int> earliest_rounds;
    std::vector<int> earliest_counts;
    // Shots the two arrays above are sized for. Grow-only, like every other
    // cross-shot scratch pool.
    std::size_t capacity = 0;
    // Entries per shot in `earliest_rounds`. The table is rebuilt when the
    // correction limit changes, because the stride is part of the layout.
    int correction_limit = 0;
    // The arrival rule (kScheduleArrival), set per chunk by the prepare call.
    // [position] the shot's next ticket, taken by each convergence in the
    // order it reaches the table; [position * 2 + word] the members holding
    // a ticket below `correction_limit`, read after the join. The K-th ticket
    // drops `cutoff` to 0, which retires every lane of the shot at its next
    // round and is a value no complete-round cutoff takes (a convergence
    // round is at least 1). Allocated only by a chunk that runs the rule.
    bool arrival = false;
    std::unique_ptr<std::atomic<int>[]> tickets;
    std::unique_ptr<std::atomic<std::uint64_t>[]> admitted;
    std::size_t arrival_capacity = 0;
};

// Where one stream records what it was doing when a traits call threw, so the
// driver can decide after the join whether the failure was one the round-major
// scalar oracle could ever have raised. Stream-local: no other worker reads it
// before the join.
struct AsyncCohortProgress {
    // The member this stream owns, and the last complete round it finished.
    int member = -1;
    int completed_round = 0;
    // The lanes that were still active, the shot each lane held, and the round
    // that lane's shot started at.
    std::uint32_t active_bits = 0;
    std::size_t lane_shot[32] = {};
    int lane_start[32] = {};
    // Complete-round publication: compacted shots for which this stream has
    // written the whole `(shot, member)` state the finaliser reads, counted as
    // each export happens, so a stream that throws carries an accurate count
    // of what it had made visible.
    std::size_t published = 0;
    // Compacted shots this stream has bound to a lane, published or not.
    std::size_t bound = 0;
};

// One stream's parked failure, resolved after the join.
struct AsyncCohortStreamRecord {
    // Out of line, in the baseline serial_ensemble_scalar.cpp: value-initialising
    // a record this size is a wide zero-fill, and a cross-shot object that
    // instantiated it would emit that fill under an ISA-neutral name. One
    // baseline definition, called from everywhere. The table is grown once per
    // chunk, so the call is not on a per-shot path.
    AsyncCohortStreamRecord();

    std::exception_ptr error;
    AsyncCohortProgress progress;
    // Compacted shots this stream was given; `progress.bound` counts how many
    // of them it ever bound to a lane.
    std::size_t owned_shots = 0;
};

// Grow this call's table to `shot_count` compacted shots, with the arrival
// rule's tickets and masks when `arrival`. Allocates, so it is called once per
// chunk from outside the parallel region.
void prepare_async_cohort_cutoff(AsyncCohortCutoffState& cutoff,
                                 std::size_t shot_count,
                                 int correction_limit,
                                 bool arrival = false);

// The empty state, and the only legitimate reset point: once per chunk, before
// the team starts.
void reset_async_cohort_cutoff(AsyncCohortCutoffState& cutoff,
                               std::size_t shot_count);

// Admit one member's convergence `round` for the shot at `position`: the
// K = 1 atomic-min CAS, or the guarded K-smallest insertion whose K-th entry
// is published once K rounds are in. The one rule every cohort writer uses,
// cross-shot stream or int8 member task; the published sequence is
// non-increasing either way, which is what the retirement rule rests on.
void async_cohort_admit(AsyncCohortCutoffState& cutoff, std::size_t position,
                        int round) noexcept;

// The arrival rule's writer, the ticket in place of the order statistic: the
// member takes the shot's next ticket; one below `correction_limit` marks it
// admitted, and the K-th drops the shot's cutoff word to 0. A member arriving
// after that holds no ticket below K and is not a candidate.
void async_cohort_arrive(AsyncCohortCutoffState& cutoff, std::size_t position,
                         int member) noexcept;

// The members admitted at `position` under the arrival rule, as the two mask
// words (members 0-63, 64-127). Read after the join that ends the members'
// writes. Raw words, so a per-ISA caller instantiates no mask member function.
void async_cohort_admitted_words(const AsyncCohortCutoffState& cutoff,
                                 std::size_t position,
                                 std::uint64_t* words) noexcept;

// Bytes the table's blocks hold, for the residency model: four, and the two
// arrival blocks where they are allocated. The blocks are grow-only, so an
// instance reconfigured from K > 1 down to K = 1 keeps charging the guard
// allocation its new correction limit no longer reads: the model
// prices the upper bound a further call could reach without allocating.
std::size_t async_cohort_cutoff_bytes(
    const AsyncCohortCutoffState& cutoff) noexcept;

// The bit-packed syndrome rows the cross-shot backends read: every consumer
// reduces a byte to a bit, so the packed form removes 8x read amplification
// and nothing else (the consumed value is unchanged; byte-neutral by
// construction). `last_mask` is needed: is_zero() tests whole bytes and
// a caller-supplied array's bits above check_count are not ours to trust.
struct PackedSyndromeView {
    const std::uint8_t* rows = nullptr;
    std::size_t stride = 0;          // bytes per shot
    std::size_t bytes_per_shot = 0;  // ceil(check_count / 8)
    std::uint8_t last_mask = 0xFFU;

    [[nodiscard]] bool test(std::size_t shot, int row) const noexcept {
        const std::size_t index =
            shot * stride + (static_cast<std::size_t>(row) >> 3U);
        return ((rows[index] >> (static_cast<unsigned>(row) & 7U)) & 1U) != 0U;
    }

    [[nodiscard]] bool is_zero(std::size_t shot) const noexcept {
        if (bytes_per_shot == 0) {
            return true;
        }
        const std::uint8_t* row = rows + shot * stride;
        const std::size_t whole = bytes_per_shot - 1U;
        for (std::size_t index = 0; index < whole; ++index) {
            if (row[index] != 0U) {
                return false;
            }
        }
        return (row[whole] & last_mask) == 0U;
    }
};

// Resolve the packed rows for one call: a view of the caller's array when it
// supplied one, otherwise an empty view (the byte path). Defined in the
// baseline dispatch TU (ISA linkage discipline: it must not be COMDAT-emitted
// by both ISA objects).
template <typename Scalar>
PackedSyndromeView resolve_packed_syndromes(
    const HorizontalBatchInput<Scalar>& input);

// Scalar type. `Scalar` is float, double or int16_t: the cross-shot route
// stores every lane value at the ensemble's own message precision, so an f64
// ensemble's lanes are eight bytes wide (and an int16 store's two) and its tile
// holds proportionally fewer (more) shots at the same register width. Nothing
// else about the record changes with it: the lane masks, the decision bits
// and the cutoff record are integer state either way.
template <typename Scalar>
struct WorkerScratch {
    // One member at a time: [bit][lane] and [edge][lane].
    AlignedVector<Scalar> posterior;
    // Message storage: one value per edge per lane.
    AlignedVector<Scalar> c2b;
    // Members 0 and 1's round-minimum planes, [bit][lane] like `posterior`
    // and one member at a time (span_history_round()); sized only under
    // kScheduleRoundMinimumHistory, empty otherwise.
    AlignedVector<Scalar> history;
    // The fused fold's hand-off, set by the span stream for one convergence
    // test of a full tile that is not a first round: a kernel whose
    // build_decision_bits() folds every lane's posterior into this tile
    // (`min(posterior, held)`, posterior first (the round-minimum rule), and
    // the posterior itself in the lanes `fused_fresh` names, which this round
    // seeded) clears it; a kernel that does not leaves it set, and the span
    // stream folds that round itself.
    Scalar* fused_history = nullptr;
    uint32_t fused_fresh = 0;
    // The non-finite lanes of the last decision pass: bit l set when lane l's
    // posterior held a non-finite value at any bit (span_nonfinite_lanes). A
    // floating kernel's build_decision_bits() writes it and sets
    // `lane_nonfinite_valid`, and the compact export reads it: the export
    // runs after the convergence test of the round its lanes retired in, on
    // the posterior that test read. A kernel that does not leaves it unset
    // and the export scans the tile itself.
    uint32_t lane_nonfinite = 0;
    bool lane_nonfinite_valid = false;
    // One packed requested-syndrome lane mask per check row, kept packed
    // (AVX-512 uses the bits as an opmask, and AVX2 expands them as it reads
    // them). Under refill the lane-to-shot binding differs between
    // members: `syndrome_lane_seed` holds the span-head binding, built once per
    // span; `syndrome_lane_bits` is restored from it at every member start and
    // rewritten in place at every boundary.
    std::vector<uint32_t> syndrome_lane_bits;
    std::vector<uint32_t> syndrome_lane_seed;
    // One hard-decision lane mask per bit, rebuilt once per convergence test:
    // `posterior <= 0` is a pure function of the bit, and the row fold is
    // integer XOR over the same canonical CSR coordinates, so vector loads
    // drop from edge_count to bit_count without changing a decision. Widths up
    // to 16 use the uint16_t slab; a width-32 int16 object uses the sibling
    // uint32_t slab instead, so widening the integer route does not double the
    // float/AVX2 hot path's decision-mask bytes.
    std::vector<uint16_t> decision_bits;
    std::vector<uint32_t> decision_bits_wide;
    // The call's packed syndrome rows. Set once per call by
    // prepare_worker_scratch_team(); read by span_seed_syndrome_bits() and
    // span_write_syndrome_bits(), which already take `scratch`. Non-owning:
    // the storage is either the caller's array or the driver's packing
    // scratch, both of which outlive the call.
    PackedSyndromeView packed_syndromes;
    // Vertical-axis lane state, grown only when the call has a VerticalBits
    // member (an all-H worker's footprint is unchanged). The vertical iteration
    // reuses `posterior` and `c2b` (bit-to-check messages on this axis) and
    // adds the per-row min-sum summary the maintained scalar kernel keeps live
    // plus the two per-column temporaries the fused parking schedule parks
    // partials in. Summary fields, all [check][lane]: the three smallest
    // |message| under the key (|value|, -edge_id), their argmin indices (global
    // CSR edge ids on the float stores, positions in the row at int16), the
    // trusted-prefix length `known` in [0, 3], and the sign parity seeded with
    // the row's syndrome bit (the third minimum repairs an eviction in O(1)).
    AlignedVector<Scalar> row_min1;
    AlignedVector<Scalar> row_min2;
    AlignedVector<Scalar> row_min3;
    AlignedVerticalIndexVector<Scalar> row_min1_edge;
    AlignedVerticalIndexVector<Scalar> row_min2_edge;
    AlignedVerticalIndexVector<Scalar> row_min3_edge;
    AlignedVerticalIndexVector<Scalar> row_known;
    AlignedVerticalIndexVector<Scalar> row_parity;
    // [D][lane], indexed by CSC position inside the column. This
    // preserves the canonical column's stable
    // incident-edge order through the forward and backward scans.
    AlignedVector<Scalar> column_parked;
    AlignedVector<Scalar> column_message;
    // The shot-independent start summary, broadcast at every member start and
    // refill (every vertical shot begins from b2c[k] == channel[column(k)], so
    // only the parity moves, by the row's syndrome bit); flat arrays for a
    // straight scan, owned per worker (first-touched by its owner).
    AlignedVector<Scalar> template_min1;
    AlignedVector<Scalar> template_min2;
    AlignedVector<Scalar> template_min3;
    AlignedVerticalIndexVector<Scalar> template_min1_edge;
    AlignedVerticalIndexVector<Scalar> template_min2_edge;
    AlignedVerticalIndexVector<Scalar> template_min3_edge;
    AlignedVerticalIndexVector<Scalar> template_known;
    AlignedVerticalIndexVector<Scalar> template_parity;
    // Per-shot cutoff state for this worker's span, carried across
    // re-seeds (loaded, never reset except at span start = member 0).
    SpanCutoffState cutoff;
    // Which schedule and storage form the pools are bound to, so a transition
    // can be told from a repeat (0 = nothing bound; bind_worker_storage_mode()
    // owns the encoding and the release rule). Grow-only within one
    // member-major mode; exact-fit under the asynchronous cohort.
    std::uint8_t storage_mode = 0;
};

using WorkerScratchF32 = WorkerScratch<float>;
using WorkerScratchF64 = WorkerScratch<double>;
// The int16 message store: two bytes per lane, so a worker's posterior and
// c2b vectors are half the bytes of the f32 team at twice the shots per tile.
using WorkerScratchI16 = WorkerScratch<std::int16_t>;

// Bytes of vertical-axis control block inside one worker record (the vector
// objects `row_min1` .. `template_parity`, empty on every all-horizontal
// call). The per-worker resident price charges the record once and asks
// which bytes a worker touches; read from the record's own layout so a block
// added or removed moves the figure with it. The assertion keeps `offsetof`
// well defined (a non-standard-layout record fails the build here).
template <typename Scalar>
inline constexpr size_t vertical_worker_control_block_bytes() noexcept {
    static_assert(std::is_standard_layout_v<WorkerScratch<Scalar>>,
                  "the worker record must stay standard layout: the vertical "
                  "control-block size is read from its own field offsets");
    return offsetof(WorkerScratch<Scalar>, cutoff) -
           offsetof(WorkerScratch<Scalar>, row_min1);
}

// The `storage_mode` encoding, named once so the release path and the bind
// path cannot disagree about which storage form the pools hold. Bits 0 and 1
// are not used.
inline constexpr std::uint8_t kStorageModeBound = 4U;
// The asynchronous member cohort is the priced mode: exact-fit (its
// whole-team ceiling is an admission gate) with the member-major storage
// form, so it must be distinguishable from an ordinary grow-only call.
inline constexpr std::uint8_t kStorageModeAsyncCohort = 8U;

// Summed capacity, in bytes, of every body one worker record retains, the
// horizontal and the vertical ones alike: the worker bytes that
// horizontal_cohort_residency() reads back.
template <typename Scalar>
inline std::size_t async_cohort_worker_retained_bytes(
    const WorkerScratch<Scalar>& worker) noexcept {
    const auto charge = [](std::size_t elements,
                           std::size_t element_bytes) noexcept {
        return elements * element_bytes;
    };
    std::size_t bytes = 0;
    bytes += charge(worker.posterior.capacity(), sizeof(Scalar));
    bytes += charge(worker.c2b.capacity(), sizeof(Scalar));
    bytes += charge(worker.history.capacity(), sizeof(Scalar));
    bytes += charge(worker.syndrome_lane_bits.capacity(),
                    sizeof(std::uint32_t));
    bytes += charge(worker.syndrome_lane_seed.capacity(),
                    sizeof(std::uint32_t));
    bytes += charge(worker.decision_bits.capacity(), sizeof(std::uint16_t));
    bytes += charge(worker.decision_bits_wide.capacity(),
                    sizeof(std::uint32_t));
    bytes += charge(worker.cutoff.earliest_rounds.capacity(), sizeof(int));
    bytes += charge(worker.cutoff.earliest_counts.capacity(), sizeof(int));
    bytes += charge(worker.cutoff.cutoff_round.capacity(), sizeof(int));
    bytes += charge(worker.cutoff.cutoff_known.capacity(),
                    sizeof(std::uint8_t));
    bytes += charge(worker.row_min1.capacity(), sizeof(Scalar));
    bytes += charge(worker.row_min2.capacity(), sizeof(Scalar));
    bytes += charge(worker.row_min3.capacity(), sizeof(Scalar));
    bytes += charge(worker.row_min1_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.row_min2_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.row_min3_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.row_known.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.row_parity.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.column_parked.capacity(), sizeof(Scalar));
    bytes += charge(worker.column_message.capacity(), sizeof(Scalar));
    bytes += charge(worker.template_min1.capacity(), sizeof(Scalar));
    bytes += charge(worker.template_min2.capacity(), sizeof(Scalar));
    bytes += charge(worker.template_min3.capacity(), sizeof(Scalar));
    bytes += charge(worker.template_min1_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.template_min2_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.template_min3_edge.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.template_known.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    bytes += charge(worker.template_parity.capacity(),
                    sizeof(VerticalIndex<Scalar>));
    return bytes;
}

// The per-worker bodies an async stream reserves on the caller
// (prepare_worker_scratch_team()) and value-initialises inside the team
// (async_first_touch_worker()); the vertical control arrays keep caller-side
// allocation because the any-axis kernels are built against a filled
// template summary before the team starts.
struct AsyncFirstTouchPlan {
    std::size_t posterior = 0;
    std::size_t c2b = 0;
    std::size_t history = 0;
    std::size_t check_count = 0;
    std::size_t bit_count = 0;
    bool wide_decision_bits = false;
    bool active = false;
};

template <typename Scalar>
AsyncFirstTouchPlan build_async_first_touch_plan(
    const HorizontalBatchInput<Scalar>& input,
    int width) noexcept;

// Value-initialise this stream's reserved bodies, inside the team, on the
// worker that is their sole writer afterwards. Allocation-free by
// construction: every pool was reserved to exactly this size outside the
// region, so the resize walks a block it already owns.
template <typename Scalar>
void async_first_touch_worker(WorkerScratch<Scalar>& worker,
                              const AsyncFirstTouchPlan& plan);

// Which synthetic c2b a round reads.
// Named because the three cases are
// different reads.
enum class C2bSource {
    // Round zero of a member pass, or a refill round that reseeds every lane
    // of a full tile: no lane reads c2b it keeps, so every lane reads the
    // synthetic initial vector and the load is elided entirely.
    Initial,
    // No lane is fresh: pure load.
    Plain,
    // At least one lane is fresh: load, then substitute +0 in the fresh lanes.
    // The fresh lane writes every edge exactly once in this round, so the next
    // round reads fully initialised state: the same first-visit argument the
    // tile form makes, applied per lane.
    Fresh,
};


// The per-member span kernel boundary. run_span_stream() drives one member
// pass at a time, and a member's axis is chosen at `begin_member` and
// nowhere else. A round costs its virtual calls and the edge loops cost
// none, which lets a mixed member set run through one span stream with
// one per-shot cutoff. The all-horizontal entry points do not use it
// (their round body stays inlined and devirtualised). The key function
// (the destructor) is defined out of line in the baseline any-axis TU so
// vtable and typeinfo are emitted there (ISA linkage discipline).
class SpanMemberKernel {
public:
    SpanMemberKernel() = default;
    virtual ~SpanMemberKernel();

    SpanMemberKernel(const SpanMemberKernel&) = delete;
    SpanMemberKernel& operator=(const SpanMemberKernel&) = delete;

    virtual void begin_span(const std::size_t* span_shots,
                            int span_size,
                            uint32_t occupied_bits) = 0;
    virtual void begin_member(int member, uint32_t occupied_bits) = 0;
    virtual void restore_syndrome_bits() = 0;
    virtual void write_syndrome_bits(const std::size_t* lane_shot,
                                     uint32_t write_bits) = 0;
    virtual void run_round(uint32_t active_bits,
                           uint32_t fresh_bits,
                           C2bSource source) = 0;
    virtual uint32_t convergence_bits(uint32_t active_bits) = 0;
    // Generalised `seed_state`: the horizontal kernel blends the prior into
    // the fresh lanes' posterior and lets the round body substitute +0 for
    // c2b, while the vertical kernel must masked-reset its whole axis state
    // (every b2c edge, the posterior and all eight row-summary fields).
    virtual void seed_posterior(uint32_t fresh_bits) = 0;
    virtual void secs_lane(int lane, std::size_t shot) = 0;
    virtual void export_lanes(const std::size_t* lane_shot,
                              uint32_t lane_bits,
                              int member) = 0;
    virtual void verify_retained_lanes(uint32_t occupied_bits) = 0;
};

// The virtual boundary over a traits object, written once. The horizontal span
// adapters are pure forwarders: the any-axis driver has to switch axes per
// member, so it needs a virtual handle on a traits object that the
// all-horizontal entry points call directly and devirtualised. Every adapter
// uses this template.
template <typename Traits>
class SpanTraitsForwarder final : public SpanMemberKernel {
public:
    explicit SpanTraitsForwarder(Traits value) : traits_(value) {}

    void begin_span(const std::size_t* span_shots,
                    int span_size,
                    uint32_t occupied_bits) override {
        traits_.begin_span(span_shots, span_size, occupied_bits);
    }
    void begin_member(int member, uint32_t occupied_bits) override {
        traits_.begin_member(member, occupied_bits);
    }
    void restore_syndrome_bits() override { traits_.restore_syndrome_bits(); }
    void write_syndrome_bits(const std::size_t* lane_shot,
                             uint32_t write_bits) override {
        traits_.write_syndrome_bits(lane_shot, write_bits);
    }
    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) override {
        traits_.run_round(active_bits, fresh_bits, source);
    }
    uint32_t convergence_bits(uint32_t active_bits) override {
        return traits_.convergence_bits(active_bits);
    }
    void seed_posterior(uint32_t fresh_bits) override {
        traits_.seed_posterior(fresh_bits);
    }
    void secs_lane(int lane, std::size_t shot) override {
        traits_.secs_lane(lane, shot);
    }
    void export_lanes(const std::size_t* lane_shot,
                      uint32_t lane_bits,
                      int member) override {
        traits_.export_lanes(lane_shot, lane_bits, member);
    }
    void verify_retained_lanes(uint32_t occupied_bits) override {
        traits_.verify_retained_lanes(occupied_bits);
    }

private:
    Traits traits_;
};

struct TileMetrics {
    uint64_t tile_iterations = 0;
    uint64_t active_lane_iterations = 0;
    uint64_t refill_events = 0;
};

// The round-minimum fold of one member row (HorizontalBatchOutput::
// history_rows), written once for every batch-one executor: round one copies,
// every later round keeps `P < h ? P : h` (core/llr_history.hpp's rule, the
// held value winning a tie and an unordered pair). An int16 executor stages
// its posterior int32-valued inside the int16 range, so the value narrows
// exactly, as its publication does, and the row holds codes. `static`: this
// header's ISA linkage rule.
template <typename Value, typename Posterior>
[[maybe_unused]] static void fold_history_row(Value* row,
                                              const Posterior* posterior,
                                              std::size_t bits,
                                              bool first) noexcept {
    for (std::size_t bit = 0; bit < bits; ++bit) {
        const Value value = static_cast<Value>(posterior[bit]);
        row[bit] = first || value < row[bit] ? value : row[bit];
    }
}

// Schedule walking (shared by every backend, ISA-neutral): one member's
// iteration over its own permutation, plus the optional R = 2 pair plan of that
// same permutation (see HorizontalBatchInputF32::member_pair_plan and
// decoders/bp/cpu/bp_row_pair_plan.hpp).
struct MemberSchedule {
    const int* order = nullptr;
    int unit_count = 0;
    const int* pair_plan = nullptr;
    int step_count = 0;
};

template <typename Scalar>
[[maybe_unused]] static MemberSchedule member_schedule(
    const HorizontalBatchInput<Scalar>& input, int member) {
    MemberSchedule schedule;
    schedule.unit_count = input.check_count;
    if (input.check_count == 0) {
        return schedule;
    }
    schedule.order = input.member_orders +
                     static_cast<std::size_t>(member) *
                         input.member_order_stride;
    if (input.member_pair_plan == nullptr) {
        return schedule;
    }
    // Zero steps is the per-member opt-out: this member keeps the plain row
    // loop while the rest of the cohort runs the fused body.
    const int step_count =
        input.member_pair_steps[static_cast<std::size_t>(member)];
    if (step_count == 0) {
        return schedule;
    }
    schedule.pair_plan = input.member_pair_plan +
                         static_cast<std::size_t>(member) *
                             input.member_pair_plan_stride;
    schedule.step_count = step_count;
    return schedule;
}

// The one walk of a member's schedule, so no backend can invent its own.
template <typename UnitFn>
inline void for_each_scheduled_unit(const MemberSchedule& schedule,
                                    UnitFn&& unit_fn) {
    for (int position = 0; position < schedule.unit_count; ++position) {
        unit_fn(schedule.order[static_cast<std::size_t>(position)]);
    }
}

// Hands the caller the plan's steps: two adjacent column-disjoint rows at a
// time where the plan marks a fused step, and `single_fn` for a lone row and
// for every row when no plan was supplied. The one place the grouping is
// decided, so no backend can fuse two rows the plan did not fuse.
template <typename PairFn, typename SingleFn>
inline void for_each_scheduled_group(const MemberSchedule& schedule,
                                     PairFn&& pair_fn,
                                     SingleFn&& single_fn) {
    if (schedule.pair_plan == nullptr) {
        for (int position = 0; position < schedule.unit_count; ++position) {
            single_fn(schedule.order[static_cast<std::size_t>(position)]);
        }
        return;
    }
    for (int step = 0; step < schedule.step_count; ++step) {
        const int first =
            schedule.pair_plan[static_cast<std::size_t>(step) * 2U];
        const int second =
            schedule.pair_plan[static_cast<std::size_t>(step) * 2U + 1U];
        if (second < 0) {
            single_fn(first);
        } else {
            pair_fn(first, second);
        }
    }
}

// NodeLaneLayout, its tiler, the batch-one drivers' per-member working
// sets and every node-lane iteration entry: part of the node-lane boundary.
}  // namespace ldpc::ensemble_simd::detail

#include "../../bp/cpu/simd/node_lane_layout.hpp"

namespace ldpc::ensemble_simd::detail {

// ISA linkage discipline, the live instance: sizes a worker-scratch team for
// one call, as an out-of-line function in the baseline dispatch TU. Written
// inline in the shared driver template, both per-ISA TUs would instantiate
// std::vector<WorkerScratchF32>::_M_default_append (a memmove-shaped,
// auto-vectorised COMDAT body with the same mangled name: ymm in the AVX2 TU,
// zmm in the AVX-512 TU), and the linker keeps one by archive
// order, so the AVX2 dispatch path could execute EVEX on a CPU without
// AVX-512. One definition, baseline flags, called by both. It grows the team
// to `thread_count` and sizes every per-worker array (posterior/c2b at
// `width` lanes, the syndrome-mask and decision-mask arrays, each worker's
// span-scoped cutoff state under the same `tile_count * worker / threads`
// partition the driver re-derives). `width` is a
// parameter, so this body is compiled once.
template <typename Scalar>
void prepare_worker_scratch_team(
    const HorizontalBatchInput<Scalar>& input,
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    const PackedSyndromeView& packed,
    int thread_count,
    int width,
    std::size_t nonzero_count,
    std::size_t tile_count,
    bool refill,
    // The asynchronous member cohort, which is exact-fit (its whole-team
    // ceiling is an admission gate) and additionally reserves the
    // bodies its streams first touch inside the team.
    bool async_cohort,
    // Non-zero pins every worker's span cutoff record to
    // that capacity. The asynchronous member
    // cohort passes 1: its streams publish into the call's shared table and
    // never touch the per-worker record, so deriving a span for it would size
    // a record from a partition the call does not execute.
    std::size_t cutoff_span_override = 0);

// The other half of the team lifecycle: hand back every body a retained
// priced team (the asynchronous cohort) still holds, keeping the empty
// worker records. Every entry that does not run such a team performs it
// after validation and before it grows anything, so a team admitted by an
// earlier call's ceiling is never resident beside uncharged allocations.
// Member-major records are left alone (grow-only, unpriced). Allocation-free
// and idempotent.
template <typename Scalar>
void release_priced_worker_storage(
    std::vector<WorkerScratch<Scalar>>& worker_scratch) noexcept;

// The same transition for a call that may run the team itself. A cohort call
// keeps a retained team of its own shape, every body at `plan`'s exact size
// and no more than `workers` of them, which is what the call's gate priced: a
// window's repeated small calls then allocate and touch nothing. Any other
// team is handed back. The span cutoff records are refit either way
// (prepare_worker_scratch_team()).
template <typename Scalar>
void release_foreign_worker_storage(
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    const AsyncFirstTouchPlan& plan,
    std::size_t workers) noexcept;

// The widest span the static worker-span partition can hand one worker on
// this call: the quantity the cutoff arrays are sized to and the resident
// byte model charges. Written once here so the sizing, the byte model and
// the driver cannot re-derive the partition differently.
std::size_t worker_span_capacity(std::size_t nonzero_count,
                                 std::size_t tile_count,
                                 int thread_count,
                                 int worker_id,
                                 int width,
                                 bool refill) noexcept;

// Same ISA linkage reason: `tile_metrics.assign(n, TileMetrics{})` written inline
// in the shared driver template makes both per-ISA objects emit their own
// COMDAT `std::__fill_n_a<TileMetrics*, ...>`.
void reset_tile_metrics(std::vector<TileMetrics>& tile_metrics,
                        int thread_count,
                        bool collect_statistics);

// Is this call's message transform the identity? Written once because the
// scalar oracle, the cross-shot driver and every kernel must answer it the
// same way, and because the answer is precision-dependent: at an integer
// lane type the offset and clamp are quantised steps and the normalisation
// scale lives in the Q0.15 plan, so the float spelling would read a field
// that carries nothing.
template <typename Scalar>
[[maybe_unused]] static bool horizontal_default_transform(
    const HorizontalBatchInput<Scalar>& input) noexcept {
    if constexpr (std::is_integral_v<Scalar>) {
        return input.min_sum_offset == 0 &&
               input.fixed_point.normalization_q15 == 0 &&
               input.min_sum_clamp == 0;
    } else {
        return input.min_sum_offset == 0.0F &&
               input.min_sum_normalization == 1.0F &&
               input.min_sum_clamp == 0.0F;
    }
}

template <typename Scalar>
HorizontalBatchReport run_horizontal_batch_scalar(
    const HorizontalBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output);

// The member-parallel int16 scalar team; see serial_ensemble_backend.hpp for
// the contract. It lives in the scalar TU because its per-member arithmetic is
// the oracle's own, one definition, and it is exported through the public
// wrapper in the dispatch TU like every other entry compiled here.
HorizontalBatchReport run_horizontal_batch_scalar_member_parallel_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    HorizontalScalarMemberScratchI16& scratch);


#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
HorizontalBatchReport run_horizontal_batch_avx2_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);

// The int16 object: sixteen shots per 256-bit register, the same span
// stream, the same schedule and the same driver. A separate TU because its
// round body names __m256i and executes saturating integer arithmetic
// throughout.
HorizontalBatchReport run_horizontal_batch_avx2_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);

// The member-posterior boundary's bulk conversion, compiled beside the object
// that produced the codes. Sixteen codes per 256-bit load, widened and scaled;
// the tail is the same scalar expression. The saturation tally is the separate
// fixed_point_saturated_count_avx2(), so the conversion issues no ceiling
// compares.
void fixed_point_dequantise_avx2(const std::int16_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept;
void fixed_point_dequantise_avx2(const std::int16_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept;
uint64_t fixed_point_saturated_count_avx2(const std::int16_t* source,
                                          std::size_t count) noexcept;
// The int8 store's boundary in the same object: its codes dequantised, and
// their strict signs packed LSB first (bit set where the code is <= 0).
void fixed_point_dequantise_avx2(const std::int8_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept;
void fixed_point_dequantise_avx2(const std::int8_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept;
void pack_nonpositive_avx2(const std::int8_t* source,
                           size_t count,
                           std::uint8_t* packed) noexcept;


// The f64 twin: four shots per 256-bit register, the same
// span stream, the same schedule and the same driver. A separate TU because
// its round body names __m256d.
HorizontalBatchReport run_horizontal_batch_avx2_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
// The eight-lane NEON instantiation of the horizontal int16 cross-shot body
// (serial_ensemble_neon_i16.cpp) and its dequantisation twins.
HorizontalBatchReport run_horizontal_batch_neon_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
void fixed_point_dequantise_neon(const std::int16_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept;
void fixed_point_dequantise_neon(const std::int16_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept;
uint64_t fixed_point_saturated_count_neon(const std::int16_t* source,
                                          std::size_t count) noexcept;
void fixed_point_dequantise_neon(const std::int8_t* source,
                                 float* destination,
                                 size_t count,
                                 float step) noexcept;
void fixed_point_dequantise_neon(const std::int8_t* source,
                                 double* destination,
                                 size_t count,
                                 double step) noexcept;
void pack_nonpositive_neon(const std::int8_t* source,
                           size_t count,
                           std::uint8_t* packed) noexcept;
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
// The width-32 twin of the horizontal int16 object.
HorizontalBatchReport run_horizontal_batch_avx512_i16(
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
// Same signature and the same reusable scratch: the width-16 object differs
// only in lanes per tile, so a worker's posterior/c2b vectors are resized to
// the width the call runs at (prepare_worker_scratch_team() handles a width
// transition).
HorizontalBatchReport run_horizontal_batch_avx512_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);

// Eight shots per 512-bit register at f64, the width-8 twin of the AVX2 f64
// object; the call-shape width rule selects it as it selects the f32
// width-16 object.
HorizontalBatchReport run_horizontal_batch_avx512_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

// "Is this shot's syndrome all zero?", written once for the byte path (the
// scalar oracle and the node-lane entry; the cross-shot driver uses
// PackedSyndromeView::is_zero(), which the byte form keeps checkable). The compaction order every backend agrees on is defined
// by it, so no copy may answer differently. The `check_count == 0` guard is
// needed: a zero-check problem has no syndrome buffer, and such a shot
// is (correctly) zero.
template <typename Scalar>
[[maybe_unused]] static bool syndrome_is_zero(
    const HorizontalBatchInput<Scalar>& input, std::size_t shot) noexcept {
    const std::uint8_t* syndrome =
        input.check_count == 0
            ? nullptr
            : input.syndromes + shot * input.syndrome_stride;
    for (int row = 0; row < input.check_count; ++row) {
        if (syndrome[static_cast<std::size_t>(row)] != 0) {
            return false;
        }
    }
    return true;
}

// The same question, asked the way every driver must ask it: the caller's
// classification when it supplied one (the ensemble classifies every shot in
// its validation pass and hands the answer down, so no route below the
// boundary walks the rows twice), the byte scan above otherwise. Identical by
// construction: the flags are that scan's answer.
template <typename Scalar>
[[maybe_unused]] static bool shot_syndrome_is_zero(
    const HorizontalBatchInput<Scalar>& input, std::size_t shot) noexcept {
    if (input.shot_is_nonzero != nullptr) {
        return input.shot_is_nonzero[shot] == 0U;
    }
    return syndrome_is_zero(input, shot);
}

// Resolve raw callers once per invocation, before any shot/member
// loops. An owning decoder supplies 0/1, retaining pre-quantisation sign and
// avoiding a prior scan. Copies below contain borrowed views, never shot state.
template <typename Input>
[[nodiscard]] static Input resolve_zero_shortcut_input(const Input& source) {
    Input result = source;
    auto& graph = [&]() -> auto& {
        if constexpr (requires { result.horizontal; }) return result.horizontal;
        else return result;
    }();
    if (graph.allow_zero_syndrome_shortcut < 0) {
        graph.allow_zero_syndrome_shortcut = graph.bit_count >= 0 &&
            (graph.bit_count == 0 || graph.channel_llrs != nullptr) &&
            bp::allows_zero_syndrome_shortcut(graph.channel_llrs, graph.bit_count);
    }
    return result;
}

// A zero row with negative priors is ordinary decoder work, not an
// algebraic zero-correction result. Classification stays literal above.
template <typename Scalar>
[[maybe_unused]] static bool shot_uses_zero_shortcut(
    const HorizontalBatchInput<Scalar>& input, std::size_t shot) noexcept {
    return input.allow_zero_syndrome_shortcut > 0 && shot_syndrome_is_zero(input, shot);
}

// The complete-round convergence test, written once (pointer form; a vector
// caller passes .data()): the shared probe-then-fold where the input carries
// the matrix's CSC, the row gather where it does not
// (bp/cpu/support/decision_parity.hpp). The strictness is why it must not
// drift: bp::negative_sign is `value <= 0`, so a bit whose posterior is
// exactly zero decodes to one, and every backend must agree with the scalar
// oracle on it.
//
// `Posterior` defaults to the input's own lane type. It is a separate parameter
// because one route stages its posterior in a wider integer than it stores: the
// int16 node-lane iteration keeps the member posterior as int32 so AVX-512's 32-bit
// gather/scatter can carry it (there is no 16-bit gather), with every value
// still inside the int16 range. `value <= 0` is the same predicate at both
// widths, so this reads the same decision the oracle reads.
template <typename Scalar, typename Posterior = Scalar>
[[maybe_unused]] static bool syndrome_satisfied(
    const HorizontalBatchInput<Scalar>& input,
    const std::uint8_t* syndrome,
    const Posterior* posterior) {
    return bp_detail::probe_fold_rows_match(
        input.csr_ptr, input.csr_ind, input.check_count, input.bit_count,
        syndrome, posterior, input.csc_ptr, input.csc_ind, nullptr);
}

// The K-earliest-rounds cutoff admission, written once: keep the K smallest
// first-convergence rounds ascending; the last is a monotone upper bound on
// the final cutoff. Allocation-free, because the cross-shot backends hold this
// list as a flat [span position * K] slab inside one vector and reach it
// through SpanCutoffState, which is why this
// is the body the rule lives in.
[[maybe_unused]] static void admit_convergence_round(
    int* earliest_rounds,
    int& earliest_count,
    int correction_limit,
    int round) {
    if (earliest_count == correction_limit &&
        round >= earliest_rounds[static_cast<std::size_t>(correction_limit - 1)]) {
        return;
    }
    const int position = static_cast<int>(
        std::lower_bound(earliest_rounds, earliest_rounds + earliest_count,
                         round) -
        earliest_rounds);
    if (earliest_count < correction_limit) {
        for (int index = earliest_count; index > position; --index) {
            earliest_rounds[static_cast<std::size_t>(index)] =
                earliest_rounds[static_cast<std::size_t>(index - 1)];
        }
        ++earliest_count;
    } else {
        for (int index = correction_limit - 1; index > position; --index) {
            earliest_rounds[static_cast<std::size_t>(index)] =
                earliest_rounds[static_cast<std::size_t>(index - 1)];
        }
    }
    earliest_rounds[static_cast<std::size_t>(position)] = round;
}

// The owning-vector entry point the member-major and scalar backends call: the
// vector's size is the count the form above carries beside the pointer. The
// early-out is restated here so the common case (a full list and a round no
// earlier than its last) touches neither the storage nor the call.
[[maybe_unused]] static void admit_convergence_round(
    int round, int correction_limit, std::vector<int>& earliest_rounds) {
    int count = static_cast<int>(earliest_rounds.size());
    if (count == correction_limit && round >= earliest_rounds.back()) {
        return;
    }
    if (count < correction_limit) {
        earliest_rounds.push_back(0);
    }
    admit_convergence_round(earliest_rounds.data(), count, correction_limit,
                            round);
}

// ---------------------------------------------------------------------------
// Any-axis support (ISA-neutral)
// ---------------------------------------------------------------------------

// A member's axis, with nullptr `member_axes` meaning all-horizontal.
template <typename Scalar>
[[maybe_unused]] static BatchMemberAxis any_axis_member_axis(
    const AnyAxisBatchInput<Scalar>& input, int member) noexcept {
    return input.member_axes == nullptr
               ? BatchMemberAxis::HorizontalChecks
               : static_cast<BatchMemberAxis>(
                     input.member_axes[static_cast<std::size_t>(member)]);
}

// member_schedule()'s any-axis twin: same uniform-stride order block, but the
// unit count is the member's own axis dimension (checks for a horizontal
// member, bits for a vertical one). Pair plans are horizontal-only vocabulary
// and the ensemble ships none here, so the schedule is always linear.
template <typename Scalar>
[[maybe_unused]] static MemberSchedule any_axis_member_schedule(
    const AnyAxisBatchInput<Scalar>& input, int member) {
    MemberSchedule schedule;
    schedule.unit_count =
        any_axis_member_axis(input, member) == BatchMemberAxis::VerticalBits
            ? input.horizontal.bit_count
            : input.horizontal.check_count;
    if (schedule.unit_count == 0) {
        return schedule;
    }
    schedule.order = input.horizontal.member_orders +
                     static_cast<std::size_t>(member) *
                         input.horizontal.member_order_stride;
    return schedule;
}

// True when at least one member runs the vertical axis.
template <typename Scalar>
[[maybe_unused]] static bool any_axis_has_vertical(
    const AnyAxisBatchInput<Scalar>& input) noexcept {
    if (input.member_axes == nullptr) {
        return false;
    }
    for (int member = 0; member < input.horizontal.member_count; ++member) {
        if (any_axis_member_axis(input, member) ==
            BatchMemberAxis::VerticalBits) {
            return true;
        }
    }
    return false;
}

// The any-axis scalar reference. Always available, never fast. It is the byte
// oracle every vertical parity claim
// is made against, so it is templated
// with the route.
template <typename Scalar>
HorizontalBatchReport run_any_axis_batch_scalar(
    const AnyAxisBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output);

// The eighteen vertical control arrays of one worker record, released
// outright: one body for every lane type, read by the float any-axis and the
// int16 vertical sizers. `clear()` retains capacity and `shrink_to_fit()` is
// non-binding, so the swap idiom is the only spelling guaranteed to hand the
// memory back.
template <typename Scalar>
void release_any_axis_worker_storage(WorkerScratch<Scalar>& worker) noexcept {
    const auto release = [](auto& pool) noexcept {
        std::decay_t<decltype(pool)>().swap(pool);
    };
    release(worker.row_min1);
    release(worker.row_min2);
    release(worker.row_min3);
    release(worker.row_min1_edge);
    release(worker.row_min2_edge);
    release(worker.row_min3_edge);
    release(worker.row_known);
    release(worker.row_parity);
    release(worker.column_parked);
    release(worker.column_message);
    release(worker.template_min1);
    release(worker.template_min2);
    release(worker.template_min3);
    release(worker.template_min1_edge);
    release(worker.template_min2_edge);
    release(worker.template_min3_edge);
    release(worker.template_known);
    release(worker.template_parity);
}

// The same eighteen arrays sized for one call: row arrays at `row_lanes`, the
// column pair at `column_lanes`, the templates at `rows`. Grow-only, or
// exact-fit where the caller prices per-stream state at this call's shape
// (a pool whose capacity differs is released first, so it holds exactly the
// call's count). Inlined into each sizer.
template <typename Scalar>
LDPC_ALWAYS_INLINE void size_any_axis_worker_storage(WorkerScratch<Scalar>& worker,
                                  std::size_t row_lanes,
                                  std::size_t column_lanes,
                                  std::size_t rows,
                                  bool exact_fit) {
    const auto size_pool = [exact_fit](auto& pool, std::size_t count) {
        if (exact_fit && pool.capacity() != count) {
            std::decay_t<decltype(pool)>().swap(pool);
        }
        pool.resize(count);
    };
    size_pool(worker.row_min1, row_lanes);
    size_pool(worker.row_min2, row_lanes);
    size_pool(worker.row_min3, row_lanes);
    size_pool(worker.row_min1_edge, row_lanes);
    size_pool(worker.row_min2_edge, row_lanes);
    size_pool(worker.row_min3_edge, row_lanes);
    size_pool(worker.row_known, row_lanes);
    size_pool(worker.row_parity, row_lanes);
    size_pool(worker.column_parked, column_lanes);
    size_pool(worker.column_message, column_lanes);
    size_pool(worker.template_min1, rows);
    size_pool(worker.template_min2, rows);
    size_pool(worker.template_min3, rows);
    size_pool(worker.template_min1_edge, rows);
    size_pool(worker.template_min2_edge, rows);
    size_pool(worker.template_min3_edge, rows);
    size_pool(worker.template_known, rows);
    size_pool(worker.template_parity, rows);
}

// Grows the vertical half of a worker team that prepare_worker_scratch_team()
// has already sized, and folds the shot-independent summary template into
// every worker. Defined in the baseline any-axis TU for the same ISA linkage
// reason the horizontal sizer is: one copy of the vector-growth bodies,
// compiled with baseline flags.
template <typename Scalar>
void prepare_any_axis_worker_scratch_team(
    const AnyAxisBatchInput<Scalar>& input,
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    int thread_count,
    int width,
    // Exact-fit, and the surplus workers released: the
    // asynchronous cohort's per-stream state is admitted at this call's shape
    // by the member-major route's gates, so a cohort must not run behind a larger
    // earlier call's high water in these eighteen arrays either.
    bool exact_fit);

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2)
// One worker's width-8 vertical span kernel. Defined in the -mavx2 vertical
// object; the returned object owns no storage of its own and borrows the
// worker scratch for the whole call.
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx2_f32(
    const AnyAxisBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool reference_summary);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512)
// One worker's width-16 vertical span kernel. Defined in the -mavx512f
// -mavx512dq vertical object; the returned object owns no storage of its own
// and borrows the worker scratch for the whole call.
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx512_f32(
    const AnyAxisBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool reference_summary);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
// One worker's width-16 horizontal span kernel, wrapping the very traits
// object run_horizontal_batch_avx512_f32() streams with: the width-16 twin
// of the width-8 factory below.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx512_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool default_transform);

std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx512_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool default_transform);

std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx512_f64(
    const AnyAxisBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool reference_summary);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
// One worker's width-8 horizontal span kernel, wrapping the very traits
// object run_horizontal_batch_avx2_f32() streams with, so a mixed set runs
// the same horizontal code the
// all-H entry point does.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx2_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool default_transform);

// The float64 twin: a mixed float64 member set needs a horizontal
// partner for its vertical objects, and the f64 cross-shot TUs supply only
// the batch entry points.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx2_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool default_transform);

std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx2_f64(
    const AnyAxisBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool reference_summary);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16)
// The int16 vertical cross-shot driver, defined in the -mavx2 object. Every
// vector instruction it causes is inside that object; this declaration and the
// scratch sizer below live at the package baseline.
HorizontalBatchReport run_vertical_cross_shot_batch_avx2_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON)
// The 128-bit NEON horizontal cross-shot objects (serial_ensemble_neon.cpp):
// four f32 / two f64 shots per register.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_neon_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool default_transform);
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_neon_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool default_transform);
HorizontalBatchReport run_horizontal_batch_neon_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
HorizontalBatchReport run_horizontal_batch_neon_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)
// The 128-bit NEON vertical cross-shot objects
// (serial_ensemble_vertical_neon.cpp).
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_neon_f32(
    const AnyAxisBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool reference_summary);
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_neon_f64(
    const AnyAxisBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool reference_summary);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
HorizontalBatchReport run_vertical_cross_shot_batch_neon_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512)
HorizontalBatchReport run_vertical_cross_shot_batch_avx512_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff);
#endif

// Grows the vertical half of an int16 worker team that
// prepare_worker_scratch_team() has already sized, and folds the
// shot-independent summary template into every worker: the int16 twin of
// prepare_any_axis_worker_scratch_team(), with row-local argmin positions
// because a two-byte index lane cannot hold a global edge id. Defined in a
// baseline translation unit for the same ISA linkage reason the float sizer
// is: one copy of the vector-growth bodies, compiled with baseline flags.
void prepare_vertical_cross_shot_worker_scratch_i16(
    const VerticalBatchInputI16& input,
    std::vector<WorkerScratchI16>& worker_scratch,
    int thread_count,
    int width,
    bool exact_fit);

// The int16 vertical cross-shot scalar reference. Always available, never
// fast; the oracle every lane of the object above is held to.
HorizontalBatchReport run_vertical_cross_shot_batch_scalar_i16_impl(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output);

// runtime_has_avx2(), _avx512(), _avx512bw() and _avx512bw_vl(): part
// of the node-lane boundary, defined in serial_ensemble_dispatch.cpp.
}  // namespace ldpc::ensemble_simd::detail

#include "../../bp/cpu/simd/node_lane_isa_probes.hpp"

// The parked-failure table is a vector over a large project record, so
// isa_neutral_std.hpp, which lists element types alone, cannot carry it. The
// shield belongs beside the record it protects; the matching
// definition is in the baseline serial_ensemble_scalar.cpp. Without it the
// cross-shot objects emit the table's fill and copy members, and gcc widens
// the record copy to zmm inside them.
extern template class std::vector<
    ldpc::ensemble_simd::detail::AsyncCohortStreamRecord>;

#endif  // LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_BACKEND_INTERNAL_HPP
