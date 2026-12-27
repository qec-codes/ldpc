// serial_ensemble_sizing_policy.inc
//
// How large a batch call of the ensemble works: the width of the vectors, the memory of a worker, the shape and memory
// of the asynchronous cohort, the least and the actual size of a chunk, and the input and answer of the Auto policy. A
// fragment of serial_ensemble_backend.hpp, included inside namespace ldpc::ensemble_simd.

// ---------------------------------------------------------------------------
// The call-shape width policy (lane maximisation)
// ---------------------------------------------------------------------------
//
// A wider register is more lanes, and lanes only pay when the batch
// supplies shots to fill them and the graph state they
// stream still fits the cache the narrower tile fitted.
// So:
//
//   Supply. The batch must hand each worker at least
//   kWidenLaneGroupsPerWorker complete lane groups at the wider width: with
//   one group per worker the wider tile has no second group to overlap and
//   pays its drain tail on every worker.
//
//   Cache. One worker's hot lane state at the wider width must fit inside
//   kWidenCacheL2Multiple reported L2s, or the hot states of the workers of
//   one L3 domain (`cache_worker_count`) must fit
//   half the reported L3. The bounds answer
//   different questions: Auto asks whether a vector tile beats the scalar
//   loop at all (an advantage that decays smoothly with the working set),
//   while this asks whether doubling the resident state still pays, and the
//   crossing for that lies past 3.5 L2s and before 6.5 per worker
//   on an 8-worker domain, or where the domain's last-level cache still
//   holds the team's lane state twice over.
//
//   Members. A float call widens only at M <= kWidenMaxMembers and when every
//   non-tail active chunk gives each worker kWidenChunkTilesPerWorker
//   complete wide tiles: the member-major pass multiplies a wide tile's cost
//   by M, and each wide tile halves the chunk's refill pool. The any-axis
//   rule applies the M bound only. Under AsyncMemberCohort the
//   members are worker streams, so the owner
//   clears `member_clause` there and the call reads supply and cache alone.
//
// All must pass; otherwise the call runs the narrower width. The int16
// horizontal tile reads the cache half alone (widen_cache_fits); the int16
// vertical tile and the int8 store price their own L3 rule.
//
// Two rules. The worker count is the shared SMT/L3 rule's
// (detail::smt_worker_count, through horizontal_resolve_available_threads);
// this rule picks the lanes for the workers that rule leaves. They answer
// different questions and are kept apart: on bb72 (16164 bits, 91116 edges),
// eight horizontal members, 16 threads on 8 cores of one 32 MiB L3, the shared
// rule runs 8 workers (6.5 MiB a worker at width 16 and 3.3 MiB at width 8,
// against a 2 MiB L3 share) and this rule width 8, because width 16 on those
// workers streams its tiles from memory and runs slower on the same bytes.
inline constexpr size_t kWidenLaneGroupsPerWorker = 2;
inline constexpr size_t kWidenMaxMembers = 2;
inline constexpr size_t kWidenChunkTilesPerWorker = 8;
inline constexpr size_t kWidenCacheL2Multiple = 4;

// What the rule above reads. `narrow_width` and `widest_width` are the two
// candidate widths at this call's scalar type (8 and 16 at float32, 4 and 8 at
// float64); passing them in keeps this function
// free of ISA detection and directly testable.
struct HorizontalWidthPolicyInput {
    size_t nonzero_shots = 0;
    size_t worker_count = 0;
    size_t bit_count = 0;
    size_t edge_count = 0;
    size_t scalar_bytes = sizeof(float);
    size_t narrow_width = kHorizontalVectorWidthAvx2;
    size_t widest_width = kHorizontalVectorWidthAvx2;
    // Zero means no L2 capacity was reported; the cache half then cannot be
    // shown to pass, and the rule keeps the narrower width.
    size_t reported_l2_bytes = 0;
    // The reported last-level cache and the planned occupancy of one L3
    // domain (the call's workers after the executor's caps, bounded by the
    // most CPUs of the set one domain holds); zero bytes disables the L3
    // half, and a zero occupancy stands for `worker_count`. Only the L3 half
    // reads it.
    size_t reported_l3_bytes = 0;
    size_t cache_worker_count = 0;
    // The members half: whether it applies, the cohort size and the fewest
    // non-zero shots any non-tail active chunk of the call holds.
    bool member_clause = true;
    size_t member_count = 0;
    size_t min_chunk_nonzero_shots = 0;
};

// The width one call runs at: `widest_width` when every clause of the rule
// above passes, `narrow_width` otherwise. Pure, so the ensemble's pricing and
// its execution ask the same function with the same numbers.
size_t horizontal_resolve_vector_width(
    const HorizontalWidthPolicyInput& input) noexcept;

// The widest cross-shot width this process could execute at `scalar_bytes`
// bytes per lane: the AVX-512 width where that object is compiled, usable at
// runtime and admitted by the typed process cap, and the AVX2 width otherwise.
// This answers what a caller that prices its own width may ask for,
// independently of the process-level default-width preference.
size_t horizontal_widest_vector_width(size_t scalar_bytes) noexcept;

// Whether the AVX2 serial-ensemble object library, which holds the
// narrow cross-shot objects of every message store, was compiled into
// this build. This is a build fact, and all that an availability
// struct's `avx2_256` may state: resolve_kernel_availability()
// applies the CPU and the cap separately. An AVX-512-only build
// answers false, so that no request, a per-decoder cap included,
// resolves to an AVX2 kernel this build cannot dispatch. The width
// constants do not say whether the object is there.
bool serial_ensemble_avx2_objects_compiled() noexcept;

// Chunk sizing (one definition, used by every ensemble pricing site). The
// ensemble decodes a batch in bounded chunks; chunking is output-neutral
// (tiles are independent, counters are summed, the semantic tail runs per
// shot), so chunk size is purely an allocation/locality control, computed by
// one function so execution and the Auto mirror cannot disagree.

// Chunk rounding granularity in shots. It is the same for every backend, so
// that chunk sizing does not depend on the instruction set; at a wider width
// the last tile of a chunk can be partly filled.
inline constexpr size_t kHorizontalChunkTileWidth = 8;

// Requested span: complete tiles per worker per chunk. It
// is the growth term of the chunk formula and decides how
// much material lane refill has to work with. A larger
// value only grows chunks toward the byte budget.
inline constexpr size_t kHorizontalSpanTargetTiles = 32;

// The int16 store's span target, in the same ISA-independent 8-shot chunk
// tiles: 64 of them are the 32-tile span at the store's W16 tile per worker; at
// 32 the int16 chunk held 16 W16 tiles and its members drained per chunk. Only
// the span moves; the tile unit, the byte budget and the ceiling are the float
// stores'. One selector serves the executed chunk and the Auto mirror, so they
// price the same partition.
inline constexpr size_t kHorizontalSpanTargetTilesI16 = 64;
constexpr size_t horizontal_store_span_target_tiles(
    bool int16_store, size_t span_target_tiles) noexcept {
    return int16_store ? kHorizontalSpanTargetTilesI16 : span_target_tiles;
}

// Auto's span ladder. Force always sizes chunks at the shipped span
// target; Auto may not, because the raised target moves two of its own
// eligibility terms (the projected chunk-scaled allocation can cross the call's
// own budget, and the byte clamp can leave a ragged final chunk too thin for
// one complete tile per worker) and declining outright would leave the call
// to the scalar loop. Auto walks the ladder downward and adopts at the first rung the policy
// accepts, executing at that same rung. Halving ends at one tile of eight shots
// per worker, and rung 3 is the four-tile span target, so any
// call a four-tile span would adopt is adopted here too:
// "no adopt -> decline flip" is structural.
inline constexpr std::array<size_t, 6> kHorizontalAutoSpanLadder = {
    32, 16, 8, 4, 2, 1};

static_assert(kHorizontalAutoSpanLadder.front() == kHorizontalSpanTargetTiles,
              "the Auto span ladder must start at the shipped span target");
static_assert(kHorizontalAutoSpanLadder.back() == 1,
              "the Auto span ladder must reach one tile per worker");

// The 64 MiB per-chunk byte budget for the projected chunk state
// (`SerialEnsembleChunkByteBudget::Default`, named by a caller), and the raw
// chunk-capacity function's default. The options default is
// `kThroughputChunkBytes` below; `horizontal_chunk_capacity()` takes whichever
// the call selected.
inline constexpr size_t kMaximumForcedChunkBytes = size_t{64} << 20U;

// Documented Force-only ceiling. Force never declines for capability
// reasons, so when one tile of eight shots exceeds the general
// budget the one-tile floor wins; projected chunk bytes are then
// at most max(kMaximumForcedChunkBytes, 8 x per_shot_bytes),
// under this ceiling for every shape with per_shot_bytes <= 32
// MiB (every member_count <= 64 with bit_count <= 131000). Larger
// shapes still run; the ceiling is then descriptive.
inline constexpr size_t kForcedChunkByteCeiling = size_t{256} << 20U;

// The default chunk budget (`SerialEnsembleChunkByteBudget::Throughput`).
// Nothing about the ceiling above changes, and this value stays strictly
// under it so a chunk priced here is one the Force path could already have
// made.
//
// The value leaves room under the cap of an automatic call.
// `kMaximumAutomaticCallBytes` (serial_ensemble_dispatch.cpp),
// 256 MiB, prices the chunk-scaled projection plus the
// team-scaled terms; a budget that leaves those terms
// no room makes `Auto` decline to the scalar route. 256
// - 192 = 64 MiB is the room for them.
//
// `Auto` prices and executes the BudgetLast clamp order (the
// mirror in serial_ensemble_route_policy.tpp and, on an adopted
// call, the executed partition), so the budget's effect on an
// `Auto` shape is the plain `min(max(target, lower), upper)`
// one, and under BudgetLast a wider budget is monotone.
//
// A wider budget can narrow a `Force` chunk under `WorkerFloor`. A shape the 64 MiB
// budget starves escapes to `min(target, ceil)`, which can sit far above what
// the budget itself would buy; a wider budget can lift the same shape out of
// the starved branch, and its capacity is then the budget's own smaller
// answer (serial_ensemble_auto_policy_probe.cpp pins two such shapes). Both
// keep more than one complete tile per worker, which is the guarantee the
// escape exists for.
inline constexpr size_t kThroughputChunkBytes = size_t{192} << 20U;

static_assert(kThroughputChunkBytes >= kMaximumForcedChunkBytes &&
                  kThroughputChunkBytes < kForcedChunkByteCeiling,
              "the throughput budget must widen the shipped chunk and still "
              "leave the Auto call-bytes cap room for the team-scaled terms");

// Applicability floor (policy, output-neutral): a batch whose active
// (nonzero-syndrome) lane count is below this executes the scalar backend and
// reports its shots in scalar_fallback_shots with the reason below. Four is
// the smallest active lane count at which Force is no slower than
// Off. Set to 1 to restore literal Force; it never changes results.
inline constexpr size_t kForcedActiveLaneFloor = 4;

inline constexpr const char* kForcedActiveLaneFloorReason =
    "the active lane count is below the forced SIMD floor";

// Per-worker resident state: the byte model and its span input. Written once
// here because the asynchronous member cohort's admission arithmetic is
// exactly this model at `member_count = 1` (a stream holds what one
// member-major worker of the same axis holds), so the gate and the executed
// route cannot price the same worker differently. The
// model is the resident allocation, per worker:
//   * per member              posterior S*W*N and messages S*W*E, with
//                             S = scalar_bytes
//   * bookkeeping             the worker record itself
//   * worker-scoped, once     two syndrome lane masks 4*C each, hard-decision
//                             masks 2*N at W<=16 or 4*N at W32, span cutoff
//                             record span_capacity*(4*K+9)
//   * every heap block at the size the allocator reserves (bound below).
// Worker-scoped arrays are charged once because every member state keeps the
// same lane-to-shot binding. `span_capacity` is the span one worker is handed
// on the priced call, from horizontal_worker_span_capacity(); 0 gives the
// storage-only figure.

// The allocator bound: one heap block of `bytes` is charged as (bytes +
// kWorkerAllocationBlockOverheadBytes) rounded up to kWorkerAllocationPageBytes,
// a proven upper bound for malloc_usable_size() on glibc in both paths: heap
// blocks (16-byte chunk rounding + 8 header + 64 alignment over-allocation +
// 2 x MINSIZE trims <= 151 < 160) and mmap'd blocks (page-granular:
// usable <= pageup(bytes + 160); rounding to the cache line does not bound
// this case, which is why the model rounds to the page).
// tests/cpp/serial_ensemble_async_cohort.cpp checks the bound against the real
// malloc_usable_size() sum at the admission boundary.
inline constexpr size_t kWorkerAllocationPageBytes = 4096;
inline constexpr size_t kWorkerAllocationBlockOverheadBytes = 160;

struct HorizontalWorkerStateShape {
    size_t bit_count = 0;
    size_t check_count = 0;
    size_t edge_count = 0;
    size_t member_count = 0;
    size_t correction_limit = 1;
    size_t vector_width = kHorizontalVectorWidthAvx2;
    size_t span_capacity = 0;
    // Bytes of one lane value: 2 on the int16 route, 4 on the f32 route and 8
    // on the f64 one. It selects both the lane-array size and which worker
    // record the bookkeeping term is charged at, so a caller states the
    // precision once. The default is float32.
    size_t scalar_bytes = sizeof(float);
    // kScheduleRoundMinimumHistory: one more [bit][lane] tile per worker,
    // members 0 and 1's round-minimum planes (one member at a time).
    bool history_plane = false;
};

// Bytes one worker's resident state occupies, by the model above. Saturating
// throughout: an overflowing shape must decline, never wrap into a small
// number that passes a gate.
size_t horizontal_worker_state_bytes(
    const HorizontalWorkerStateShape& shape) noexcept;

// The span one worker is handed by the static worker-span partition: the
// single definition of that partition's per-worker width, shared by the
// cutoff sizing, the resident-byte model and the executed driver so none of
// them can re-derive it differently. `tile_count` is
// ceil(nonzero_count / vector_width); a non-refill call streams one tile at a
// time and therefore spans exactly one tile.
constexpr size_t horizontal_worker_span_capacity(
    size_t nonzero_count,
    size_t tile_count,
    size_t worker_count,
    size_t worker_id,
    size_t vector_width,
    bool refill) noexcept {
    const size_t workers = worker_count == 0 ? size_t{1} : worker_count;
    const size_t begin = tile_count * worker_id / workers;
    const size_t end = tile_count * (worker_id + 1) / workers;
    if (!refill || end <= begin) {
        return vector_width;
    }
    return (nonzero_count < end * vector_width ? nonzero_count
                                               : end * vector_width) -
           begin * vector_width;
}

// The asynchronous member cohort: residency model, ceiling and decline codes.
// Contract: SerialEnsembleExecutionPolicy::AsyncMemberCohort. This ABI owns
// one admission question, not "does the whole team fit a cache":
// the cohort is a partition of work the member-major route runs
// anyway, and a whole-team gate would refuse it exactly where that route
// runs the identical footprint. The residency rule, two halves:
//   (a) the per-stream worker state is admitted by that route's own gates:
//       a stream holds what one member-major worker of the same axis holds
//       (one member's lane state, worker-scoped arrays, member table, and a
//       span cutoff record sized to one slot because it publishes into the
//       shared table), and the cohort launches at most one stream per
//       resolved worker (`stream_count = min(T, M x tiles) <= T`,
//       horizontal_async_cohort_streams()). Under `Auto` the
//       per-worker and aggregate cache gates (the hot-state multiple times
//       the reported L2 and last-level cache) already price T such workers; under
//       `Force` the byte bound is the chunk ceiling and the cohort decodes the
//       same chunk. horizontal_async_cohort_bytes() reports the whole-team
//       figure for the record only.
//   (b) the ceiling applies to the cohort's extra state only: the one shared
//       per-shot cutoff table, the per-shot / per-stream control objects
//       (compacted shot list, tile metrics, parked-exception records), and
//       any surplus stream beyond T (zero for every partition this backend
//       resolves). The chunk state (syndrome mirrors, M x N output rows) is
//       not extra: that route materialises the same chunk.
// The extra figure is an upper bound on what an admitted call retains; the
// exact-fit lifecycle (prepare_worker_scratch_team()) keeps it so.
struct HorizontalAsyncCohortShape {
    // The per-stream shape. `member_count` is the ensemble's member count (the
    // cohort width), while the per-stream state is priced at one member.
    size_t bit_count = 0;
    size_t check_count = 0;
    size_t edge_count = 0;
    size_t member_count = 0;
    size_t correction_limit = 1;
    size_t vector_width = kHorizontalVectorWidthAvx2;
    // Bytes of one lane value; see HorizontalWorkerStateShape::scalar_bytes.
    size_t scalar_bytes = sizeof(float);
    // Streams the call would launch (horizontal_async_cohort_streams():
    // min(T, M x tiles)).
    size_t stream_count = 0;
    // The member-major team for the same call (resolved worker count T, what
    // horizontal_auto_policy() prices and that partition would
    // run); zero prices every stream as surplus (the conservative reading).
    size_t thread_count = 0;
    // Compacted nonzero shots the shared cutoff table is sized to.
    size_t shot_count = 0;
    // The chunk this call materialises (never smaller than `shot_count`).
    size_t chunk_shots = 0;
    // The vertical axis: `vertical_members` when the any-axis backend runs at
    // least one bit-column member (each stream then also owns the row/column/
    // template arrays); `max_column_degree` is D, the widest CSC column.
    bool vertical_members = false;
    size_t max_column_degree = 0;
    // The arrival rule (kScheduleArrival): the shared table also holds a ticket
    // and two admission words per shot.
    bool arrival = false;
    // kScheduleRoundMinimumHistory: each stream also holds the history tile.
    bool history_plane = false;
};

// Bytes of the shared per-shot cutoff table for `shot_count` compacted shots
// (one packed atomic cutoff and guard flag per shot plus the K-smallest list),
// at the same allocator bound as every other resident figure.
size_t horizontal_async_cohort_table_bytes(size_t shot_count,
                                           size_t correction_limit) noexcept;

// Bytes the whole cohort holds (stream_count worker records, chunk state and
// the shared table). Saturating. Reported without a gate, rule (a).
size_t horizontal_async_cohort_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept;

// Bytes of the cohort's extra state: the figure the ceiling applies to.
size_t horizontal_async_cohort_extra_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept;

// The ceiling on the extra figure: min(kMaximumAsyncCohortBytes, reported L3),
// falling back to the cap when no LLC is reported (the whole cache, because
// the bounded state is shared by the whole team). A locality
// gate: a refusal means the added shared state would not stay
// in the cache it was designed for.
inline constexpr size_t kMaximumAsyncCohortBytes = size_t{32} << 20U;

size_t horizontal_async_cohort_byte_ceiling() noexcept;

template <typename Scalar>
class HorizontalBatchScratch;
using HorizontalBatchScratchF32 = HorizontalBatchScratch<float>;
using HorizontalBatchScratchF64 = HorizontalBatchScratch<double>;
using HorizontalBatchScratchI16 = HorizontalBatchScratch<std::int16_t>;
// (The any-axis worker team is a class template, forward-declared with its
// aliases beside its definition further down; a class forward declaration of
// the alias name here would conflict with the alias itself.)
template <typename Scalar>
class AnyAxisBatchScratch;

// What a scratch object still holds of an asynchronous cohort: the retained
// capacity of every per-worker body plus the shared table and the control
// objects (the only window a test has on memory no output or counter depends
// on).
struct AsyncCohortResidency {
    size_t worker_records = 0;
    size_t worker_capacity = 0;
    // Summed capacity of every retained per-worker body.
    size_t worker_bytes = 0;
    // The extra state below and the retained worker-record array.
    size_t shared_bytes = 0;
    // The extra state (retained shared table + control objects), the subset
    // of `shared_bytes` that horizontal_async_cohort_extra_bytes() prices.
    size_t extra_bytes = 0;
    size_t retained_bytes = 0;
};

AsyncCohortResidency horizontal_async_cohort_residency(
    const HorizontalBatchScratchF32& scratch) noexcept;

AsyncCohortResidency horizontal_async_cohort_residency(
    const HorizontalBatchScratchF64& scratch) noexcept;

// Stable decline codes: a declined async call runs the member-major
// partition and says so through the same reason field an Auto or schedule
// decline uses; `selected_execution_policy` always names the executor that ran.
inline constexpr const char* kAsyncCohortThreadFloorReason =
    "the asynchronous member cohort needs multiple workers and members";

// A mixed-axis set with no more members than workers: the shot partition
// keeps every worker on both axes, where member streams would split the axes
// across workers.
inline constexpr const char* kAsyncCohortMixedSetReason =
    "a mixed-axis set with no more members than workers runs shot-parallel";

inline constexpr const char* kAsyncCohortNestedReason =
    "the asynchronous member cohort declines at a non-zero OpenMP nesting "
    "level";

inline constexpr const char* kAsyncCohortRouteReason =
    "the asynchronous member cohort requires the cross-shot SIMD route";

inline constexpr const char* kAsyncCohortResidencyReason =
    "asynchronous cohort shared state exceeds the shared last-level cache "
    "ceiling";

struct HorizontalAsyncCohortDecision {
    bool adopt = false;
    // The extra state, which is what the ceiling is applied to (the
    // whole-team figure, horizontal_async_cohort_bytes(), is not gated:
    // rule (a)).
    size_t extra_bytes = 0;
    // Empty exactly when `adopt` is true.
    const char* decline_reason = "";
};

// The one place the cohort's residency is granted or declined. The ensemble's
// call-shaped gate and the executed driver both call it with the partition they
// are about to run, so a priced call and an executed call cannot disagree.
HorizontalAsyncCohortDecision horizontal_async_cohort_decision(
    const HorizontalAsyncCohortShape& shape) noexcept;

// The work half of the sibling rule below: a call keeps its SMT siblings
// only when its active shots hand every worker of the sibling-widened
// team `team` the supply clause's kWidenLaneGroupsPerWorker complete
// lane groups of `lanes` shots, at the width the hot state is
// priced at. Below that a sibling's share is a drain tail, and
// its waiting steals its core's cycles, so two workers a core are
// slower than one. The owner applies it when it states the hot state
// (SerialScheduleEnsemble::cross_shot_worker_hot_bytes()).
constexpr bool horizontal_sibling_work_fits(size_t active_shots, size_t team,
                                            size_t lanes) noexcept {
    return lanes != 0 && team != 0 &&
           active_shots / lanes >= kWidenLaneGroupsPerWorker * team;
}

// The workers a cross-shot call can run before the tile clamp: the shared
// SMT sibling rule (decoders/core/detail/smt_worker_rule.hpp) with one
// worker's hot lane state, the width rule's W x store bytes x (N + E) at the
// store's widest width (SerialScheduleEnsemble::cross_shot_worker_hot_bytes()).
// A team this narrows opens under runtime::TeamCorePlacement, which under
// active binding puts each of its threads on its own physical core whatever
// OMP_PLACES lists. Written once so the driver, the cohort gate and the
// cohort's owner cannot answer it differently: every one of them passes the
// same `worker_hot_bytes`.
inline int horizontal_resolve_available_threads(
    int requested, size_t worker_hot_bytes = 0) noexcept {
    return ::ldpc::detail::smt_worker_count(requested, worker_hot_bytes);
}

// The stream count this partition resolves to, written once so the gate, the
// model and the driver cannot derive it differently: `min(threads, members x
// tiles)`, and none below two workers. The (member, tile) units are
// cut member-major into that many equal contiguous ranges, so every worker of
// the team owns work whatever the ratio of workers to members: at T = k x M
// each stream is one member over one of k tile blocks, and otherwise a stream
// may hold the tail of one member's tiles and the head of the next member's, as
// two spans.
constexpr size_t horizontal_async_cohort_streams(size_t thread_count,
                                                 size_t member_count,
                                                 size_t tile_count) noexcept {
    if (member_count < 2 || thread_count < 2) {
        return 0;
    }
    const size_t units = member_count * tile_count;
    return thread_count < units ? thread_count : units;
}

// The driver and its extra-state model price the same parked piece table.
// Two end pieces plus ceil(M/T) full members cover T < M; T >= M keeps two
// slots. Saturate adversarial model inputs before adding the end pieces so an
// oversized shape cannot wrap into a cheap admission.
constexpr size_t horizontal_async_cohort_pieces_per_stream(
    size_t stream_count, size_t member_count) noexcept {
    if (stream_count == 0 || stream_count >= member_count) {
        return 2U;
    }
    const size_t members = member_count / stream_count +
                           (member_count % stream_count != 0U ? 1U : 0U);
    return members > std::numeric_limits<size_t>::max() - 2U
               ? std::numeric_limits<size_t>::max()
               : members + 2U;
}

// One contiguous range per stream, and no finer: a span pays the per-span
// member seeding (O(bit_count x width)) once, and the chunk this route's byte
// budget grants is only a few tiles wide.

// Deep-iteration adoption band (Auto policy, output-neutral). The cross-shot
// kernel iterates a tile until its last lane stops, so a large iteration budget
// buys the scalar path more than the SIMD path, and workers compound it.
//
// Two bounds describe the region where a tile pays (the
// iteration-worker product budget and the multi-worker
// iteration limit); a shape outside either stays scalar.
//
// The band is read only where its premise holds: `input.lane_refill == false`
// (`kScheduleRefill` clear), which only the raw ABI reaches: the parity suites
// and the policy probe; no library route clears it. Its argument is the decay
// of a tile whose retired lanes idle; the worker-scoped lane refill re-seeds a
// retired lane with the next pending shot of the same member, its cure.
inline constexpr size_t kAutoIterationWorkerBudget = 80;
inline constexpr size_t kAutoMultiWorkerIterationLimit = 30;

// The thin long-row call, where the member loop is faster than the
// member-major tile, so Auto declines there: an all-horizontal cohort
// on a graph of mean check degree >= kAutoLongRowMeanCheckDegree with 4 x
// nonzero_shots x M < 5 x max_iterations x workers (fewer member-shots per
// worker than 1.25 x the iteration budget). On a long row the members' own
// edge-row object already fills its vector, while a member-major tile with no
// refill pool runs its slowest lane's rounds for every lane. The asynchronous
// member cohort (`member_streams`) has a live shared cutoff instead and is
// exempt.
inline constexpr size_t kAutoLongRowMeanCheckDegree = 128;

// How far past the reported cache a worker's hot member state may
// reach and still be adopted. The cross-shot kernel streams the graph
// once per member round for `vector_width` lanes, so a working set
// past the cache costs the vector path the same traffic it costs the
// scalar path per lane; the advantage decays with the working set.
//
// The bound is applied to both the per-worker figure (against
// one reported L2) and the aggregate (against the reported
// last-level cache). A set with vertical members takes eight and
// an all-horizontal set sixteen: the vertical kernel loses its
// advantage over the scalar route at a smaller working set.
inline constexpr size_t kAutoHotStateCacheMultiple = 8;
inline constexpr size_t kAutoHotStateCacheMultipleHorizontal = 16;

namespace chunk_sizing_detail {

constexpr size_t saturating_multiply(size_t left, size_t right) noexcept {
    return (left != 0 &&
            right > std::numeric_limits<size_t>::max() / left)
               ? std::numeric_limits<size_t>::max()
               : left * right;
}

constexpr size_t saturating_add(size_t left, size_t right) noexcept {
    return right > std::numeric_limits<size_t>::max() - left
               ? std::numeric_limits<size_t>::max()
               : left + right;
}

}  // namespace chunk_sizing_detail

// The cache half of the call-shape width rule, shared by every route that
// reads it: one worker's wider hot lane state `hot` fits
// kWidenCacheL2Multiple reported L2s, or `domain_workers` such states fit
// half the reported L3 (`l3` zero: not reported, that half fails).
constexpr bool widen_cache_fits(size_t hot, size_t l2, size_t l3,
                                size_t domain_workers) noexcept {
    return hot <= chunk_sizing_detail::saturating_multiply(
                      kWidenCacheL2Multiple, l2) ||
           (l3 != 0 && chunk_sizing_detail::saturating_multiply(
                           hot, std::max<size_t>(domain_workers, 1)) <=
                           l3 / 2U);
}

namespace chunk_sizing_detail {

// Extra bytes beyond required elements that one vector's resize allocates.
// A growing resize is conservatively priced at the larger of its requested
// size and twice its old size (the supported standard library's
// geometric-growth convention). A resize within the old capacity allocates
// nothing: the capacity an earlier call left is retained state, bounded by the
// chunk block's retention rule and reported by the owner's retained-bytes
// read-back, never charged to the call. Sum these per buffer.
constexpr size_t resize_growth_extra_bytes(
    size_t required, size_t old_size, size_t old_capacity,
    size_t value_bytes) noexcept {
    if (required <= old_capacity) {
        return 0;
    }
    const size_t capacity =
        std::max(required, saturating_multiply(old_size, size_t{2}));
    const size_t bytes = saturating_multiply(capacity, value_bytes);
    const size_t projected = saturating_multiply(required, value_bytes);
    return bytes == std::numeric_limits<size_t>::max()
        ? bytes : bytes - projected;
}

}  // namespace chunk_sizing_detail

// Projected bytes one chunk of shots costs, per shot:
//   rows x bit_count x S           S = scalar_bytes; the posterior rows stored:
//                                  `posterior_members` rows when nonzero
//                                  (the owner's compact extent,
//                                  compact_posterior_member_count(), with
//                                  its final-posterior tail;
//                                  ensemble_detail::compact_posterior_rows),
//                                  all member_count rows when zero
//   member_count x ceil(bits / 8)  compact SIMD hard-decision rows
//   member_count x 6               iterations + converged + finite flag
//   bit_count x S                  failed-path aggregate LLRs. This is an
//                                  upper bound: only
//                                  shots no member solved are stored, on the
//                                  worker that found them. The term is
//                                  kept: it prices the worst
//                                  case, and dropping it would move every
//                                  chunk boundary and with it every
//                                  partition-dependent work counter.
//   check_count                    compact per-chunk syndrome copy
//   4 x correction_limit + 9       per-lane convergence-cutoff state
// The compact payload's kept slot (4 bytes) lies under the aggregate term's
// bound.
// Member orders, worker tile scratch and finaliser state are chunk-invariant
// and are excluded: this prices the part that grows with the
// chunk. Every term saturates.
constexpr size_t horizontal_chunk_per_shot_bytes(
    size_t member_count,
    size_t bit_count,
    size_t check_count,
    size_t correction_limit,
    size_t scalar_bytes = sizeof(float),
    size_t posterior_members = 0) noexcept {
    const size_t rows = posterior_members == 0
        ? member_count
        : ensemble_detail::compact_posterior_rows(member_count, posterior_members);
    size_t bytes = chunk_sizing_detail::saturating_multiply(
        chunk_sizing_detail::saturating_multiply(rows, bit_count),
        scalar_bytes);
    bytes = chunk_sizing_detail::saturating_add(
        bytes,
        chunk_sizing_detail::saturating_multiply(
            member_count,
            chunk_sizing_detail::saturating_add(
                sizeof(int) + sizeof(uint8_t), sizeof(uint8_t))));
    bytes = chunk_sizing_detail::saturating_add(
        bytes,
        chunk_sizing_detail::saturating_multiply(
            member_count,
            bit_count / size_t{8} +
                static_cast<size_t>(bit_count % size_t{8} != 0)));
    bytes = chunk_sizing_detail::saturating_add(
        bytes,
        chunk_sizing_detail::saturating_multiply(bit_count, scalar_bytes));
    bytes = chunk_sizing_detail::saturating_add(bytes, check_count);
    return chunk_sizing_detail::saturating_add(
        bytes,
        chunk_sizing_detail::saturating_add(
            chunk_sizing_detail::saturating_multiply(
                correction_limit, sizeof(int)),
            sizeof(int) * size_t{2} + sizeof(uint8_t)));
}

// Which of the two clamp orders the chunk sizing uses: `Auto` prices and
// executes BudgetLast, `Force` WorkerFloor. Selects a partition: chunk
// boundaries move `dense_tiles`/`tile_iterations`/the
// executed-chunk record and nothing else.
enum class HorizontalChunkFloorPolicy {
    // `min(max(target, lower), upper)`: the byte budget is applied last and
    // beats the per-worker floor.
    BudgetLast,
    // The per-worker tile floor is applied outside the byte budget clamp
    // and is itself clamped by the Force-only 256 MiB ceiling; when, and only
    // when, the budget-clamped chunk would carry fewer than one complete tile
    // per worker, the chunk grows to the span target under that ceiling.
    WorkerFloor,
};

// Shots per chunk.
//
//   target = thread_count x 8 x span_target_tiles
//   lower  = max(8, thread_count x 8)                one complete tile/worker
//   upper  = max(8, round_down_8(budget_bytes / per_shot))
//   ceil   = round_down_8(kForcedChunkByteCeiling / per_shot)
//
// `budget_bytes` is the call's selected budget: kThroughputChunkBytes by
// default, kMaximumForcedChunkBytes where a caller names it; the ceiling
// clamp below bounds both.
//
//   BudgetLast  capacity = min(max(target, lower), upper)
//   WorkerFloor budgeted = min(target, upper)
//               capacity = budgeted >= lower                  not starved
//                            ? max(budgeted, max(8, min(lower, ceil)))
//                            : max(budgeted, max(8, min(target, ceil)))
//
// Why the floor sits outside the budget. Under `BudgetLast` the budget beats the
// floor, and the driver partitions with `thread_count = min(thread_count,
// tile_count)`, so a chunk carrying fewer complete tiles than workers idles
// the rest for the whole chunk: a cliff at large N x M: bb72 DEM (C=432,
// N=16164) at M=16 projects 1,073.9 KiB/shot, the budget caps the chunk at 56
// shots = 7 tiles, and a 16-worker Force call runs 7 workers. `WorkerFloor`
// grows a starved chunk to `min(target, ceil)`; a non-starved shape is
// arithmetically untouched.
//
// Documented limits. (a) A shape whose one-tile-per-worker floor does not fit
// the ceiling clamps to `ceil` and stays starved (bb144 M=16/T=16 -> 56 shots
// = 7 tiles). (b) `width` is fixed at 8 so this stays a pure CPU-independent
// function of (threads, M, N, C, K, span, policy); at width 16
// a starved bb72 M=16/T=16 chunk (232 shots) is 14 complete width-16 tiles,
// and a width-aware floor would exceed the ceiling (256 shots). Raising
// span_target_tiles still only grows chunks (to the budget, or on a starved
// shape to the ceiling).
constexpr size_t horizontal_chunk_capacity(
    size_t thread_count,
    size_t member_count,
    size_t bit_count,
    size_t check_count,
    size_t correction_limit,
    size_t span_target_tiles = kHorizontalSpanTargetTiles,
    HorizontalChunkFloorPolicy floor_policy =
        HorizontalChunkFloorPolicy::WorkerFloor,
    // Bytes of one exported posterior value; see
    // horizontal_chunk_per_shot_bytes(). The default is float32.
    size_t scalar_bytes = sizeof(float),
    // The per-chunk byte budget; see SerialEnsembleChunkByteBudget. The
    // default is 64 MiB.
    size_t budget_bytes = kMaximumForcedChunkBytes,
    // Further bytes a shot holds (the SECS row: its int32 sums).
    size_t extra_bytes_per_shot = 0,
    // The posterior rows a shot stores; see
    // horizontal_chunk_per_shot_bytes(). Zero prices all members.
    size_t posterior_members = 0) noexcept {
    const size_t width = kHorizontalChunkTileWidth;
    const size_t workers = thread_count == 0 ? size_t{1} : thread_count;
    const size_t tiles =
        span_target_tiles == 0 ? size_t{1} : span_target_tiles;
    const size_t per_shot = chunk_sizing_detail::saturating_add(
        horizontal_chunk_per_shot_bytes(member_count, bit_count, check_count, correction_limit, scalar_bytes, posterior_members),
        extra_bytes_per_shot);
    const size_t budget_shots =
        per_shot == 0
            ? std::numeric_limits<size_t>::max()
            : (budget_bytes / per_shot / width) * width;
    const size_t worker_tiles =
        chunk_sizing_detail::saturating_multiply(workers, width);
    const size_t lower = std::max(width, worker_tiles);
    const size_t upper = std::max(width, budget_shots);
    const size_t target =
        chunk_sizing_detail::saturating_multiply(worker_tiles, tiles);
    if (floor_policy == HorizontalChunkFloorPolicy::BudgetLast) {
        return std::min(std::max(target, lower), upper);
    }
    // The floor escape, clamped by the Force-only ceiling; `max(width, ...)`
    // keeps the absolute one-tile floor for a shape too large for even one
    // tile (Force never declines; the ceiling is descriptive there).
    const size_t ceiling_shots =
        per_shot == 0
            ? std::numeric_limits<size_t>::max()
            : (kForcedChunkByteCeiling / per_shot / width) * width;
    const size_t budgeted = std::min(target, upper);
    const size_t floor_shots =
        budgeted < lower  // fewer than one complete tile per worker
            ? std::max(width, std::min(target, ceiling_shots))
            : std::max(width, std::min(lower, ceiling_shots));
    return std::max(budgeted, floor_shots);
}

// There is one chunk model, the dense one: the finaliser scans the dense
// [shot][member][bit] block sequentially, and a shot-granular posterior pool
// costs more locality than its larger chunk buys back.

// Bytes the chunk sizing above actually projects. Under `BudgetLast` this is
// bounded by max(kMaximumForcedChunkBytes, 8 x per_shot_bytes); under
// `WorkerFloor` the starvation-conditional floor may raise it to at most
// max(kForcedChunkByteCeiling, 8 x per_shot_bytes). Both bounds collapse to
// kForcedChunkByteCeiling for every shape with per_shot_bytes <= 32 MiB; see
// kForcedChunkByteCeiling.
constexpr size_t horizontal_chunk_projected_bytes(
    size_t chunk_capacity,
    size_t member_count,
    size_t bit_count,
    size_t check_count,
    size_t correction_limit) noexcept {
    return chunk_sizing_detail::saturating_multiply(
        chunk_capacity,
        horizontal_chunk_per_shot_bytes(
            member_count, bit_count, check_count, correction_limit));
}

// The call's chunk under `chunk_byte_budget = Throughput`: as large as
// the memory allows. Inputs are the route's resident price per
// shot, `c0` (the chunk the 192 MiB budget prices for this call), the batch,
// the tile width and team, and the most shots the call may hold for a reason
// other than memory (the cohort table's ceiling; SIZE_MAX when none).
//
//   allowance unknown       -> min(B, c0)
//   F   = min(256 MiB, A / 4)               failure staging / flush bound
//   cap = min(A - F, G)                      bytes of chunk state
//   n   = cap / price                        the shots the cap holds
//   B <= c0 and n >= B      -> B, answered as unknown (the reading binds nothing)
//   round_down_W(n) >= c0   -> min(B, round_down_W(n), max(c0, round_down_W(limit)))
//   otherwise (degraded)    -> min(B, max(round_down_W(n), min(c0, W x T)))
//                              where that floor fits n; else round_down_W(n),
//                              or n itself below one tile
//   n == 0                  -> 1 shot (the unavoidable minimum, above the cap)
//
// `probe()` returns the allowance (`.known`, `.bytes`) and is invoked on every
// call; the callers decide what it costs (SerialScheduleEnsemble reads memory
// at most once per call, and hands every later resolver its one reading). The
// degrade branch's floor is one tile per worker, or c0 if smaller, so a known
// small share never runs a larger chunk than an unknown one, and the cap
// dominates it: a degraded chunk holds only the tiles the cap affords, and
// the span stream hands them to that many workers. A caller whose floor is
// one tile (the int8 store) passes T = 1. The answer is never zero.
inline constexpr size_t kChunkStateCeilingBytes = size_t{8} << 30U;  // G
inline constexpr size_t kChunkFlushCeilingBytes = kForcedChunkByteCeiling;

// F for an allowance: min(256 MiB, A / 4) when known, 256 MiB otherwise.
constexpr size_t chunk_flush_bytes(bool known, size_t allowance) noexcept {
    return known ? std::min(kChunkFlushCeilingBytes, allowance / 4U)
                 : kChunkFlushCeilingBytes;
}

struct CallChunkResolution {
    size_t shots = 0;
    // F, the failure-staging flush bound this call runs under.
    size_t flush_bytes = kChunkFlushCeilingBytes;
    // min(A - F, G) when the answer is known; zero otherwise.
    size_t cap_bytes = 0;
    bool probed = false;
    // The reading sized this chunk; false for an unknown reading and for a
    // B <= c0 reading that binds nothing.
    bool known = false;
};

template <typename Probe>
CallChunkResolution resolve_call_chunk(
    size_t price, size_t c0, size_t batch, size_t width, size_t threads,
    size_t ceiling_bytes, size_t limit_shots, Probe&& probe) {
    CallChunkResolution answer;
    width = std::max<size_t>(width, 1);
    c0 = std::max<size_t>(c0, 1);
    answer.shots = std::max<size_t>(std::min(batch, c0), 1);
    answer.probed = true;
    const auto allowance = probe();
    if (!allowance.known) {
        return answer;
    }
    const size_t a = allowance.bytes;
    const size_t flush = chunk_flush_bytes(true, a);
    const size_t cap = std::min(a - flush, ceiling_bytes);
    const size_t affordable = price == 0 ? batch : cap / price;
    if (batch <= c0 && affordable >= batch) {
        return answer;
    }
    answer.known = true;
    answer.flush_bytes = flush;
    answer.cap_bytes = cap;
    const size_t fit = price == 0 ? batch : affordable / width * width;
    if (fit >= c0) {
        const size_t limit = std::max(c0, limit_shots / width * width);
        answer.shots = std::min({batch, fit, limit});
    } else {
        const size_t floor_shots = std::min(
            c0, chunk_sizing_detail::saturating_multiply(width, std::max<size_t>(threads, 1)));
        // Not even one shot fits a zero `affordable`: the one-shot chunk is
        // the unavoidable minimum, and an unaffordable shot is reported by
        // its allocation's own MemoryError.
        answer.shots = std::max<size_t>(1, std::min(
            batch, floor_shots <= affordable ? std::max(floor_shots, fit)
                                             : (fit != 0 ? fit : affordable)));
    }
    return answer;
}

// ISA-neutral inputs to the conservative automatic-adoption model. The public
// ensemble supplies metrics for its bounded chunks; a direct backend caller
// supplies one active chunk. Zero reported_l2_bytes forbids adoption. The
// model compares one worker's hot state against the hot-state multiple x
// reported_l2_bytes (Linux reports one core's L2; the multiple is
// kAutoHotStateCacheMultipleHorizontal on an all-horizontal call,
// kAutoHotStateCacheMultiple with vertical members) and separately bounds the
// aggregate of every worker against the same multiple of reported_l3_bytes
// (falling back to worker_count x reported_l2_bytes): a scheduling
// heuristic, conservative in the one direction that
// matters. `dense_tiles` prices work, never storage: the tile-metric vector
// has one entry per worker. vector_width is the runtime width the call would
// select; the hot state's only width-dependent term, vector_width x
// scalar_bytes x (bit_count + edge_count), is member-independent (one member hot at a time),
// so width 16 doubles the estimate at every member count. max_iterations and
// worker_count are read together against kAutoIterationWorkerBudget /
// kAutoMultiWorkerIterationLimit. `vertical_member_count` (how many members
// run the vertical axis) and `max_column_degree` (D) are zero on an
// all-horizontal call and every term they feed is guarded on them, so an
// all-horizontal decision does not read them.
struct HorizontalAutoPolicyInput {
    size_t nonzero_shots = 0;
    size_t dense_tiles = 0;
    size_t active_chunks = 0;
    size_t min_complete_tiles_per_worker = 0;
    size_t worker_count = 1;
    size_t vector_width = 1;
    size_t member_count = 0;
    size_t check_count = 0;
    size_t bit_count = 0;
    size_t edge_count = 0;
    size_t logical_count = 0;
    size_t logical_edge_count = 0;
    // The public ensemble's in-engine finaliser retains only the posterior
    // rows the failed-shot rows read (`compact_posterior_members`, the
    // owner's compact_posterior_member_count), plus one packed hard row and one
    // finiteness byte per (shot, member). Raw ABI callers leave this false.
    bool compact_retirement_payload = false;
    size_t compact_posterior_members = 0;
    size_t max_iterations = 0;
    size_t max_chunk_shots = 0;
    // Vertical members (subset of member_count) and the widest CSC column.
    size_t vertical_member_count = 0;
    size_t max_column_degree = 0;
    size_t reported_l2_bytes = 0;
    // Zero means no last-level-cache capacity was reported; the aggregate
    // sanity bound then uses worker_count x reported_l2_bytes.
    size_t reported_l3_bytes = 0;
    // Bytes of one lane value: 2 on the int16 route, 4 on the f32
    // one and 8 on the f64 one. The lane state is `vector_width
    // x scalar_bytes x (bit_count + edge_count)`, so an f64
    // call at half the width holds the same hot bytes per
    // worker as its f32 twin. The default is float32.
    size_t scalar_bytes = sizeof(float);
    // Whether the executed schedule re-seeds a retired lane
    // (`kScheduleRefill`, which every ensemble call sets). Read by
    // the deep-iteration band only, whose whole premise is the occupancy decay
    // a non-refill tile suffers as its lanes retire and idle. `false` (the
    // default) applies the band.
    bool lane_refill = false;
    // kScheduleRoundMinimumHistory: the hot state also holds the [bit][lane]
    // history tile members 0 and 1 fold into.
    bool history_plane = false;
    // Whether the call runs the asynchronous member cohort (members
    // as worker streams with a live shared cutoff).
    // Read by the thin long-row clause only (kAutoLongRowMeanCheckDegree). The
    // ensemble's mirror asks the cohort gate with the call's workers, non-zero
    // shots and width; the executor asks it again with the activated team and
    // the chunk, so a disagreement can only cost speed, never a bit.
    bool member_streams = false;
    // Public compact output only: sum of each output plane's growth bytes
    // above this rung's required extent (resize_growth_extra_bytes). Capacity
    // an earlier call retained is not charged. Raw callers price zero.
    size_t compact_output_growth_bytes = 0;
    // The call-bytes cap. Zero is the fixed 256 MiB cap
    // (kForcedChunkByteCeiling); a call whose chunk was sized from a known
    // memory allowance passes max(256 MiB, cap_bytes + flush_bytes) from its
    // CallChunkResolution, its whole share.
    size_t call_byte_cap = 0;
    // Further bytes a chunk shot holds beyond the terms above (the SECS row's
    // int32 sums), as horizontal_chunk_capacity()'s extra_bytes_per_shot.
    size_t extra_bytes_per_shot = 0;
};

struct HorizontalAutoPolicyDecision {
    bool adopt = false;
    size_t estimated_hot_worker_bytes = 0;
    size_t estimated_retained_bytes = 0;
    size_t estimated_call_bytes = 0;
    uint64_t guaranteed_edge_work = 0;
    uint64_t budget_edge_work = 0;
    // The span target this decision was priced at and, when it adopts, the one
    // the executed decode must size chunks with. Defaults to the shipped
    // target (a default-constructed decision means "Force sizing"); set by the
    // ladder walk, never by horizontal_auto_policy() itself.
    size_t span_target_tiles = kHorizontalSpanTargetTiles;
    const char* fallback_reason = "";
};

// Returns zero when the platform cannot report an L2 capacity. This is a
// scheduling heuristic; a heterogeneous machine can have a smaller cache.
// On mainstream x86 the reported value is one core's
// L2, which is why the policy budgets a single worker against it.
size_t horizontal_reported_l2_cache_bytes() noexcept;

// Returns zero when the platform cannot report a last-level-cache capacity.
// Used only for the aggregate sanity bound described on
// HorizontalAutoPolicyInput; an unknown L3 never blocks adoption by itself.
size_t horizontal_reported_l3_cache_bytes() noexcept;

HorizontalAutoPolicyDecision horizontal_auto_policy(
    const HorizontalAutoPolicyInput& input) noexcept;

// The Auto route's span-aware entry point (kHorizontalAutoSpanLadder).
// `span_invariant` carries every policy field independent of the partition;
// `chunk_metrics(span, input)` fills the four that depend on it
// (max_chunk_shots, dense_tiles, active_chunks, min_complete_tiles_per_worker).
// The first rung the policy accepts wins and its span_target_tiles is what
// the caller must execute with; when no rung adopts, the shipped rung's
// decision is reported. One definition, called by the ensemble's mirror and
// pinned by tests/cpp/serial_ensemble_auto_policy_probe.cpp.
template <typename ChunkMetrics>
HorizontalAutoPolicyDecision horizontal_auto_policy_over_span_ladder(
    const HorizontalAutoPolicyInput& span_invariant,
    ChunkMetrics&& chunk_metrics) {
    HorizontalAutoPolicyDecision shipped_rung;
    for (size_t rung = 0; rung < kHorizontalAutoSpanLadder.size(); ++rung) {
        const size_t span = kHorizontalAutoSpanLadder[rung];
        HorizontalAutoPolicyInput input = span_invariant;
        chunk_metrics(span, input);
        HorizontalAutoPolicyDecision decision = horizontal_auto_policy(input);
        decision.span_target_tiles = span;
        if (decision.adopt) {
            return decision;
        }
        if (rung == 0) {
            shipped_rung = decision;
        }
    }
    return shipped_rung;
}
