// serial_ensemble_dispatch_policy.inc
//
// When a kernel over many shots is worth running, and what it costs in memory: the least work, the run of the chosen
// backend, the cache sizes, the bytes of a worker and of the asynchronous cohort, and the policy of an automatic request
// (horizontal_auto_policy). A fragment of serial_ensemble_dispatch.cpp, included inside namespace ldpc::ensemble_simd.

namespace {

constexpr uint64_t kMinGuaranteedEdgeWork = uint64_t{1} << 18U;
constexpr uint64_t kMinBudgetEdgeWork = uint64_t{1} << 20U;
// The allocation-cliff guard, aligned with the ceiling the chunk sizer uses.
//
// This cap reads the chunk-scaled projection plus the team-scaled terms
// (per-worker hot state, the semantic finalisers, the member orders, the tile
// metrics). The chunk sizer bounds the chunk-scaled half on its own against
// the call's own budget (`kThroughputChunkBytes` (192 MiB) by default,
// `kMaximumForcedChunkBytes` (64 MiB) under `chunk_byte_budget=Default`), so
// setting this cap to that same budget would make it unsatisfiable by
// construction on every shape whose chunk sizing is budget-bound: the chunk
// arrives at the budget by design and the team terms then push the projection
// over, at every rung of the span ladder that still leaves the budget binding.
// This is also why the routed budget must stay strictly under this cap with
// room to spare (see kThroughputChunkBytes).
//
// `kForcedChunkByteCeiling` is the documented ceiling the force path's own
// chunk sizing is bounded by, so pricing Auto against it states the rule
// plainly: Auto never projects an allocation the forced route would not
// already make on the same shape. The chunk-scaled half stays bounded by the
// chunk sizer, the team-scaled half stays bounded by the per-worker and
// aggregate cache gates below, and this remains the cliff guard for a shape
// that escapes both.
constexpr size_t kMaximumAutomaticCallBytes = kForcedChunkByteCeiling;
static_assert(kMaximumAutomaticCallBytes > kMaximumForcedChunkBytes,
              "the Auto call-bytes cap must leave room for the team-scaled "
              "terms above the chunk budget the chunk sizer enforces, or it "
              "cannot be satisfied by a budget-bound chunk");
// Edge visits a vertical member costs per round, relative to a horizontal
// one: the forward emit-and-park scan and the backward suffix-and-update
// scan each touch every edge of every column once. See where it is applied.
constexpr size_t kVerticalEdgeWorkWeight = 2;

// The overflow guards of this TU's byte projections are those of
// serial_ensemble_sizing_policy.inc: one spelling of the saturation
// rule, so the two cannot drift.
using chunk_sizing_detail::saturating_add;
using chunk_sizing_detail::saturating_multiply;

uint64_t saturated_work(size_t first,
                        size_t second,
                        size_t third,
                        size_t fourth = 1) noexcept {
    size_t value = saturating_multiply(first, second);
    value = saturating_multiply(value, third);
    value = saturating_multiply(value, fourth);
    return value > static_cast<size_t>(
                       std::numeric_limits<uint64_t>::max())
               ? std::numeric_limits<uint64_t>::max()
               : static_cast<uint64_t>(value);
}

#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2) ||     \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512) ||  \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON) ||    \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
#define LDPC_HAVE_ANY_HORIZONTAL_SIMD 1

// One selection site for every SIMD entry point. The width policy resolves the
// kind; this dispatches it. Takes the scratch vectors because Impl is a
// private nested type only the friend entry points can
// name.
template <typename Scalar>
HorizontalBatchReport run_selected_simd_backend(
    const HorizontalBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output,
    std::vector<detail::WorkerScratch<Scalar>>& workers,
    std::vector<size_t>& nonzero_shots,
    std::vector<detail::TileMetrics>& tile_metrics,
    detail::AsyncCohortCutoffState& async_cutoff) {
    // Which object runs is a width question: there is one object per (ISA,
    // scalar type) and the ISA is the width. A caller that priced its own
    // call states the width it priced in `input.vector_width`; zero (what
    // every raw-ABI caller passes) means the process-selected width. A width
    // this build did not compile falls through to the one it did: width is a
    // speed choice and never a capability decline.
    if constexpr (std::is_same_v<Scalar, std::int16_t>) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
        const size_t requested =
            input.vector_width != 0 ? input.vector_width
                                    : kHorizontalVectorWidthAvx2I16;
        if (requested >= kHorizontalVectorWidthAvx512I16 &&
            horizontal_widest_vector_width(sizeof(std::int16_t)) ==
                kHorizontalVectorWidthAvx512I16) {
            return detail::run_horizontal_batch_avx512_i16(
                input, output, workers, nonzero_shots, tile_metrics,
                async_cutoff);
        }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
        return detail::run_horizontal_batch_avx2_i16(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
        // An AVX-512-only build: W32 is the only integer object present, so a
        // narrower call-shape request runs that
        // byte-identical object. In the normal
        // two-object build the AVX2 arm above remains the W16 selection.
        return detail::run_horizontal_batch_avx512_i16(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
        // The AArch64 build: the eight-lane NEON object is the one integer
        // object present.
        return detail::run_horizontal_batch_neon_i16(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
#else
        LDPC_THROW(
            "the int16 serial-ensemble cross-shot object is unavailable on "
            "this CPU");
#endif
    } else {
    const size_t requested =
        input.vector_width != 0
            ? input.vector_width
            : (std::is_same_v<Scalar, float>
                   ? horizontal_selected_vector_width()
                   : horizontal_selected_vector_width_f64());
#if !defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
    // A build with no wider object has nothing to choose between.
    (void)requested;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
    // A width is a request: the wider object runs only
    // where the runtime really provides it, and
    // horizontal_widest_vector_width() is the same capability answer the
    // pricing side asked, so a call priced at the wider width on this host
    // executes there and reports the width it was priced at.
    if (requested >= horizontal_vector_width_avx512<Scalar> &&
        horizontal_widest_vector_width(sizeof(Scalar)) ==
            horizontal_vector_width_avx512<Scalar>) {
        if constexpr (std::is_same_v<Scalar, float>) {
            return detail::run_horizontal_batch_avx512_f32(
                input, output, workers, nonzero_shots, tile_metrics,
                async_cutoff);
        } else {
            return detail::run_horizontal_batch_avx512_f64(
                input, output, workers, nonzero_shots, tile_metrics,
                async_cutoff);
        }
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    if constexpr (std::is_same_v<Scalar, float>) {
        return detail::run_horizontal_batch_avx2_f32(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    } else {
        return detail::run_horizontal_batch_avx2_f64(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    }
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
    // An AVX-512-only build: the wider object is the only one
    // there is, and a narrower request runs it.
    if constexpr (std::is_same_v<Scalar, float>) {
        return detail::run_horizontal_batch_avx512_f32(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    } else {
        return detail::run_horizontal_batch_avx512_f64(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    }
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON)
    // The AArch64 build: the 128-bit objects are the only float objects
    // present, at four f32 / two f64 shots per register.
    if constexpr (std::is_same_v<Scalar, float>) {
        return detail::run_horizontal_batch_neon_f32(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    } else {
        return detail::run_horizontal_batch_neon_f64(
            input, output, workers, nonzero_shots, tile_metrics,
            async_cutoff);
    }
#else
    // Reached only where neither vector object was compiled, so the cause is
    // the build.
    LDPC_THROW(
        "no serial-ensemble SIMD object was compiled into this build");
#endif
    }
}
#endif

}  // namespace

size_t horizontal_reported_l2_cache_bytes() noexcept {
    // Read once per process (runtime::reported_l2_cache_bytes()): Auto
    // consults it on every batch call.
    return runtime::reported_l2_cache_bytes();
}

size_t horizontal_reported_l3_cache_bytes() noexcept {
    return runtime::reported_l3_cache_bytes();
}

namespace {

// One heap block, charged at an upper bound for the size the allocator really
// reserves for it: the request plus the block overhead, rounded up to a page.
// The bound and its proof live on kWorkerAllocationPageBytes in
// serial_ensemble_backend.hpp. Zero bytes means no allocation at all, which is
// what a released body costs.
constexpr size_t allocation_bytes(size_t bytes) noexcept {
    if (bytes == 0) {
        return 0;
    }
    const size_t page = kWorkerAllocationPageBytes;
    const size_t charged =
        saturating_add(bytes, kWorkerAllocationBlockOverheadBytes);
    const size_t pages = saturating_add(charged, page - 1U) / page;
    return saturating_multiply(pages, page);
}

}  // namespace

size_t horizontal_worker_state_bytes(
    const HorizontalWorkerStateShape& shape) noexcept {
    // Written straight from the documented resident model, saturating at every
    // step so an overflowing shape lands on
    // SIZE_MAX, which every gate rejects.
    const size_t lane_bytes =
        saturating_multiply(shape.vector_width, shape.scalar_bytes);
    // posterior [bit][lane] and messages [edge][lane].
    const size_t per_member = saturating_add(
        allocation_bytes(saturating_multiply(lane_bytes, shape.bit_count)),
        allocation_bytes(saturating_multiply(lane_bytes, shape.edge_count)));
    // Container bookkeeping: the worker record is an object in the team
    // vector; still resident. The record is charged without its
    // vertical-axis control blocks (the caller adds them where the route grows
    // them); subtracted rather than omitted because the rest of the record is
    // charged at object size.
    // The record charged is the one the route really instantiates: the f64 and
    // int16 records' lane vectors are the same objects at different element
    // types, so only the precision selects between them.
    const size_t bookkeeping =
        shape.scalar_bytes == sizeof(double)
            ? sizeof(detail::WorkerScratchF64) -
                  detail::vertical_worker_control_block_bytes<double>()
            : shape.scalar_bytes == sizeof(std::int16_t)
                  ? sizeof(detail::WorkerScratchI16) -
                        detail::vertical_worker_control_block_bytes<
                            std::int16_t>()
                  : sizeof(detail::WorkerScratchF32) -
                        detail::vertical_worker_control_block_bytes<float>();
    // The worker-scoped remainder, charged once: two syndrome lane-mask arrays
    // and the per-bit hard-decision masks, each its own heap block.
    const size_t decision_mask_bytes =
        shape.vector_width > 16 ? sizeof(uint32_t) : sizeof(uint16_t);
    const size_t shared = saturating_add(
        saturating_add(
            allocation_bytes(saturating_multiply(shape.bit_count,
                                                 decision_mask_bytes)),
            saturating_multiply(
                allocation_bytes(
                    saturating_multiply(shape.check_count, sizeof(uint32_t))),
                size_t{2})),
        // The round-minimum tile, one posterior's size, where it is kept.
        shape.history_plane
            ? allocation_bytes(saturating_multiply(lane_bytes, shape.bit_count))
            : size_t{0});
    // The span cutoff record: correction_limit ints of earliest rounds, a
    // count, a cutoff round and a known flag, per shot of the widest span:
    // four heap blocks, sized by prepare_span_cutoff().
    const size_t cutoff = saturating_add(
        allocation_bytes(saturating_multiply(
            saturating_multiply(shape.span_capacity, shape.correction_limit),
            sizeof(int))),
        saturating_add(
            saturating_multiply(
                allocation_bytes(saturating_multiply(shape.span_capacity,
                                                     sizeof(int))),
                size_t{2}),
            allocation_bytes(saturating_multiply(shape.span_capacity,
                                                 sizeof(uint8_t)))));
    return saturating_add(
        saturating_multiply(per_member, shape.member_count),
        saturating_add(bookkeeping, saturating_add(shared, cutoff)));
}

namespace detail {

std::size_t async_cohort_cutoff_bytes(
    const AsyncCohortCutoffState& cutoff) noexcept {
    if (cutoff.capacity == 0) {
        return 0;
    }
    // What is really held: at K = 1 the guard and the K-smallest list have no
    // writer and are never allocated, so they are not charged here either.
    // After a K > 1 -> K = 1 reconfigure on the same instance the guard block
    // survives (grow-only, like every other pool here) and is still charged:
    // the residency model prices what is resident.
    return allocation_bytes(cutoff.capacity * sizeof(std::atomic<int>)) +
           (cutoff.guard == nullptr
                ? std::size_t{0}
                : allocation_bytes(cutoff.capacity *
                                   sizeof(std::atomic_flag))) +
           allocation_bytes(cutoff.earliest_rounds.capacity() * sizeof(int)) +
           allocation_bytes(cutoff.earliest_counts.capacity() * sizeof(int)) +
           (cutoff.arrival_capacity == 0
                ? std::size_t{0}
                : allocation_bytes(cutoff.arrival_capacity *
                                   sizeof(std::atomic<int>)) +
                      allocation_bytes(2 * cutoff.arrival_capacity *
                                       sizeof(std::atomic<std::uint64_t>)));
}

}  // namespace detail

// The shared table for `shot_count` compacted shots: a packed atomic cutoff and
// a guard flag per shot, plus the K-smallest list and its count. Four heap
// blocks, charged at the same allocator bound every other resident figure uses.
size_t horizontal_async_cohort_table_bytes(
    size_t shot_count, size_t correction_limit) noexcept {
    if (shot_count == 0) {
        return 0;
    }
    return saturating_add(
        saturating_add(
            allocation_bytes(saturating_multiply(
                shot_count, sizeof(std::atomic<int>))),
            allocation_bytes(saturating_multiply(
                shot_count, sizeof(std::atomic_flag)))),
        saturating_add(
            allocation_bytes(saturating_multiply(
                saturating_multiply(shot_count, correction_limit),
                sizeof(int))),
            allocation_bytes(
                saturating_multiply(shot_count, sizeof(int)))));
}

// Vertical summaries have three magnitude and five index arrays, plus two
// magnitude column temporaries. Each allocation uses its own element width.
size_t async_cohort_vertical_stream_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    if (!shape.vertical_members) {
        return 0;
    }
    const size_t rows = shape.check_count;
    const size_t row_lanes = saturating_multiply(rows, shape.vector_width);
    const size_t column_lanes =
        saturating_multiply(shape.max_column_degree, shape.vector_width);
    const size_t index_bytes = shape.scalar_bytes == sizeof(std::int16_t)
                                  ? sizeof(std::int16_t) : sizeof(int);
    const auto summary_bytes = [&](size_t count) noexcept {
        return saturating_add(
            saturating_multiply(allocation_bytes(saturating_multiply(
                count, shape.scalar_bytes)), size_t{3}),
            saturating_multiply(allocation_bytes(saturating_multiply(
                count, index_bytes)), size_t{5}));
    };
    const size_t column_block =
        allocation_bytes(saturating_multiply(column_lanes, shape.scalar_bytes));
    return saturating_add(
        summary_bytes(row_lanes),
        saturating_add(
            saturating_multiply(column_block, size_t{2}),
            saturating_add(
                summary_bytes(rows),
                // The eighteen control blocks themselves, which
                // horizontal_worker_state_bytes() subtracts from the worker
                // record: on this route they are not empty.
                detail::vertical_worker_control_block_bytes<float>())));
}

namespace {

// One stream's resident bytes. It holds what one member-major worker of the
// same axis holds (the async partition changes which (member, shot block) a
// worker owns and nothing about what a worker allocates), so the horizontal
// half is the existing model at member_count = 1 and there is no second byte
// model to drift. The vertical half is the any-axis team's own allocation
// list.
size_t async_cohort_stream_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    HorizontalWorkerStateShape stream;
    stream.bit_count = shape.bit_count;
    stream.check_count = shape.check_count;
    stream.edge_count = shape.edge_count;
    stream.member_count = 1;
    stream.correction_limit = shape.correction_limit;
    stream.vector_width = shape.vector_width;
    // One slot, and the reason a stream is never larger than the member-major
    // worker it replaces: the cohort publishes the K-smallest state into the
    // shared table, so the per-worker span record is not sized to a span here
    // while that worker's is. prepare_worker_scratch_team() is
    // told the same thing through `cutoff_span_override`.
    stream.span_capacity = 1;
    // The stream's precision, carried through: an f64
    // stream's lane state is eight bytes per lane and a gate told four would
    // admit a team twice the size it priced.
    stream.scalar_bytes = shape.scalar_bytes;
    stream.history_plane = shape.history_plane;
    return saturating_add(horizontal_worker_state_bytes(stream),
                          async_cohort_vertical_stream_bytes(shape));
}

// The control objects sized per shot or per stream: the compacted shot list,
// one tile-metric record per stream and one parked-exception record per piece. Charged
// as extra state: the member-major route keeps a shot list and tile metrics of its
// own, but they are counted here, because the control
// objects are the cohort's and because charging them is the conservative
// direction for a gate.
size_t async_cohort_control_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    return saturating_add(
        allocation_bytes(
            saturating_multiply(shape.chunk_shots, sizeof(size_t))),
        saturating_add(
            allocation_bytes(saturating_multiply(
                shape.stream_count, sizeof(detail::TileMetrics))),
            allocation_bytes(saturating_multiply(
                saturating_multiply(
                    shape.stream_count,
                    horizontal_async_cohort_pieces_per_stream(
                        shape.stream_count, shape.member_count)),
                sizeof(detail::AsyncCohortStreamRecord)))));
}

// The chunk state the streams read and write. Resident while the team runs and
// therefore part of the whole-team figure below, but not extra: the
// member-major route materialises exactly the same mirrors and the
// same output rows for the same call, so a gate that
// charged them would price the batch.
size_t async_cohort_chunk_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    const size_t states =
        saturating_multiply(shape.chunk_shots, shape.member_count);
    // The output rows: M x N posteriors at this call's precision, plus one
    // iteration count and one convergence byte per (shot, member).
    const size_t output = saturating_add(
        allocation_bytes(saturating_multiply(
            saturating_multiply(states, shape.bit_count),
            shape.scalar_bytes)),
        saturating_add(
            allocation_bytes(saturating_multiply(states, sizeof(int))),
            allocation_bytes(states)));
    // The syndrome mirrors: the contiguous byte block the engine materialises
    // for a chunk, and the packed row mirror beside it.
    const size_t syndromes = saturating_add(
        allocation_bytes(
            saturating_multiply(shape.chunk_shots, shape.check_count)),
        allocation_bytes(saturating_multiply(
            shape.chunk_shots,
            saturating_add(shape.check_count, size_t{7}) / size_t{8})));
    return saturating_add(output, syndromes);
}

// The arrival rule's ticket and two admission words per shot, priced only
// where the call runs the rule.
size_t async_cohort_arrival_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    if (!shape.arrival || shape.shot_count == 0) {
        return 0;
    }
    return saturating_add(
        allocation_bytes(
            saturating_multiply(shape.shot_count, sizeof(std::atomic<int>))),
        allocation_bytes(saturating_multiply(
            saturating_multiply(shape.shot_count, size_t{2}),
            sizeof(std::atomic<std::uint64_t>))));
}

}  // namespace

size_t horizontal_async_cohort_extra_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    // Rule (b) on HorizontalAsyncCohortShape, written straight out. The surplus
    // term is zero for every partition this backend produces (`min(T, M x
    // tiles) <= T`, horizontal_async_cohort_streams()) but is charged: the
    // shape is a public ABI a caller can price with any
    // stream count.
    const size_t surplus_streams =
        shape.stream_count > shape.thread_count
            ? shape.stream_count - shape.thread_count
            : size_t{0};
    return saturating_add(
        saturating_add(horizontal_async_cohort_table_bytes(
                           shape.shot_count, shape.correction_limit),
                       async_cohort_arrival_bytes(shape)),
        saturating_add(
            async_cohort_control_bytes(shape),
            saturating_multiply(async_cohort_stream_bytes(shape),
                                surplus_streams)));
}

size_t horizontal_async_cohort_bytes(
    const HorizontalAsyncCohortShape& shape) noexcept {
    return saturating_add(
        saturating_multiply(async_cohort_stream_bytes(shape),
                            shape.stream_count),
        saturating_add(
            saturating_add(horizontal_async_cohort_table_bytes(
                               shape.shot_count, shape.correction_limit),
                           async_cohort_arrival_bytes(shape)),
            saturating_add(async_cohort_chunk_bytes(shape),
                           async_cohort_control_bytes(shape))));
}

size_t horizontal_async_cohort_byte_ceiling() noexcept {
    // Detected once, like every other cache figure here.
    static const size_t ceiling = []() noexcept {
        const size_t reported_l3 = horizontal_reported_l3_cache_bytes();
        if (reported_l3 == 0) {
            return kMaximumAsyncCohortBytes;
        }
        return std::min(kMaximumAsyncCohortBytes, reported_l3);
    }();
    return ceiling;
}

HorizontalAsyncCohortDecision horizontal_async_cohort_decision(
    const HorizontalAsyncCohortShape& shape) noexcept {
    HorizontalAsyncCohortDecision decision;
    // The extra state is the gate.
    decision.extra_bytes = horizontal_async_cohort_extra_bytes(shape);
    if (decision.extra_bytes > horizontal_async_cohort_byte_ceiling()) {
        decision.decline_reason = kAsyncCohortResidencyReason;
        return decision;
    }
    decision.adopt = true;
    return decision;
}

HorizontalAutoPolicyDecision horizontal_auto_policy(
    const HorizontalAutoPolicyInput& input) noexcept {
    HorizontalAutoPolicyDecision decision;
    if (input.vector_width < 2 || input.member_count < 2 ||
        input.worker_count == 0 || input.max_iterations == 0) {
        decision.fallback_reason =
            "the SIMD shape or execution budget is ineligible";
        return decision;
    }
    if (input.nonzero_shots == 0 || input.active_chunks == 0) {
        decision.fallback_reason =
            "the batch has no nonzero syndromes";
        return decision;
    }
    if (input.min_complete_tiles_per_worker < 1) {
        decision.fallback_reason =
            "an active chunk has no complete SIMD tile per worker";
        return decision;
    }
    // The thin long-row call on the member-major tile; see
    // kAutoLongRowMeanCheckDegree.
    if (!input.member_streams && input.vertical_member_count == 0 &&
        input.check_count != 0 &&
        input.edge_count >= saturating_multiply(kAutoLongRowMeanCheckDegree,
                                                input.check_count) &&
        saturating_multiply(
            saturating_multiply(input.nonzero_shots, input.member_count),
            size_t{4}) <
            saturating_multiply(
                saturating_multiply(input.max_iterations, input.worker_count),
                size_t{5})) {
        decision.fallback_reason =
            "a thin call gives each worker fewer member-shots than the "
            "iteration budget needs on a long-row graph";
        return decision;
    }

    // Require at least 75% lane occupancy over the compacted dense tiles.
    const size_t occupied_quarters =
        saturating_multiply(input.nonzero_shots, size_t{4});
    const size_t available_quarters = saturating_multiply(
        saturating_multiply(input.dense_tiles, input.vector_width),
        size_t{3});
    if (occupied_quarters < available_quarters) {
        decision.fallback_reason =
            "compacted SIMD lane occupancy is below 75 percent";
        return decision;
    }

    // Vertical work weight: a vertical member visits every edge twice per round
    // (forward emit-and-park, backward suffix) against the horizontal member's
    // scan-plus-emit. Two is the conservative integer weight (the work floors
    // it feeds are minimums). `weighted_members == member_count` exactly when
    // there is no vertical member.
    const size_t weighted_members = saturating_add(
        input.member_count,
        saturating_multiply(input.vertical_member_count,
                            kVerticalEdgeWorkWeight - 1U));
    decision.guaranteed_edge_work = saturated_work(
        input.nonzero_shots, weighted_members, input.edge_count);
    decision.budget_edge_work = saturated_work(
        input.nonzero_shots, weighted_members, input.edge_count,
        input.max_iterations);
    if (decision.guaranteed_edge_work < kMinGuaranteedEdgeWork ||
        decision.budget_edge_work < kMinBudgetEdgeWork) {
        decision.fallback_reason =
            "the member, graph, and iteration work is too small";
        return decision;
    }

    // The round-minimum tile is one more posterior's worth of hot lane state.
    const size_t graph_words = saturating_add(
        saturating_add(input.bit_count, input.edge_count),
        input.history_plane ? input.bit_count : size_t{0});
    const size_t lane_state_bytes = saturating_multiply(
        saturating_multiply(input.vector_width, input.scalar_bytes),
        graph_words);
    const size_t syndrome_mask_bytes =
        saturating_multiply(input.check_count, sizeof(uint32_t));
    size_t member_major_bytes =
        saturating_add(lane_state_bytes, syndrome_mask_bytes);
    if (input.vertical_member_count != 0) {
        // Row summaries and their templates mix magnitude and index widths;
        // column temporaries contain magnitudes only. H and V share messages.
        const size_t index_bytes = input.scalar_bytes == sizeof(std::int16_t)
                                      ? sizeof(std::int16_t) : sizeof(int);
        const size_t summary_bytes = saturating_multiply(input.check_count,
            saturating_add(saturating_multiply(size_t{3}, input.scalar_bytes),
                           saturating_multiply(size_t{5}, index_bytes)));
        const size_t column_bytes = saturating_multiply(
            saturating_multiply(input.max_column_degree, size_t{2}),
            input.scalar_bytes);
        member_major_bytes = saturating_add(
            member_major_bytes,
            saturating_multiply(
                input.vector_width, saturating_add(summary_bytes, column_bytes)));
        member_major_bytes = saturating_add(
            member_major_bytes,
            summary_bytes);
    }
    // One member is hot at a time on every route this policy prices.
    decision.estimated_hot_worker_bytes = member_major_bytes;
    if (input.reported_l2_bytes == 0) {
        decision.fallback_reason =
            "reliable L2 cache capacity is unavailable";
        return decision;
    }
    // reported_l2_bytes is a *per-core* capacity on mainstream x86, and a
    // worker's tile state is private to that worker, so one
    // worker is budgeted against one reported L2. How far past it
    // adoption still pays is the hot-state multiple:
    // the vector path streams the graph once for `vector_width` lanes, so
    // its advantage decays with the working set, and the
    // multiple is where it ends: sixteen for an
    // all-horizontal set, eight for a set with vertical members.
    const size_t hot_multiple = input.vertical_member_count == 0
                                    ? kAutoHotStateCacheMultipleHorizontal
                                    : kAutoHotStateCacheMultiple;
    if (decision.estimated_hot_worker_bytes >
        saturating_multiply(input.reported_l2_bytes, hot_multiple)) {
        decision.fallback_reason =
            "per-worker SIMD state exceeds the measured cache adoption bound";
        return decision;
    }
    // Aggregate sanity bound: concurrent workers still share a last-level
    // cache. Charge them all against the reported L3, or (when no L3
    // capacity is reported) against worker_count private L2s, which is the
    // weakest bound that still rejects a shape no cache hierarchy could hold;
    // at the same multiple, for the same reason.
    const size_t aggregate_hot_worker_bytes = saturating_multiply(
        input.worker_count, decision.estimated_hot_worker_bytes);
    const size_t aggregate_capacity = saturating_multiply(
        input.reported_l3_bytes != 0
            ? input.reported_l3_bytes
            : saturating_multiply(input.worker_count,
                                 input.reported_l2_bytes),
        hot_multiple);
    if (aggregate_hot_worker_bytes > aggregate_capacity) {
        decision.fallback_reason =
            "aggregate SIMD worker state exceeds the measured last-level "
            "cache adoption bound";
        return decision;
    }

    // Bound the dense or consumed-row posterior export, all-member state and
    // optional compact retirement rows, syndrome storage, orders, finaliser
    // state and hot worker state: an allocation-cliff guard. Every term
    // the cap reads is chunk-scaled or team-scaled, which
    // is what makes it that guard; nothing it reads grows with the whole
    // batch.
    //
    // The two whole-batch terms are priced here and left out of
    // the cap, because charging either would make the cap a batch-size policy
    // that fires at every rung of the span ladder. (1) The retained failed-shot
    // aggregate (2 x nonzero x bit_count x scalar_bytes, span-independent) is a published
    // field of this decision. It is charged twice (the incrementally grown
    // vector may retain ~2x; the repair pipelines borrow it), and the same
    // estimate serves BP-only calls so the decision is caller-independent. (2)
    // The failed-shot index (the call's list of all-failed shot ids and the
    // pipelines' per-shot failure flag) has the same shape at a few bytes a
    // shot, so it is priced
    // beside the aggregate.
    const size_t posterior_members =
        input.compact_retirement_payload && input.compact_posterior_members != 0
            ? ensemble_detail::compact_posterior_rows(input.member_count,
                                                      input.compact_posterior_members)
            : input.member_count;
    const size_t posterior_bytes = saturating_multiply(
        saturating_multiply(input.max_chunk_shots, posterior_members),
        saturating_multiply(input.bit_count, input.scalar_bytes));
    const size_t member_state_bytes = saturating_multiply(
        saturating_multiply(input.max_chunk_shots, input.member_count),
        sizeof(int) + sizeof(uint8_t));
    const size_t dense_bytes = saturating_add(posterior_bytes, member_state_bytes);
    const size_t compact_retirement_bytes =
        input.compact_retirement_payload
            ? saturating_multiply(
                  saturating_multiply(input.max_chunk_shots,
                                      input.member_count),
                  saturating_add(
                      input.bit_count / size_t{8} +
                          static_cast<size_t>(input.bit_count % size_t{8} !=
                                              0),
                      sizeof(uint8_t)))
            : size_t{0};
    const size_t syndrome_bytes = saturating_multiply(
        input.max_chunk_shots, input.check_count);
    // Growth is summed per output plane above its required size by the owning
    // route; retained capacity is not charged.
    const size_t compact_capacity_bytes = input.compact_retirement_payload
        ? input.compact_output_growth_bytes
        : size_t{0};
    // Member orders are one uniform-stride block, so a vertical member's bit
    // permutation widens the stride for every member.
    const size_t order_unit_count =
        input.vertical_member_count != 0
            ? std::max(input.check_count, input.bit_count)
            : input.check_count;
    const size_t order_bytes = saturating_multiply(
        saturating_multiply(input.member_count, order_unit_count),
        sizeof(int));
    const size_t worker_bytes = aggregate_hot_worker_bytes;
    const size_t retained_aggregate_once = saturating_multiply(
        saturating_multiply(input.nonzero_shots, input.bit_count),
        input.scalar_bytes);
    const size_t failure_index_bytes = saturating_multiply(
        input.nonzero_shots,
        sizeof(size_t) * size_t{3} + sizeof(uint8_t));
    decision.estimated_retained_bytes = saturating_add(
        saturating_multiply(retained_aggregate_once, size_t{2}),
        failure_index_bytes);
    const size_t chunk_aggregate_bytes = saturating_multiply(
        saturating_multiply(input.max_chunk_shots, input.bit_count),
        input.scalar_bytes);
    // One pair of counters per worker: under refill a worker
    // streams its whole span through one lane group, so there is no per-tile
    // record to keep (see reset_tile_metrics()).
    const size_t tile_metric_bytes = saturating_multiply(
        input.worker_count, sizeof(uint64_t) * size_t{2});
    // One semantic finaliser per SIMD worker owns fixed-order
    // double accumulation, channel/aggregate floats, output bytes, member
    // state, and one axis tag per member. Full member orders/fingerprints are
    // not copied into these semantic-tail-only worker objects.
    const size_t finaliser_bit_bytes = saturating_multiply(
        input.bit_count,
        saturating_add(
            sizeof(double) + sizeof(uint8_t),
            // The channel and aggregate vectors are the call's scalar type.
            saturating_multiply(input.scalar_bytes, size_t{2})));
    const size_t finaliser_member_bytes = saturating_multiply(
        input.member_count,
        // Axis-only SerialEnsembleMember still contains an empty std::vector
        // descriptor. Three machine words conservatively model its common
        // release layout without coupling this internal ABI to that type.
        sizeof(size_t) * size_t{3} +
            sizeof(int) * size_t{3} + sizeof(uint8_t));
    const size_t logical_csr_bytes = saturating_add(
        saturating_multiply(
            saturating_add(input.logical_count, size_t{1}), sizeof(int)),
        saturating_add(
            saturating_multiply(input.logical_edge_count, sizeof(int)),
            saturating_multiply(input.logical_count, sizeof(uint8_t))));
    const size_t finaliser_bytes = saturating_multiply(
        input.worker_count,
        saturating_add(
            saturating_add(finaliser_bit_bytes, finaliser_member_bytes),
            logical_csr_bytes));
    decision.estimated_call_bytes = saturating_add(
        saturating_add(
            saturating_add(
                saturating_add(
                    saturating_add(dense_bytes, compact_retirement_bytes),
                    compact_capacity_bytes),
                saturating_add(
                    syndrome_bytes,
                    saturating_multiply(input.max_chunk_shots,
                                        input.extra_bytes_per_shot))),
            saturating_add(order_bytes, worker_bytes)),
        saturating_add(
            chunk_aggregate_bytes,
            saturating_add(tile_metric_bytes, finaliser_bytes)));
    // A call sized from a known memory allowance is capped at its whole share
    // (HorizontalAutoPolicyInput::call_byte_cap); every other call at 256 MiB.
    if (decision.estimated_call_bytes >
        std::max(kMaximumAutomaticCallBytes, input.call_byte_cap)) {
        decision.fallback_reason =
            input.call_byte_cap > kMaximumAutomaticCallBytes
                ? "the projected automatic SIMD allocation exceeds the call's "
                  "memory share"
                : "the projected automatic SIMD allocation exceeds 256 MiB";
        return decision;
    }

    // The deep-iteration band, the last gate: it can only turn an
    // otherwise-adopted call into a decline, so every other decline keeps its
    // reason. See kAutoIterationWorkerBudget, which also says why a refilling
    // schedule does not read it.
    if (!input.lane_refill &&
        (saturating_multiply(input.max_iterations, input.worker_count) >
             kAutoIterationWorkerBudget ||
         (input.worker_count > 1 &&
          input.max_iterations > kAutoMultiWorkerIterationLimit))) {
        decision.fallback_reason =
            "the iteration and worker budget exceeds the measured adoption "
            "band";
        return decision;
    }

    decision.adopt = true;
    return decision;
}
