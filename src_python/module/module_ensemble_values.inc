// module/module_ensemble_values.inc
//
// This file binds the serial ensemble value types (SerialEnsembleMember,
// SerialScheduleFingerprint, SerialEnsembleCounters), the SERIAL_ENSEMBLE_*
// constants, and the module-level sizing, executor-policy and layered-member
// functions.
//
// It is included in the module initialisation function of ldpc_bindings.cpp,
// where `m` is the module. It is not a self-contained header.

    nb::class_<ldpc::SerialEnsembleMember>(
        m, "SerialEnsembleMember",
        kSerialEnsembleMemberDoc)
        .def(nb::init<ldpc::SerialEnsembleAxis, std::vector<int>>(),
             "axis"_a, "order"_a, kSerialEnsembleMemberDoc)
        .def_ro("axis", &ldpc::SerialEnsembleMember::axis,
                "Immutable horizontal-check or vertical-bit axis.")
        .def_ro("order", &ldpc::SerialEnsembleMember::order,
                "Immutable exact iteration permutation.");

    nb::class_<ldpc::SerialScheduleFingerprint>(
        m, "SerialScheduleFingerprint",
        kSerialScheduleFingerprintDoc)
        .def(nb::init<>(), kSerialScheduleFingerprintDoc)
        .def_ro("low", &ldpc::SerialScheduleFingerprint::low,
                "Low unsigned 64-bit fingerprint word.")
        .def_ro("high", &ldpc::SerialScheduleFingerprint::high,
                "High unsigned 64-bit fingerprint word.");

    nb::class_<ldpc::SerialEnsembleCounters>(
        m, "SerialEnsembleCounters",
        kSerialEnsembleCountersDoc)
        .def(nb::init<>(), kSerialEnsembleCountersDoc)
        .def_ro("adopted_shots",
                &ldpc::SerialEnsembleCounters::adopted_shots,
                "Nonzero shots adopted by SIMD.")
        .def_ro("dense_tiles",
                &ldpc::SerialEnsembleCounters::dense_tiles,
                "Executed SIMD tiles, including a partial tail tile.")
        .def_ro("tile_iterations",
                &ldpc::SerialEnsembleCounters::tile_iterations,
                "Member-iteration tile steps. This depends on the partition "
                "and is opt-in telemetry only under AsyncMemberCohort. See "
                "active_lane_iterations.")
        .def_ro("active_lane_iterations",
                &ldpc::SerialEnsembleCounters::active_lane_iterations,
                "Executed BP rounds across active lanes. With concurrent members "
                "the count can change between identical calls.")
        .def_ro("refill_events",
                &ldpc::SerialEnsembleCounters::refill_events,
                "Count of (shot, member) pairs re-seeded into a lane mid-pass "
                "at a complete-round boundary.")
        .def_ro("zero_syndrome_fastpath_shots",
                &ldpc::SerialEnsembleCounters::
                    zero_syndrome_fastpath_shots,
                "Shots returned by the zero-syndrome fast path.")
        .def_ro("zero_classification_shot_scans",
                &ldpc::SerialEnsembleCounters::
                    zero_classification_shot_scans,
                "One zero-syndrome check per shot on ensemble routes. The "
                "one-member direct bypass reports zero. Requires collect_statistics.")
        .def_ro("scalar_fallback_shots",
                &ldpc::SerialEnsembleCounters::scalar_fallback_shots,
                "Shots executed by scalar multi-member decoding.")
        .def_ro("bp_success_shots",
                &ldpc::SerialEnsembleCounters::bp_success_shots,
                "Shots with at least one proven BP candidate.")
        .def_ro("all_members_failed_shots",
                &ldpc::SerialEnsembleCounters::
                    all_members_failed_shots,
                "Shots with no proven BP candidate.")
        .def_ro(
            "physical_output_rows_materialised",
            &ldpc::SerialEnsembleCounters::
                physical_output_rows_materialised,
            "Statistics-only count of full-N correction rows written by a "
            "native multi-member ensemble call. Logical-only calls report "
            "zero. Composed physical pipelines count BP-success rows. A "
            "one-member ensemble does not count them.")
        .def_ro("total_member_rounds",
                &ldpc::SerialEnsembleCounters::total_member_rounds,
                "Executed member BP rounds over the finalised shots.")
        .def_ro("post_cutoff_member_rounds",
                &ldpc::SerialEnsembleCounters::
                    post_cutoff_member_rounds,
                "Member BP rounds executed past the canonical cutoff.")
        .def_ro("serial_step_early_stops",
                &ldpc::SerialEnsembleCounters::serial_step_early_stops,
                "Members that stop before the last wave of a round under "
                "convergence_check=EveryLayer. Requires collect_statistics.")
        // Integer quantisation counters are zero on floating-point stores.
        .def_ro("quantised_prior_saturations",
                &ldpc::SerialEnsembleCounters::quantised_prior_saturations,
                "Channel priors clipped to the integer magnitude limit at construction. "
                "Requires collect_statistics.")
        .def_ro("saturated_history_codes",
                &ldpc::SerialEnsembleCounters::saturated_history_codes,
                "Int8 round-minimum codes at the magnitude limit on the first two repair inputs. "
                "Requires collect_statistics.")
        .def_ro("saturated_member_posteriors",
                &ldpc::SerialEnsembleCounters::saturated_member_posteriors,
                "Integer posteriors at the magnitude limit across shots, members and bits. "
                "Requires collect_statistics.")
        .def_ro("prior_rank_groups",
                &ldpc::SerialEnsembleCounters::prior_rank_groups,
                "Groups of identical columns with distinct floating-point priors. "
                "Requires collect_statistics.")
        .def_ro("prior_rank_collisions",
                &ldpc::SerialEnsembleCounters::prior_rank_collisions,
                "Adjacent distinct priors in each group that round to the same code. "
                "Requires collect_statistics.")
        .def_ro("prior_rank_groups_adjusted",
                &ldpc::SerialEnsembleCounters::prior_rank_groups_adjusted,
                "Groups with at least one code adjusted to preserve prior order. "
                "Requires collect_statistics.")
        .def_ro("prior_rank_bits_adjusted",
                &ldpc::SerialEnsembleCounters::prior_rank_bits_adjusted,
                "Bits whose codes change to preserve prior order. "
                "Requires collect_statistics.")
        .def_ro("executed_chunks",
                &ldpc::SerialEnsembleCounters::executed_chunks,
                "Chunks processed by the cross-shot backend in the last batch.")
        .def_ro("packed_syndrome_chunks",
                &ldpc::SerialEnsembleCounters::packed_syndrome_chunks,
                "Chunks whose syndromes were read from the caller's bit-packed rows.")
        .def_ro("executed_chunk_shots",
                &ldpc::SerialEnsembleCounters::executed_chunk_shots,
                "Number of shots in each executed chunk, in execution order. "
                "The final chunk can be smaller than the capacity.")
        .def_ro("effective_workers",
                &ldpc::SerialEnsembleCounters::effective_workers,
                "Maximum worker count across chunks, or the member team size "
                "for a single shot. Requires collect_statistics.")
        .def_ro("effective_workers_min",
                &ldpc::SerialEnsembleCounters::effective_workers_min,
                "Smallest worker count across the chunks in the last batch.")
        .def_ro("selected_backend",
                &ldpc::SerialEnsembleCounters::selected_backend,
                "Widest backend used in the last call, including SIMD within a shot.")
        .def_ro("selected_vector_width",
                &ldpc::SerialEnsembleCounters::
                    selected_vector_width,
                "Selected native lane width. Scalar execution reports 1. "
                "Vector widths depend on the backend and message precision.")
        .def_ro("selected_execution_policy",
                &ldpc::SerialEnsembleCounters::
                    selected_execution_policy,
                "Executor used in the last call, available even with statistics disabled.")
        .def_ro("auto_fallback_reason",
                &ldpc::SerialEnsembleCounters::
                    auto_fallback_reason,
                "Reason the requested SIMD route or executor falls back. Empty with statistics disabled.")
        .def_ro("node_lane_decline_reason",
                &ldpc::SerialEnsembleCounters::
                    node_lane_decline_reason,
                "Reason SIMD across check rows was unavailable. Empty on adoption or with statistics disabled.")
        .def_ro("vertical_wave_decline_reason",
                &ldpc::SerialEnsembleCounters::
                    vertical_wave_decline_reason,
                "Reason the vertical members of an int16 ensemble ran one column at a time. Empty on adoption, "
                "for other members and with statistics disabled.")
        .def_ro("member_split_width",
                &ldpc::SerialEnsembleCounters::member_split_width,
                "Threads used for each member's rounds in the last call. This "
                "is T' >= 2 when the batch-one member team split each member's "
                "commuting waves across T' threads (effective_workers is then "
                "ensemble_size x T'), 1 when the team used one thread per "
                "member, and 0 when no member team ran. When a split offered "
                "under an explicit num_threads >= 2 x ensemble_size is "
                "declined, the reason is recorded in auto_fallback_reason if "
                "it is otherwise empty. This is reported without "
                "collect_statistics.")
        .def_prop_ro("path_capacity",
                     [](const ldpc::SerialEnsembleCounters& counters) {
                         return ldpc_py::path_capacity_readback::path_capacity_dict(counters.path_capacity);
                     },
                     "Path capacity record for the last call. It holds paths "
                     "(members per shot), requested (threads requested at "
                     "once), available (threads running a shot's members at "
                     "once, namely the member team width, a cohort's worker "
                     "streams if fewer than the members, or 1 when members "
                     "run serially), rounds and unit. It is reported without "
                     "collect_statistics.")
        .def_ro("node_lane_lanes_issued",
                &ldpc::SerialEnsembleCounters::node_lane_lanes_issued,
                "Node-lane lanes issued per round, summed over members, in "
                "the last call (determined by the prepared layouts). This is "
                "0 when the node lane did not run or collect_statistics is "
                "disabled.")
        .def_ro("node_lane_lanes_live",
                &ldpc::SerialEnsembleCounters::node_lane_lanes_live,
                "Issued node-lane lanes that carried a live edge.")
        .def_ro("node_lane_lanes_padding",
                &ldpc::SerialEnsembleCounters::node_lane_lanes_padding,
                "Issued node-lane padding lanes in sub-width tail tiles.")
        .def_ro("node_lane_lanes_degree_tail",
                &ldpc::SerialEnsembleCounters::node_lane_lanes_degree_tail,
                "Issued node-lane lanes for real rows that ran out of edges "
                "before their tile's widest row.")
        .def_ro("node_lane_calibration_lane_ns",
                &ldpc::SerialEnsembleCounters::node_lane_calibration_lane_ns,
                "Nanoseconds measured at construction for a fixed number of "
                "node-lane rounds on one member. This is reported regardless "
                "of which route was chosen, so the timing difference can be "
                "inspected. It is 0 when statistics are disabled or when no "
                "calibration ran (for a different precision, a shape rejected "
                "by the layout, or node_lane_mode=Off).")
        .def_ro("node_lane_calibration_iteration_ns",
                &ldpc::SerialEnsembleCounters::node_lane_calibration_iteration_ns,
                "Construction-time nanoseconds for the per-member iteration "
                "compared with the node lane. The store selects the faster "
                "route. Both routes are bit-identical, so this can change the "
                "reported backend and never changes a decoded bit under the "
                "complete-round cutoff.")
        .def_ro("node_lane_calibrations",
                &ldpc::SerialEnsembleCounters::node_lane_calibrations,
                "Number of calibrations comparing the two int8 within-shot "
                "routes on the decoders used by this call. A single-shot call "
                "runs on the store itself and reports 1 from construction. A "
                "batch call runs on worker clones that inherit that timing, "
                "so it reports 0 for any team size. Any other value on a "
                "batch means workers calibrated separately and could choose "
                "different routes. The store's count is reported without "
                "collect_statistics, while the sum across workers requires "
                "collect_statistics.")
        .def_ro("vertical_wave_lanes_issued",
                &ldpc::SerialEnsembleCounters::vertical_wave_lanes_issued,
                "Vertical-wave lanes issued per round in the last call, "
                "summed over members that used the vertical wave (determined "
                "by the prepared layouts). Each lane is one bit column of a "
                "commuting wave. This is 0 when no vertical wave ran or "
                "collect_statistics is disabled.")
        .def_ro("vertical_wave_lanes_live",
                &ldpc::SerialEnsembleCounters::vertical_wave_lanes_live,
                "Issued vertical-wave lanes that carried a live edge.")
        .def_ro("vertical_wave_lanes_padding",
                &ldpc::SerialEnsembleCounters::vertical_wave_lanes_padding,
                "Issued vertical-wave padding lanes in sub-width tail tiles.")
        .def_ro("vertical_wave_lanes_degree_tail",
                &ldpc::SerialEnsembleCounters::
                    vertical_wave_lanes_degree_tail,
                "Issued vertical-wave lanes for real columns that ran out of "
                "edges before their tile's deepest column.");

    // These constants expose the ensemble chunking and adoption policy to
    // tests.
    m.attr("SERIAL_ENSEMBLE_FORCE_ACTIVE_LANE_FLOOR") =
        ldpc::ensemble_simd::kForcedActiveLaneFloor;
    m.attr("SERIAL_ENSEMBLE_MAX_CHUNK_BYTES") =
        ldpc::ensemble_simd::kMaximumForcedChunkBytes;
    m.attr("SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES") =
        ldpc::ensemble_simd::kThroughputChunkBytes;
    m.attr("SERIAL_ENSEMBLE_FORCE_CHUNK_BYTE_CEILING") =
        ldpc::ensemble_simd::kForcedChunkByteCeiling;
    m.attr("SERIAL_ENSEMBLE_SPAN_TARGET_TILES") =
        ldpc::ensemble_simd::kHorizontalSpanTargetTiles;
    m.attr("SERIAL_ENSEMBLE_MAX_ASYNC_COHORT_BYTES") =
        ldpc::ensemble_simd::kMaximumAsyncCohortBytes;
    m.def(
        "serial_ensemble_async_cohort_byte_ceiling",
        []() {
            return ldpc::ensemble_simd::
                horizontal_async_cohort_byte_ceiling();
        },
        R"doc(Return the cache budget for the extra state of an asynchronous cohort.

Returns
-------
int
    The smaller of ``SERIAL_ENSEMBLE_MAX_ASYNC_COHORT_BYTES`` and the
    reported last-level cache size in bytes. When the cache size is
    unknown, the constant sets the budget.

Notes
-----
Compare this budget with ``serial_ensemble_async_cohort_extra_bytes``.
It covers the shared cutoff table, control objects and any streams beyond
the worker count. The cross-shot policy accounts for worker state separately.
)doc");
    m.def(
        "serial_ensemble_async_cohort_extra_bytes",
        [](size_t member_count,
           size_t bit_count,
           size_t check_count,
           size_t edge_count,
           size_t stream_count,
           size_t thread_count,
           size_t shot_count,
           size_t chunk_shots,
           size_t correction_limit,
           size_t vector_width,
           bool vertical_members,
           size_t max_column_degree,
           size_t scalar_bytes) {
            ldpc::ensemble_simd::HorizontalAsyncCohortShape shape;
            shape.bit_count = bit_count;
            shape.check_count = check_count;
            shape.edge_count = edge_count;
            shape.member_count = member_count;
            shape.correction_limit = correction_limit;
            shape.vector_width = vector_width;
            shape.stream_count = stream_count;
            shape.thread_count = thread_count;
            shape.shot_count = shot_count;
            shape.chunk_shots = chunk_shots == 0 ? shot_count : chunk_shots;
            shape.vertical_members = vertical_members;
            shape.max_column_degree = max_column_degree;
            shape.scalar_bytes = scalar_bytes;
            return ldpc::ensemble_simd::
                horizontal_async_cohort_extra_bytes(shape);
        },
        nb::kw_only(),
        "ensemble_size"_a,
        "bit_count"_a,
        "check_count"_a,
        "edge_count"_a,
        "stream_count"_a,
        "thread_count"_a,
        "shot_count"_a,
        "chunk_shots"_a = static_cast<size_t>(0),
        "correction_limit"_a = static_cast<size_t>(1),
        "vector_width"_a =
            ldpc::ensemble_simd::kHorizontalVectorWidthAvx2,
        "vertical_members"_a = false,
        "max_column_degree"_a = static_cast<size_t>(0),
        "scalar_bytes"_a = sizeof(float),
        R"doc(Estimate the extra memory an asynchronous member cohort needs.

Parameters
----------
ensemble_size : int
    Number of BP members.
bit_count, check_count, edge_count : int
    Numbers of columns, rows and edges in the parity-check matrix.
stream_count, thread_count : int
    Worker streams and available worker threads.
shot_count : int
    Number of shots in the batch.
chunk_shots : int, default=0
    Shots in one chunk. Zero uses the batch size.
correction_limit : int, default=1
    Number of proofs needed to close a shot.
vector_width : int, default=8
    SIMD lanes per tile.
vertical_members : bool, default=False
    Include storage for vertical iterations.
max_column_degree : int, default=0
    Maximum column weight for a vertical iteration.
scalar_bytes : int, default=4
    Bytes per lane value, 4 for float32 or 8 for float64.

Returns
-------
int
    Upper bound in bytes for the per-shot cutoff table, control objects
    and any streams beyond the worker count. The decoder uses at most
    one stream per worker. Compare with
    ``serial_ensemble_async_cohort_byte_ceiling()``.
)doc");
    m.attr("SERIAL_ENSEMBLE_ASYNC_COHORT_MIXED_SET_REASON") =
        ldpc::ensemble_simd::kAsyncCohortMixedSetReason;
    m.attr("SERIAL_ENSEMBLE_ASYNC_COHORT_ROUTE_REASON") =
        ldpc::ensemble_simd::kAsyncCohortRouteReason;
    m.def(
        "serial_ensemble_chunk_capacity",
        [](size_t thread_count,
           size_t member_count,
           size_t bit_count,
           size_t check_count,
           size_t correction_limit,
           size_t span_target_tiles,
           size_t scalar_bytes,
           ldpc::SerialEnsembleChunkByteBudget chunk_byte_budget,
           size_t extra_bytes_per_shot) {
            return ldpc::ensemble_simd::horizontal_chunk_capacity(
                thread_count, member_count, bit_count, check_count,
                correction_limit, span_target_tiles,
                ldpc::ensemble_simd::HorizontalChunkFloorPolicy::WorkerFloor,
                scalar_bytes,
                chunk_byte_budget ==
                        ldpc::SerialEnsembleChunkByteBudget::Throughput
                    ? ldpc::ensemble_simd::kThroughputChunkBytes
                    : ldpc::ensemble_simd::kMaximumForcedChunkBytes,
                extra_bytes_per_shot);
        },
        "thread_count"_a,
        "ensemble_size"_a,
        "bit_count"_a,
        "check_count"_a,
        "correction_limit"_a,
        "span_target_tiles"_a =
            ldpc::ensemble_simd::kHorizontalSpanTargetTiles,
        "scalar_bytes"_a = sizeof(float),
        "chunk_byte_budget"_a =
            ldpc::SerialEnsembleChunkByteBudget::Throughput,
        "extra_bytes_per_shot"_a = static_cast<size_t>(0),
        R"doc(Return the base shots per chunk for a serial-ensemble batch decode.

Batch decoding calls this function, including under ``simd_mode=Auto``. It
counts the posterior rows of all members and returns ``c0``, a lower bound
on the shots in an executed chunk. With statistics disabled, a call stores
and counts only the posterior rows needed for its failed-shot hand-off.
Under ``chunk_byte_budget=Throughput``, a batch larger than ``c0`` also
grows the chunk using available memory. ``counters['executed_chunks']`` and
``counters['executed_chunk_shots']`` report the chunks that ran.

``span_target_tiles`` defaults to the target used by ``Force``. ``Auto``
halves it, down to 1, when the default target would exceed the call's chunk
byte budget or leave fewer than one complete SIMD tile per worker. Pass the
target that ran to reproduce the chunking of an adopted ``Auto`` call.

If ``SERIAL_ENSEMBLE_MAX_CHUNK_BYTES`` would leave fewer than one complete
SIMD tile per worker, the chunk grows to the span target, capped at
``SERIAL_ENSEMBLE_FORCE_CHUNK_BYTE_CEILING``, as under ``Force``. Otherwise
the chunk stays within the budget selected by ``chunk_byte_budget``. An
adopted ``Auto`` call never hits this floor because ``Auto`` declines such
shapes, so this function applies to both modes.

``scalar_bytes`` is the byte size of one exported posterior value (four for
f32, eight for f64, two for the int16 message store). ``chunk_byte_budget``
selects the budget used for the calculation, either
``SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES`` for ``Throughput`` (the default)
or ``SERIAL_ENSEMBLE_MAX_CHUNK_BYTES`` for ``Default``.

``extra_bytes_per_shot`` adds per-shot bytes beyond the bare ensemble.
Configurations that build the SECS row (``failure_aggregate='both'``, the
default, above two members with a further-row repair, or ``'combined'``)
add ``4 * bit_count`` for the SECS sums. Pass 0 for the bare ensemble.
)doc");
    m.def(
        "serial_ensemble_worker_state_bytes",
        [](size_t member_count,
           size_t bit_count,
           size_t check_count,
           size_t edge_count,
           size_t correction_limit,
           size_t vector_width,
           size_t span_capacity,
           size_t scalar_bytes) {
            ldpc::ensemble_simd::HorizontalWorkerStateShape shape;
            shape.bit_count = bit_count;
            shape.check_count = check_count;
            shape.edge_count = edge_count;
            shape.member_count = member_count;
            shape.correction_limit = correction_limit;
            shape.vector_width = vector_width;
            shape.span_capacity = span_capacity;
            shape.scalar_bytes = scalar_bytes;
            return ldpc::ensemble_simd::
                horizontal_worker_state_bytes(shape);
        },
        nb::kw_only(),
        "ensemble_size"_a,
        "bit_count"_a,
        "check_count"_a,
        "edge_count"_a,
        "correction_limit"_a = static_cast<size_t>(1),
        "vector_width"_a =
            ldpc::ensemble_simd::kHorizontalVectorWidthAvx2,
        "span_capacity"_a = static_cast<size_t>(0),
        "scalar_bytes"_a = sizeof(float),
        R"doc(Return the resident memory in bytes for one cross-shot worker.

The asynchronous member cohort calls this function with ``ensemble_size=1``
to check whether it can run. The return value is the memory that stays
allocated for one worker. It includes:

- per member, the posterior ``S*W*bits`` and messages ``S*W*edges``
- the worker record
- once per worker, two syndrome lane-mask arrays of ``4*checks`` each,
  per-bit hard-decision masks of ``2*bits``, and the span cutoff record
  ``span_capacity * (4*correction_limit + 9)``
- per heap block, an upper bound on the allocator reservation equal to the
  request plus block overhead, rounded up to a page

``S`` is ``scalar_bytes`` (4 for float32, 8 for float64) and also selects
the worker record size. The default is 4 (float32).

The worker-scoped arrays are counted once because all member states share
the lane-to-shot binding. Leave ``span_capacity`` at 0 to omit the cutoff
record, or pass a worker's span to include it.
)doc");
    m.def(
        "serial_ensemble_chunk_per_shot_bytes",
        [](size_t member_count,
           size_t bit_count,
           size_t check_count,
           size_t correction_limit,
           size_t scalar_bytes) {
            return ldpc::ensemble_simd::
                horizontal_chunk_per_shot_bytes(
                    member_count, bit_count, check_count,
                    correction_limit, scalar_bytes);
        },
        "ensemble_size"_a,
        "bit_count"_a,
        "check_count"_a,
        "correction_limit"_a,
        "scalar_bytes"_a = sizeof(float),
        "Return the projected per-shot chunk bytes of the bare ensemble for "
        "the chunk-capacity budget, counting posteriors for all members (see "
        "``serial_ensemble_chunk_capacity``). ``scalar_bytes`` is the byte "
        "size of an exported posterior element (4 for float32, 8 for "
        "float64). Decoding with a SECS row adds ``4 * bit_count`` bytes for "
        "the SECS sums, passed to ``serial_ensemble_chunk_capacity`` as "
        "``extra_bytes_per_shot``.");
    m.def(
        "serial_ensemble_resolved_levers",
        []() {
            const auto levers =
                ldpc::ensemble_simd::horizontal_runtime_levers();
            nb::typed<nb::dict, nb::str, nb::any> resolved;
            // Use the SerialEnsembleBackend enum reported in counters so
            // other checks and counter checks use the same values.
            resolved["selected_backend"] =
                ldpc::serial_ensemble_selected_backend();
            resolved["selected_vector_width"] =
                levers.selected_vector_width;
            resolved["avx2_compiled"] = levers.capabilities.avx2_compiled;
            resolved["avx2_runtime"] = levers.capabilities.avx2_runtime;
            resolved["avx512_compiled"] =
                levers.capabilities.avx512_compiled;
            resolved["avx512_runtime"] = levers.capabilities.avx512_runtime;
            return resolved;
        },
        R"doc(Return the process defaults for horizontal float32 ensemble batches.

Returns
-------
dict
    ``selected_backend`` and ``selected_vector_width`` for planning,
    plus compile-time and runtime availability flags for AVX2 and AVX-512.

Notes
-----
Set ``LDPC_SIMD_BACKEND`` before importing ``ldpc`` to cap the process.
Each call selects an eligible kernel for its shape. Inspect
``counters['selected_backend']`` and ``counters['selected_vector_width']``
for the backend and width that ran.
)doc");
    m.def(
        "vertical_cross_shot_int16_available",
        []() {
            return ldpc::ensemble_simd::vertical_cross_shot_i16_available();
        },
        R"doc(Return True if this process can decode several int16 shots at once vertically.

A multi-shot batch on an all-vertical Int16 member set places one shot per
lane, sixteen per AVX2 register or thirty-two per AVX-512BW register.
Without this kernel, shots run one by one. Both widths and the shot-by-shot
loop return the same bytes, so this affects speed only. This function
reports capability. Check ``counters['executed_chunks']``,
``counters['selected_backend']`` and ``counters['selected_vector_width']``
for what ran.
)doc");
    m.def(
        "generate_layered_members",
        [](nb::object pcm,
           int member_count,
           uint64_t seed,
           ldpc::SerialEnsembleAxis axis,
           ldpc::SerialEnsembleColouring colouring, nb::object layers) {
            const ldpc::PCM matrix = ldpc_py::pcm_from_arraylike(pcm);
            ldpc::SerialEnsembleColouringSpec spec;
            spec.strategy = colouring;
            std::vector<std::vector<int>> layers_vec;
            const std::vector<std::vector<int>>* layers_ptr =
                ldpc_py::layers_ptr_from_object(layers, layers_vec);
            int layer_count = 0;
            auto members =
                ldpc::SerialScheduleEnsemble<float>::generate_layered_members(
                    matrix, member_count, seed, axis, spec,
                    &layer_count, layers_ptr);
            return std::make_pair(std::move(members), layer_count);
        },
        "pcm"_a,
        nb::kw_only(),
        "ensemble_size"_a,
        "seed"_a = static_cast<uint64_t>(0),
        "axis"_a = ldpc::SerialEnsembleAxis::HorizontalChecks,
        "colouring"_a = ldpc::SerialEnsembleColouring::Auto,
        "layers"_a = nb::none(),
        R"doc(Generate serial BP members by permuting layers.

Parameters
----------
pcm : PCM or array_like, shape (checks, columns)
    Binary parity-check matrix.
ensemble_size : int
    Number of members. With L layers, at most L! orders exist.
seed : int, default=0
    Seed for permutations after the first member.
axis : SerialEnsembleAxis, default=HorizontalChecks
    Group check rows or, with ``VerticalBits``, bit columns.
colouring : SerialEnsembleColouring, default=Auto
    ``Auto`` uses DSATUR except for a single vertical member, which uses
    ``WeightAscending``.
layers : sequence of sequence of int, optional
    Supply an ordered partition in place of generated layers. Each index
    on the scheduled axis must occur exactly once.

Returns
-------
members : list of SerialEnsembleMember
    Member 0 uses the original layer order. Later members permute the
    layers while preserving the order within each layer.
layer_count : int
    Number L of generated colour classes or supplied groups.

Notes
-----
Two layer orders can have the same dependency trace when the supplied
groups have disjoint support. A group with shared support splits into
dependency waves in its given order. Use ``strict_independence=True``
on ``ldpc.schedules.AxisScheduleSpec`` to require independent groups.

On the CPU, Vibe uses random members on a matrix.
See ``docs/layers.md`` for layer details and layer counts on the
benchmark circuits.
)doc");
    m.def("_one_worker_a_core", &ldpc::detail::one_worker_a_core, "requested"_a,
          "Cap ``requested`` batch workers at one worker per physical core of this process.");
    m.def(
        "layered_layer_count",
        [](nb::object pcm,
           ldpc::SerialEnsembleAxis axis,
           ldpc::SerialEnsembleColouring colouring, nb::object layers) {
            const ldpc::PCM matrix = ldpc_py::pcm_from_arraylike(pcm);
            ldpc::SerialEnsembleColouringSpec spec;
            spec.strategy = colouring;
            std::vector<std::vector<int>> layers_vec;
            const std::vector<std::vector<int>>* layers_ptr =
                ldpc_py::layers_ptr_from_object(layers, layers_vec);
            return ldpc::SerialScheduleEnsemble<float>::layered_layer_count(
                matrix, axis, spec, layers_ptr);
        },
        "pcm"_a,
        nb::kw_only(),
        "axis"_a = ldpc::SerialEnsembleAxis::HorizontalChecks,
        "colouring"_a = ldpc::SerialEnsembleColouring::Auto,
        "layers"_a = nb::none(),
        R"doc(Count the layers for a cohort of two or more members.

Parameters
----------
pcm : PCM or array_like, shape (checks, columns)
    Binary parity-check matrix.
axis : SerialEnsembleAxis, default=HorizontalChecks
    Group check rows or, with ``VerticalBits``, bit columns.
colouring : SerialEnsembleColouring, default=Auto
    Colouring strategy as in ``generate_layered_members``.
layers : sequence of sequence of int, optional
    Supply a partition to check that each index on the axis occurs once.

Returns
-------
int
    Number L of colour classes or supplied groups. A group can contain
    several dependency waves. L! bounds the number of layer orders.
)doc");
