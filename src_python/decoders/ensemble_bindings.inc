// decoders/ensemble_bindings.inc
//
// Bind the serial schedule ensemble. Defines duplicate scanning, diversity
// warnings, member and option helpers (resolve_ensemble_members,
// make_serial_ensemble_options), shared docstrings and binders, and
// bind_serial_schedule_ensemble.
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

// Warn before the native member limit can reject an oversized cohort.
// The decoder also counts duplicates for its readback. Both scans use
// SerialEnsembleMember::operator==.
static int explicit_duplicate_count(
    const std::vector<ldpc::SerialEnsembleMember>& members) {
    int duplicates = 0;
    for (size_t member = 0; member < members.size(); ++member) {
        for (size_t prior = 0; prior < member; ++prior) {
            if (members[member] == members[prior]) {
                ++duplicates;
                break;
            }
        }
    }
    return duplicates;
}

static bool warn_explicit_duplicates(
    const std::vector<ldpc::SerialEnsembleMember>& members) {
    const int duplicates = explicit_duplicate_count(members);
    if (duplicates == 0) {
        return false;
    }
    const std::string message =
        "explicit serial ensemble contains " +
        std::to_string(duplicates) +
        " duplicate schedule(s), so _effective_distinct_schedules will read "
        "below ensemble_size; inspect _distinct_member_orders";
    if (PyErr_WarnEx(PyExc_UserWarning, message.c_str(), 1) < 0) {
        throw nb::python_error();
    }
    return true;
}

// Distinct orders can have the same trace when disjoint units swap places.
// The decoder computes traces at construction for every member source.
// Warn once per cohort, including those with exact duplicates.
template <typename DecoderT>
static void warn_below_effective_diversity(const DecoderT& decoder,
                                           bool already_warned) {
    if (already_warned) {
        return;
    }
    const int effective = decoder.effective_distinct_schedules();
    const int members = decoder.member_count();
    if (effective >= members) {
        return;
    }
    const std::string message =
        "serial ensemble members trace only " + std::to_string(effective) +
        " distinct schedule(s) for ensemble_size " + std::to_string(members) +
        ": the other paths repeat them";
    if (PyErr_WarnEx(PyExc_UserWarning, message.c_str(), 1) < 0) {
        throw nb::python_error();
    }
}

static std::vector<ldpc::SerialEnsembleAxis> axes_from_object(
    const nb::object& axes) {
    if (axes.is_none()) {
        return {};
    }
    return nb::cast<std::vector<ldpc::SerialEnsembleAxis>>(axes);
}

// Explicit members supply the entire cohort. The Python layer rejects
// generation options with the same message.
static constexpr const char* kExplicitMembersRefusal =
    "explicit members cannot be combined with ensemble_size, axes, seed, schedule, "
    "a layered request, or layers";
template <typename EnsembleT>
static std::vector<ldpc::SerialEnsembleMember> resolve_ensemble_members(
    const ldpc::PCM& pcm,
    const nb::object& members,
    std::optional<int> member_count,
    const nb::object& axes,
    std::optional<uint64_t> seed,
    ldpc::SerialEnsembleMemberFamily member_family,
    ldpc::SerialEnsembleColouring layered_colouring,
    const std::vector<std::vector<int>>* layers,
    bool* duplicates_warned) {
    ldpc::validate_colouring_spec({layered_colouring});
    if ((!members.is_none() || member_family == ldpc::SerialEnsembleMemberFamily::Random || layers != nullptr) &&
        !ldpc::is_default_colouring({layered_colouring}))
        throw_value_error("a colouring strategy requires a generated layered cohort");
    if (!members.is_none()) {
        if (member_count || !axes.is_none() || seed ||
            member_family != ldpc::SerialEnsembleMemberFamily::Random ||
            layers != nullptr) {
            throw_value_error(kExplicitMembersRefusal);
        }
        auto values =
            nb::cast<std::vector<ldpc::SerialEnsembleMember>>(members);
        *duplicates_warned = warn_explicit_duplicates(values);
        return values;
    }
    auto axis_values = axes_from_object(axes);
    if (member_family == ldpc::SerialEnsembleMemberFamily::Random) {
        if (layers != nullptr) {
            throw_value_error(
                "layers= is a layer partition and only the layered family "
                "uses one; pass member_family=Layered beside it");
        }
        return EnsembleT::generate_members(
            pcm, member_count.value_or(1), seed.value_or(0), axis_values);
    }
    if (axis_values.size() > 1) {
        // All members share one colouring. This check covers both Vibe's
        // layered=True and the native member_family=Layered.
        throw_value_error(
            "a layered cohort colours one conflict graph, so it needs a "
            "uniform axis: every member is a permutation of that one "
            "colouring's classes, and a per-member axes list has no single "
            "layer set to permute. Pass one axis, not one per member.");
    }
    ldpc::SerialEnsembleColouringSpec spec;
    spec.strategy = layered_colouring;
    const auto axis = axis_values.empty()
                          ? ldpc::SerialEnsembleAxis::HorizontalChecks
                          : axis_values.front();
    return EnsembleT::generate_layered_members(
        pcm, member_count.value_or(1), seed.value_or(0), axis, spec, nullptr, layers);
}

// Parse the `failure_aggregate` string.
static ldpc::SerialEnsembleFailureAggregate parse_failure_aggregate(
    const std::string& name) {
    using Value = ldpc::SerialEnsembleFailureAggregate;
    for (const Value value : {Value::FirstTwo, Value::Combined, Value::Both})
        if (name == ldpc::ensemble_detail::failure_aggregate_name(value)) return value;
    throw_value_error("failure_aggregate must be 'first_two', 'combined' or 'both'");
}

using ldpc_py::parse_member_cutoff;

template <typename T>
static ldpc::SerialEnsembleOptions<T> make_serial_ensemble_options(
    int max_iterations,
    int correction_limit,
    T min_sum_offset,
    T min_sum_normalization,
    T min_sum_clamp,
    ldpc::SerialEnsembleScoreArithmetic score_arithmetic,
    ldpc::SerialEnsembleSimdMode simd_mode,
    ldpc::SerialEnsembleExecutionPolicy execution_policy,
    ldpc::SerialEnsembleNodeLaneMode node_lane_mode,
    ldpc::SerialEnsembleVerticalWaveMode vertical_wave_mode,
    bool collect_statistics,
    bool require_schedule_diversity,
    ldpc::SerialEnsembleConvergenceCheck convergence_check,
    ldpc::SerialEnsembleChunkByteBudget chunk_byte_budget,
    ldpc::SerialEnsembleMessagePrecision message_precision,
    int message_frac_bits,
    bool sticky_posterior,
    uint64_t seed,
    ldpc::SerialEnsembleMemberFamily member_family,
    ldpc::SerialEnsembleColouring layered_colouring,
    ldpc::SerialEnsembleFailureAggregate failure_aggregate =
        ldpc::SerialEnsembleOptions<T>{}.failure_aggregate) {
    ldpc::SerialEnsembleOptions<T> options;
    options.bp.max_iterations = max_iterations;
    options.bp.check_syndrome = true;
    options.bp.syndrome_check_interval = 1;
    options.bp.check_update = ldpc::BpCheckUpdate::MinSum;
    options.bp.min_sum_offset = min_sum_offset;
    options.bp.min_sum_normalization = min_sum_normalization;
    options.bp.min_sum_clamp = min_sum_clamp;
    options.correction_limit = correction_limit;
    options.failure_aggregate = failure_aggregate;
    options.score_arithmetic = score_arithmetic;
    options.simd_mode = simd_mode;
    options.execution_policy = execution_policy;
    options.node_lane_mode = node_lane_mode;
    options.vertical_wave_mode = vertical_wave_mode;
    options.collect_statistics = collect_statistics;
    options.require_schedule_diversity = require_schedule_diversity;
    options.convergence_check = convergence_check;
    options.chunk_byte_budget = chunk_byte_budget;
    options.message_precision = message_precision;
    options.message_frac_bits = message_frac_bits;
    options.sticky_posterior = sticky_posterior;
    // Record the seed used to generate the supplied orders.
    options.member_seed = seed;
    options.member_family = member_family;
    options.layered_colouring.strategy = layered_colouring;
    return options;
}

// Set the `backend=` cap before the shared validator runs, so construction
// accepts or rejects backends by the same rules as LDPC_SIMD_BACKEND,
// including the int16 store's scalar oracle.
template <typename T>
static void apply_options_backend(ldpc::SerialEnsembleOptions<T>& options,
                                  const std::string& backend) {
    if (!ldpc::runtime::parse_backend_request(backend.c_str(), options.backend_forced,
                                              options.backend_cap)) {
        throw_value_error("backend must be one of: 'auto', 'scalar', 'neon', 'avx2', 'avx512'");
    }
}

// Document options shared by the three native ensemble classes. See
// docs/options.md for selection and repair.
static const char* kDocEnsembleSpellings = R"doc(
``Vibe`` sets the native ``message_precision``, ``message_frac_bits`` and
``member_family`` through ``precision``, ``fractional_bits`` and ``layered``.
)doc";

static const char* kDocEnsembleCohortParams =
    R"doc(members : sequence of SerialEnsembleMember, optional
    Explicit orders. Omit the member generation options when supplying them.
ensemble_size : int, optional
    Number of members to generate, from 1 to 128. This native class defaults
    to 1. Vibe defaults to 2 or one per axis in a list of two or more.
axes : sequence of SerialEnsembleAxis, optional
    Update check rows by default. A layered cohort requires one shared axis.
member_family : SerialEnsembleMemberFamily, default=Random
    Permute individual units or, with ``Layered``, whole layers.
seed : int, optional
    Seed for generated permutations. Defaults to 0.
layers : sequence of sequence of int, optional
    Partition of the scheduled axis for a layered cohort.
layered_colouring : SerialEnsembleColouring, default=Auto
    Colouring strategy for generated layers.
correction_limit : int, default=1
    Number K of converged members needed to stop a shot, from 1 to
    ``ensemble_size``.
max_iterations : int
    Maximum number of BP rounds per member, at least 1.
)doc";

static const char* kDocEnsembleRepairRows =
    R"doc(failure_aggregate : {'first_two', 'combined', 'both'}, default='both'
    When every member fails, ``'first_two'`` uses the mean of the L2-normalised
    rows from members 0 and 1. ``'combined'`` uses the soft ensemble-combining
    (SECS) row over all members. With three or more members, ``'both'``
    solves up to four rows in this order: the first-two row (over the
    round-minimum planes under ``llr_history='round_minimum'``), the SECS
    row, the first-two row over the final posteriors and the mean of every
    member's L2-normalised final posterior. Each distinct row contributes
    one solve, up to three with ``llr_history='final'``. The cheapest valid
    correction by prior cost wins. Ties favour the earlier row.
    With one or two members, all modes run a single
    aggregate solve.
)doc";

static const char* kDocEnsembleExecutionParams =
    R"doc(score_arithmetic : SerialEnsembleScoreArithmetic, default=Integer
    Sum prior costs with ``Integer`` exactly in fixed point. ``Double`` adds
    the costs in ascending bit order.
convergence_check : SerialEnsembleConvergenceCheck, default=RoundBoundary
    Test the syndrome after each round. ``EveryLayer`` tests after each
    dependency wave and can change the selected correction.
execution_policy : SerialEnsembleExecutionPolicy, default=ShotParallel
    ``ShotParallel`` distributes shots. ``PathParallelLatency`` runs the
    members of one shot together. ``AsyncMemberCohort`` streams members
    across shots. Both member policies can run a small batch one shot
    at a time on the member team with automatic thread selection.
    ``counters['selected_execution_policy']`` reports the policy that ran.
simd_mode, node_lane_mode, vertical_wave_mode : enum, default=Auto
    Select SIMD across shots, check rows or bit columns respectively.
    ``simd_mode=Off`` disables SIMD across shots.
chunk_byte_budget : SerialEnsembleChunkByteBudget, default=Throughput
    Limit the memory used by a cross-shot chunk.
collect_statistics : bool, default=False
    Record detailed work counters.
require_schedule_diversity : bool, default=False
    Require every member to have a distinct dependency trace.
message_precision : SerialEnsembleMessagePrecision, default=Float
    Message storage format.
message_frac_bits : int, optional
    Number of fractional bits in integer messages. Defaults depend on the format.
sticky_posterior : bool, default=True
    Enable posterior freezing on the int8 store.
member_cutoff : {'complete_round', 'arrival'}, default='complete_round'
    ``'complete_round'`` admits all proofs up to the first round with K
    proofs. ``'arrival'`` admits the first K in execution order. Concurrent
    members can finish in a different order on repeated calls. Serial
    executors use round then member ID.
)doc";

static const char* kDocEnsembleBackendParam =
    R"doc(backend : {'auto', 'scalar', 'avx2', 'avx512', 'neon'}, default='auto'
    Cap this decoder's instruction set, like ``LDPC_SIMD_BACKEND``.
)doc";

static const char* kDocEnsembleSelectionNotes = R"doc(
Notes
-----
If fewer than K members converge within the budget, every proof qualifies.
The candidate with the lowest original-channel prior cost wins. Exact ties
favour the lowest member ID. A single floating-point member with
``simd_mode=Off`` or ``Auto`` delegates to the corresponding direct decoder.
See docs/options.md for selection and repair.
)doc";

template <typename T>
static std::string serial_ensemble_doc() {
    return built_by_doc<T>("Vibe",
                           "Run serial min-sum BP members and select a correction by prior cost.",
                           kDocEnsembleSpellings, "repair=None")
        + R"doc(
When every member fails, the decoder returns member 0's hard decision
and reports ``converged=False``. The soft aggregate remains available as
``last_aggregate_llrs``.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_probs, channel_llrs : sequence of float, shape (bit_count,), optional
    Supply exactly one prior vector.
failure_aggregate : {'first_two', 'combined', 'both'}, default='both'
    Report the first-two aggregate on failure. With three or more members,
    ``'combined'`` reports the SECS aggregate over all members.
)doc"
        + kDocEnsembleCohortParams
        + kDocNativeMinSum
        + kDocEnsembleExecutionParams
        + kDocLogicalObservablesParam
        + kDocEnsembleBackendParam
        + kDocEnsembleSelectionNotes;
}

static const char* kSerialEnsembleDecodeDoc = R"doc(
Decode one syndrome.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS R"doc(
Raises
------
ValueError
    If array conversion finds a non-integer/non-boolean dtype, or the row
    does not have ``check_count`` binary entries.
TypeError
    If ``syndrome`` cannot be converted to a supported one-dimensional input.
RuntimeError
    If a decoder invariant fails.

Notes
-----
When every member fails, the row does not satisfy the syndrome. Set
``repair='lsd'`` or ``repair='osd'`` to repair it.
)doc";

static const char* kSerialEnsembleDecodeCorrectionDoc = R"doc(
Decode one syndrome and return the physical correction.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS R"doc(
Returns
-------
numpy.ndarray of uint8
    The correction, of length ``bit_count``, whether or not
    ``logical_observables`` were given. Read the selected member, its axis
    and the candidate count from ``last_selected_member``,
    ``last_selected_axis`` and ``last_candidate_count``.

Raises
------
ValueError
    If array conversion finds a non-integer/non-boolean dtype, or the row
    does not have ``check_count`` binary entries.
TypeError
    If ``syndrome`` cannot be converted to a supported one-dimensional input.
RuntimeError
    If a decoder invariant fails.
)doc";

#define LDPC_DOC_ENSEMBLE_BATCH_DETAILS \
    "details : BatchDetails\n" \
    "    Returned only with ``details=True``. ``converged`` is True for each solved\n" \
    "    shot, ``iterations`` holds its BP iterations, and ``selected_member`` gives\n" \
    "    the chosen member or -1 if every member failed.\n"
#define LDPC_DOC_ENSEMBLE_BATCH_RAISES \
    "Raises\n" \
    "------\n" \
    "ValueError\n" \
    "    If a NumPy input has the wrong rank, width, or data type, or contains a\n" \
    "    non-binary value.\n" \
    "RuntimeError\n" \
    "    If backend execution fails.\n"

static const char* kSerialEnsembleBatchDoc = R"doc(
Decode many syndromes.

Parameters
----------
syndromes : array-like of shape (shots, check_count)
    One syndrome per row.
)doc" LDPC_DOC_ENSEMBLE_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_ENSEMBLE_BATCH_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_UNRESOLVED_ROW "\n" LDPC_DOC_BATCH_BORROWED R"doc(
Single-shot calls publish candidate counts and admitted-member masks through
``last_candidate_count`` and ``last_converged_member_mask``. Batch methods
do not return per-shot arrays for these readbacks.

)doc" LDPC_DOC_ENSEMBLE_BATCH_RAISES;

static const char* kSerialEnsembleBatchCorrectionDoc = R"doc(
Decode many syndromes and return the physical corrections.

Parameters
----------
syndromes : array-like of shape (shots, check_count)
    One binary syndrome per row, as in ``batch_decode``.
)doc" LDPC_DOC_ENSEMBLE_NUM_THREADS LDPC_DOC_DETAILS R"doc(
Returns
-------
outputs : numpy.ndarray of uint8, shape (shots, bit_count)
    The corrections, whether or not ``logical_observables`` were given.
)doc" LDPC_DOC_ENSEMBLE_BATCH_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_UNRESOLVED_ROW "\n" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ENSEMBLE_BATCH_RAISES;

// Bind the configuration and member properties shared by the bare ensemble and
// both repair pipelines. Solver properties are bound between these groups.
template <typename DecoderT>
static void bind_ensemble_shape_properties(nb::class_<DecoderT>& cls) {
    cls
        .def_prop_ro("bit_count", &DecoderT::bit_count,
                     "Number of physical correction bits.")
        .def_prop_ro("check_count", &DecoderT::check_count,
                     "Number of syndrome checks.")
        .def_prop_ro("ensemble_size", &DecoderT::member_count,
                     "Configured number of serial BP members.")
        .def_prop_ro("correction_limit", &DecoderT::correction_limit,
                     "Number K of converged members needed to stop a shot. "
                     "'complete_round' stops after the first round with K "
                     "proofs, and 'arrival' stops at K proofs. The candidate "
                     "with the lowest prior NLL is kept.")
        .def_prop_ro("convergence_check", &DecoderT::convergence_check,
                     "Configured mid-iteration checkpoint policy. "
                     "RoundBoundary is the default.")
        .def_prop_ro(
            "failure_aggregate",
            [](const DecoderT& self) {
                return ldpc::ensemble_detail::failure_aggregate_name(
                    self.failure_aggregate());
            },
            "Failed-shot aggregate mode: 'first_two', 'combined' or 'both'.")
        .def_prop_ro(
            "_score_arithmetic", &DecoderT::score_arithmetic,
            "Arithmetic used to compare candidate prior-NLL scores. "
            "Double sums costs in float64 in bit order, and Integer sums "
            "the same costs in exact fixed point. Ties favour the lowest "
            "member ID.");
}

template <typename T, typename DecoderT>
static void bind_ensemble_schedule_properties(nb::class_<DecoderT>& cls) {
    // Every class bound here exposes these properties, so a pipeline must
    // forward its ensemble's report (null unless it uses an integer store).
    static_assert(requires(const DecoderT& decoder) { decoder.quantization_report(); },
                  "an ensemble pipeline bound through bind_ensemble_schedule_properties "
                  "must forward quantization_report() from its SerialScheduleEnsemble");
    const auto report = [](const DecoderT& decoder) { return decoder.quantization_report(); };
    quantization_readback::bind_quantization_readback<true>(cls, report);
    quantization_readback::bind_precision_readbacks<true>(
        cls, std::is_same_v<T, float> ? "f32" : "f64", report);
    cls
        .def_prop_ro("collect_statistics", &DecoderT::collect_statistics,
                     "Whether detailed ensemble-work telemetry is enabled.")
        .def_prop_ro(
            "_require_schedule_diversity",
            &DecoderT::require_schedule_diversity,
            "Whether construction requires every member to have a distinct "
            "canonical schedule trace. When False, the cohort is kept and "
            "_effective_distinct_schedules gives the distinct count.")
        .def_prop_ro("max_iterations", &DecoderT::max_iterations,
                     kDocPropMaxIterations)
        .def_prop_ro("min_sum_offset", &DecoderT::min_sum_offset,
                     kDocPropMinSumOffset)
        .def_prop_ro("min_sum_normalization",
                     &DecoderT::min_sum_normalization,
                     kDocPropMinSumNormalization)
        .def_prop_ro("min_sum_clamp", &DecoderT::min_sum_clamp,
                     kDocPropMinSumClamp)
        .def_prop_ro("_simd_mode", &DecoderT::simd_mode, kDocPropSimdMode)
        .def_prop_ro("_execution_policy", &DecoderT::execution_policy,
                     kDocPropExecutionPolicy)
        .def_prop_ro("_node_lane_mode", &DecoderT::node_lane_mode,
                     kDocPropNodeLaneMode)
        .def_prop_ro("_vertical_wave_mode", &DecoderT::vertical_wave_mode,
                     kDocPropVerticalWaveMode)
        .def_prop_ro("_chunk_byte_budget", &DecoderT::chunk_byte_budget,
                     kDocPropChunkByteBudget)
        .def_prop_ro("_sticky_posterior", &DecoderT::sticky_posterior,
                     "Whether int8 posterior freezing is on (True by "
                     "default). Only precision 'i8' uses it. Other stores "
                     "report True and cannot switch it off.")
        .def_prop_ro(
            "member_cutoff",
            [](const DecoderT& self) {
                return std::string(ldpc_py::member_cutoff_name(self.arrival_cutoff()));
            },
            "Member cutoff mode, either ``'complete_round'`` or ``'arrival'`` "
            "(the first ``correction_limit`` converged members in execution "
            "order).")
        .def_prop_ro("_int8_member_posteriors",
                     [](const DecoderT& decoder) {
                         return OwnerCall(&decoder).released([&] { return decoder.int8_member_posteriors(); });
                     },
                     "Private: raw posterior codes from the int8 member store "
                     "after the last single-shot decode, stored member-major "
                     "with bit_count codes per member. Empty for other stores.")
        .def_prop_ro("_int8_member_iterations",
                     [](const DecoderT& decoder) {
                         return OwnerCall(&decoder).released([&] { return decoder.int8_member_iterations(); });
                     },
                     "Private: per-member iteration counts of the last "
                     "single-shot decode on the int8 member store.")
        .def_prop_ro("_int8_frac_bits", &DecoderT::int8_frac_bits,
                     "Private: resolved fractional bits for the int8 store, "
                     "after applying the schedule default.")
        .def_prop_ro("_int8_batch_member_posteriors",
                     [](const DecoderT& decoder) {
                         return OwnerCall(&decoder).released([&] { return decoder.int8_batch_member_posteriors(); });
                     },
                     "Private: member-major posterior codes ([member][shot][bit]) "
                     "from the int8 cross-shot route for the last chunk of the "
                     "last batch. Empty if the batch used the per-shot loop.")
        .def_prop_ro("_int8_cross_shot_width", &DecoderT::int8_cross_shot_width,
                     "Private: SIMD lane count of the int8 cross-shot engine "
                     "for this host and backend cap, or 1 if unavailable.")
        .def_prop_ro("_int8_member_rows_vectorized",
                     [](const DecoderT& decoder) {
                         return OwnerCall(&decoder).released([&] { return decoder.int8_member_rows_vectorized(); });
                     },
                     "Private: rows run through the vector block of the int8 "
                     "member kernel on this decoder (0 on the scalar "
                     "iteration). selected_backend names the chosen backend, "
                     "and this confirms that its vector block ran. Counted per "
                     "decoder, with no shared counter.")
        .def_prop_ro("seed", &DecoderT::seed, kDocPropSeed)
        .def_prop_ro("layered", [](const DecoderT& decoder) {
            return decoder.member_family() == ldpc::SerialEnsembleMemberFamily::Layered;
        }, kDocPropLayered)
        .def_prop_ro("_layered_colouring", &DecoderT::layered_colouring,
                     kDocPropLayeredColouring);
}

// Hold the GIL during the swap because member and option readbacks take no
// call lock.
template <typename T, typename DecoderT>
static void bind_ensemble_channel_updates(nb::class_<DecoderT>& cls) {
    static constexpr auto with_gil = [](auto&& exchange) {
        const ldpc_py::GilAcquire gil;
        exchange();
    };
    cls.def("update_channel_probs", [](DecoderT& self, const ChannelArg<T>& given) {
                const std::vector<T> probs = given.vector();
                refuse_unweighable_refine_probs(probs, refine_witnesses(self));
                OwnerCall(&self).released([&] { self.update_channel_probs(probs, with_gil); });
            },
            "channel_probs"_a, kDocUpdateChannelProbs)
        .def("update_llrs", [](DecoderT& self, const LlrArg<T>& given) {
                OwnerCall(&self).released([&] {
                    given.over(bits_of(self)).visit([&](auto llrs) { self.update_llrs(llrs, with_gil); });
                });
            },
            "channel_llrs"_a, kDocUpdateLlrs);
}

template <typename DecoderT>
static void bind_ensemble_member_properties(nb::class_<DecoderT>& cls) {
    cls
        .def_prop_ro("members",
                     [](const DecoderT& decoder) {
                         return decoder.members();
                     },
                     "Exact immutable BP member descriptors in member-ID "
                     "order.")
        .def_prop_ro("_fingerprints",
                     [](const DecoderT& decoder) {
                         return decoder.fingerprints();
                     },
                     "Report-only BP schedule fingerprints in member-ID "
                     "order; empty for the one-member direct bypass.")
        .def_prop_ro("_effective_distinct_schedules",
                     &DecoderT::effective_distinct_schedules,
                     "Count of members that decode differently. "
                     "Orders that differ only by transposing non-conflicting "
                     "neighbours are the same decoder and decode "
                     "bit-identically, so they count once.")
        .def_prop_ro("_distinct_member_orders",
                     &DecoderT::distinct_member_orders,
                     "Count of exact distinct (axis, order) BP descriptors. "
                     "When this exceeds _effective_distinct_schedules, some "
                     "distinct orders decode identically.")
        .def_prop_ro("_explicit_duplicate_count",
                     &DecoderT::explicit_duplicate_count,
                     "Count of duplicate descriptors in an explicit cohort.")
        .def_prop_ro("logical_count",
                     &DecoderT::logical_observable_count,
                     "Configured logical-observable row count.")
        .def_prop_ro("has_logical_observables",
                     &DecoderT::has_logical_observables,
                     "Whether logical observables are configured.");
}

// Return the shared constructor keywords in two groups so a repair pipeline
// can insert its solver keywords between the cohort and min-sum controls and
// the remaining ensemble options.
template <typename T>
static auto ensemble_cohort_args() {
    return std::make_tuple(
        "members"_a = nb::none(),
        "ensemble_size"_a = nb::none(),
        "axes"_a = nb::none(),
        "member_family"_a = ldpc::SerialEnsembleMemberFamily::Random,
        "layered_colouring"_a = ldpc::SerialEnsembleColouring::Auto,
        "seed"_a = nb::none(),
        "correction_limit"_a = 1,
        "max_iterations"_a,
        "min_sum_offset"_a = static_cast<T>(0),
        "min_sum_normalization"_a = static_cast<T>(1),
        "min_sum_clamp"_a = static_cast<T>(0));
}

static auto ensemble_option_args() {
    return std::make_tuple(
        "failure_aggregate"_a = "both",
        "score_arithmetic"_a = ldpc::SerialEnsembleScoreArithmetic::Integer,
        "simd_mode"_a = ldpc::SerialEnsembleSimdMode::Auto,
        "execution_policy"_a = ldpc::SerialEnsembleExecutionPolicy::ShotParallel,
        "node_lane_mode"_a = ldpc::SerialEnsembleNodeLaneMode::Auto,
        "vertical_wave_mode"_a = ldpc::SerialEnsembleVerticalWaveMode::Auto,
        "collect_statistics"_a = false,
        "require_schedule_diversity"_a = false,
        "convergence_check"_a = ldpc::SerialEnsembleConvergenceCheck::RoundBoundary,
        "chunk_byte_budget"_a = ldpc::SerialEnsembleChunkByteBudget::Throughput,
        "message_precision"_a = ldpc::SerialEnsembleMessagePrecision::Float,
        "message_frac_bits"_a = ldpc::kMessageFracBitsFromSchedule,
        "sticky_posterior"_a = true,
        "member_cutoff"_a = "complete_round");
}

// The native single-shot entry publishes the winner and both proofs. It
// sizes its member team from the calling OpenMP task's worker count.
// Restore that setting before returning to Python, even on an exception.
class SingleShotThreads {
public:
    explicit SingleShotThreads(int threads) noexcept {
#ifdef _OPENMP
        if (threads > 0 && omp_get_level() == 0) {
            previous_ = omp_get_max_threads();
            omp_set_num_threads(threads);
        }
#else
        (void)threads;
#endif
    }
    ~SingleShotThreads() {
#ifdef _OPENMP
        if (previous_ > 0) omp_set_num_threads(previous_);
#endif
    }
    SingleShotThreads(const SingleShotThreads&) = delete;
    SingleShotThreads& operator=(const SingleShotThreads&) = delete;

private:
    int previous_ = 0;
};

// Bind batch_decode and batch_decode_correction for an ensemble class.
// `decode_flat(self, input, rows, iters, converged, selected, num_threads,
// logical, packed)` runs the class's FlatBatchAccess call. `converged` and
// `selected` are null unless `details=True`, keeping the plain batch route
// unchanged, and `packed` is null unless `bit_packed=True`.
template <typename DecoderT, typename DecodeFlat>
static void bind_ensemble_batch_pair(nb::class_<DecoderT>& cls, DecodeFlat decode_flat) {
    bind_batch_pair(cls, [decode_flat](DecoderT& self, const nb::object& syndromes, int num_threads, bool logical,
                                       bool details, bool bit_packed) {
        std::vector<int> iterations, selected;
        std::vector<uint8_t> converged;
        auto rows = decode_converted(self, syndromes, logical, bit_packed,
            [&](const BatchSyndromeInput& input, ldpc::detail::MutableRowsView out) {
                const ldpc::PackedSyndromeRows packed{input.packed.data, input.packed.stride};
                decode_flat(self, input.view, out, &iterations, details ? &converged : nullptr,
                            details ? &selected : nullptr, num_threads, logical, bit_packed ? &packed : nullptr);
            });
        ldpc_py::BatchDetails record;
        if (details) {
            record.iterations = nb::cast(ints_to_ndarray(iterations));
            record.converged = nb::cast(bytes_to_ndarray(converged));
            record.selected_member = nb::cast(ints_to_ndarray(selected));
        }
        return ldpc_py::batch_result(std::move(rows), details, std::move(record));
    }, kSerialEnsembleBatchDoc, kSerialEnsembleBatchCorrectionDoc);
}

template <typename T>
static void bind_serial_schedule_ensemble(nb::module_& m,
                                          const char* name) {
    using DecoderT = ldpc::SerialScheduleEnsemble<T>;
    const std::string doc = serial_ensemble_doc<T>();
    nb::class_<DecoderT> cls(m, name, doc.c_str());
    const auto init =
             [](DecoderT* self, nb::object pcm, nb::object channel_probs,
                nb::object channel_llrs, nb::object members,
                std::optional<int> member_count, nb::object axes,
                ldpc::SerialEnsembleMemberFamily member_family,
                ldpc::SerialEnsembleColouring layered_colouring,
                std::optional<uint64_t> seed,
                int correction_limit, int max_iterations,
                T min_sum_offset, T min_sum_normalization,
                T min_sum_clamp,
                const std::string& failure_aggregate,
                ldpc::SerialEnsembleScoreArithmetic score_arithmetic,
                ldpc::SerialEnsembleSimdMode simd_mode,
                ldpc::SerialEnsembleExecutionPolicy execution_policy,
                ldpc::SerialEnsembleNodeLaneMode node_lane_mode,
                ldpc::SerialEnsembleVerticalWaveMode
                    vertical_wave_mode,
                bool collect_statistics,
                bool require_schedule_diversity,
                ldpc::SerialEnsembleConvergenceCheck convergence_check,
                ldpc::SerialEnsembleChunkByteBudget
                    chunk_byte_budget,
                ldpc::SerialEnsembleMessagePrecision message_precision,
                int message_frac_bits,
                bool sticky_posterior,
                const std::string& member_cutoff,
                nb::object logical_observables,
                nb::object layers, const std::string& backend) {
                 validate_channel_args(channel_probs, channel_llrs);
                 const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                 bool duplicates_warned = false;
                 std::vector<std::vector<int>> layers_vec;
                 const std::vector<std::vector<int>>* layers_ptr =
                     layers_ptr_from_object(layers, layers_vec);
                 std::vector<ldpc::SerialEnsembleMember> member_values =
                     resolve_ensemble_members<DecoderT>(
                         matrix, members, member_count, axes, seed,
                         member_family, layered_colouring, layers_ptr,
                         &duplicates_warned);
                 auto options = make_serial_ensemble_options<T>(
                     max_iterations, correction_limit, min_sum_offset,
                     min_sum_normalization, min_sum_clamp,
                     score_arithmetic, simd_mode,
                     execution_policy, node_lane_mode,
                     vertical_wave_mode,
                     collect_statistics, require_schedule_diversity,
                     convergence_check,
                     chunk_byte_budget,
                     message_precision, message_frac_bits, sticky_posterior,
                     seed.value_or(0), member_family, layered_colouring,
                     parse_failure_aggregate(failure_aggregate));
                 // The bare ensemble runs no repair, so its failed-shot
                 // aggregate uses the members' final rows.
                 options.llr_history = ldpc::LlrHistoryMode::Final;
                 apply_options_backend(options, backend);
                 options.arrival_cutoff = parse_member_cutoff(member_cutoff);
                 if (!channel_probs.is_none()) {
                     auto probs = channel_vector<T>(channel_probs, "channel_probs");
                     new (self) DecoderT(matrix, probs,
                                         std::move(member_values), options);
                 } else {
                     auto llrs = channel_vector<T>(channel_llrs, "channel_llrs");
                     new (self) DecoderT(
                         matrix,
                         DecoderT::ChannelInput::from_llrs(llrs),
                         std::move(member_values), options);
                 }
                 ConstructedInstanceGuard<DecoderT> construction_guard(self);
                 install_logical_observables(self, logical_observables);
                 // Warn before releasing construction_guard, so promoting the
                 // warning to an error still destroys the new instance.
                 warn_below_effective_diversity(*self, duplicates_warned);
                 construction_guard.release();
             };
    std::apply([&](const auto&... ensemble_args) {
        cls.def("__init__", init, "pcm"_a, nb::kw_only(),
                "channel_probs"_a = nb::none(), "channel_llrs"_a = nb::none(),
                ensemble_args..., "logical_observables"_a = nb::none(),
                "layers"_a = nb::none(),
                "backend"_a = "auto", doc.c_str());
    }, std::tuple_cat(ensemble_cohort_args<T>(), ensemble_option_args()));
    bind_decode_pair<SingleShotThreads>(cls, kSerialEnsembleDecodeDoc, kSerialEnsembleDecodeCorrectionDoc);
    bind_ensemble_batch_pair(cls, [](DecoderT& self, auto input, auto rows, std::vector<int>* iters,
                                     std::vector<uint8_t>* converged, std::vector<int>* selected,
                                     int num_threads, bool logical, const ldpc::PackedSyndromeRows* packed) {
        ldpc::detail::FlatBatchAccess::decode(
            self, input, rows, iters, converged, selected, num_threads, logical, packed);
    });
    bind_ensemble_shape_properties(cls);
    bind_ensemble_schedule_properties<T>(cls);
    bind_llr_history(cls, "Posteriors combined in ``last_aggregate_llrs`` after a failed shot: always "
                          "``'final'`` (last-round posteriors). The bare ensemble runs no repair and keeps no "
                          "round-minimum plane. Ensembles built by ``Vibe`` with ``repair='lsd'`` or "
                          "``repair='osd'`` set this with ``llr_history``.");
    bind_ensemble_channel_updates<T>(cls);
    bind_ensemble_member_properties(cls);
    cls
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_converged),
                     "Whether the most recent shot had a proven BP candidate.")
        .def_prop_ro("iter", locked_copy<DecoderT>(&DecoderT::last_iters),
                     "Canonical cutoff for the most recent single-shot call.")
        .def_prop_ro("last_selected_member",
                     locked_copy<DecoderT>(&DecoderT::last_selected_member),
                     "Selected member ID, or -1 after all-member failure.")
        .def_prop_ro("last_selected_axis",
                     locked_copy<DecoderT>(&DecoderT::last_selected_axis),
                     "Selected axis, or member zero's axis after failure.")
        .def_prop_ro("last_candidate_count",
                     locked_copy<DecoderT>(&DecoderT::last_candidate_count),
                     "Candidates admitted at the most recent shot's cutoff.")
        .def_prop_ro("last_converged_member_mask",
                     &ensemble_converged_member_mask<DecoderT>,
                     "Bit mask of candidates admitted at the most recent "
                     "shot's cutoff.")
        .def_prop_ro("last_posterior_llrs",
                     [](const DecoderT& decoder) {
                         return floats_to_ndarray<T>(OwnerCall(&decoder).released(
                             [&] { return decoder.last_posterior_llrs(); }));
                     },
                     nb::rv_policy::move,
                     "Copy of the selected member posterior, or the failed "
                     "aggregate when no member converged.")
        .def_prop_ro("last_aggregate_llrs",
                     [](const DecoderT& decoder) {
                         return floats_to_ndarray<T>(OwnerCall(&decoder).released(
                             [&] { return decoder.last_aggregate_llrs(); }));
                     },
                     nb::rv_policy::move,
                     "Soft aggregate from the last failed shot. A one-member "
                     "bypass exposes the direct posterior.")
        .def_prop_ro("cross_shot_dense_state_bytes",
                     locked_copy<DecoderT>(&DecoderT::cross_shot_dense_state_bytes),
                     "Byte size of the cross-shot dense member-state block in "
                     "the most recent batch, including posterior rows and "
                     "per-(shot, member) iteration and convergence words. Zero "
                     "before any cross-shot batch.")
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Work of the last call, as a dict of counts.")
        .def_prop_ro("_path_capacity",
                     [](const DecoderT& decoder) {
                         return ldpc_py::path_capacity_readback::path_capacity_dict(decoder.path_capacity());
                     },
                     ldpc_py::path_capacity_readback::kPathCapacityDoc);
    bind_backend_request(cls);
}
