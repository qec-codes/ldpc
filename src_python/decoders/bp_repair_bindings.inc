// decoders/bp_repair_bindings.inc
//
// Bind the BP+OSD-0 and BP+LSD-0 pipelines (bind_bp_repair_init and
// bind_bp_repair_decoder), their traits, their docstrings, and the property
// docstrings shared with the ensemble classes. Two parameter docstrings for
// the ensemble pipelines appear first.
//
// decoder_bindings.inc includes this file inside namespace ldpc_py. It is not
// a self-contained header.

// Document the optional per-member repair parameter for ensemble pipelines.
static const char* kDocRepairEachMemberParam =
    R"doc(repair_each_member : bool, default=False
    If every member fails, repair each member's row and each aggregate. Keep
    the correction with the lowest prior cost. Ties favour the lowest member
    ID, with the aggregate last. Each solve counts as an invocation. This
    option uses the scalar member loop or a member team. It requires
    floating-point messages and ``simd_mode=Auto`` or ``Off``. A one-member
    floating-point decoder retains its direct repair pipeline.
)doc";

// Document the `llr_history` parameter shared by the ensemble pipelines.
static const char* kDocEnsembleLlrHistoryParam =
    R"doc(llr_history : LlrHistoryMode or None, default=None
    Members 0 and 1 supply the first-two repair row. ``RoundMinimum`` uses
    each bit's smallest signed posterior over completed rounds. ``Final``
    uses the last posterior. The default is ``RoundMinimum`` when a
    first-two row is built, including ``failure_aggregate='both'``. With
    more than two members, ``failure_aggregate='combined'`` builds no
    first-two row, so the default is ``Final`` and ``RoundMinimum`` raises an
    error. The property reports the resolved value.
)doc";

template <typename T>
static std::string bp_osd_decoder_doc() {
    return built_by_doc<T>("BpOsdDecoder",
                           "BP with order-0 OSD repair for shots that BP does not solve.",
                           kDocSerialOrderSpellings)
        + R"doc(
OSD-0 repairs failed BP shots using BP's signed posterior LLRs. Its
correction satisfies any syndrome in the column space of ``H``.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_llrs : sequence of float, shape (bit_count,), optional
    Log odds of no error, in place of channel_probs.
channel_probs : sequence of float, shape (bit_count,)
    Per-bit error probabilities, shared by the BP and OSD stages.
max_iterations : int
    BP iteration limit. If 0, skip message passing and pass channel priors
    to OSD-0 for nonzero syndromes. Negative values are refused.
)doc"
        + kDocNativeBpSchedule
        + kDocNativeMinSum
        + R"doc(refinement : int, default=0
    Maximum number of nullspace witnesses used after OSD-0, from 0 to 1024.
    With 0, only OSD-0 runs. For W > 0, refinement checks the 4W free columns
    of lowest LLR and forms up to W witnesses closed over OSD-0's pivot
    columns, each combining a free column with its pivot bits. Greedy local
    descent toggles witnesses to lower the correction's channel-prior weight.
    The syndrome stays satisfied, the weight never exceeds OSD-0's, and
    OSD-0's result is kept if none lowers it. This option changes decoded bits.
llr_history : LlrHistoryMode, default=LlrHistoryMode.Final
    Select which BP posterior row is passed to order-0 repair when BP fails.
    ``Final`` uses the final posterior, and ``RoundMinimum`` uses each bit's
    smallest signed posterior over completed rounds. The public classes
    default to ``RoundMinimum`` when this keyword is omitted.
bit_order, check_order : sequence of int, optional
    Set the serial visit order for the vertical or horizontal schedule. The
    central class accepts ``layers=[[i] for i in order]`` for a permutation.
)doc"
        + kDocRepairPoolBudgetParam
        + kDocLogicalObservablesParam;
}

// Describe the `BatchDetails` returned by a BP+repair batch call.
#define LDPC_DOC_BP_REPAIR_RETURNS_DETAILS \
    "details : BatchDetails\n" \
    "    Returned as the second tuple element when ``details=True``. Holds each\n" \
    "    shot's BP ``iterations`` and ``converged`` (True when BP converged or\n" \
    "    repair satisfied the syndrome).\n"

static const char* kBpOsdDecodeDoc = R"doc(
Decode one syndrome with BP, running OSD if BP does not solve it.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS;

static const char* kBpRepairDecodeCorrectionDoc = R"doc(
Decode one syndrome and return its correction, even when the decoder has observables.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS_CORRECTION;

static const char* kBpOsdBatchDecodeDoc = R"doc(
Decode many syndromes with BP, using OSD when BP does not solve them.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_BP_REPAIR_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_UNRESOLVED_ROW "\n" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

static const char* kBpRepairBatchDecodeCorrectionDoc = R"doc(
Decode many syndromes and return their corrections, even when the decoder has observables.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS R"doc(
Returns
-------
rows : numpy.ndarray of uint8, shape (shots, bit_count)
    The corrections.
)doc" LDPC_DOC_BP_REPAIR_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_UNRESOLVED_ROW "\n" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

// Define read-back property docstrings shared by the ensemble classes and
// both repair pipelines. Each property is read-only and reports either a
// constructor setting or a diagnostic from the last call.
static const char* kDocPropMaxIterations =
    "Configured per-shot BP iteration budget.";
static const char* kDocPropMinSumNormalization =
    "Configured scale applied to outgoing min-sum messages (1 disables it).";

// Document channel updates, posteriors and repair counts across all repair
// precisions (bind_bp_repair_decoder, bind_bp_simd_repair_decoder).
static const char* kDocRepairUpdateChannelProbs = R"doc(Replace the channel with per-bit error probabilities.

Parameters
----------
channel_probs : sequence of float, shape (bit_count,)
    Finite probabilities, clamped below one half and converted to priors as
    at construction.

Notes
-----
Subsequent calls match a decoder built with these probabilities, byte for
byte. Invalid inputs change nothing. Updating clears ``log_prob_ratios``
until the next single-shot call.
)doc";
static const char* kDocRepairLogProbRatios =
    "BP posterior LLRs from the last single-shot call, shape "
    "``(bit_count,)``. Uses float64 at precision 'f64' and float32 "
    "otherwise (dequantised at 'i16' and 'i8'). Finite values are BP's "
    "output, and non-finite values are sanitised before repair. Empty after "
    "construction, a channel update, a batch call or a call that raised.";
static std::string repair_invocations_doc(const char* solver) {
    return std::string(solver) +
           " solves attempted in the last single-shot or batch call. Each "
           "solve is counted before it runs, and the count is recorded "
           "before the call raises.";
}
static const char* kDocPropSimdMode =
    "Configured SIMD policy. See counters['selected_backend'] for the last call.";
static const char* kDocPropExecutionPolicy =
    "Configured parallel execution policy. See "
    "counters['selected_execution_policy'] for the last call.";
static const char* kDocPropRepairEachMember =
    "Whether repair also runs on each member's row when every member fails.";
static const char* kDocPropTailSolver =
    "Configured repair execution policy. Auto and Serial run each solve on "
    "one worker, and Auto shares a shot's solves across the member team. "
    "Parallel requests a team on every route.";
static const char* kDocPropTailSolverDeclineReason =
    "Reason parallel repair ran serially in the last call, or empty if "
    "parallel repair was not refused.";
static const char* kDocPropNodeLaneMode =
    "Configured policy for SIMD across check rows within a shot.";
static const char* kDocPropVerticalWaveMode =
    "Configured policy for SIMD across bit columns within a shot.";
static const char* kDocPropChunkByteBudget =
    "Memory budget used to size cross-shot chunks.";
static const char* kDocPropLayered =
    "Whether members were built by the layered generator. False for explicit members.";
static const char* kDocPropLayeredColouring =
    "Colouring strategy used to generate layers when layered is True.";
static const char* kDocPropSeed =
    "Seed for member generation, or 0 for explicit members.";

template <typename T>
static std::string bp_lsd_decoder_doc() {
    return built_by_doc<T>("BpLsdDecoder",
                           "BP with order-0 LSD repair for shots that BP does not solve.",
                           kDocSerialOrderSpellings)
        + R"doc(
LSD-0 repairs failed BP shots from BP's signed posterior LLRs using an
exact local-cluster solve.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_llrs : sequence of float, shape (bit_count,), optional
    Log odds of no error, in place of channel_probs.
channel_probs : sequence of float, shape (bit_count,)
    Per-bit error probabilities, shared by the BP and LSD stages.
max_iterations : int
    BP iteration limit. If 0, skip message passing and pass channel priors
    to LSD-0 for nonzero syndromes. Negative values are refused.
)doc"
        + kDocNativeBpSchedule
        + kDocNativeMinSum
        + R"doc(bits_per_step : int, default=1
    Frontier bits absorbed by an LSD cluster per growth round, at least 1.
candidate_tie_shift : int, default=0
    Cyclic shift on global bit indices used to break LSD reliability ties.
small_cluster_enum_max_bits : int, default=0
    Largest cluster size in bits solved by exhaustive enumeration (see
    ``LsdDecoder``). Changes decoded bits when above 0.
refinement : int, default=0
    Maximum number of nullspace witnesses an LSD cluster keeps after
    LSD-0, from 0 to 1024. With 0, only LSD-0 runs. A positive value lets
    a cluster whose order-0 solution has high channel-prior weight grow
    until it holds this many witnesses, then toggles witnesses to lower
    that weight. The syndrome stays satisfied and the weight never exceeds
    order 0. This option changes decoded bits. Refused when
    small_cluster_enum_max_bits is above 0.
llr_history : LlrHistoryMode, default=LlrHistoryMode.Final
    Select which BP posterior row is passed to order-0 repair when BP
    fails. ``Final`` uses the final posterior, and ``RoundMinimum`` uses
    each bit's smallest signed posterior over completed rounds. The public
    classes default to ``RoundMinimum`` when this keyword is omitted.
bit_order, check_order : sequence of int, optional
    Set the serial visit order for the vertical or horizontal schedule.
    The central class accepts ``layers=[[i] for i in order]`` for a
    permutation.
)doc"
        + kDocRepairPoolBudgetParam
        + kDocLogicalObservablesParam;
}

static const char* kBpLsdDecodeDoc = R"doc(
Decode one syndrome with BP, running LSD if BP does not solve it.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS;

static const char* kBpLsdBatchDecodeDoc = R"doc(
Decode many syndromes with BP, using LSD when BP does not solve them.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_BP_REPAIR_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_UNRESOLVED_ROW "\n" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

// BP+OSD-0 and BP+LSD-0 share the same Python interface except for the repair
// solver (`Solver`), which reuses the standalone solver's keywords and options.
// Traits supply the other differences so `bind_bp_repair_decoder` is written
// once.
template <typename T>
struct BpOsdBindingTraits {
    using Decoder = ldpc::BpOsdDecoder<T>;
    using Solver = OsdBindingTraits<T>;
    static constexpr const char* kSolverOrder = "OSD-0";
    static std::string doc() { return bp_osd_decoder_doc<T>(); }
    static inline const char* const kDecodeDoc = kBpOsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kBpRepairDecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kBpOsdBatchDecodeDoc;
    static inline const char* const kBatchCorrectionDoc = kBpRepairBatchDecodeCorrectionDoc;
    static constexpr const char* kConvergeDoc =
        "Whether BP satisfied the syndrome on the most recent shot without "
        "OSD-0 repair.";
    static constexpr const char* kInvocationsName = "osd_invocations";
    static constexpr auto kInvocations = &Decoder::osd_invocations;
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("refinement", &Decoder::osd_refine,
                        "Configured nullspace witness limit after OSD-0, or 0 "
                        "for OSD-0 only.");
    }
};

template <typename T>
struct BpLsdBindingTraits {
    using Decoder = ldpc::BpLsdDecoder<T>;
    using Solver = LsdBindingTraits<T>;
    static constexpr const char* kSolverOrder = "LSD-0";
    static std::string doc() { return bp_lsd_decoder_doc<T>(); }
    static inline const char* const kDecodeDoc = kBpLsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kBpRepairDecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kBpLsdBatchDecodeDoc;
    static inline const char* const kBatchCorrectionDoc = kBpRepairBatchDecodeCorrectionDoc;
    static constexpr const char* kConvergeDoc =
        "Whether BP satisfied the most recent syndrome without repair.";
    static constexpr const char* kInvocationsName = "lsd_invocations";
    static constexpr auto kInvocations = &Decoder::lsd_invocations;
    // Bind the four configured LSD-0 options.
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("bits_per_step", &Decoder::bits_per_step,
                        "Configured maximum signed-LLR frontier bits "
                        "snapshotted per LSD-0 cluster and wavefront round.")
            .def_prop_ro("_candidate_tie_shift", &Decoder::candidate_tie_shift,
                         "Configured cyclic rank for breaking LSD-0 reliability "
                         "ties (0 uses ascending global bit index).")
            .def_prop_ro("_small_cluster_enum_max_bits",
                         &Decoder::small_cluster_enum_max_bits,
                         "Configured maximum cluster size in bits for exhaustive "
                         "LSD-0 enumeration (0 disables it).")
            .def_prop_ro("refinement", &Decoder::lsd_refine,
                         "Configured nullspace witness limit per cluster after "
                         "LSD-0, or 0 for LSD-0 only.");
    }
};

// Bind `__init__` using the solver arguments of `Options (*)(SolverArgs...)`.
template <typename T, typename Traits, typename Options, typename... SolverArgs>
static void bind_bp_repair_init(nb::class_<typename Traits::Decoder>& cls,
                                const char* doc, Options (*)(SolverArgs...)) {
    using DecoderT = typename Traits::Decoder;
    std::apply([&](const auto&... solver_args) {
        cls.def("__init__",
             [](DecoderT* self, nb::object pcm, nb::object channel_probs, nb::object channel_llrs,
                int max_iterations, ldpc::BpSchedule schedule,
                ldpc::BpCheckUpdate check_update,
                T min_sum_offset, T min_sum_normalization,
                T min_sum_clamp, SolverArgs... solver,
                nb::object repair_pool_budget_bytes,
                nb::object bit_order, nb::object check_order,
                ldpc::LlrHistoryMode llr_history,
                nb::object logical_observables,
                bool layered, nb::object layers) {
                 if (channel_probs.is_none() == channel_llrs.is_none())
                     throw_value_error(kPriorsRefusal);
                 const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                 // Size the pipeline via the probability constructor, then
                 // install exact LLRs and repair weights before returning.
                 auto probs = channel_probs.is_none()
                     ? std::vector<T>(matrix.bit_count, T{0.5})
                     : channel_vector<T>(channel_probs, "channel_probs");
                 Options options = Traits::Solver::options(solver...);
                 refuse_unweighable_refine_probs(probs, refine_witnesses(options));
                 options.repair_pool_budget_bytes =
                     repair_pool_budget_option(repair_pool_budget_bytes);
                 ldpc::BpOptions<T> bp_options;
                 bp_options.max_iterations = max_iterations;
                 bp_options.schedule = schedule;
                 bp_options.check_update = check_update;
                 bp_options.min_sum_offset = min_sum_offset;
                 bp_options.min_sum_normalization =
                     min_sum_normalization;
                 bp_options.min_sum_clamp = min_sum_clamp;
                 // Pass `layered` and `layers` through `bp_options`. The
                 // pipeline forwards them to BP, where the layer plan
                 // validates the partition.
                 bp_options.layered = layered;
                 if (!layers.is_none()) {
                     bp_options.layers =
                         nb::cast<std::vector<std::vector<int>>>(layers);
                 }
                 std::vector<int> bit_order_vec;
                 std::vector<int> check_order_vec;
                 const std::vector<int>* bit_order_ptr =
                     order_ptr_from_object(bit_order, bit_order_vec);
                 const std::vector<int>* check_order_ptr =
                     order_ptr_from_object(check_order, check_order_vec);
                 new (self) DecoderT(matrix, probs, bp_options, options,
                                     bit_order_ptr, check_order_ptr,
                                     llr_history);
                 ConstructedInstanceGuard<DecoderT> construction_guard(self);
                 if (!channel_llrs.is_none()) {  // not checked by update_llrs()
                     const std::vector<T> llrs = channel_vector<T>(channel_llrs, "channel_llrs");
                     if (!ldpc::channel_detail::matches_bit_count(llrs.size(), matrix.bit_count))
                         LDPC_THROW("channel_llrs size does not match bit_count");
                     ldpc::channel_detail::validate_finite_llrs(llrs);
                     self->update_llrs(std::span<const T>(llrs));
                 }
                 install_logical_observables(self, logical_observables);
                 construction_guard.release();
             },
             "pcm"_a,
             nb::kw_only(),
             "channel_probs"_a = nb::none(), "channel_llrs"_a = nb::none(),
             "max_iterations"_a,
             "schedule"_a = ldpc::kDefaultBpSchedule,
             "check_update"_a = ldpc::BpCheckUpdate::MinSum,
             "min_sum_offset"_a = static_cast<T>(0),
             "min_sum_normalization"_a = static_cast<T>(1),
             "min_sum_clamp"_a = static_cast<T>(0),
             solver_args...,
             "repair_pool_budget_bytes"_a = nb::none(),
             "bit_order"_a = nb::none(),
             "check_order"_a = nb::none(),
             "llr_history"_a = ldpc::LlrHistoryMode::Final,
             "logical_observables"_a = nb::none(),
             "layered"_a = false,
             "layers"_a = nb::none(),
             doc);
    }, Traits::Solver::solver_args());
}

// Decode a batch and, when `details` is True, return per-shot BP iterations
// and satisfaction flags. Always enable `allow_unresolved` on the flat batch
// call so unsatisfied shots return a row instead of raising an error.
template <typename DecoderT>
static nb::object bp_repair_batch(DecoderT& self, const nb::object& syndromes, int num_threads, bool logical, bool details,
                                  bool bit_packed) {
    OwnerCall(&self).released([&] { ldpc::detail::FlatBatchAccess::begin_public_batch(self); });
    std::vector<int> iterations;
    std::vector<uint8_t> satisfied;
    auto rows = decode_converted(self, syndromes, logical, bit_packed,
        [&](const BatchSyndromeInput& input, ldpc::detail::MutableRowsView out) {
            satisfied.assign(input.view.shots, 0U);
            ldpc::detail::FlatBatchAccess::decode(self, input.view, out, &iterations, num_threads, logical,
                                                  ldpc::detail::BatchSatisfaction{satisfied.data(), true});
        });
    ldpc_py::BatchDetails record;
    if (details) {
        record.iterations = nb::cast(ints_to_ndarray(iterations));
        record.converged = nb::cast(bytes_to_ndarray(satisfied));
    }
    return ldpc_py::batch_result(std::move(rows), details, std::move(record));
}

template <typename T, typename Traits>
static void bind_bp_repair_decoder(nb::module_& m, const char* name) {
    using DecoderT = typename Traits::Decoder;
    std::string doc = Traits::doc();
    const std::string solver = Traits::kSolverOrder;
    const std::string failed_shots_doc =
        "Number of shots in the most recent batch where BP failed and "
        "invoked " + solver + ". Counted without enabling "
        "diagnostic statistics.";
    nb::class_<DecoderT> cls(m, name, doc.c_str());
    bind_bp_repair_init<T, Traits>(cls, doc.c_str(), &Traits::Solver::options);
    bind_decode_pair(cls, Traits::kDecodeDoc, Traits::kDecodeCorrectionDoc);
    bind_batch_pair(cls, &bp_repair_batch<DecoderT>, Traits::kBatchDoc, Traits::kBatchCorrectionDoc);
    cls
        .def_prop_ro("bit_count", &DecoderT::bit_count)
        .def_prop_ro("check_count", &DecoderT::check_count)
        .def_prop_ro("logical_count", &DecoderT::logical_observable_count);
    bind_serial_layer_readbacks(cls);
    cls.def_prop_ro("has_logical_observables", &DecoderT::has_logical_observables)
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Work of the last call, as a dict of counts.")
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_converged))
        .def_prop_ro("bp_converged", locked_copy<DecoderT>(&DecoderT::last_converged_bp),
                     Traits::kConvergeDoc)
        .def_prop_ro(
            "last_batch_bp_failed_shots",
            locked_copy<DecoderT>(&DecoderT::last_batch_bp_failed_shots),
            failed_shots_doc.c_str());
    bind_flat_batch_witnesses(cls);
    cls.def_prop_ro(
            "_serial_horizontal_edge_simd_active",
            locked_copy<DecoderT>(&DecoderT::serial_horizontal_edge_simd_active),
            "Whether the configured BP stage will use the "
            "serial-horizontal SIMD edge-row kernel (AVX2 on x86-64 and "
            "NEON on AArch64, for float32 and float64).")
        .def_prop_ro(
            "_serial_horizontal_edge_simd_width",
            locked_copy<DecoderT>(&DecoderT::serial_horizontal_edge_simd_width),
            "Lane count of the SIMD edge-row kernel when active (float32: "
            "8 on AVX2 and 4 on NEON, float64: 4 on AVX2 and 2 on NEON), "
            "or 0 otherwise.");
    bind_horizontal_wave_readbacks(cls, "the configured BP stage");
    bind_llr_history(cls,
                     "BP posterior row passed to order-0 repair when BP fails: "
                     "'final' or 'round_minimum'.");
    cls.def_prop_ro("_batch_worker_pool_cap",
                     &DecoderT::batch_worker_pool_cap)
        .def_prop_ro("iter", locked_copy<DecoderT>(&DecoderT::last_iters))
        .def_prop_ro("max_iterations", &DecoderT::max_iterations,
                     kDocPropMaxIterations)
        .def_prop_ro("min_sum_offset", &DecoderT::min_sum_offset,
                     kDocPropMinSumOffset)
        .def_prop_ro("min_sum_normalization",
                     &DecoderT::min_sum_normalization,
                     kDocPropMinSumNormalization)
        .def_prop_ro("min_sum_clamp", &DecoderT::min_sum_clamp,
                     kDocPropMinSumClamp)
        .def_prop_ro("schedule", &DecoderT::get_schedule, "Configured BP schedule.")
        .def_prop_ro("check_update", &DecoderT::get_check_update,
                     "Configured check-node update rule.")
        .def_prop_ro(Traits::kInvocationsName, locked_copy<DecoderT>(Traits::kInvocations),
                     repair_invocations_doc(Traits::kSolverOrder).c_str())
        .def("update_channel_probs", [](DecoderT& self, const ChannelArg<T>& given) {
                 const std::vector<T> probs = given.vector();
                 refuse_unweighable_refine_probs(probs, refine_witnesses(self));
                 locked<DecoderT>(&DecoderT::update_channel_probs)(self, probs);
             },
             "channel_probs"_a, kDocRepairUpdateChannelProbs)
        .def("update_llrs", &update_llrs<DecoderT, T>, "channel_llrs"_a, kDocUpdateLlrs)
        .def_prop_ro("log_prob_ratios", [](const DecoderT& self) {
            return floats_to_ndarray(OwnerCall(&self).released([&] {
                const auto posterior = self.published_posterior();
                return std::vector<T>(posterior.begin(), posterior.end());
            }));
        }, nb::rv_policy::move, kDocRepairLogProbRatios);
    Traits::bind_solver_readbacks(cls);
    bind_pool_readbacks(cls);
    bind_backend_request(cls);
    bind_float_precision_readbacks<T>(cls);
}
