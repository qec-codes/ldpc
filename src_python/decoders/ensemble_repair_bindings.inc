// decoders/ensemble_repair_bindings.inc
//
// Bind the ensemble+LSD-0 and ensemble+OSD-0 pipelines (docstrings, traits,
// bind_ensemble_pipeline_init and bind_ensemble_pipeline).
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

template <typename T>
static std::string ensemble_pipeline_doc(const char* repair, const char* summary, const char* solver_params) {
    return built_by_doc<T>("Vibe", summary, kDocEnsembleSpellings, repair)
        + R"doc(
)doc" LDPC_DOC_UNRESOLVED_ROW R"doc(Single-shot calls report syndrome satisfaction in ``converged``.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_llrs : sequence of float, shape (bit_count,), optional
    Log odds of no error, in place of channel_probs.
channel_probs : sequence of float, shape (bit_count,)
    Per-bit error probabilities.
)doc"
        + kDocEnsembleCohortParams
        + kDocNativeMinSum
        + kDocEnsembleRepairRows
        + solver_params
        + R"doc(tail_solver : SerialEnsembleTailSolver, default=Auto
    Select the execution policy for each repair solve.
)doc"
        + kDocRepairPoolBudgetParam
        + kDocRepairEachMemberParam
        + kDocEnsembleLlrHistoryParam
        + kDocEnsembleExecutionParams
        + kDocLogicalObservablesParam
        + kDocEnsembleBackendParam
        + kDocEnsembleSelectionNotes;
}

// Each repair supplies its own options, names and diagnostic properties.
template <typename T>
struct EnsembleLsdBindingTraits {
    using Decoder = ldpc::EnsembleLsdDecoder<T>;
    static constexpr const char* kSolver = "LSD";
    static constexpr const char* kLastUsedName = "last_used_lsd";
    static constexpr const char* kInvocationsName = "lsd_invocations";
    static constexpr auto kLastUsed = &Decoder::last_used_lsd;
    static constexpr auto kInvocations = &Decoder::lsd_invocations;
    static constexpr const char* kSolverOrder = "LSD-0";
    static std::string doc() {
        return ensemble_pipeline_doc<T>(
            "repair='lsd'",
            "Run serial min-sum BP members and use LSD-0 if every member fails.",
            R"doc(bits_per_step, candidate_tie_shift : int, default=1, 0
    Growth width and tie-breaking shift for LSD-0. See ``LsdDecoder``.
refinement : int, default=0
    Maximum number of nullspace witnesses each LSD cluster keeps for
    refinement, from 0 to 1024. Positive counts can change decoded bits.
)doc");
    }
    // Solver keywords sit between `min_sum_clamp` and
    // `repair_pool_budget_bytes`. `options` takes them in that order.
    static auto solver_args() {
        return std::make_tuple("bits_per_step"_a = 1,
                               "candidate_tie_shift"_a = 0,
                               "refinement"_a = 0);
    }
    static ldpc::LsdOptions<T> options(int bits_per_step,
                                       int candidate_tie_shift,
                                       int lsd_refine) {
        ldpc::LsdOptions<T> options;
        options.bits_per_step = bits_per_step;
        options.candidate_tie_shift = candidate_tie_shift;
        options.lsd_refine = ldpc::checked_lsd_refine(lsd_refine);
        return options;
    }
    static const char* decode_doc() { return kBpLsdDecodeDoc; }
    static const char* decode_correction_doc() { return kBpRepairDecodeCorrectionDoc; }
    static void bind_solver_properties(nb::class_<Decoder>& cls) {
        cls
            .def_prop_ro("bits_per_step", &Decoder::bits_per_step,
                         "Maximum number of signed-LLR frontier bits "
                         "snapshotted per LSD-0 cluster and wavefront round.")
            .def_prop_ro("_candidate_tie_shift", &Decoder::candidate_tie_shift,
                         "Cyclic rank applied only when LSD-0 reliability "
                         "keys tie. 0 uses ascending global bit index.")
            .def_prop_ro("refinement", &Decoder::lsd_refine,
                         "Maximum nullspace witnesses each LSD cluster keeps "
                         "for refinement after LSD-0. 0 runs only LSD-0.")
            .def_prop_ro("lsd_refine_counters",
                         [](const Decoder& self) -> nb::object {
                             const auto totals = OwnerCall(&self).released([&] { return self.refine_totals(); });
                             if (!totals) return nb::none();
                             nb::dict d;
                             d["lsd_refine_solves"] = totals->solves;
                             d["lsd_refine_shots"] = totals->shots;
                             d["lsd_refine_admissions"] = totals->admissions;
                             d["lsd_refine_witnesses"] = totals->witnesses;
                             d["lsd_refine_moves"] = totals->moves;
                             d["lsd_refine_arena_full"] = totals->arena_full;
                             d["lsd_refine_arena_full_shots"] = totals->arena_full_shots;
                             return d;
                         },
                         "Refinement counts from the most recent call: LSD solves and "
                         "shots with a collecting cluster, second-stage admissions, "
                         "captured witnesses, descent moves, and solves and shots "
                         "whose witness arena filled (keeping the LSD-0 correction). "
                         "None unless refinement is above 0 and collect_statistics is "
                         "True.");
    }
};

template <typename T>
struct EnsembleOsdBindingTraits {
    using Decoder = ldpc::EnsembleOsdDecoder<T>;
    static constexpr const char* kSolver = "OSD";
    static constexpr const char* kLastUsedName = "last_used_osd";
    static constexpr const char* kInvocationsName = "osd_invocations";
    static constexpr auto kLastUsed = &Decoder::last_used_osd;
    static constexpr auto kInvocations = &Decoder::osd_invocations;
    static constexpr const char* kSolverOrder = "OSD-0";
    static std::string doc() {
        return ensemble_pipeline_doc<T>(
            "repair='osd'",
            "Run serial min-sum BP members and use OSD-0 if every member fails.",
            R"doc(refinement : int, default=0
    Maximum number of nullspace witnesses the OSD solver keeps for
    refinement, from 0 to 1024. Positive counts can change decoded bits.
)doc");
    }
    static auto solver_args() { return std::make_tuple("refinement"_a = 0); }
    static ldpc::OsdOptions<T> options(int osd_refine) {
        ldpc::OsdOptions<T> options;
        options.osd_refine = osd_refine;
        return options;
    }
    static const char* decode_doc() { return kBpOsdDecodeDoc; }
    static const char* decode_correction_doc() { return kBpRepairDecodeCorrectionDoc; }
    static void bind_solver_properties(nb::class_<Decoder>& cls) {
        cls
            .def_prop_ro("refinement", &Decoder::osd_refine,
                         "Maximum nullspace witnesses kept for refinement after "
                         "OSD-0. 0 runs only OSD-0.");
    }
};

// Bind `__init__`, deducing the solver arguments from `Traits::options`.
template <typename T, typename Traits, typename Options, typename... SolverArgs>
static void bind_ensemble_pipeline_init(nb::class_<typename Traits::Decoder>& cls,
                                        const char* doc, Options (*)(SolverArgs...)) {
    using DecoderT = typename Traits::Decoder;
    using EnsembleT = ldpc::SerialScheduleEnsemble<T>;
    std::apply([&](const auto&... keywords) {
        cls
            .def("__init__",
                 [](DecoderT* self, nb::object pcm, nb::object channel_probs, nb::object channel_llrs,
                    nb::object members, std::optional<int> member_count, nb::object axes,
                    ldpc::SerialEnsembleMemberFamily member_family,
                    ldpc::SerialEnsembleColouring layered_colouring,
                    std::optional<uint64_t> seed, int correction_limit, int max_iterations,
                    T min_sum_offset, T min_sum_normalization,
                    T min_sum_clamp, SolverArgs... solver,
                    nb::object repair_pool_budget_bytes,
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
                    ldpc::SerialEnsembleChunkByteBudget chunk_byte_budget,
                    ldpc::SerialEnsembleMessagePrecision message_precision,
                    int message_frac_bits,
                    bool sticky_posterior,
                    const std::string& member_cutoff,
                    std::optional<ldpc::LlrHistoryMode> llr_history,
                    ldpc::SerialEnsembleTailSolver tail_solver,
                    bool repair_each_member,
                    nb::object logical_observables,
                    nb::object layers, const std::string& backend) {
                     if (channel_probs.is_none() == channel_llrs.is_none())
                         throw_value_error(kPriorsRefusal);
                     const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                     bool duplicates_warned = false;
                     std::vector<std::vector<int>> layers_vec;
                     const std::vector<std::vector<int>>* layers_ptr =
                         layers_ptr_from_object(layers, layers_vec);
                     std::vector<ldpc::SerialEnsembleMember> member_values =
                         resolve_ensemble_members<EnsembleT>(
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
                     apply_options_backend(options, backend);
                     options.arrival_cutoff = parse_member_cutoff(member_cutoff);
                     // When omitted, llr_history defaults to RoundMinimum and
                     // falls back to Final if no repair row uses it. Reject an
                     // explicit RoundMinimum when none of the pipeline's
                     // repair rows use it.
                     if (llr_history.has_value()) {
                         options.llr_history = *llr_history;
                         if (*llr_history == ldpc::LlrHistoryMode::RoundMinimum) {
                             auto built = options;
                             built.multi_row_repair = true;
                             if (const char* reason =
                                     ldpc::serial_ensemble_round_minimum_inapplicable(
                                         built, member_values)) {
                                 throw_value_error(reason);
                             }
                         }
                     }
                     Options solver_options = Traits::options(solver...);
                     solver_options.repair_pool_budget_bytes =
                         repair_pool_budget_option(repair_pool_budget_bytes);
                     std::vector<T> probs, llrs;
                     if (channel_llrs.is_none()) {
                         probs = channel_vector<T>(channel_probs, "channel_probs");
                     } else {
                         llrs = channel_vector<T>(channel_llrs, "channel_llrs");
                         for (T value : llrs) {
                             if (!std::isfinite(value) || value < T(0))
                                 throw_value_error("channel_llrs: an ensemble with a repair takes finite values of "
                                                   "at least 0 (error probabilities of at most 1/2)");
                         }
                         probs = ldpc::channel_detail::probs_from_llrs(llrs);
                     }
                     refuse_unweighable_refine_probs(probs, refine_witnesses(solver_options));
                     new (self) DecoderT(
                         matrix, probs, std::move(member_values),
                         options, solver_options, tail_solver,
                         repair_each_member);
                     ConstructedInstanceGuard<DecoderT> construction_guard(self);
                     // Install the caller's exact LLRs.
                     if (!channel_llrs.is_none())
                         self->update_llrs(std::span<const T>(llrs));
                     install_logical_observables(self, logical_observables);
                     // Warn before releasing construction_guard, so promoting
                     // the warning to an error destroys the new instance.
                     warn_below_effective_diversity(*self, duplicates_warned);
                     construction_guard.release();
                 },
                 "pcm"_a,
                 nb::kw_only(),
                 "channel_probs"_a = nb::none(), "channel_llrs"_a = nb::none(),
                 keywords...,
                 "logical_observables"_a = nb::none(),
                 "layers"_a = nb::none(),
                 "backend"_a = "auto",
                 doc);
    }, std::tuple_cat(ensemble_cohort_args<T>(), Traits::solver_args(),
                      std::make_tuple("repair_pool_budget_bytes"_a = nb::none()),
                      ensemble_option_args(),
                      std::make_tuple("llr_history"_a = nb::none(),
                                      "tail_solver"_a = ldpc::SerialEnsembleTailSolver::Auto,
                                      "repair_each_member"_a = false)));
}

// Bind the shared surface of both ensemble pipelines, including `__init__`,
// the decode and batch methods, option properties and last-call diagnostics.
template <typename T, typename Traits>
static void bind_ensemble_pipeline(nb::module_& m, const char* name) {
    using DecoderT = typename Traits::Decoder;
    const std::string doc = Traits::doc();
    nb::class_<DecoderT> cls(m, name, doc.c_str());
    bind_ensemble_pipeline_init<T, Traits>(cls, doc.c_str(), &Traits::options);
    const std::string solver = Traits::kSolver;
    const std::string last_used_doc =
        "Whether the most recent single-shot call used " + solver +
        " repair. A batch leaves this flag unchanged and reports its solve count in " +
        Traits::kInvocationsName + ".";
    const std::string selected_member_doc =
        "Selected BP member ID, or -1 when the shot needed " + solver + " repair.";
    const std::string invocations_doc =
        std::string(Traits::kSolverOrder) +
        " solves attempted in the most recent call, single shot or batch. "
        "A failed shot can need several solves. Counted even with statistics disabled.";
    bind_decode_pair<SingleShotThreads>(cls, Traits::decode_doc(), Traits::decode_correction_doc());
    // In `details`, `converged` is True if a BP member converged or the repair
    // satisfied the syndrome. An unsatisfied shot still returns a row and
    // never raises, whether or not `details=True`.
    bind_ensemble_batch_pair(cls, [](DecoderT& self, auto input, auto rows, std::vector<int>* iters,
                                     std::vector<uint8_t>* converged, std::vector<int>* selected,
                                     int num_threads, bool logical, const ldpc::PackedSyndromeRows* packed) {
        if (converged != nullptr) converged->assign(input.shots, 0U);
        ldpc::detail::FlatBatchAccess::decode(
            self, input, rows, iters, static_cast<std::vector<uint8_t>*>(nullptr), selected,
            static_cast<std::vector<uint8_t>*>(nullptr), num_threads, logical,
            packed,
            ldpc::detail::BatchSatisfaction{converged != nullptr ? converged->data() : nullptr, true});
    });
    bind_ensemble_shape_properties(cls);
    bind_ensemble_schedule_properties<T>(cls);
    Traits::bind_solver_properties(cls);
    bind_repair_budget(cls);
    cls.def_prop_ro("repair_each_member", &DecoderT::repair_each_member,
                    kDocPropRepairEachMember);
    bind_llr_history(cls, "Resolved posterior history that members 0 and 1 supply to the first-two "
                          "repair row, either 'round_minimum' or 'final'.");
    cls.def_prop_ro("_tail_solver", &DecoderT::tail_solver,
                    kDocPropTailSolver);
    cls.def_prop_ro("_tail_solver_decline_reason",
                    locked_copy<DecoderT>(&DecoderT::tail_solver_decline_reason),
                    kDocPropTailSolverDeclineReason);
    bind_ensemble_channel_updates<T>(cls);
    bind_ensemble_member_properties(cls);
    cls
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_converged),
                     "Whether the most recent final correction was "
                     "syndrome-valid.")
        .def_prop_ro("bp_converged",
                     locked_copy<DecoderT>(&DecoderT::last_converged_bp),
                     "Whether BP supplied the most recent final correction.")
        .def_prop_ro(Traits::kLastUsedName, locked_copy<DecoderT>(Traits::kLastUsed),
                     last_used_doc.c_str())
        .def_prop_ro("iter", locked_copy<DecoderT>(&DecoderT::last_iters),
                     "Canonical BP cutoff for the most recent single shot.")
        .def_prop_ro("last_selected_member",
                     locked_copy<DecoderT>(&DecoderT::last_selected_member),
                     selected_member_doc.c_str())
        .def_prop_ro("last_selected_axis",
                     locked_copy<DecoderT>(&DecoderT::last_selected_axis),
                     "Selected BP axis, or member zero's axis after BP "
                     "failure.")
        .def_prop_ro("last_candidate_count",
                     locked_copy<DecoderT>(&DecoderT::last_candidate_count),
                     "BP candidates admitted at the most recent shot's cutoff.")
        .def_prop_ro("last_converged_member_mask",
                     &ensemble_converged_member_mask<DecoderT>,
                     "Bit mask of BP candidates admitted at the most recent "
                     "shot's cutoff.")
        .def_prop_ro(Traits::kInvocationsName, locked_copy<DecoderT>(Traits::kInvocations),
                     invocations_doc.c_str())
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Work of the last call, as a dict of counts.")
        .def_prop_ro("_path_capacity",
                     [](const DecoderT& decoder) {
                         return ldpc_py::path_capacity_readback::path_capacity_dict(decoder.path_capacity());
                     },
                     ldpc_py::path_capacity_readback::kPathCapacityDoc);
    bind_backend_request(cls);
}
