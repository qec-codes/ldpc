// decoders/order0_bindings.inc
//
// Bind the standalone OSD-0 and LSD-0 solvers. Defines their docstrings,
// worker-pool properties, binding traits, bind_order0_init and
// bind_order0_decoder.
//
// decoder_bindings.inc includes this file inside namespace ldpc_py. It is not
// a self-contained header.

template <typename T>
static std::string osd_decoder_doc() {
    return built_by_doc<T>("OsdDecoder",
                           "Standalone order-0 ordered-statistics decoding (OSD-0).",
                           nullptr)
        + R"doc(
The sort-free SyndromeRowPriority rule pivots each residual-syndrome check on
its supporting column of lowest signed LLR (lowest column index on a tie), runs
forward elimination and back-substitutes, setting free bits to zero. The
correction satisfies ``H x = syndrome`` when the syndrome is in the column
space of ``H``. See docs/repair.md for refinement.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_probs : sequence of float, shape (bit_count,), optional
    Per-bit error probabilities, read by ``decode`` when no ``llrs`` are given.
channel_llrs : sequence of float, shape (bit_count,), optional
    Per-bit channel LLRs, positive favouring 0. Give at most one of the two.
refinement : int, default=0
    Maximum number of nullspace witnesses for refinement after OSD-0, in
    [0, 1024]. 0 runs only OSD-0. For W > 0, the solver closes up to W of the 4W
    lowest-LLR free columns over OSD-0's pivot columns, forming witnesses from
    each free column and its pivot bits. Greedy local descent then toggles
    witnesses to lower the weight under the stored channel priors. The syndrome
    stays satisfied, the weight never exceeds OSD-0's, and OSD-0's correction
    is kept if no move is taken. This changes decoded bits. Positive values
    need the stored channel priors: without ``channel_probs`` or
    ``channel_llrs`` at construction, every decode raises.
)doc"
        + kDocRepairPoolBudgetParam
        + kDocLogicalObservablesParam;
}

// Record whether each batch row satisfies its syndrome. A standalone solver
// runs no BP, so the other BatchDetails fields stay None.
#define LDPC_DOC_ORDER0_RETURNS_DETAILS \
    "details : BatchDetails\n" \
    "    Returned as the second tuple element when ``details=True``. ``converged``\n" \
    "    is True for each shot whose correction satisfies the syndrome. A\n" \
    "    standalone solver runs no BP, so the other fields are ``None``.\n"

// Document per-shot `llrs` for single-shot decode methods.
#define LDPC_DOC_LLRS \
    "llrs : sequence of float, shape (bit_count,), optional\n" \
    "    Log-likelihood ratio log((1 - p) / p) of each bit for this shot, used\n" \
    "    instead of the stored priors. Positive values favour 0.\n"

// Document batch `llrs`, read in place when contiguous in type T.
#define LDPC_DOC_BATCH_LLRS \
    "llrs : array_like of float, shape (shots, bit_count), optional\n" \
    "    Log-likelihood ratio log((1 - p) / p) per bit and shot, instead of\n" \
    "    the stored priors. Positive values favour 0. Do not change them until the\n" \
    "    call returns.\n"

static const char* kOsdDecodeDoc = R"doc(
Decode one syndrome with OSD.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_LLRS LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS;

static const char* kOrder0DecodeCorrectionDoc = R"doc(
Decode one syndrome and return the correction, even when observables are set.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_LLRS LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS_CORRECTION;

static const char* kOsdBatchDecodeDoc = R"doc(
Decode many syndromes with OSD. Each row matches :meth:`decode`.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BATCH_LLRS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_ORDER0_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

static const char* kOrder0BatchDecodeCorrectionDoc = R"doc(
Decode many syndromes and return their corrections, even when observables are set.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BATCH_LLRS R"doc(
Returns
-------
rows : numpy.ndarray of uint8, shape (shots, bit_count)
    The corrections.
)doc" LDPC_DOC_ORDER0_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

static const char* kDocPropBatchWorkerPoolSize =
    "Diagnostic probe: number of worker clones held for batch calls. The pool "
    "only grows. Its cap is fixed from the machine's worker budget at "
    "construction, and each call requests min(cap, resolved threads, shots) "
    "clones, so a smaller batch keeps the count from an earlier larger batch. "
    "Only a configuration change releases the pool.";
static const char* kDocPropBatchWorkerActiveWorkers =
    "Diagnostic probe: number of retained worker slots activated by the most "
    "recent batch call. Bounded by the pool cap (the machine's worker budget "
    "at construction, regardless of OMP_NUM_THREADS), the resolved worker "
    "budget and the shot count. The repair-pool memory budget can reduce it "
    "further. Zero before the first batch call and after an empty batch, even "
    "when the pool holds clones.";
static const char* kDocPropBatchWorkerPoolGrowthCount =
    "Diagnostic probe: number of batch calls that grew the worker pool on "
    "this decoder. Alternating small and large batches grows the pool only "
    "once.";

static const char* kDocPropRepairPoolBudgetBytes =
    "Memory limit in bytes for the repair workers, set by ``repair_memory``. "
    "0 (the default) sizes the budget automatically to the call's threads, "
    "between 256 MiB and 12 GiB.";

static const char* kDocPropBudgetDeclineReason =
    "Reason reported when the retained-memory budget admitted fewer worker "
    "clones than the last batch call requested, or an empty string if all "
    "requested clones fit. Set repair_pool_budget_bytes to change the budget. "
    "The environment cap and item count bound the request first, so this "
    "reports only memory-budget limits. It never changes decoded outputs.";

// Bind the repair-pool memory budget and last-batch narrowing properties.
template <typename DecoderT>
static void bind_repair_budget(nb::class_<DecoderT>& cls) {
    cls.def_prop_ro("repair_pool_budget_bytes", &DecoderT::repair_pool_budget_bytes, kDocPropRepairPoolBudgetBytes);
    if constexpr (requires { &DecoderT::batch_worker_budget_decline_reason; })
        cls.def_prop_ro("_batch_worker_budget_decline_reason",
                        locked_copy<DecoderT>(&DecoderT::batch_worker_budget_decline_reason),
                        kDocPropBudgetDeclineReason);
    cls.def_prop_ro("last_batch_team_narrowing", [](const DecoderT& self) {
        return ldpc_py::team_narrowing_readback::team_narrowing_dict(
            OwnerCall(&self).released([&] { return self.last_batch_team_narrowing(); }));
    }, ldpc_py::team_narrowing_readback::kLastBatchTeamNarrowingDoc);
}

// Bind the batch worker-pool and repair-pool properties shared by order-0
// and BP+repair decoders, in matching order.
template <typename DecoderT>
static void bind_pool_readbacks(nb::class_<DecoderT>& cls) {
    cls
        .def_prop_ro("_batch_worker_pool_size",
                     locked_copy<DecoderT>(&DecoderT::batch_worker_pool_size),
                     kDocPropBatchWorkerPoolSize)
        .def_prop_ro("_batch_worker_active_workers",
                     locked_copy<DecoderT>(&DecoderT::batch_worker_active_workers),
                     kDocPropBatchWorkerActiveWorkers)
        .def_prop_ro("_batch_worker_pool_growth_count",
                     locked_copy<DecoderT>(&DecoderT::batch_worker_pool_growth_count),
                     kDocPropBatchWorkerPoolGrowthCount);
    bind_repair_budget(cls);
}

template <typename T>
static std::string lsd_decoder_doc() {
    return built_by_doc<T>("LsdDecoder",
                           "Standalone order-0 localised-statistics decoding (LSD-0).",
                           nullptr)
        + R"doc(
One cluster starts at each unsatisfied check. Invalid clusters grow through
their least reliable boundary bits, merge on contact, and keep an exact GF(2)
basis in global check coordinates. Cluster corrections combine by XOR. Each
shot runs serial LSD-0, and batches parallelise across independent shots. See
docs/repair.md for refinement.

Parameters
----------
)doc"
        + kDocNativePcm
        + R"doc(channel_probs : sequence of float, shape (bit_count,), optional
    Per-bit error probabilities, read by ``decode`` when no ``llrs`` are given.
channel_llrs : sequence of float, shape (bit_count,), optional
    Per-bit channel LLRs, positive favouring 0. Give at most one of the two.
bits_per_step : int, default=1
    Frontier bits a cluster absorbs per growth round, at least 1.
candidate_tie_shift : int, default=0
    Cyclic global-bit rank used to break tied reliability keys.
small_cluster_enum_max_bits : int, default=0
    In [0, 30] (0 disables it). Clusters with at most this many bits and
    64 checks enumerate a minimum total-LLR correction, changing decoded bits
    without changing growth or syndrome satisfaction.
refinement : int, default=0
    Maximum number of nullspace witnesses an LSD cluster keeps for refinement
    after LSD-0, in [0, 1024]. 0 runs only LSD-0. For positive values, any
    cluster whose LSD-0 solution has high weight under the channel priors
    continues growing until it collects this many witnesses, then toggles
    witnesses to lower prior weight. The syndrome stays satisfied and the
    weight never exceeds LSD-0's. This changes decoded bits. Cannot be combined
    with small_cluster_enum_max_bits > 0. Positive values need the stored
    channel priors: without ``channel_probs`` or ``channel_llrs`` at
    construction, every decode raises.
)doc"
        + kDocRepairPoolBudgetParam
        + kDocLogicalObservablesParam;
}

static const char* kLsdDecodeDoc = R"doc(
Decode one syndrome with LSD.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_LLRS LDPC_DOC_SINGLE_NUM_THREADS LDPC_DOC_SINGLE_RETURNS;

static const char* kLsdBatchDoc = R"doc(
Decode many syndromes with LSD.

Parameters
----------
)doc" LDPC_DOC_BATCH_SYNDROMES LDPC_DOC_NUM_THREADS LDPC_DOC_DETAILS LDPC_DOC_BATCH_LLRS LDPC_DOC_BIT_PACKED
    LDPC_DOC_BATCH_ROWS LDPC_DOC_ORDER0_RETURNS_DETAILS R"doc(
Notes
-----
)doc" LDPC_DOC_BATCH_BORROWED "\n" LDPC_DOC_ONE_DECODER_PER_THREAD;

// Standalone OSD-0 and LSD-0 share the same Python interface apart from solver
// options. Each traits struct supplies the solver keywords, option builder and
// docstrings so `bind_order0_decoder` can bind both classes.
template <typename T>
struct OsdBindingTraits {
    using Decoder = ldpc::OsdDecoder<T>;
    static std::string doc() { return osd_decoder_doc<T>(); }
    // Solver keywords sit between `channel_llrs` and
    // `repair_pool_budget_bytes`. `options` takes them in that order.
    static auto solver_args() { return std::make_tuple("refinement"_a = 0); }
    static ldpc::OsdOptions<T> options(int osd_refine) {
        ldpc::OsdOptions<T> options;
        options.osd_refine = osd_refine;
        return options;
    }
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("refinement",
                        [](const Decoder& self) { return self.options().osd_refine; },
                        "Maximum nullspace witnesses kept for refinement after "
                        "OSD-0. 0 runs only OSD-0.");
    }
    static inline const char* const kDecodeDoc = kOsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kOrder0DecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kOsdBatchDecodeDoc;
    static inline const char* const kBatchCorrectionDoc = kOrder0BatchDecodeCorrectionDoc;
};

template <typename T>
struct LsdBindingTraits {
    using Decoder = ldpc::LsdDecoder<T>;
    static std::string doc() { return lsd_decoder_doc<T>(); }
    static auto solver_args() {
        return std::make_tuple("bits_per_step"_a = 1,
                               "candidate_tie_shift"_a = 0,
                               "small_cluster_enum_max_bits"_a = 0,
                               "refinement"_a = 0);
    }
    static ldpc::LsdOptions<T> options(int bits_per_step,
                                       int candidate_tie_shift,
                                       int small_cluster_enum_max_bits,
                                       int lsd_refine) {
        ldpc::LsdOptions<T> options;
        options.bits_per_step = bits_per_step;
        options.candidate_tie_shift = candidate_tie_shift;
        options.small_cluster_enum_max_bits = small_cluster_enum_max_bits;
        options.lsd_refine = ldpc::checked_lsd_refine(lsd_refine);
        return options;
    }
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("bits_per_step",
                        [](const Decoder& self) { return self.options().bits_per_step; },
                        "Configured number of frontier bits admitted per LSD-0 "
                        "wavefront round.")
            .def_prop_ro("_candidate_tie_shift",
                         [](const Decoder& self) { return self.options().candidate_tie_shift; },
                         "Cyclic rank applied only when LSD-0 reliability "
                         "keys tie. 0 uses ascending global bit index.")
            .def_prop_ro("_small_cluster_enum_max_bits",
                         [](const Decoder& self) {
                             return static_cast<int>(self.options().small_cluster_enum_max_bits);
                         },
                         "Largest cluster size in bits that LSD-0 enumerates "
                         "exhaustively. 0 disables enumeration.")
            .def_prop_ro("refinement",
                         [](const Decoder& self) { return static_cast<int>(self.options().lsd_refine); },
                         "Maximum nullspace witnesses each LSD cluster keeps "
                         "for refinement after LSD-0. 0 runs only LSD-0.");
    }
    static inline const char* const kDecodeDoc = kLsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kOrder0DecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kLsdBatchDoc;
    static inline const char* const kBatchCorrectionDoc = kOrder0BatchDecodeCorrectionDoc;
};

// Bind `__init__`, deducing the solver arguments from `Traits::options`.
template <typename T, typename Traits, typename Options, typename... SolverArgs>
static void bind_order0_init(nb::class_<typename Traits::Decoder>& cls,
                             const char* doc, Options (*)(SolverArgs...)) {
    using DecoderT = typename Traits::Decoder;
    std::apply([&](const auto&... solver_args) {
        cls.def("__init__",
             [](DecoderT* self, nb::object pcm, nb::object channel_probs,
                nb::object channel_llrs, SolverArgs... solver,
                nb::object repair_pool_budget_bytes,
                nb::object logical_observables) {
                 if (!channel_probs.is_none() && !channel_llrs.is_none()) {
                     throw_value_error("Provide at most one of channel_probs or channel_llrs");
                 }
                 const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                 Options options = Traits::options(solver...);
                 options.repair_pool_budget_bytes =
                     repair_pool_budget_option(repair_pool_budget_bytes);
                 new (self) DecoderT(matrix, options);
                 ConstructedInstanceGuard<DecoderT> construction_guard(self);
                 if (!channel_probs.is_none()) {
                     const auto probs = channel_vector<T>(channel_probs, "channel_probs");
                     refuse_unweighable_refine_probs(probs, refine_witnesses(options));
                     self->set_channel_probs(probs);
                 } else if (!channel_llrs.is_none()) {
                     self->set_channel_llrs(channel_vector<T>(channel_llrs, "channel_llrs"));
                 }
                 install_logical_observables(self, logical_observables);
                 construction_guard.release();
             },
             "pcm"_a,
             nb::kw_only(),
             "channel_probs"_a = nb::none(),
             "channel_llrs"_a = nb::none(),
             solver_args...,
             "repair_pool_budget_bytes"_a = nb::none(),
             "logical_observables"_a = nb::none(),
             doc);
    }, Traits::solver_args());
}

// Return batch `llrs` as a contiguous array of T, reusing the caller's buffer
// when possible or converting once.
template <typename T>
static nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> llr_rows(nb::handle llrs, size_t bits) {
    const auto np = nb::module_::import_("numpy");
    nb::object block = np.attr("asarray")(llrs);
    const auto shape = nb::cast<std::vector<size_t>>(block.attr("shape"));
    if (shape.size() != 2 || shape[1] != bits) throw nb::value_error("llrs must have shape (shots, bit_count)");
    if (std::string_view("fiub").find(nb::cast<std::string>(block.attr("dtype").attr("kind"))) == std::string_view::npos) {
        nb::list rows;
        for (nb::handle row : block) rows.append(channel_vector<T>(row, "llrs"));
        block = std::move(rows);
    }
    return nb::cast<nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(
        np.attr("require")(block, sizeof(T) == sizeof(float) ? "float32" : "float64", "CA").attr("reshape")(shape[0], bits));
}

// Run batch decoding for logicals or corrections. With `details=True`, record
// whether each solve satisfied its syndrome.
template <typename T, typename DecoderT>
static nb::object order0_batch(DecoderT& self, const nb::object& syndromes, int num_threads,
                               bool logical, bool details, const nb::object& llrs, bool bit_packed = false) {
    check_num_threads(num_threads);
    decltype(llr_rows<T>(llrs, 0)) soft;
    if (!llrs.is_none()) soft = llr_rows<T>(llrs, bits_of(self));
    std::vector<uint8_t> satisfied;
    auto rows = decode_converted(self, syndromes, logical, bit_packed,
        [&](const BatchSyndromeInput& input, ldpc::detail::MutableRowsView out) {
            if (soft.is_valid() && soft.shape(0) != input.view.shots)
                throw std::invalid_argument("llrs must have shape (shots, bit_count)");
            if (details) satisfied.assign(input.view.shots, 0U);
            ldpc::detail::FlatBatchAccess::decode(
                self, input.view, out, num_threads, logical, input.binary_validated,
                details ? satisfied.data() : nullptr,
                soft.is_valid() ? std::span<const T>(soft.data(), soft.size()) : std::span<const T>());
        });
    ldpc_py::BatchDetails record;
    if (details) record.converged = nb::cast(bytes_to_ndarray(satisfied));
    return ldpc_py::batch_result(std::move(rows), details, std::move(record));
}

template <typename T, typename Traits>
static void bind_order0_decoder(nb::module_& m, const char* name) {
    using DecoderT = typename Traits::Decoder;
    std::string doc = Traits::doc();
    nb::class_<DecoderT> cls(m, name, doc.c_str());
    bind_order0_init<T, Traits>(cls, doc.c_str(), &Traits::options);
    // Passing `llrs=` solves with those reliabilities instead of the stored
    // channel priors. Omitting `llrs=` uses the stored priors.
    cls
        .def("decode",
             [](DecoderT& self, const RowArg<uint8_t>& syndrome, const std::optional<RowArg<T>>& llrs, int num_threads) {
                 check_num_threads(num_threads);
                 return released_row(&self, [&]() -> const std::vector<uint8_t>& {
                     const bool logical = predicts_observables(self);
                     if (llrs) return logical ? self.solve_logical(syndrome, *llrs) : self.solve(syndrome, *llrs);
                     return logical ? self.decode_logical(syndrome) : self.decode(syndrome);
                 });
             },
             "syndrome"_a, "llrs"_a = nb::none(), nb::kw_only(), "num_threads"_a = 0, Traits::kDecodeDoc)
        .def("decode_correction",
             [](DecoderT& self, const RowArg<uint8_t>& syndrome, const std::optional<RowArg<T>>& llrs, int num_threads) {
                 check_num_threads(num_threads);
                 return released_row(&self, [&]() -> const std::vector<uint8_t>& {
                     return llrs ? self.solve(syndrome, *llrs) : self.decode(syndrome);
                 });
             },
             "syndrome"_a, "llrs"_a = nb::none(), nb::kw_only(), "num_threads"_a = 0, Traits::kDecodeCorrectionDoc)
        .def("batch_decode",
             [](DecoderT& self, nb::object syndromes, int num_threads, bool details, nb::object llrs, bool bit_packed) {
                 return order0_batch<T>(self, syndromes, num_threads, predicts_observables(self), details, llrs, bit_packed);
             },
             nb::sig(ldpc_py::kSolverBatchDecodeSig),
             "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false, "llrs"_a = nb::none(),
             "bit_packed"_a = false, Traits::kBatchDoc)
        .def("batch_decode_correction",
             [](DecoderT& self, nb::object syndromes, int num_threads, bool details, nb::object llrs) {
                 return order0_batch<T>(self, syndromes, num_threads, false, details, llrs);
             },
             nb::sig(ldpc_py::kSolverBatchCorrectionSig),
             "syndromes"_a, nb::kw_only(), "num_threads"_a = 0,
             "details"_a = false, "llrs"_a = nb::none(), Traits::kBatchCorrectionDoc)
        .def("update_channel_probs", [](DecoderT& self, const ChannelArg<T>& given) {
                 const std::vector<T> probs = given.vector();
                 refuse_unweighable_refine_probs(probs, refine_witnesses(self.options()));
                 locked<DecoderT>(&DecoderT::set_channel_probs)(self, probs);
             },
             "channel_probs"_a, kDocUpdateChannelProbs)
        .def("update_llrs", &update_llrs<DecoderT, T>, "channel_llrs"_a, kDocUpdateLlrs)
        .def_prop_ro("bit_count", &DecoderT::bit_count)
        .def_prop_ro("check_count", &DecoderT::check_count)
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Work of the last call, as a dict of counts.")
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_satisfied))
        .def_prop_ro("has_logical_observables", &DecoderT::has_logical_observables)
        .def_prop_ro("logical_count", &DecoderT::logical_observable_count)
        .def_prop_ro("_batch_worker_pool_cap",
                     &DecoderT::batch_worker_pool_cap);
    Traits::bind_solver_readbacks(cls);
    bind_pool_readbacks(cls);
    bind_backend_request(cls);
    bind_float_precision_readbacks<T>(cls);
}
