// decoders/bp_simd_bindings.inc
//
// Bind the inter-frame SIMD BP integer decoders (BpSimdChannel, bp_simd_batch,
// bind_bp_simd_readbacks, bind_bp_simd_decoder) and their OSD and LSD
// pipelines (BpSimdOsdBindingTraits, BpSimdLsdBindingTraits,
// bind_bp_simd_repair_decoder), with their docstrings.
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

// ---------------------------------------------------------------------------
// Input checks, PCM ownership and NumPy output for inter-frame SIMD BP.
// Central classes use the int16 and int8 lanes. Each returned array owns its
// allocation.
// ---------------------------------------------------------------------------

struct BpSimdChannel {
    std::vector<double> values;
    bool is_llrs = false;
};

// When ``frac_bits`` is ``None`` (the default), pass kFracBitsFromSchedule so
// the native constructor uses the default for the lane and schedule.
//
// That sentinel is negative, so reject negative values here rather than let
// them trigger the default. The native constructor checks the upper bound.
static int resolved_frac_bits_kwarg(const std::optional<int>& frac_bits,
                                    int schedule_sentinel) {
    if (!frac_bits.has_value()) {
        return schedule_sentinel;
    }
    if (*frac_bits < 0) {
        LDPC_THROW(
            "frac_bits must be non-negative; omit the keyword to take the "
            "default of the precision and the schedule");
    }
    return *frac_bits;
}

static BpSimdChannel bp_simd_channel(const nb::object& channel_probs,
                                     const nb::object& channel_llrs) {
    validate_channel_args(channel_probs, channel_llrs);
    if (!channel_probs.is_none()) {
        return {channel_vector<double>(channel_probs, "channel_probs"), false};
    }
    return {channel_vector<double>(channel_llrs, "channel_llrs"), true};
}

// Decode a batch on an integer lane. With the GIL released, the engine writes
// rows and iteration counts into buffers that NumPy adopts. On a BP lane,
// proofs record BP convergence. A repair lane passes a proof buffer on every
// call so an unsatisfied shot returns a row instead of raising an error.
template <typename DecoderT>
static nb::object bp_simd_batch(DecoderT& self, const nb::object& syndromes, int num_threads, bool logical, bool details,
                                bool bit_packed) {
    const size_t width = row_width(self, logical);
    BatchSyndromeInput input;
    // Lanes read packed bits when loading each shot, without unpacking first.
    if (bit_packed) input.packed = read_packed_batch(syndromes, checks_of(self), width);
    else input = to_syndrome_view(syndromes, checks_of(self));
    const std::uint8_t* const rows = bit_packed ? input.packed.data : input.view.data;
    const size_t stride = bit_packed ? input.packed.stride : input.view.stride;
    const size_t shots = bit_packed ? input.packed.shots : input.view.shots;
    if (shots > static_cast<size_t>(std::numeric_limits<int>::max())) throw_value_error("batch output size overflow");
    BatchOutputBlock out(shots, width);
    auto iterations = alloc_output<int32_t>(shots);
    std::vector<uint8_t> proved;
    OwnerCall(&self).released([&] {
        uint8_t* proofs = nullptr;
        if (details || RouteRepairKind<DecoderT>::value != 0) {
            proved.assign(shots, 0U);
            proofs = proved.data();
        }
        ldpc::detail::FlatBatchAccess::with_binary_rows(self, input.view, input.binary_validated, [&] {
            ldpc::detail::DirectSimdBatchAccess::decode(self, rows, stride, bit_packed, shots, out.view().data,
                                                        iterations.get(), num_threads, logical, proofs);
        });
        // The engine negates unconverged iteration counts. Keep the unsigned
        // count.
        for (size_t shot = 0; shot < shots; ++shot) iterations[shot] = std::abs(iterations[shot]);
    });
    ldpc_py::BatchDetails record;
    if (details) {
        record.iterations = nb::cast(adopt_output<int32_t, Int32Vector>(std::move(iterations), {shots}));
        record.converged = nb::cast(bytes_to_ndarray(proved));
    }
    return ldpc_py::batch_result(out.adopt(bit_packed), details, std::move(record));
}

// Describe the fixed-point lane in each bound docstring.
static const char* kBpSimdLaneDocI16 = R"doc(
This is the `int16` fixed-point specialisation (default ``fractional_bits=5``).
Arithmetic runs on saturating 16-bit vector instructions, so the full
``+-32767`` range is usable with no degree-dependent headroom rule.
)doc";

static const char* kBpSimdLaneDocI8 = R"doc(
This is the int8 fixed-point specialisation. On direct BP,
``fractional_bits`` defaults to ``2`` (Q5.2) for ``SerialVerticalBitwise`` and
``1`` (Q6.1) for every other supported schedule. On BP+OSD and BP+LSD, it
defaults to ``2`` on every schedule. Passing an explicit value overrides the
default. Arithmetic uses saturating 8-bit vector instructions and the full
``+-127`` code range.

This format suits large batches. On serial schedules, posteriors saturate and
stay at the ceiling. Only ``precision='i8'`` selects it on the BP classes.
Compare failure rates with float32 on your own shots. No bound on the logical
error rate applies to every code. On the horizontal and flooding schedules,
``decode()`` processes the edges of one row in registers as int16 words
(sixteen per AVX2 register, eight per NEON register). The vertical schedule,
or a host without a usable vector kernel, uses the scalar route. ``explain()``
reports the route.

On direct BP, the posterior is sticky (frozen at its ceiling) on the
serial-horizontal and serial-vertical schedules, and not on flooding
schedules. The schedule fixes this at construction, and there is no
``sticky_posterior`` argument.
The freeze changes saturation behaviour and may change decisions and
iteration counts.
)doc";

// Document ``min_sum_normalization`` for the BP SIMD decoders, which all
// apply it through the same engine transform.
static const char* kBpSimdNormalizationParamDoc = R"doc(min_sum_normalization : float, default=1.0
    Normalised min-sum factor (the literature's ``alpha``) scaling every
    check-to-bit magnitude. Must lie in ``(0, 1]``. On integer lanes it is
    applied per check row as a rounding ``Q0.15`` fixed-point multiply, and the
    identity default ``1.0`` is detected up front so it costs nothing.
)doc";

static const char* kBpSimdCommonNotes = R"doc(
Notes
-----
The check-node rule is fixed at min-sum, optionally offset by
``min_sum_offset``, with a syndrome check every ``syndrome_check_interval``
iterations. There is no ``check_update`` argument. Use :class:`BpDecoder` for
product-sum.

Fixed-point specialisations hold channel priors, messages and posteriors as
integers with ``frac_bits`` fractional bits. Priors use the rank-preserving
quantiser. An exact zero stays zero, nonzero priors retain their sign, and
distinct priors of structurally identical nonzero-degree columns receive
distinct codes. Arithmetic saturates at the lane magnitude bound, reported
in LLR units as :attr:`_mag_limit`, and :attr:`log_prob_ratios` dequantises
the stored posterior back to floats.

Batch decoding uses inter-frame SIMD. One hardware vector holds one shot per
lane, and each lane loads the next pending shot as soon as its shot converges
or reaches ``max_iterations``, so no lane idles behind a straggler. The
backend is chosen at run time from those enabled in the build and supported by
the CPU. It uses AVX-512 when ``avx512f``, ``avx512bw``, ``avx512dq`` and
``avx512vl`` are present, else AVX2 when ``avx2``, ``fma`` and ``bmi2`` are
present, else a portable scalar engine. On AArch64 the only vector backend is
NEON (128-bit registers holding eight int16 or sixteen int8 shots).
``ldpc.simd_backend()`` reports the choice. All backends use identical
arithmetic, so results never depend on which backend ran. On the horizontal
and flooding schedules, single-shot calls process the edges of one row in
registers (sixteen words per AVX2 register, eight per NEON register). Every
other single-shot call, or a build or cap without those kernels, uses the
scalar engine. ``explain()`` reports that route, and both routes match the
corresponding batch row.

``LDPC_SIMD_BACKEND`` (``avx512`` or unset, ``avx2``, ``scalar`` or ``off``)
caps every CPU SIMD route in the process. ``neon`` is rejected. A decoder's
mode and call-shape policy may narrow that cap. No route exceeds it or runs
instructions the CPU lacks.

)doc" LDPC_DOC_ONE_DECODER_PER_THREAD;

// Build the docstring shared by each BP SIMD class and its __init__.
static std::string bp_simd_decoder_doc(const char* lane_doc, const char* precision) {
    std::string doc = std::string("\nBuilt by ``ldpc.BpDecoder(..., precision='")
        + precision + R"doc(')``,
whose docstring documents every keyword.

Run inter-frame SIMD min-sum belief propagation. ``BpDecoder`` sets
``frac_bits`` from ``fractional_bits=``, keeps ``quant_mag_bits`` at 0 (the
full lane width), and rejects both native names.
)doc";
    doc += lane_doc;
    doc += R"doc(
Parameters
----------
)doc";
    doc += kDocNativePcm;
    doc += R"doc(channel_probs : sequence of float, shape (bit_count,), optional
    Per-bit error probabilities, clamped into ``[1e-12, 0.5)``.
channel_llrs : sequence of float, shape (bit_count,), optional
    Per-bit channel LLRs, positive favouring 0. Give exactly one of the two.
max_iterations : int
    Maximum number of BP iterations. ``0`` skips message passing and records
    the channel hard decision and soft input as unconverged for a repair
    stage. An all-zero syndrome returns the converged zero correction only
    when every channel LLR is non-negative, and otherwise stays unconverged.
    Negative values are rejected.
frac_bits : int or None, default=None
    Fractional bits in the fixed-point lane, from 0 to 14 for int16 or 0 to 6
    for int8. ``None`` selects 5 for int16. For int8 it selects 2 on
    ``SerialVerticalBitwise`` and 1 on the other schedules. The central class
    exposes this setting as ``fractional_bits``.
min_sum_offset : float, default=0.0
    Non-negative offset subtracted from check-to-bit magnitudes.
syndrome_check_interval : int, default=1
    BP iterations between syndrome checks, at least 1.
quant_mag_bits : int, default=0
    Stored bit width including the sign bit. ``0`` uses the full lane width. A
    non-zero width must be from 2 to 16 for int16, or 2 to 8 for int8, giving
    a magnitude ceiling of ``2**(width-1)-1``. The central class keeps this at
    ``0``.
)doc";
    doc += kBpSimdNormalizationParamDoc;
    doc += R"doc(schedule : BpSchedule, default=BpSchedule.SerialHorizontalCheckwise
    Any of the four schedules. The two flooding schedules share one fused
    representation. Scalar, AVX2 and AVX-512 backends are bit-identical within
    one lane and configuration.
)doc";
    doc += kDocLogicalObservablesParam;
    doc += R"doc(
Raises
------
ValueError
    If neither or both of ``channel_probs`` and ``channel_llrs`` are given.
RuntimeError
    If a transform, a channel value or the channel length is out of range.
)doc";
    doc += kBpSimdCommonNotes;
    return doc;
}

static const char* kBpSimdDecodeDoc = R"doc(
Decode a single syndrome on the configured single-shot engine.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS R"doc(
Returns
-------
numpy.ndarray of uint8
    The logical observable row when ``logical_observables`` were given at
    construction, or the decoded bit estimates otherwise. ``decode_correction``
    always returns bit estimates. Inspect :attr:`converged` and
    :attr:`iter` for the outcome, and :attr:`log_prob_ratios` for the
    posterior.

Raises
------
ValueError
    If ``syndrome`` does not have ``check_count`` binary entries.
)doc";

static const char* kBpSimdDecodeCorrectionDoc = R"doc(
Decode one syndrome into its physical bit estimates, whether or not
``logical_observables`` were given.

The BP posterior, convergence flag and iteration count are the same as for
:meth:`decode`.

Parameters
----------
)doc" LDPC_DOC_SYNDROME LDPC_DOC_SINGLE_NUM_THREADS R"doc(
Raises
------
ValueError
    If ``syndrome`` does not have ``check_count`` binary entries.
)doc";

#define LDPC_DOC_BP_SIMD_BATCH_PARAMS \
    "syndromes : ndarray of uint8, shape (shots, check_count), or sequence of sequence of int\n" \
    "    One syndrome per shot. A 2-D C-contiguous ``uint8`` or ``bool`` array is\n" \
    "    decoded directly from its buffer. Other inputs are converted into a\n" \
    "    temporary buffer first.\n" \
    "num_threads : int, default=0\n" \
    "    Number of worker threads, at most one per core. ``0`` uses one per core\n" \
    "    available to OpenMP.\n" \
    LDPC_DOC_DETAILS
#define LDPC_DOC_BP_SIMD_BATCH_DETAILS \
    "details : BatchDetails\n" \
    "    Returned as the second tuple element when ``details=True``. ``iterations``\n" \
    "    gives the iteration where BP converged, or the iterations run if it did\n" \
    "    not, and ``converged`` records whether BP converged on each shot.\n"

static const char* kBpSimdBatchDecodeDoc = R"doc(
Decode a batch of syndromes through the inter-frame SIMD engine.

Parameters
----------
)doc" LDPC_DOC_BP_SIMD_BATCH_PARAMS LDPC_DOC_BIT_PACKED R"doc(
Returns
-------
decodings : ndarray of uint8
    One logical observable row per shot (width ``logical_count``) when
    ``logical_observables`` were given at construction, or one bit-estimate
    row per shot (width ``bit_count``) otherwise. With
    ``bit_packed=True`` a row of n values has ``ceil(n / 8)`` bytes.
)doc" LDPC_DOC_BP_SIMD_BATCH_DETAILS R"doc(
Notes
-----
Result buffers are allocated beforehand and filled in place by the engine.
The GIL is released only during decoding.
)doc";

static const char* kBpSimdBatchDecodeCorrectionDoc = R"doc(
Decode a batch of syndromes into physical bit estimates.

Parameters
----------
)doc" LDPC_DOC_BP_SIMD_BATCH_PARAMS R"doc(
Returns
-------
decodings : ndarray of uint8, shape (shots, bit_count)
    One bit-estimate row per shot, whether or not ``logical_observables``
    were given. With observables set, its logical projection matches
    :meth:`batch_decode`.
)doc" LDPC_DOC_BP_SIMD_BATCH_DETAILS;

static const char* kBpSimdConvergeDoc = R"doc(
Whether the most recent :meth:`decode` satisfied the syndrome.
)doc";

static const char* kBpSimdIterationsDoc = R"doc(
Number of iterations run by the most recent :meth:`decode` (unsigned; see
:attr:`converged` for the outcome).
)doc";

static const char* kBpSimdMagLimitDoc = R"doc(
Largest representable message magnitude in LLR units, after any
``quant_mag_bits`` narrowing. The per-edge messages, the check-to-bit store
and the two row minima all saturate here.

By default the posterior accumulator shares this ceiling, though two features
change how it accumulates:

* A wider accumulator ceiling raises the posterior limit to at least this
  bound while messages keep this bound.
* Sticky posterior saturation (default for int8 on serial schedules) freezes
  a posterior at its ceiling during accumulation.

Treat this attribute as the message bound.
)doc";

static const char* kBpSimdLogProbRatiosDoc = R"doc(
Dequantised posterior LLRs from the most recent :meth:`decode`, one per bit.
)doc";

static const char* kBpSimdQuantisedPriorsDoc = R"doc(
Channel priors stored by the kernel, one integer code per bit from the
rank-preserving quantiser within the lane's magnitude bound. Exact zeros stay
zero, nonzero priors keep their sign, and distinct priors on structurally
identical nonzero-degree columns get distinct codes.

This read-only property returns a copy. Mutating it has no effect.
)doc";

static const char* kBpSimdPosteriorMagMaxDoc = R"doc(
Saturation ceiling of the posterior accumulator on fixed-point lanes.

``0`` (the default) uses the message ceiling. Setting a larger value gives
extra range only to the accumulator, while messages, the check-to-bit store
and the two minima keep the message ceiling.

A non-zero value must be at least the message ceiling and fit in the lane.
For int8 messages with an int16 accumulator, use an int16 lane and set
``quant_mag_bits`` to the int8 width.

Like sticky posterior saturation, this setting can change decoded results.
Setting it updates the posterior ceiling in :attr:`quantization`.
``ldpc.QuantizationWarning`` is emitted only at construction.
)doc";

static const char* kBpSimdStickyPosteriorDoc = R"doc(
Whether sticky posterior saturation is active (int8 lane only). **This
defaults to ``True`` on the int8 lane** for the schedules that implement it,
``SerialHorizontalCheckwise`` (layered) and ``SerialVerticalBitwise`` (where
both the scalar reference and vector iteration freeze the vertical forward
accumulation chain). Flooding schedules do not implement the freeze and report
``False``.

Once ``|posterior|`` reaches the lane's magnitude ceiling, the accumulator
stays frozen there and later rows leave it unchanged. How long the freeze
lasts depends on the schedule's accumulator. On the layered schedule, the
posterior is updated in place across iterations, so a frozen value stays
frozen for the rest of the decode. On the serial-vertical schedule, each
iteration rebuilds the posterior from the quantised priors in a forward
accumulation chain, so the freeze applies within each chain. A saturated
running sum ignores later rows for the rest of that column's chain, and a
prior that quantises to the ceiling freezes every chain from its first row.
Check-node updates do not change on either schedule. Per-edge messages are
still written on every row, and later rows still read a frozen posterior. The
freeze is checked on the current value before each update. In
:attr:`quantization`, the route kind is ``BpFrozen`` when the freeze is on and
the schedule's usual kind when it is off. This property is read-only and is
fixed by the schedule at construction.

The int8 format suits large batches, and only ``precision='i8'`` selects it on
the BP classes. Unlike options that only select a kernel or executor, the
freeze alters how saturated posteriors accumulate and can change decoding
decisions. Fraction width and saturation behaviour give no bound on failure
rate or iteration count relative to float32. Compare accuracy and timing on
your own shots (see ``docs/quantization.md#choosing-a-format`` for measured
integer formats).
)doc";

// Bind the BP stage properties shared by the direct BP and BP+repair lanes.
template <typename DecoderT>
static void bind_bp_simd_readbacks(nb::class_<DecoderT>& cls) {
    using Access = ldpc::detail::DirectSimdBatchAccess;
    static constexpr auto stage = [](const DecoderT& self) -> const auto& { return route_readback::direct_stage(self); };
    bind_batch_workers(cls);
    cls.def_prop_ro("_batch_worker_retained_bytes", locked_copy<DecoderT>(&DecoderT::batch_worker_retained_bytes))
        .def_prop_ro("_batch_worker_retained_byte_ceiling", &DecoderT::batch_worker_retained_byte_ceiling)
        .def_prop_ro("_last_batch_nontrivial_shots", [](const DecoderT& self) {
            return OwnerCall(&self).released([&] { return Access::last_batch_nontrivial_shots(self); });
        })
        .def_prop_ro("_last_batch_native_vector_bytes", [](const DecoderT& self) {
            return OwnerCall(&self).released([&] { return Access::last_batch_native_vector_bytes(self); });
        })
        .def_prop_ro("_last_batch_native_backend", [](const DecoderT& self) {
            return OwnerCall(&self).released([&] { return Access::last_batch_native_backend(self); });
        })
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Counters from the last call, as a dict.")
        .def_prop_ro("max_iterations", [](const DecoderT& self) { return stage(self).get_max_iterations(); },
                     "BP iteration budget.")
        // Constructor options use the same property names as the float lanes.
        .def_prop_ro("schedule", &DecoderT::get_schedule, "Configured BP schedule.")
        .def_prop_ro("check_update", [](const DecoderT&) { return ldpc::BpCheckUpdate::MinSum; },
                     "Check-node update rule (always MinSum for integer messages).")
        .def_prop_ro("min_sum_normalization", [](const DecoderT& self) { return stage(self).get_min_sum_normalization(); },
                     kDocPropMinSumNormalization)
        .def_prop_ro("min_sum_offset", [](const DecoderT& self) { return stage(self).get_min_sum_offset(); },
                     kDocPropMinSumOffset)
        .def_prop_ro("_syndrome_check_interval",
                     [](const DecoderT& self) { return stage(self).get_syndrome_check_interval(); },
                     "BP iterations between syndrome checks.")
        .def_prop_ro("_mag_limit", [](const DecoderT& self) {
            return OwnerCall(&self).released([&] { return stage(self).get_mag_limit(); });
        }, kBpSimdMagLimitDoc)
        .def("update_llrs", &update_llrs<DecoderT, double>, "channel_llrs"_a, kDocUpdateLlrs);
    const auto report = [](const DecoderT& self) { return stage(self).quantization_report(); };
    quantization_readback::bind_quantization_readback<true>(cls, report);
    quantization_readback::bind_precision_readbacks<true>(cls, "", report);
    // Require set_backend_request on every class with SIMD BP routes.
    // bind_backend_request checks for that setter, so dropping it would make
    // backend='scalar' leave the vector kernels enabled.
    static_assert(requires(DecoderT& decoder) { decoder.set_backend_request("auto"); });
    bind_backend_request(cls);
}

template <typename Decoder>
static void bind_bp_simd_decoder(nb::module_& m, const char* name, const char* lane_doc) {
    const std::string doc = bp_simd_decoder_doc(
        lane_doc, std::is_same_v<typename Decoder::lane_type, std::int8_t> ? "i8" : "i16");
    auto cls = nb::class_<Decoder>(m, name, doc.c_str());

    cls.def("__init__",
            [](Decoder* self, nb::object pcm, nb::object channel_probs,
               nb::object channel_llrs, int max_iterations,
               std::optional<int> frac_bits,
               double min_sum_offset, int syndrome_check_interval,
               int quant_mag_bits, double min_sum_normalization,
               ldpc::BpSchedule schedule, nb::object logical_observables) {
                BpSimdChannel channel = bp_simd_channel(channel_probs, channel_llrs);
                const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                new (self) Decoder(matrix, channel.values, channel.is_llrs,
                                   max_iterations,
                                   resolved_frac_bits_kwarg(
                                       frac_bits,
                                       Decoder::kFracBitsFromSchedule),
                                   min_sum_offset,
                                   syndrome_check_interval, quant_mag_bits,
                                   min_sum_normalization, schedule);
                ConstructedInstanceGuard<Decoder> construction_guard(self);
                install_logical_observables(self, logical_observables);
                construction_guard.release();
            },
            nb::kw_only(),
            "pcm"_a,
            "channel_probs"_a = nb::none(),
            "channel_llrs"_a = nb::none(),
            "max_iterations"_a,
            "frac_bits"_a = nb::none(),
            "min_sum_offset"_a = 0.0,
            "syndrome_check_interval"_a = 1,
            "quant_mag_bits"_a = 0,
            "min_sum_normalization"_a = 1.0,
            "schedule"_a = ldpc::kDefaultBpSchedule,
            "logical_observables"_a = nb::none(),
            doc.c_str());

    bind_decode_pair(cls, kBpSimdDecodeDoc, kBpSimdDecodeCorrectionDoc);
    bind_batch_pair(cls, &bp_simd_batch<Decoder>, kBpSimdBatchDecodeDoc, kBpSimdBatchDecodeCorrectionDoc);
    bind_bp_simd_readbacks(cls);
    cls
        .def_prop_ro("_single_shot_backend", locked_copy<Decoder>(&Decoder::single_shot_backend),
                     "Backend used by the single-shot route.")
        .def_prop_ro("_single_shot_width", locked_copy<Decoder>(&Decoder::single_shot_width),
                     "Check-row edges processed per SIMD register in single-shot "
                     "calls, or 0 on the scalar route. int8 values use int16 "
                     "lanes.")
        .def_prop_ro("_single_shot_decline_reason",
                     locked_copy<Decoder>(&Decoder::single_shot_decline_reason),
                     "Stable reason why single-shot decoding uses the scalar "
                     "route, or empty when a vector kernel runs.")
        .def_prop_ro("_vertical_backend", locked_copy<Decoder>(&Decoder::vertical_backend),
                     "Planned serial-vertical batch kernel under the decoder "
                     "cap, or ``n/a`` on other schedules. Batches below the "
                     "crossover run shot by shot. ``explain(shots)`` reports "
                     "the route.")
        .def_prop_ro("has_logical_observables",
                     &Decoder::has_logical_observables,
                     "Whether a logical-observable matrix was supplied at "
                     "construction.")
        .def_prop_ro("logical_count", &Decoder::logical_observable_count,
                     "Number of configured logical observables, or zero.")
        .def_prop_ro("converged", locked_copy<Decoder>(&Decoder::last_converged), kBpSimdConvergeDoc)
        .def_prop_ro("iter", locked_copy<Decoder>(&Decoder::last_iters), kBpSimdIterationsDoc)
        .def_prop_ro("bit_count", &Decoder::get_bit_count, "Columns of the parity-check matrix.")
        .def_prop_ro("check_count", &Decoder::get_check_count, "Rows of the parity-check matrix.")
        .def("update_channel_probs", [](Decoder& self, const ChannelArg<double>& probs) {
                 locked<Decoder>(&Decoder::set_channel_probs)(self, probs.vector());
             },
             "channel_probs"_a, "Update channel probabilities.")
        // Return float32 (all lanes except f64). Dequantised codes are exact
        // in float32.
        .def_prop_ro("log_prob_ratios",
                     [](const Decoder& self) {
                         const auto llrs = OwnerCall(&self).released([&] { return self.decoding_llrs(); });
                         return floats_to_ndarray(std::vector<float>(llrs.begin(), llrs.end()));
                     },
                     nb::rv_policy::move, kBpSimdLogProbRatiosDoc);
    cls.def_prop_ro("_quantised_priors",
                    [](const Decoder& self) {
                        return OwnerCall(&self).released([&] {
                            const auto& codes = self.quantised_priors();
                            return std::vector<long long>(codes.begin(), codes.end());
                        });
                    },
                    kBpSimdQuantisedPriorsDoc)
       .def_prop_rw("_posterior_mag_max",
                    [](const Decoder& self) {
                        return OwnerCall(&self).released(
                            [&] { return static_cast<long long>(self.posterior_mag_max()); });
                    },
                    [](Decoder& self, long long ceiling) {
                        OwnerCall(&self).released([&] { self.set_posterior_mag_max(ceiling); });
                    },
                    kBpSimdPosteriorMagMaxDoc);
    if constexpr (std::is_same_v<typename Decoder::lane_type, std::int8_t>) {
        // Bind sticky posterior saturation on the int8 lane only. Freezing a
        // saturated accumulator can change decoded results, so expose it as a
        // property. The schedule fixes it at construction (on for the two
        // serial schedules, off otherwise).
        cls.def_prop_ro("_sticky_posterior",
                        [](const Decoder& self) {
                            return self.sticky_posterior();
                        },
                        kBpSimdStickyPosteriorDoc);
    }
}


// ---------------------------------------------------------------------------
// Composed inter-frame SIMD pipelines (BpSimdOsdDecoder<T>,
// BpSimdLsdDecoder<T>).
//
// These bindings match bind_bp_simd_decoder above. They share the keyword-only
// constructor layout, ConstructedInstanceGuard, and bp_simd_batch (accepting
// and rejecting the same batch_decode inputs as direct BP). Only the repair
// options differ.
//
// All three families pass bit-packed rows through bp_simd_batch directly to
// the lanes.
// ---------------------------------------------------------------------------

static const char* kBpSimdSatisfiedDoc =
    "Whether the last single-shot decode satisfied the syndrome. ``True`` "
    "when BP converged, otherwise the OSD or LSD repair stage's result.";
static const char* kBpSimdBpConvergeDoc =
    "Whether the BP stage converged on the last single-shot decode, "
    "regardless of the repair stage.";
static const char* kBpSimdPipelineIterationsDoc =
    "BP iterations run on the last single-shot decode.";

// Format the opening line of a composed SIMD class docstring with its central
// class and precision.
template <typename T>
static std::string bp_simd_lane_title(const char* central) {
    const char* precision = std::is_same_v<T, std::int16_t> ? "i16" : "i8";
    return std::string("Built by ``ldpc.") + central + "(..., precision='"
        + precision + "')``,\nwhose docstring documents every keyword.\n\n";
}

// Define the constructor parameter text that bind_bp_simd_repair_decoder
// places before and after each trait's kSolverParameters.
static constexpr const char* kBpSimdRepairParametersHead = R"doc(
Parameters
----------
pcm : PCM or array-like, shape (check_count, bit_count)
    Binary parity-check matrix. Duplicate sparse entries add modulo two.
    The matrix is copied, so later edits to the input do not affect the decoder.
channel_probs : sequence of float, shape (bit_count,), optional
    Finite channel probabilities, clamped into ``[1e-12, 0.5)``.
channel_llrs : sequence of float, shape (bit_count,), optional
    Finite channel LLRs, positive favouring 0. Give exactly one of
    ``channel_probs`` and ``channel_llrs``.
max_iterations : int
    Maximum number of BP iterations (non-negative). ``0`` skips BP and runs
    repair directly unless the zero-syndrome shortcut solves the shot.
frac_bits : int or None, default=None
    Fractional bits in the fixed-point lane, from 0 to 14 for int16 or 0 to 6
    for int8. ``None`` selects 5 for int16 and 2 for int8 on every schedule.
    The central class exposes this setting as ``fractional_bits``.
min_sum_offset : float, default=0.0
    Non-negative finite check-message offset. A positive offset must remain
    nonzero after quantisation, and its stored code saturates at the ceiling.
syndrome_check_interval : int, default=1
    Positive number of BP iterations between convergence checks.
quant_mag_bits : int, default=0
    Stored bit width including the sign bit. ``0`` uses the full lane width. A
    non-zero width must be from 2 to 16 for int16, or 2 to 8 for int8, giving
    a magnitude ceiling of ``2**(width-1)-1``. The central class keeps this at
    ``0``.
min_sum_normalization : float, default=1.0
    Finite check-message scale in ``(0, 1]``.
)doc";
static constexpr const char* kBpSimdRepairParametersTail = R"doc(schedule : BpSchedule, default=BpSchedule.SerialHorizontalCheckwise
    BP schedule. The two flooding schedules share one fused representation.
llr_history : LlrHistoryMode, default=LlrHistoryMode.Final
    BP posteriors passed to the repair stage when BP fails. ``Final`` passes
    the last round's values. ``RoundMinimum`` tracks each bit's minimum
    posterior code across completed rounds and passes its dequantised value
    plus the channel prior's quantisation residual. Batch streams,
    single-shot kernels and scalar references all update this minimum in
    their round loop.
logical_observables : PCM or array-like, shape (logical_count, bit_count), optional
    Non-empty logical projection matrix with the same column basis as ``pcm``.
    When given, ``decode`` and ``batch_decode`` return logical rows, and
    ``decode_correction`` and ``batch_decode_correction`` return corrections.

Notes
-----
The BP store uses this class's int16 or int8 lane. Repair arithmetic uses C++
``double``, and ``log_prob_ratios`` returns a float32 copy of the BP soft row.
)doc";

// Direct SIMD BP+OSD and BP+LSD share the same Python interface except for
// their repair solver. Each traits struct supplies the class description,
// solver keywords (placed after `min_sum_normalization`), options and
// docstrings for `bind_bp_simd_repair_decoder`.
template <typename T>
struct BpSimdOsdBindingTraits {
    using Decoder = ldpc::BpSimdOsdDecoder<T>;
    static constexpr const char* kCentral = "BpOsdDecoder";
    static constexpr const char* kDescription =
        "Run inter-frame SIMD min-sum BP with OSD-0 repair.\n\n"
        "When BP converges, its result is used. Otherwise OSD-0 repairs the "
        "shot from BP's posterior LLRs, with refinement when ``refinement`` "
        "is positive. It uses the same OSD stage as floating-point "
        "BpOsdDecoder, so identical posteriors and channel give the same "
        "correction.\n";
    static constexpr const char* kSolverParameters = R"doc(refinement : int, default=0
    Number of nullspace witnesses for OSD-0 refinement, in [0, 1024]. 0 runs
    only OSD-0. A positive W builds up to W witnesses from the 4W lowest-LLR
    free columns and their OSD-0 pivot bits. Greedy local descent toggles
    witnesses to lower the correction's prior weight, using the input channel
    priors in double rather than the quantised BP store. The syndrome stays
    satisfied, the weight never exceeds OSD-0's, and OSD-0's result is kept
    when no toggle helps. It changes decoded bits.
)doc";
    static auto solver_args() { return std::make_tuple("refinement"_a = 0); }
    static ldpc::OsdOptions<double> options(int osd_refine) {
        ldpc::OsdOptions<double> options;
        options.osd_refine = osd_refine;
        return options;
    }
    static inline const char* const kDecodeDoc = kBpOsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kBpRepairDecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kBpOsdBatchDecodeDoc;
    static inline const char* const kBatchCorrectionDoc = kBpRepairBatchDecodeCorrectionDoc;
    static constexpr const char* kSolverOrder = "OSD-0";
    static constexpr const char* kInvocationsName = "osd_invocations";
    static constexpr auto kInvocations = &Decoder::osd_invocations;
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("refinement",
                        [](const Decoder& self) { return self.osd_options().osd_refine; },
                        "Nullspace witnesses configured for OSD-0 refinement "
                        "(0 runs only OSD-0).");
    }
};

template <typename T>
struct BpSimdLsdBindingTraits {
    using Decoder = ldpc::BpSimdLsdDecoder<T>;
    static constexpr const char* kCentral = "BpLsdDecoder";
    static constexpr const char* kDescription =
        "Run inter-frame SIMD min-sum BP with LSD-0 repair.\n\n"
        "When BP converges, its result is used. Otherwise LSD-0 repairs the "
        "shot from BP's posterior LLRs, with refinement when ``refinement`` "
        "is positive. It uses the same LSD stage as floating-point "
        "BpLsdDecoder, so identical posteriors and channel give the same "
        "correction.\n\n"
        "Each repair runs serial LSD-0 (with refinement when ``refinement`` "
        "is positive). Batch calls parallelise across shots.\n";
    static constexpr const char* kSolverParameters = R"doc(bits_per_step : int, default=1
    Positive maximum number of frontier bits selected per cluster and
    wavefront round.
refinement : int, default=0
    Nullspace witnesses an LSD cluster keeps for LSD-0 refinement, in
    [0, 1024]. 0 runs only LSD-0. A positive count grows any cluster whose
    order-0 solution has high prior weight (from the input channel priors in
    double rather than the quantised BP store) until it holds that many
    witnesses, then toggles witnesses to lower the prior weight. The syndrome
    stays satisfied and the weight never exceeds order 0. It changes decoded
    bits.
)doc";
    static auto solver_args() {
        return std::make_tuple("bits_per_step"_a = 1, "refinement"_a = 0);
    }
    static ldpc::LsdOptions<double> options(int bits_per_step, int lsd_refine) {
        ldpc::LsdOptions<double> options;
        options.bits_per_step = bits_per_step;
        options.lsd_refine = ldpc::checked_lsd_refine(lsd_refine);
        return options;
    }
    static inline const char* const kDecodeDoc = kBpLsdDecodeDoc;
    static inline const char* const kDecodeCorrectionDoc = kBpRepairDecodeCorrectionDoc;
    static inline const char* const kBatchDoc = kBpLsdBatchDecodeDoc;
    static inline const char* const kBatchCorrectionDoc = kBpRepairBatchDecodeCorrectionDoc;
    static constexpr const char* kSolverOrder = "LSD-0";
    static constexpr const char* kInvocationsName = "lsd_invocations";
    static constexpr auto kInvocations = &Decoder::lsd_invocations;
    // Bind read-only properties for the two configured LSD-0 options.
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        cls.def_prop_ro("bits_per_step",
                        [](const Decoder& self) { return self.lsd_options().bits_per_step; },
                        "Configured LSD-0 frontier width, the maximum number of "
                        "signed-LLR frontier bits snapshotted per cluster and "
                        "wavefront round.")
            .def_prop_ro("refinement",
                         [](const Decoder& self) { return static_cast<int>(self.lsd_options().lsd_refine); },
                         "Nullspace witnesses configured per LSD cluster for "
                         "LSD-0 refinement (0 runs only LSD-0).");
    }
};

// Return the configured refinement witness count from OSD or LSD options.
template <typename DecoderT>
static int bp_simd_refine(const DecoderT& self) {
    if constexpr (requires { self.osd_options(); }) return self.osd_options().osd_refine;
    else return static_cast<int>(self.lsd_options().lsd_refine);
}

// Bind __init__ with `frac_bits`, `quant_mag_bits` and the solver keywords
// deduced from `Options (*)(SolverArgs...)`.
template <typename T, typename Traits, typename Options, typename... SolverArgs>
static void bind_bp_simd_repair_init(nb::class_<typename Traits::Decoder>& cls,
                                     const char* doc, Options (*)(SolverArgs...)) {
    using DecoderT = typename Traits::Decoder;
    std::apply([&](const auto&... solver_args) {
        cls.def("__init__",
            [](DecoderT* self, nb::object pcm, nb::object channel_probs,
               nb::object channel_llrs, int max_iterations,
               std::optional<int> frac_bits,
               double min_sum_offset, int syndrome_check_interval,
               int quant_mag_bits, double min_sum_normalization,
               SolverArgs... solver,
               ldpc::BpSchedule schedule, ldpc::LlrHistoryMode llr_history,
               nb::object logical_observables) {
                BpSimdChannel channel = bp_simd_channel(channel_probs, channel_llrs);
                const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                Options options = Traits::options(solver...);
                // Validate refinement priors first, matching the float lanes.
                if (!channel.is_llrs) refuse_unweighable_refine_probs(channel.values, refine_witnesses(options));
                new (self) DecoderT(matrix, channel.values, channel.is_llrs,
                                    max_iterations,
                                    resolved_frac_bits_kwarg(
                                        frac_bits,
                                        ldpc::BpSimdDecoder<T>::
                                            kFracBitsFromSchedule),
                                    min_sum_offset,
                                    syndrome_check_interval, quant_mag_bits,
                                    min_sum_normalization, options, schedule,
                                    llr_history);
                ConstructedInstanceGuard<DecoderT> construction_guard(self);
                install_logical_observables(self, logical_observables);
                construction_guard.release();
            },
            nb::kw_only(),
            "pcm"_a,
            "channel_probs"_a = nb::none(),
            "channel_llrs"_a = nb::none(),
            "max_iterations"_a,
            "frac_bits"_a = nb::none(),
            "min_sum_offset"_a = 0.0,
            "syndrome_check_interval"_a = 1,
            "quant_mag_bits"_a = 0,
            "min_sum_normalization"_a = 1.0,
            solver_args...,
            "schedule"_a = ldpc::kDefaultBpSchedule,
            "llr_history"_a = ldpc::LlrHistoryMode::Final,
            "logical_observables"_a = nb::none(),
            doc);
    }, Traits::solver_args());
}

template <typename T, typename Traits>
static void bind_bp_simd_repair_decoder(nb::module_& m, const char* name,
                                        const char* lane_doc) {
    using DecoderT = typename Traits::Decoder;
    const std::string doc =
        bp_simd_lane_title<T>(Traits::kCentral) + std::string(Traits::kDescription) +
        kBpSimdRepairParametersHead + Traits::kSolverParameters + kBpSimdRepairParametersTail +
        lane_doc;
    auto cls = nb::class_<DecoderT>(m, name, doc.c_str());
    bind_bp_simd_repair_init<T, Traits>(cls, doc.c_str(), &Traits::options);
    bind_decode_pair(cls, Traits::kDecodeDoc, Traits::kDecodeCorrectionDoc);
    bind_batch_pair(cls, &bp_simd_batch<DecoderT>, Traits::kBatchDoc, Traits::kBatchCorrectionDoc);
    bind_bp_simd_readbacks(cls);
    bind_repair_budget(cls);
    bind_llr_history(cls, "BP posterior passed to repair when BP fails ('final' or "
                          "'round_minimum').");
    cls
        .def_prop_ro("bit_count", &DecoderT::bit_count)
        .def_prop_ro("check_count", &DecoderT::check_count)
        .def_prop_ro("has_logical_observables", &DecoderT::has_logical_observables)
        .def_prop_ro("logical_count", &DecoderT::logical_observable_count)
        .def_prop_ro("last_batch_bp_failed_shots",
                     locked_copy<DecoderT>(&DecoderT::last_batch_bp_failed_shots),
                     "Shots in the last batch where BP failed, recorded "
                     "without statistics and even if repair later raises.")
        .def_prop_ro("_single_shot_backend", locked_copy<DecoderT>(&DecoderT::single_shot_backend),
                     "Backend used by the BP stage's single-shot route.")
        .def_prop_ro("_vertical_backend", locked_copy<DecoderT>(&DecoderT::vertical_backend),
                     "Planned serial-vertical BP batch kernel under the "
                     "decoder cap, or ``n/a`` on other schedules. Batches "
                     "below the crossover run shot by shot. ``explain(shots)`` "
                     "reports the route.")
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_converged), kBpSimdSatisfiedDoc)
        .def_prop_ro("bp_converged", locked_copy<DecoderT>(&DecoderT::last_bp_converged), kBpSimdBpConvergeDoc)
        .def_prop_ro("iter", locked_copy<DecoderT>(&DecoderT::last_iters),
                     kBpSimdPipelineIterationsDoc)
        .def_prop_ro(Traits::kInvocationsName, locked_copy<DecoderT>(Traits::kInvocations),
                     repair_invocations_doc(Traits::kSolverOrder).c_str())
        .def("update_channel_probs", [](DecoderT& self, const ChannelArg<double>& given) {
                 const std::vector<double> probs = given.vector();
                 refuse_unweighable_refine_probs(probs, bp_simd_refine(self));
                 locked<DecoderT>(&DecoderT::update_channel_probs)(self, probs);
             },
             "channel_probs"_a, kDocRepairUpdateChannelProbs)
        // Return float32 (all lanes except f64). Dequantised codes are exact
        // in float32.
        .def_prop_ro("log_prob_ratios", [](const DecoderT& self) {
            const auto llrs = OwnerCall(&self).released([&] { return self.published_posterior(); });
            return floats_to_ndarray(std::vector<float>(llrs.begin(), llrs.end()));
        }, nb::rv_policy::move, kDocRepairLogProbRatios);
    Traits::bind_solver_readbacks(cls);
}
