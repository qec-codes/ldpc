// module/decoder_specs.inc
//
// Register concrete native decoders in kDecoderSpecs, export their metadata to
// Python through decoder_specs_metadata, and validate `backend=` in
// resolve_backend_request. CUDA bindings are included here before the table
// references their binder functions.
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

enum class DecoderScheduleSurface : std::uint8_t {
    None,
    Maintained,
    NativeDirect,
    EnsembleMinSum,
};

using DecoderBindFn = void (*)(nb::module_&, const char*);

#ifdef LDPC_HAS_CUDA
#include "../gpu/cuda_bindings.hpp"
#endif

// Describe one concrete C++ decoder bound with a leading underscore. From
// these entries Python builds the five public single decoders and the three
// private ensemble engines of Vibe, selected by `precision=`.
struct DecoderSpec final {
    const char* id;
    const char* bound_name;
    // Name the central Python class for this binding. Rows with the same
    // central name differ by `dtype`, forming the `precision=` lookup table.
    const char* central_name;
    const char* kind;
    const char* dtype;
    const char* implementation;
    const char* pipeline;
    const char* postprocess;
    DecoderScheduleSurface schedule_surface;
    bool report_supported_pairs;
    bool ensemble_shape;
    DecoderBindFn bind;
};

// Return the docstring section for the int16 or int8 direct lane.
template <typename T>
static const char* direct_lane_doc() {
    static_assert(std::is_same_v<T, std::int16_t> || std::is_same_v<T, std::int8_t>,
                  "unsupported direct BP lane");
    return std::is_same_v<T, std::int8_t> ? kBpSimdLaneDocI8 : kBpSimdLaneDocI16;
}

template <typename T>
static void bind_direct_bp_spec(nb::module_& m, const char* name) {
    bind_bp_simd_decoder<ldpc::BpSimdDecoder<T>>(m, name, direct_lane_doc<T>());
}

template <typename T>
static void bind_direct_osd_spec(nb::module_& m, const char* name) {
    bind_bp_simd_repair_decoder<T, BpSimdOsdBindingTraits<T>>(m, name, direct_lane_doc<T>());
}

template <typename T>
static void bind_direct_lsd_spec(nb::module_& m, const char* name) {
    bind_bp_simd_repair_decoder<T, BpSimdLsdBindingTraits<T>>(m, name, direct_lane_doc<T>());
}

// Bind each entry with a leading underscore and map `central_` to it in
// Python. No per-precision class name or CPU alias is exported publicly.
#define LDPC_PUBLIC_SPEC(id_, central_, kind_, dtype_, impl_, pipeline_, post_, surface_, pairs_, ensemble_, bind_) \
    {#id_, "_" #id_, central_, kind_, dtype_, impl_, pipeline_, post_, surface_, pairs_, ensemble_, bind_}

static constexpr DecoderSpec kDecoderSpecs[] = {
    LDPC_PUBLIC_SPEC(BpDecoderF32, "BpDecoder", "bp", "f32", "maintained", "bp", "",
                     DecoderScheduleSurface::Maintained, true, false, &bind_decoder<float>),
    LDPC_PUBLIC_SPEC(BpDecoderF64, "BpDecoder", "bp", "f64", "maintained", "bp", "",
                     DecoderScheduleSurface::Maintained, true, false, &bind_decoder<double>),
    LDPC_PUBLIC_SPEC(OsdDecoderF32, "OsdDecoder", "osd", "f32", "maintained", "", "osd_0",
                     DecoderScheduleSurface::None, false, false,
                     (&bind_order0_decoder<float, OsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(OsdDecoderF64, "OsdDecoder", "osd", "f64", "maintained", "", "osd_0",
                     DecoderScheduleSurface::None, false, false,
                     (&bind_order0_decoder<double, OsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(LsdDecoderF32, "LsdDecoder", "lsd", "f32", "maintained", "", "lsd_0",
                     DecoderScheduleSurface::None, false, false,
                     (&bind_order0_decoder<float, LsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(LsdDecoderF64, "LsdDecoder", "lsd", "f64", "maintained", "", "lsd_0",
                     DecoderScheduleSurface::None, false, false,
                     (&bind_order0_decoder<double, LsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(BpOsdDecoderF32, "BpOsdDecoder", "bp_osd", "f32", "maintained", "bp_osd", "osd_0",
                     DecoderScheduleSurface::Maintained, true, false,
                     (&bind_bp_repair_decoder<float, BpOsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(BpOsdDecoderF64, "BpOsdDecoder", "bp_osd", "f64", "maintained", "bp_osd", "osd_0",
                     DecoderScheduleSurface::Maintained, true, false,
                     (&bind_bp_repair_decoder<double, BpOsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(BpLsdDecoderF32, "BpLsdDecoder", "bp_lsd", "f32", "maintained", "bp_lsd", "lsd_0",
                     DecoderScheduleSurface::Maintained, true, false,
                     (&bind_bp_repair_decoder<float, BpLsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(BpLsdDecoderF64, "BpLsdDecoder", "bp_lsd", "f64", "maintained", "bp_lsd", "lsd_0",
                     DecoderScheduleSurface::Maintained, true, false,
                     (&bind_bp_repair_decoder<double, BpLsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(EnsembleBpDecoderF32, "EnsembleBpDecoder", "ensemble_bp", "f32", "ensemble", "bp", "",
                     DecoderScheduleSurface::EnsembleMinSum, false, true,
                     &bind_serial_schedule_ensemble<float>),
    LDPC_PUBLIC_SPEC(EnsembleBpDecoderF64, "EnsembleBpDecoder", "ensemble_bp", "f64", "ensemble", "bp", "",
                     DecoderScheduleSurface::EnsembleMinSum, false, true,
                     &bind_serial_schedule_ensemble<double>),
    LDPC_PUBLIC_SPEC(EnsembleBpLsdDecoderF32, "EnsembleBpLsdDecoder", "ensemble_bp_lsd", "f32", "ensemble",
                     "bp_lsd", "lsd_0", DecoderScheduleSurface::EnsembleMinSum, false, true,
                     (&bind_ensemble_pipeline<float, EnsembleLsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(EnsembleBpLsdDecoderF64, "EnsembleBpLsdDecoder", "ensemble_bp_lsd", "f64", "ensemble",
                     "bp_lsd", "lsd_0", DecoderScheduleSurface::EnsembleMinSum, false, true,
                     (&bind_ensemble_pipeline<double, EnsembleLsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(EnsembleBpOsdDecoderF32, "EnsembleBpOsdDecoder", "ensemble_bp_osd", "f32", "ensemble",
                     "bp_osd", "osd_0", DecoderScheduleSurface::EnsembleMinSum, false, true,
                     (&bind_ensemble_pipeline<float, EnsembleOsdBindingTraits<float>>)),
    LDPC_PUBLIC_SPEC(EnsembleBpOsdDecoderF64, "EnsembleBpOsdDecoder", "ensemble_bp_osd", "f64", "ensemble",
                     "bp_osd", "osd_0", DecoderScheduleSurface::EnsembleMinSum, false, true,
                     (&bind_ensemble_pipeline<double, EnsembleOsdBindingTraits<double>>)),
    LDPC_PUBLIC_SPEC(BpDecoderI16, "BpDecoder", "bp_simd", "i16", "native_direct", "bp", "",
                     DecoderScheduleSurface::NativeDirect, true, false, &bind_direct_bp_spec<std::int16_t>),
    // Register the opt-in int8 lane so callers can pass `precision='i8'` to
    // `BpDecoder`. It is qualified for throughput only (see kBpSimdLaneDocI8
    // and docs/options.md), so callers must request the precision explicitly.
    LDPC_PUBLIC_SPEC(BpDecoderI8, "BpDecoder", "bp_simd", "i8", "native_direct", "bp", "",
                     DecoderScheduleSurface::NativeDirect, true, false, &bind_direct_bp_spec<std::int8_t>),
    LDPC_PUBLIC_SPEC(BpOsdDecoderI16Simd, "BpOsdDecoder", "bp_osd_simd", "i16", "native_direct", "bp_osd",
                     "osd_0", DecoderScheduleSurface::NativeDirect, true, false,
                     &bind_direct_osd_spec<std::int16_t>),
    LDPC_PUBLIC_SPEC(BpOsdDecoderI8Simd, "BpOsdDecoder", "bp_osd_simd", "i8", "native_direct", "bp_osd",
                     "osd_0", DecoderScheduleSurface::NativeDirect, true, false,
                     &bind_direct_osd_spec<std::int8_t>),
    LDPC_PUBLIC_SPEC(BpLsdDecoderI16Simd, "BpLsdDecoder", "bp_lsd_simd", "i16", "native_direct", "bp_lsd",
                     "lsd_0", DecoderScheduleSurface::NativeDirect, true, false,
                     &bind_direct_lsd_spec<std::int16_t>),
    LDPC_PUBLIC_SPEC(BpLsdDecoderI8Simd, "BpLsdDecoder", "bp_lsd_simd", "i8", "native_direct", "bp_lsd",
                     "lsd_0", DecoderScheduleSurface::NativeDirect, true, false,
                     &bind_direct_lsd_spec<std::int8_t>),
};

#undef LDPC_PUBLIC_SPEC

static bool decoder_pair_supported(DecoderScheduleSurface surface,
                                   ldpc::BpSchedule schedule,
                                   ldpc::BpCheckUpdate update) {
    switch (surface) {
        case DecoderScheduleSurface::Maintained:
            return ldpc::bp_detail::BpExecutorCapabilities::maintained_scalar(
                schedule, update);
        case DecoderScheduleSurface::NativeDirect:
            return ldpc::bp_detail::BpExecutorCapabilities::native_direct(
                schedule, update);
        case DecoderScheduleSurface::EnsembleMinSum:
            return update == ldpc::BpCheckUpdate::MinSum &&
                   (schedule == ldpc::BpSchedule::SerialVerticalBitwise ||
                    schedule ==
                        ldpc::BpSchedule::SerialHorizontalCheckwise);
        case DecoderScheduleSurface::None:
            return false;
    }
    return false;
}

static const char* schedule_name(ldpc::BpSchedule schedule) {
    switch (schedule) {
        case ldpc::BpSchedule::Flooding:
            return "Flooding";
        case ldpc::BpSchedule::SingleScanFlooding:
            return "SingleScanFlooding";
        case ldpc::BpSchedule::SerialVerticalBitwise:
            return "SerialVerticalBitwise";
        case ldpc::BpSchedule::SerialHorizontalCheckwise:
            return "SerialHorizontalCheckwise";
    }
    return "";
}

static const char* check_update_name(ldpc::BpCheckUpdate update) {
    switch (update) {
        case ldpc::BpCheckUpdate::MinSum:
            return "MinSum";
        case ldpc::BpCheckUpdate::ProductSum:
            return "ProductSum";
        case ldpc::BpCheckUpdate::ProductSumProbabilityRatios:
            return "ProductSumProbabilityRatios";
    }
    return "";
}

static nb::dict ensemble_precision_metadata() {
    nb::dict formats;
    for (const auto precision : {ldpc::SerialEnsembleMessagePrecision::Float,
                                ldpc::SerialEnsembleMessagePrecision::Int16,
                                ldpc::SerialEnsembleMessagePrecision::Int8}) {
        const auto contract = ldpc::ensemble_detail::precision_capabilities(precision);
        const char* name = precision == ldpc::SerialEnsembleMessagePrecision::Int16 ? "Int16"
            : (precision == ldpc::SerialEnsembleMessagePrecision::Int8 ? "Int8" : "Float");
        nb::dict row;
        row["member_axis_rule"] = contract.allows_mixed_axes() ? "mixed_or_uniform" : "uniform";
        row["required_simd_mode"] = contract.requires_force() ? "Force" : "";
        const bool integer_store = precision != ldpc::SerialEnsembleMessagePrecision::Float;
        nb::list checks;
        checks.append("RoundBoundary");
        if (!integer_store) {
            checks.append("EveryLayer");
        }
        row["convergence_checks"] = checks;
        nb::dict reasons;
        reasons["member_axis_rule"] = contract.mixed_axes_reason;
        reasons["convergence_check"] =
            integer_store ? ldpc::ensemble_detail::kIntegerLayerCheckpointReason : "";
        row["unsupported_reasons"] = reasons;
        formats[name] = row;
    }
    return formats;
}

// Build CUDA rows from the predicates used by native BP/ensemble admission.
// Binding availability is distinct from hardware presence and qualification.
[[maybe_unused]] static nb::dict cuda_precision_metadata(ldpc::gpu::capability::Family family,
                                        const char* publication, int bits,
                                        const char* repair) {
    namespace cap = ldpc::gpu::capability;
    nb::dict row;
    row["publication_precision"] = publication;
    row["message_bits"] = bits;
    row["repair_precision"] = repair[0] ? publication : "";
    row["repair"] = repair;
    row["fractional_bits"] = bits ? nb::cast(std::make_pair(
        cap::minimum_fraction(bits), cap::maximum_fraction(bits))) : nb::none();
    row["mixed_axes"] = family == cap::Family::Ensemble && cap::mixed_axes_supported(bits);
    row["product_sum_requires_approximate_math"] = family == cap::Family::Bp && bits == 0;
    row["integer_flooding"] = bits != 0 && family == cap::Family::Bp &&
        cap::pair_supported(family, bits, ldpc::BpSchedule::Flooding, ldpc::BpCheckUpdate::MinSum) &&
        cap::pair_supported(family, bits, ldpc::BpSchedule::SingleScanFlooding, ldpc::BpCheckUpdate::MinSum);
    nb::list pairs;
    for (auto schedule : {ldpc::BpSchedule::Flooding, ldpc::BpSchedule::SingleScanFlooding,
                          ldpc::BpSchedule::SerialHorizontalCheckwise, ldpc::BpSchedule::SerialVerticalBitwise}) {
        nb::list updates;
        for (auto update : {ldpc::BpCheckUpdate::MinSum, ldpc::BpCheckUpdate::ProductSum,
                            ldpc::BpCheckUpdate::ProductSumProbabilityRatios})
            if (cap::pair_supported(family, bits, schedule, update))
                updates.append(check_update_name(update));
        if (nb::len(updates)) {
            nb::dict pair;
            pair["schedule"] = schedule_name(schedule);
            pair["check_updates"] = updates;
            pairs.append(pair);
        }
    }
    row["supported_pairs"] = pairs;
    return row;
}

static nb::list decoder_specs_metadata() {
    static constexpr ldpc::BpSchedule schedules[] = {
        ldpc::BpSchedule::Flooding,
        ldpc::BpSchedule::SingleScanFlooding,
        ldpc::BpSchedule::SerialVerticalBitwise,
        ldpc::BpSchedule::SerialHorizontalCheckwise,
    };
    static constexpr ldpc::BpCheckUpdate updates[] = {
        ldpc::BpCheckUpdate::MinSum,
        ldpc::BpCheckUpdate::ProductSum,
        ldpc::BpCheckUpdate::ProductSumProbabilityRatios,
    };
    nb::list rows;
    for (const DecoderSpec& spec : kDecoderSpecs) {
        nb::dict row;
        row["id"] = spec.id;
        row["bound_name"] = spec.bound_name;
#ifdef LDPC_HAS_CUDA
        if (std::string(spec.dtype) == "f32" || std::string(spec.dtype) == "f64") {
            row["cuda_bound_name"] = std::string(spec.bound_name) + "_cuda";
            namespace cap = ldpc::gpu::capability;
            const std::string kind(spec.kind);
            const auto family = kind == "osd" || kind == "lsd" ? cap::Family::Repair
                : spec.ensemble_shape ? cap::Family::Ensemble : cap::Family::Bp;
            nb::list precisions;
            nb::dict contracts;
            for (const int bits : {0, 16, 8}) {
                if (!cap::precision_supported(family, std::string(spec.dtype) == "f64", bits)) continue;
                const char* name = bits == 16 ? "i16" : bits == 8 ? "i8" : spec.dtype;
                precisions.append(name);
                contracts[name] = cuda_precision_metadata(family, spec.dtype, bits, spec.postprocess);
            }
            row["cuda_precisions"] = precisions;
            row["cuda_precision_rules"] = contracts;
        }
#endif
        row["central_name"] = spec.central_name;
        row["kind"] = spec.kind;
        row["dtype"] = spec.dtype;
        row["implementation"] = spec.implementation;
        row["pipeline"] = spec.pipeline;
        row["postprocess"] = spec.postprocess;
        nb::dict integer_bounds;
        if (std::string(spec.implementation) == "native_direct") {
            const int maximum = std::string(spec.dtype) == "i16"
                ? ldpc::BpSimdDecoder<std::int16_t>::kMaxFractionalBits
                : ldpc::BpSimdDecoder<std::int8_t>::kMaxFractionalBits;
            integer_bounds["frac_bits"] = nb::make_tuple(0, maximum);
        } else if (spec.ensemble_shape) {
            // Record the Int16 store's range. _fractional_bits_bands()
            // provides the Int8 store's [0, 6] range (shared with direct BP).
            integer_bounds["message_frac_bits"] = nb::make_tuple(
                ldpc::ensemble_simd::kFixedPointMinFracBits,
                ldpc::ensemble_simd::kFixedPointMaxFracBits);
        }
        row["integer_option_bounds"] = integer_bounds;
        // Read the default schedule from the C++ constructor constant so
        // Python does not duplicate it.
        row["default_schedule"] = schedule_name(ldpc::kDefaultBpSchedule);
        row["ensemble_precision_rules"] = spec.ensemble_shape ? ensemble_precision_metadata() : nb::dict();
        row["report_supported_pairs"] = spec.report_supported_pairs;
        row["ensemble_shape"] = spec.ensemble_shape;
        nb::list pairs;
        for (const auto schedule : schedules) {
            nb::list accepted_updates;
            for (const auto update : updates) {
                if (decoder_pair_supported(
                        spec.schedule_surface, schedule, update)) {
                    accepted_updates.append(check_update_name(update));
                }
            }
            if (nb::len(accepted_updates) != 0) {
                nb::dict pair;
                pair["schedule"] = schedule_name(schedule);
                pair["check_updates"] = accepted_updates;
                pairs.append(pair);
            }
        }
        row["supported_pairs"] = pairs;
        rows.append(row);
    }
    return rows;
}

// Resolve the `backend=` argument. The central decoder classes handle the
// keyword's spelling, default and rejection behaviour, while this function
// queries the native backend registry.
//
// `'auto'` returns the backend selected by the registry's route-aware policy
// for this build, CPU and LDPC_SIMD_BACKEND cap.
//
// An explicit backend acts as an upper bound on what the route policy may
// select, while keeping hardware capability checks. `'scalar'`, `'neon'` (the
// 128-bit cap) and `'avx2'` are always accepted because a process can always
// use a narrower backend than its hardware supports. `'avx512'` requires host
// support and is rejected if the CPU lacks it or if LDPC_SIMD_BACKEND is set
// narrower, with an error stating which check failed.
static std::string resolve_backend_request(const std::string& request) {
    ldpc::runtime::validate_process_simd_backend_cap();
    if (request == "auto") {
        return std::string(ldpc::bpsimd::active_simd_backend());
    }
    if (request != "scalar" && request != "neon" && request != "avx2" &&
        request != "avx512") {
        LDPC_THROW(
            "backend must be one of: 'auto', 'scalar', 'neon', 'avx2', "
            "'avx512'; got '" + request + "'");
    }
    if (request == "avx512") {
        const auto& cpu = ldpc::runtime::cpu_simd_capabilities();
        if (!(cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl)) {
            LDPC_THROW(
                "backend='avx512' is not available: this CPU does not provide "
                "AVX-512F/BW/DQ/VL with the operating system's vector state "
                "enabled. backend='auto' takes the registry's answer.");
        }
        if (!ldpc::runtime::process_simd_backend_allows(
                ldpc::runtime::CpuSimdBackend::Avx512)) {
            LDPC_THROW(
                "backend='avx512' exceeds this process's LDPC_SIMD_BACKEND "
                "cap ('" +
                std::string(ldpc::runtime::backend_name(
                    ldpc::runtime::process_simd_backend_cap())) +
                "'), which is an upper bound on every route. Raise the cap or "
                "use backend='auto'.");
        }
    }
    return request;
}
