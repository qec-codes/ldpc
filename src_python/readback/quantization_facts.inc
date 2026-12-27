// readback/quantization_facts.inc
//
// Free functions and docstrings that compute quantisation facts without
// constructing a decoder (quantization_inputs, lane_quantization_report,
// quantization_report_free and fractional_bits_bands).
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

// ---------------------------------------------------------------------------
// The free functions below apply the same configuration rules as the integer
// lanes (BpSimdDecoder<T> prior conversion, format validation, transform codes
// and rank-preserving quantiser). They return the same report that a lane with
// those settings holds. The ensemble stores use the same rules at their
// fractional-bit counts.
// ---------------------------------------------------------------------------

static const char* kQuantizationInputsDoc = R"doc(Compute quantisation inputs independent of fractional_bits.

Parameters
----------
pcm : array_like or PCM, shape (checks, bits)
    Check matrix of the graph.
channel_probs : sequence of float, optional
    Per-bit error probabilities, clamped to ``[1e-12, 0.5)`` and converted
    with the integer lanes' ``log((1 - p) / p)`` rule.
channel_llrs : sequence of float, optional
    Per-bit LLRs. Pass ``channel_probs`` or ``channel_llrs`` (exactly one).

Returns
-------
dict
    ``count``, ``exact_zero``, ``distinct``, ``max_abs``,
    ``min_abs_nonzero``, ``max_col_degree``, ``max_row_degree``,
    ``col_degree_histogram``, ``max_group_distinct`` (the largest
    distinct-prior count in a group of identical columns) and
    ``first_iteration_bound`` (max over columns of ``|L_v|`` plus, per incident
    check, the smallest other ``|L_u|``).)doc";

static const char* kQuantizationReportDoc = R"doc(Build the quantisation report that an integer BP-family owner would hold.

Applies the integer-lane rules for prior conversion, Q-format and transform
validation, and quantisation (rank-preserving by default, or nearest-value
when ``rank_preserving=False``). Returns facts only.

Parameters
----------
pcm : array_like or PCM, shape (checks, bits)
    Check matrix of the graph.
channel_probs : sequence of float, optional
    Per-bit error probabilities, clamped to ``[1e-12, 0.5)``.
channel_llrs : sequence of float, optional
    Per-bit LLRs. Pass ``channel_probs`` or ``channel_llrs`` (exactly one).
precision : {'i8', 'i16', 'i32'}
    Integer container type of the lane.
fractional_bits : int
    Number of fractional bits to report.
quant_magnitude_bits : int, default=0
    Narrowed message width (the lanes' ``quant_mag_bits``). 0 keeps the
    container ceiling.
route_kind : {'BpInPlace', 'BpFrozen', 'BpRecomputed', 'SectorLocal', 'Unmodelled'}
    Route kind recorded in the report.
posterior_ceiling : int, default=0
    Wide posterior accumulator ceiling in codes, or 0 for the message ceiling.
min_sum_offset, min_sum_normalization, min_sum_clamp : float
    Min-sum transform parameters, reported in codes. Only the Int16 ensemble
    store uses ``min_sum_clamp``. Positive clamps are rejected for ``'i8'``
    and ``'i32'``.
rank_preserving : bool, default=True
    Use the rank-preserving quantiser, as every lane and store does.

Returns
-------
dict
    Report matching the ``quantization`` dict of integer owners.

Raises
------
ValueError
    If ``fractional_bits`` or a transform value is out of range, the channel
    length mismatches ``pcm``, or a group of identical columns has more
    distinct priors than available codes.)doc";

static const char* kFractionalBitsBandsDoc = R"doc(Return the allowed fractional-bit range for each integer owner kind.

Registry rows come from ``integer_option_bounds`` in ``_decoder_specs()``
(using the repair lane's default for int8 BP+OSD-0 and BP+LSD-0). Rows for
owners outside the registry (the repair lane, the Int8 ensemble store, sector
local state and CUDA int16 messages) come from their validator constants.

Returns
-------
list of dict
    One dict per (owner, precision) with keys ``owner``, ``bound_name``
    (``None`` outside the registry), ``precision``, ``keyword``, ``band``
    (inclusive ``(low, high)``), ``default`` and ``default_vertical``
    (defaults when the keyword is omitted on horizontal or other schedules and
    on vertical schedules) and ``source``.)doc";

static BpSimdChannel quantization_channel(const ldpc::PCM& pcm,
                                          const nb::object& channel_probs,
                                          const nb::object& channel_llrs) {
    BpSimdChannel channel = bp_simd_channel(channel_probs, channel_llrs);
    if (static_cast<int>(channel.values.size()) != pcm.bit_count) {
        throw_value_error("channel size does not match bit_count");
    }
    return channel;
}

static nb::dict quantization_inputs(const nb::object& pcm, const nb::object& channel_probs,
                                    const nb::object& channel_llrs) {
    const ldpc::PCM graph = pcm_from_arraylike(pcm);
    const BpSimdChannel channel = quantization_channel(graph, channel_probs, channel_llrs);
    std::vector<double> llrs(channel.values.size());
    try {
        for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
            llrs[bit] = ldpc::BpSimdDecoder<std::int16_t>::channel_prior_llr(
                channel.values[bit], channel.is_llrs);
        }
    } catch (const std::runtime_error& error) {
        throw_value_error(error.what());
    }
    return quantization_readback::inputs_dict(ldpc::quantization::make_quantization_inputs(
        graph.check_count, graph.bit_count, graph.csr_ptr, graph.csr_ind, llrs));
}

template <typename T>
static nb::dict lane_quantization_report(const ldpc::PCM& pcm, const BpSimdChannel& channel,
                                         int fractional_bits, int quant_magnitude_bits,
                                         ldpc::quantization::QuantizationRouteKind kind,
                                         long long posterior_ceiling, double min_sum_offset,
                                         double min_sum_normalization, double min_sum_clamp,
                                         bool rank_preserving) {
    using Lane = ldpc::BpSimdDecoder<T>;
    Lane::validate_fixed_point_format(fractional_bits, quant_magnitude_bits);
    Lane::validate_min_sum_transform(min_sum_offset, min_sum_normalization);
    if (!std::isfinite(min_sum_clamp) || min_sum_clamp < 0.0) {
        throw_value_error("min_sum_clamp must be finite and non-negative");
    }
    std::vector<double> llrs(channel.values.size());
    for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
        llrs[bit] = Lane::channel_prior_llr(channel.values[bit], channel.is_llrs);
    }
    const T mag_max = Lane::magnitude_ceiling(quant_magnitude_bits);
    const int32_t norm_q15 = Lane::normalization_code(min_sum_normalization);
    const T offset_q = Lane::offset_code(min_sum_offset, fractional_bits, mag_max);
    std::vector<T> codes;
    ldpc::quantization::QuantizationReport report = Lane::quantise_channel_priors(
        pcm, llrs, fractional_bits, mag_max, offset_q, norm_q15, codes, rank_preserving);
    // Only the Int16 store uses min_sum_clamp. Int8 stores and lanes do not.
    if (min_sum_clamp > 0.0) {
        if constexpr (std::is_same_v<T, std::int16_t>) {
            report.transform.clamp = ldpc::ensemble_simd::fixed_point_quantize_clamp(
                min_sum_clamp, fractional_bits);
        } else {
            throw_value_error("min_sum_clamp is read by the Int16 ensemble store only");
        }
    }
    report.route_kind = kind;
    if (posterior_ceiling != 0) {
        if (posterior_ceiling < static_cast<long long>(mag_max) ||
            posterior_ceiling > static_cast<long long>(ldpc::bpsimd::LaneTraits<T>::type_mag_max())) {
            throw_value_error("posterior_ceiling must be 0 or between the message ceiling and "
                              "the lane's type ceiling");
        }
        report.posterior_codes = posterior_ceiling;
        report.posterior_ceiling = static_cast<double>(posterior_ceiling) * report.step;
    }
    return quantization_readback::report_dict(report);
}

static nb::dict quantization_report_free(const nb::object& pcm, const nb::object& channel_probs,
                                         const nb::object& channel_llrs, const std::string& precision,
                                         int fractional_bits, int quant_magnitude_bits,
                                         const std::string& route_kind, long long posterior_ceiling,
                                         double min_sum_offset, double min_sum_normalization,
                                         double min_sum_clamp, bool rank_preserving) {
    const ldpc::PCM graph = pcm_from_arraylike(pcm);
    const BpSimdChannel channel = quantization_channel(graph, channel_probs, channel_llrs);
    const auto kind = quantization_readback::parse_route_kind(route_kind);
    try {
        if (precision == "i8") {
            return lane_quantization_report<std::int8_t>(graph, channel, fractional_bits,
                quant_magnitude_bits, kind, posterior_ceiling, min_sum_offset,
                min_sum_normalization, min_sum_clamp, rank_preserving);
        }
        if (precision == "i16") {
            return lane_quantization_report<std::int16_t>(graph, channel, fractional_bits,
                quant_magnitude_bits, kind, posterior_ceiling, min_sum_offset,
                min_sum_normalization, min_sum_clamp, rank_preserving);
        }
        if (precision == "i32") {
            return lane_quantization_report<std::int32_t>(graph, channel, fractional_bits,
                quant_magnitude_bits, kind, posterior_ceiling, min_sum_offset,
                min_sum_normalization, min_sum_clamp, rank_preserving);
        }
    } catch (const std::runtime_error& error) {
        throw_value_error(error.what());
    }
    throw_value_error("precision must be 'i8', 'i16' or 'i32'");
}

static nb::list fractional_bits_bands() {
    nb::list rows;
    const auto add = [&rows](const char* owner, nb::object bound_name, const char* precision,
                             const char* keyword, int low, int high, int fallback,
                             int fallback_vertical, const char* source) {
        nb::dict row;
        row["owner"] = owner;
        row["bound_name"] = bound_name;
        row["precision"] = precision;
        row["keyword"] = keyword;
        row["band"] = nb::make_tuple(low, high);
        row["default"] = fallback;
        row["default_vertical"] = fallback_vertical;
        row["source"] = source;
        rows.append(row);
    };
    // Add one row for each integer entry in the registry.
    for (nb::handle entry : decoder_specs_metadata()) {
        const nb::dict spec = nb::borrow<nb::dict>(entry);
        const nb::dict bounds = nb::borrow<nb::dict>(spec["integer_option_bounds"]);
        const std::string implementation = nb::cast<std::string>(spec["implementation"]);
        const std::string dtype = nb::cast<std::string>(spec["dtype"]);
        for (auto [key, value] : bounds) {
            const auto band = nb::cast<std::pair<int, int>>(value);
            const bool direct = implementation == "native_direct";
            // The int8 BP+OSD-0 and BP+LSD-0 lanes take the repair lane's default.
            using I8 = ldpc::BpSimdDecoder<std::int8_t>;
            const bool repair = !nb::cast<std::string>(spec["postprocess"]).empty();
            const auto i8_default = [repair](ldpc::BpSchedule schedule) {
                return repair ? I8::repair_frac_bits(I8::kFracBitsFromSchedule, schedule)
                              : I8::default_frac_bits(schedule);
            };
            const int fallback = !direct ? ldpc::ensemble_simd::kFixedPointInPlaceFracBits
                : dtype == "i16" ? ldpc::BpSimdDecoder<std::int16_t>::default_frac_bits()
                                 : i8_default(ldpc::BpSchedule::SerialHorizontalCheckwise);
            const int fallback_vertical = !direct ? fallback
                : dtype == "i16" ? fallback
                                 : i8_default(ldpc::BpSchedule::SerialVerticalBitwise);
            add(direct ? "direct_lane" : "ensemble_int16_store", spec["bound_name"],
                direct ? dtype.c_str() : "i16", nb::cast<std::string>(key).c_str(), band.first,
                band.second, fallback, fallback_vertical,
                "_decoder_specs.integer_option_bounds");
        }
    }
    // Add owners outside the registry using their validator constants.
    using I8Lane = ldpc::BpSimdDecoder<std::int8_t>;
    // BP+OSD-0 and BP+LSD-0 share the lane's band and take the repair lane's
    // default, on both backends.
    add("repair_lane", nb::none(), "i8", "frac_bits", 0, I8Lane::kMaxFractionalBits,
        I8Lane::repair_frac_bits(I8Lane::kFracBitsFromSchedule,
                                 ldpc::BpSchedule::SerialHorizontalCheckwise),
        I8Lane::repair_frac_bits(I8Lane::kFracBitsFromSchedule,
                                 ldpc::BpSchedule::SerialVerticalBitwise),
        "BpSimdDecoder<int8_t>::repair_frac_bits; ensemble_simd::FractionRole::RepairLane");
    add("ensemble_int8_store", nb::none(), "i8", "message_frac_bits", 0,
        I8Lane::kMaxFractionalBits,
        I8Lane::default_frac_bits(ldpc::BpSchedule::SerialHorizontalCheckwise),
        I8Lane::default_frac_bits(ldpc::BpSchedule::SerialVerticalBitwise),
        "validate_serial_ensemble_configuration: the int8 store takes the direct lane's band");
    const auto sector_row = [&](ldpc::SerialEnsembleMessagePrecision precision, const char* name,
                                int low, int high) {
        const int fallback = ldpc::sector_default_frac_bits(precision);
        add("sector", nb::none(), name, "message_frac_bits", low, high, fallback, fallback,
            "validate_sector_options; default sector_default_frac_bits");
    };
    sector_row(ldpc::SerialEnsembleMessagePrecision::Int16, "i16",
               ldpc::ensemble_simd::kFixedPointMinFracBits,
               ldpc::ensemble_simd::kFixedPointMaxFracBits);
    sector_row(ldpc::SerialEnsembleMessagePrecision::Int8, "i8", 0, ldpc::sector_detail::kSectorInt8MaxFracBits);
    add("cuda_int16", nb::none(), "i16", "fractional_bits",
        ldpc::gpu::capability::minimum_fraction(16), ldpc::gpu::capability::maximum_fraction(16),
        ldpc::gpu::capability::default_fraction(16, ldpc::BpSchedule::SerialHorizontalCheckwise, 1),
        ldpc::gpu::capability::default_fraction(16, ldpc::BpSchedule::SerialVerticalBitwise, 1),
        "gpu::capability::maximum_fraction; default gpu::capability::default_fraction");
    return rows;
}
