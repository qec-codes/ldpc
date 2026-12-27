// gpu/cuda_bindings.hpp
//
// Bind the CUDA matrix decoders to Python using the PCM, syndrome and NumPy
// adapters from the CPU bindings.
//
// decoder_specs.inc includes this file inside namespace ldpc_py. It is not a
// self-contained header. Each row of the DecoderSpec table registers its CUDA
// class through bind_cuda_kind below. There is no separate capability table.

#include "device_view.hpp"
static nb::object copy_cuda_configuration(nb::handle value) {
  if (nb::isinstance<nb::dict>(value)) {
    nb::dict result;
    for (auto [key, item] : nb::borrow<nb::dict>(value))
      result[key] = copy_cuda_configuration(item);
    return result;
  }
  if (nb::isinstance<nb::list>(value)) {
    nb::list result;
    for (auto item : nb::borrow<nb::list>(value))
      result.append(copy_cuda_configuration(item));
    return result;
  }
  return nb::borrow<nb::object>(value);
}

static nb::dict cuda_configuration_record(const ldpc::detail::ConfigurationRecord& record,
                                           bool ensemble = false) {
  nb::dict fields;
  for (const auto& [key, value] : record.fields) {
    const char *name = ensemble && key == "member_count" ? "ensemble_size" : key.c_str();
    fields[nb::str(name)] = nb::str(value.c_str());
  }
  nb::dict result;
  result["fields"] = std::move(fields);
  result["fingerprint"] = nb::str(record.fingerprint().c_str());
  result["fingerprint_kind"] = "fnv1a64-provenance;not-a-correctness-proof";
  return result;
}

// Read one shot's syndrome. Raise ValueError like the CPU path, or TypeError
// if the input cannot form a row.
static SyndromeInput read_cuda_row(const nb::object& syndrome) {
  static constexpr SyndromeWords words{
      "syndrome must be a one-dimensional array", "syndrome array must have an integer or boolean dtype",
      "syndrome must be a one-dimensional array of zeros and ones", nullptr};
  SyndromeInput row(syndrome, 1, 0, words);
  if (row.refusal) throw_value_error(row.refusal);
  if (!row.data) throw nb::type_error("syndrome must be a one-dimensional array, list or tuple of integers or booleans");
  return row;
}

// Read llrs= for one shot of a standalone solver. Borrow a contiguous CPU
// array of T in place, and copy any other input as a sequence.
template<class T> struct CudaPriorRow {
  nb::ndarray<nb::ro> imported;
  std::vector<T> owned;
  std::span<const T> view;
  explicit CudaPriorRow(const nb::object& given) {
    const nb::object value = readable(given);
    // Import once because a DLPack producer can return new storage each time.
    if (nb::try_cast(value, imported, false)) {
      if (imported.device_type() != nb::device::cpu::value) throw_value_error("llrs must be in CPU memory");
      if (imported.ndim() != 1) throw_value_error("llrs must be a one-dimensional array");
      if ((imported.shape(0) < 2 || imported.stride(0) == 1) && imported.dtype() == nb::dtype<T>() &&
          reinterpret_cast<std::uintptr_t>(imported.data()) % alignof(T) == 0) {
        view = {static_cast<const T*>(imported.data()), imported.shape(0)};
        return;
      }
    }
    owned = nb::cast<std::vector<T>>(value);
    view = owned;
  }
};

template <class T, int Kind> struct CudaBound {
  ldpc::PCM pcm;
  std::optional<ldpc::PCM> logical;
  ldpc::gpu::PipelineOptions<T> options;
  std::vector<T> channel;
  std::unique_ptr<ldpc::gpu::Pipeline<T>> engine;
  std::shared_ptr<CudaCallState> call_state = std::make_shared<CudaCallState>();
  nb::dict configuration;
  bool channel_present = false, solver_override = false;
  static constexpr bool standalone = Kind == 1 || Kind == 2;
  static constexpr bool ensemble = Kind >= 5;
  template <class V> V take(nb::dict &keywords, const char *key, V fallback) {
    V value = std::move(fallback);
    const bool channel = std::string_view(key).starts_with("channel_");
    if (keywords.contains(key) && !nb::try_cast(channel ? readable(keywords[key]) : nb::object(keywords[key]), value)) {
      if (channel) throw nb::type_error(channel_vector_error(key).c_str());
      throw nb::type_error((std::string("invalid CUDA option: ") + key).c_str());
    }
    if (keywords.contains(key))
      keywords.attr("pop")(key);
    configuration[key] = nb::cast(value);
    return value;
  }
  CudaBound(nb::object matrix, nb::kwargs keywords)
      : pcm(pcm_from_arraylike(matrix)) {
    nb::dict keys = nb::dict(keywords);
    if constexpr (ensemble)
      // A min-sum ensemble never runs product-sum updates, so reject these
      // options at any value.
      for (const char *key : {"product_sum_offset", "product_sum_normalization", "product_sum_clamp",
                              "allow_approximate_math"})
        if (keys.contains(key))
          throw_value_error(std::string(key) + " is not a CUDA ensemble option: a serial ensemble runs "
                            "min-sum only and has no product-sum update");
    std::optional<std::vector<double>> quantization_llrs, refine_probabilities;
    const int message_bits = keys.contains("message_bits") ? nb::cast<int>(keys["message_bits"]) : 0;
    // When refinement is enabled, reject non-finite probabilities before any
    // conversion on every precision. The option itself is parsed below, where
    // non-integer values are rejected.
    int refine = 0;
    if constexpr (Kind == 1 || Kind == 2 || Kind == 3 || Kind == 4 || Kind == 6 || Kind == 7)
      if (keys.contains("refinement")) (void)nb::try_cast(keys["refinement"], refine);
    // Read the double priors once for integer BP. configuration keeps the
    // original values, and the engine takes the master and clamped float copy.
    std::optional<std::vector<double>> original_llrs;
    if (takes_master(message_bits)) {
      if (keys.contains("channel_llrs") && !keys["channel_llrs"].is_none()) {
        original_llrs = channel_vector<double>(keys.attr("pop")("channel_llrs"), "channel_llrs");
        quantization_llrs = master_channel(*original_llrs, message_bits);
      } else if (keys.contains("channel_probs") && !keys["channel_probs"].is_none()) {
        refine_probabilities = channel_vector<double>(keys.attr("pop")("channel_probs"), "channel_probs");
        refuse_unweighable_refine_probs(*refine_probabilities, refine);
        quantization_llrs = ldpc::gpu::integer_master_channel(*refine_probabilities, true);
      }
    }
    std::optional<std::vector<T>> probabilities, llrs;
    if (refine_probabilities) {
      configuration["channel_probs"] = nb::cast(*refine_probabilities);
      probabilities = float_tail_channel(*refine_probabilities);
    } else {
      probabilities = take(keys, "channel_probs", std::optional<std::vector<T>>{});
      if (probabilities) refuse_unweighable_refine_probs(*probabilities, refine);
    }
    if (original_llrs)
      configuration["channel_llrs"] = nb::cast(*original_llrs);
    else
      llrs = take(keys, "channel_llrs", std::optional<std::vector<T>>{});
    if (probabilities && (original_llrs || llrs))
      throw_value_error("provide channel_probs or channel_llrs, not both");
    if (quantization_llrs) {
      channel = float_tail_channel(*quantization_llrs);
      channel_present = true;
    } else if (llrs) {
      channel = std::move(*llrs);
      channel_present = true;
    } else if (probabilities) {
      for (T p : *probabilities)
        channel.push_back(ldpc::bsc_prob_to_llr(p));
      channel_present = true;
    } else if (standalone)
      channel.assign(pcm.bit_count, T(0));
    else
      throw_value_error("provide channel_probs or channel_llrs");
    options.standalone = standalone;
    if constexpr (Kind == 1 || Kind == 3 || Kind == 6)
      options.repair = ldpc::gpu::Repair::Osd;
    if constexpr (Kind == 2 || Kind == 4 || Kind == 7)
      options.repair = ldpc::gpu::Repair::Lsd;
    // Track whether `layered` was inferred (`layered` and `layers` omitted).
    // An inferred layered ensemble can fall back to random orders.
    bool layered_inferred = false;
    if constexpr (!standalone) {
      if (!keys.contains("max_iterations"))
        throw nb::type_error("missing required keyword argument: 'max_iterations'");
      options.bp.max_iterations = take(keys, "max_iterations", 0);
      const bool schedule_named = keys.contains("schedule");
      options.bp.schedule =
          take(keys, "schedule", ldpc::kDefaultBpSchedule);
      options.bp.check_update =
          take(keys, "check_update", ldpc::BpCheckUpdate::MinSum);
      options.bp.check_syndrome = take(keys, "check_syndrome", true);
      options.bp.syndrome_check_interval =
          take(keys, "syndrome_check_interval", 1);
      options.bp.min_sum_offset = take(keys, "min_sum_offset", T(0));
      options.bp.min_sum_normalization =
          take(keys, "min_sum_normalization", T(1));
      options.bp.min_sum_clamp = take(keys, "min_sum_clamp", T(0));
      if constexpr (!ensemble) {
        options.bp.product_sum_offset = take(keys, "product_sum_offset", T(0));
        options.bp.product_sum_normalization =
            take(keys, "product_sum_normalization", T(1));
        options.bp.product_sum_clamp = take(keys, "product_sum_clamp", T(0));
      }
      const bool serial_schedule = options.bp.schedule == ldpc::BpSchedule::SerialHorizontalCheckwise ||
                                   options.bp.schedule == ldpc::BpSchedule::SerialVerticalBitwise;
      const bool compatible_update = options.bp.check_update == ldpc::BpCheckUpdate::MinSum ||
          (!ensemble && options.bp.check_update == ldpc::BpCheckUpdate::ProductSum);
      const bool explicit_order = (keys.contains("members") && !keys["members"].is_none()) ||
          (keys.contains("bit_order") && !keys["bit_order"].is_none()) ||
          (keys.contains("check_order") && !keys["check_order"].is_none());
      const bool supplied_layers = keys.contains("layers") && !keys["layers"].is_none();
      const auto layered_request = take(keys, "layered", std::optional<bool>{});
      layered_inferred = !layered_request && !supplied_layers;
      options.bp.layered = layered_request.value_or(supplied_layers ||
          (!explicit_order && compatible_update && (!schedule_named || serial_schedule)));
      configuration["layered"] = options.bp.layered;
      if (!schedule_named && options.bp.layered) {
        options.bp.schedule = ldpc::BpSchedule::SerialHorizontalCheckwise;
        configuration["schedule"] = nb::cast(options.bp.schedule);
      }
      options.bp.layers =
          take(keys, "layers", std::optional<std::vector<std::vector<int>>>{});
      if constexpr (!ensemble) {
        const auto bit_order =
            take(keys, "bit_order", std::optional<std::vector<int>>{});
        const auto check_order =
            take(keys, "check_order", std::optional<std::vector<int>>{});
        std::vector<int> bits, checks;
        ldpc::bp::build_serial_order(bits, bit_order ? &*bit_order : nullptr,
                                     pcm.bit_count, "bit_order");
        ldpc::bp::build_serial_order(
            checks, check_order ? &*check_order : nullptr, pcm.check_count,
            "check_order");
        if (options.bp.layered && (bit_order || check_order))
          throw_value_error(
              "layered=True cannot be combined with bit_order/check_order");
        const bool horizontal =
            options.bp.schedule == ldpc::BpSchedule::SerialHorizontalCheckwise;
        const bool vertical =
            options.bp.schedule == ldpc::BpSchedule::SerialVerticalBitwise;
        if (horizontal || vertical) {
          auto &order = horizontal ? checks : bits;
          if (options.bp.layered) {
            // Build the visit order reported by serial_schedule_order.
            auto plan = ldpc::axis_layering::AxisLayerPlan::build(
                pcm, horizontal,
                options.bp.layers ? &*options.bp.layers : nullptr,
                ldpc::single_path_colouring({}, horizontal, options.bp.layers.has_value()));
            order = plan->layered_identity_order();
          } else {
            options.serial_order = order;
          }
        }
        configuration["serial_schedule_order"] =
            horizontal ? nb::cast(checks) : vertical ? nb::cast(bits) : nb::none();
      }
    }
    options.gpu.device_id = take(keys, "device_id", 0);
    // 0 means automatic chunk sizing (pipeline_decoder.cu).
    options.gpu.chunk_shots = take(keys, "chunk_shots", size_t(0));
    options.gpu.cooperative_threads = take(keys, "cooperative_threads", 128);
    // Decimal text is valid for these two byte counts. Integer casters
    // differ on strings, so parse the text before the native size check.
    for (const char *key : {"repair_workspace_budget_bytes", "repair_device_headroom_bytes"}) {
      if (keys.contains(key) && nb::isinstance<nb::str>(keys[key])) {
        try {
          keys[key] = nb::int_(nb::handle(keys[key]));
        } catch (const nb::python_error &error) {
          if (!error.matches(PyExc_ValueError)) throw;
          throw nb::type_error((std::string("invalid CUDA option: ") + key).c_str());
        }
      }
    }
    // If omitted, the device sizes the repair scratch. Read back the resolved
    // value after building the engine.
    options.gpu.repair_workspace_budget_bytes = take(keys, "repair_workspace_budget_bytes",
        std::optional<size_t>{}).value_or(ldpc::gpu::kRepairBudgetFromDevice);
    options.gpu.repair_device_headroom_bytes = take(keys, "repair_device_headroom_bytes",
        options.gpu.repair_device_headroom_bytes);
    options.gpu.use_cuda_graph = take(keys, "use_cuda_graph", true);
    options.gpu.stream_chunks = take(keys, "stream_chunks", false);
    if constexpr (ensemble) {
      // Default to kDefaultGpuMemberCutoff on every route. Equal calls return
      // equal rows unless 'arrival' is selected.
      const auto cutoff = take(keys, "member_cutoff", std::string(ldpc_py::member_cutoff_name(
          ldpc::kDefaultGpuMemberCutoff == ldpc::GpuMemberCutoff::Arrival)));
      options.member_cutoff = parse_member_cutoff(cutoff) ? ldpc::GpuMemberCutoff::Arrival
                                                          : ldpc::GpuMemberCutoff::CompleteRound;
    }
    options.gpu.message_bits = take(keys, "message_bits", 0);
    // If omitted or set to -1 (the GpuOptions sentinel), pass the sentinel to
    // the engine so it resolves fractional_bits per format, schedule and
    // member, then store the resolved value.
    const auto fraction = take(keys, "fractional_bits", std::optional<int>{});
    const bool fraction_named =
        fraction && *fraction != ldpc::ensemble_simd::kFractionalBitsFromContext;
    options.gpu.fractional_bits =
        fraction_named ? *fraction : ldpc::ensemble_simd::kFractionalBitsFromContext;
    // The format fixes the integer widths. integer_bits fills the message
    // width, and posteriors keep the message ceiling.
    options.gpu.integer_bits = ldpc::ensemble_simd::kIntegerBitsFillWidth;
    options.gpu.posterior_integer_bits = ldpc::ensemble_simd::kPosteriorBitsFromMessages;
    const bool integer_flooding = !standalone && !ensemble && options.gpu.message_bits != 0 &&
        (options.bp.schedule == ldpc::BpSchedule::Flooding ||
         options.bp.schedule == ldpc::BpSchedule::SingleScanFlooding);
    options.gpu.sticky_posterior = take(keys, "sticky_posterior", !integer_flooding);
    options.collect_posteriors = take(keys, "collect_posteriors", false);
    options.gpu.collect_statistics = take(keys, "collect_statistics", false);
    if constexpr (!ensemble && !standalone)
      options.gpu.allow_approximate_math = take(keys, "allow_approximate_math", false);
    if constexpr (Kind == 1 || Kind == 3 || Kind == 6)
      options.osd.osd_refine = take(keys, "refinement", 0);
    if constexpr (Kind == 2 || Kind == 4 || Kind == 7) {
      options.lsd.bits_per_step = take(keys, "bits_per_step", 1);
      options.gpu.lsd_local_columns = take(keys, "lsd_local_columns", size_t(0));
      options.gpu.lsd_local_rows = take(keys, "lsd_local_rows", size_t(0));
      options.gpu.lsd_overflow_slots = take(keys, "lsd_overflow_slots", size_t(1));
      options.lsd.candidate_tie_shift = take(keys, "candidate_tie_shift", 0);
      options.lsd.lsd_refine = ldpc::checked_lsd_refine(take(keys, "refinement", 0));
      if (take(keys, "small_cluster_enum_max_bits", 0) != 0)
        throw_value_error("small_cluster_enum_max_bits runs on the CPU only; "
                          "0 (the default) is accepted");
    }
    if constexpr (!standalone && Kind != 0 && Kind != 5) {
      // The engine rejects 'round_minimum' if it keeps no history plane.
      const auto history = take(keys, "llr_history", std::string("final"));
      if (history != "final" && history != "round_minimum")
        throw_value_error("llr_history must be 'final' or 'round_minimum'");
      options.llr_history = history == "final" ? ldpc::LlrHistoryMode::Final
                                               : ldpc::LlrHistoryMode::RoundMinimum;
    }
    if constexpr (ensemble) {
      auto explicit_members =
          take(keys, "members",
               std::optional<std::vector<ldpc::SerialEnsembleMember>>{});
      const bool generator_named = keys.contains("ensemble_size") ||
                                   keys.contains("seed") ||
                                   keys.contains("axes");
      int count = take(keys, "ensemble_size", 2);
      const uint64_t seed = take(keys, "seed", uint64_t(0));
      const ldpc::SerialEnsembleColouringSpec colouring{
          take(keys, "layered_colouring", ldpc::SerialEnsembleColouring::Auto)};
      ldpc::validate_colouring_spec(colouring);
      if ((explicit_members || !options.bp.layered || options.bp.layers) &&
          !ldpc::is_default_colouring(colouring))
        throw_value_error("a colouring strategy requires a generated layered cohort");
      std::vector<ldpc::SerialEnsembleAxis> axes =
          take(keys, "axes", std::vector<ldpc::SerialEnsembleAxis>{});
      options.correction_limit = take(keys, "correction_limit", 1);
      options.failure_aggregate = parse_failure_aggregate(
          take(keys, "failure_aggregate", std::string(ldpc::ensemble_detail::failure_aggregate_name(
              ldpc::gpu::PipelineOptions<double>{}.failure_aggregate))));
      options.score_arithmetic =
          take(keys, "score_arithmetic",
               ldpc::SerialEnsembleScoreArithmetic::Integer);
      options.convergence_check =
          take(keys, "convergence_check",
               ldpc::SerialEnsembleConvergenceCheck::RoundBoundary);
      if (explicit_members) {
        if (generator_named || options.bp.layered || options.bp.layers)
          throw_value_error(ldpc_py::kExplicitMembersRefusal);
        options.members = *explicit_members;
      } else {
        if (axes.empty())
          axes.push_back(options.bp.schedule ==
                                 ldpc::BpSchedule::SerialVerticalBitwise
                             ? ldpc::SerialEnsembleAxis::VerticalBits
                             : ldpc::SerialEnsembleAxis::HorizontalChecks);
        // Choose the member family once. If an inferred layered ensemble needs
        // more than L! orders, use random orders. Raise ValueError on an
        // explicit request (layered=True, layers or a colouring).
        struct Voice {
          [[noreturn]] static void refuse(const std::string& message) { throw_value_error(message); }
        };
        // Check the CUDA member limit before calling the generators, using
        // the same message format as their own limit check.
        constexpr int cap = int(ldpc::gpu::kEnsembleMemberCap);
        if (count < 1 || count > cap)
          throw_value_error("serial ensemble: ensemble_size must be in [1, " +
                            std::to_string(cap) + "]");
        auto family = ldpc::SerialEnsembleMemberFamily::Random;
        options.members = ldpc::layered_detail::generate_cohort<Voice, T>(
            pcm, count, seed, axes, options.bp.layered,
            layered_inferred && ldpc::is_default_colouring(colouring), colouring,
            options.bp.layers ? &*options.bp.layers : nullptr, cap, family);
        options.bp.layered = family == ldpc::SerialEnsembleMemberFamily::Layered;
        configuration["layered"] = options.bp.layered;
      }
      configuration["members"] = nb::cast(options.members);
      configuration["ensemble_size"] = options.members.size();
    }
    // An omitted fractional_bits stays as the sentinel so the engine resolves
    // each member from its axis. Store the resolved scalar value, plus the
    // per-member list when members differ from it (empty list otherwise).
    ldpc::gpu::resolve_repair_fraction(options);
    const int scalar_fraction =
        ldpc::gpu::resolved_scalar_fraction(options.gpu, options.members, options.bp.schedule);
    configuration["fractional_bits"] = scalar_fraction;
    // Store the resolved integer bit counts the same way (0 for floats).
    const int scalar_integer =
        ldpc::gpu::resolved_scalar_integer_bits(options.gpu, options.members, options.bp.schedule);
    configuration["integer_bits"] = scalar_integer;
    configuration["posterior_integer_bits"] =
        options.gpu.posterior_integer_bits == ldpc::ensemble_simd::kPosteriorBitsFromMessages
            ? scalar_integer : options.gpu.posterior_integer_bits;
    if constexpr (ensemble) {
      std::vector<int> fractions, integers;
      bool fractions_apart = false, integers_apart = false;
      const int bits = options.gpu.message_bits;
      for (size_t i = 0; i < options.members.size(); ++i) {
        const int fraction = bits ? ldpc::gpu::resolved_member_fraction(
            options.gpu, options.members[i], options.members.size()) : 0;
        fractions.push_back(fraction);
        integers.push_back(ldpc::gpu::resolved_member_integer_bits(options.gpu, fraction));
        fractions_apart |= fraction != scalar_fraction;
        integers_apart |= integers.back() != scalar_integer;
      }
      configuration["member_fractional_bits"] = nb::cast(fractions_apart ? fractions : std::vector<int>{});
      configuration["member_integer_bits"] = nb::cast(integers_apart ? integers : std::vector<int>{});
    }
    auto logical_object = take(keys, "logical_observables", nb::none());
    install_logical_observables(this, logical_object);
    configuration.attr("pop")("logical_observables");
    if (nb::len(keys))
      throw_value_error("unsupported CUDA option: " +
                        nb::cast<std::string>(nb::str(keys)));
    rebuild(channel, probabilities ? &*probabilities : nullptr,
            quantization_llrs ? &*quantization_llrs : nullptr,
            refine_probabilities ? &*refine_probabilities : nullptr);
    configuration["repair_workspace_budget_bytes"] = engine->repair_workspace_budget_bytes();
  }
  void set_logical_observables(const ldpc::PCM &value, bool) {
    logical = ldpc::PCM(value.check_count, value.bit_count, value.csr_ptr,
                        value.csr_ind);
  }
  // For int16, clamp double channel_llrs to float range, matching the CPU at
  // load time so BP and repair prior restoration get finite values. For int8,
  // a decoder with repair rejects values outside float range, while BP clamps
  // them in float_tail_channel below.
  static std::vector<double> master_channel(const std::vector<double>& values, int message_bits) {
    auto master = ldpc::gpu::integer_master_channel(values, false);
    const double bound = static_cast<double>(std::numeric_limits<T>::max());
    if (message_bits == 16)
      for (double& value : master) value = std::clamp(value, -bound, bound);
    return master;
  }
  static std::vector<T> float_tail_channel(const std::vector<double>& master) {
    std::vector<T> result;
    result.reserve(master.size());
    const double bound = static_cast<double>(std::numeric_limits<T>::max());
    for (double value : master)
      result.push_back(static_cast<T>(std::clamp(value, -bound, bound)));
    return result;
  }
  // Direct integer BP (int8 and int16) keeps the double master priors. Integer
  // BP quantises them, LSD/OSD repair restores each column's prior remainder
  // from them, float stages take the clamped copy, and `configuration` keeps
  // the caller's doubles.
  static bool takes_master(int message_bits) noexcept {
    return !standalone && !ensemble && message_bits != 0;
  }
  // Match the CPU rule on every kind by returning logical flips exactly when
  // observables are configured.
  bool logical_output() const { return engine->has_logical_observables(); }
  const ldpc::gpu::Pipeline<T>* idle_engine() const {
    call_state->require_idle();
    return engine.get();
  }
  void rebuild(const std::vector<T> &llrs,
               const std::vector<T> *probabilities = nullptr,
               const std::vector<double> *quantization_llrs = nullptr,
               const std::vector<double> *refine_probabilities = nullptr) {
    // Refinement derives its priors from these probabilities (in double on
    // integer lanes). See refuse_unweighable_refine_probs.
    const int refine = std::max<int>(options.osd.osd_refine, options.lsd.lsd_refine);
    if (refine_probabilities) refuse_unweighable_refine_probs(*refine_probabilities, refine);
    else if (probabilities) refuse_unweighable_refine_probs(*probabilities, refine);
    auto replacement = std::make_unique<ldpc::gpu::Pipeline<T>>(
        pcm, llrs, options, logical ? &*logical : nullptr, probabilities,
        quantization_llrs, refine_probabilities);
    engine = std::move(replacement);
    solver_override = false;
  }
  void set_channel_llrs(const std::vector<double> &values) {
    CudaCallGuard guard(call_state.get());
    call_state->require_unborrowed();
    const bool keeps_master = takes_master(options.gpu.message_bits);
    const auto master = keeps_master ? master_channel(values, options.gpu.message_bits)
                                     : std::vector<double>{};
    const auto llrs = keeps_master ? float_tail_channel(master)
                                   : std::vector<T>(values.begin(), values.end());
    rebuild(llrs, nullptr, keeps_master ? &master : nullptr);
    channel = llrs;
    channel_present = true;
    configuration["channel_llrs"] = keeps_master ? nb::cast(values) : nb::cast(llrs);
    configuration["channel_probs"] = nb::none();
  }
  void set_channel_probs(const std::vector<double> &values) {
    CudaCallGuard guard(call_state.get());
    call_state->require_unborrowed();
    const bool keeps_master = takes_master(options.gpu.message_bits);
    // When refinement is enabled, reject non-finite probabilities before any
    // conversion. Integer lanes convert doubles through float_tail_channel
    // rather than an unchecked cast.
    refuse_unweighable_refine_probs(values, std::max<int>(options.osd.osd_refine, options.lsd.lsd_refine));
    const auto master = keeps_master ? ldpc::gpu::integer_master_channel(values, true)
                                     : std::vector<double>{};
    const std::vector<T> probabilities = keeps_master ? float_tail_channel(values)
                                                      : std::vector<T>(values.begin(), values.end());
    std::vector<T> llrs;
    if (keeps_master)
      llrs = float_tail_channel(master);
    else {
      llrs.reserve(probabilities.size());
      for (T p : probabilities)
        llrs.push_back(ldpc::bsc_prob_to_llr(p));
    }
    rebuild(llrs, &probabilities, keeps_master ? &master : nullptr, keeps_master ? &values : nullptr);
    channel = std::move(llrs);
    channel_present = true;
    configuration["channel_probs"] = keeps_master ? nb::cast(values) : nb::cast(probabilities);
    configuration["channel_llrs"] = nb::none();
  }
  ByteVector decode(const nb::object& syndrome, bool logical_output,
                    const nb::object* llrs = nullptr) {
    CudaCallGuard guard(call_state.get());
    if (llrs) call_state->require_unborrowed();
    const SyndromeInput input = read_cuda_row(syndrome);
    if constexpr (standalone) {
      if (!llrs && !channel_present)
        throw_value_error("set channel_probs or channel_llrs before decode, "
                          "or pass llrs=");
      // Per-call LLRs order the solve. Refinement uses the stored channel, as
      // on the CPU.
      if (!channel_present && options.lsd.lsd_refine > 0)
        throw_value_error("LsdDecoder refinement needs the owner's prior weights");
      if (!channel_present && options.osd.osd_refine > 0)
        throw_value_error("OsdDecoder refinement needs the owner's prior weights");
    }
    std::optional<CudaPriorRow<T>> prior;
    if (llrs) prior.emplace(*llrs);
    const size_t width = logical_output ? engine->logical_count() : engine->bit_count();
    auto result = alloc_output<uint8_t>(width);
    {
      ldpc_py::GilRelease release;
      if (prior) {
        engine->set_standalone_channel(prior->view);
        solver_override = true;
      } else if (solver_override) {
        engine->set_standalone_channel(channel);
        solver_override = false;
      }
      engine->decode({input.data, input.detectors}, {result.get(), width}, logical_output, input.binary);
    }
    return adopt_output<uint8_t, ByteVector>(std::move(result), {width});
  }
  // Return one row per shot, as on the CPU. Unsolved shots still return a row
  // without raising. With details=True, fill `record` under the call guard so
  // all fields belong to this call. `converged` marks rows that satisfy the
  // syndrome (via BP, a member or repair), and unpublished fields stay None.
  nb::object solve_rows(nb::object syndromes, nb::object llrs, int threads, bool logical, bool details,
                        bool bit_packed) {
    CudaCallGuard guard(call_state.get());
    call_state->require_unborrowed();
    check_num_threads(threads);
    if (!channel_present && (options.lsd.lsd_refine > 0 || options.osd.osd_refine > 0))
      throw_value_error("refinement needs the owner's prior weights");
    const size_t width = logical ? engine->logical_count() : engine->bit_count();
    auto input = to_syndrome_view(syndromes, pcm.check_count, bit_packed, width);
    auto soft = nb::module_::import_("numpy").attr("asarray")(llrs);
    const auto shape = nb::cast<std::vector<size_t>>(soft.attr("shape"));
    if (shape != std::vector<size_t>{input.view.shots, static_cast<size_t>(engine->bit_count())})
      throw_value_error("llrs must have shape (shots, bit_count)");
    std::vector<T> values;
    values.reserve(shape[0] * shape[1]);
    for (nb::handle item : soft) {
      const CudaPriorRow<T> row(nb::borrow<nb::object>(item));
      values.insert(values.end(), row.view.begin(), row.view.end());
    }
    const size_t shots = input.view.shots;
    BatchOutputBlock output(shots, width);
    {
      ldpc_py::GilRelease release;
      solver_override |= shots != 0;
      engine->batch_decode_channels({input.view.data, shots * input.view.checks}, shots, values,
                                    {output.view().data, shots * width}, logical, input.binary_validated);
    }
    if (!details) return nb::cast(output.adopt(bit_packed));
    BatchDetails record;
    record.converged = ldpc_py::converged_bool_flags(nb::cast(bytes_to_ndarray(engine->satisfied())));
    return nb::make_tuple(output.adopt(bit_packed), nb::cast(std::move(record)));
  }
  // `bit_packed` packs eight input or output values per byte, low bit first.
  nb::object batch(nb::object syndromes, int threads, bool logical_output, BatchDetails* record = nullptr,
                   bool bit_packed = false) {
    CudaCallGuard guard(call_state.get());
    if (threads < 0)
      throw_value_error("num_threads must be non-negative");
    if constexpr (standalone)
      if (!channel_present)
        throw_value_error("set channel_probs or channel_llrs before decode");
    if (solver_override) {
      engine->set_standalone_channel(channel);
      solver_override = false;
    }
    PackedRows packed;
    BatchSyndromeInput input;
    if (bit_packed) packed = read_packed_rows(syndromes, size_t(pcm.check_count));
    else input = to_syndrome_view(syndromes, pcm.check_count);
    const size_t values = logical_output ? engine->logical_count() : engine->bit_count();
    const size_t shots = bit_packed ? packed.shots : input.view.shots, width = bit_packed ? (values + 7) / 8 : values;
    BatchOutputBlock output(shots, width);
    {
      ldpc_py::GilRelease release;
      const std::span<uint8_t> rows{output.view().data, shots * width};
      if (bit_packed)
        engine->batch_decode_packed(
            {packed.data, ldpc::detail::checked_rows_extent(packed.stride, shots, (size_t(pcm.check_count) + 7) / 8)},
            packed.stride, shots, rows, logical_output, /*raise_unsatisfied=*/false);
      else
        engine->decode_batch({input.view.data, shots * input.view.checks}, shots, rows, logical_output,
                             /*raise_unsatisfied=*/false, input.binary_validated);
    }
    if (record) {
      if (engine->satisfied().size() == shots)
        record->converged = converged_bool_flags(nb::cast(bytes_to_ndarray(engine->satisfied())));
      if constexpr (!standalone) {
        record->iterations = nb::cast(ints_to_ndarray(engine->iterations()));
        if constexpr (ensemble)
          if (engine->selected_members().size() == shots)
            record->selected_member = nb::cast(ints_to_ndarray(engine->selected_members()));
      }
    }
    return nb::cast(output.adopt());
  }
  void warm(size_t shots, bool logical_output) {
    CudaCallGuard guard(call_state.get());
    if constexpr (standalone)
      if (!channel_present)
        throw_value_error("set channel_probs or channel_llrs before decode");
    if (solver_override) {
      engine->set_standalone_channel(channel);
      solver_override = false;
    }
    ldpc_py::GilRelease release;
    engine->warm(shots, logical_output);
  }
  void device_batch(nb::object syndromes, nb::object output, bool logical_output, bool defer) {
    CudaCallGuard guard(call_state.get());
    if (call_state->window_borrows)
      throw_value_error("a window decoder is borrowing this CUDA decoder; device batch needs it to itself");
    if constexpr (standalone)
      if (!channel_present) throw_value_error("set channel_probs or channel_llrs before decode");
    const CudaArrayBytes input(std::move(syndromes), size_t(pcm.check_count), false);
    const CudaArrayBytes out(std::move(output), logical_output
        ? size_t(engine->logical_count()) : size_t(pcm.bit_count), true);
    if (input.rows != out.rows) throw_value_error("CUDA device batch shot counts differ");
    ldpc_py::GilRelease release;
    if (solver_override) { engine->set_standalone_channel(channel); solver_override = false; }
    engine->batch_decode_device_into(input.view, out.view, input.rows, logical_output, defer,
                                     /*raise_unsatisfied=*/false);
  }
};
// Describe each CUDA constructor keyword and configuration property. Each row
// records the signature default (`fallback`), the property return type
// (`read`), the decoder kinds `K` that use it (bit `K` of `kinds`) and the
// Python type from the CPU twin. It generates each kind's keyword-only
// `__init__` signature and typed properties. `CudaBound::take()` still parses
// the arguments using matching defaults. If another keyword changes a default,
// `doc` notes that. Enum defaults carry the `_core.` prefix, which stub
// generation strips.
enum : unsigned {
  kAllKinds = 0xFFu, kBpKinds = 0xF9u, kDirectBpKinds = 0x19u, kOsdKinds = 0x4Au,
  kLsdKinds = 0x94u, kHistoryKinds = 0xD8u, kEnsembleKinds = 0xE0u
};
struct CudaKeyword {
  const char *name;
  unsigned kinds;
  const char *type;
  const char *fallback;  // nullptr if property-only, "" if required
  const char *read;      // property return type, or nullptr if none
  const char *doc;
};
static constexpr CudaKeyword kCudaKeywords[] = {
  {"channel_probs", kAllKinds, "object | None", "None", nullptr, ""},
  {"channel_llrs", kAllKinds, "object | None", "None", nullptr, ""},
  {"max_iterations", kBpKinds, "int", "", "int", "BP iteration budget."},
  {"schedule", kBpKinds, "BpSchedule", "_core.BpSchedule.SerialHorizontalCheckwise", "BpSchedule",
   "BP schedule. Defaults to SerialHorizontalCheckwise."},
  {"check_update", kBpKinds, "BpCheckUpdate", "_core.BpCheckUpdate.MinSum", "BpCheckUpdate", "Check-node update rule."},
  {"check_syndrome", kBpKinds, "bool", "True", "bool", "Whether BP stops once the syndrome is satisfied."},
  {"syndrome_check_interval", kBpKinds, "int", "1", "int", "Rounds between syndrome checks."},
  {"min_sum_offset", kBpKinds, "float", "0.0", "float", "Min-sum offset."},
  {"min_sum_normalization", kBpKinds, "float", "1.0", "float", "Min-sum normalisation factor."},
  {"min_sum_clamp", kBpKinds, "float", "0.0", "float", "Min-sum message clamp; 0 disables it."},
  {"product_sum_offset", kDirectBpKinds, "float", "0.0", "float", "Product-sum offset."},
  {"product_sum_normalization", kDirectBpKinds, "float", "1.0", "float", "Product-sum normalisation factor."},
  {"product_sum_clamp", kDirectBpKinds, "float", "0.0", "float", "Product-sum message clamp; 0 disables it."},
  {"layered", kBpKinds, "bool | None", "None", "bool",
   "Whether serial orders are layered. Defaults to True for generated orders."},
  {"layers", kBpKinds, "list[list[int]] | None", "None", "list[list[int]] | None", "The explicit layer partition, if one was given."},
  {"bit_order", kDirectBpKinds, "list[int] | None", "None", nullptr, "Bit order used by a vertical schedule."},
  {"check_order", kDirectBpKinds, "list[int] | None", "None", nullptr, "Check order used by a horizontal schedule."},
  {"serial_schedule_order", kDirectBpKinds, "list[int] | None", nullptr, "list[int] | None",
   "Resolved visit order on the serial schedule's axis, or None under flooding."},
  {"device_id", kAllKinds, "int", "0", "int", "CUDA device ordinal."},
  {"chunk_shots", kAllKinds, "int", "0", "int", "Maximum resident device shots per chunk. 0 is automatic."},
  {"cooperative_threads", kAllKinds, "int", "128", "int", "Threads cooperating on one BP shot or repair."},
  {"repair_workspace_budget_bytes", kAllKinds, "int | None", "None", "int",
   "Byte cap for retained repair scratch. Chosen from device memory when omitted."},
  {"repair_device_headroom_bytes", kAllKinds, "int", "0", "int", "Free device memory floor for repair growth. 0 disables it."},
  {"use_cuda_graph", kAllKinds, "bool", "True", "bool", "Whether one-shot calls are captured and replayed as CUDA graphs."},
  {"stream_chunks", kAllKinds, "bool", "False", "bool", "Whether multi-chunk batches overlap transfers in two slots."},
  {"member_cutoff", kEnsembleKinds, "str", "'complete_round'", "str", "Member cutoff: 'complete_round' (the default) or 'arrival'."},
  {"message_bits", kAllKinds, "int", "0", nullptr, "Message width: 0 for float, 8 or 16 for integer."},
  {"fractional_bits", kAllKinds, "int | None", "None", "int | None",
   "Resolved fractional bits for integer messages, or None for floats."},
  {"integer_bits", kAllKinds, "int | None", nullptr, "int | None",
   "Resolved integer bits (excluding sign) for integer messages, or None for floats."},
  {"posterior_integer_bits", kAllKinds, "int | None", nullptr, "int | None",
   "Resolved integer bits of the integer posterior accumulator, or None for floats."},
  {"member_fractional_bits", kEnsembleKinds, "list[int]", nullptr, "list[int]",
   "Per-member fractional_bits when an omitted value differs across a mixed-axis "
   "integer ensemble, or empty otherwise."},
  {"member_integer_bits", kEnsembleKinds, "list[int]", nullptr, "list[int]",
   "Per-member integer_bits when members differ, or empty otherwise."},
  {"sticky_posterior", kAllKinds, "bool", "True", "bool",
   "Freeze int8 posteriors on saturation (used only at message_bits=8). Integer "
   "flooding requires False, and ensembles reject False at other widths. "
   "Defaults to False for integer flooding and True otherwise."},
  {"collect_posteriors", kAllKinds, "bool", "False", "bool", "Whether posteriors are copied to the host."},
  {"collect_statistics", kAllKinds, "bool", "False", "bool", "Whether work counters are recorded."},
  {"allow_approximate_math", kDirectBpKinds, "bool", "False", "bool",
   "Allow approximate ProductSum transcendentals. Required to run ProductSum on CUDA."},
  {"bits_per_step", kLsdKinds, "int", "1", "int", "Frontier bits added per cluster growth step."},
  {"lsd_local_columns", kLsdKinds, "int", "0", "int", "Column capacity for compact LSD. 0 uses dense algebra."},
  {"lsd_local_rows", kLsdKinds, "int", "0", "int", "Compact LSD check capacity."},
  {"lsd_overflow_slots", kLsdKinds, "int", "1", "int", "Dense overflow worker cap of compact LSD."},
  {"candidate_tie_shift", kLsdKinds, "int", "0", "int", "Cyclic shift for breaking reliability ties."},
  {"refinement", kLsdKinds, "int", "0", "int", "Maximum witnesses kept per LSD cluster for refinement, from 0 to 1024 (0 is off)."},
  {"small_cluster_enum_max_bits", kLsdKinds, "int", "0", "int", "Only 0 is accepted on CUDA."},
  {"refinement", kOsdKinds, "int", "0", "int", "Maximum witnesses for OSD-0 refinement, 0 to 1024 (0 is off)."},
  {"llr_history", kHistoryKinds, "str", "'final'", "str",
   "BP posteriors passed to repair on a failed shot: 'final' or 'round_minimum'. "
   "Supported in every message format on BP+OSD, BP+LSD and ensembles (where "
   "members 0 and 1 track the minimum, in integer codes for integer formats). "
   "The Python classes choose the default when omitted."},
  {"members", kEnsembleKinds, "list[SerialEnsembleMember] | None", "None", "list[SerialEnsembleMember]",
   "Ensemble member schedules. Generated automatically when omitted."},
  {"ensemble_size", kEnsembleKinds, "int", "2", "int", "Number of members."},
  {"seed", kEnsembleKinds, "int", "0", "int", "Member-generation seed."},
  {"layered_colouring", kEnsembleKinds, "SerialEnsembleColouring", "_core.SerialEnsembleColouring.Auto", "SerialEnsembleColouring",
   "Colouring strategy of a generated layered cohort."},
  {"axes", kEnsembleKinds, "list[SerialEnsembleAxis]", "[]", "list[SerialEnsembleAxis]", "Axes for generated members. An empty list uses schedule."},
  {"correction_limit", kEnsembleKinds, "int", "1", "int", "Converged members K needed to stop a shot. Uses the first full round with K solutions under member_cutoff='complete_round', or the first K in execution order under 'arrival'."},
  {"failure_aggregate", kEnsembleKinds, "str", "'both'", "str", "Rows passed to repair when no member converges."},
  {"score_arithmetic", kEnsembleKinds, "SerialEnsembleScoreArithmetic", "_core.SerialEnsembleScoreArithmetic.Integer", "SerialEnsembleScoreArithmetic",
   "Arithmetic of the candidate prior-cost score."},
  {"convergence_check", kEnsembleKinds, "SerialEnsembleConvergenceCheck", "_core.SerialEnsembleConvergenceCheck.RoundBoundary",
   "SerialEnsembleConvergenceCheck", "Where members test convergence."},
  {"logical_observables", kAllKinds, "object | None", "None", nullptr, ""},
};
// batch_decode and batch_decode_correction return the output array, or
// (rows, BatchDetails) when details=True.
static constexpr const char *kCudaBatchType =
    "Annotated[NDArray[numpy.uint8], dict(shape=(None, None))] | "
    "tuple[Annotated[NDArray[numpy.uint8], dict(shape=(None, None))], BatchDetails]";
template <int K> static std::string cuda_init_signature() {
  std::string sig = "def __init__(self, pcm: object, *";
  for (const auto &row : kCudaKeywords)
    if (row.fallback && (row.kinds >> K & 1u))
      sig += std::string(", ") + row.name + ": " + row.type + (*row.fallback ? " = " : "") + row.fallback;
  return sig + ") -> None";
}
// Build the class and constructor docstring of each CUDA decoder from
// kCudaKeywords. Each docstring starts with the dtype, family, CPU twin and
// backend differences, followed by one Parameters section (shared, ensemble,
// then repair keywords) with types and defaults from the table. Keywords that
// need longer descriptions list them in kCudaKeywordDocs, optionally
// overriding the parameter type heading.
struct CudaKeywordDoc {
  const char *name;
  const char *heading;  // nullptr keeps table type
  const char *body;
};
static constexpr CudaKeywordDoc kCudaKeywordDocs[] = {
  {"channel_probs", "array-like, optional", "Per-bit error probabilities. Pass this or channel_llrs."},
  {"channel_llrs", "array-like, optional", "Per-bit channel LLRs. Pass this or channel_probs."},
  {"bit_order", nullptr,
   "The serial order of a vertical iteration. The central classes take\n"
   "``layers=[[i] for i in order]`` for a permutation."},
  {"check_order", nullptr,
   "The serial order of a horizontal iteration. The central classes take\n"
   "``layers=[[i] for i in order]`` for a permutation."},
  {"message_bits", nullptr,
   "Message width in bits: 0 for float, 8 or 16 for integer. The central\n"
   "classes set it via ``precision=`` (``'i8'``, ``'i16'``) and reject this keyword."},
  {"chunk_shots", nullptr,
   "Maximum shots resident on the device at once. Larger calls run in chunks.\n"
   "If the decoder's chunk buffers (I/O and BP or ensemble state) do not fit\n"
   "at this size, the chunk size is halved for the decoder's lifetime, and\n"
   "``execution_record(shots)`` reports it as ``admitted_chunk_shots``. Repair\n"
   "scratch growth that exceeds device memory later still raises an error.\n"
   "An explicit size is at most 65,535 shots, or 16,383 when an ensemble\n"
   "passes four rows per failed shot to LSD/OSD repair (``failure_aggregate``\n"
   "at its default ``'both'`` above two members). Larger values fail at\n"
   "construction and suggest ``'first_two'`` or ``'combined'``, which pass\n"
   "one row.\n"
   "When omitted or 0 (read back as 0), the size is automatic. If a logical\n"
   "call with ``collect_posteriors=False`` (the default) exceeds the current\n"
   "chunk, it picks the largest chunk from the call's shots (capped at the\n"
   "decoder limit and halved as needed, never below 2,048) whose buffer growth\n"
   "fits in free device memory minus a reserve. This assumes one decoder per\n"
   "GPU, leaving the reserve for driver allocations such as loaded kernels.\n"
   "The decoder limit is 65,535 shots with LSD/OSD (16,383 with an ensemble's\n"
   "four-row hand-off). For BP without repair it is the largest count in\n"
   "[8,192, 65,535] whose working memory fits in 2 GiB (8,192 in a window\n"
   "with no explicit chunk size). For an ensemble, the limit is also capped at\n"
   "the largest power of two where all members fit at once in half the free\n"
   "memory at construction, matching an explicit chunk's plan. Above that size\n"
   "members refill in waves, which is no faster. A one-member ensemble uses\n"
   "the non-ensemble limit. An ensemble's repair stage keeps its construction\n"
   "ceiling (``repair_owner_chunk_shots``) at no extra memory or time cost,\n"
   "since solver slots are limited by occupancy.\n"
   "All other calls (physical output or ``collect_posteriors=True``) copy\n"
   "rows from the device chunk by chunk at 2,048 shots. Resident device\n"
   "batches use the same chunk size as a host call of the same kind.\n"
   "Corrections match those of an explicit chunk size.\n"
   "``execution_record`` reports the chosen limit in ``chunk_shots``. With\n"
   "LSD/OSD after BP, a multi-chunk batch gathers failed shots across chunks\n"
   "into repair batches of two chunks (at least 4,096 shots), halving the\n"
   "queue until it fits the device budget (``repair_batch_shots`` in\n"
   "``execution_record``, or 0 for per-chunk repair). Corrections match\n"
   "per-chunk repair."},
  {"cooperative_threads", nullptr,
   "Threads cooperating on one BP shot. Must be 32, 64, 128 or 256 for direct\n"
   "BP and one-member ensembles, or a multiple of 32 up to 1024 for larger\n"
   "ensembles. Multi-member ensembles choose their own block width per call\n"
   "(``head.threads_per_member`` in ``execution_record``), except with\n"
   "``convergence_check=EveryLayer``, which keeps this width (128 or 256).\n"
   "Single-shot LSD/OSD repairs use the widest block the kernel supports, and\n"
   "batch OSD repairs use this width. Batch LSD repairs with bits_per_step=1\n"
   "use at least 512 threads, and use the widest block when launching at most\n"
   "four rows per SM."},
  {"repair_workspace_budget_bytes", nullptr,
   "Byte cap for retained LSD/OSD solver scratch and the admission cursor.\n"
   "Graphs, I/O, pinned staging and allocator overhead are separate. Admission\n"
   "uses the minimum of this cap, resident capacity and chunk size. A cap\n"
   "below one slot raises before decoding. Ignored without repair. If omitted,\n"
   "defaults to 1/4 of device memory (at least 512 MiB), and each growth takes\n"
   "at most free memory minus max(256 MiB, 1/20 of device memory), or half of\n"
   "free memory if larger. Reads back resolved."},
  {"repair_device_headroom_bytes", nullptr,
   "Minimum free device memory required for LSD/OSD scratch growth. 0 disables\n"
   "the check. A warm replay does not check memory or allocate. The floor does\n"
   "not reserve memory against other decoders or graph growth."},
  {"use_cuda_graph", nullptr,
   "Capture transfers and device execution for one-shot calls after warmup.\n"
   "Each transport slot caches up to four shapes (eight with stream_chunks).\n"
   "Resident device calls have two more entries."},
  {"stream_chunks", nullptr,
   "Overlap host-device copies across two transfer slots on multi-chunk\n"
   "batches using one ordered compute workspace. Single-chunk calls use the\n"
   "standard path. Defaults to False on this native class and True on the\n"
   "central classes."},
  {"collect_statistics", nullptr,
   "Record work counters for completed calls. False skips counter allocation\n"
   "and transfers. Borrowed device execution records no host counters."},
  {"collect_posteriors", nullptr,
   "Copy posteriors to the host. False by default (unlike on the CPU), leaving\n"
   "log_prob_ratios and batch_posteriors empty while decoding and repair still\n"
   "use device posteriors. When True, copies the full [shots][bits] block and\n"
   "keeps automatic chunks at 2,048 for logical calls too."},
  {"convergence_check", nullptr,
   "``EveryLayer`` tests each member after each dependency wave of its order\n"
   "and stops at the first satisfying boundary. Iterations count full rounds.\n"
   "Dependency waves and colour layers are separate partitions. Requires at\n"
   "least two floating horizontal members on the parallel loop (width 128 or\n"
   "256), and is not identical to the CPU."},
  {"member_cutoff", "{'complete_round', 'arrival'}",
   "``'complete_round'`` (the default, as on the CPU) uses the deterministic\n"
   "K-of-M rule, so equal calls return equal rows. ``'arrival'`` takes the\n"
   "first ``correction_limit`` members to converge in execution order and\n"
   "keeps the candidate with the lowest prior cost. Members that have not\n"
   "started skip the shot. Because execution order depends on timing,\n"
   "identical calls can return different valid corrections, even in another\n"
   "logical class. Unsolved shots and ``correction_limit == ensemble_size``\n"
   "match ``'complete_round'``. Ignored for one member."},
  {"failure_aggregate", "{'first_two', 'combined', 'both'}",
   "Rows passed to repair when no member converges. ``'first_two'`` uses the\n"
   "normalised mean of members 0 and 1 (one solve, the fastest).\n"
   "``'combined'`` uses one soft ensemble-combining row (the channel LLR plus\n"
   "1.5/M times the members' clipped extrinsics after round two). ``'both'``\n"
   "(the default) passes four rows: the first-two row, the combined row, the\n"
   "normalised mean of members 0 and 1's final posteriors and the normalised\n"
   "mean of all members' final posteriors. The valid correction with the\n"
   "lowest prior cost is kept, and ties favour the earlier row. Each distinct\n"
   "row runs one solve: up to four per failed shot, or at most three with\n"
   "``llr_history='final'``, where the two first-two rows match. Without a\n"
   "multi-row repair stage, ``'both'`` runs as ``'first_two'``\n"
   "(``failure_aggregation_policy``). With one or two members every value\n"
   "runs as ``'first_two'``. The CPU twin takes the same keyword."},
  {"lsd_local_columns", nullptr,
   "Compact column capacity. 0 uses dense algebra. Canonical pivots and\n"
   "corrections match the dense solver. Overflow restarts original inputs in a\n"
   "bounded dense pool. A fresh one-shot call skips compact scratch."},
  {"lsd_local_rows", nullptr, "Compact check capacity. Positive rows require positive columns."},
  {"lsd_overflow_slots", nullptr,
   "Maximum dense overflow workers, capped by occupancy and chunk size.\n"
   "Values above 1 require compact LSD. Its scratch and shared original-ID\n"
   "queue are reserved before sizing compact workers, and the pool refills\n"
   "across failed shots."},
  {"small_cluster_enum_max_bits", nullptr,
   "Tiny-cluster enumeration runs only on the CPU. 0 is accepted and any\n"
   "nonzero value raises ValueError."},
  {"osd_refine", nullptr,
   "Witness limit for OSD-0 refinement. Matches the CPU corrections on the\n"
   "same repair rows for float and integer lanes."},
  {"lsd_refine", nullptr,
   "Witness limit for LSD-0 refinement. Matches the CPU corrections on the\n"
   "ordinary, wide and wider LSD kernels (bits_per_step=1, no\n"
   "lsd_local_columns, checks <= bits and at most 22,528 checks, or 8,192\n"
   "above 512 cooperative threads) on float and integer lanes. Positive\n"
   "values are rejected for other shapes. It changes decoded bits."},
  {"logical_observables", "array-like, optional",
   "Logical projection matrix. If given, decode and batch_decode return\n"
   "observable predictions."},
};
template <class T, int K> static const char *cuda_class_doc(const char *name) {
  static constexpr const char *kFamily[] = {
    "BP", "OSD-0", "LSD-0", "BP+OSD-0", "BP+LSD-0", "serial-ensemble BP",
    "serial-ensemble BP+OSD-0", "serial-ensemble BP+LSD-0"};
  // Name the public call that builds each kind, matching the CPU docstrings.
  static constexpr const char *kFront[] = {
    "BpDecoder(..., ", "OsdDecoder(..., ", "LsdDecoder(..., ", "BpOsdDecoder(..., ", "BpLsdDecoder(..., ",
    "Vibe(..., repair=None, ", "Vibe(..., repair='osd', ", "Vibe(..., repair='lsd', "};
  static const std::string doc = [name] {
    const std::string dtype = std::is_same_v<T, float> ? "float32" : "float64";
    const std::string twin(name, std::strlen(name) - std::strlen("_cuda"));
    std::string text = "\n" + dtype + " CUDA " + kFamily[K] + ", built by ``ldpc." + kFront[K] +
        "backend='cuda')``.\n\nIt solves the same problem as its CPU twin\n``" + twin +
        "`` and gives every shared keyword the same meaning.\nIt adds the "
        "CUDA execution keywords (device, chunk, block width,\ngraphs, transfers, repair scratch)";
    if (K >= 5) text += " and member cutoff, rejects\nproduct_sum_* and allow_approximate_math "
                        "(a min-sum ensemble has no\nproduct-sum update)";
    if (K == 2 || K == 4 || K == 7) text += ",\nrejects nonzero small_cluster_enum_max_bits";
    text += ", and raises an error\nfor CPU-only options. Corrections are uint8 "
            "arrays. Posteriors and\nrepair use " + dtype + ".\n";
    if (!std::is_same_v<T, float> && K != 1 && K != 2)
      text += "BP messages use floating point. Integer messages (``precision='i16'``\n"
              "or ``'i8'``) use the float32 class and are rejected here.\n";
    const auto group = [&](auto keep) {
      std::string body;
      for (const auto &row : kCudaKeywords) {
        if (!row.fallback || !(row.kinds >> K & 1u) || !keep(row.kinds)) continue;
        const CudaKeywordDoc *note = nullptr;
        const char *doc_key = row.name;
        if (std::strcmp(row.name, "refinement") == 0) doc_key = (kLsdKinds >> K & 1u) ? "lsd_refine" : "osd_refine";
        for (const auto &d : kCudaKeywordDocs)
          if (std::strcmp(d.name, doc_key) == 0) note = &d;
        std::string head = note && note->heading ? note->heading : row.type;
        if (*row.fallback && !(note && note->heading && std::strstr(note->heading, "optional"))) {
          std::string value = row.fallback;
          if (value.rfind("_core.", 0) == 0) value.erase(0, 6);
          head += value == "None" ? ", optional" : ", default=" + value;
        }
        body += std::string(row.name) + " : " + head + "\n";
        std::string lines = note ? note->body : row.doc;
        for (size_t at = 0; at <= lines.size();) {
          const size_t end = std::min(lines.find('\n', at), lines.size());
          body += "    " + lines.substr(at, end - at) + "\n";
          at = end + 1;
        }
      }
      text += body;
    };
    const auto ensemble = [](unsigned kinds) { return kinds == kEnsembleKinds; };
    const auto repair = [](unsigned kinds) {
      return kinds == kOsdKinds || kinds == kLsdKinds || kinds == kHistoryKinds;
    };
    text += "\nParameters\n----------\npcm : PCM or array-like\n"
            "    Binary parity-check matrix, copied at construction.\n";
    group([&](unsigned kinds) { return !ensemble(kinds) && !repair(kinds); });
    group(ensemble);
    group(repair);
    return text + "\nNotes\n-----\nSingle-shot and batch calls release the GIL. An overlapping "
                  "call on one\ndecoder raises ``CUDA decoder is already in use``. Use one decoder "
                  "per\nconcurrent caller. ``num_threads`` is accepted for compatibility and must "
                  "be\nnon-negative. ``cooperative_threads`` and ``chunk_shots`` configure device "
                  "work.\n``batch_converged`` and ``batch_satisfied`` return ``uint8`` copies "
                  "(0 or 1)\nof the last batch's BP-convergence and final-satisfaction "
                  "flags with shape\n``(shots,)``. ``batch_selected_members`` returns an ``int32`` "
                  "copy of the\nselected member IDs with shape ``(shots,)``, using -1 when none "
                  "was selected.\nThese three properties raise ``RuntimeError`` while the decoder "
                  "is in use.\n";
  }();
  return doc.c_str();
}
static constexpr const char *kWarmDoc = R"doc(Prepare workspace and graphs for a batch of ``shots`` rows.

Runs all-zero syndromes through the normal decode path to allocate device
scratch, choose the automatic chunk size, capture CUDA graphs for one-shot
chunks and size the host output buffers.

Parameters
----------
shots : int
    Number of shots to prepare. 0 does nothing.

Notes
-----
Host readback arrays (``batch_converged``, ``batch_satisfied`` and others,
plus ``batch_posteriors`` when ``collect_posteriors=True``) hold warm-up
outputs up to the warmed chunk and zeros past it. Ignore them until a real
decode runs.
)doc";
static constexpr const char *kExecutionRecordDoc = R"doc(Return the dispatch plan for ``shots`` rows without running a decode.

Parameters
----------
shots : int
    Number of shots in the planned call.
logical : bool, default=False
    Whether the call returns logical rows.

Returns
-------
dict
    Dictionary with ``fields`` (name to string), ``fingerprint`` and
    ``fingerprint_kind``. Ensemble decoders also include ``path_capacity``
    with the member tasks in the largest launch (``requested``), the tasks
    that fit on the device at once (``available``), the ``rounds`` needed
    to run them, ``paths`` (member count) and ``unit``
    (``'device tasks'``).
)doc";
static constexpr const char *kLsdExecutionRecordDoc = R"doc(Return the dispatch plan for ``shots`` rows without running a decode.

Parameters
----------
shots : int
    Number of shots in the planned call.
logical : bool, default=False
    Whether the call returns logical rows.

Returns
-------
dict
    Dictionary with ``fields`` (name to string), ``fingerprint`` and
    ``fingerprint_kind``. Ensemble decoders also include ``path_capacity``
    with the member tasks in the largest launch (``requested``), the tasks
    that fit on the device at once (``available``), the ``rounds`` needed
    to run them, ``paths`` (member count) and ``unit``
    (``'device tasks'``).

Notes
-----
``head.repair_kernel`` (and ``tail.repair_kernel`` for a tail chunk) lists the
LSD-0 kernels that repair can launch in that chunk, joined by ``|`` with the
full launch first. The kernel names are ``lsd0``, ``lsd0-wide`` (dense, 2,049
to 8,192 checks), ``lsd0-wider`` (dense, 8,193 to 22,528 checks, up to 512
threads), ``radix`` (128-thread LLR tile sort with bits_per_step > 1, at least
512 bits, no compact columns and state fitting prepared shared memory) and
``one-warp`` (32 threads). ``+certified`` marks launches that enable certified
waves from round one (float32, LLR order, one bit per step, dense checks <=
bits, no compact coordinates, and up to 2,048 checks for ``lsd0`` or
``one-warp``, 8,192 for ``lsd0-wide`` and 22,528 for ``lsd0-wider``).
``+refine`` marks launches with post-LSD-0 refinement enabled (positive
witness count on ``lsd0``, ``one-warp``, ``lsd0-wide`` or ``lsd0-wider``).
Gathered repair batches also include the single-shot-width kernel used for a
smaller final flush. When ``lsd_local_columns`` is set, the list also includes
the dense kernel used for single-row solves and for the overflow pool in
larger calls.)doc";
static const char *const kCudaDecodeDoc = R"doc(Decode one binary syndrome on CUDA.

Parameters
----------
syndrome : array-like
    Binary row of shape (check_count,).

Returns
-------
correction : numpy.ndarray
    uint8 row of shape (logical_count,) when logical_observables is given,
    otherwise (bit_count,).
)doc";

static const char *const kCudaSolverDecodeDoc = R"doc(Decode one binary syndrome on CUDA.

Parameters
----------
syndrome : array-like
    Binary row of shape (check_count,).
llrs : array-like, optional
    Finite signed LLRs of shape (bit_count,), used instead of the stored
    channel for this call. Uses the stored channel if omitted.

Returns
-------
correction : numpy.ndarray
    uint8 row of shape (logical_count,) when logical_observables is given,
    otherwise (bit_count,).
)doc";

// decode_correction and batch_decode_correction always return physical rows.
static const char *const kCudaDecodeCorrectionDoc = R"doc(Decode one binary syndrome on CUDA and return the physical correction.

Parameters
----------
syndrome : array-like
    Binary row of shape (check_count,).
llrs : array-like, optional
    Standalone solvers only. Finite signed LLRs of shape (bit_count,), used
    instead of the stored channel for this call.

Returns
-------
correction : numpy.ndarray
    uint8 row of shape (bit_count,).
)doc";

static const char *const kCudaBatchCorrectionDoc = R"doc(Decode a batch of binary syndromes on CUDA and return the physical corrections.

Parameters
----------
syndromes : array-like
    Binary matrix of shape (shots, check_count).
num_threads : int, default=0
    Ignored on CUDA (no host worker threads are used). Must be non-negative.
details : bool, default=False
    If True, return ``(rows, details)``, where ``details`` is a ``BatchDetails``
    with BP ``iterations``, ``converged`` (True when BP, a member or repair
    satisfied the syndrome) and, on ensembles, ``selected_member``. Unpublished
    fields are ``None``. Unsolved shots still return a row with
    ``details.converged`` set to False.

Returns
-------
result : numpy.ndarray or tuple
    uint8 correction matrix with ``bit_count`` columns, or ``(rows, details)``
    when ``details=True``.
)doc";

template <class T, int K>
static void bind_cuda_class(nb::module_ &m, const char *name) {
  using C = CudaBound<T, K>;
  auto cls =
      nb::class_<C>(m, name, cuda_class_doc<T, K>(name))
          .def(
              "__init__",
              [](C *self, nb::object pcm, nb::kwargs kwargs) {
                new (self) C(pcm, kwargs);
              },
              nb::sig(cuda_init_signature<K>().c_str()), "pcm"_a, "kwargs"_a, cuda_class_doc<T, K>(name));
  if constexpr (C::standalone) {
    const auto rows_of = [](C& s, nb::object input, int threads, bool details, nb::object llrs, bool logical,
                            bool bit_packed) -> nb::object {
      if (!llrs.is_none()) return s.solve_rows(input, llrs, threads, logical, details, bit_packed);
      BatchDetails record;
      auto rows = s.batch(input, threads, logical, details ? &record : nullptr, bit_packed);
      if (!details) return rows;
      return nb::make_tuple(rows, nb::cast(std::move(record)));
    };
    static constexpr const char* doc =
        "Solve a batch of syndromes of shape (shots, check_count).\n\n"
        "llrs, of shape (shots, bit_count), gives log((1 - p) / p) per shot in place of the stored LLRs. "
        "The solver visits bits with smaller LLRs first, breaking ties in the solver's order. "
        "Refinement scores candidates using the stored channel. "
        "When bit_packed=True is supported and set, input and output pack eight values per byte, low bit first.";
    cls.def("batch_decode",
            [rows_of](C& s, nb::object input, int threads, bool details, nb::object llrs, bool bit_packed) {
              return rows_of(s, input, threads, details, llrs, s.logical_output(), bit_packed);
            }, nb::sig(ldpc_py::kSolverBatchDecodeSig),
            "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false, "llrs"_a = nb::none(),
            "bit_packed"_a = false, doc)
        .def("batch_decode_correction",
             [rows_of](C& s, nb::object input, int threads, bool details, nb::object llrs) {
               return rows_of(s, input, threads, details, llrs, false, false);
             }, nb::sig(ldpc_py::kSolverBatchCorrectionSig),
             "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false, "llrs"_a = nb::none(), doc);
  } else {
    cls
          .def(
              "batch_decode",
              [](C &s, nb::object input, int threads, bool details, bool bit_packed) -> nb::object {
                BatchDetails record;
                nb::object rows = s.batch(input, threads, s.logical_output(), details ? &record : nullptr, bit_packed);
                if (!details) return rows;
                return nb::make_tuple(rows, nb::cast(std::move(record)));
              },
              nb::sig((std::string("def batch_decode(self, syndromes: object, *, num_threads: int = 0, details: bool = False, "
                                   "bit_packed: bool = False) -> ") + kCudaBatchType).c_str()),
              "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false, "bit_packed"_a = false,
              R"doc(Decode a batch of binary syndromes on CUDA.

Parameters
----------
syndromes : array-like
    Binary matrix of shape (shots, check_count).
num_threads : int, default=0
    Ignored on CUDA (no host worker threads are used). Must be non-negative.
details : bool, default=False
    If True, return ``(rows, details)``, where ``details`` is a ``BatchDetails``
    with BP ``iterations``, ``converged`` (True when BP, a member or repair
    satisfied the syndrome) and, on ensembles, ``selected_member``. Unpublished
    fields are ``None``. Unsolved shots still return a row with
    ``details.converged`` set to False.
)doc" LDPC_DOC_BIT_PACKED R"doc(
Returns
-------
result : numpy.ndarray or tuple
    uint8 matrix with ``logical_count`` columns when ``logical_observables`` is
    set and ``bit_count`` columns otherwise (packed eight values per byte when
    ``bit_packed=True``), or ``(rows, details)`` when ``details=True``.
)doc")
          .def(
              "batch_decode_correction",
              [](C &s, nb::object input, int threads, bool details) -> nb::object {
                if (!details) return s.batch(input, threads, false);
                BatchDetails record;
                nb::object rows = s.batch(input, threads, false, &record);
                return nb::make_tuple(rows, nb::cast(std::move(record)));
              },
              nb::sig("def batch_decode_correction(self, syndromes: object, *, num_threads: int = 0, details: bool = False) -> "
                      "Annotated[NDArray[numpy.uint8], dict(shape=(None, None))] | "
                      "tuple[Annotated[NDArray[numpy.uint8], dict(shape=(None, None))], BatchDetails]"),
              "syndromes"_a, nb::kw_only(), "num_threads"_a = 0, "details"_a = false, kCudaBatchCorrectionDoc);
  }
  cls
          .def(
              "batch_decode_device_into",
              [](C& s, nb::object input, nb::object output, bool logical, bool defer) {
                s.device_batch(std::move(input), std::move(output), logical, defer);
              }, "syndromes"_a, "output"_a, nb::kw_only(), "logical"_a = false,
              "defer_validation"_a = false,
              R"doc(Decode resident CUDA byte arrays and wait for completion.

Parameters
----------
syndromes : object
    CUDA Array Interface v3 uint8 array of shape (shots, checks), C-contiguous.
output : object
    Writable, disjoint CUDA array of shape (shots, bits), or (shots, logicals).
logical : bool, default=False
    Write logical predictions. Requires logical_observables at construction.
defer_validation : bool, default=False
    Check binary input inside the decode instead of before it (see Notes).

Notes
-----
Both arrays must use the decoder device and CUDA context. Producer streams
are joined through events and array owners are kept alive until completion.
At most chunk_shots rows are accepted (when automatic, the chunk size of a
matching host call). Binary validation and configured metadata transfer to
the host, while syndrome and output arrays stay on the device. Host posterior,
status, iteration and repair-count properties match standard batch calls.
Raises ValueError while borrowed by a window decoder.

By default a syndrome byte above 1 raises ``ValueError`` ('syndrome entries
must be binary') before any decoder work, leaving the output array, metadata
and repair counters unchanged. With ``defer_validation=True`` the check runs
during decoding, saving a host join and kernel launch. A byte above 1 raises
the same error after the call (before any other error), leaving that call's
output, metadata and counters unspecified without writing any other caller
memory. Binary input gives byte-identical results in both modes.
)doc")
          .def(
              "warm",
              [](C &s, size_t shots) {
                s.warm(shots, s.logical_output());
              },
              "shots"_a, kWarmDoc)
          .def("update_llrs",
               [](C &s, const ldpc_py::LlrArg<double> &llrs) {
                 s.set_channel_llrs(llrs.over(static_cast<size_t>(s.engine->bit_count())).vector());
               },
               "channel_llrs"_a,
               "Replace the channel LLRs with one finite value per column, or a single finite value for all.")
          .def("update_channel_probs",
               [](C &s, const ldpc_py::ChannelArg<double> &probs) { s.set_channel_probs(probs.vector()); },
               "channel_probs"_a, "Replace finite BSC channel probabilities.")
          .def_prop_ro("has_logical_observables",
                       [](const C &self) {
                         return self.engine->has_logical_observables();
                       })
          .def_prop_ro("backend", [](const C &) { return "cuda"; })
          .def_prop_ro("precision",
                       [](const C &s) {
                         return s.options.gpu.message_bits == 16
                                    ? "i16"
                                    : (s.options.gpu.message_bits == 8
                                           ? "i8"
                                           : (sizeof(T) == 4 ? "f32" : "f64"));
                       })
          .def_prop_ro("bit_count",
                       [](const C &s) { return s.engine->bit_count(); })
          .def_prop_ro("check_count",
                       [](const C &s) { return s.engine->check_count(); })
          .def_prop_ro("logical_count",
                       [](const C &s) { return s.engine->logical_count(); },
                       "Number of logical observables (0 if none).")
          .def_prop_ro(
              "log_prob_ratios",
              [](const C &s) {
                const auto &v = s.idle_engine()->posteriors();
                const size_t n = s.engine->bit_count();
                return floats_to_ndarray(
                    v.size() >= n ? std::vector<T>(v.end() - n, v.end())
                                  : std::vector<T>{});
              },
              nb::rv_policy::move,
              "The last published shot's posterior LLRs.\n\nReturns\n-------\nnumpy.ndarray of float32 (F32) or float64 (F64), shape (bit_count,) or (0,)\n"
              "    Independent copy of the last published shot's posterior LLRs. Empty\n"
              "    when posterior collection is disabled or no row is available."
              "\n\nRaises\n------\nRuntimeError\n    If the decoder is already in use.")
          .def_prop_ro(
              "batch_posteriors",
              [](const C &s) {
                return floats_to_ndarray(s.idle_engine()->posteriors());
              },
              nb::rv_policy::move,
              "The last batch's published posterior LLRs.\n\nReturns\n-------\nnumpy.ndarray of float32 (F32) or float64 (F64), shape (shots * bit_count,) or (0,)\n"
              "    Independent copy of the published posteriors in shot-major order. Empty\n"
              "    when posterior collection is disabled or no rows are available."
              "\n\nRaises\n------\nRuntimeError\n    If the decoder is already in use.")
          .def_prop_ro("last_selected_member",
                       [](const C &s) {
                         return s.idle_engine()->selected_members().empty()
                                    ? -1
                                    : s.idle_engine()->selected_members().back();
                       })
          .def_prop_ro(
              "batch_converged",
              [](const C &s) {
                return bytes_to_ndarray(s.idle_engine()->converged());
              },
              nb::rv_policy::move)
          .def_prop_ro(
              "batch_satisfied",
              [](const C &s) {
                return bytes_to_ndarray(s.idle_engine()->satisfied());
              },
              nb::rv_policy::move)
          .def_prop_ro(
              "batch_selected_members",
              [](const C &s) {
                return ints_to_ndarray(s.idle_engine()->selected_members());
              },
              nb::rv_policy::move)
          .def_prop_ro("graph_launches",
                       [](const C &s) { return s.idle_engine()->graph_launches(); },
                       "Number of CUDA graph launches executed on the device so far. Calls "
                       "answered without a launch (such as an all-zero shot using a stored "
                       "result) do not add to it.")
          .def_prop_ro("graph_captures",
                       [](const C &s) { return s.idle_engine()->graph_captures(); })
          .def_prop_ro("cached_graph_count",
                       [](const C &s) { return s.idle_engine()->cached_graph_count(); })
          .def_prop_ro("pinned_workspace_bytes",
                       [](const C &s) { return s.idle_engine()->pinned_workspace_bytes(); })
          .def_prop_ro(
              "device_workspace_bytes",
              [](const C &s) { return s.idle_engine()->device_workspace_bytes(); })
          .def_prop_ro("_resolved_configuration", [](const C &s) {
            return copy_cuda_configuration(s.configuration);
          }, "Independent dict of resolved constructor values accepted by this binding, "
             "including channel priors. Call configuration() on the decoder returned by "
             "Vibe for the original build keywords.")
          .def_prop_ro("inference_record", [](const C &s) {
            return cuda_configuration_record(s.idle_engine()->inference_record(), C::ensemble);
          })
          .def_prop_ro("counters", [](const C& s) -> nb::object {
            const auto* work = s.idle_engine()->work_counters();
            if (!work) return nb::dict();
            nb::dict result;
            result["executed_member_rounds"] = (*work)[ldpc::gpu::ExecutedMemberRounds];
            result["published_member_rounds"] = (*work)[ldpc::gpu::PublishedMemberRounds];
            result["admitted_candidates"] = (*work)[ldpc::gpu::AdmittedCandidates];
            result["published_shot_rounds"] = (*work)[ldpc::gpu::PublishedShotRounds];
            return result;
          });
  const auto execution_record = [](const C& s, size_t shots, bool logical) {
    auto record = cuda_configuration_record(s.idle_engine()->execution_record(shots, logical));
    // Include the call's path capacity in ensemble execution records.
    if constexpr ((kEnsembleKinds >> K & 1u) != 0)
      record["path_capacity"] =
          ldpc_py::path_capacity_readback::path_capacity_dict(s.idle_engine()->path_capacity(shots, logical));
    return record;
  };
  if constexpr ((kEnsembleKinds >> K & 1u) != 0)
    cls.def_prop_ro("_path_capacity", [](const C& s) {
      return ldpc_py::path_capacity_readback::path_capacity_dict(s.idle_engine()->path_capacity());
    }, ldpc_py::path_capacity_readback::kPathCapacityDoc);
  // Only LSD decoders report repair_kernel, so only they document it.
  if constexpr ((kLsdKinds >> K & 1u) != 0)
    cls.def("execution_record", execution_record, "shots"_a, "logical"_a = false, kLsdExecutionRecordDoc);
  else
    cls.def("execution_record", execution_record, "shots"_a, "logical"_a = false, kExecutionRecordDoc);
  // Expose private hooks (`_PRIVATE_KEYWORDS` in Python) with a leading
  // underscore, matching the CPU twins.
  static constexpr const char *kPrivateHooks[] = {
    "check_syndrome", "syndrome_check_interval", "product_sum_offset", "product_sum_normalization",
    "product_sum_clamp", "sticky_posterior", "candidate_tie_shift", "small_cluster_enum_max_bits",
    "score_arithmetic", "layered_colouring"};
  for (const auto &row : kCudaKeywords)
    if (row.read && (row.kinds >> K & 1u)) {
      const std::string name = row.name;
      const bool width = name == "fractional_bits" || name == "integer_bits" ||
                         name == "posterior_integer_bits";
      const bool hook = std::any_of(std::begin(kPrivateHooks), std::end(kPrivateHooks),
                                    [&](const char *h) { return name == h; });
      const std::string property = (hook ? "_" : "") + name;
      cls.def_prop_ro(property.c_str(), [name, width](const C &s) -> nb::object {
            if (width && s.options.gpu.message_bits == 0) return nb::none();
            return s.configuration.contains(name.c_str())
                       ? copy_cuda_configuration(s.configuration[name.c_str()])
                       : nb::none();
          },
          nb::for_getter(nb::sig(("def " + property + "(self, /) -> " + row.read).c_str())),
          row.doc);
    }
  // The final syndrome check includes repair on every pipeline.
  const auto satisfied = [](const C &s) {
    const auto &flags = s.idle_engine()->satisfied();
    return !flags.empty() && flags.back() != 0;
  };
  if constexpr (K == 0 || K == 5)
    cls.def_prop_ro("converged", satisfied, "Whether the last shot's BP stage converged.");
  else
    cls.def_prop_ro("converged", satisfied, "Whether the last shot's correction satisfies its syndrome.");
  // Match the CPU bare ensemble's llr_history property, as it has no repair
  // stage.
  if constexpr (K == 5)
    cls.def_prop_ro("llr_history", [](const C &) { return "final"; },
                    "Always ``'final'``. A bare ensemble has no repair stage and keeps no "
                    "round-minimum plane. Ensembles built by ``Vibe(..., repair='lsd')`` or "
                    "``repair='osd'`` set this via ``llr_history``.");
  if constexpr (!C::standalone)
    cls.def_prop_ro("iter", [](const C &s) {
      const auto &iterations = s.idle_engine()->iterations();
      return iterations.empty() ? 0 : iterations.back();
    }, "BP iterations of the last shot.");
  if constexpr (K == 3 || K == 4 || K == 6 || K == 7)
    cls.def_prop_ro("bp_converged", [](const C &s) {
      const auto &converged = s.idle_engine()->converged();
      return !converged.empty() && converged.back() != 0;
    }, "Whether the last shot's BP stage converged, before any repair.");
  // Expose both repair counters on every kind, returning 0 when unused.
  cls.def_prop_ro("osd_invocations", [](const C &s) {
    return s.options.repair == ldpc::gpu::Repair::Osd ? s.idle_engine()->repair_invocations() : 0;
  }, "OSD solves run by the last call (0 without an OSD stage).");
  cls.def_prop_ro("lsd_invocations", [](const C &s) {
    return s.options.repair == ldpc::gpu::Repair::Lsd ? s.idle_engine()->repair_invocations() : 0;
  }, "LSD solves run by the last call (0 without an LSD stage).");
  if constexpr (K == 7)
    cls.def_prop_ro("lsd_refine_counters", [](const C &s) -> nb::object {
      const auto refine = s.idle_engine()->refine_counts();
      if (!refine) return nb::none();
      nb::dict out;
      out["lsd_refine_solves"] = refine->solves;
      out["lsd_refine_shots"] = refine->shots;
      out["lsd_refine_admissions"] = refine->admissions;
      out["lsd_refine_witnesses"] = refine->witnesses;
      out["lsd_refine_moves"] = refine->moves;
      out["lsd_refine_arena_full"] = refine->arena_full;
      out["lsd_refine_arena_full_shots"] = refine->arena_full_shots;
      return out;
    }, "Dict of lsd_refine_* counts from the last call when refinement > 0 and\n"
       "collect_statistics is True (all 0 at ensemble_size=1, the direct bypass,\n"
       "as on the CPU), or None otherwise.");
  if constexpr (C::ensemble)
    cls.def_prop_ro("_failure_aggregation_policy", [](const C &s) {
      const auto& o = s.idle_engine()->options();
      return ldpc::ensemble_detail::failure_aggregation_policy(
          o.members.size(), o.failure_aggregate);
    }, "Versioned failed-shot policy used by this configuration. 'both' resolves to "
       "first_two_normalised when there is no repair stage or at most two "
       "members.");
  // Standalone solvers accept per-call `llrs=` in place of the stored
  // channel. Decoders with BP always use their stored channel.
  if constexpr (C::standalone) {
    cls.def(
        "decode",
        [](C &s, nb::object syndrome, nb::object llrs, int threads) {
          check_num_threads(threads);
          return s.decode(syndrome, s.logical_output(), llrs.is_none() ? nullptr : &llrs);
        },
        "syndrome"_a, "llrs"_a = nb::none(), nb::kw_only(), "num_threads"_a = 0, kCudaSolverDecodeDoc);
    cls.def(
        "decode_correction",
        [](C &s, nb::object syndrome, nb::object llrs, int threads) {
          check_num_threads(threads);
          return s.decode(syndrome, false, llrs.is_none() ? nullptr : &llrs);
        },
        "syndrome"_a, "llrs"_a = nb::none(), nb::kw_only(), "num_threads"_a = 0, kCudaDecodeCorrectionDoc);
  } else {
    cls.def(
        "decode",
        [](C &s, nb::object syndrome, int threads) { check_num_threads(threads); return s.decode(syndrome, s.logical_output()); },
        "syndrome"_a, nb::kw_only(), "num_threads"_a = 0, kCudaDecodeDoc);
    cls.def(
        "decode_correction",
        [](C &s, nb::object syndrome, int threads) { check_num_threads(threads); return s.decode(syndrome, false); },
        "syndrome"_a, nb::kw_only(), "num_threads"_a = 0, kCudaDecodeCorrectionDoc);
  }
}
template <class T>
static void bind_cuda_kind(nb::module_ &m, const char *name,
                           const std::string &kind) {
  if (kind == "bp")
    bind_cuda_class<T, 0>(m, name);
  else if (kind == "osd")
    bind_cuda_class<T, 1>(m, name);
  else if (kind == "lsd")
    bind_cuda_class<T, 2>(m, name);
  else if (kind == "bp_osd")
    bind_cuda_class<T, 3>(m, name);
  else if (kind == "bp_lsd")
    bind_cuda_class<T, 4>(m, name);
  else if (kind == "ensemble_bp")
    bind_cuda_class<T, 5>(m, name);
  else if (kind == "ensemble_bp_osd")
    bind_cuda_class<T, 6>(m, name);
  else if (kind == "ensemble_bp_lsd")
    bind_cuda_class<T, 7>(m, name);
}

// For window composition, resolve the native engine once at construction.
// The window binding retains the Python objects for its lifetime.
template<class T, int K>
static void window_gpu_engine_kind(nb::handle object, ldpc::gpu::Pipeline<T>*& result,
                                  std::vector<CudaWindowLease>& leases) {
  CudaBound<T, K>* bound = nullptr;
  if (nb::try_cast(object, bound, false) && bound) {
    bound->call_state->require_idle();
    if (bound->solver_override)
      throw nb::value_error("decode with the configured channel before borrowing a CUDA decoder that decoded with llrs=");
    // Windows use the inner decoder's stored channel, so reject a standalone
    // decoder that has none set.
    if constexpr (CudaBound<T, K>::standalone)
      if (!bound->channel_present)
        throw nb::value_error("set channel_probs or channel_llrs before decode");
    if (std::none_of(leases.begin(), leases.end(), [&](const auto& lease) {
          return lease.state == bound->call_state;
        }))
      leases.emplace_back(bound->call_state);
    result = bound->engine.get();
  }
}
template<class T, int... K>
static ldpc::gpu::Pipeline<T>* window_gpu_engine_impl(
    nb::handle object, std::vector<CudaWindowLease>& leases, std::integer_sequence<int, K...>) {
  ldpc::gpu::Pipeline<T>* result = nullptr;
  (window_gpu_engine_kind<T, K>(object, result, leases), ...);
  return result;
}
ldpc::gpu::Pipeline<float>* window_gpu_engine_f32(nb::handle object, std::vector<CudaWindowLease>& leases) {
  return window_gpu_engine_impl<float>(object, leases, std::make_integer_sequence<int, 8>{});
}
ldpc::gpu::Pipeline<double>* window_gpu_engine_f64(nb::handle object, std::vector<CudaWindowLease>& leases) {
  return window_gpu_engine_impl<double>(object, leases, std::make_integer_sequence<int, 8>{});
}
