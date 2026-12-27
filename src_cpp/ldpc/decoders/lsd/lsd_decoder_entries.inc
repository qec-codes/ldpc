// lsd_decoder_entries.inc
//
// LsdDecoder<T>'s construction and public entries: option validation, the
// constructors, the channel setters, solve / decode and their logical and
// prevalidated forms and the batch worker pool. The batch entries are the
// standalone families' (core/detail/standalone_repair_batch.hpp).
//
// Included once inside namespace ldpc by lsd_decoder.tpp; not a
// self-contained header.

// This class is order 0; ../higher_order/ holds the higher orders. The
// validation is here so that every constructor and clone shares it.
template <typename T>
void LsdDecoder<T>::validate_options(const LsdOptions<T>& options, int refine_max) {
    validate_lsd_options(options, refine_max);
}

template <typename T>
LsdDecoder<T>::LsdDecoder(const PCM& pcm, LsdOptions<T> options, int refine_max)
    : options_(options) {
    runtime::validate_process_simd_backend_cap();
    validate_options(options_, refine_max);
    enum_x_ = options_.small_cluster_enum_max_bits;
    PCM graph(pcm.check_count, pcm.bit_count, pcm.csr_ptr, pcm.csr_ind);
    // Reconstruct through the strict boundary, then derive one private CSC.
    // No decoder borrows or trims the caller's mutable storage.
    graph.ensure_csc();
    auto data = std::make_shared<lsd_detail::StaticData>();
    data->check_count = graph.check_count;
    data->bit_count = graph.bit_count;
    data->bit_words = std::max(1, gf2_words(graph.bit_count));
    data->row_ptr = graph.csr_ptr;
    data->row_ind = graph.csr_ind;
    data->col_ptr = graph.csc_ptr;
    data->col_ind = graph.csc_ind;
    if (data->bit_count > 0) tie_shift_ = options_.candidate_tie_shift % data->bit_count;
    if (tie_shift_ < 0) tie_shift_ += data->bit_count;
    // A row's columns stand in the order of their ranks, so that of equal keys
    // the first one is the cheapest candidate.
    const auto rank = [&](int bit) { return lsd_detail::cyclic_rank(bit, data->bit_count, tie_shift_); };
    for (size_t check = 0; check < static_cast<size_t>(data->check_count); ++check)
        std::sort(data->row_ind.begin() + data->row_ptr[check], data->row_ind.begin() + data->row_ptr[check + 1U],
                  [&](int lhs, int rhs) { return rank(lhs) < rank(rhs); });
    // The canonical CSC is also the column map every cluster's elimination
    // basis reads, so no second column graph is retained.
    data_ = std::move(data);

    // Cost weight of one boundary check on the scan selection path: the
    // only shape-dependent term of the cluster-parallel work gate.
    mean_row_degree_ = data_->check_count > 0
        ? static_cast<double>(data_->row_ind.size()) /
              static_cast<double>(data_->check_count)
        : 0.0;
    channel_llrs_.assign(static_cast<size_t>(data_->bit_count), static_cast<T>(0));
    request_llrs_scratch_.assign(
        static_cast<size_t>(data_->bit_count), static_cast<T>(0));
    allocate_shot_state();
}

// Per-clone workspace, sized once from the shared static data. Shared helper so
// the constructor and the clone constructor cannot drift apart on it.
template <typename T>
void LsdDecoder<T>::allocate_shot_state() {
    check_owner_.assign(static_cast<size_t>(data_->check_count), -1);
    check_stamp_.assign(static_cast<size_t>(data_->check_count), 0U);
    row_best_.assign(static_cast<size_t>(data_->check_count), lsd_detail::RowBest<T>{});
    in_boundary_.assign(static_cast<size_t>(data_->check_count), 0U);
    queued_.assign(static_cast<size_t>(data_->bit_count),
                   lsd_detail::QueuedSlot{0U, -1});
    epoch_ = 0;
    growth_keys_.assign(static_cast<size_t>(data_->bit_count), 0);
    correction_words_.assign(static_cast<size_t>(data_->bit_words), 0ULL);
    decoding_.assign(static_cast<size_t>(data_->bit_count), 0U);
    // Enumeration scratch, sized only when the option is on: a default decoder
    // carries two empty vectors and reads neither.
    if (enum_x_ > 0) {
        enum_stamp_.assign(static_cast<size_t>(data_->check_count), 0U);
        enum_pos_.assign(static_cast<size_t>(data_->check_count), 0);
        enum_epoch_ = 0U;
    }
    low_rows_.assign(static_cast<size_t>(data_->check_count), lsd_detail::RowLow<T>{});
    live_clusters_ = 0;
    clusters_.reserve(static_cast<size_t>(data_->check_count));
    selected_bits_.reserve(static_cast<size_t>(data_->check_count));
    selected_buckets_.reserve(static_cast<size_t>(data_->check_count));
    merge_ids_.reserve(8);
}

template <typename T>
LsdDecoder<T>::LsdDecoder(const LsdDecoder& src, CloneTag)
    : data_(src.data_),
      options_(src.options_),
      channel_llrs_(src.channel_llrs_),
      request_llrs_scratch_(
          static_cast<size_t>(src.data_->bit_count), static_cast<T>(0)),
      logical_projection_plan_(src.logical_projection_plan_),
      num_logicals_(src.num_logicals_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_),
      tie_shift_(src.tie_shift_),
      mean_row_degree_(src.mean_row_degree_),
      cluster_parallel_gate_(src.cluster_parallel_gate_),
      heap_promote_rows_(src.heap_promote_rows_),
      // Before allocate_shot_state(), which sizes the enumeration scratch on
      // it: a clone of an enumerating decoder enumerates.
      enum_x_(src.enum_x_),
      refines_(src.refines_),
      low_index_gate_(src.low_index_gate_) {
    allocate_shot_state();
    logical_decoding_.assign(static_cast<size_t>(num_logicals_), 0U);
    if (src.refine_) {
        refine_ = std::make_unique<lsd_detail::RefineState>();
        refine_->weights = src.refine_->weights;
        refine_->constants = src.refine_->constants;
    }
}

template <typename T>
void LsdDecoder<T>::set_channel_probs(const std::vector<T>& channel_probs) {
    if (!channel_detail::matches_bit_count(channel_probs.size(), data_->bit_count)) {
        LDPC_THROW("channel_probs size does not match bit_count");
    }
    channel_detail::validate_finite_channel_probabilities(channel_probs);
    // The refinement's weights first (the argument may alias channel_llrs_,
    // which the loop below overwrites, and a failed allocation then changes
    // nothing).
    std::shared_ptr<const std::vector<std::int64_t>> weights;
    if (options_.lsd_refine > 0) {
        weights = std::make_shared<const std::vector<std::int64_t>>(
            channel_detail::fixed_prior_weights_from_probs<T>(channel_probs));
        if (!refine_) refine_ = std::make_unique<lsd_detail::RefineState>();
    }
    for (int bit = 0; bit < data_->bit_count; ++bit) {
        channel_llrs_[static_cast<size_t>(bit)] =
            channel_detail::bsc_prob_to_llr_prevalidated<T>(
                channel_probs[static_cast<size_t>(bit)]);
    }
    if (weights) set_refine_priors(std::move(weights), lsd_detail::refine_pipeline_constants(options_.lsd_refine));
    ++config_version_;
}

template <typename T>
void LsdDecoder<T>::weigh_channel_llrs() {
    if (options_.lsd_refine == 0) return;
    if (!refine_) refine_ = std::make_unique<lsd_detail::RefineState>();
    set_refine_priors(std::make_shared<const std::vector<std::int64_t>>(
                          channel_detail::fixed_prior_weights_from_llrs<T>(channel_llrs_)),
                      lsd_detail::refine_pipeline_constants(options_.lsd_refine));
}

template <typename T>
void LsdDecoder<T>::set_channel_llrs(const std::vector<T>& llrs) {
    if (!channel_detail::matches_bit_count(llrs.size(), data_->bit_count)) {
        LDPC_THROW("channel_llrs size does not match bit_count");
    }
    channel_detail::validate_finite_llrs(llrs);
    std::shared_ptr<const std::vector<std::int64_t>> weights;
    if (options_.lsd_refine > 0) {
        weights = std::make_shared<const std::vector<std::int64_t>>(
            channel_detail::fixed_prior_weights_from_llrs<T>(llrs));
        if (!refine_) refine_ = std::make_unique<lsd_detail::RefineState>();
    }
    channel_llrs_ = llrs;
    if (weights) set_refine_priors(std::move(weights), lsd_detail::refine_pipeline_constants(options_.lsd_refine));
    ++config_version_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve(const std::vector<uint8_t>& syndrome,
                                                 const std::vector<T>& llrs) {
    syndrome_detail::validate(syndrome, data_->check_count);
    check_soft_input(llrs);
    run_solve_prevalidated(syndrome, llrs);
    return decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs) {
    run_solve_prevalidated(syndrome, llrs);
    return decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve_prevalidated_parallel(
    detail::SyndromeView syndrome,
    std::span<const T> llrs,
    int thread_budget) {
    run_solve_prevalidated_parallel(syndrome, llrs, thread_budget);
    return decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::decode(
    const std::vector<uint8_t>& syndrome) {
    // Full syndrome contract (length and binary entries). The configured
    // channel LLRs are validated when stored, so the O(N) finiteness scan in
    // `check_soft_input` is skipped here.
    syndrome_detail::validate(syndrome, data_->check_count);
    run_solve_prevalidated(syndrome, channel_llrs_);
    return decoding_;
}

template <typename T>
void LsdDecoder<T>::clear_logical_observables() {
    logical_projection_plan_.reset();
    num_logicals_ = 0;
    logical_enabled_ = false;
    logical_only_ = false;
    logical_decoding_.clear();
    ++config_version_;
    tls_pool_.clear();
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve_logical(
    const std::vector<uint8_t>& syndrome,
    const std::vector<T>& llrs) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    syndrome_detail::validate(syndrome, data_->check_count);
    check_soft_input(llrs);
    run_solve_prevalidated(syndrome, llrs);
    logical_projection_plan_->project_words(correction_words_.data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve_logical_prevalidated(
    detail::SyndromeView syndrome,
    std::span<const T> llrs) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    run_solve_prevalidated(syndrome, llrs);
    logical_projection_plan_->project_words(correction_words_.data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::solve_logical_prevalidated_parallel(
    detail::SyndromeView syndrome,
    std::span<const T> llrs,
    int thread_budget) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    run_solve_prevalidated_parallel(syndrome, llrs, thread_budget);
    logical_projection_plan_->project_words(correction_words_.data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
const std::vector<uint8_t>& LsdDecoder<T>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    if (!logical_enabled_) {
        LDPC_THROW("logical observables not set");
    }
    syndrome_detail::validate(syndrome, data_->check_count);
    run_solve_prevalidated(syndrome, channel_llrs_);
    logical_projection_plan_->project_words(correction_words_.data(),
                                            logical_decoding_);
    return logical_decoding_;
}

template <typename T>
int LsdDecoder<T>::prepare_tls(int thread_count, size_t shots) {
    tls_pool_.deactivate();
    if (last_config_version_ != config_version_) {
        for (int slot = 0; slot < tls_pool_.constructed(); ++slot) {
            auto& clone = tls_pool_[static_cast<size_t>(slot)];
            clone.channel_llrs_ = channel_llrs_;
            clone.logical_projection_plan_ = logical_projection_plan_;
            clone.num_logicals_ = num_logicals_;
            clone.logical_enabled_ = logical_enabled_;
            clone.logical_only_ = logical_only_;
            clone.refines_ = refines_;
            clone.logical_decoding_.assign(static_cast<size_t>(num_logicals_), 0U);
            if (refine_) {
                if (!clone.refine_) clone.refine_ = std::make_unique<lsd_detail::RefineState>();
                clone.refine_->weights = refine_->weights;
                clone.refine_->constants = refine_->constants;
            }
        }
        last_config_version_ = config_version_;
    }
    const int target = tls_pool_.target(shots, thread_count);
    // Each clone runs under bounded retention, so it is priced at that bound
    // (a function of the graph's shape); this owner keeps its own retention.
    const size_t slot = bounded_retained_byte_ceiling();
    size_t budget = 0;
    const int admitted = tls_pool_.activate_with_resolved_budget(
        target, options_.repair_pool_budget_bytes, slot, [&](int) {
            auto clone = std::make_unique<LsdDecoder>(*this, CloneTag{});
            clone->bound_retention();
            return clone;
        }, &budget);
    batch_worker_budget_decline_reason_ =
        admitted < target ? runtime::kExpensiveWorkerPoolBudgetDeclineReason
                          : "";
    last_batch_team_narrowing_ = runtime::team_narrowing(
        target, std::max(admitted, 1), decltype(tls_pool_)::complete_slot_byte_ceiling(slot), budget);
    return admitted;
}

template <typename T>
DecodeResult LsdDecoder<T>::decode(const DecodeRequest<T>& request) {
    if (!request.channel.has_value()) {
        LDPC_THROW("LsdDecoder requires a channel model (no soft input)");
    }
    syndrome_detail::validate(request.syndrome, data_->check_count);
    const auto& llrs = channel_detail::resolve_request_llrs(
        *request.channel, data_->bit_count, request_llrs_scratch_);
    const bool logical_only =
        request.logical_only && logical_enabled_;
    // The refinement scores a request by the request's own channel: its
    // weights stand in for this call alone (in a refinement state made for it
    // when the decoder holds none), and the decoder's own are back after it.
    std::shared_ptr<const std::vector<std::int64_t>> owner_weights;
    struct RestoreWeights {
        std::unique_ptr<lsd_detail::RefineState>& state;
        std::shared_ptr<const std::vector<std::int64_t>>& saved;
        bool armed = false, created = false;
        ~RestoreWeights() {
            if (!armed) return;
            if (created) state.reset();
            else state->weights = std::move(saved);
        }
    } restore{refine_, owner_weights};
    if (options_.lsd_refine > 0) {
        const auto* bsc = std::get_if<BinarySymmetricChannel<T>>(&*request.channel);
        auto request_weights = std::make_shared<const std::vector<std::int64_t>>(
            bsc ? channel_detail::fixed_prior_weights_from_probs<T>(bsc->probabilities)
                : channel_detail::fixed_prior_weights_from_llrs<T>(llrs));
        if (!refine_) {
            auto state = std::make_unique<lsd_detail::RefineState>();
            state->constants = lsd_detail::refine_pipeline_constants(options_.lsd_refine);
            refine_ = std::move(state);
            restore.created = true;
        }
        owner_weights = std::move(refine_->weights);
        refine_->weights = std::move(request_weights);
        restore.armed = true;
    }
    run_solve_prevalidated(request.syndrome, llrs);
    DecodeResult result;
    result.converged = last_satisfied_;
    if (!logical_only) result.output = decoding_;
    detail::StandaloneRepairBatch::project_request(*this, correction_words_.data(), result);
    return result;
}
