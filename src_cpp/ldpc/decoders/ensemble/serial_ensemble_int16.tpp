// serial_ensemble_int16.tpp
//
// The vertical int16 route of SerialScheduleEnsemble<T> (preparation, input
// view, one shot, one shot on a member team) and the finalisation of an int16
// shot, which the horizontal int16 executors in serial_ensemble_single_shot.tpp
// share. Included only by serial_schedule_ensemble.hpp, whose symbols it uses.
//
// A posterior stays in the message format until it becomes a member posterior;
// from there on the float code runs. A new int16 executor publishes through
// finalise_int16_dense_shot().

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT16_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT16_TPP

namespace ldpc {

// The vertical integer route's preparation, and why it is a
// sibling of prepare_horizontal_simd(). Horizontal and
// vertical each own a cross-shot object, but their schedules, scratch and
// batch-one adoption rules are distinct. This route prepares the shared member
// orders, processing order, quantised prior and transform together with the
// vertical CSC/wave state used by its W16/W32 cross-shot tile and its
// per-member batch-one executor.
//
// It also runs on every worker clone. Batch-one and any declined/delegated
// call may execute through a clone, so a clone that inherited nothing here
// would reach the executor with no layouts or output block. The parent's PCM
// is shared and already carries the complete immutable CSC view, so a clone
// repeats the preparation and not the matrix work.
template <typename T>
void SerialScheduleEnsemble<T>::prepare_vertical_int16() {
    ++preparations_;
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    // One uniform stride serves both axes, exactly as the any-axis route lays
    // it out; on this route every member is vertical, so every row of the
    // block is a bit permutation and the slack past `bit_count` is never read.
    any_axis_order_stride_ = std::max(checks, bits);
    const size_t stride = any_axis_order_stride_;
    if (stride != 0 &&
        members_.size() > std::numeric_limits<size_t>::max() / stride) {
        LDPC_THROW("vertical int16 order allocation size overflow");
    }
    horizontal_member_orders_.assign(members_.size() * stride, 0);
    if (stride != 0) {
        for (size_t member = 0; member < members_.size(); ++member) {
            const std::vector<int>& order = members_[member].order;
            std::copy(order.begin(), order.end(),
                      horizontal_member_orders_.begin() +
                          static_cast<std::ptrdiff_t>(member * stride));
        }
    }
    build_fixed_point_state();
    if (!pcm_->has_csc()) {
        LDPC_THROW("the vertical int16 route needs the matrix's CSC view");
    }
    simd_output_i16_ =
        std::make_unique<ensemble_simd::HorizontalBatchOutputI16>();
    chunk_block_shots_ = 0;
    vertical_i16_scratch_ =
        std::make_unique<ensemble_simd::VerticalI16Scratch>();
    // Prepared from a shape: `vertical_i16_prepare` reads the
    // graph, the member orders and the transform and never the syndrome row,
    // so the view handed over here carries none.
    ensemble_simd::VerticalBatchInputI16 shape_input =
        vertical_int16_input(detail::SyndromeView(),
                             ensemble_detail::ShotSyndromeState::Unknown, 1);
    shape_input.horizontal.shot_count = 0;
    shape_input.horizontal.syndromes = nullptr;
    shape_input.horizontal.shot_is_nonzero = nullptr;
    vertical_i16_shape_ = ensemble_simd::vertical_i16_prepare(
        *pcm_, shape_input, *vertical_i16_scratch_,
        bp_simd::vertical_wave_i16_backend() != runtime::CpuSimdBackend::Scalar &&
            backend_allows(bp_simd::vertical_wave_i16_backend()),
        backend_allows(runtime::CpuSimdBackend::Avx2));
}

// The one batch-of-one vertical integer input view, built once and read by
// both of this route's executors and by its preparation. The sibling of
// batch_one_int16_input(), and it exists for that function's reason: two
// copies of forty fields is exactly how two routes come to describe different
// calls.
template <typename T>
ensemble_simd::VerticalBatchInputI16
SerialScheduleEnsemble<T>::vertical_int16_input(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state,
    int thread_count) const {
    ensemble_simd::VerticalBatchInputI16 input;
    ensemble_simd::HorizontalBatchInputI16& graph = input.horizontal;
    graph.check_count = pcm_->check_count;
    graph.bit_count = pcm_->bit_count;
    graph.edge_count = static_cast<int>(pcm_->csr_ind.size());
    graph.csr_ptr = pcm_->csr_ptr.data();
    graph.csr_ind = pcm_->csr_ind.empty() ? nullptr : pcm_->csr_ind.data();
    graph.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
    graph.channel_llrs =
        channel_llrs_i16_.empty() ? nullptr : channel_llrs_i16_.data();
    graph.syndromes = syndrome.data();
    graph.shot_count = 1;
    graph.syndrome_stride = static_cast<size_t>(pcm_->check_count);
    graph.shot_is_nonzero = ensemble_detail::shot_state_flag(state);
    graph.member_orders = horizontal_member_orders_.data();
    graph.member_processing_order =
        horizontal_member_processing_order_.empty()
            ? nullptr
            : horizontal_member_processing_order_.data();
    graph.member_count = static_cast<int>(members_.size());
    // The bit permutations sit at the any-axis stride, which is where
    // prepare_vertical_int16() wrote them.
    graph.member_order_stride = any_axis_order_stride_;
    graph.correction_limit = options_.correction_limit;
    graph.max_iterations = options_.bp.max_iterations;
    graph.collect_statistics = options_.collect_statistics;
    graph.thread_count = thread_count;
    // `member_cutoff='arrival'`: the member team races its members (the
    // sequential executor ignores the flag).
    if (options_.arrival_cutoff) {
        graph.schedule_flags |= ensemble_simd::kScheduleArrival;
    }
    // The transform in the message format: quantised steps for the offset and
    // the clamp, the Q0.15 scale in the plan, and the float normalisation left
    // at one because it has no int16 spelling.
    graph.min_sum_offset = quantised_min_sum_offset_;
    graph.min_sum_normalization = 1;
    graph.min_sum_clamp = quantised_min_sum_clamp_;
    graph.fixed_point = fixed_point_plan_;
    input.csc_ptr = pcm_->csc_ptr.data();
    input.csc_ind = pcm_->csc_ind.data();
    input.csc_edge = pcm_->csc_edge.data();
    input.max_column_degree = static_cast<int>(max_column_degree());
    // `Off` is the hard disable: a lever that changes the kernel and not the
    // answer.
    input.wave_enabled =
        options_.vertical_wave_mode != SerialEnsembleVerticalWaveMode::Off &&
        ((bp_simd::vertical_wave_i16_backend() != runtime::CpuSimdBackend::Scalar &&
          backend_allows(bp_simd::vertical_wave_i16_backend())) ||
         (backend_allows(runtime::CpuSimdBackend::Avx2) &&
          bp_simd::vertical_wave_i16_avx2_available()));
    return input;
}

// The vertical integer executors' report, published the same way by the
// single-shot route and the member team.
template <typename T>
inline void SerialScheduleEnsemble<T>::publish_vertical_int16_report(
    const ensemble_simd::HorizontalBatchReport& report) {
    if (options_.collect_statistics) {
        add_backend_work_counters(counters_, report);
        counters_.effective_workers = report.effective_workers;
        counters_.effective_workers_min = report.effective_workers;
        publish_fixed_point_configuration_counters();
        publish_vertical_wave_occupancy(vertical_i16_shape_.occupancy,
                                       vertical_i16_shape_.decline_reason);
        if (int16_scalar_oracle()) {
            // Under a scalar cap the wave was never adopted, so every member
            // ran the scalar vertical iteration: the store's scalar oracle.
            counters_.auto_fallback_reason =
                ensemble_detail::kInt16ScalarOracleReason;
        }
    }
    // What `selected_backend` means on this route. `Avx512NodeLane` is the
    // horizontal batch-one kernel's name (its enumerator says "a lane is a
    // check row"), so the vertical wave kernel reports the plain AVX-512 kind
    // at width 16 and the scalar arm reports Scalar at width 1. The pair
    // (backend, last_selected_axis) is what tells a reader which kernel ran.
    counters_.selected_backend =
        serial_ensemble_plain_backend(report.selected_backend);
    counters_.selected_vector_width = report.selected_vector_width;
}

// The single-shot vertical integer route. The vertical twin of
// run_single_shot_int16(): the same shared tail, the same member-posterior
// boundary, the same counters (a different executor from both the horizontal
// batch-one node-lane path and the vertical multi-shot cross-shot tile).
template <typename T>
void SerialScheduleEnsemble<T>::run_single_shot_vertical_int16(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (!vertical_i16_scratch_ || !simd_output_i16_) {
        // Unreachable through any configured route: the route is resolved at
        // construction and prepares eagerly there. It would be a
        // wrong answer if it ever were, so it raises.
        LDPC_THROW("the vertical int16 route was not prepared");
    }
    const ensemble_simd::VerticalBatchInputI16 input =
        vertical_int16_input(syndrome, state, 1);
    secs_attach(*simd_output_i16_, true);
    attach_int16_history(*simd_output_i16_);
    const ensemble_simd::HorizontalBatchReport report =
        ensemble_simd::run_vertical_batch_i16(
            input, *simd_output_i16_, *vertical_i16_scratch_);
    publish_vertical_int16_report(report);
    finalise_int16_dense_shot(syndrome, output_policy, state, 1);
}

// The member team at int16 on the vertical axis. The same structure
// run_member_team_int16() runs (at most min(M, budget) workers on the member
// pace) with this route's per-member kernel. The
// policy's environment refusals are raised by its
// caller, in the order the float32 member team raises them.
template <typename T>
void SerialScheduleEnsemble<T>::run_member_team_vertical_int16(
    detail::SyndromeView syndrome,
    int num_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (!vertical_i16_scratch_ || !simd_output_i16_) {
        LDPC_THROW("the vertical int16 route was not prepared");
    }
    const int workers = std::max(
        1,
        std::min(resolve_member_team_threads(num_threads),
                 static_cast<int>(members_.size())));
    const ensemble_simd::VerticalBatchInputI16 input =
        vertical_int16_input(syndrome, state, workers);
    secs_attach(*simd_output_i16_, true);
    attach_int16_history(*simd_output_i16_);
    const ensemble_simd::HorizontalBatchReport report =
        ensemble_simd::run_vertical_batch_parallel_i16(
            input, *simd_output_i16_, *vertical_i16_scratch_);
    publish_vertical_int16_report(report);
    member_team_granted_ = report.effective_workers;
    // Under the arrival cutoff, the members whose proofs arrived first, to
    // which the finaliser restricts its candidates.
    if (report.arrival_raced) {
        arrival_admitted_ = report.arrival_admitted;
        arrival_admitted_active_ = true;
    }
    // The width the team was granted, handed to the scoring stage
    // exactly as every other member team hands it its own.
    finalise_int16_dense_shot(syndrome, output_policy, state,
                              report.effective_workers);
}

// The member-posterior boundary plus the shared tail, for every batch-one
// integer executor that publishes into `simd_output_i16_`.
template <typename T>
void SerialScheduleEnsemble<T>::publish_int16_selected_posterior(
    const std::int16_t* posteriors, bool zero_syndrome) {
    if (last_selected_member_ < 0) return;
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    node_lane_selected_posterior_.resize(bits);
    // Integer executors never populate the scalar member decoder. The
    // algebraic zero route has no posterior block, but does have fresh priors.
    const std::int16_t* selected = zero_syndrome ? channel_llrs_i16_.data()
        : (bits ? posteriors + static_cast<size_t>(last_selected_member_) * bits
                : posteriors);
    ensemble_simd::fixed_point_dequantise(
        selected, node_lane_selected_posterior_.data(), bits,
        static_cast<T>(ensemble_simd::fixed_point_step(options_.message_frac_bits)),
        options_.backend_forced, options_.backend_cap);
    node_lane_posterior_published_ = true;
}

template <typename T>
void SerialScheduleEnsemble<T>::finalise_int16_dense_shot(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state,
    int score_workers) {
    // The same boundary the batch route's adapter and the int16 node-lane
    // route both cross, through the same shared entry; members 0 and 1's
    // round-minimum planes are dequantised beside it.
    adopt_int16_history(*simd_output_i16_);
    const T* posterior_view = nullptr;
    const bool zero = (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero);
    if (!zero && pcm_->bit_count != 0) {
        posterior_view = install_int16_dense_view(
            simd_output_i16_->posterior_llrs.data() +
            simd_output_i16_->bit_index(
                0, 0, static_cast<int>(members_.size()), pcm_->bit_count));
    }
    const size_t state_base = simd_output_i16_->state_index(
        0, 0, static_cast<int>(members_.size()));
    finalise_dense_member_states(
        syndrome, posterior_view,
        simd_output_i16_->iterations.data() + state_base,
        simd_output_i16_->converged.data() + state_base,
        output_policy, state, score_workers);
    publish_int16_selected_posterior(simd_output_i16_->posterior_llrs.data(), zero);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT16_TPP
