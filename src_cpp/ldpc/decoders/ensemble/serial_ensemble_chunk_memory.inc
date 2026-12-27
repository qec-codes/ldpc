// serial_ensemble_chunk_memory.inc
//
// How SerialScheduleEnsemble<T> sizes the memory of a batch: the price of a
// shot in a chunk, the budget, the block that is kept between calls and when it
// is released, the limits of a chunk, and the preparation of a call. A fragment
// of serial_ensemble_route_policy.tpp, included inside namespace ldpc.
//
// - A price is computed from the shape and the call. Never try an allocation to
//   learn it.
// - The estimate that Auto reads and the price that the execution pays must
//   both come from these functions.
//
// A new buffer that stays allocated adds its bytes to chunk_price and to
// retained_chunk_bytes together.

template <typename T>
size_t SerialScheduleEnsemble<T>::chunk_price() const noexcept {
    const size_t members = members_.size();
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (int8_messages()) {
        // The member tasks' round-minimum planes: members 0 and 1, a code per
        // bit and a written flag per shot.
        const size_t history_members =
            options_.llr_history == LlrHistoryMode::RoundMinimum
                ? std::min<size_t>(members, 2U)
                : 0U;
        // A shot holds one member block: the SECS re-run's group is a
        // reservation off the budget (secs_rerun_reservation_bytes()).
        return members * bits +
               members * (sizeof(int) + 1U) + history_members * (bits + 1U);
    }
    // A shot holds no SECS sums row: the re-run's [group][bit] block is a
    // per-call constant of secs_rerun_group_shots() rows, whatever the
    // failure count.
    return ensemble_simd::horizontal_chunk_per_shot_bytes(
        members, bits, static_cast<size_t>(pcm_->check_count),
        static_cast<size_t>(options_.correction_limit),
        int16_messages() ? sizeof(std::int16_t) : sizeof(T),
        compact_posterior_member_count());
}

template <typename T>
size_t SerialScheduleEnsemble<T>::secs_rerun_group_shots() const noexcept {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t per_shot =
        (int8_messages() ? members_.size() * bits : bits * sizeof(std::int32_t)) +
        static_cast<size_t>(pcm_->check_count);
    const size_t share =
        horizontal_chunk_budget_bytes(options_.chunk_byte_budget) / 16U;
    return std::clamp<size_t>(share / std::max<size_t>(per_shot, 1), 1, 256);
}

template <typename T>
size_t SerialScheduleEnsemble<T>::secs_rerun_reservation_bytes() const noexcept {
    if (!secs_active()) {
        return 0;
    }
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    return secs_rerun_group_shots() *
           ((int8_messages() ? members_.size() * bits : bits * sizeof(std::int32_t)) +
            static_cast<size_t>(pcm_->check_count));
}

template <typename T>
size_t SerialScheduleEnsemble<T>::chunk_budget_bytes() const noexcept {
    return horizontal_chunk_budget_bytes(options_.chunk_byte_budget) -
           secs_rerun_reservation_bytes();
}

template <typename T>
size_t SerialScheduleEnsemble<T>::retained_chunk_bytes() const noexcept {
    // cross_shot_dense_state_bytes() counts the SECS sums only beside the
    // floating output; the vertical int16 route keeps them without one.
    size_t bytes = cross_shot_dense_state_bytes() +
                   (simd_output_ ? 0U : secs_sums_.capacity() * sizeof(std::int32_t)) +
                   secs_rerun_syndromes_.capacity() + secs_rerun_sums_.capacity() * sizeof(std::int32_t) +
                   secs_rerun_errors_.capacity() * sizeof(std::exception_ptr);
    if (simd_output_) {
        bytes += simd_output_->kept_slot.capacity() * sizeof(uint32_t);
    }
    if (simd_output_i16_) {
        const auto& o = *simd_output_i16_;
        bytes += o.posterior_llrs.capacity() * sizeof(std::int16_t) +
                 o.iterations.capacity() * sizeof(int) +
                 o.converged.capacity() + o.hard_decisions.capacity() +
                 o.posterior_finite.capacity() +
                 o.posterior_saturations.capacity() * sizeof(uint32_t) +
                 o.kept_slot.capacity() * sizeof(uint32_t);
    }
    return bytes + int8_batch_posteriors_.capacity() +
           int8_batch_iters_.capacity() * sizeof(int) +
           int8_batch_converged_.capacity() + int8_secs_posteriors_.capacity() +
           int8_batch_history_.capacity() + int8_batch_history_written_.capacity() +
           (int8_batch_ids_.capacity() + int8_secs_ids_.capacity()) * sizeof(int);
}

template <typename T>
void SerialScheduleEnsemble<T>::release_chunk_group_to_grow(
    std::initializer_list<ChunkPlaneDemand> planes) noexcept {
    using ensemble_simd::chunk_sizing_detail::saturating_add;
    const size_t retained = retained_chunk_bytes();
    size_t touched = 0, kept = 0, demand = 0;
    for (const ChunkPlaneDemand& plane : planes) {
        touched += plane.capacity_bytes;
        kept = saturating_add(kept, std::max(plane.capacity_bytes, plane.demand_bytes));
        demand = saturating_add(demand, plane.demand_bytes);
    }
    // Planes this call does not size are kept as they are.
    kept = saturating_add(kept, retained - std::min(retained, touched));
    if (kept > std::max(retained, demand)) {
        release_chunk_block();
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::release_chunk_block() noexcept {
    chunk_block_shots_ = 0;
    if (simd_output_) {
        *simd_output_ = {};
    }
    if (simd_output_i16_) {
        *simd_output_i16_ = {};
    }
    std::vector<std::int32_t>().swap(secs_sums_);
    std::vector<std::uint8_t>().swap(secs_rerun_syndromes_);
    std::vector<std::int32_t>().swap(secs_rerun_sums_);
    std::vector<std::exception_ptr>().swap(secs_rerun_errors_);
    secs_shot_sums_ = nullptr;
    Int8PosteriorBlock().swap(int8_batch_posteriors_);
    std::vector<int>().swap(int8_batch_iters_);
    std::vector<uint8_t>().swap(int8_batch_converged_);
    Int8PosteriorBlock().swap(int8_secs_posteriors_);
    std::vector<std::int8_t>().swap(int8_batch_history_);
    std::vector<uint8_t>().swap(int8_batch_history_written_);
    std::vector<int>().swap(int8_batch_ids_);
    std::vector<int>().swap(int8_secs_ids_);
}

template <typename T>
void SerialScheduleEnsemble<T>::release_failure_staging() noexcept {
    std::vector<size_t>().swap(simd_failure_shots_);
    decltype(batch_aggregate_llrs_)().swap(batch_aggregate_llrs_);
    for (auto* pool : {&finaliser_pool_, &tls_pool_}) {
        for (auto& clone : pool->slots()) {
            std::vector<size_t>().swap(clone->chunk_failed_shots_);
            std::vector<T>().swap(clone->chunk_failed_aggregate_);
        }
    }
}

template <typename T>
size_t SerialScheduleEnsemble<T>::cohort_chunk_limit(
    int thread_count, size_t call_active_shots) const noexcept {
    constexpr size_t unbounded = std::numeric_limits<size_t>::max();
    const size_t width = ensemble_simd::kHorizontalChunkTileWidth;
    if (options_.execution_policy !=
        SerialEnsembleExecutionPolicy::AsyncMemberCohort) {
        return unbounded;
    }
    // The team is resolved once; the probes below ask the gate at that width.
    thread_count = ensemble_simd::horizontal_resolve_available_threads(
        thread_count,
        cross_shot_worker_hot_bytes(thread_count, call_active_shots));
    if (!async_cohort_gate(thread_count, width, width, call_active_shots,
                           true)
             .adopt) {
        return unbounded;
    }
    // The cohort's extra state grows with the chunk: the largest chunk it
    // still admits, by doubling then bisection.
    size_t fits = width;
    size_t fails = width;
    while (fails < (size_t{1} << 40U)) {
        fails *= 2U;
        if (!async_cohort_gate(thread_count, fails, width, call_active_shots,
                               true)
                 .adopt) {
            break;
        }
        fits = fails;
    }
    if (fits == fails) {
        return unbounded;
    }
    while (fails - fits > 1U) {
        const size_t middle = fits + (fails - fits) / 2U;
        (async_cohort_gate(thread_count, middle, width, call_active_shots,
                           true)
                 .adopt
             ? fits
             : fails) =
            middle;
    }
    return fits;
}

template <typename T>
void SerialScheduleEnsemble<T>::prepare_call_memory(
    size_t batch, int num_threads) noexcept {
    call_memory_ = {};
    call_memory_read_ = false;
    if (options_.chunk_byte_budget != SerialEnsembleChunkByteBudget::Throughput ||
        batch == 0) {
        return;
    }
    const size_t budget = chunk_budget_bytes();
    const size_t price = chunk_price();
    size_t c0 = 0;
    size_t width = ensemble_simd::kHorizontalChunkTileWidth;
    size_t floor_threads = 1;
    if (int8_messages()) {
        width = static_cast<size_t>(std::max(1, int8_cross_shot_width_));
        c0 = std::max(width, budget / std::max<size_t>(price, 1));
    } else {
        // The workers the executor activates (the pool rule's target, as
        // prepare_simd_finalisers() resolves it), so the c0 that decides
        // whether to read memory is the c0 the executor sizes from.
        const int requested = std::min(
            resolve_thread_count(num_threads),
            static_cast<int>(std::min<size_t>(
                batch, std::numeric_limits<int>::max())));
        floor_threads = static_cast<size_t>(std::max(
            1, finaliser_pool_.target(static_cast<size_t>(requested),
                                      requested)));
        c0 = ensemble_simd::horizontal_chunk_capacity(
            floor_threads, members_.size(),
            static_cast<size_t>(pcm_->bit_count),
            static_cast<size_t>(pcm_->check_count),
            static_cast<size_t>(options_.correction_limit),
            ensemble_simd::horizontal_store_span_target_tiles(
                int16_messages(), ensemble_simd::kHorizontalSpanTargetTiles),
            options_.simd_mode == SerialEnsembleSimdMode::Force
                ? ensemble_simd::HorizontalChunkFloorPolicy::WorkerFloor
                : ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast,
            int16_messages() ? sizeof(std::int16_t) : sizeof(T), budget, 0,
            compact_posterior_member_count());
    }
    // A batch of at most c0 shots reads nothing here; an executor that grows
    // the block for it reads at admit_chunk_growth().
    if (batch <= c0) {
        return;
    }
    const size_t own = retained_chunk_bytes();
    const auto resolved = ensemble_simd::resolve_call_chunk(
        price, c0, batch, width, floor_threads,
        ensemble_simd::kChunkStateCeilingBytes,
        std::numeric_limits<size_t>::max(), [&]() noexcept {
            call_memory_read_ = true;
            call_memory_ = runtime::chunk_memory_allowance(own);
            return call_memory_;
        });
    // The shrink rule: a probed call releases a retained block above the bound
    // before the call grows anything.
    if (resolved.probed &&
        own > std::max(ensemble_simd::chunk_sizing_detail::saturating_multiply(
                           c0, price),
                       resolved.cap_bytes)) {
        release_chunk_block();
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::admit_chunk_growth(
    size_t c0, size_t batch, bool staging) noexcept {
    const size_t shots = std::min(batch, c0);
    if (options_.chunk_byte_budget != SerialEnsembleChunkByteBudget::Throughput ||
        call_memory_read_ || shots <= chunk_block_shots_) {
        return;
    }
    call_memory_read_ = true;
    const auto allowance = runtime::chunk_memory_allowance(retained_chunk_bytes());
    // Resolved at min(batch, c0) <= c0, the answer is known only where the cap
    // binds.
    if (ensemble_simd::resolve_call_chunk(
            ensemble_simd::chunk_sizing_detail::saturating_add(
                chunk_price(), staging ? chunk_staging_price() : 0U),
            c0, shots, 1, 1, ensemble_simd::kChunkStateCeilingBytes,
            std::numeric_limits<size_t>::max(),
            [&]() noexcept { return allowance; })
            .known) {
        call_memory_ = allowance;
    }
}

template <typename T>
size_t SerialScheduleEnsemble<T>::scalar_staging_flush_bytes(
    size_t batch) noexcept {
    const size_t staging = ensemble_simd::chunk_sizing_detail::saturating_multiply(
        batch, handoff_width() * sizeof(T));
    if (!call_memory_read_ &&
        staging > ensemble_simd::kMaximumForcedChunkBytes) {
        call_memory_read_ = true;
        // Nothing is added back: the scalar stage one releases its staging
        // with the call and grows no chunk block.
        call_memory_ = runtime::chunk_memory_allowance(0);
    }
    return call_flush_bytes();
}

template <typename T>
size_t SerialScheduleEnsemble<T>::min_chunk_active_shots(
    size_t workers) const noexcept {
    const size_t shots = shot_class_.shot_count;
    const size_t budget_capacity = ensemble_simd::horizontal_chunk_capacity(
        workers, members_.size(), static_cast<size_t>(pcm_->bit_count),
        static_cast<size_t>(pcm_->check_count),
        static_cast<size_t>(options_.correction_limit),
        ensemble_simd::kHorizontalSpanTargetTiles,
        options_.simd_mode == SerialEnsembleSimdMode::Force
            ? ensemble_simd::HorizontalChunkFloorPolicy::WorkerFloor
            : ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast,
        sizeof(T), chunk_budget_bytes(), 0,
        compact_posterior_member_count());
    const size_t capacity = resolve_chunk(
        budget_capacity, shots, ensemble_simd::kHorizontalChunkTileWidth,
        workers, call_memory_.known
                     ? cohort_chunk_limit(static_cast<int>(workers),
                                          active_shot_count(shot_class_))
                     : std::numeric_limits<size_t>::max()).shots;
    size_t fewest = 0;
    for (size_t begin = 0; begin < shots; begin += capacity) {
        const size_t size = std::min(capacity, shots - begin);
        if (size < capacity && begin != 0) {
            break;  // the ragged tail is not the call's shape
        }
        const size_t active = active_shot_count(shot_class_, begin, size);
        if (active != 0 && (fewest == 0 || active < fewest)) {
            fewest = active;
        }
    }
    return fewest;
}
