// serial_ensemble_batch.tpp
//
// The batch entries of SerialScheduleEnsemble<T>: nested and flat, corrections
// and observables, the shortcuts for one member, and run_batch_flat(), the one
// body behind them. Included only by serial_schedule_ensemble.hpp, whose
// symbols it uses.
//
// - A batch is checked completely before any output is allocated.
// - Results are written at the row of their input.
// - An error reports the lowest failing shot, whatever the number of workers.
//
// A new batch shape is a new row view
// given to run_batch_flat().

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_BATCH_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_BATCH_TPP

namespace ldpc {

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_decodings,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    batch_decode_impl(syndromes, out_decodings, out_iters, out_converged,
                      out_selected_members, num_threads, false,
                      packed_syndromes);
}

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_logical(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_logicals,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    batch_decode_impl(syndromes, out_logicals, out_iters, out_converged,
                      out_selected_members, num_threads, true,
                      packed_syndromes);
}

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_m1_flat(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    bool allow_native) {
    if (integer_lane_) {
        batch_decode_integer_lane(syndromes, out, out_iters, out_converged,
                                  out_selected_members, num_threads,
                                  logical_output);
        return;
    }
    std::vector<uint8_t> selected_convergence;
    std::vector<uint8_t>* convergence = out_converged;
    if (convergence == nullptr && out_selected_members != nullptr) {
        convergence = &selected_convergence;
    }
    if (out_selected_members != nullptr) {
        out_selected_members->assign(syndromes.shots, -1);
    }

    counters_ = {};
    direct_decoder_->batch_decode_flat(
        syndromes, out, out_iters, num_threads, logical_output, convergence,
        &shot_class_, allow_native);
    if (out_selected_members != nullptr) {
        for (size_t shot = 0; shot < syndromes.shots; ++shot) {
            if ((*convergence)[shot] != 0U) {
                (*out_selected_members)[shot] = 0;
            }
        }
    }

    // Work counters remain the M=1 bypass's architectural zero. Backend and
    // width are provenance, published independently of collect_statistics.
    // A zero/empty/zero-budget/edgeless call enters no native message kernel
    // and leaves the scalar/W1 defaults untouched.
    // A batch that ran every live shot on the maintained single-shot route
    // (a sub-width batch, or one whose every claim compacted below the
    // crossover) executed that route's kernel.
    if (direct_decoder_->last_flat_batch_per_shot_ && !members_.empty()) {
        ensemble_detail::publish_maintained_single_shot_backend(
            counters_, *direct_decoder_, members_.front().axis);
    } else {
        ensemble_detail::publish_maintained_flat_batch_backend(
            counters_, direct_decoder_->last_flat_batch_used_native_,
            direct_decoder_->last_flat_batch_native_vector_bytes_, sizeof(T));
    }
    if (options_.collect_statistics &&
        options_.simd_mode == SerialEnsembleSimdMode::Auto) {
        counters_.auto_fallback_reason =
            syndromes.shots == 0
                ? "the batch is empty"
                : "a one-member ensemble runs its plain decoder";
    }
}

// batch_decode() and batch_decode_logical() are one body parameterised on
// `logical_output`, like batch_decode_horizontal_simd()
// (serial_ensemble_float_executors.tpp); the five places
// the routes genuinely differ are each marked `logical_output`.
template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_impl(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    const PackedSyndromeRows* packed_syndromes) {
    batch_detail::reject_outer_alias(syndromes, out);
    batch_detail::reject_row_alias(syndromes, out_converged);
    batch_detail::reject_row_alias(out, out_converged);
    batch_detail::reject_same_output_alias(
        out_iters, out_selected_members);
    // Difference 1: the logical route needs observables before it can promise
    // a logical row, and rejects the call before touching any output.
    if (logical_output && !logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    const size_t batch_size = syndromes.size();
    // Keep the ordinary one-member API an exact maintained-decoder bypass:
    // the child performs the sole batch preflight and output allocation.
    // Difference 2: which child entry point the bypass forwards to.
    if (direct_decoder_ && out_converged == nullptr &&
        out_selected_members == nullptr) {
        {
            // The maintained batch owns its own preflight, output allocation
            // and scatter. See BpDecoder::batch_decode.
            if (logical_output) {
                direct_decoder_->batch_decode_logical(
                    syndromes, out, out_iters, num_threads);
            } else {
                direct_decoder_->batch_decode(
                    syndromes, out, out_iters, num_threads);
            }
        }
        counters_ = {};
        if (options_.collect_statistics &&
            options_.simd_mode == SerialEnsembleSimdMode::Auto) {
            counters_.auto_fallback_reason =
                batch_size == 0
                    ? "the batch is empty"
                    : "a one-member ensemble runs its plain decoder";
        }
        return;
    }
    if (direct_decoder_ || integer_lane_) {
        validate_and_classify_batch(syndromes);
        const size_t output_width =
            logical_output ? static_cast<size_t>(logical_pcm_.check_count)
                           : static_cast<size_t>(pcm_->bit_count);
        detail::OwnedRows nested_input;
        detail::OwnedRows nested_output;
        detail::run_nested_batch(
            syndromes, out, static_cast<size_t>(pcm_->check_count),
            output_width, nested_input, nested_output,
            [&](detail::SyndromeRowsView flat_syndromes,
                detail::MutableRowsView flat_out) {
                batch_decode_m1_flat(
                    flat_syndromes, flat_out, out_iters, out_converged,
                    out_selected_members, num_threads, logical_output,
                    false);
            });
        return;
    }
    validate_and_classify_batch(syndromes);
    // The entry transition, after all validation and before every allocation
    // (output rows, per-shot worker clones, the SIMD chunk stream's state) and
    // before the `Auto`/`Force` decision, so no admission is taken with an
    // earlier call's round-major team still resident.
    release_priced_simd_scratch(syndromes.size(), num_threads);
    // Difference 3: the row width (one bit per data bit, or one bit per
    // logical observable).
    const size_t output_width =
        logical_output ? static_cast<size_t>(logical_pcm_.check_count)
                       : static_cast<size_t>(pcm_->bit_count);
    // The one boundary flatten and the one boundary scatter of a
    // nested batch. A caller that hands over a contiguous block reaches
    // batch_decode_flat() instead and pays neither. Both blocks are call-local
    // (sized for this call and released with it), so a large nested batch
    // leaves nothing resident on the decoder object.
    detail::OwnedRows nested_input;
    detail::OwnedRows nested_output;
    detail::run_nested_batch(
        syndromes, out, static_cast<size_t>(pcm_->check_count), output_width,
        nested_input, nested_output,
        [&](detail::SyndromeRowsView flat_syndromes,
            detail::MutableRowsView flat_out) {
            run_batch_flat(flat_syndromes, flat_out, out_iters, out_converged,
                           out_selected_members, num_threads, logical_output,
                           packed_syndromes);
        });
}

// The private flat entry point. Same order of business as the nested wrapper
// above (observables, record, one-member bypass, validation, the entry
// transition, output sizing) with the two nested conversions gone: the
// caller's block is borrowed and the caller's output block is written in
// place.
template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_flat(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    const PackedSyndromeRows* packed_syndromes) {
    batch_detail::reject_same_output_alias(
        out_iters, out_selected_members);
    if (logical_output && !logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    const size_t batch_size = syndromes.shots;
    const size_t output_width =
        logical_output ? static_cast<size_t>(logical_pcm_.check_count)
                       : static_cast<size_t>(pcm_->bit_count);
    if (out.shots != batch_size || out.width != output_width) {
        LDPC_THROW("flat batch output block does not match the call shape");
    }
    syndrome_detail::reject_output_overlap(
        syndromes, out, "syndrome and output blocks must not overlap");
    if (direct_decoder_ || integer_lane_) {
        syndromes = validate_and_classify_batch(syndromes).flat_view();
        batch_decode_m1_flat(
            syndromes, out, out_iters, out_converged, out_selected_members,
            num_threads, logical_output,
            direct_decoder_
                ? ensemble_detail::maintained_bypass_takes_native_batch(
                      options_.simd_mode, *direct_decoder_)
                : options_.simd_mode != SerialEnsembleSimdMode::Off);
        return;
    }
    syndromes = validate_and_classify_batch(syndromes).flat_view();
    release_priced_simd_scratch(syndromes.shots, num_threads);
    run_batch_flat(syndromes, out, out_iters, out_converged,
                   out_selected_members, num_threads, logical_output,
                   packed_syndromes);
}

// The engine. Below this line neither the syndromes nor the output are ever a
// nested container: every route (PathParallelLatency, the cross-shot SIMD
// driver and the per-shot scalar loop) addresses one flat block by row.
template <typename T>
void SerialScheduleEnsemble<T>::run_batch_flat(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    const PackedSyndromeRows* packed_syndromes) {
    const size_t batch_size = syndromes.shots;
    // The zeroing of the flat block when a call raises.
    // It is part of the contract (a
    // shot a raising batch never reached must read as zeros), and it belongs
    // to the engine so the flat caller and the nested one get it on identical
    // terms. Every route writes every byte of every row, so the block is
    // zeroed only if the call raises.
    const detail::ZeroRowsOnUnwind zero_if_raised(out);
    {
        if (out_iters) {
            out_iters->assign(batch_size, 0);
        }
        if (out_converged) {
            out_converged->assign(batch_size, 0);
        }
        if (out_selected_members) {
            out_selected_members->assign(batch_size, -1);
        }
    }
    // The call's classification must be this call's: every entry that reaches
    // here classified the block it is handing over, in its validation pass.
    if (!shot_class_.covers(batch_size)) {
        LDPC_THROW(
            "the batch zero-syndrome classification does not cover this call");
    }
    // Counters describe work performed by the ensemble engine. A one-member
    // maintained-decoder bypass leaves every count at zero.
    counters_ = {};
    publish_classification_scans();
    if (batch_size == 0) {
        if (options_.collect_statistics &&
            options_.simd_mode == SerialEnsembleSimdMode::Auto) {
            counters_.auto_fallback_reason = "the batch is empty";
        }
        return;
    }
    const runtime::CallBudgetScope budget_scope;
    if (member_team_in_turn(batch_size, num_threads)) {
        if (options_.collect_statistics) {
            if (options_.simd_mode == SerialEnsembleSimdMode::Auto) {
                counters_.auto_fallback_reason =
                    ensemble_detail::kMemberTeamAutoReason;
            } else if (options_.simd_mode ==
                           SerialEnsembleSimdMode::Force &&
                       !int16_messages() && !int8_messages()) {
                // A PathParallelLatency request and the cohort's batch-one
                // delegate both arrive here under Force: one shot is below
                // the forced lane floor on every route, and this says so as
                // the single-shot decode does. The two integer stores are the
                // same exception they are there: in both the shot runs the
                // configured message store's own per-shot executor, so no
                // fallback is named for them.
                counters_.auto_fallback_reason =
                    ensemble_simd::kForcedActiveLaneFloorReason;
            }
        }
        // See decode_logical_prevalidated: the request is what admits the
        // in-path projection, and this arm's request is `logical_output`.
        // The output policy alone cannot stand in for it: the repair
        // pipelines stage physical rows through the same `None` policy.
        // Each shot in turn, row by row, exactly as the one-row call runs it;
        // the counters add up over the shots.
        for (size_t shot = 0; shot < batch_size; ++shot) {
            {
                const LogicalPublicationScope logical_scope(*this,
                                                            logical_output);
                run_path_parallel_shot(
                    syndromes.row(shot), num_threads,
                    logical_output
                        ? ensemble_detail::PhysicalOutputMaterialisation::None
                        : ensemble_detail::PhysicalOutputMaterialisation::All,
                    shot_state(shot_class_, shot));
            }
            // Difference 4: the logical route projects the winning member's
            // dense correction through the observable matrix before copying
            // it out.
            if (logical_output) {
                const size_t projected_member =
                    last_selected_member_ >= 0
                        ? static_cast<size_t>(last_selected_member_)
                        : size_t{0};
                publish_selected_logical(projected_member, out.row(shot));
            } else {
                std::copy(output_.begin(), output_.end(),
                          out.row(shot).begin());
            }
            if (out_iters) {
                (*out_iters)[shot] = last_iterations_;
            }
            if (out_converged) {
                (*out_converged)[shot] = last_converged_ ? 1U : 0U;
            }
            if (out_selected_members) {
                (*out_selected_members)[shot] = last_selected_member_;
            }
        }
        return;
    }
    // The int8 store's cross-shot route is decided before
    // the float Auto pricing, which this store must never be answered
    // through: a reachable inter-frame int8 engine and at least the store's
    // per-shot crossover of active shots run member-major; otherwise the Auto
    // decision below declines by name, the Force floor (the same crossover)
    // answers true, and the per-shot member loop runs. `Force` was refused at
    // preparation where this route is unreachable.
    // The call's one memory reading, before any route is priced or grows.
    prepare_call_memory(syndromes.shots, num_threads);
    // The failure stage (StageOneBatchAccess) takes the
    // failure pair from either driver and materialises converged rows only.
    const auto staged_rows =
        failure_stage_ != nullptr
            ? ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly
            : ensemble_detail::PhysicalOutputMaterialisation::All;
    const int crossover_workers = resolve_thread_count(num_threads);
    if (int8_batch_route(syndromes.shots, crossover_workers)) {
        batch_decode_int8_member_major(syndromes, out, out_iters,
                                       out_converged, out_selected_members,
                                       num_threads, logical_output,
                                       staged_rows, failure_stage_ != nullptr,
                                       true, failure_stage_,
                                       failure_stage_context_);
        return;
    }
    ensemble_simd::HorizontalAutoPolicyDecision auto_decision;
    if (options_.simd_mode == SerialEnsembleSimdMode::Auto) {
        auto_decision =
            horizontal_auto_decision(syndromes, num_threads, shot_class_);
        if (options_.collect_statistics && !auto_decision.adopt) {
            counters_.auto_fallback_reason =
                auto_decision.fallback_reason;
        }
    }
    // Force keeps its literal meaning for every call that can fill the
    // documented lane floor, and runs the per-shot member loop below it; at
    // the integer message precisions the floor is the store's measured
    // per-shot crossover (see horizontal_force_below_active_lane_floor).
    const bool force_floor_fallback =
        options_.simd_mode == SerialEnsembleSimdMode::Force &&
        horizontal_force_below_active_lane_floor(shot_class_, crossover_workers);
    if (force_floor_fallback && options_.collect_statistics) {
        counters_.auto_fallback_reason =
            ensemble_simd::kForcedActiveLaneFloorReason;
    }
    // The vertical integer route has a cross-shot executor, and this is
    // where a batch chooses between its two shapes. With the object reachable
    // and more than one shot to fill lanes with, the batch runs the tile like
    // every other cross-shot family; without it (a build or CPU that did not
    // get the object, or a single-shot call, which has no lanes to fill) the
    // batch keeps the per-shot loop below, the same loop a vertical member set
    // takes at a float precision below the lane floor. Resolved before the
    // Force branch so `Force` cannot send this family to a driver that has no
    // object for it.
    const bool vertical_int16 = vertical_int16_route();
    const bool vertical_int16_tile =
        vertical_int16_cross_shot_route(syndromes.shots);
    const bool use_horizontal_simd =
        (!vertical_int16 || vertical_int16_tile) &&
        ((options_.simd_mode == SerialEnsembleSimdMode::Force &&
          !force_floor_fallback) ||
         auto_decision.adopt);
    if (use_horizontal_simd) {
        ensure_selected_cross_shot_simd_prepared();
        // Force leaves auto_decision default-constructed, whose
        // span_target_tiles is kHorizontalSpanTargetTiles, so Force chunk sizing is
        // untouched; Auto executes at the rung it adopted at.
        batch_decode_horizontal_simd(
            syndromes, out, out_iters, out_converged,
            out_selected_members, num_threads, logical_output,
            logical_output
                ? ensemble_detail::PhysicalOutputMaterialisation::None
                : staged_rows,
            auto_decision.span_target_tiles,
            // The worker-floor escape is Force's. An adopted Auto call
            // executes the chunk its own mirror priced, which is BudgetLast.
            auto_decision.adopt
                ? ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast
                : ensemble_simd::HorizontalChunkFloorPolicy::WorkerFloor,
            // The cross-shot driver is the only reader of the packed
            // mirror. Every other route (the maintained-decoder bypass,
            // the member team, and the per-shot scalar loop)
            // reads the byte rows and ignores it, which is what keeps the
            // packed form checkable against the oracle.
            packed_syndromes, true, failure_stage_, failure_stage_context_);
        return;
    }
    if (failure_stage_ != nullptr) {
        failure_stage_declined_ = true;
        return;
    }

    if (finalise_zero_batch(
            syndromes, out, out_iters, out_converged, out_selected_members,
            std::min(resolve_thread_count(num_threads),
                     static_cast<int>(batch_size)), logical_output)) {
        return;
    }

    std::string auto_fallback_reason;
    if (options_.collect_statistics) {
        auto_fallback_reason =
            std::move(counters_.auto_fallback_reason);
    }
    // The activated count; see prepare_tls().
    const int thread_count = prepare_tls(std::min(
        resolve_thread_count(num_threads),
        static_cast<int>(batch_size)));
    for (auto& worker : active_workers()) {
        // Backend/width are ungated provenance and therefore need their own
        // per-call reset even when detailed counter collection is disabled.
        worker->counters_.selected_backend = SerialEnsembleBackend::Scalar;
        worker->counters_.selected_vector_width = 1;
        if (options_.collect_statistics) {
            worker->counters_ = {};
        }
        // This also suppresses a per-shot counter/string reset. Actual hot
        // counter updates are independently gated by collect_statistics.
        worker->accumulate_counters_ = true;
        // The node-lane object is a batch-one latency device: without this
        // gate every worker clone of a multi-shot batch would adopt it per
        // shot and build its own O(member_count x edge_count) layouts. Clones
        // are reused across calls, so this is rewritten on every batch call
        // and read at use time.
        worker->node_lane_allowed_ = batch_size == 1;
    }
    // One containment for every per-shot loop in the tree
    // (decoders/core/detail/batch_shot_failure.hpp). The member-parallel teams
    // above keep `worker_exceptions_`, because their index is a member and a
    // lowest-shot rule says nothing there; this loop's index is a shot, so the
    // failure it reports is the
    // lowest failing shot's.
    detail::BatchShotFailure failure;
    // The team opens with proc_bind(spread) where the places pair SMT
    // siblings and it fits on distinct cores (runtime::TeamCorePlacement::
    // spreads), with the bind-var elsewhere; the loop keeps schedule(static).
    const bool spread_clause = runtime::TeamCorePlacement::spreads(thread_count);
    const runtime::LeaderPlaceGuard leader(thread_count, spread_clause);
    const auto shot_loop = [&]() {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int shot = 0; shot < static_cast<int>(batch_size); ++shot) {
        detail::run_contained(failure, shot, [&]() {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            auto& worker = tls_pool_[static_cast<size_t>(thread)];
            // Difference 5: which per-shot worker entry point produces the
            // row. Both return a reference to worker-owned storage whose
            // length already matches the row allocated above.
            const auto& row =
                logical_output
                    ? worker.decode_logical_prevalidated(
                          syndromes.row(static_cast<size_t>(shot)),
                          shot_state(shot_class_,
                                     static_cast<size_t>(shot)))
                    : worker.decode_prevalidated(
                          syndromes.row(static_cast<size_t>(shot)),
                          ensemble_detail::PhysicalOutputMaterialisation::All,
                          shot_state(shot_class_,
                                     static_cast<size_t>(shot)));
            {
                std::copy(row.begin(), row.end(),
                          out.row(static_cast<size_t>(shot)).begin());
            }
            if (out_iters) {
                (*out_iters)[static_cast<size_t>(shot)] =
                    worker.last_iters();
            }
            if (out_converged) {
                (*out_converged)[static_cast<size_t>(shot)] =
                    worker.last_converged() ? 1U : 0U;
            }
            if (out_selected_members) {
                (*out_selected_members)[static_cast<size_t>(shot)] =
                    worker.last_selected_member();
            }
        });
    }
    };
#ifdef _OPENMP
    if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(thread_count)) proc_bind(spread)
        shot_loop();
    } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(thread_count))
        shot_loop();
    }
#else
    shot_loop();
#endif
    for (auto& worker : active_workers()) {
        worker->accumulate_counters_ = false;
    }
    failure.rethrow_if_failed();
    counters_ = {};
    publish_classification_scans();
    // The executor half of the same route statement, and the reason when the
    // cohort was configured and did not run. Shared with both pipelines.
    publish_non_cross_shot_executor(
        std::min(resolve_thread_count(num_threads),
                 static_cast<int>(batch_size)),
        batch_size, auto_fallback_reason);
    if (options_.collect_statistics) {
        counters_.auto_fallback_reason =
            std::move(auto_fallback_reason);
        // One shared reducer, also used by the pipeline's
        // stage-one loop; merge_worker_counters documents what it reduces and
        // what it does not. The decline reason is telemetry and stays behind
        // this flag; the backend and width provenance below does not.
        for (const auto& worker : active_workers()) {
            merge_worker_counters(counters_, worker->counters_);
        }
        if (vertical_int16_route()) {
            // The fixed-point configuration counters
            // of a vertical int16 batch that took
            // the per-shot loop above.
            //
            // They are set, so the reducer cannot carry them
            // up from a clone; they are a property of the
            // configuration, so the owner publishes its own.
            publish_fixed_point_configuration_counters();
        }
    }
    // The executed backend, below the Force floor as on every other call of
    // this loop: the widest maintained member kernel a worker ran (the edge
    // object), Scalar/W1 when none did. The floor itself
    // is the reason sentence above, and every nonzero shot is counted in
    // scalar_fallback_shots (no cross-shot lane ran it).
    for (const auto& worker : active_workers()) {
        adopt_worker_backend_provenance(counters_, worker->counters_);
    }
}

// The per-shot fallback's all-zero case.
// Classification and signed-prior eligibility are the batch's contracts:
// neither a second syndrome scan nor a second candidate-selection rule lives
// here. A lightweight clone owns the finalisation so the owner's last shot
// survives a batch exactly as it does when full worker clones answer it.
template <typename T>
bool SerialScheduleEnsemble<T>::finalise_zero_batch(
    detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
    std::vector<int>* out_iters, std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members, int thread_count,
    bool logical_output) {
    const size_t shots = syndromes.shots;
    if (shots < 2 || members_.size() < 2 ||
        !shot_class_.covers(shots) || shot_class_.nonzero_count != 0 ||
        !allow_zero_syndrome_shortcut_) {
        return false;
    }
    // Keep constructed full workers available for genuine future decoding,
    // but publish an empty active span: this call does not use them.
    tls_pool_.deactivate();
    prepare_simd_finalisers(1);
    auto& worker = finaliser_pool_[0];
    struct FinaliserCallScope {
        SerialScheduleEnsemble& worker;
        bool node_lane_allowed;
        ~FinaliserCallScope() {
            worker.accumulate_counters_ = false;
            worker.node_lane_allowed_ = node_lane_allowed;
        }
    } scope{worker, worker.node_lane_allowed_};
    worker.counters_ = {};
    worker.accumulate_counters_ = true;
    worker.node_lane_allowed_ = false;
    worker.record_node_lane_decline_reason();
    std::fill(worker.member_iterations_.begin(),
              worker.member_iterations_.end(), 0);
    std::fill(worker.member_converged_.begin(),
              worker.member_converged_.end(), uint8_t{1});
    // These vectors are the finaliser's own inputs and destinations. The
    // common reset does not change them; copying each element onto itself is
    // valid and avoids another per-call member buffer.
    worker.finalise_dense_member_states(
        syndromes.row(0), nullptr, worker.member_iterations_.data(),
        worker.member_converged_.data(),
        logical_output ? ensemble_detail::PhysicalOutputMaterialisation::None
                       : ensemble_detail::PhysicalOutputMaterialisation::All,
        ensemble_detail::ShotSyndromeState::Zero);
    if (logical_output) {
        worker.publish_selected_logical(
            static_cast<size_t>(worker.last_selected_member_), out.row(0));
    } else {
        std::copy(worker.output_.begin(), worker.output_.end(),
                  out.row(0).begin());
    }
    for (size_t shot = 1; shot < shots; ++shot) {
        std::copy(out.row(0).begin(), out.row(0).end(), out.row(shot).begin());
    }
    if (out_iters) std::fill(out_iters->begin(), out_iters->end(), worker.last_iterations_);
    if (out_converged) std::fill(out_converged->begin(), out_converged->end(),
                               worker.last_converged_ ? uint8_t{1} : uint8_t{0});
    if (out_selected_members) std::fill(out_selected_members->begin(),
                                      out_selected_members->end(), worker.last_selected_member_);

    std::string fallback_reason = std::move(counters_.auto_fallback_reason);
    counters_ = {};
    publish_classification_scans();
    publish_non_cross_shot_executor(thread_count, shots, fallback_reason);
    if (options_.collect_statistics) {
        counters_.auto_fallback_reason = std::move(fallback_reason);
        // Counts describe the rows published, although their identical
        // algebraic result needed only one finalisation. No BP team ran.
        worker.counters_.zero_syndrome_fastpath_shots = shots;
        worker.counters_.bp_success_shots *= shots;
        // Physical materialisation counts actual finaliser work: one row.
        // Copies into the caller's batch do not materialise output_ again.
        if (vertical_int16_route()) {
            worker.counters_.vertical_wave_decline_reason =
                vertical_i16_shape_.decline_reason;
            publish_fixed_point_configuration_counters();
        }
        merge_worker_counters(counters_, worker.counters_);
    }
    if (int8_messages()) {
        // The int8 zero branch publishes its prepared member
        // backend even with statistics off. Read the owner's immutable
        // witness; a finaliser has no engine, and did no calibration itself.
        const auto witness = int8_prepared_witness();
        counters_.selected_backend = witness.backend;
        counters_.selected_vector_width = witness.width;
    }
    return true;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_BATCH_TPP
