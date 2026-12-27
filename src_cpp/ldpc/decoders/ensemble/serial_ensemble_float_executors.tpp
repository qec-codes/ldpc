// serial_ensemble_float_executors.tpp
//
// The executors of SerialScheduleEnsemble<T>: one shot on a team of members,
// the node-lane team, the pools of finalisers and worker clones, and
// batch_decode_horizontal_simd(), the one driver of chunks that decode many
// shots at once (it also carries the int16 store's horizontal and vertical
// tiles). Included only by serial_schedule_ensemble.hpp, whose symbols it uses.
//
// - Report the backend, the vector width
//   and the policy that ran.
// - Finalise through serial_ensemble_selection.tpp.
//
// A new kernel over many shots is reached
// through the dispatch of ensemble_simd.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FLOAT_EXECUTORS_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FLOAT_EXECUTORS_TPP

namespace ldpc {

template <typename T>
void SerialScheduleEnsemble<T>::run_path_parallel_shot(
    detail::SyndromeView syndrome,
    int num_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    // The layer split first, and where it adopts it is preferred to the node
    // lane the gate below might also admit: the node lane runs each member on
    // one thread, the split deals each member's commuting waves over `T'`
    // threads, each running the edge-row object.
    const MemberSplitWidth split = member_split_width(num_threads);
    // The team's shape, one thread a member unless the split runs (the
    // split's executor republishes what its region ran).
    counters_.member_split_width = 1;
    member_team_granted_ = 0;
    // A declined split names its clause, in place of the generic batch-one
    // sentence the batch entries publish under Auto; the Force floor
    // sentence describes a fallback that happened and is kept.
    if (options_.collect_statistics && split.decline[0] != '\0' &&
        (counters_.auto_fallback_reason.empty() ||
         counters_.auto_fallback_reason ==
             ensemble_detail::kMemberTeamAutoReason ||
         counters_.auto_fallback_reason ==
             ensemble_detail::kSingleShotAutoReason)) {
        counters_.auto_fallback_reason = split.decline;
    }
    if (split.width > 1) {
        run_multi_member_path_parallel(syndrome, num_threads, output_policy,
                                       state, split.width);
        if (options_.collect_statistics) {
            counters_.node_lane_decline_reason = counters_.member_split_width > 1
                ? ensemble_detail::kNodeLaneMemberSplitReason
                : "the layer split received a short team and runs one thread per member";
        }
    } else if (!run_multi_member_node_lane(
            syndrome, num_threads, output_policy, state)) {
        record_node_lane_decline_reason();
        if (int8_messages()) {
            // The int8 store's member team: the same partition and
            // the same environment refusals as the int16 team below, with the
            // direct family's int8 layered iteration as the per-member kernel
            // (its vector per-round entry where the lane's selection admits
            // one, the scalar iteration otherwise).
#ifndef _OPENMP
            LDPC_THROW(ensemble_detail::kPathParallelNoOpenMpReason);
#else
            if (omp_get_level() > 0) {
                LDPC_THROW(
                    ensemble_detail::kPathParallelOuterRegionReason);
            }
            run_member_team_int8(
                syndrome, num_threads, output_policy, state);
#endif
        } else if (int16_messages()) {
            // The message store decides the kernel alone. The
            // scalar member decoders decode in `T`; running them here would
            // make an Int16 configuration answer at a float precision the
            // moment the node-lane gate declined, which is the one thing every
            // int16 refusal in the validator exists to prevent. What the
            // policy asks for is a partition (the member team on the member
            // pace) and that is precision-neutral, so this runs the same
            // structure with the integer member kernel.
            //
            // The policy's environment refusals are raised here
            // in the order the float32 member team raises them, so a
            // `PathParallelLatency` request cannot mean a team at one
            // precision and something else at another.
#ifndef _OPENMP
            LDPC_THROW(ensemble_detail::kPathParallelNoOpenMpReason);
#else
            if (omp_get_level() > 0) {
                LDPC_THROW(
                    ensemble_detail::kPathParallelOuterRegionReason);
            }
            if (vertical_int16_route()) {
                run_member_team_vertical_int16(
                    syndrome, num_threads, output_policy, state);
            } else {
                run_member_team_int16(
                    syndrome, num_threads, output_policy, state);
            }
#endif
        } else {
            run_multi_member_path_parallel(
                syndrome, num_threads, output_policy, state);
        }
    }
    // The member team ran this shot (its stage-0 prologue included), under a
    // PathParallelLatency request or the cohort's batch-one delegate.
    counters_.selected_execution_policy =
        SerialEnsembleExecutionPolicy::PathParallelLatency;
    // ... on the team the runtime granted (member_team_granted_; the
    // resolved request where the shot opened no team region), one thread a
    // member: the layer split's threads belong to their member.
    counters_.path_capacity = make_path_capacity(
        member_count(), member_count(),
        std::clamp(member_team_granted_ > 0
                       ? member_team_granted_
                       : resolve_member_team_threads(num_threads),
                   1, member_count()));
}

template <typename T>
bool SerialScheduleEnsemble<T>::run_multi_member_node_lane(
    detail::SyndromeView syndrome,
    int path_parallel_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    // The call-shape confinement is checked here, before the cached
    // decision is consulted or resolved: a cached adopt can never execute
    // inside a multi-shot batch, and a worker whose first single-shot
    // decode happens inside a multi-shot batch builds no layouts.
    if (!node_lane_allowed_) {
        return false;
    }
    if (vertical_int16_route()) {
        // The node-as-lane object is horizontal: a lane is a check row of
        // a member's check permutation, and this route's members have
        // none. Declining here keeps
        // the two axes' batch-one kernels from ever being asked the same
        // question.
        return false;
    }
    const bool path_parallel =
        path_parallel_threads != kNodeLaneSingleWorker;
    int workers = 1;
    // The team's request within the worker budget; the driver caps it at the
    // member count, and a team narrower than it runs one thread a physical
    // core under active binding (runtime::TeamCorePlacement).
    int team_request = 1;
    if (path_parallel) {
#ifndef _OPENMP
        // The composition has no team to run in. Decline so the caller
        // reaches run_multi_member_path_parallel(), which raises the one
        // documented message for this build.
        return false;
#else
        if (omp_get_level() > 0) {
            // Same reason, same message owner: PathParallelLatency refuses
            // to start at a non-zero nesting level, and the composition may
            // not quietly succeed where the route it composes refuses.
            return false;
        }
        team_request =
            std::max(1, resolve_member_team_threads(path_parallel_threads));
        workers = std::min(team_request, static_cast<int>(members_.size()));
#endif
    }
    const auto& decision = node_lane_decision();
    bool storage_ready = false;
    if constexpr (std::is_same_v<T, double>) {
        storage_ready = node_lane_scratch_f64_ != nullptr &&
                        node_lane_output_f64_ != nullptr;
    } else {
        storage_ready =
            int16_messages()
                ? (node_lane_scratch_i16_ != nullptr &&
                   node_lane_output_i16_ != nullptr)
                : (node_lane_scratch_ != nullptr &&
                   node_lane_output_ != nullptr);
    }
    if (!decision.adopt || !storage_ready) {
        return false;
    }
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    ensemble_simd::HorizontalBatchInput<T> input;
    input.check_count = pcm_->check_count;
    input.bit_count = pcm_->bit_count;
    input.edge_count = static_cast<int>(pcm_->csr_ind.size());
    input.csr_ptr = pcm_->csr_ptr.data();
    input.csr_ind = pcm_->csr_ind.data();
    // The matrix's CSC, so each member round's convergence test is the
    // probe-then-fold (decision_parity.hpp); it and the
    // full row gather agree on every input.
    if (pcm_->has_csc()) {
        input.csc_ptr = pcm_->csc_ptr.data();
        input.csc_ind = pcm_->csc_ind.data();
    }
    input.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
    input.channel_llrs = channel_llrs_.data();
    input.syndromes = syndrome.data();
    input.shot_count = 1;
    input.syndrome_stride = checks;
    // This route's caller resolved the shot's class before choosing it,
    // so the driver reads that answer.
    input.shot_is_nonzero = ensemble_detail::shot_state_flag(state);
    input.member_orders = node_lane_member_orders_.data();
    // The node-lane driver is member-major, so it honours the
    // configured visit order exactly as the cross-shot backends do. Empty
    // means Identity and hands the backend nullptr.
    input.member_processing_order =
        horizontal_member_processing_order_.empty()
            ? nullptr
            : horizontal_member_processing_order_.data();
    input.member_count = static_cast<int>(members_.size());
    input.member_order_stride = checks;
    input.correction_limit = options_.correction_limit;
    input.max_iterations = options_.bp.max_iterations;
    input.min_sum_offset = options_.bp.min_sum_offset;
    input.min_sum_normalization = options_.bp.min_sum_normalization;
    input.min_sum_clamp = options_.bp.min_sum_clamp;
    input.collect_statistics = options_.collect_statistics;
    input.thread_count = team_request;
    input.schedule_flags = ensemble_simd::kScheduleFlagsPackedRefill;
    // `member_cutoff='arrival'`: the member team races its members (the
    // single-worker entry ignores the flag).
    if (options_.arrival_cutoff) {
        input.schedule_flags |= ensemble_simd::kScheduleArrival;
    }

    // The member-posterior boundary for this route, when the message store
    // is integer: the kernel decodes into a dense block of message-format
    // posteriors and this is where that block stops being integer. The
    // conversion is a multiply by a power of two (exact and strictly
    // order- and sign-preserving), so the hard decision the kernel
    // converged on is the hard decision the tail reads, and it goes
    // through the same shared entry the cross-shot route's adapter uses.
    // Nothing after this point knows the format existed.
    const T* posterior_view = nullptr;
    ensemble_simd::HorizontalBatchReport report;
    // The decoder's own cap, carried to the kernel. The f32 and int16
    // node lanes each ship two objects at one width; the process cap is
    // already inside their probes, and this is the half
    // that is a property of this decoder.
    [[maybe_unused]] const bool avx512_permitted =
        backend_allows(runtime::CpuSimdBackend::Avx512);
    // `llr_history='round_minimum'`: the kernel folds members 0 and 1's
    // planes straight into this shot's records (reset here: no round yet).
    reset_first_two_history();
    T* const history_rows =
        first_two_history() ? history_rows_.data() : nullptr;
    if constexpr (std::is_same_v<T, double>) {
        // The f64 twin is native `T`: no message store, nothing to
        // dequantise, the dense block is the boundary's own format.
        secs_attach(*node_lane_output_f64_);
        node_lane_output_f64_->history_rows = history_rows;
        report =
            path_parallel
                ? ensemble_simd::
                      run_horizontal_batch_node_lane_parallel_f64(
                          input, *node_lane_output_f64_,
                          *node_lane_scratch_f64_)
                : ensemble_simd::run_horizontal_batch_node_lane_f64(
                      input, *node_lane_output_f64_,
                      *node_lane_scratch_f64_);
        posterior_view =
            pcm_->bit_count == 0
                ? nullptr
                : node_lane_output_f64_->posterior_llrs.data();
    } else if (int16_messages()) {
        ensemble_simd::HorizontalBatchInputI16 int16_input =
            make_int16_input(input);
        // The same two entry points the float arm below chooses between,
        // for the same reason: under the member team each worker runs its
        // members through the kernel on the member pace
        // (core/detail/spin_wait.hpp).
        secs_attach(*node_lane_output_i16_, true);
        attach_int16_history(*node_lane_output_i16_);
        report =
            path_parallel
                ? ensemble_simd::
                      run_horizontal_batch_node_lane_parallel_i16(
                          int16_input, *node_lane_output_i16_,
                          *node_lane_scratch_i16_, avx512_permitted)
                : ensemble_simd::run_horizontal_batch_node_lane_i16(
                      int16_input, *node_lane_output_i16_,
                      *node_lane_scratch_i16_, avx512_permitted);
        // Members 0 and 1's round-minimum planes, dequantised beside the
        // boundary (adopt_int16_history).
        adopt_int16_history(*node_lane_output_i16_);
        if (pcm_->bit_count != 0) {
            // The same boundary the batch-one executors cross, through
            // the same shared entry: the block is installed and its rows
            // convert at first touch. The saturation tally is telemetry
            // and is taken over the whole block inside that entry, so it
            // stays a property of what the kernel published.
            posterior_view = install_int16_dense_view(
                node_lane_output_i16_->posterior_llrs.data());
        }
    } else {
        secs_attach(*node_lane_output_);
        node_lane_output_->history_rows = history_rows;
        report =
            path_parallel
                ? ensemble_simd::
                      run_horizontal_batch_node_lane_parallel_f32(
                          input, *node_lane_output_, *node_lane_scratch_,
                          avx512_permitted)
                : ensemble_simd::run_horizontal_batch_node_lane_f32(
                      input, *node_lane_output_, *node_lane_scratch_,
                      avx512_permitted);
        posterior_view = pcm_->bit_count == 0
                             ? nullptr
                             : node_lane_output_->posterior_llrs.data();
    }
    if (path_parallel) {
        member_team_granted_ = report.effective_workers;
    }
    if (options_.collect_statistics) {
        if (path_parallel) {
            // The partition record, and the field that says "the composed
            // member-parallel route ran" (the single-worker route publishes
            // neither); statistics-gated like the cross-shot publisher,
            // the route's ungated provenance being selected_backend.
            counters_.effective_workers = report.effective_workers;
            counters_.effective_workers_min = report.effective_workers;
        }
        add_backend_work_counters(counters_, report);
        if (int16_messages()) {
            // The route the quantiser's telemetry would otherwise never
            // reach: an Int16 caller whose only call shape is a batch-one
            // decode reads its counters here and nowhere else.
            publish_fixed_point_configuration_counters();
        }
        // Lane occupancy of the layouts this call ran:
        // a function of the prepared layouts, read once per call from
        // the scratch that owns them, under this gate and nowhere hot.
        ensemble_simd::NodeLaneOccupancy occupancy;
        if constexpr (std::is_same_v<T, double>) {
            occupancy = node_lane_scratch_f64_->occupancy();
        } else if (int16_messages()) {
            occupancy = node_lane_scratch_i16_->occupancy();
        } else {
            occupancy = node_lane_scratch_->occupancy();
        }
        counters_.node_lane_lanes_issued = occupancy.issued;
        counters_.node_lane_lanes_live = occupancy.live;
        counters_.node_lane_lanes_padding = occupancy.padding;
        counters_.node_lane_lanes_degree_tail = occupancy.degree_tail;
    }
    // Under the arrival cutoff, the members whose proofs arrived first, to
    // which the finaliser restricts its candidates.
    if (report.arrival_raced) {
        arrival_admitted_ = report.arrival_admitted;
        arrival_admitted_active_ = true;
    }
    // The route witness is the report's: at int16 two
    // objects answer this route and the capped one must not be published
    // under the wider one's name.
    counters_.selected_backend =
        ensemble_detail::node_lane_witness_backend(report.selected_backend);
    counters_.selected_vector_width = report.selected_vector_width;
    // auto_fallback_reason is left alone: on an Auto call it
    // already says that cross-shot SIMD did not run at batch one, which
    // stays true (node-lane is the other axis).

    const int* state_iterations = nullptr;
    const uint8_t* state_converged = nullptr;
    if constexpr (std::is_same_v<T, double>) {
        state_iterations = node_lane_output_f64_->iterations.data();
        state_converged = node_lane_output_f64_->converged.data();
    } else {
        state_iterations =
            int16_messages() ? node_lane_output_i16_->iterations.data()
                             : node_lane_output_->iterations.data();
        state_converged =
            int16_messages() ? node_lane_output_i16_->converged.data()
                             : node_lane_output_->converged.data();
    }
    if (history_rows != nullptr && !int16_messages()) {
        // A member that did not converge folded every round it ran; the
        // planes are read for a failed shot only, whose members all ran.
        // (The int16 lane dequantises its code planes above.)
        for (size_t member = 0;
             member < std::min(history_.size(), members_.size()); ++member) {
            history_[member].completed_rounds =
                state_converged[member] != 0U ? 0 : state_iterations[member];
        }
    }
    // The shared semantic tail. finalise_member_states owns
    // bp_success_shots / all_members_failed_shots for a decode that
    // finalises on `this` (unlike the batch path, which finalises on
    // clones and recomputes them), so this path must not count them again.
    finalise_dense_member_states(
        syndrome, posterior_view,
        state_iterations,
        state_converged,
        output_policy, state,
        // The member team's width: its workers score in a second region of the
        // same width and places; the single-worker route finalises serially.
        workers);

    // Republish the selected member's posterior. The scalar member
    // decoders were not run on this path, so last_posterior_llrs() would
    // otherwise hand back stale state, and that value is a published
    // output field. Storage is pre-sized when the policy
    // adopts, so this is one bit_count copy and no allocation.
    if (int16_messages()) {
        publish_int16_selected_posterior(
            node_lane_output_i16_->posterior_llrs.data(),
            (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero));
    } else if (last_selected_member_ >= 0 && pcm_->bit_count != 0 &&
        posterior_view != nullptr) {
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        const size_t base =
            static_cast<size_t>(last_selected_member_) * bits;
        const T* const selected = posterior_view + base;
        node_lane_selected_posterior_.assign(selected, selected + bits);
        node_lane_posterior_published_ = true;
    }
    return true;
}

template <typename T>
int SerialScheduleEnsemble<T>::prepare_simd_finalisers(
    int thread_count) {
    // The pool rule (decoders/core/detail/pool_rule.hpp): the pool only ever
    // appends, up to the frozen cap, and this call activates its own prefix.
    const int active = finaliser_pool_.activate(
        finaliser_pool_.target(static_cast<size_t>(thread_count),
                               thread_count),
        [&](int) {
            return std::unique_ptr<SerialScheduleEnsemble>(
                new SerialScheduleEnsemble(*this, FinaliseCloneTag{}));
        });
    for (const auto& worker : finaliser_pool_.active_slots()) worker->follow_channel(*this);
    return active;
}

template <typename T>
int SerialScheduleEnsemble<T>::prepare_tls(int thread_count) {
    // The pool rule; see prepare_simd_finalisers() above and
    // decoders/core/detail/pool_rule.hpp. A batch of one shot after a batch of
    // eight activates one clone of the eight.
    const int active = tls_pool_.activate(
        tls_pool_.target(static_cast<size_t>(thread_count), thread_count),
        [&](int) {
            return std::unique_ptr<SerialScheduleEnsemble>(
                new SerialScheduleEnsemble(*this, CloneTag{}));
        });
    for (const auto& worker : tls_pool_.active_slots()) worker->follow_channel(*this);
    return active;
}

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_horizontal_simd(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    size_t span_target_tiles,
    ensemble_simd::HorizontalChunkFloorPolicy floor_policy,
    const PackedSyndromeRows* packed_syndromes,
    bool publish_failed_logical_output,
    void (*repair_staged)(void*),
    void* repair_context) {
    // The vertical int16 tile takes this driver too, and it is the one
    // family whose readiness is not the float eligibility question: its
    // members are vertical (so `cross_shot_simd_eligible()` is false by
    // construction) and its output block is the int16 one. Its own guard,
    // therefore, and its own scratch: allocated here, the one body every
    // surface reaches, so the bare ensemble and both pipelines cannot
    // disagree about who pays for it.
    const bool vertical_int16_tile =
        vertical_int16_cross_shot_route(syndromes.shots);
    const bool any_axis =
        !vertical_int16_tile && any_axis_simd_eligible();
    // SECS on this route: the re-run after each chunk's pass.
    const bool secs_rerun = secs_active();
    if (vertical_int16_tile) {
        if (!simd_output_i16_) {
            LDPC_THROW("the vertical int16 route was not prepared");
        }
        if (!simd_scratch_i16_) {
            simd_scratch_i16_ = std::make_unique<
                ensemble_simd::HorizontalBatchScratchI16>();
        }
    } else if (!cross_shot_simd_eligible() || !simd_output_ ||
               (any_axis ? any_axis_scratch_ == nullptr
                         : simd_scratch_ == nullptr)) {
        LDPC_THROW("horizontal SIMD batch was not prepared");
    }
    // The selection, once for this call; see decode_prevalidated().
    if (logical_output && !logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    const size_t batch_size = syndromes.shots;
    // Every entry that reaches the cross-shot driver (this class's
    // batch entries and both pipelines') classified this exact block in
    // its validation pass; the chunk loop below hands the driver that
    // answer offset to each chunk.
    if (!shot_class_.covers(batch_size)) {
        LDPC_THROW(
            "the batch zero-syndrome classification does not cover this "
            "call");
    }
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    if (pcm_->csr_ind.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
        LDPC_THROW("horizontal SIMD edge count exceeds int range");
    }
    // The chunk loop offsets the packed base by `chunk_begin * stride`, so a
    // stride holds a whole row and the product over the batch is addressable.
    if (packed_syndromes != nullptr &&
        packed_syndromes->rows != nullptr && batch_size != 0 &&
        (packed_syndromes->stride < (checks + 7U) / 8U ||
         packed_syndromes->stride >
             std::numeric_limits<size_t>::max() / batch_size)) {
        LDPC_THROW("packed syndrome stride is below ceil(check_count / 8) "
                   "or too large for the batch");
    }
    // The pool rule may activate fewer workers than the resolver asked
    // for (the cap is frozen at configuration) and the parallel
    // regions below index the pool, so the activated count is this
    // chunk stream's worker count.
    const int thread_count = prepare_simd_finalisers(std::min(
        resolve_thread_count(num_threads),
        static_cast<int>(batch_size)));

    // Bound the dense M*shots*bits posterior to span_target_tiles AVX2
    // tiles per worker and to the shared byte budget; chunking is an
    // allocation control only (tiles independent, counters summed, same
    // semantic tail per shot). The Auto mirror calls the same function
    // with the same span (Force the constant kHorizontalSpanTargetTiles,
    // Auto the ladder rung its decision adopted at). The int16 store
    // (its horizontal span stream and its vertical tile, on every surface)
    // sizes at kHorizontalSpanTargetTilesI16, the same span in its
    // sixteen-lane tiles.
    const size_t budget_capacity =
        ensemble_simd::horizontal_chunk_capacity(
            static_cast<size_t>(thread_count),
            members_.size(),
            static_cast<size_t>(pcm_->bit_count),
            checks,
            static_cast<size_t>(options_.correction_limit),
            ensemble_simd::horizontal_store_span_target_tiles(
                int16_messages(), span_target_tiles),
            floor_policy,
            // The chunk bound is an allocation control, and the bytes it
            // bounds are the lane bytes really resident: two per lane on
            // the int16 route, four or eight on the float ones.
            int16_messages() ? sizeof(std::int16_t) : sizeof(T),
            chunk_budget_bytes(), 0,
            // The posterior rows the finaliser's output really stores.
            compact_posterior_member_count());
    // The width the selected backend tiles at: any-axis is AVX2 W8 by
    // process default where that object exists and AVX-512 W16 when the
    // call-shaped rule widens it (or that is the build's sole object).
    // Read once for the whole call, because the pricing and the report's own
    // provenance must be the same number.
    //
    // The width is resolved from the call's compacted shot count and the
    // team the resolver asked for (not the pool-clamped `thread_count`
    // below) because the Auto mirror above resolves it from exactly
    // those two numbers, and a mirror that priced one width while the
    // driver ran another would be the disagreement the mirror exists to
    // rule out. A pool that activates fewer workers only hands each of
    // them more shots, so the supply half of the rule stays true.
    // The call's active shots, which every team-sizing site below reads.
    const size_t call_active_shots = active_shot_count(shot_class_);
    const size_t executed_vector_width =
        int16_messages()
            ? forced_int16_batch_vector_width(
                  syndromes.shots, resolve_thread_count(num_threads))
        : any_axis ? resolve_any_axis_width(
                         call_active_shots,
                         resolve_thread_count(num_threads))
                   : resolve_cross_shot_width(
                         call_active_shots,
                         resolve_thread_count(num_threads));
    // The call's chunk: the budget's c0, or under the throughput budget as
    // much as the call's one memory reading allows (prepare_call_memory()),
    // with the flush bound F that reading sets. The Auto mirror resolves the
    // same value at the rung it adopted; a call that read nothing reads now
    // if its chunk grows the block, and that reading can only shrink it.
    admit_chunk_growth(budget_capacity, batch_size, true);
    const ensemble_simd::CallChunkResolution resolved_chunk = resolve_chunk(
        budget_capacity, batch_size, executed_vector_width,
        static_cast<size_t>(thread_count),
        call_memory_.known ? cohort_chunk_limit(thread_count, call_active_shots)
                           : std::numeric_limits<size_t>::max());
    const size_t chunk_capacity = resolved_chunk.shots;

    uint32_t executed_schedule_flags =
        ensemble_simd::kScheduleFlagsPackedRefill;
    // The call-shaped async-cohort gate, decided once for the whole call
    // and at the same point the schedule gate is, so a call runs one
    // executor on every chunk. The driver evaluates the same shared
    // decision with the partition it is about to run, so a priced call and
    // an executed call cannot disagree.
    const bool async_requested =
        options_.execution_policy ==
        SerialEnsembleExecutionPolicy::AsyncMemberCohort;
    const AsyncCohortGate async_gate =
        async_cohort_gate(thread_count,
                          std::min(chunk_capacity, batch_size),
                          executed_vector_width, call_active_shots);
    const char* const async_decline_reason = async_gate.decline_reason;
    const bool async_cohort = async_gate.adopt;
    if (async_cohort) {
        executed_schedule_flags |=
            ensemble_simd::kScheduleAsyncCohort;
        // `member_cutoff='arrival'`: the members' streams race on the shared
        // table (SerialEnsembleOptions::arrival_cutoff).
        if (options_.arrival_cutoff) {
            executed_schedule_flags |= ensemble_simd::kScheduleArrival;
        }
    }
    // `llr_history='round_minimum'`: the span stream keeps members 0 and 1's
    // planes and the compact payload hands them over as their failure rows.
    if (first_two_history()) {
        executed_schedule_flags |=
            ensemble_simd::kScheduleRoundMinimumHistory;
    }
    // The block as one group, at the first (largest) chunk and the extents
    // HorizontalBatchOutput::resize() gives the compact finaliser's payload,
    // and the SECS re-run's sums (no pass uses them), so the block peaks at
    // max(R, D).
    {
        const size_t shots = std::min(chunk_capacity, batch_size);
        const size_t members = members_.size();
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        const size_t states = shots * members;
        const auto group = [&](const auto& output, size_t posterior_members,
                               bool saturations) {
            release_chunk_group_to_grow({
                chunk_plane(output.posterior_llrs, shots * posterior_members * bits),
                chunk_plane(output.iterations, states),
                chunk_plane(output.converged, states),
                chunk_plane(output.hard_decisions, states * ((bits + 7U) / 8U)),
                chunk_plane(output.posterior_finite, states),
                chunk_plane(output.posterior_saturations, saturations ? states : 0),
                chunk_plane(output.kept_slot, shots),
                chunk_plane(secs_sums_, 0)});
        };
        // The compact payload's rows: the members it keeps, then its
        // final-posterior tail (compact_posterior_member_count).
        const size_t compact = compact_posterior_member_count();
        if (int16_messages()) {
            group(*simd_output_i16_, compact, options_.collect_statistics);
        } else {
            group(*simd_output_,
                  compact != 0 ? ensemble_detail::compact_posterior_rows(members, compact)
                               : members,
                  false);
        }
        chunk_block_shots_ = std::max(chunk_block_shots_, shots);
    }

    counters_ = {};
    stream_team_width_ = 0;
    publish_classification_scans();
    publish_cross_shot_within_shot_declines();
    // A finaliser clone's shot counters are recomputed by the owning batch
    // from the clones' own `chunk_failed_shots_` and are not
    // reduced, but the
    // member-round waste metric is only visible inside the finaliser, so
    // it is reduced, after the clones (which are cached across calls)
    // have been zeroed for this batch.
    if (options_.collect_statistics) {
        for (auto& finaliser : active_finalisers()) {
            finaliser->counters_.total_member_rounds = 0;
            finaliser->counters_.post_cutoff_member_rounds = 0;
            finaliser->counters_.saturated_member_posteriors = 0;
            finaliser->counters_.physical_output_rows_materialised = 0;
        }
    }
    simd_failure_shots_.clear();
    batch_aggregate_llrs_.clear();
    // True only while every executed chunk ran the cohort. The driver
    // re-evaluates the partition with the team it resolves to, so a chunk
    // it refuses turns the whole call's read-back back into ShotParallel
    // for the whole call.
    bool async_cohort_executed = async_cohort;
    // The widest team an executed chunk partitioned by (the cohort's record).
    int cohort_workers = 0;

    // The tile-local finaliser. The cross-shot driver hands each span back
    // to the worker that decoded it, from inside the decode team, while
    // that span's posterior rows are still the worker's own, and before
    // it reuses them. This object is what that worker runs, so no second
    // OpenMP region follows the backend: the prior-NLL
    // scoring, the selection, the selected correction (or logical) row
    // written straight into the caller's output block, and, for a shot no
    // member solved, the fixed member/bit-order aggregate recorded on the
    // worker's own failure list for the postprocess pass.
    //
    // Order. Each shot owns its own output row, so ascending shot order is
    // free. The failure list is assembled from the clones in worker-id
    // order after the join, which is ascending shot order because worker
    // ids own ascending tile ranges. Nothing accumulates in completion
    // order anywhere.
    struct TileFinaliser final
        : public ensemble_simd::HorizontalSpanFinaliser<T> {
        SerialScheduleEnsemble* owner = nullptr;
        detail::SyndromeRowsView syndromes;
        detail::MutableRowsView out;
        std::vector<int>* out_iters = nullptr;
        std::vector<uint8_t>* out_converged = nullptr;
        std::vector<int>* out_selected_members = nullptr;
        bool logical_output = false;
        bool publish_failed_logical_output = true;
        ensemble_detail::PhysicalOutputMaterialisation output_policy =
            ensemble_detail::PhysicalOutputMaterialisation::None;
        size_t chunk_begin = 0;
        int member_count = 0;
        int bit_count = 0;
        // The call's finalisation errors, keyed by the call's shot: a
        // shot's error is captured (an exception must not
        // cross an OpenMP structured block), shots above a captured one
        // are skipped, and the owning batch raises after the join.
        detail::BatchShotFailure* failure = nullptr;

        bool compact_retirement_payload() const noexcept override {
            return true;
        }
        size_t compact_posterior_members(size_t) const noexcept override {
            return owner->compact_posterior_member_count();
        }

        void finalise_span(
            int worker_id,
            const size_t* shots,
            size_t shot_count,
            const ensemble_simd::HorizontalBatchOutput<T>& output)
            noexcept override {
            for (size_t index = 0; index < shot_count; ++index) {
                finalise_shot(worker_id, shots[index], output, false);
            }
        }

        void finalise_zero_shot(
            int worker_id,
            size_t shot,
            const ensemble_simd::HorizontalBatchOutput<T>& output)
            noexcept override {
            finalise_shot(worker_id, shot, output, true);
        }

        void finalise_shot(
            int worker_id,
            size_t local,
            const ensemble_simd::HorizontalBatchOutput<T>& output,
            bool zero_syndrome) noexcept {
            const size_t state_base =
                output.state_index(local, 0, member_count);
            // A zero shot's posterior rows are unspecified (the
            // backends do not write them) and the finaliser answers it
            // algebraically, so it is handed none.
            const T* posterior_view =
                (zero_syndrome || bit_count == 0)
                    ? nullptr
                    : output.posterior_llrs.data() +
                          output.posterior_index(local, 0, bit_count);
            const uint8_t* hard_view =
                zero_syndrome || output.hard_row_stride == 0
                    ? nullptr
                    : output.hard_decisions.data() +
                          output.hard_index(local, 0, member_count);
            const uint8_t* finite_view =
                zero_syndrome || output.posterior_finite.empty()
                    ? nullptr
                    : output.posterior_finite.data() + state_base;
            // `local` indexes the chunk's own planes; `global` addresses the
            // call's rows (`syndromes`, `out`, `out_iters`).
            finalise_shot_views(
                worker_id, local, posterior_view,
                output.iterations.data() + state_base,
                output.converged.data() + state_base,
                zero_syndrome, hard_view, finite_view,
                output.hard_row_stride, secs_row(output.secs_sums, local));
        }
        // secs: the shot's row of the chunk's sums.
        const std::int32_t* secs_row(const std::int32_t* sums, size_t local) const noexcept {
            return sums ? sums + local * static_cast<size_t>(bit_count) : nullptr;
        }

        // The finalisation proper, expressed on views,
        // so the int16 route can hand it a
        // dequantised member block and everything downstream (the
        // prior-NLL scoring, the selection, the aggregate)
        // is the one implementation both precisions run.
        void finalise_shot_views(
            int worker_id,
            size_t local,
            const T* posterior_view,
            const int* iterations,
            const uint8_t* converged,
            bool zero_syndrome,
            const uint8_t* hard_view,
            const uint8_t* finite_view,
            size_t hard_row_stride,
            const std::int32_t* secs_sums) noexcept {
            const size_t global = chunk_begin + local;
            if (failure->skip(static_cast<std::int64_t>(global))) {
                return;
            }
            try {
                auto& worker =
                    owner->finaliser_pool_[static_cast<size_t>(worker_id)];
                worker.secs_shot_sums_ = secs_sums;
                worker.finalise_dense_member_states(
                    syndromes.row(global), posterior_view,
                    iterations,
                    converged,
                    output_policy,
                    // The span stream already told this call which side
                    // of the classification the shot is on; the finaliser
                    // is not going to read the row to find out again.
                    zero_syndrome
                        ? ensemble_detail::ShotSyndromeState::Zero
                        : ensemble_detail::ShotSyndromeState::Nonzero,
                    1, hard_view, finite_view,
                    hard_row_stride,
                    ensemble_detail::SelectedOutputPublication{
                        logical_output
                            ? ensemble_detail::SelectedOutputKind::Logical
                            : ensemble_detail::SelectedOutputKind::Physical,
                        out.row(global),
                        publish_failed_logical_output});
                if (out_iters) {
                    (*out_iters)[global] = worker.last_iterations_;
                }
                if (out_converged) {
                    (*out_converged)[global] =
                        worker.last_converged_ ? 1U : 0U;
                }
                if (out_selected_members) {
                    (*out_selected_members)[global] =
                        worker.last_selected_member_;
                }
                if (!worker.last_converged_) {
                    // The worker's own record: only failed rows are
                    // stored.
                    worker.chunk_failed_shots_.push_back(local);
                    if (bit_count != 0) {
                        worker.chunk_failed_aggregate_.insert(
                            worker.chunk_failed_aggregate_.end(),
                            worker.aggregate_llrs_.begin(),
                            worker.aggregate_llrs_.end());
                        const auto further = worker.last_further_rows_llrs();
                        worker.chunk_failed_aggregate_.insert(
                            worker.chunk_failed_aggregate_.end(),
                            further.begin(), further.end());
                    }
                }
            } catch (...) {
                failure->capture(static_cast<std::int64_t>(global));
            }
        }
    };

    // The member-posterior boundary. The int16 route decodes into a dense
    // block of posteriors in the message format. This adapter installs that
    // block as the finalising worker's view and calls the finalisation of the
    // float route. A row is dequantised at its first reading: a multiply by a
    // power of two, exact and sign-preserving, so the hard decision the kernel
    // converged on is the one the tail reads.
    //
    // Spans are worker-owned and disjoint, so a per-worker staging block
    // of M x N values is all the extra memory the route costs.
    struct TileFinaliserI16 final
        : public ensemble_simd::HorizontalSpanFinaliser<std::int16_t> {
        TileFinaliser* base = nullptr;
        SerialScheduleEnsemble* owner = nullptr;
        int member_count = 0;
        int bit_count = 0;

        bool compact_retirement_payload() const noexcept override {
            return true;
        }
        size_t compact_posterior_members(size_t) const noexcept override {
            return owner->compact_posterior_member_count();
        }

        void finalise_span(
            int worker_id,
            const size_t* shots,
            size_t shot_count,
            const ensemble_simd::HorizontalBatchOutputI16& output)
            noexcept override {
            for (size_t index = 0; index < shot_count; ++index) {
                finalise(worker_id, shots[index], output, false);
            }
        }

        void finalise_zero_shot(
            int worker_id,
            size_t shot,
            const ensemble_simd::HorizontalBatchOutputI16& output)
            noexcept override {
            finalise(worker_id, shot, output, true);
        }

        void finalise(
            int worker_id,
            size_t local,
            const ensemble_simd::HorizontalBatchOutputI16& output,
            bool zero_syndrome) noexcept {
            const auto global =
                static_cast<std::int64_t>(base->chunk_begin + local);
            if (base->failure->skip(global)) {
                return;
            }
            const T* posterior_view = nullptr;
            if (!zero_syndrome && bit_count != 0) {
                try {
                    auto& worker =
                        owner->finaliser_pool_[static_cast<size_t>(worker_id)];
                    // The hottest of the three boundaries: it runs per
                    // shot of a batch, and a converged shot reads few of
                    // its M rows, so installing the block sizes the
                    // staging, tallies the saturations (a compare per
                    // code, telemetry-gated) and converts nothing; the
                    // rows convert at first touch. Spans are worker-owned
                    // and disjoint, so the memo is this worker's alone.
                    uint64_t saturation_count = 0;
                    const bool saturation_count_supplied =
                        !output.posterior_saturations.empty();
                    if (saturation_count_supplied) {
                        const size_t state_base = output.state_index(
                            local, 0, member_count);
                        for (int member = 0; member < member_count;
                             ++member) {
                            saturation_count +=
                                output.posterior_saturations[
                                    state_base +
                                    static_cast<size_t>(member)];
                        }
                    }
                    posterior_view = worker.install_int16_dense_view(
                        output.posterior_llrs.data() +
                            output.posterior_index(local, 0, bit_count),
                        saturation_count, saturation_count_supplied,
                        output.posterior_member_count);
                } catch (...) {
                    base->failure->capture(global);
                    return;
                }
            }
            const size_t state_base =
                output.state_index(local, 0, member_count);
            const uint8_t* hard_view =
                zero_syndrome || output.hard_row_stride == 0
                    ? nullptr
                    : output.hard_decisions.data() +
                          output.hard_index(local, 0, member_count);
            const uint8_t* finite_view =
                zero_syndrome || output.posterior_finite.empty()
                    ? nullptr
                    : output.posterior_finite.data() + state_base;
            base->finalise_shot_views(
                worker_id, local, posterior_view,
                output.iterations.data() + state_base,
                output.converged.data() + state_base,
                zero_syndrome, hard_view, finite_view,
                output.hard_row_stride, base->secs_row(output.secs_sums, local));
        }
    };

    detail::BatchShotFailure stage_one_failure;
    TileFinaliser tile_finaliser;
    tile_finaliser.owner = this;
    tile_finaliser.failure = &stage_one_failure;
    tile_finaliser.syndromes = syndromes;
    tile_finaliser.out = out;
    tile_finaliser.out_iters = out_iters;
    tile_finaliser.out_converged = out_converged;
    tile_finaliser.out_selected_members = out_selected_members;
    tile_finaliser.logical_output = logical_output;
    tile_finaliser.publish_failed_logical_output =
        publish_failed_logical_output;
    tile_finaliser.output_policy = output_policy;
    tile_finaliser.member_count = static_cast<int>(members_.size());
    tile_finaliser.bit_count = pcm_->bit_count;

    TileFinaliserI16 tile_finaliser_i16;
    tile_finaliser_i16.base = &tile_finaliser;
    tile_finaliser_i16.owner = this;
    tile_finaliser_i16.member_count = static_cast<int>(members_.size());
    tile_finaliser_i16.bit_count = pcm_->bit_count;

    for (size_t chunk_begin = 0;
         chunk_begin < batch_size;
         chunk_begin += chunk_capacity) {
        const size_t chunk_size = std::min(
            chunk_capacity, batch_size - chunk_begin);
        // With no repair stage to consume it, the failure pair holds one
        // chunk's failures at most (the last chunk's after the call).
        if (repair_staged == nullptr) {
            simd_failure_shots_.clear();
            batch_aggregate_llrs_.clear();
        }
        // Nothing is packed here: the batch arrives flat and the backend
        // takes a base pointer plus a row stride, so the chunk is the
        // caller's own bytes offset to its first shot.
        ensemble_simd::HorizontalBatchInput<T> input;
        input.check_count = pcm_->check_count;
        input.bit_count = pcm_->bit_count;
        input.edge_count =
            static_cast<int>(pcm_->csr_ind.size());
        input.csr_ptr = pcm_->csr_ptr.data();
        input.csr_ind = pcm_->csr_ind.data();
        input.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
        input.channel_llrs = channel_llrs_.data();
        // The caller's block offset to this chunk's first shot (a chunk is
        // a contiguous run; a padded block reaches the kernels without a
        // repack). Null-guarded: forming `data + chunk_begin * stride` on
        // a zero-width block's null pointer would be undefined.
        input.syndromes =
            syndromes.data == nullptr
                ? nullptr
                : syndromes.data + chunk_begin * syndromes.stride;
        input.shot_count = chunk_size;
        input.syndrome_stride = syndromes.stride;
        // This chunk's slice of the call's one classification. A chunk is
        // a contiguous run of shots, so the offset is exact, and
        // the driver compacts from these bytes.
        input.shot_is_nonzero =
            shot_class_.flags() == nullptr
                ? nullptr
                : shot_class_.flags() + chunk_begin;
        // The packed mirror, offset to this chunk's first shot. Nothing
        // is rebuilt per chunk: the byte block above is the boundary's
        // one block at its own stride, and the packed rows are the
        // caller's buffer and keep the caller's stride, which is how a
        // row-padded Sinter b8 block reaches the driver without a repack.
        // A chunk is a contiguous run of shots, so the offset is exact.
        if (packed_syndromes != nullptr &&
            packed_syndromes->rows != nullptr && checks != 0) {
            input.syndromes_packed =
                packed_syndromes->rows +
                chunk_begin * packed_syndromes->stride;
            input.syndrome_packed_stride = packed_syndromes->stride;
        }
        input.member_orders = horizontal_member_orders_.data();
        input.member_processing_order =
            horizontal_member_processing_order_.empty()
                ? nullptr
                : horizontal_member_processing_order_.data();
        input.member_count = static_cast<int>(members_.size());
        input.member_order_stride = any_axis_order_stride_;
        // Empty on an any-axis set and when nothing commutes, in which
        // case every backend takes its ordinary row loop (same bytes
        // either way).
        if (!horizontal_member_pair_plan_.empty()) {
            input.member_pair_plan =
                horizontal_member_pair_plan_.data();
            input.member_pair_steps =
                horizontal_member_pair_steps_.data();
            input.member_pair_plan_stride =
                horizontal_member_pair_stride_;
        }
        input.correction_limit = options_.correction_limit;
        input.max_iterations = options_.bp.max_iterations;
        input.min_sum_offset = options_.bp.min_sum_offset;
        input.min_sum_normalization =
            options_.bp.min_sum_normalization;
        input.min_sum_clamp = options_.bp.min_sum_clamp;
        input.collect_statistics = options_.collect_statistics;
        input.thread_count = thread_count;
        input.worker_hot_bytes =
            cross_shot_worker_hot_bytes(thread_count, call_active_shots);
        // The width the call was priced at, stated to the driver so the
        // object that runs is the object the Auto mirror, the chunk
        // pricing and the published provenance all
        // spoke about. Without this the driver would re-derive a
        // process-level width and a call-shaped choice would be priced
        // and then not executed.
        input.vector_width = executed_vector_width;
        input.schedule_flags = executed_schedule_flags;

        // The cohort cuts its streams along a mixed-axis set's axis order, so
        // no stream carries only vertical members; the member-major route
        // visits members in id order. The backend runs the cohort where the
        // chunk has a non-zero shot and more than one worker is available.
        if (async_cohort && !team_axis_order_.empty() &&
            horizontal_member_processing_order_.empty() &&
            active_shot_count(shot_class_, chunk_begin, chunk_size) != 0 &&
            ensemble_simd::horizontal_resolve_available_threads(
                thread_count, input.worker_hot_bytes) > 1) {
            input.member_processing_order = team_axis_order_.data();
        }
        for (auto& finaliser : active_finalisers()) {
            finaliser->chunk_failed_shots_.clear();
            finaliser->chunk_failed_aggregate_.clear();
            finaliser->secs_deferred_ = secs_rerun;
        }
        tile_finaliser.chunk_begin = chunk_begin;
        // The chunk's pass adds no SECS terms (the re-run below writes them).
        const auto clear_secs = [&](auto& output) {
            output.secs_posteriors = nullptr;
            output.secs_sums = nullptr;
            output.secs_fraction = int16_messages() ? options_.message_frac_bits : -1;
        };

        // The two entry points share every field above; what differs is
        // the per-member axis, the CSC view a vertical iteration addresses and
        // the width the call is guaranteed to run at. An all-horizontal
        // member set never builds the any-axis input and never reaches
        // that entry point.
        // The chunk's backend call, one dispatch for the chunk's pass and
        // for the SECS re-run below (which hands its own input and inert
        // finalisers).
        const auto run_backend =
            [&](ensemble_simd::HorizontalBatchInput<T>& in,
                ensemble_simd::HorizontalSpanFinaliser<T>* fin,
                ensemble_simd::HorizontalSpanFinaliser<std::int16_t>* fin16,
                bool pass) {
            ensemble_simd::HorizontalBatchReport rep;
            in.span_finaliser = fin;
            if (int16_messages()) {
                // The int16 route. Same chunk, same shots,
                // same schedule and the same span finalisation
                // contract; the sibling view substitutes
                // the quantised prior and transform, and
                // the adapter above dequantises at the
                // member-posterior boundary.
                //
                // Exclusive with the any-axis and float64
                // branches below: a mixed-axis set is refused
                // at Int16 when the ensemble is built, and an
                // all-vertical one takes the vertical tile
                // here. `T` = double with Int16 messages is
                // served here too, because the store is int16
                // whatever the scalar type is.
                ensemble_simd::HorizontalBatchInputI16 int16_input =
                    make_int16_input(in);
                int16_input.span_finaliser = fin16;
                if (pass) clear_secs(*simd_output_i16_);
                if (vertical_int16_route()) {
                    // The vertical tile. The same chunk, the same shots, the
                    // same span finalisation contract and the same quantised
                    // transform; what differs is the axis a member visits and
                    // the CSC view a vertical iteration addresses: `member_orders`
                    // already holds bit permutations at the any-axis stride,
                    // because prepare_vertical_int16() wrote them there. A
                    // mixed set cannot arrive here: Int16 validation rejects
                    // it at construction, and `vertical_int16_route()` above
                    // holds only when every member is `VerticalBits`. The
                    // entry itself cannot re-check that (the input struct
                    // has no per-member axis field), so the guarantee is
                    // this predicate's and the validator's.
                    ensemble_simd::VerticalBatchInputI16 vertical_input;
                    vertical_input.horizontal = int16_input;
                    vertical_input.csc_ptr = pcm_->csc_ptr.data();
                    vertical_input.csc_ind = pcm_->csc_ind.empty()
                                                 ? nullptr
                                                 : pcm_->csc_ind.data();
                    vertical_input.csc_edge = pcm_->csc_edge.empty()
                                                  ? nullptr
                                                  : pcm_->csc_edge.data();
                    vertical_input.max_column_degree =
                        static_cast<int>(max_column_degree());
                    rep = ensemble_simd::run_vertical_cross_shot_batch_i16(
                        vertical_input, *simd_output_i16_,
                        *simd_scratch_i16_);
                } else {
                    rep = ensemble_simd::
                        run_horizontal_batch_prevalidated_force_i16(
                            int16_input, *simd_output_i16_,
                            *simd_scratch_i16_);
                }
            } else {
                if (pass) clear_secs(*simd_output_);
                if (any_axis) {
                    ensemble_simd::AnyAxisBatchInput<T> any_axis_input;
                    any_axis_input.horizontal = in;
                    any_axis_input.member_axes =
                        any_axis_member_axes_.data();
                    any_axis_input.csc_ptr = pcm_->csc_ptr.data();
                    any_axis_input.csc_ind = pcm_->csc_ind.empty()
                                                 ? nullptr
                                                 : pcm_->csc_ind.data();
                    any_axis_input.csc_edge = pcm_->csc_edge.empty()
                                                  ? nullptr
                                                  : pcm_->csc_edge.data();
                    any_axis_input.max_column_degree =
                        static_cast<int>(max_column_degree());
                    rep = ensemble_simd::
                        run_any_axis_batch_prevalidated_force<T>(
                            any_axis_input, *simd_output_,
                            *any_axis_scratch_);
                } else if constexpr (std::is_same_v<T, float>) {
                    rep = ensemble_simd::
                        run_horizontal_batch_prevalidated_force_f32(
                            in, *simd_output_, *simd_scratch_);
                } else {
                    rep = ensemble_simd::
                        run_horizontal_batch_prevalidated_force_f64(
                            in, *simd_output_, *simd_scratch_);
                }
            }
            return rep;
        };
        ensemble_simd::HorizontalBatchReport report;
        {
            // The deferral lasts exactly as long as the pass's in-call
            // finalisation.
            const detail::ScopeExit undefer([this]() noexcept {
                for (auto& finaliser : active_finalisers()) {
                    finaliser->secs_deferred_ = false;
                }
            });
            report = run_backend(input, &tile_finaliser, &tile_finaliser_i16, true);
        }
        if (report.selected_backend ==
            ensemble_simd::HorizontalBackendKind::Scalar) {
            LDPC_THROW(
                "forced horizontal SIMD did not select a SIMD backend");
        }
        async_cohort_executed =
            async_cohort_executed && report.async_cohort_selected;
        cohort_workers = std::max(cohort_workers, report.effective_workers);
        stream_team_width_ =
            std::max(stream_team_width_, report.effective_workers);
        // The partition this call ran, ungated provenance.
        const bool first_chunk = counters_.executed_chunks == 0;
        ++counters_.executed_chunks;
        if (options_.collect_statistics) {
            add_backend_work_counters(counters_, report);
            if (!report.fallback_reason.empty()) {
                counters_.auto_fallback_reason =
                    report.fallback_reason;
            }
            // The executed partition record: `chunk_size` is what this
            // chunk ran and `report.effective_workers` the backend's own
            // post-min-chain value.
            // Read off the input this chunk executed with, so the
            // count cannot claim a mirror the guard
            // above declined to install.
            if (input.syndromes_packed != nullptr) {
                ++counters_.packed_syndrome_chunks;
            }
            counters_.executed_chunk_shots.push_back(
                static_cast<uint64_t>(chunk_size));
            counters_.effective_workers =
                first_chunk ? report.effective_workers
                            : std::max(counters_.effective_workers,
                                       report.effective_workers);
            counters_.effective_workers_min =
                first_chunk ? report.effective_workers
                            : std::min(counters_.effective_workers_min,
                                       report.effective_workers);
        }

        // The SECS re-run (serial_schedule_ensemble.hpp states why it is
        // exact): the chunk's failed shots, in the clones' order, run every
        // member for secs_round() rounds in bounded groups; the group's
        // round-s terms land in its compact sums and each shot's SECS row
        // in its staged record. The finalisers are inert, so nothing else
        // the pass published is touched.
        if (secs_rerun) {
            struct Inert final : ensemble_simd::HorizontalSpanFinaliser<T> {
                size_t members = 0;
                bool compact_retirement_payload() const noexcept override { return true; }
                size_t compact_posterior_members(size_t) const noexcept override { return members; }
                void finalise_span(int, const size_t*, size_t,
                                   const ensemble_simd::HorizontalBatchOutput<T>&) noexcept override {}
                void finalise_zero_shot(int, size_t,
                                        const ensemble_simd::HorizontalBatchOutput<T>&) noexcept override {}
            };
            struct Inert16 final : ensemble_simd::HorizontalSpanFinaliser<std::int16_t> {
                size_t members = 0;
                bool compact_retirement_payload() const noexcept override { return true; }
                size_t compact_posterior_members(size_t) const noexcept override { return members; }
                void finalise_span(int, const size_t*, size_t,
                                   const ensemble_simd::HorizontalBatchOutput<std::int16_t>&) noexcept override {}
                void finalise_zero_shot(int, size_t,
                                        const ensemble_simd::HorizontalBatchOutput<std::int16_t>&) noexcept override {}
            };
            const auto clones = active_finalisers();
            std::vector<std::pair<size_t, size_t>> failed;  // (clone, record)
            for (size_t slot = 0; slot < clones.size(); ++slot) {
                for (size_t record = 0; record < clones[slot]->chunk_failed_shots_.size(); ++record) {
                    failed.emplace_back(slot, record);
                }
            }
            const size_t bits = static_cast<size_t>(pcm_->bit_count);
            const size_t checks = static_cast<size_t>(pcm_->check_count);
            const size_t width = handoff_width();
            const size_t offset = width > bits ? bits : 0U;
            const int members = static_cast<int>(members_.size());
            const size_t group = secs_rerun_group_shots();
            Inert inert;
            Inert16 inert16;
            inert.members = inert16.members = compact_posterior_member_count();
            for (size_t first = 0; first < failed.size(); first += group) {
                const size_t count = std::min(group, failed.size() - first);
                secs_rerun_syndromes_.resize(count * checks);
                for (size_t index = 0; index < count; ++index) {
                    const auto [slot, record] = failed[first + index];
                    const auto row = syndromes.row(chunk_begin + clones[slot]->chunk_failed_shots_[record]);
                    std::copy(row.begin(), row.end(),
                              secs_rerun_syndromes_.begin() + static_cast<std::ptrdiff_t>(index * checks));
                }
                secs_sums_.assign(count * bits, 0);
                ensemble_simd::HorizontalBatchInput<T> rerun = input;
                rerun.syndromes = secs_rerun_syndromes_.data();
                rerun.syndrome_stride = checks;
                rerun.shot_count = count;
                rerun.shot_is_nonzero = nullptr;
                rerun.syndromes_packed = nullptr;
                rerun.syndrome_packed_stride = 0;
                rerun.max_iterations = secs_round();
                rerun.collect_statistics = false;
                rerun.schedule_flags = executed_schedule_flags &
                                       ~(ensemble_simd::kScheduleAsyncCohort |
                                         ensemble_simd::kScheduleArrival |
                                         ensemble_simd::kScheduleRoundMinimumHistory);
                const auto attach_sums = [&](auto& output, bool on) {
                    output.secs_posteriors = nullptr;
                    output.secs_sums = on ? secs_sums_.data() : nullptr;
                    output.secs_fraction = int16_messages() ? options_.message_frac_bits : -1;
                };
                if (int16_messages()) {
                    attach_sums(*simd_output_i16_, true);
                } else {
                    attach_sums(*simd_output_, true);
                }
                {
                    const detail::ScopeExit detach([&]() noexcept {
                        if (int16_messages()) {
                            attach_sums(*simd_output_i16_, false);
                        } else {
                            attach_sums(*simd_output_, false);
                        }
                    });
                    run_backend(rerun, &inert, &inert16, false);
                }
                for (size_t index = 0; index < count; ++index) {
                    const auto [slot, record] = failed[first + index];
                    T* const row = clones[slot]->chunk_failed_aggregate_.data() + record * width + offset;
                    const std::int32_t* const sums = secs_sums_.data() + index * bits;
                    for (size_t bit = 0; bit < bits; ++bit) {
                        row[bit] = ensemble_detail::secs_value(channel_llrs_[bit], sums[bit], members);
                    }
                }
            }
        }

        // The stable failure pair, assembled from the clones. Worker ids
        // own ascending tile ranges and each clone recorded its span in
        // ascending order, so walking the pool in id order appends the
        // chunk's failed shots in ascending shot order, without a
        // chunk-sized flag array or a chunk-sized aggregate block. After a
        // finalisation error only the failures below its shot are staged;
        // they are repaired before the error is raised, so the call raises
        // the lowest failing shot's error in either stage. The rows move in
        // two steps: the owner's block grows once by the chunk's rows (a
        // reservation: it grows without a fill), then each clone's rows are
        // copied to their fixed offset by the team, so neither the copy nor
        // the block's first touch is the calling thread's alone.
        const bool stage_one_failed = stage_one_failure.failed();
        const size_t staged_below =
            stage_one_failed
                ? static_cast<size_t>(stage_one_failure.index()) -
                      chunk_begin
                : chunk_size;
        const auto finalisers = active_finalisers();
        const size_t row_width = handoff_width();
        std::vector<size_t> row_offsets(finalisers.size() + 1, 0);
        size_t chunk_failures = 0;
        for (size_t slot = 0; slot < finalisers.size(); ++slot) {
            const auto& shots = finalisers[slot]->chunk_failed_shots_;
            const size_t kept = static_cast<size_t>(
                std::lower_bound(shots.begin(), shots.end(),
                                 staged_below) -
                shots.begin());
            chunk_failures += kept;
            for (size_t index = 0; index < kept; ++index) {
                simd_failure_shots_.push_back(chunk_begin + shots[index]);
            }
            row_offsets[slot + 1] = row_offsets[slot] + kept * row_width;
        }
        const size_t rows_begin = batch_aggregate_llrs_.size();
        batch_aggregate_llrs_.resize(rows_begin + row_offsets.back());
        const int copy_workers = static_cast<int>(finalisers.size());
        const auto copy_rows = [&](int slot) {
            const size_t first = row_offsets[static_cast<size_t>(slot)];
            const size_t count = row_offsets[static_cast<size_t>(slot) + 1] - first;
            const auto source = finalisers[static_cast<size_t>(slot)]
                                    ->chunk_failed_aggregate_.begin();
            std::copy(source, source + static_cast<std::ptrdiff_t>(count),
                      batch_aggregate_llrs_.begin() +
                          static_cast<std::ptrdiff_t>(rows_begin + first));
        };
        // The stream team's width (stream_team_width_): the copy keeps the
        // SMT siblings exactly where the stream team keeps them. A narrower
        // team between two wider ones makes the OpenMP runtime end the
        // surplus pool threads at the copy and start new ones at the next
        // team, every chunk. Narrower than the clone count it opens on
        // distinct cores under active binding (runtime::TeamCorePlacement);
        // the static loop still covers every clone's slot.
        const int copy_team =
            std::min(copy_workers, std::max(1, stream_team_width_));
        if (copy_team > 1 &&
            row_offsets.back() * sizeof(T) >= kParallelStagingCopyBytes) {
#if defined(_OPENMP) && !defined(LDPC_TSAN_STD_THREADS)
            // proc_bind(spread) where the places pair SMT siblings and the
            // team fits on distinct cores; the bind-var elsewhere.
            const bool spread_clause =
                runtime::TeamCorePlacement::spreads(copy_team);
            const runtime::TeamCorePlacement cores(
                copy_team, copy_workers,
                spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
            const runtime::LeaderPlaceGuard leader(
                cores.active() ? 1 : copy_team, spread_clause);
            const auto copy_team_body = [&]() {
                const runtime::TeamCorePlacement::Pin pin(
                    cores, omp_get_thread_num());
#pragma omp for schedule(static)
                for (int slot = 0; slot < copy_workers; ++slot) {
                    copy_rows(slot);
                }
            };
            if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(copy_team)) proc_bind(spread)
                copy_team_body();
            } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(copy_team))
                copy_team_body();
            }
#else
            for (int slot = 0; slot < copy_workers; ++slot) {
                copy_rows(slot);
            }
#endif
        } else {
            for (int slot = 0; slot < copy_workers; ++slot) {
                copy_rows(slot);
            }
        }
        if (options_.collect_statistics) {
            counters_.all_members_failed_shots +=
                static_cast<uint64_t>(chunk_failures);
            counters_.bp_success_shots +=
                static_cast<uint64_t>(chunk_size - chunk_failures);
        }
        // At the staging bound the pair is repaired (by a pipeline) and
        // cleared, so the call holds one bound of failed rows.
        if (stage_one_failed ||
            (batch_aggregate_llrs_.size() >=
                 resolved_chunk.flush_bytes / sizeof(T) &&
             !batch_aggregate_llrs_.empty())) {
            if (repair_staged != nullptr) {
                repair_staged(repair_context);
            }
            simd_failure_shots_.clear();
            batch_aggregate_llrs_.clear();
        }
        stage_one_failure.rethrow_if_failed();
    }

    if (options_.collect_statistics) {
        for (const auto& finaliser : active_finalisers()) {
            counters_.total_member_rounds +=
                finaliser->counters_.total_member_rounds;
            counters_.post_cutoff_member_rounds +=
                finaliser->counters_.post_cutoff_member_rounds;
            counters_.saturated_member_posteriors +=
                finaliser->counters_.saturated_member_posteriors;
            counters_.physical_output_rows_materialised +=
                finaliser->counters_
                    .physical_output_rows_materialised;
        }
        publish_fixed_point_configuration_counters();
    }

    // Reported only once the backend has run every chunk (set before the
    // loop, an exception mid-batch would leave counters claiming a completed
    // run). What this route resolves to, at the width it ran: on both
    // cross-shot routes the width is the ISA, so a call the width rule
    // widened publishes the wider object's name.
    counters_.selected_backend =
        int16_messages()
            // The int16 store has twice the float32 lanes per ISA, so it
            // owns a distinct width map.
            ? serial_ensemble_int16_backend_for_width(
                  executed_vector_width)
        : any_axis ? serial_ensemble_any_axis_backend_for_width(
                         executed_vector_width, sizeof(T))
                   : serial_ensemble_backend_for_width(
                         executed_vector_width, sizeof(T));
    counters_.selected_vector_width =
        static_cast<int>(executed_vector_width);
    // The executor that ran, from the driver's own
    // answer: a call that reached the
    // backend and was refused there (the residency ceiling, or a runtime
    // team narrower than this level resolved) must read back ShotParallel.
    // Set after the loop for the same reason the backend provenance is: a
    // batch that raised mid-way did not run this executor to completion.
    if (async_cohort_executed) {
        counters_.selected_execution_policy =
            SerialEnsembleExecutionPolicy::AsyncMemberCohort;
        // The cohort's streams ran a shot's members at once, at most one a
        // member.
        counters_.path_capacity = make_path_capacity(
            member_count(), member_count(),
            std::clamp(cohort_workers, 1, member_count()));
    } else if (async_requested &&
               options_.collect_statistics &&
               counters_.auto_fallback_reason.empty() &&
               async_decline_reason[0] != '\0') {
        counters_.auto_fallback_reason = async_decline_reason;
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_FLOAT_EXECUTORS_TPP
