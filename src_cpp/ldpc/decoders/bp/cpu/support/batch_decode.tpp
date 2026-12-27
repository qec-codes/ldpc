// batch_decode.tpp
//
// The batch entries of BpDecoder<T>. Each worker decodes with its own clone (a shared graph, private buffers;
// thread_local_clone.tpp), so the loop shares no mutable state. Row i of the output belongs to syndrome i whatever the
// thread assignment. Without OpenMP one clone does everything in turn.
//
// - `run_batch_rows` is the one engine. It addresses a row at a time, so a flat block and a nested container are the
//   same to it, and the nested entries hand over the caller's rows directly: no copy to a flat block, and none kept on
//   the object.
// - An exception must not leave an OpenMP body, which would end the process. A failing shot, such as an allocation
//   refused to a worker, is recorded in detail::BatchShotFailure, and the batch raises the failure of the lowest
//   failing shot whatever the thread count.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_BATCH_DECODE_TPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_BATCH_DECODE_TPP

namespace ldpc {

template <typename T>
template <typename InRows, typename OutRows>
void BpDecoder<T>::run_batch_rows(InRows syndromes,
                                  OutRows out,
                                  std::vector<int>* out_iters,
                                  int num_threads,
                                  bool logical_output,
                                  const syndrome_detail::ZeroSyndromeClassification* classification,
                                  std::vector<uint8_t>* out_converged) {
    const size_t batch_size = syndromes.shots;
    // No output zero here. Every row of every shot is fully overwritten below
    // (`std::copy(dec->begin(), dec->end(), row.begin())` writes bit_count
    // bytes and `compute_logicals_into` writes logical_pcm.check_count, which
    // are the two widths batch_decode_flat() checks the block against), so
    // the only rows a caller can observe unwritten are those of a batch that
    // raised, and their initialisation belongs to whoever allocated them:
    // batch_decode_flat() zeroes the caller's flat block if the call raises,
    // and the nested entries' allocate_nested_rows() zeroes the rows it
    // creates. The claim is gated: see
    // poison_rows_for_overwrite_check().
    detail::poison_rows_for_overwrite_check(out);
    if (out_iters) {
        out_iters->assign(batch_size, 0);
    }
    if (out_converged) {
        out_converged->assign(batch_size, 0U);
    }
    if (batch_size == 0) {
        tls_pool_.deactivate();
        return;
    }

    const int thread_count =
        prepare_tls_decoders(resolve_thread_count(num_threads), batch_size);

    int* it_ptr = out_iters ? out_iters->data() : nullptr;

    // One shot, written once, dealt two ways. The body is a lambda only so
    // that the two `schedule` clauses below share it; it is called
    // from inside the region and nowhere else.
    const auto decode_shot = [&](int i, int tid) {
        // Each worker reuses its own decoder instance so message buffers stay
        // thread-local even when the batch loop runs in parallel. Clones share
        // immutable PCM storage but keep independent decode state.
        BpDecoder& decoder = tls_pool_[static_cast<size_t>(tid)];
        const detail::SyndromeView synd =
            syndromes.row(static_cast<size_t>(i));
        // The zero hint: the call's classification when it has one, else
        // this row's own scan (no per-shot storage on an unclassified call).
        const bool nonzero =
            classification != nullptr
                ? !classification->is_zero(static_cast<size_t>(i))
                : std::any_of(synd.begin(), synd.end(),
                              [](uint8_t byte) { return byte != 0U; });
        const std::vector<uint8_t>* const dec =
            &decoder.decode_prevalidated(synd, nonzero);
        const detail::MutableRowView row = out.row(static_cast<size_t>(i));
        if (logical_output) {
            decoder.compute_logicals_into(*dec, row);
        } else {
            std::copy(dec->begin(), dec->end(), row.begin());
        }
        if (it_ptr) {
            it_ptr[static_cast<size_t>(i)] = decoder.iterations_run;
        }
        if (out_converged) {
            (*out_converged)[static_cast<size_t>(i)] =
                decoder.last_syndrome_satisfied ? 1U : 0U;
        }
    };

    const int shots = static_cast<int>(batch_size);
    // The choice is `batch_detail::deal_shots_dynamically`, and that function
    // carries the mechanism and the reason for the floor.
    // Both branches write the same bytes: shot i is read from row i and
    // written to row i, and `iterations_run` is published at index i as well,
    // so nothing here depends on which worker took which shot. This is a
    // throughput choice and it can never be an accuracy one.
    // Contained at every worker count. A one-worker call runs directly, so it
    // opens no nested OpenMP region; a wider call catches inside the team
    // before rethrowing on this calling thread.
    detail::BatchShotFailure failure;
    const auto contained = [&](int i, int tid) {
        detail::run_contained(failure, i, [&]() { decode_shot(i, tid); });
    };
    batch_detail::run_bp_shots(shots, batch_size, thread_count, contained);
    // The region has joined, so this thread sees whatever a worker captured.
    // Output rows of shots that failed or were skipped hold whatever they held
    // before: the caller receives an exception.
    failure.rethrow_if_failed();
}

template <typename T>
bp_detail::BpNativeAdoptionPolicy<T>
BpDecoder<T>::native_adoption_policy() const noexcept {
    bp_detail::BpNativeAdoptionPolicy<T> policy;
    policy.max_iterations = max_iterations;
    policy.syndrome_check_interval = syndrome_check_interval;
    policy.check_syndrome = check_syndrome;
    policy.min_sum_offset = min_sum_offset;
    policy.min_sum_normalization = min_sum_normalization;
    policy.min_sum_clamp = min_sum_clamp;
    policy.serial_step_checkpoints = serial_step_checkpoints;
    if (schedule == BpSchedule::SerialVerticalBitwise) {
        policy.col_visit = column_visit_.get();
    } else if (schedule == BpSchedule::SerialHorizontalCheckwise) {
        policy.row_order = serial_check_order_identity_
                               ? nullptr : serial_check_order_.data();
    }
    return policy;
}

template <typename T>
bpsimd::EngineArgs<T> BpDecoder<T>::native_batch_args(
    bool logical_output) const {
    bpsimd::EngineArgs<T> args;
    const bp_detail::BpPlan& plan = executor_.plan();
    // The executor resolved the route table once, this decoder's
    // own `backend=` cap included. Handing the answer along is what makes a
    // call a band lookup and what makes the cap reach the kernel.
    args.kernel_plan = &executor_.kernel_plan();
    args.csr_ptr = plan.csr_ptr();
    args.csr_ind = plan.csr_ind();
    args.csc_ptr = plan.csc_ptr();
    args.csc_ind = plan.csc_ind();
    args.edge_rows = horizontal_edge_rows_.get();
    if (plan.is_vertical()) {
        args.col_visit = column_visit_.get();
    }
    if (plan.is_layered()) {
        args.row_order = serial_check_order_identity_
                             ? nullptr : serial_check_order_.data();
    }
    args.check_count = plan.check_count();
    args.bit_count = plan.bit_count();
    args.edge_count = plan.edge_count();
    args.max_row_degree = plan.max_row_degree();
    args.max_col_degree = plan.max_col_degree();
    args.llr_q = channel_llrs.data();
    args.allow_zero_syndrome_shortcut = allows_zero_syndrome_shortcut();
    args.max_iterations = max_iterations;
    args.check_interval = syndrome_check_interval;
    args.offset_q = min_sum_offset;
    args.norm_f = static_cast<double>(min_sum_normalization);
    args.mag_max = std::numeric_limits<T>::max();
    args.min_sum_clamp = min_sum_clamp;
    args.check_syndrome = check_syndrome;
    if (logical_output) {
        const auto* const projection = plan.logical_projection();
        args.logical_output = true;
        args.logical_count = projection->logical_count();
        args.logical_csr_ptr = projection->csr_ptr_storage().data();
        args.logical_csr_ind = projection->csr_ind_storage().data();
    }
    return args;
}

template <typename T>
void BpDecoder<T>::batch_decode_flat(detail::SyndromeRowsView syndromes,
                                     detail::MutableRowsView out,
                                     std::vector<int>* out_iters,
                                     int num_threads,
                                     bool logical_output,
                                     std::vector<uint8_t>* out_converged,
                                     const syndrome_detail::
                                         ZeroSyndromeClassification*
                                             prevalidated_classification,
                                     bool allow_native) {
    if (logical_output && !logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    syndrome_detail::reject_output_overlap(
        syndromes, out, "syndrome and output blocks must not overlap");
    if (prevalidated_classification == nullptr)
        prevalidated_classification = prevalidated_batch_.classification(syndromes);
    const bp_detail::BpNativeAdoptionPolicy<T> adoption_policy =
        native_adoption_policy();
    const bool native_eligible =
        allow_native && executor_.admits_native_adoption(adoption_policy);
    auto& classification = batch_classification_;
    const detail::ScopeExit release_classification(
        [&]() noexcept { classification.release(); });
    const syndrome_detail::ZeroSyndromeClassification* active_classification =
        prevalidated_classification;
    // The walk below runs on the team the call's shots run on
    // (core/detail/team_validation.hpp).
    const syndrome_detail::WalkTeamScope walk_scope(
        syndromes.shots > 1 ? resolve_thread_count(num_threads) : 1);
    if (prevalidated_classification != nullptr) {
        if (!prevalidated_classification->covers(syndromes.shots)) {
            LDPC_THROW(
                "the batch zero-syndrome classification does not cover this call");
        }
    } else if (native_eligible) {
        // The engine reads one flag per shot; the flags live for this call
        // only (released above), so nothing retained scales with the batch.
        const auto prepared = syndrome_detail::prepare_rows(
            syndromes, pcm->check_count, classification, &prevalidated_batch_);
        syndromes = prepared.flat_view();
        active_classification = &classification;
    } else {
        // The row path classifies each row as it decodes it: validation
        // alone here (none for a block the caller knows is binary), with no
        // per-shot storage.
        syndrome_detail::validate_batch_on_team(
            syndromes, pcm->check_count, nullptr,
            prevalidated_batch_.binary(syndromes), syndrome_detail::walk_team());
    }
    const size_t width =
        logical_output ? static_cast<size_t>(logical_pcm.check_count)
                       : static_cast<size_t>(pcm->bit_count);
    if (out.shots != syndromes.shots || out.width != width) {
        LDPC_THROW("flat batch output block does not match the call shape");
    }
    // The flat caller's strong initialisation, at the boundary that owns it:
    // this entry does not allocate the block, so the guarantee that a shot a
    // raising batch never reached reads as zeros is made here. The engine
    // writes every byte of every row and zeroes nothing, so the block is
    // zeroed only if the call raises.
    const detail::ZeroRowsOnUnwind zero_if_raised(out);
    last_flat_batch_exceptional_reruns_ = 0;
    last_flat_batch_used_native_ = false;
    last_flat_batch_per_shot_ = false;
    last_flat_batch_native_vector_bytes_ = 0;
    // A sub-width batch (runtime/call_shape.hpp) is decoded on the row path
    // below, where every shot runs the maintained single-shot route decode()
    // runs and the shots are dealt over the workers. The engine shots are the
    // nonzero ones when the zero-syndrome shortcut retires the rest, and every
    // shot otherwise.
    if (!native_eligible) {
        run_batch_rows(syndromes, out, out_iters, num_threads, logical_output,
                       active_classification, out_converged);
        return;
    }
    if (prepared_per_shot_route(allows_zero_syndrome_shortcut()
                                    ? active_classification->nonzero_count
                                    : syndromes.shots)) {
        last_flat_batch_per_shot_ = true;
        run_batch_rows(syndromes, out, out_iters, num_threads, logical_output,
                       active_classification, out_converged);
        return;
    }

    const size_t batch_size = syndromes.shots;
    if (out_iters) {
        out_iters->assign(batch_size, 0);
    }
    if (out_converged) {
        out_converged->assign(batch_size, 0U);
    }
    if (batch_size == 0) {
        tls_pool_.deactivate();
        return;
    }

    const int requested_threads = resolve_thread_count(num_threads);
    const int target = tls_pool_.target(batch_size, requested_threads);
    const size_t block = bp_detail::native_batch_block_size<T>(
        executor_.plan(), batch_size, target, logical_output,
        per_shot_crossover());
    bpsimd::EngineArgs<T> args = native_batch_args(logical_output);
    const size_t workspace_bytes =
        bp_detail::native_interframe_workspace_bytes<T>(executor_.plan(),
                                                        args);
    const int threads = prepare_native_tls_decoders(
        requested_threads, batch_size, block, workspace_bytes);
    args.kernel_plan = &executor_.batch_plan(
        workspace_bytes, bp_detail::native_batch_workers(batch_size, block, threads));

    args.syndromes = syndromes.data;
    args.syndrome_stride = syndromes.stride;
    args.shot_is_nonzero = active_classification->flags();
    args.out = out.data;
    args.out_stride = out.stride;
    args.iters_out = out_iters ? out_iters->data() : nullptr;
    args.converged_out =
        out_converged ? out_converged->data() : nullptr;
    std::atomic<size_t> reruns{0};
    const auto scratch_at = [&](int tid) -> bp_detail::NativeBatchScratch& {
        return tls_pool_[static_cast<size_t>(tid)].native_batch_scratch_;
    };
    // One shot on worker `tid`'s clone through the maintained single-shot
    // route: the exceptional rerun and the sub-width claim share it.
    const auto decode_maintained_shot = [&](size_t shot, int tid) {
        BpDecoder& decoder = tls_pool_[static_cast<size_t>(tid)];
        const auto& decoded = decoder.decode_prevalidated(
            syndromes.row(shot), !active_classification->is_zero(shot));
        const detail::MutableRowView row = out.row(shot);
        if (logical_output) {
            decoder.compute_logicals_into(decoded, row);
        } else {
            std::copy(decoded.begin(), decoded.end(), row.begin());
        }
        if (out_iters) {
            (*out_iters)[shot] = decoder.iterations_run;
        }
        if (out_converged) {
            (*out_converged)[shot] =
                decoder.last_syndrome_satisfied ? 1U : 0U;
        }
    };
    const auto rerun_exceptional = [&](size_t shot, int tid) {
        decode_maintained_shot(shot, tid);
        reruns.fetch_add(1, std::memory_order_relaxed);
    };
    // A claim of this batch that compacts below the crossover (a block of
    // mostly zero syndromes) takes the same per-shot route; each worker
    // decodes on its own clone.
    const auto run_claim_shot = [&](const bpsimd::EngineArgs<T>&, int shot,
                                    int tid) {
        decode_maintained_shot(static_cast<size_t>(shot), tid);
    };
    const bp_detail::NativePerShotRoute<decltype(run_claim_shot)> per_shot{
        per_shot_crossover(), 0, run_claim_shot};
    std::atomic<std::uint32_t> executed_kernel_mask{0};
    bp_detail::run_native_batch_blocks(
        executor_, args, batch_size, block, threads, &adoption_policy,
        scratch_at, rerun_exceptional, bp_detail::NoNativeBatchInjection{},
        &executed_kernel_mask, per_shot);

    if (out_iters) {
        for (int& iterations : *out_iters) {
            if (iterations < 0) {
                iterations = -iterations;
            }
        }
    }
    last_flat_batch_exceptional_reruns_ =
        reruns.load(std::memory_order_relaxed);
    // Only a claim that entered the engine sets a bit of the executed mask;
    // a batch whose every claim went shot by shot did not use it.
    last_flat_batch_used_native_ =
        active_classification->nonzero_count != 0 && max_iterations > 0 &&
        pcm->edge_count > 0 &&
        executed_kernel_mask.load(std::memory_order_relaxed) != 0U;
    // A batch with live shots and no engine claim ran every one of them on
    // the maintained single-shot route, as a sub-width batch does.
    last_flat_batch_per_shot_ =
        !last_flat_batch_used_native_ &&
        active_classification->nonzero_count != 0 && max_iterations > 0 &&
        pcm->edge_count > 0;
    if (last_flat_batch_used_native_ &&
        (!executor_.plan().is_vertical() ||
         bpsimd::vertical_vector_path_active(args))) {
        // The width of the kernel that actually ran, recorded per block at the
        // engine entry and reduced here. Blocks partition and compact
        // independently: two nonzero shots in separate blocks each dispatch
        // through the batch-one band, so no batch-global count names a kernel
        // every block executed. The runner OR-ed one bit per executed band;
        // the witness reports the widest register any block entered, and only
        // a register some block really entered.
        std::uint32_t mask =
            executed_kernel_mask.load(std::memory_order_relaxed);
        std::size_t widest_bytes = 0;
        for (unsigned bit = 0; mask != 0; ++bit, mask >>= 1U) {
            if ((mask & 1U) != 0U) {
                widest_bytes = std::max(
                    widest_bytes,
                    runtime::simd_kernel_vector_bytes(
                        static_cast<runtime::SimdKernel>(bit)));
            }
        }
        last_flat_batch_native_vector_bytes_ = widest_bytes;
    }
}

// The two nested adapters, on the direct row path. Each keeps its
// signature, error precedence and output allocation, and hands the engine the
// caller's rows directly: a nested row is already contiguous, so there is no
// flat block and no copy. allocate_nested_rows() zeroes every row before the
// engine runs, so a row no worker reached reads as zeros and a row a worker
// completed is its result, written in place.
template <typename T>
void BpDecoder<T>::batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                                        std::vector<std::vector<uint8_t>>& out_logicals,
                                        std::vector<int>* out_iters,
                                        int num_threads) {
    batch_detail::reject_outer_alias(syndromes, out_logicals);
    if (!logical_enabled) {
        LDPC_THROW("logical observables not set");
    }
    validate_syndrome_batch(syndromes);
    run_batch_rows(
        detail::make_nested_syndrome_rows(
            syndromes, static_cast<size_t>(pcm->check_count)),
        detail::allocate_nested_rows(
            out_logicals, syndromes.size(),
            static_cast<size_t>(logical_pcm.check_count)),
        out_iters, num_threads, true, nullptr);
}

template <typename T>
void BpDecoder<T>::batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                                std::vector<std::vector<uint8_t>>& out_decodings,
                                std::vector<int>* out_iters,
                                int num_threads) {
    batch_detail::reject_outer_alias(syndromes, out_decodings);
    validate_syndrome_batch(syndromes);
    run_batch_rows(
        detail::make_nested_syndrome_rows(
            syndromes, static_cast<size_t>(pcm->check_count)),
        detail::allocate_nested_rows(
            out_decodings, syndromes.size(),
            static_cast<size_t>(pcm->bit_count)),
        out_iters, num_threads, false, nullptr);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_BATCH_DECODE_TPP
