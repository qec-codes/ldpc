// serial_ensemble_int8_batch.inc
//
// The batch route of the int8 members: the choice of kernel for a call (int8_call_kernel), the worker team
// (int8_team_for) and the driver that runs one member after another over the shots (batch_decode_int8_member_major).
//
// A fragment of serial_ensemble_int8.tpp, included inside namespace ldpc.

// The call's cross-shot object: the configured kernel, narrowed from the
// 512-bit object to the 256-bit one when the workers of one L3 domain
// (cache_worker_count) cannot hold their width-64 lane state and the graph
// index bytes in the reported L3: horizontally the one shared graph,
// 4 (2E + C + N); vertically the CSR row pointers once, 4 (C + 1), and a
// distinct column-permuted CSR columns, CSC rows, edge ids and column
// pointers, 4 (3E + N + 1), for each member the domain's workers can run at
// once, min(M, workers). A
// worker's lane state is its engine workspace (bp/cpu/simd/
// bp_simd_kernels.inc): horizontally the streams of row_stream_layout;
// vertically the dense layout of bp/cpu/simd/bp_simd_engine.hpp,
// W (E + N + 2C + 2D) of messages, posterior, the two-plane row
// record and the two column temporaries, two masks per row, 2C W/8, a
// decision word per bit, 8N, and the cold seed, 3C. Decided per call because
// the worker count is a call argument; the configured kernel stays the
// route's. The 256-bit engine exists only where the build carries the AVX2
// direct engine (LDPC_BP_SIMD_AVX2, the object run_engine dispatches) and its
// AVX2 objects (serial_ensemble_avx2_objects_compiled()), so an AVX-512-only
// build runs its sole wide object, and only where this CPU and the process cap
// admit that engine (bpsimd::avx2_runtime_available()).
template <typename T>
runtime::SimdKernel SerialScheduleEnsemble<T>::int8_call_kernel(
    [[maybe_unused]] int num_threads,
    [[maybe_unused]] size_t shots) const noexcept {
#if defined(LDPC_BP_SIMD_AVX2) && defined(LDPC_BP_SIMD_AVX512)
    const size_t l3 = ensemble_simd::horizontal_reported_l3_cache_bytes();
    if (int8_cross_shot_kernel_ != runtime::SimdKernel::Avx512_512 ||
        l3 == 0 || !ensemble_simd::serial_ensemble_avx2_objects_compiled() ||
        !bpsimd::avx2_runtime_available()) {
        return int8_cross_shot_kernel_;
    }
    const size_t wide = runtime::simd_kernel_lane_count(
        runtime::SimdKernel::Avx512_512, runtime::KernelPrecision::I8);
    const size_t mask = wide / 8U;
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t edges = pcm_->csr_ind.size();
    const size_t lane =
        int8_vertical_
            ? wide * (edges + bits + 2U * checks + 2U * max_column_degree()) +
                  2U * checks * mask + 8U * bits + 3U * checks
            : wide * (bits + 2U * checks) + 2U * edges * mask +
                  checks * mask + 8U * bits;
    const size_t workers = cache_worker_count(
        static_cast<size_t>(std::max(
            1, std::min(resolve_thread_count(num_threads),
                        static_cast<int>(std::min<size_t>(
                            shots, std::numeric_limits<int>::max()))))),
        shots);
    const size_t graph =
        int8_vertical_
            ? 4U * (checks + 1U) +
                  std::min(workers, members_.size()) * 4U *
                      (3U * edges + bits + 1U)
            : 4U * (2U * edges + checks + bits);
    return workers * lane + graph <= l3
               ? int8_cross_shot_kernel_
               : runtime::SimdKernel::Avx2_256;
#else
    return int8_cross_shot_kernel_;
#endif
}

// The cross-shot route of the int8 store. The direct family's inter-frame
// layered engine puts W shots in the lanes and takes a row order
// (EngineArgs::row_order), so an ensemble member (an axis plus an order) is
// one engine decode of the whole chunk on its order: the member's posterior for
// every shot lands in a member-major int8 block with the engine's own per-shot
// iteration and convergence records, exactly what the per-shot route produces
// one shot at a time. What the per-shot route also does is the same-round K
// admission across members, which the engine, decoding members independently to
// their own convergence, cannot: it is re-applied here per shot before the
// shared finaliser reads the records, so a member proven after the K-th round
// (or never) is recorded as the per-shot loop records it, unconverged at
// the cutoff round. Zero-syndrome shots never enter the engine (the store
// answers them algebraically at iteration zero; the engine would report one
// round) and take the clone's own zero route. Tasks are members x parts of the
// nonzero shot list, each part at least one lane width where the count allows
// and no more parts than two tasks per worker need, so a two-member set still
// fills a sixteen-thread budget and a large cohort keeps whole chunks; each
// task runs on its worker clone's retained inter-frame workspace, so the pool
// holds at most one workspace of the widest call per worker.
namespace ensemble_detail {
// The team of the int8 member-major batch: every region of a call
// opens at the call's one width (`workers`, the SMT rule's count),
// so nothing inside a call shrinks the runtime's pool, and no idle
// sibling spins beside a worker. The items keep their schedules:
// one at a time under `dynamic`, schedule(static)'s blocks
// otherwise. `place(thread)` returns the thread's core pin, held
// while it works. `spread` opens the team with a proc_bind(spread)
// clause (runtime::TeamCorePlacement::spreads).
template <typename Place, typename Body>
void int8_team_for(int items, int workers, bool spread, bool dynamic, Place place, Body body) {
#ifdef _OPENMP
    const auto team_body = [&]() {
        const auto pin = place(omp_get_thread_num());
        if (dynamic) {
#pragma omp for schedule(dynamic)
            for (int item = 0; item < items; ++item) {
                body(item);
            }
        } else {
#pragma omp for schedule(static)
            for (int item = 0; item < items; ++item) {
                body(item);
            }
        }
    };
    if (spread) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers)) proc_bind(spread)
        team_body();
    } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers))
        team_body();
    }
#else
    (void)workers;
    (void)spread;
    (void)dynamic;
    const auto pin = place(0);
    for (int item = 0; item < items; ++item) {
        body(item);
    }
#endif
}
}  // namespace ensemble_detail

template <typename T>
void SerialScheduleEnsemble<T>::batch_decode_int8_member_major(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_converged,
    std::vector<int>* out_selected_members,
    int num_threads,
    bool logical_output,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    bool collect_failures,
    bool publish_failed_logical_output,
    void (*repair_staged)(void*),
    void* repair_context) {
    const size_t batch_size = syndromes.shots;
    const size_t member_count = members_.size();
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const runtime::SimdKernel call_kernel =
        int8_call_kernel(num_threads, batch_size);
    const int width =
        call_kernel == int8_cross_shot_kernel_
            ? std::max(1, int8_cross_shot_width_)
            : static_cast<int>(runtime::simd_kernel_lane_count(
                  call_kernel, runtime::KernelPrecision::I8));
    // The chunk: the member-major block is bounded by the configured chunk
    // budget (the rule the cross-shot spans obey) and never below one lane
    // width, so every engine call has lanes to fill; under the throughput
    // budget it is as large as the call's one memory reading allows
    // (prepare_call_memory()), never below one lane group. chunk_price()
    // prices a shot: the member block and its iteration and convergence
    // records (the SECS re-run's group is reserved off the budget). The
    // worker clones' engine workspaces are per worker, not per shot, and sit
    // outside the price and the chunk block's bound.
    const size_t budget =
        chunk_budget_bytes();
    const size_t c0 = std::max<size_t>(
        static_cast<size_t>(width), budget / std::max<size_t>(chunk_price(), 1));
    admit_chunk_growth(c0, batch_size, collect_failures);
    const ensemble_simd::CallChunkResolution resolved_chunk = resolve_chunk(
        c0, batch_size, static_cast<size_t>(width), 1,
        std::numeric_limits<size_t>::max(), collect_failures);
    const size_t chunk_shots = std::min(batch_size, resolved_chunk.shots);
    // The team the runtime will give, as the float and int16 cross-shot
    // routes resolve theirs: an OMP_NUM_THREADS below the request narrows it,
    // and with it the cohort gate below. A team narrower than the request
    // runs one thread a physical core under active binding
    // (runtime::TeamCorePlacement), as the float stream team does.
    const int requested_threads = resolve_thread_count(num_threads);
    // The teams below open with a proc_bind(spread) clause where the places
    // pair SMT siblings and the call's width fits on distinct cores
    // (`spread_clause`, runtime::TeamCorePlacement::spreads), and with the
    // bind-var elsewhere: spread exactly when one of the two says so.
#ifdef _OPENMP
    const bool spread_bound = omp_get_proc_bind() == omp_proc_bind_spread;
#else
    const bool spread_bound = false;
#endif
    const int thread_count = prepare_tls(std::min(
        ensemble_simd::horizontal_resolve_available_threads(
            requested_threads),
        static_cast<int>(batch_size)));
    const bool spread_clause = runtime::TeamCorePlacement::spreads(thread_count);
    // The clones finalise as the per-shot loop's clones do: counters
    // accumulated, the node lane confined.
    for (auto& worker : active_workers()) {
        worker->counters_.selected_backend = SerialEnsembleBackend::Scalar;
        worker->counters_.selected_vector_width = 1;
        if (options_.collect_statistics) {
            worker->counters_ = {};
        }
        worker->accumulate_counters_ = true;
        worker->node_lane_allowed_ = false;
        if (int8_vertical_) {
            worker->int8_shot_rows_.resize(member_count * bits);
        }
    }
    if (collect_failures) {
        // The stable pair the repair stage consumes: an ascending list of
        // failed shot ids and one compacted [failure][bit] aggregate block.
        // Accumulated across chunks, so it is cleared once here and never
        // inside the loop.
        simd_failure_shots_.clear();
        batch_aggregate_llrs_.clear();
        for (auto& worker : active_workers()) {
            worker->chunk_failed_shots_.clear();
            worker->chunk_failed_aggregate_.clear();
        }
    }
    // Each plane is released before it grows, so an old block is never held
    // beside its replacement: assign() overwrites the whole extent, and the
    // posteriors are read only where this chunk wrote them (below).
    const auto release_to_grow = [](auto& plane, size_t extent) {
        if (extent > plane.capacity()) {
            std::remove_reference_t<decltype(plane)>().swap(plane);
        }
    };
    // The block as one group (the SECS rows and their shot ids at the size a
    // failing chunk takes them), so the block peaks at max(R, D).
    const size_t secs_shots = secs_active() ? std::min(chunk_shots, secs_rerun_group_shots()) : 0;
    const size_t history_members =
        options_.llr_history == LlrHistoryMode::RoundMinimum
            ? std::min<size_t>(member_count, 2U)
            : 0U;
    release_chunk_group_to_grow({
        chunk_plane(int8_batch_iters_, member_count * chunk_shots),
        chunk_plane(int8_batch_converged_, member_count * chunk_shots),
        chunk_plane(int8_batch_posteriors_, member_count * chunk_shots * bits),
        chunk_plane(int8_secs_posteriors_, member_count * secs_shots * bits),
        chunk_plane(int8_batch_history_, history_members * chunk_shots * bits),
        chunk_plane(int8_batch_history_written_, history_members * chunk_shots),
        chunk_plane(int8_batch_ids_, chunk_shots),
        chunk_plane(int8_secs_ids_, secs_shots)});
    chunk_block_shots_ = std::max(chunk_block_shots_, chunk_shots);
    // The shot-id lists hold at most one chunk; reserved to it, they never
    // grow inside the loop.
    release_to_grow(int8_batch_ids_, chunk_shots);
    int8_batch_ids_.reserve(chunk_shots);
    release_to_grow(int8_secs_ids_, secs_shots);
    int8_secs_ids_.reserve(secs_shots);
    release_to_grow(int8_batch_iters_, member_count * chunk_shots);
    release_to_grow(int8_batch_converged_, member_count * chunk_shots);
    int8_batch_iters_.assign(member_count * chunk_shots, 0);
    int8_batch_converged_.assign(member_count * chunk_shots, 0);
    // Never filled, on growth or per call (a default-initialising allocator):
    // every row a shot's finalisation reads is written by the engine in the
    // same chunk (each id goes to every member task, and every admitted shot
    // runs at least one round and stores its posterior on retirement), and a
    // zero shot's rows are never read.
    // Grown to exactly this chunk.
    release_to_grow(int8_batch_posteriors_, member_count * chunk_shots * bits);
    int8_batch_posteriors_.reserve(member_count * chunk_shots * bits);
    int8_batch_posteriors_.resize(member_count * chunk_shots * bits);
    // The round-minimum history on the member tasks: members 0 and 1 run the
    // engine with a plane block beside their posterior rows (EngineArgs::
    // history_out, in the engine's numbering), and a failed shot's finaliser
    // hands the plane where it would hand the member's row.
    release_to_grow(int8_batch_history_, history_members * chunk_shots * bits);
    int8_batch_history_.resize(history_members * chunk_shots * bits);
    int8_batch_history_written_.assign(history_members * chunk_shots, 0U);
    const int max_iterations = options_.bp.max_iterations;
    const int correction_limit = options_.correction_limit;
    // The asynchronous member cohort at this store: the member tasks below
    // already run every member concurrently; under the cohort they also
    // share one live per-shot cutoff (the K-th convergence, published as it
    // happens), so a member stops at the round the finaliser would demote it
    // past and does not run to its own budget. Candidate set and bytes are
    // the sequential route's (the finaliser's cutoff is the same order statistic);
    // per-member iterations of non-candidates are carve-out telemetry. Taken
    // with more than one member and more than one worker, like the cross-shot
    // cohort; a one-worker call is that route itself. The SECS row keeps
    // it: its terms come from the re-run below, and the failed shots it re-runs
    // are the same, because a cutoff is published only once K members converge.
    const bool live_cutoff =
        options_.execution_policy ==
            SerialEnsembleExecutionPolicy::AsyncMemberCohort &&
        member_count > 1 && thread_count > 1;
    // `member_cutoff='arrival'` on the cohort: a convergence takes the shot's
    // next ticket instead (AsyncCohortCutoffTable::arrive), the K-th drops the
    // shot's budget word to 0, and the finalisation below admits the ticket
    // holders. One context per member names the table and the member.
    const bool arrival = live_cutoff && options_.arrival_cutoff;
    // At K = M the K-th smallest round is published by the shot's last
    // convergence, when no task still decodes the shot, so the complete-round
    // budget word can stop nobody: the engine runs each member to its own
    // convergence or the budget without reading or publishing it.
    const bool all_members =
        correction_limit == static_cast<int>(member_count);
    std::vector<ensemble_simd::AsyncCohortCutoffTable::Arrival> arrivals(
        arrival ? member_count : 0);
    for (size_t member = 0; member < arrivals.size(); ++member) {
        arrivals[member] = {&int8_cohort_cutoff_, static_cast<int>(member)};
    }
    uint64_t adopted = 0;
    // The partition witness this route owes, accumulated where the partition
    // is actually decided; published after the join.
    uint64_t executed_chunks = 0;
    int effective_workers_max = 0;
    int effective_workers_min = std::numeric_limits<int>::max();
    // The work witness, gathered the way the float cross-shot route gathers
    // its own. Three of the numbers come back from the engine, which is where
    // rounds and lanes exist at all; the fourth is arithmetic on the chunk the
    // driver already has, exactly as the float span stream derives it, so it
    // costs no kernel anything.
    bpsimd::EngineTileMetrics chunk_metrics;
    uint64_t dense_tiles = 0;
    std::vector<uint64_t> executed_chunk_shots;
    detail::BatchShotFailure failure;
    // The member's engine arguments (graph, numbering, numerics) and the ISA
    // dispatch, shared by the member-major pass and the SECS re-run below.
    const auto member_args = [&](size_t member) {
        // One member, two numberings, one engine call. A
        // horizontal member keeps the canonical graph and
        // carries its schedule as data: `row_order` moves the
        // visit order and nothing else. A vertical member's
        // order is a bit permutation, which is not a visit order
        // at all: the direct vertical lane's row-local edge ids
        // are the ids of the permuted problem, so a permuted
        // walk over the canonical graph would tie-break
        // differently and would not be that lane. The store
        // already owns the permuted problem (the member graph
        // it built for the per-shot route is `pcm[:, order]`,
        // CSR, CSC and prior), so the vertical arm runs the
        // engine on that, in the member's own numbering, and the
        // posterior comes back in slot order for the per-shot
        // loop to read through the inverse permutation exactly
        // where the per-shot route reads it.
        bpsimd::EngineArgs<std::int8_t> a;
        if (int8_vertical_) {
            a = int8_member_graphs_[member].view;
        } else {
            a.csr_ptr = pcm_->csr_ptr.data();
            a.csr_ind = pcm_->csr_ind.data();
            a.csc_ptr = pcm_->csc_ptr.data();
            a.csc_ind = pcm_->csc_ind.data();
            a.check_count = pcm_->check_count;
            a.bit_count = pcm_->bit_count;
            a.edge_count =
                static_cast<int>(pcm_->csr_ind.size());
            a.row_order = members_[member].order.data();
            a.llr_q = channel_llrs_i8_.data();
            a.offset_q = int8_offset_q_;
            a.norm_q15 = int8_norm_q15_;
            a.norm_f = int8_norm_f_;
            a.mag_max = int8_mag_max_;
            a.frac_bits = int8_frac_bits_;
            a.sticky_posterior = options_.sticky_posterior;
        }
        a.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
        return a;
    };
    // The task's engine workspace: the one retained by the pool slot its
    // thread indexes, reset by the engine on every call. Tasks are dynamic,
    // so a worker may run none; every active slot is therefore sized to the
    // engine's own request at this call's width before the first member
    // region of a call that runs the engine (`size_workspaces`), and a later
    // call at the same or a narrower width allocates none. The pool holds at
    // most one such workspace per retained slot, inside the pool rule's
    // (pool_size + 1) x per-clone ceiling; inert slots are never touched.
    const auto worker_workspace = [&]() {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        return &tls_pool_[static_cast<size_t>(thread)].int8_engine_workspace_;
    };
    const auto worker_history_lanes = [&]() -> std::vector<std::int8_t>& {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        return tls_pool_[static_cast<size_t>(thread)].int8_history_lanes_;
    };
    size_t workspace_bytes = 0;
    for (size_t member = 0; member < member_count; ++member) {
        const bpsimd::EngineArgs<std::int8_t> a = member_args(member);
        workspace_bytes = std::max(
            workspace_bytes,
            int8_vertical_
                ? bpsimd::vertical_interframe_workspace_bytes<std::int8_t>(
                      a.check_count, a.bit_count, a.edge_count,
                      bpsimd::resolved_max_col_degree(a),
                      static_cast<size_t>(width))
                : bpsimd::row_stream_layout<std::int8_t>(
                      a.check_count, a.bit_count, a.edge_count,
                      bpsimd::resolved_max_row_degree(a), false,
                      static_cast<size_t>(width)));
    }
    const auto size_workspaces = [&]() {
        for (auto& worker : active_workers()) {
            worker->int8_engine_workspace_.ensure(workspace_bytes);
            // The engine's plane tile: bit_count codes per lane of the
            // widest object this process runs; and the finalising clone's
            // float planes, which a finaliser clone does not otherwise keep.
            if (history_members != 0U) {
                worker->int8_history_lanes_.resize(
                    bits * std::max<size_t>(bpsimd::active_vector_bytes(), 1U));
                if (!worker->first_two_history()) {
                    worker->size_first_two_history();
                }
            }
        }
    };
    const auto run_engine = [&]([[maybe_unused]] const bpsimd::EngineArgs<std::int8_t>& a) {
        switch (call_kernel) {
#if defined(LDPC_BP_SIMD_AVX512)
            case runtime::SimdKernel::Avx512_512:
                if (int8_vertical_) {
                    bpsimd::serial_vertical_minsum_avx512(a);
                } else {
                    bpsimd::layered_minsum_avx512(a);
                }
                break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
            case runtime::SimdKernel::Avx512Vl_256:
            case runtime::SimdKernel::Avx2_256:
                if (int8_vertical_) {
                    // The 256-bit vertical entry; AVX-512VL
                    // reaches the same object at the same width.
                    bpsimd::serial_vertical_minsum_avx2(a);
                } else {
                    bpsimd::layered_minsum_avx2(a);
                }
                break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
            case runtime::SimdKernel::Neon_128:
                if (int8_vertical_) {
                    bpsimd::serial_vertical_minsum_neon(a);
                } else {
                    bpsimd::layered_minsum_neon(a);
                }
                break;
#endif
            default:
                // Unreachable: int8_batch_route() admits only the
                // kernels select_int8_member_backend() kept, and
                // int8_call_kernel() narrows only to a compiled one.
                LDPC_THROW(
                    "the int8 store's cross-shot route selected a "
                    "kernel this build does not carry");
        }
    };
    for (size_t begin = 0; begin < batch_size; begin += chunk_shots) {
        const size_t end = std::min(batch_size, begin + chunk_shots);
        const size_t chunk = end - begin;
        int8_batch_ids_.clear();
        for (size_t shot = begin; shot < end; ++shot) {
            if (!allow_zero_syndrome_shortcut_ || shot_class_.shot_is_nonzero[shot] != 0) {
                int8_batch_ids_.push_back(static_cast<int>(shot - begin));
            }
        }
        const int nonzero = static_cast<int>(int8_batch_ids_.size());
        adopted += static_cast<uint64_t>(nonzero);
        std::fill(int8_batch_history_written_.begin(),
                  int8_batch_history_written_.end(), std::uint8_t{0});
        if (nonzero > 0) {
            // Members are tasks before shots are: a part is split off only
            // while the team needs the tasks (two per worker), because every
            // split shortens the lanes' refill pool.
            const int team_parts = std::max(
                1, (2 * thread_count + static_cast<int>(member_count) - 1) /
                       static_cast<int>(member_count));
            const int parts = std::max(
                1, std::min({thread_count, nonzero / width, team_parts}));
            const int part_len = (nonzero + parts - 1) / parts;
            const int tasks = static_cast<int>(member_count) * parts;
            // What this chunk actually partitioned by: the team is
            // thread_count wide and there are `tasks` pieces of work, so the
            // narrower of the two is the number of workers that ran.
            const int chunk_workers = std::min(thread_count, tasks);
            ++executed_chunks;
            effective_workers_max =
                std::max(effective_workers_max, chunk_workers);
            effective_workers_min =
                std::min(effective_workers_min, chunk_workers);
            if (options_.collect_statistics) {
                // The invariant the counter block documents: one entry per
                // executed chunk, in order, so the vector's size is
                // `executed_chunks`. The number recorded is the chunk's
                // non-zero shot count, which is what this route executed:
                // its zero shots never reach an engine.
                executed_chunk_shots.push_back(
                    static_cast<uint64_t>(nonzero));
                // One tile per full set of lanes, per member: the engine
                // streams each member's chunk through the same lanes, so the
                // member count multiplies the tiles the shots alone would
                // make.
                dense_tiles +=
                    static_cast<uint64_t>(member_count) *
                    ((static_cast<uint64_t>(nonzero) +
                      static_cast<uint64_t>(width) - 1U) /
                     static_cast<uint64_t>(width));
            }
            // One slot per task, so no two workers write one counter and no
            // reduction clause is needed; summed after the join.
            std::vector<bpsimd::EngineTileMetrics> task_metrics(
                options_.collect_statistics ? static_cast<size_t>(tasks) : 0);
            if (live_cutoff) {
                int8_cohort_cutoff_.begin_chunk(chunk, correction_limit,
                                                arrival);
            }
            size_workspaces();
            std::vector<std::exception_ptr> task_errors(
                static_cast<size_t>(tasks));
            {
                // Scoped to the team, so the SECS re-run's team below places its own.
                const runtime::TeamCorePlacement cores(thread_count, requested_threads,
                                                       spread_clause || spread_bound);
                const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : thread_count,
                                                       spread_clause);
                ensemble_detail::int8_team_for(
                    tasks, thread_count, spread_clause, true,
                    [&](int thread) { return runtime::TeamCorePlacement::Pin(cores, thread); },
                    [&](int task) {
                        try {
                            const size_t member = static_cast<size_t>(task / parts);
                            const int first = (task % parts) * part_len;
                            const int count = std::min(part_len, nonzero - first);
                            if (count <= 0) {
                                return;
                            }
                            bpsimd::EngineArgs<std::int8_t> a = member_args(member);
                            a.max_iterations = max_iterations;
                            a.check_interval = 1;
                            if (arrival) {
                                a.shot_cutoff = int8_cohort_cutoff_.words();
                                a.publish_convergence =
                                    &ensemble_simd::AsyncCohortCutoffTable::arrive;
                                a.cutoff_context = &arrivals[member];
                            } else if (live_cutoff && !all_members) {
                                a.shot_cutoff = int8_cohort_cutoff_.words();
                                a.publish_convergence =
                                    &ensemble_simd::AsyncCohortCutoffTable::publish;
                                a.cutoff_context = &int8_cohort_cutoff_;
                            }
                            a.interframe_workspace = worker_workspace();
                            a.syndromes = syndromes.data + begin * syndromes.stride;
                            a.syndrome_stride = syndromes.stride;
                            a.syndromes_packed = false;
                            a.shot_ids = int8_batch_ids_.data() + first;
                            a.shot_count = count;
                            // The member posteriors are what cross the boundary;
                            // no hard row is published.
                            a.publish_hard = false;
                            a.iters_out = int8_batch_iters_.data() + member * chunk_shots;
                            a.converged_out =
                                int8_batch_converged_.data() + member * chunk_shots;
                            a.posteriors_out = int8_batch_posteriors_.data() +
                                               member * chunk_shots * bits;
                            a.posterior_stride = bits;
                            if (member < history_members) {
                                auto& lanes = worker_history_lanes();
                                a.history_out = int8_batch_history_.data() +
                                                member * chunk_shots * bits;
                                a.history_written =
                                    int8_batch_history_written_.data() +
                                    member * chunk_shots;
                                a.history_lanes = lanes.data();
                                a.history_lanes_capacity = lanes.size();
                            }
                            // Null on every timed call: the vector is empty unless the
                            // caller asked for statistics.
                            if (!task_metrics.empty()) {
                                a.tile_metrics =
                                    &task_metrics[static_cast<size_t>(task)];
                            }
                            run_engine(a);
                        } catch (...) {
                            task_errors[static_cast<size_t>(task)] =
                                std::current_exception();
                        }
                    });
            }
            for (const auto& error : task_errors) {
                if (error) {
                    std::rethrow_exception(error);
                }
            }
            for (const auto& metrics : task_metrics) {
                chunk_metrics.tile_iterations += metrics.tile_iterations;
                chunk_metrics.active_lane_iterations +=
                    metrics.active_lane_iterations;
                chunk_metrics.refill_events += metrics.refill_events;
            }
        }
        // Per shot, on the clones, exactly as the per-shot loop hands out its
        // rows: the zero route for zero shots, the external records for
        // the rest. Under SECS a failed shot's row is left to the grouped
        // re-run after the merge below (secs_deferred_).
        for (auto& worker : active_workers()) {
            worker->secs_deferred_ = secs_active();
        }
        const detail::ScopeExit undefer([this]() noexcept {
            for (auto& worker : active_workers()) {
                worker->secs_deferred_ = false;
            }
        });
        const runtime::TeamCorePlacement cores(thread_count, requested_threads,
                                               spread_clause || spread_bound);
        const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : thread_count,
                                               spread_clause);
        ensemble_detail::int8_team_for(
            static_cast<int>(chunk), thread_count, spread_clause, false,
            [&](int thread) { return runtime::TeamCorePlacement::Pin(cores, thread); },
            [&](int local) {
                const int shot = static_cast<int>(begin) + local;
                detail::run_contained(failure, shot, [&]() {
                    int thread = 0;
#ifdef _OPENMP
                    thread = omp_get_thread_num();
#endif
                    auto& worker = tls_pool_[static_cast<size_t>(thread)];
                    const ensemble_detail::ShotSyndromeState state =
                        shot_state(shot_class_, static_cast<size_t>(shot));
                    const detail::SyndromeView syndrome =
                        syndromes.row(static_cast<size_t>(shot));
                    if (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero) {
                        const auto& row =
                            logical_output
                                ? worker.decode_logical_prevalidated(syndrome,
                                                                     state)
                                : worker.decode_prevalidated(
                                      syndrome,
                                      ensemble_detail::
                                          PhysicalOutputMaterialisation::All,
                                      state);
                        std::copy(row.begin(), row.end(),
                                  out.row(static_cast<size_t>(shot)).begin());
                    } else {
                        // One slot per admitted member (the CPU cap).
                        constexpr size_t kSlots =
                            ensemble_detail::MemberMask128::kCapacity;
                        std::array<int, kSlots> iterations{};
                        std::array<uint8_t, kSlots> converged{};
                        // A horizontal member's row is read in place in the
                        // member-major block; a vertical one is gathered back to
                        // canonical bit order first.
                        const std::int8_t* rows =
                            int8_batch_posteriors_.data() +
                            static_cast<size_t>(local) * bits;
                        size_t member_stride = chunk_shots * bits;
                        if (int8_vertical_) {
                            rows = worker.int8_shot_rows_.data();
                            member_stride = bits;
                        }
                        int proven = 0;
                        for (size_t member = 0; member < member_count; ++member) {
                            const size_t record = member * chunk_shots +
                                                  static_cast<size_t>(local);
                            iterations[member] =
                                std::abs(int8_batch_iters_[record]);
                            converged[member] = int8_batch_converged_[record];
                            proven += converged[member] != 0 ? 1 : 0;
                            if (int8_vertical_) {
                                // The member-posterior boundary, read through
                                // the inverse permutation: slot i of a vertical
                                // member's view is original bit order[i]. The
                                // same indexed copy the per-shot route makes.
                                const std::vector<int>& order =
                                    members_[member].order;
                                const std::int8_t* slots =
                                    int8_batch_posteriors_.data() + record * bits;
                                std::int8_t* row =
                                    worker.int8_shot_rows_.data() + member * bits;
                                for (size_t slot = 0; slot < bits; ++slot) {
                                    row[static_cast<size_t>(order[slot])] =
                                        slots[slot];
                                }
                            }
                        }
                        // A failed shot's planes, beside its rows: members 0
                        // and 1's codes, dequantised into the finalising
                        // clone's float planes, which failure_posterior_data()
                        // hands over; every member row, and the hard row the
                        // finaliser publishes from them, stays the engine's.
                        uint64_t history_saturated = 0;
                        if (history_members != 0U) {
                            worker.reset_first_two_history();
                        }
                        if (proven == 0 && history_members != 0U) {
                            const T step = static_cast<T>(
                                ensemble_simd::fixed_point_step(int8_frac_bits_));
                            for (size_t member = 0; member < history_members;
                                 ++member) {
                                const size_t record = member * chunk_shots +
                                                      static_cast<size_t>(local);
                                if (int8_batch_history_written_[record] == 0U) {
                                    continue;
                                }
                                const std::int8_t* const plane =
                                    int8_batch_history_.data() + record * bits;
                                T* const row =
                                    worker.history_rows_.data() + member * bits;
                                const std::vector<int>& order =
                                    members_[member].order;
                                for (size_t slot = 0; slot < bits; ++slot) {
                                    const size_t bit = int8_vertical_
                                        ? static_cast<size_t>(order[slot]) : slot;
                                    row[bit] = static_cast<T>(plane[slot]) * step;
                                }
                                worker.history_[member].completed_rounds =
                                    iterations[member];
                                if (options_.collect_statistics) {
                                    // The owner's ceiling: a finalising
                                    // clone does not prepare the store.
                                    history_saturated += int8_saturated_codes(plane);
                                }
                            }
                        }
                        // The same-round K admission the per-shot route applies:
                        // the cutoff is the K-th smallest proven round; a member
                        // proven after it, or never, is what the per-shot loop
                        // records at the cutoff (unconverged, that many rounds).
                        //
                        // That member's posterior row stays the later round's:
                        // the per-shot loop stopped every member at the cutoff
                        // round, while this route ran each member to its own
                        // convergence. Nothing published reads it, because the
                        // finaliser selects among converged members.
                        // The rounds the clamp below is about to erase. This
                        // route ran every member to its own convergence and then
                        // rewrites `iterations` down to the cutoff, so by the
                        // time the finaliser sums the shot's waste there is none
                        // left to find and `post_cutoff_member_rounds` reads zero
                        // on a route whose whole purpose is to run past the
                        // cutoff. The engine's true count is only in scope here,
                        // so the difference is taken here and added to the two
                        // sums the finaliser also writes.
                        uint64_t erased_rounds = 0;
                        if (arrival) {
                            // The arrival rule's admission: the ticket
                            // holders. The cutoff the finaliser takes
                            // over the admitted rounds admits all of them.
                            const ensemble_detail::MemberMask128 admitted =
                                int8_cohort_cutoff_.admitted(
                                    static_cast<size_t>(local));
                            for (size_t member = 0; member < member_count;
                                 ++member) {
                                if (converged[member] != 0 &&
                                    !admitted.test(member)) {
                                    converged[member] = 0;
                                }
                            }
                        } else if (proven >= correction_limit) {
                            std::array<int, kSlots> rounds{};
                            int count = 0;
                            for (size_t member = 0; member < member_count;
                                 ++member) {
                                if (converged[member] != 0) {
                                    rounds[static_cast<size_t>(count++)] =
                                        iterations[member];
                                }
                            }
                            std::nth_element(
                                rounds.begin(),
                                rounds.begin() + (correction_limit - 1),
                                rounds.begin() + count);
                            const int cutoff =
                                rounds[static_cast<size_t>(correction_limit - 1)];
                            for (size_t member = 0; member < member_count;
                                 ++member) {
                                if (converged[member] == 0 ||
                                    iterations[member] > cutoff) {
                                    if (iterations[member] > cutoff) {
                                        erased_rounds += static_cast<uint64_t>(
                                            iterations[member] - cutoff);
                                    }
                                    converged[member] = 0;
                                    iterations[member] = cutoff;
                                }
                            }
                        }
                        worker.finalise_int8_external_shot(
                            syndrome, rows, member_stride, iterations.data(),
                            converged.data(),
                            state, logical_output, output_policy,
                            publish_failed_logical_output);
                        // The planes' census, after the finaliser opened the
                        // shot's record (as the erased rounds below are).
                        worker.counters_.saturated_history_codes += history_saturated;
                        if (options_.collect_statistics && erased_rounds != 0) {
                            // Added to both sums, because the finaliser counted
                            // the clamped totals: the rounds really executed are
                            // its total plus these, and every one of these fell
                            // strictly past the cutoff by construction.
                            worker.counters_.total_member_rounds += erased_rounds;
                            worker.counters_.post_cutoff_member_rounds +=
                                erased_rounds;
                        }
                        if (collect_failures && !worker.last_converged()) {
                            // A shot no member proved: its soft aggregate is what
                            // the repair solve reads, so it is staged on this
                            // clone in this clone's own ascending order and
                            // merged once the region closes. The repair stage
                            // publishes its output row.
                            worker.chunk_failed_shots_.push_back(
                                static_cast<size_t>(shot));
                            const auto& aggregate = worker.last_aggregate_llrs();
                            const auto further = worker.last_further_rows_llrs();
                            worker.chunk_failed_aggregate_.insert(
                                worker.chunk_failed_aggregate_.end(),
                                aggregate.begin(), aggregate.end());
                            worker.chunk_failed_aggregate_.insert(
                                worker.chunk_failed_aggregate_.end(),
                                further.begin(), further.end());
                        } else {
                            const auto& row = logical_output
                                                  ? worker.logical_output_
                                                  : worker.output_;
                            std::copy(row.begin(), row.end(),
                                      out.row(static_cast<size_t>(shot)).begin());
                        }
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
            });
        if (collect_failures) {
            // One ascending list. Each clone's
            // own list is ascending, but the threads interleave, and the
            // repair stage's contract is an ascending shot order paired with
            // its aggregate block position for position.
            struct FailureEntry {
                size_t shot;
                size_t worker;
                size_t index;
            };
            std::vector<FailureEntry> entries;
            const auto workers = active_workers();
            for (size_t w = 0; w < workers.size(); ++w) {
                const auto& list = workers[w]->chunk_failed_shots_;
                for (size_t index = 0; index < list.size(); ++index) {
                    entries.push_back({list[index], w, index});
                }
            }
            std::sort(entries.begin(), entries.end(),
                      [](const FailureEntry& left, const FailureEntry& right) {
                          return left.shot < right.shot;
                      });
            // After a finalisation error only the failures below its shot are
            // staged; they are repaired before the error is raised, so the
            // call raises the lowest failing shot's error in either stage.
            const bool stage_one_failed = failure.failed();
            // The SECS re-run (serial_schedule_ensemble.hpp states why it is
            // exact): the engine keeps final posteriors only, so the staged
            // failed shots run every member again for secs_round() rounds
            // through the same engine, in groups of secs_rerun_group_shots(),
            // on a compact block of their syndromes; each shot's SECS row is
            // written into its record from the group's codes.
            if (secs_active()) {
                size_t staged = entries.size();
                if (stage_one_failed) {
                    staged = static_cast<size_t>(std::lower_bound(
                        entries.begin(), entries.end(), static_cast<size_t>(failure.index()),
                        [](const FailureEntry& entry, size_t shot) { return entry.shot < shot; }) -
                        entries.begin());
                }
                const size_t checks = static_cast<size_t>(pcm_->check_count);
                const size_t group = secs_rerun_group_shots();
                const size_t width = handoff_width();
                const size_t offset = width > bits ? bits : 0U;
                const int members = static_cast<int>(member_count);
                // One sums row a worker: the rows are written by the team.
                secs_rerun_sums_.resize(static_cast<size_t>(thread_count) * bits);
                for (size_t first = 0; first < staged; first += group) {
                    const size_t count = std::min(group, staged - first);
                    secs_rerun_syndromes_.resize(count * checks);
                    for (size_t index = 0; index < count; ++index) {
                        const auto row = syndromes.row(entries[first + index].shot);
                        std::copy(row.begin(), row.end(),
                                  secs_rerun_syndromes_.begin() +
                                      static_cast<std::ptrdiff_t>(index * checks));
                    }
                    int8_secs_ids_.resize(count);
                    std::iota(int8_secs_ids_.begin(), int8_secs_ids_.end(), 0);
                    // Held at the group the chunk plan priced (secs_shots),
                    // so the plan's demand never exceeds what is held and the
                    // chunk block is kept from call to call.
                    release_to_grow(int8_secs_posteriors_, member_count * secs_shots * bits);
                    int8_secs_posteriors_.reserve(member_count * secs_shots * bits);
                    int8_secs_posteriors_.resize(member_count * count * bits);
                    secs_rerun_errors_.assign(member_count, nullptr);
                    {
                        const runtime::TeamCorePlacement rerun_cores(thread_count, requested_threads,
                                                                     spread_clause || spread_bound);
                        const runtime::LeaderPlaceGuard rerun_leader(
                            rerun_cores.active() ? 1 : thread_count, spread_clause);
                        ensemble_detail::int8_team_for(
                            members, thread_count, spread_clause, true,
                            [&](int thread) {
                                return runtime::TeamCorePlacement::Pin(rerun_cores, thread);
                            },
                            [&](int task) {
                                try {
                                    bpsimd::EngineArgs<std::int8_t> a =
                                        member_args(static_cast<size_t>(task));
                                    a.max_iterations = secs_round();
                                    a.check_interval = 1;
                                    a.interframe_workspace = worker_workspace();
                                    a.syndromes = secs_rerun_syndromes_.data();
                                    a.syndrome_stride = checks;
                                    a.shot_ids = int8_secs_ids_.data();
                                    a.shot_count = static_cast<int>(count);
                                    a.publish_hard = false;
                                    a.posteriors_out = int8_secs_posteriors_.data() +
                                                       static_cast<size_t>(task) * count * bits;
                                    a.posterior_stride = bits;
                                    run_engine(a);
                                } catch (...) {
                                    secs_rerun_errors_[static_cast<size_t>(task)] = std::current_exception();
                                }
                            });
                    }
                    for (const auto& error : secs_rerun_errors_) {
                        if (error) {
                            std::rethrow_exception(error);
                        }
                    }
                    const runtime::TeamCorePlacement row_cores(thread_count, requested_threads,
                                                               spread_clause || spread_bound);
                    const runtime::LeaderPlaceGuard row_leader(row_cores.active() ? 1 : thread_count,
                                                               spread_clause);
                    ensemble_detail::int8_team_for(
                        static_cast<int>(count), thread_count, spread_clause, false,
                        [&](int thread) { return runtime::TeamCorePlacement::Pin(row_cores, thread); },
                        [&](int item) {
                        const size_t index = static_cast<size_t>(item);
                        int worker = 0;
#ifdef _OPENMP
                        worker = omp_get_thread_num();
#endif
                        std::int32_t* const sums = secs_rerun_sums_.data() + static_cast<size_t>(worker) * bits;
                        std::fill(sums, sums + bits, 0);
                        for (size_t member = 0; member < member_count; ++member) {
                            const std::int8_t* const slots = int8_secs_posteriors_.data() +
                                                             (member * count + index) * bits;
                            const std::vector<int>& order = members_[member].order;
                            for (size_t slot = 0; slot < bits; ++slot) {
                                const size_t bit =
                                    int8_vertical_ ? static_cast<size_t>(order[slot]) : slot;
                                sums[bit] += ensemble_detail::secs_lane_deficit(
                                    std::int32_t{slots[slot]}, channel_llrs_i8_[bit], int8_frac_bits_);
                            }
                        }
                        const FailureEntry& entry = entries[first + index];
                        T* const row = workers[entry.worker]->chunk_failed_aggregate_.data() +
                                       entry.index * width + offset;
                        for (size_t bit = 0; bit < bits; ++bit) {
                            row[bit] = ensemble_detail::secs_value(channel_llrs_[bit], sums[bit], members);
                        }
                        });
                }
            }
            for (const FailureEntry& entry : entries) {
                if (stage_one_failed &&
                    static_cast<std::int64_t>(entry.shot) >= failure.index()) {
                    break;
                }
                simd_failure_shots_.push_back(entry.shot);
                const auto& block =
                    workers[entry.worker]->chunk_failed_aggregate_;
                const size_t width = handoff_width();
                const auto first_value = block.begin() +
                    static_cast<std::ptrdiff_t>(entry.index * width);
                batch_aggregate_llrs_.insert(
                    batch_aggregate_llrs_.end(), first_value,
                    first_value + static_cast<std::ptrdiff_t>(width));
            }
            for (auto& worker : workers) {
                worker->chunk_failed_shots_.clear();
                worker->chunk_failed_aggregate_.clear();
            }
            // At the staging bound, or before a stage-one error is raised, the
            // pair is repaired and cleared, as on the cross-shot driver.
            if (stage_one_failed ||
                (batch_aggregate_llrs_.size() >=
                     resolved_chunk.flush_bytes / sizeof(T) &&
                 !batch_aggregate_llrs_.empty())) {
                try {
                    if (repair_staged != nullptr) {
                        repair_staged(repair_context);
                    }
                    failure.rethrow_if_failed();
                } catch (...) {
                    for (auto& worker : active_workers()) {
                        worker->accumulate_counters_ = false;
                    }
                    throw;
                }
                simd_failure_shots_.clear();
                batch_aggregate_llrs_.clear();
            }
        }
    }
    for (auto& worker : active_workers()) {
        worker->accumulate_counters_ = false;
    }
    failure.rethrow_if_failed();
    counters_ = {};
    publish_classification_scans();
    publish_cross_shot_within_shot_declines();
    // The route witness: the direct family's inter-frame int8 engine at its
    // lane count, member-major (provenance, published outside the
    // statistics gate like every other route's).
    counters_.selected_backend =
        call_kernel == runtime::SimdKernel::Avx512_512
            ? SerialEnsembleBackend::Avx512
        : call_kernel == runtime::SimdKernel::Neon_128
            ? SerialEnsembleBackend::Neon
            : SerialEnsembleBackend::Avx2;
    counters_.selected_vector_width = width;
    if (live_cutoff) {
        counters_.selected_execution_policy =
            SerialEnsembleExecutionPolicy::AsyncMemberCohort;
        // The member tasks ran a shot's members at once, at most one a member.
        const int members = static_cast<int>(members_.size());
        counters_.path_capacity = make_path_capacity(
            members, members, std::clamp(effective_workers_max, 1, members));
    }
    // The partition this call ran, ungated provenance.
    counters_.executed_chunks = executed_chunks;
    if (options_.collect_statistics) {
        // The partition record, written here because this is the one
        // cross-shot route whose backend returns no HorizontalBatchReport to
        // carry it (the int8 lane's return is the member posteriors). Without
        // these the route publishes zeros under statistics, which is the
        // value the counters' own contract reserves for a single-worker route,
        // so a reader cannot tell this route from that one. The numbers are
        // the loop's own: the workers each executed chunk partitioned by after
        // the same min-chain the other routes report.
        counters_.effective_workers = effective_workers_max;
        counters_.effective_workers_min =
            executed_chunks == 0 ? 0 : effective_workers_min;
        counters_.adopted_shots += adopted;
        // The work record, from the same two places the float route takes it:
        // the engine, for what only the engine can count, and the driver, for
        // what the chunk shape already says. `merge_worker_counters` below
        // does not reduce `refill_events` (zero on the scalar worker
        // routes it merges), so this route
        // adds its own, and the three engine numbers cannot arrive twice.
        counters_.tile_iterations += chunk_metrics.tile_iterations;
        counters_.active_lane_iterations +=
            chunk_metrics.active_lane_iterations;
        counters_.refill_events += chunk_metrics.refill_events;
        counters_.dense_tiles += dense_tiles;
        counters_.executed_chunk_shots.insert(
            counters_.executed_chunk_shots.end(),
            executed_chunk_shots.begin(), executed_chunk_shots.end());
        for (const auto& worker : active_workers()) {
            merge_worker_counters(counters_, worker->counters_);
        }
        publish_fixed_point_configuration_counters();
    }
}
