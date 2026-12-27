// sector_decoder_kernel_policy.inc
//
// SectorDecoderT<Real>::Impl's kernel selection and launch policy: the entry
// point each route's options select (trajectory, history, segmented, mixed,
// wide, reweight and cluster kernels), and the predicates, task counts,
// residency and memory budget a call's launch shape is chosen by.
//
// A fragment of sector_decoder.cu, included at its own site inside the struct; it is not a self-contained
// header.

    template <class Dispatch> decltype(auto) dispatch_interface(Dispatch&& dispatch) const {
        switch (options.interface_rule) {
            case SectorInterfaceRule::MinSum:
                return dispatch.template operator()<SectorInterfaceRule::MinSum>();
            case SectorInterfaceRule::Exact:
                if constexpr (std::is_same_v<Real, float>)
                    if (sector_exact_lane(options))
                        return dispatch.template operator()<ExactLaneInterface>();
                return dispatch.template operator()<SectorInterfaceRule::Exact>();
            case SectorInterfaceRule::ExactLaneInternal:  // never a prepared option: the lane is chosen above
                break;
        }
        throw std::logic_error("CUDA sector: invalid prepared interface");
    }
    // The task width every trajectory launch and kernel selector runs at; a CTA
    // holds one task.
    template <class F> auto with_task_shape(F &&f) const {
        if (execution.cooperative_threads == 64) return f.template operator()<64>();
        if (execution.cooperative_threads == 128) return f.template operator()<128>();
        return f.template operator()<32>();
    }
    // Only node-wave kernels capture work counters, and only with statistics on.
    template <bool NodeWaves, class F> auto with_capture_work(F &&f) const {
        if constexpr (NodeWaves)
            if (execution.collect_statistics) return f.template operator()<true>();
        return f.template operator()<false>();
    }
    template <typename Code, bool OrderedPrefix, bool NodeWaves, bool PerPath, bool CaptureWork>
    auto trajectory_kernel_for_policy() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() {
                return trajectories<Real, Interface, OrderedPrefix, NodeWaves, Code, TaskThreads, PerPath,
                                    CaptureWork>;
            });
        });
    }
    // The history sidecar changes the entry's signature and resource use. Query
    // exactly the configured entry, which small calls keep unless they take the
    // batch-one task (b1_kernel queries its 512-thread history entry).
    template <typename Code, bool NodeWaves, bool PerPath, bool CaptureWork>
    const void *history_kernel_for_policy(bool prefix) const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() -> const void * {
                if (segmented())
                    return reinterpret_cast<const void *>(history_segmented_trajectories<Real, Interface,
                        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>);
                if (prefix)
                    return reinterpret_cast<const void *>(history_trajectories<Real, Interface, true,
                        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>);
                return reinterpret_cast<const void *>(history_trajectories<Real, Interface, false,
                    NodeWaves, Code, TaskThreads, PerPath, CaptureWork>);
            });
        });
    }
    template <typename Code, bool NodeWaves> const void *history_kernel_for(bool prefix) const {
        return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return plan.path_numerics ? history_kernel_for_policy<Code, NodeWaves, true, CaptureWork>(prefix)
                                     : history_kernel_for_policy<Code, NodeWaves, false, CaptureWork>(prefix);
        });
    }
    template <bool NodeWaves> const void *history_kernel(bool prefix) const {
        if constexpr (!integer_stores) return nullptr;
        else {
        if (mixed_storage)
            return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
                return dispatch_interface([&]<SectorInterfaceRule Interface>() {
                    return with_task_shape([&]<int TaskThreads>() -> const void * {
                        if (segmented())
                            return reinterpret_cast<const void *>(history_mixed_segmented_trajectories<Real,
                                Interface, NodeWaves, TaskThreads, CaptureWork>);
                        if (prefix)
                            return reinterpret_cast<const void *>(history_mixed_trajectories<Real,
                                Interface, true, NodeWaves, TaskThreads, CaptureWork>);
                        return reinterpret_cast<const void *>(history_mixed_trajectories<Real,
                            Interface, false, NodeWaves, TaskThreads, CaptureWork>);
                    });
                });
            });
        return sector_path_message_precision(options, 0) == SerialEnsembleMessagePrecision::Int16
            ? history_kernel_for<std::int16_t, NodeWaves>(prefix) : history_kernel_for<std::int8_t, NodeWaves>(prefix);
        }
    }
    template <typename Code, bool OrderedPrefix, bool NodeWaves>
    auto trajectory_kernel_for() const {
        return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return plan.path_numerics
                ? trajectory_kernel_for_policy<Code, OrderedPrefix, NodeWaves, true, CaptureWork>()
                : trajectory_kernel_for_policy<Code, OrderedPrefix, NodeWaves, false, CaptureWork>();
        });
    }
    template <bool OrderedPrefix, bool NodeWaves> auto trajectory_kernel() const {
        if constexpr (integer_stores) {
            const auto precision = sector_path_message_precision(options, 0);
            if (precision == SerialEnsembleMessagePrecision::Int16)
                return trajectory_kernel_for<std::int16_t, OrderedPrefix, NodeWaves>();
            if (precision == SerialEnsembleMessagePrecision::Int8)
                return trajectory_kernel_for<std::int8_t, OrderedPrefix, NodeWaves>();
        }
        return trajectory_kernel_for<Real, OrderedPrefix, NodeWaves>();
    }
    template <typename Code, SectorInterfaceRule Interface, bool NodeWaves,
              int TaskThreads, bool PerPath, bool CaptureWork>
    auto segmented_entry(std::size_t tasks, std::size_t shots) const {
        if constexpr (std::is_same_v<Real, float> && std::is_same_v<Code, float> &&
                      Interface == ExactLaneInterface && NodeWaves &&
                      TaskThreads == 128 && !PerPath && !CaptureWork)
            if (shots > 1 && bounded_segmented_wave && tasks > bounded_segmented_wave)
                return bounded_segmented_trajectories<Real>;
        return segmented_trajectories<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>;
    }
    template <typename Code, bool NodeWaves, bool PerPath, bool CaptureWork>
    auto segmented_kernel_for_policy() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() {
                return segmented_trajectories<Real, Interface, NodeWaves, Code, TaskThreads, PerPath,
                                              CaptureWork>;
            });
        });
    }
    template <typename Code, bool NodeWaves> auto segmented_kernel_for() const {
        return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return plan.path_numerics
                ? segmented_kernel_for_policy<Code, NodeWaves, true, CaptureWork>()
                : segmented_kernel_for_policy<Code, NodeWaves, false, CaptureWork>();
        });
    }
    template <bool NodeWaves> auto segmented_kernel() const {
        if constexpr (integer_stores) {
            const auto precision = sector_path_message_precision(options, 0);
            if (precision == SerialEnsembleMessagePrecision::Int16)
                return segmented_kernel_for<std::int16_t, NodeWaves>();
            if (precision == SerialEnsembleMessagePrecision::Int8)
                return segmented_kernel_for<std::int8_t, NodeWaves>();
        }
        return segmented_kernel_for<Real, NodeWaves>();
    }
    template <bool NodeWaves, bool CaptureWork> auto mixed_segmented_kernel_for_work() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() {
                return mixed_segmented_trajectories<Real, Interface, NodeWaves, TaskThreads, CaptureWork>;
            });
        });
    }
    template <bool NodeWaves> auto mixed_segmented_kernel() const {
        if constexpr (!integer_stores) return static_cast<const void *>(nullptr);
        else return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return mixed_segmented_kernel_for_work<NodeWaves, CaptureWork>();
        });
    }
    auto wide_segmented_kernel() const {
        const auto pick = [&]<typename Code>() {
            return dispatch_interface([&]<SectorInterfaceRule Interface>() {
                return plan.path_numerics
                    ? segmented_trajectories<Real, Interface, false, Code, 128, true>
                    : segmented_trajectories<Real, Interface, false, Code, 128, false>;
            });
        };
        if constexpr (integer_stores) {
            const auto precision = sector_path_message_precision(options, 0);
            if (precision == SerialEnsembleMessagePrecision::Int16) return pick.template operator()<std::int16_t>();
            if (precision == SerialEnsembleMessagePrecision::Int8)
                return pick.template operator()<std::int8_t>();
        }
        return pick.template operator()<Real>();
    }
    // The per-path exchange entry (reweight_trajectories) at the configured shape, and its wide form.
    // Under preempt_vertical the Preempt instance runs, so it is the one every query describes.
    template <bool NodeWaves, bool PerPath, bool CaptureWork> auto reweight_kernel_for() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() {
                if constexpr (std::is_same_v<Real, float>)
                    if (preempt_vertical)
                        return reweight_trajectories<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork, true>;
                return reweight_trajectories<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork>;
            });
        });
    }
    template <bool NodeWaves> auto reweight_kernel() const {
        return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return plan.path_numerics ? reweight_kernel_for<NodeWaves, true, CaptureWork>()
                                      : reweight_kernel_for<NodeWaves, false, CaptureWork>();
        });
    }
    auto wide_reweight_kernel() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            if constexpr (std::is_same_v<Real, float>)
                if (preempt_vertical)
                    return plan.path_numerics ? reweight_trajectories<Real, Interface, false, 128, true, false, true>
                                              : reweight_trajectories<Real, Interface, false, 128, false, false, true>;
            return plan.path_numerics ? reweight_trajectories<Real, Interface, false, 128, true>
                                      : reweight_trajectories<Real, Interface, false, 128, false>;
        });
    }
    // The kernel of a wide concurrent launch (wide_launch): 128-thread tasks, a
    // task a (shot, path), node lanes off.
    template <typename Code, bool PerPath> auto wide_kernel_for_policy() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return trajectories<Real, Interface, false, false, Code, 128, PerPath>;
        });
    }
    auto wide_kernel() const {
        const auto pick = [&]<typename Code>() -> const void * {
            if constexpr (std::is_integral_v<Code>)
                if (typed_history())
                    return dispatch_interface([&]<SectorInterfaceRule Interface>() -> const void * {
                        if (segmented())
                            return plan.path_numerics
                                ? (const void *)history_segmented_trajectories<Real, Interface, false, Code, 128, true, false>
                                : (const void *)history_segmented_trajectories<Real, Interface, false, Code, 128, false, false>;
                        return plan.path_numerics
                            ? (const void *)history_trajectories<Real, Interface, false, false, Code, 128, true, false>
                            : (const void *)history_trajectories<Real, Interface, false, false, Code, 128, false, false>;
                    });
            return (const void *)(plan.path_numerics ? wide_kernel_for_policy<Code, true>() : wide_kernel_for_policy<Code, false>());
        };
        if constexpr (integer_stores) {
            const auto precision = sector_path_message_precision(options, 0);
            if (precision == SerialEnsembleMessagePrecision::Int16) return pick.template operator()<std::int16_t>();
            if (precision == SerialEnsembleMessagePrecision::Int8)
                return pick.template operator()<std::int8_t>();
        }
        return pick.template operator()<Real>();
    }
    template <bool OrderedPrefix, bool NodeWaves, bool CaptureWork> auto mixed_trajectory_kernel_for_work() const {
        return dispatch_interface([&]<SectorInterfaceRule Interface>() {
            return with_task_shape([&]<int TaskThreads>() {
                return mixed_trajectories<Real, Interface, OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>;
            });
        });
    }
    template <bool OrderedPrefix, bool NodeWaves> auto mixed_trajectory_kernel() const {
        if constexpr (!integer_stores) return static_cast<const void *>(nullptr);
        else return with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            return mixed_trajectory_kernel_for_work<OrderedPrefix, NodeWaves, CaptureWork>();
        });
    }
    std::size_t local_value_bytes() const {
        return value_bytes(sector_path_message_precision(options, 0));
    }
    // Per-path exchange records, a hard_reweight path or a soft cohort: every launch runs reweight_trajectories.
    bool exchange_route() const noexcept { return !options.path_exchanges.empty() || reweight || soft_cohort; }
    // Every path feedback on one rule, in the shape whose exchange tasks keep their frames by parent
    // (publishes_by_parent): the exchange entry decodes it on one record a path, with the rows of the uniform entry and
    // a shorter task. Paths that a shot visits in order (first valid, arrival) stay on the uniform entry.
    bool takes_soft_exchange() const {
        if constexpr (std::is_same_v<Real, float>)
            return options.path_exchanges.empty() && options.prior_policy == SectorPriorPolicy::Feedback &&
                !mixed_storage && !plan.path_numerics && sector_exact_lane(options) &&
                sector_path_message_precision(options, 0) == SerialEnsembleMessagePrecision::Float &&
                options.node_lane_mode == SectorNodeLaneMode::Force && execution.cooperative_threads == 128 &&
                options.intervisit_repair == SectorIntervisitRepair::Off &&
                !sector_uses_vertical(options, 0) && !sector_uses_vertical(options, 1) && !arrival() &&
                !sector_detail::sector_uses_ordered_prefix(options.paths, options.stop_at_first_valid_path);
        else return false;
    }
    // First-valid selection runs a shot's paths in order and stops at the first proof; a
    // correction_limit under arrival_cutoff runs them in order until K converged (the CPU tiled route's
    // path order).
    bool segmented() const noexcept {
        return options.intervisit_repair != SectorIntervisitRepair::Off || exchange_route();
    }
    bool arrival() const noexcept { return options.arrival_cutoff && options.correction_limit > 0; }
    bool ordered_prefix() const {
        return !segmented() &&
            (sector_detail::sector_uses_ordered_prefix(options.paths, options.stop_at_first_valid_path) ||
             (arrival() && options.paths > 1));
    }
    // The rows a row repair solves a shot: the first-two and/or the combined row.
    int repair_rows() const noexcept {
        return options.failure_aggregate == SerialEnsembleFailureAggregate::Both ? 2 : 1;
    }
    // A launch that runs every (shot, path) task at once holds few of them, so it
    // spreads each path over 128 threads (four warps) when the device holds all
    // its tasks at that width, while a device-filling batch keeps its configured
    // tasks: there no width wins everywhere. Node lanes, heterogeneous storage and a
    // configured 128-thread task keep the configured form.
    bool wide_launch(std::size_t shots) const {
        return wide_capacity && !prefix_launch(shots) &&
            checked_product(shots, std::size_t(options.paths)) <= wide_capacity;
    }
    // A configured 128- or 32-thread node-wave owner over homogeneous local state runs a call whose (shot, path) tasks fill
    // at most kB1Rounds rounds of the 512-thread tasks the device holds as 512-thread tasks (the B1 census,
    // sector_trajectories_t512.cu): its lane loops over parents, factors and columns take a quarter of the passes,
    // and its row tiles fill its 512 lanes (b1_plan). No task waits on another, so a later round starts as earlier
    // tasks finish. Larger calls keep the configured width; the output is the configured task's.
    bool b1_launch(std::size_t shots) const {
        return b1_capacity && !prefix_launch(shots) &&
            checked_product(shots, std::size_t(options.paths)) <= kB1Rounds * b1_capacity;
    }
    // The plan a 512-thread batch-one launch reads: the owner's, with each horizontal sector's row tiles cut at
    // 512 lanes. A tile is a subset of one dependency wave whose rows share no variable, so the bits are the
    // 128-thread tiles'.
    Plan<Real> b1_plan() const {
        auto view = plan;
        for (int s = 0; s < 2; ++s) view.sector[s].row_tiles = graph[s].b1_row_tiles.view();
        return view;
    }
    // A per-path exchange cohort with soft and hard paths under cost selection (no correction_limit and no first-valid
    // path stop, so no path reads another's convergence or validity) runs its batch-one and cluster launches as two
    // branches, where the launch is the shape the branch entries hold: the float32 lane Exact interface on node waves
    // (a batch-one or cluster launch is on node waves) with no vertical preemption. Every other launch runs the
    // unbranched entries.
    bool branch_paths{};
    // A branched launch pays its side launch and its join once a call and gains the soft paths' advance
    // beside the hard chain, which grows with the local sectors: the cohort branches on a model whose
    // widest local sector holds at least this many columns. Measured on an RTX 5090 (native batch-one
    // calls of the 'latency' sector recipe, float32, eight paths, outputs equal; the unbranched call's
    // time over the branched call's at the mean, the median and the 99th percentile): superdense d5 (414
    // columns) 1.01, 0.96, 1.06, a slower median call, and surface d7 (883) 1.05, 0.99, 1.01 are not
    // admitted; superdense d7 (1,248) 1.12, 1.00, 1.09 and surface d9 (1,945) 1.13, 1.00, 1.09 gain at
    // the mean and in the tail; superdense d9 (2,788) 1.18, 1.32, 1.08, surface d11 (3,631) 1.17, 1.42,
    // 1.08, and BB144 (8,784) 1.25, 1.30, 1.22 gain throughout.
    static constexpr int kBranchColumns = 1024;
    cudaStream_t side_stream{};
    cudaEvent_t fork_event{}, join_event{};
    // The side stream and the two events of a branched launch, created at the owner's first one, so an owner that
    // never branches holds none; a launch that cannot have them runs unbranched.
    bool branch_streams() noexcept {
        if (side_stream) return true;
        if (cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&join_event, cudaEventDisableTiming) == cudaSuccess)
            return true;
        release_fork();
        (void)cudaGetLastError();
        return false;
    }
    bool branch_launch(std::size_t shots) const {
        if constexpr (std::is_same_v<Real, float>)
            return branch_paths && !preempt_vertical && options.interface_rule == SectorInterfaceRule::Exact &&
                   sector_exact_lane(options) && (b1_launch(shots) || cluster_launch(shots));
        return false;
    }
    // A cluster task: four 512-thread CTAs, 2048 lanes, joined through distributed shared memory.
    static constexpr int kClusterBlocks = 4, kClusterLanes = 512 * kClusterBlocks;
    // A batch-one owner whose widest local sector holds at least this many columns, so the lane loops over its
    // columns and parents fill a cluster task's lanes, runs the presets' per-path exchange shape as cluster tasks.
    static constexpr int kClusterColumns = 2048;
    // A call whose every (shot, path) cluster is resident at once runs the cluster tasks; the output is the
    // 512-thread task's (same rows, waves and fixed-order sums; every group primitive is order-free).
    bool cluster_launch(std::size_t shots) const {
        return cluster_capacity && !prefix_launch(shots) &&
            checked_product(shots, std::size_t(options.paths)) <= cluster_capacity;
    }
    Plan<Real> cluster_plan() const {
        auto view = plan;
        for (int s = 0; s < 2; ++s) view.sector[s].row_tiles = graph[s].cluster_row_tiles.view();
        return view;
    }
    template <bool PerPath, bool CaptureWork> static const void *cluster_kernel() {
        if constexpr (std::is_same_v<Real, float>)
            return (const void *)cluster_reweight_trajectories<float, ExactLaneInterface, PerPath, CaptureWork>;
        return nullptr;
    }
    // The admitted 512-thread entry, with the owner's work capture (its occupancy).
    const void *b1_kernel() const {
        if constexpr (std::is_same_v<Real, float>)
            return with_capture_work<true>([&]<bool CaptureWork>() -> const void * {
                return dispatch_interface([&]<SectorInterfaceRule Interface>() -> const void * {
                    const auto integer_entry = [&]<typename Code>() -> const void * {
                        if (typed_history()) {
                            if (segmented())
                                return plan.path_numerics
                                    ? (const void *)history_segmented_trajectories<float, Interface, true, Code, 512, true, CaptureWork>
                                    : (const void *)history_segmented_trajectories<float, Interface, true, Code, 512, false, CaptureWork>;
                            return plan.path_numerics
                                ? (const void *)history_trajectories<float, Interface, false, true, Code, 512, true, CaptureWork>
                                : (const void *)history_trajectories<float, Interface, false, true, Code, 512, false, CaptureWork>;
                        }
                        if (segmented())
                            return plan.path_numerics
                                ? (const void *)segmented_trajectories<float, Interface, true, Code, 512, true, CaptureWork>
                                : (const void *)segmented_trajectories<float, Interface, true, Code, 512, false, CaptureWork>;
                        return plan.path_numerics
                            ? (const void *)trajectories<float, Interface, false, true, Code, 512, true, CaptureWork>
                            : (const void *)trajectories<float, Interface, false, true, Code, 512, false, CaptureWork>;
                    };
                    const auto precision = sector_path_message_precision(options, 0);
                    if (precision == SerialEnsembleMessagePrecision::Int16)
                        return integer_entry.template operator()<std::int16_t>();
                    if (precision == SerialEnsembleMessagePrecision::Int8)
                        return integer_entry.template operator()<std::int8_t>();
                    // A Preempt instance that cannot hold 512 threads takes no batch-one task: the call keeps its
                    // width.
                    if (exchange_route() && preempt_vertical)
                        return plan.path_numerics
                            ? (const void *)reweight_trajectories<float, Interface, true, 512, true, CaptureWork, true>
                            : (const void *)reweight_trajectories<float, Interface, true, 512, false, CaptureWork, true>;
                    if (exchange_route())
                        return plan.path_numerics
                            ? (const void *)reweight_trajectories<float, Interface, true, 512, true, CaptureWork>
                            : (const void *)reweight_trajectories<float, Interface, true, 512, false, CaptureWork>;
                    if (segmented())
                        return plan.path_numerics
                            ? (const void *)segmented_trajectories<float, Interface, true, float, 512, true, CaptureWork>
                            : (const void *)segmented_trajectories<float, Interface, true, float, 512, false, CaptureWork>;
                    return plan.path_numerics
                        ? (const void *)trajectories<float, Interface, false, true, float, 512, true, CaptureWork>
                        : (const void *)trajectories<float, Interface, false, true, float, 512, false, CaptureWork>;
                });
            });
        return nullptr;
    }
    // Trajectory tasks the device holds at once (launch_info, the configured form).
    std::size_t resident_tasks() const {
        return checked_product(std::size_t(std::max(1, launch_info.active_blocks_per_sm)),
                               std::size_t(launch_info.multiprocessors));
    }
    // The (shot, path) tasks a launch of an ordered-prefix configuration may run
    // at once: those the device holds together, within the chunk's per-shot
    // scratch frames, so running them at once never reserves more than the
    // chunk's prefix does.
    std::size_t concurrent_tasks(std::size_t chunk_bound) const {
        if (typed_history())
            return std::min(chunk_bound, checked_product(
                std::size_t(history_concurrent_info.active_blocks_per_sm),
                std::size_t(launch_info.multiprocessors)));
        return std::min(chunk_bound, wide_capacity ? wide_capacity : resident_tasks());
    }
    // Cold auto admission uses the same typed, aligned buffer counts as reserve:
    // the largest chunk up to target whose buffers fit budget (a 256-shot wave
    // target never overrides the byte limit). Solver pools and host transport
    // retain their explicit limits when the complete-owner second cap is priced.
    std::size_t chunk_shots_for_budget(std::size_t target, std::size_t budget,
                                       bool complete_owner = false, bool required = true) {
        std::size_t bytes = 0;
        const auto fits = [&](std::size_t shots) {
            bytes = 0;
            try {
                if (complete_owner) {
                    BufferPlan requests;
                    append_workspace(requests, shots, shots, true, execution.stream_chunks);
                    bytes = requests.peak_bytes();
                } else {
                    visit_workspace_buffers<false>(shots, shots,
                        [&](const auto& buffer, std::size_t count) {
                            bytes = checked_sum(bytes, checked_product(count, sizeof(*buffer.data())));
                        });
                }
            } catch (const std::length_error&) {
                return false; // An oversized trial must not exclude a smaller fit.
            } catch (const std::overflow_error&) {
                return false; // Owner/peak arithmetic has the same non-fit meaning.
            }
            return bytes <= budget;
        };
        if (required && !fits(1)) {
            const auto megabytes = [](std::size_t count) { return std::to_string(count / 1000000) + " MB"; };
            const bool named = execution.memory_budget_bytes || execution.memory_budget_fraction;
            const auto needed = (complete_owner ? "" : "over ") + megabytes(bytes + 999999);
            const auto limit = (named ? "memory_budget of " : "free device memory, ") + megabytes(budget);
            throw std::invalid_argument("CUDA sector: one shot of this decoder takes " + needed + ", more than the " + limit);
        }
        return sector_detail::largest_fitting(1, target, fits);
    }
    // The largest chunk up to `target` whose complete owner fits the budget and what is free now; 1 where none does.
    std::size_t chunk_shots_that_fit(std::size_t target) {
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "sector owner device memory");
        return chunk_shots_for_budget(target, std::min(free, memory_budget("sector owner device memory")), true, false);
    }
    // Re-admission after trim() or a terminal shortfall starts from empty buffers. Only the
    // device allowance can defer a one-shot refusal to growth. A named budget is a hard limit.
    void readmit() {
        auto &r = chunk_record;
        const auto budget = memory_budget("sector owner device memory");
        const bool named = execution.memory_budget_bytes || execution.memory_budget_fraction;
        execution.chunk_shots = r.chunk = chunk_shots_for_budget(r.pre_cap, budget, true, named);
        r.floor = std::min(wave_chunk, r.chunk);
        r.owner_budget = budget;
        admitted = true;
    }
    // trim()'s joined boundary: a borrowed-stream device call is invisible to the owner's stream.
    // Releases from zero, as rollback does; the next growth rebuilds readiness and the mixed layout
    // (its path-type census is retained).
    void release() {
        call_state_clean = false;
        transport.drain(stream);
        check(cudaDeviceSynchronize(), "join sector owner before release");
        clear_cache();
        visit_workspace_buffers<false>(0, 0, [](auto &buffer, std::size_t) {
            buffer = std::remove_reference_t<decltype(buffer)>{};
        });
        for (int s = 0; s < 2; ++s) {
            if (lsd[s]) lsd[s]->release_workspace();
            if (osd[s]) osd[s]->release_workspace();
        }
        transport.release();
        joint_staging.release();
        capacity = host_capacity = 0;
        stream_reserved = false;
        ++generation;
    }
    std::size_t memory_budget(const char *what) const {
        if (execution.memory_budget_bytes) return execution.memory_budget_bytes;
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), what);
        return execution.memory_budget_fraction
            ? std::size_t(execution.memory_budget_fraction * double(free))
            : RepairGrowthPlan::device_allowance(free, total);
    }
    // A launch of an ordered-prefix configuration runs every path of every shot
    // at once, a task a (shot, path), when the concurrent task bound holds them
    // all: a launch lasts as long as its slowest shot, and one shot's paths in turn
    // leave the device idle. The selection is unchanged (the first valid path in
    // order), and a path stops at its next checkpoint once a lower path proved,
    // since only the lowest proved path can be selected; a shot no path proves
    // runs every path in full, so its row repair and canonical best effort
    // see the ordered form's state. Larger launches keep the prefix and its least
    // work. Heterogeneous path storage keeps the prefix at every size.
    bool prefix_launch(std::size_t shots) const {
        return ordered_prefix() &&
            (mixed_storage || checked_product(shots, std::size_t(options.paths)) >
                                  concurrent_tasks(execution.chunk_shots));
    }
    // Intervisit stages and the per-path repair use a problem a (shot, path), the row repair one a (shot, row).
    std::size_t repair_problems(std::size_t shots) const {
        std::size_t per_shot = segmented() || sector_detail::sector_per_path_repair(options)
            ? std::size_t(plan.paths) : std::size_t(1);
        if (sector_detail::sector_row_repair(options)) per_shot = std::max(per_shot, std::size_t(repair_rows()));
        return checked_product(shots, per_shot);
    }
