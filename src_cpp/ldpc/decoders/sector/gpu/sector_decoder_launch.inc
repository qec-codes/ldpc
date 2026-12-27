// sector_decoder_launch.inc
//
// SectorDecoderT<Real>::Impl's storage views, repair solves and launches: the
// views the kernels read, the device repair of a sector, every launch route
// of a chunk, the per-call resets, the transfer and the captured-graph
// execution.
//
// A fragment of sector_decoder.cu, included at its own site inside the struct, as its last members; it is not a
// self-contained header.

    Storage<Real> storage() {
        Storage<Real> s;
        for (int i = 0; i < 2; ++i) {
            s.local_target[i] = local_target[i].data();
            s.posterior[i] = posterior[i].data();
            s.messages[i] = messages[i].data();
            s.publication[i] = publication[i].data();
        }
        s.row_cache = row_cache.data();
        s.saved_messages = saved_messages.data();
        s.dirty_rows = dirty_rows.data();
        s.repair_count = repair_count.data();
        s.lowest_valid = lowest_valid.data();
        s.path_conv = path_conv.data();
        s.conv_count = conv_count.data();
        s.cavity_phi = cavity_phi.data();
        s.prefix = prefix.data();
        s.cavity = cavity.data();
        s.threshold = threshold.data();
        s.best = best.data();
        s.lift = lift.data();
        s.residual = residual.data();
        s.results = path_results.data();
        s.stage0_post = stage0_post.data();
        s.stage0_final = stage0_final.data();
        s.stage0_pub = companion_stands ? reinterpret_cast<Real *>(publication[1 - plan.proof_sector].data()) : stage0_pub.data();
        for (int sector = 0; sector < 2; ++sector)
            s.history[sector] = options.llr_history == LlrHistoryMode::RoundMinimum && !typed_history() ? history[sector].data() : nullptr;
        s.stage0_saved = stage0_saved.data();
        s.price = path_price.data();
        return s;
    }
    MixedStorage<Real> mixed_storage_view() {
        MixedStorage<Real> result;
        result.common = storage();
        result.path_types = path_storage_types.data();
        result.path_type_indices = path_storage_indices.data();
        for (int sector = 0; sector < 2; ++sector)
            result.messages_stride[sector] =
                mixed_layout.messages_stride[static_cast<std::size_t>(sector)];
        result.row_cache_stride = mixed_layout.row_cache_stride;
        result.saved_stride = mixed_layout.saved_stride;
        for (int type = 0; type < 3; ++type) {
            result.paths_per_type[type] =
                mixed_layout.paths_per_type[static_cast<std::size_t>(type)];
            result.typed[type].row_cache = offset_bytes(
                row_cache.data(), mixed_layout.row_cache_offset[static_cast<std::size_t>(type)]);
            result.typed[type].saved_messages = offset_bytes(
                saved_messages.data(), mixed_layout.saved_offset[static_cast<std::size_t>(type)]);
            for (int sector = 0; sector < 2; ++sector) {
                result.typed[type].posterior[sector] = offset_bytes(
                    posterior[sector].data(),
                    mixed_layout.posterior_offset[static_cast<std::size_t>(type)]
                                                 [static_cast<std::size_t>(sector)]);
                result.typed[type].messages[sector] = offset_bytes(
                    messages[sector].data(),
                    mixed_layout.messages_offset[static_cast<std::size_t>(type)]
                                                [static_cast<std::size_t>(sector)]);
            }
        }
        return result;
    }
    SegmentState segment_state() {
        return {segment_cursor.data(), segment_flags.data(),
                {segment_hard[0].data(), segment_hard[1].data()},
                {repair_output[0].data(), repair_output[1].data()},
                {repair_ok[0].data(), repair_ok[1].data()},
                {repair_active[0].data(), repair_active[1].data()}};
    }
    // lsd_refine is counted while it is on: the sector solvers keep the lsd_refine_* counts of a call in
    // refine_totals, reset at the call's start outside any captured graph, or inside the launch of a one-chunk
    // host call (refine_reset_in_launch).
    bool refine_counts() const noexcept { return options.repair == SectorRepair::SectorLsd && options.lsd.lsd_refine > 0; }
    void reset_refine_counts(cudaStream_t caller_stream) {
        republished_refine = nullptr;
        if (!refine_counts() || !refine_totals.capacity()) return;
        check(cudaMemsetAsync(refine_totals.data(), 0, kRefineWords * sizeof(unsigned long long), caller_stream),
              "reset sector refinement counts");
    }
    lsd_detail::RefineTotals device_refine_counts() const {
        lsd_detail::RefineTotals totals;
        if (!refine_totals.capacity()) return totals;
        unsigned long long words[7]{};
        refine_totals.download(words, 7, stream);
        check(cudaStreamSynchronize(stream), "read sector refinement counts");
        return lsd_detail::RefineTotals::from_words(words);
    }
    // The solves the call ran at order 0 on the sectors the refinement cannot run on (refine_totals[7]).
    std::uint64_t device_unrefined_solves() const {
        if (!refine_totals.capacity() || !unrefined_sectors) return 0;
        unsigned long long word = 0;
        check(cudaMemcpyAsync(&word, refine_totals.data() + 7, sizeof(word), cudaMemcpyDeviceToHost, stream),
              "read sector unrefined solves");
        check(cudaStreamSynchronize(stream), "read sector unrefined solves");
        return word;
    }
    // The launch's shots, which name the solver rows' shots for the refinement counts.
    std::size_t launch_shots = 0;
    // The slots that a launch has left to run, or with `active` the rows that a solve takes.
    SlotList list_slots(const std::uint8_t *active, std::size_t slots, cudaStream_t caller_stream) {
        const SlotList list{slot_list.data()};
        check(cudaMemsetAsync(list.words, 0, SlotList::kHeader * sizeof(unsigned), caller_stream), "reset sector slot list");
        list_live_slots<<<unsigned(std::min<std::size_t>((slots + 255) / 256, 1024)), 256, 0, caller_stream>>>(
            segment_flags.data(), active, slots, list);
        check(cudaGetLastError(), "list sector slots");
        return list;
    }
    // One launch takes the active rows of a solve of more rows than solver blocks from a list: a launch lasts as long as
    // its longest solve.
    // `rows_a_shot`: problem p of this solve belongs to shot (p / rows_a_shot) % launch_shots (both banks of a
    // (shot, path) layout; a row repair's row * shots + shot takes 1).
    void solve_repair(int s, std::size_t shots, cudaStream_t caller_stream, int rows_a_shot = -1) {
        if (lsd[s] && refine_counts())
            lsd[s]->set_refine_shots(refine_shots.data(), rows_a_shot < 0 ? plan.paths : rows_a_shot,
                                     int(launch_shots));
        // An unrefined sector's solves: the rows its order-0 solve takes (the active ones), counted beside the
        // refinement's.
        if (lsd[s] && refine_counts() && ((unrefined_sectors >> s) & 1u) && shots) {
            count_active_rows<<<unsigned(std::min<std::size_t>((shots + 255) / 256, 1024)), 256, 0, caller_stream>>>(
                repair_active[s].data(), shots, refine_totals.data() + 7);
            check(cudaGetLastError(), "count sector unrefined solves");
        }
        solve_rows(s, repair_target[s].data(), shots, caller_stream, true);
    }
    // The active ones of `count` solver rows of a sector beside `target`.
    void solve_rows(int s, const std::uint8_t *target, std::size_t count, cudaStream_t caller_stream, bool refine) {
        const auto solve = [&](auto &solver) {
            ActiveShots rows;
            if (count > solver.worker_slot_limit()) {
                const auto list = list_slots(repair_active[s].data(), count, caller_stream);
                rows = {list.slots(), list.count(), list.next()};
            }
            solver.solve_device(target, repair_llrs[s].data(), repair_output[s].data(), repair_ok[s].data(), count,
                                std::size_t(plan.sector[s].columns), caller_stream, repair_active[s].data(), rows, refine);
        };
        if (lsd[s]) solve(*lsd[s]);
        else if (osd[s]) solve(*osd[s]);
    }
    // A per-path preparation's block: one warp a problem, or a whole 512-thread CTA when the launch holds fewer
    // problems than multiprocessors (the preparation bodies stride by the block's width).
    unsigned prepare_threads(std::size_t problems) const {
        return problems < std::size_t(launch_info.multiprocessors) ? 512 : 32;
    }
    // The plan that files and ranks the repairs: the joint repair prices the candidates of the shots it takes itself, and
    // where it takes none the repairs compete by their cost.
    Plan<Real> repaired_plan() const {
        auto view = plan;
        view.priced &= !view.joint;
        return view;
    }
    // The lift and proof of `problems` repaired problems: a whole 512-thread CTA
    // a problem when the launch holds fewer problems than multiprocessors.
    // `offset` skips that many problems of the solver I/O (a row repair's later row).
    void finish_repairs(const Storage<Real> &on, const std::uint8_t *in, std::size_t problems, int first,
                        int count, cudaStream_t caller_stream, std::size_t offset = 0) {
        const bool wide = problems < std::size_t(launch_info.multiprocessors);
        (wide ? finish_repair<Real, 512> : finish_repair<Real, 32>)<<<unsigned(problems), wide ? 512 : 32, 0,
            caller_stream>>>(repaired_plan(), on, in, first, count,
                             repairs(0) ? repair_output[0].data() + offset * std::size_t(plan.sector[0].columns) : nullptr,
                             repairs(1) ? repair_output[1].data() + offset * std::size_t(plan.sector[1].columns) : nullptr,
                             repairs(0) ? repair_ok[0].data() + offset : nullptr,
                             repairs(1) ? repair_ok[1].data() + offset : nullptr);
    }
    // The row repair of the shots no path proved: per sector one gather of every row (problem = row * shots +
    // shot) and one solve, then each row's lift and proof into path 0's frame, in row order.
    template <class Gather>
    void launch_rows(const Storage<Real> &on, const std::uint8_t *in, std::size_t shots,
                     cudaStream_t caller_stream, Gather &&gather) {
        const int rows = repair_rows();
        const auto problems = checked_product(shots, std::size_t(rows));
        const bool first_two = options.failure_aggregate != SerialEnsembleFailureAggregate::Combined;
        for (int s = 0; s < 2; ++s) {
            if (!repairs(s)) continue;
            gather(s, problems, first_two, bool(lsd[s]) || bool(osd[s]));
            solve_repair(s, problems, caller_stream, 1);
        }
        for (int row = 0; row < rows; ++row)
            finish_repairs(on, in, shots, 0, 1, caller_stream, std::size_t(row) * shots);
    }
    template <typename Code, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool PerPath, bool CaptureWork>
    void launch_trajectories(const std::uint8_t *in, std::size_t shots,
                             cudaStream_t caller_stream) {
        if constexpr (std::is_integral_v<Code>) if (typed_history()) {
            if constexpr (!OrderedPrefix && !NodeWaves)
                if (wide_launch(shots)) {
                    history_trajectories<Real, Interface, false, false, Code, 128, PerPath, CaptureWork>
                        <<<unsigned(shots * std::size_t(plan.paths)), 128, 0, caller_stream>>>(
                            plan, storage(), history_view<Code>(), in, shots, error.data());
                    return;
                }
            if constexpr (std::is_same_v<Real, float> && !OrderedPrefix && NodeWaves)
                if (b1_launch(shots)) {
                    history_trajectories<float, Interface, false, true, Code, 512, PerPath, CaptureWork>
                        <<<unsigned(shots * std::size_t(plan.paths)), 512, 0, caller_stream>>>(
                            b1_plan(), storage(), history_view<Code>(), in, shots, error.data());
                    return;
                }
            with_task_shape([&]<int TaskThreads>() {
                history_trajectories<Real, Interface, OrderedPrefix, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>
                    <<<unsigned(OrderedPrefix ? shots : shots * std::size_t(plan.paths)), TaskThreads, 0, caller_stream>>>(
                        plan, storage(), history_view<Code>(), in, shots, error.data());
            });
            return;
        }
        const auto tasks = OrderedPrefix ? shots : shots * std::size_t(plan.paths);
        if constexpr (!OrderedPrefix && !NodeWaves) {
            if (wide_launch(shots)) {
                trajectories<Real, Interface, false, false, Code, 128, PerPath>
                    <<<unsigned(tasks), 128, 0, caller_stream>>>(plan, storage(), in, shots, error.data());
                return;
            }
        }
        if constexpr (std::is_same_v<Real, float> && !OrderedPrefix && NodeWaves)
            if (b1_launch(shots)) {
                trajectories<float, Interface, false, true, Code, 512, PerPath, CaptureWork>
                    <<<unsigned(tasks), 512, 0, caller_stream>>>(b1_plan(), storage(), in, shots, error.data());
                return;
            }
        with_task_shape([&]<int TaskThreads>() {
            trajectories<Real, Interface, OrderedPrefix, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>
                <<<unsigned(tasks), TaskThreads, 0, caller_stream>>>(plan, storage(), in, shots, error.data());
        });
    }
    template <SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool CaptureWork>
    void launch_mixed_trajectories(const std::uint8_t *in, std::size_t shots,
                                   cudaStream_t caller_stream) {
        const auto path_tasks = OrderedPrefix ? shots
            : checked_product(shots, std::size_t(plan.paths));
        const auto local = mixed_storage_view();
        if (typed_history()) {
            with_task_shape([&]<int TaskThreads>() {
                history_mixed_trajectories<Real, Interface, OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>
                    <<<unsigned(path_tasks), TaskThreads, 0, caller_stream>>>(
                        plan, local, mixed_history_view(), in, shots, error.data());
            });
            return;
        }
        with_task_shape([&]<int TaskThreads>() {
            mixed_trajectories<Real, Interface, OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>
                <<<unsigned(path_tasks), TaskThreads, 0, caller_stream>>>(plan, local, in, shots, error.data());
        });
    }
    template <bool NodeWaves, bool CaptureWork>
    void dispatch_mixed_trajectories_for_work(const std::uint8_t *in, std::size_t shots,
                                     cudaStream_t caller_stream) {
        dispatch_interface([&]<SectorInterfaceRule Interface>() {
            if (plan.prefix)
                launch_mixed_trajectories<Interface, true, NodeWaves, CaptureWork>(in, shots, caller_stream);
            else
                launch_mixed_trajectories<Interface, false, NodeWaves, CaptureWork>(in, shots, caller_stream);
        });
    }
    template <typename Code, bool NodeWaves, bool PerPath, bool CaptureWork>
    void dispatch_trajectories_for_work(const std::uint8_t *in, std::size_t shots,
                               cudaStream_t caller_stream) {
        dispatch_interface([&]<SectorInterfaceRule Interface>() {
            if (plan.prefix)
                launch_trajectories<Code, Interface, true, NodeWaves, PerPath, CaptureWork>(in, shots, caller_stream);
            else
                launch_trajectories<Code, Interface, false, NodeWaves, PerPath, CaptureWork>(in, shots, caller_stream);
        });
    }
    template <bool NodeWaves>
    void dispatch_mixed_trajectories(const std::uint8_t *in, std::size_t shots,
                                     cudaStream_t caller_stream) {
        with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            dispatch_mixed_trajectories_for_work<NodeWaves, CaptureWork>(in, shots, caller_stream);
        });
    }
    template <typename Code, bool NodeWaves, bool PerPath>
    void dispatch_trajectories(const std::uint8_t *in, std::size_t shots,
                               cudaStream_t caller_stream) {
        with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
            dispatch_trajectories_for_work<Code, NodeWaves, PerPath, CaptureWork>(in, shots, caller_stream);
        });
    }
    template <typename Code, SectorInterfaceRule Interface, bool NodeWaves, bool PerPath, bool CaptureWork>
    void launch_segmented_advance(const std::uint8_t *in, std::size_t shots,
                                  cudaStream_t caller_stream) {
        const auto paths = checked_product(shots, std::size_t(plan.paths));
        if constexpr (std::is_integral_v<Code>) if (typed_history()) {
            if constexpr (!NodeWaves)
                if (wide_launch(shots)) {
                    history_segmented_trajectories<Real, Interface, false, Code, 128, PerPath, CaptureWork>
                        <<<unsigned(paths), 128, 0, caller_stream>>>(
                            plan, storage(), segment_state(), history_view<Code>(), in, shots, error.data());
                    return;
                }
            if constexpr (std::is_same_v<Real, float> && NodeWaves)
                if (b1_launch(shots)) {
                    history_segmented_trajectories<float, Interface, true, Code, 512, PerPath, CaptureWork>
                        <<<unsigned(paths), 512, 0, caller_stream>>>(
                            b1_plan(), storage(), segment_state(), history_view<Code>(), in, shots, error.data());
                    return;
                }
            with_task_shape([&]<int TaskThreads>() {
                history_segmented_trajectories<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>
                    <<<unsigned(paths), TaskThreads, 0, caller_stream>>>(
                        plan, storage(), segment_state(), history_view<Code>(), in, shots, error.data());
            });
            return;
        }
        if constexpr (!NodeWaves) {
            if (wide_launch(shots)) {
                segmented_trajectories<Real, Interface, false, Code, 128, PerPath, CaptureWork>
                    <<<unsigned(paths), 128, 0, caller_stream>>>(
                        plan, storage(), segment_state(), in, shots, error.data());
                return;
            }
        }
        if constexpr (std::is_same_v<Real, float> && NodeWaves)
            if (b1_launch(shots)) {
                segmented_trajectories<float, Interface, true, Code, 512, PerPath, CaptureWork>
                    <<<unsigned(paths), 512, 0, caller_stream>>>(
                        b1_plan(), storage(), segment_state(), in, shots, error.data());
                return;
            }
        const auto launch_fixed = [&]<int TaskThreads>() {
            const auto kernel = segmented_entry<Code, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork>(paths, shots);
            kernel<<<unsigned(paths), TaskThreads, 0, caller_stream>>>(
                plan, storage(), segment_state(), in, shots, error.data());
        };
        with_task_shape(launch_fixed);
    }
    template <SectorInterfaceRule Interface, bool NodeWaves, bool CaptureWork>
    void launch_mixed_segmented_advance(const std::uint8_t *in, std::size_t shots,
                                        cudaStream_t caller_stream) {
        const auto paths = checked_product(shots, std::size_t(plan.paths));
        const auto local = mixed_storage_view();
        if (typed_history()) {
            with_task_shape([&]<int TaskThreads>() {
                history_mixed_segmented_trajectories<Real, Interface, NodeWaves, TaskThreads, CaptureWork>
                    <<<unsigned(paths), TaskThreads, 0, caller_stream>>>(
                        plan, local, segment_state(), mixed_history_view(), in, shots, error.data());
            });
            return;
        }
        const auto launch_fixed = [&]<int TaskThreads>() {
            mixed_segmented_trajectories<Real, Interface, NodeWaves, TaskThreads, CaptureWork>
                <<<unsigned(paths), TaskThreads, 0, caller_stream>>>(
                    plan, local, segment_state(), in, shots, error.data());
        };
        with_task_shape(launch_fixed);
    }
    template <typename Code, bool NodeWaves, bool PerPath>
    void dispatch_segmented_advance(const std::uint8_t *in, std::size_t shots,
                                    cudaStream_t caller_stream) {
        const auto advance = [&]<bool CaptureWork>() {
            dispatch_interface([&]<SectorInterfaceRule Interface>() {
                if (mixed_storage) {
                    if constexpr (integer_stores)
                        launch_mixed_segmented_advance<Interface, NodeWaves, CaptureWork>(in, shots, caller_stream);
                } else launch_segmented_advance<Code, Interface, NodeWaves, PerPath, CaptureWork>(in, shots, caller_stream);
            });
        };
        with_capture_work<NodeWaves>(advance);
    }
    template <typename Code, bool PerPath, bool Selected>
    void launch_segmented_repair(const std::uint8_t *in, std::size_t shots,
                                 int first, int count, int sector, cudaStream_t caller_stream) {
        // Stage and terminal per-path rows are canonical (shot,path).
        const auto problems = checked_product(shots, std::size_t(count));
        if (mixed_storage) {
            if constexpr (integer_stores) {
                if (typed_history())
                    prepare_history_mixed_segmented_repair<Real, Selected><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                        plan, mixed_storage_view(), segment_state(), mixed_history_view(), in, first, count, sector,
                        repair_target[sector].data(), repair_llrs[sector].data(), repair_output[sector].data(),
                        repair_ok[sector].data(), repair_active[sector].data(), repair_ok[0].data(),
                        bool(lsd[sector]) || bool(osd[sector]), error.data());
                else
                    prepare_mixed_segmented_repair<Real, Selected><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                        plan, mixed_storage_view(), segment_state(), in, first, count, sector,
                        repair_target[sector].data(), repair_llrs[sector].data(), repair_output[sector].data(),
                        repair_ok[sector].data(), repair_active[sector].data(), repair_ok[0].data(),
                        bool(lsd[sector]) || bool(osd[sector]), error.data());
            }
        } else if (typed_history()) {
            if constexpr (std::is_integral_v<Code>)
                prepare_history_segmented_repair<Real, Code, PerPath, Selected><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                    plan, storage(), segment_state(), history_view<Code>(), in, first, count, sector,
                    repair_target[sector].data(), repair_llrs[sector].data(), repair_output[sector].data(),
                    repair_ok[sector].data(), repair_active[sector].data(), repair_ok[0].data(),
                    bool(lsd[sector]) || bool(osd[sector]), error.data());
        } else
            prepare_segmented_repair<Real, Code, PerPath, Selected><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                plan, storage(), segment_state(), in, first, count, sector,
                repair_target[sector].data(), repair_llrs[sector].data(), repair_output[sector].data(),
                repair_ok[sector].data(), repair_active[sector].data(), repair_ok[0].data(),
                bool(lsd[sector]) || bool(osd[sector]), error.data());
        if constexpr (!Selected) prepare_first_stage<Code, PerPath>(in, shots, sector, caller_stream);
        solve_repair(sector, problems * (Selected ? 1 : repair_banks(sector)), caller_stream, count);
    }
    // A launch of (shot, path) cluster tasks of a per-path exchange entry.
    template <class Kernel>
    void launch_cluster_tasks(Kernel kernel, std::size_t paths, const PathExchanges<Real> &exchange,
                              const std::uint8_t *in, std::size_t shots, cudaStream_t launch_stream) {
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(unsigned(paths) * kClusterBlocks);
        config.blockDim = dim3(512);
        config.stream = launch_stream;
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = kClusterBlocks;
        attribute.val.clusterDim.y = attribute.val.clusterDim.z = 1;
        config.attrs = &attribute;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, kernel, cluster_plan(), storage(), segment_state(), exchange, in, shots,
                                 error.data()),
              "sector cluster task launch");
    }
    // One branch of a branched launch (branch_launch): the cohort's soft paths (Hard = false) or its hard paths, as
    // cluster tasks or 512-thread tasks, whichever the launch takes.
    template <bool PerPath, bool Hard>
    void launch_reweight_branch(const std::uint8_t *in, std::size_t shots, cudaStream_t launch_stream) {
        if constexpr (std::is_same_v<Real, float>) {
            const auto paths = checked_product(shots, std::size_t(plan.paths));
            const auto exchange = exchange_state();
            with_capture_work<true>([&]<bool CaptureWork>() {
                if (cluster_launch(shots)) {
                    launch_cluster_tasks(cluster_branch_reweight_trajectories<Hard, PerPath, CaptureWork>, paths,
                                         exchange, in, shots, launch_stream);
                    return;
                }
                branch_reweight_trajectories<Hard, PerPath, CaptureWork><<<unsigned(paths), 512, 0, launch_stream>>>(
                    b1_plan(), storage(), segment_state(), exchange, in, shots, error.data());
            });
        }
    }
    // A batch advance of more tasks than the device holds of the bounded exchange entry: one with `fresh`, as the call's
    // first, runs the first `fresh` paths of every shot, on a grid whose second dimension a chunk's most shots, 65,535,
    // just fill; every other one runs the slots it finds neither done nor held.
    bool launch_bounded_reweight(int fresh, const PathExchanges<Real> &exchange, const std::uint8_t *in,
                                 std::size_t shots, cudaStream_t caller_stream) {
        if constexpr (std::is_same_v<Real, float>) {
            const auto slots = checked_product(shots, std::size_t(plan.paths));
            if (launch_info.bounded_exchange_tasks && slots > launch_info.bounded_exchange_tasks) {
                const SlotList list = fresh ? SlotList{} : list_slots(nullptr, slots, caller_stream);
                const auto launch = [&]<class Exchange>(const Exchange &records) {
                    if (fresh)
                        bounded_reweight_trajectories<float, Exchange><<<dim3(unsigned(fresh), unsigned(shots)), 128, 0,
                            caller_stream>>>(plan, storage(), segment_state(), records, in, error.data());
                    else
                        listed_reweight_trajectories<float, Exchange><<<
                            unsigned(launch_info.multiprocessors) * kBoundedReweightBlocks<Exchange>, 128, 0,
                            caller_stream>>>(plan, storage(), segment_state(), records, in, list, error.data());
                };
                // A launch of a few waves waits for its last tasks, and more blocks a multiprocessor make those longer.
                if (three_visits && slots > 4 * launch_info.bounded_exchange_tasks)
                    launch(ThreeVisitExchanges<float>{exchange});
                else if (plain_exchanges) launch(PlainPathExchanges<float>{exchange});
                else launch(exchange);
                return true;
            }
        }
        return false;
    }
    // One advance of a per-path exchange launch: reweight_trajectories at the configured shape, or the wide form.
    template <bool PerPath>
    void launch_reweight_advance(const std::uint8_t *in, std::size_t shots, int fresh, cudaStream_t caller_stream) {
        const auto paths = checked_product(shots, std::size_t(plan.paths));
        const auto exchange = exchange_state();
        const auto advance = [&]<bool NodeWaves, bool Preempt>() {
            with_capture_work<NodeWaves>([&]<bool CaptureWork>() {
                dispatch_interface([&]<SectorInterfaceRule Interface>() {
                    if constexpr (!NodeWaves)
                        if (wide_launch(shots)) {
                            reweight_trajectories<Real, Interface, false, 128, PerPath, false, Preempt>
                                <<<unsigned(paths), 128, 0, caller_stream>>>(
                                    plan, storage(), segment_state(), exchange, in, shots, error.data());
                            return;
                        }
                    if constexpr (std::is_same_v<Real, float> && NodeWaves && !Preempt && Interface == ExactLaneInterface)
                        if (cluster_launch(shots)) {
                            launch_cluster_tasks(cluster_reweight_trajectories<float, ExactLaneInterface, PerPath,
                                                                               CaptureWork>,
                                                 paths, exchange, in, shots, caller_stream);
                            return;
                        }
                    if constexpr (std::is_same_v<Real, float> && NodeWaves)
                        if (b1_launch(shots)) {
                            reweight_trajectories<float, Interface, true, 512, PerPath, CaptureWork, Preempt>
                                <<<unsigned(paths), 512, 0, caller_stream>>>(
                                    b1_plan(), storage(), segment_state(), exchange, in, shots, error.data());
                            return;
                        }
                    if constexpr (NodeWaves && !Preempt && !PerPath && !CaptureWork && Interface == ExactLaneInterface)
                        if (launch_bounded_reweight(fresh, exchange, in, shots, caller_stream)) return;
                    with_task_shape([&]<int TaskThreads>() {
                        reweight_trajectories<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork, Preempt>
                            <<<unsigned(paths), TaskThreads, 0, caller_stream>>>(
                                plan, storage(), segment_state(), exchange, in, shots, error.data());
                    });
                });
            });
        };
        const bool waves = options.node_lane_mode == SectorNodeLaneMode::Force;
        if constexpr (std::is_same_v<Real, float>)
            if (preempt_vertical) {
                if (waves) advance.template operator()<true, true>();
                else advance.template operator()<false, true>();
                return;
            }
        if (waves) advance.template operator()<true, false>();
        else advance.template operator()<false, false>();
    }
    // A stage's auxiliary solves of `sector`: every hard path paused before a visit consuming its row.
    template <bool PerPath>
    void launch_auxiliary_repair(const std::uint8_t *in, std::size_t shots, int sector, cudaStream_t caller_stream) {
        const auto problems = checked_product(shots, std::size_t(plan.paths));
        prepare_auxiliary_repair<Real, PerPath><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
            plan, storage(), segment_state(), in, sector, repair_target[sector].data(), repair_llrs[sector].data(),
            repair_output[sector].data(), repair_ok[sector].data(), repair_active[sector].data(),
            bool(lsd[sector]) || bool(osd[sector]), error.data());
        solve_repair(sector, problems, caller_stream);
    }
    // A plan of more entries has tasks that are long beside the start of a launch and an empty block.
    static constexpr int kLongTaskEntries = 20000;
    bool long_tasks() const { return plan.sector[0].edges + plan.sector[1].edges > kLongTaskEntries; }
    // The paths of a launch's first part where the votes split it (launch_segmented_local), else 0. The second part waits
    // for its own slowest task, so the paths that it may spare have to fill the device several times over. With long
    // tasks a host call counts the paths that it does spare (left_open), and those have to fill the device twice. A
    // branched launch starts its soft paths once, on the side stream, so it runs every path in one part.
    int voting_paths(std::size_t shots) const {
        const auto held = launch_info.bounded_exchange_tasks ? launch_info.bounded_exchange_tasks : wide_capacity;
        const int votes = segmented() && !branch_launch(shots) ? options.commit_votes : 0;
        if (votes <= 0 || votes >= plan.paths || !held) return 0;
        const auto others = double(shots) * (plan.paths - votes);
        const bool pays = left_open < 0 ? others > 8.0 * held : others * (1 - left_open) > 2.0 * held;
        return pays ? votes : 0;
    }
    // The share of its shots that the first part of the last split host launch left open, 0 before the first one; negative
    // where no host call counts it.
    double left_open = -1;
    std::array<int, 2> first_part{};  // voting_paths of the launch in each transport slot
    void count_left_open(const SectorResult *shot, std::size_t shots, int first) {
        if (!first || left_open < 0) return;
        left_open = double(std::count_if(shot, shot + shots, [&](const auto &r) { return r.paths_started > first; })) / shots;
    }
    // The paths of every shot that the second part of a split launch starts on the grid, where a done or held one ends at
    // once; 0 lists those left. A path from the list keeps more of its addresses in memory (listed_reweight_trajectories),
    // which costs a share of its work, and that is more than the empty blocks where the tasks are long.
    int second_part() const { return long_tasks() ? plan.paths : 0; }
    // The votes a shot needs, negative where they have to be a lead (voted_paths).
    int votes() const { return options.commit_columns.empty() ? -options.commit_votes : options.commit_votes; }
    void launch_hold(std::size_t shots, int first, cudaStream_t caller_stream) {
        const auto slots = checked_product(shots, std::size_t(plan.paths));
        hold_paths<<<unsigned(std::min<std::size_t>((slots + 255) / 256, 1024)), 256, 0, caller_stream>>>(
            path_results.data(), segment_flags.data(), plan.paths, first, slots);
        check(cudaGetLastError(), "hold sector paths");
    }
    // The votes on the commits (SectorOptions::commit_votes) of the paths that ran in one part of a launch in two.
    void launch_votes(std::size_t shots, int ran, cudaStream_t caller_stream) {
        count_votes<Real><<<unsigned(shots), 32, 0, caller_stream>>>(plan, storage(), segment_flags.data(), votes(), ran, shots);
        check(cudaGetLastError(), "count sector votes");
    }
    template <typename Code, bool PerPath>
    void launch_segmented_local(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        // A branched launch (branch_launch): the soft paths' advance runs on the side stream while the hard paths'
        // advances and auxiliary solves run on the caller's, joined before the terminal chain. No path reads
        // another's state while it runs, and the solver I/O belongs to the hard branch until the join.
        // prepare_auxiliary_repair reads every slot's segment flags while soft paths run, which is harmless: a soft
        // path never sets Pending. An error on either branch fails the call as in the serial launch.
        const bool fork = branch_launch(shots) && branch_streams();
        // Order the side branch before the caller's stream on an early exit as well, so a drain of the caller's
        // stream waits for it and an interrupted graph capture leaves no unjoined branch.
        struct Join {
            cudaEvent_t done; cudaStream_t side, main; bool active = false, recorded = false, joined = false;
            void record() {
                check(cudaEventRecord(done, side), "sector join");
                recorded = true;
            }
            void operator()() {
                if (!active || joined) return;
                joined = true;
                if (!recorded) record();
                check(cudaStreamWaitEvent(main, done), "sector join wait");
            }
            ~Join() { if (active && !joined) try { (*this)(); } catch (...) {} }
        } join{join_event, side_stream, caller_stream};
        if (fork) {
            check(cudaMemsetAsync(storage().repair_count, 0, shots * sizeof(int), caller_stream), "sector fork reset");
            check(cudaEventRecord(fork_event, caller_stream), "sector fork");
            check(cudaStreamWaitEvent(side_stream, fork_event), "sector fork wait");
            join.active = true;
            launch_reweight_branch<PerPath, false>(in, shots, side_stream);
            join.record();
        }
        const auto advance = [&](int fresh) {
            if (fork) launch_reweight_branch<PerPath, true>(in, shots, caller_stream);
            else if (exchange_route())
                launch_reweight_advance<PerPath>(in, shots, fresh, caller_stream);
            else if (options.node_lane_mode == SectorNodeLaneMode::Force)
                dispatch_segmented_advance<Code, true, PerPath>(in, shots, caller_stream);
            else dispatch_segmented_advance<Code, false, PerPath>(in, shots, caller_stream);
        };
        // `fresh`: the paths of every shot whose first advance runs on the grid; 0 where it takes the slots left from a list.
        const auto run = [&](int fresh) {
            advance(fresh);
            // After advance k every live path is paused on its k-th visit (a per-path exchange launch: a hard path
            // on its k-th visit consuming a sector with a solver) or done, so a sector no path pauses on has no
            // pending problem and keeps the solver I/O of an earlier stage. That is safe: a resume reads that I/O
            // only for its own pending visit's sector (or source sector), and the terminal chain below rewrites both.
            for (std::size_t stage = 0; stage < stage_sectors.size(); ++stage) {
                for (int sector = 0; sector < 2; ++sector)
                    if (stage_sectors[stage] >> sector & 1U) {
                        if (exchange_route()) launch_auxiliary_repair<PerPath>(in, shots, sector, caller_stream);
                        else launch_segmented_repair<Code, PerPath, true>(in, shots, 0, plan.paths, sector, caller_stream);
                    }
                advance(0);
            }
        };
        // commit_votes: a large launch (voting_paths) runs as many paths as there are votes on every shot first and the
        // others on the shots those do not settle; a smaller one runs every path at once, and its repair and its selection
        // leave out the paths behind the settling one (Plan::votes). The answers are the same.
        const int first = voting_paths(shots);
        if (first) launch_hold(shots, first, caller_stream);
        run(first ? first : plan.paths);
        join();
        if (first) {
            launch_votes(shots, first, caller_stream);
            run(second_part());
            launch_votes(shots, plan.paths, caller_stream);
        }
        // A per-path exchange launch may run without repair.
        if (options.repair == SectorRepair::None) return;
        // The final advance drained every pending selected publication before
        // the terminal repair reuses its solver I/O prefix.
        if (sector_detail::sector_row_repair(options)) {
            if (mixed_storage) {
                if constexpr (integer_stores) launch_mixed_rows(in, shots, caller_stream);
            } else launch_uniform_rows<Code, PerPath>(in, shots, caller_stream);
            return;
        }
        const auto problems = checked_product(shots, std::size_t(plan.paths));
        for (int sector = 0; sector < 2; ++sector)
            if (repairs(sector))
                launch_segmented_repair<Code, PerPath, false>(in, shots, 0, plan.paths, sector, caller_stream);
        finish_repairs(storage(), in, problems, 0, plan.paths, caller_stream);
        finish_first_stage(in, shots, caller_stream);
    }
    // Plan::first_stage: the saved checkpoint-0 states of the shots no path's BP proved, a second bank of the
    // proof sector's solver I/O after the terminal problems, solved in the same call; their lift into each path's
    // slot follows the terminal one's (finish_first_stage). The joint repair takes them from the bank (take_starts).
    // Under a round-minimum history the final frame proves and seeds the repair and the saved frame supplies its
    // LLRs, as save_first_stage reads them: a typed history reaches that frame through its sidecar, a floating one
    // through the history slot.
    Storage<Real> first_stage_view() {
        auto view = storage();
        const bool history = options.llr_history == LlrHistoryMode::RoundMinimum;
        view.posterior[plan.proof_sector] = history ? stage0_final.data() : stage0_post.data();
        view.history[plan.proof_sector] = history && !typed_history() ? reinterpret_cast<Real *>(stage0_post.data()) : nullptr;
        view.stage0_select = stage0_saved.data();
        return view;
    }
    template <typename Code, bool PerPath>
    void prepare_first_stage(const std::uint8_t *in, std::size_t shots, int s, cudaStream_t caller_stream) {
        if (!plan.first_stage || s != plan.proof_sector) return;
        const auto problems = checked_product(shots, std::size_t(plan.paths));
        const auto &g = plan.sector[s];
        if constexpr (std::is_integral_v<Code>) if (typed_history()) {
            prepare_history_repair<Real, Code, PerPath><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                plan, first_stage_view(), history_view<Code>(), in, 0, plan.paths, s,
                repair_target[s].data() + problems * std::size_t(g.rows),
                repair_llrs[s].data() + problems * std::size_t(g.columns),
                repair_output[s].data() + problems * std::size_t(g.columns), repair_ok[s].data() + problems,
                repair_active[s].data() + problems, repair_ok[0].data(), bool(lsd[s]) || bool(osd[s]));
            return;
        }
        prepare_repair<Real, Code, PerPath><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
            plan, first_stage_view(), in, 0, plan.paths, s, repair_target[s].data() + problems * std::size_t(g.rows),
            repair_llrs[s].data() + problems * std::size_t(g.columns),
            repair_output[s].data() + problems * std::size_t(g.columns), repair_ok[s].data() + problems,
            repair_active[s].data() + problems, repair_ok[0].data(), bool(lsd[s]) || bool(osd[s]));
    }
    void finish_first_stage(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        if (!plan.first_stage || plan.joint) return;
        const auto problems = checked_product(shots, std::size_t(plan.paths));
        finish_repairs(first_stage_view(), in, problems, 0, plan.paths, caller_stream, problems);
    }
    template <typename Code, bool PerPath>
    void launch_uniform_rows(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        launch_rows(storage(), in, shots, caller_stream, [&](int s, std::size_t problems, bool first_two,
                                                             bool solver) {
            if constexpr (std::is_integral_v<Code>) if (typed_history()) {
                gather_history_rows<Real, Code, PerPath><<<unsigned(problems), 32, 0, caller_stream>>>(
                    plan, storage(), history_view<Code>(), in, shots, s, first_two,
                    repair_target[s].data(), repair_llrs[s].data(), repair_output[s].data(),
                    repair_ok[s].data(), repair_active[s].data(), repair_ok[0].data(), solver);
                return;
            }
            gather_rows<Real, Code, PerPath><<<unsigned(problems), 32, 0, caller_stream>>>(
                plan, storage(), in, shots, s, first_two, repair_target[s].data(), repair_llrs[s].data(),
                repair_output[s].data(), repair_ok[s].data(), repair_active[s].data(), repair_ok[0].data(), solver);
        });
    }
    void launch_mixed_rows(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        // Mixed cohorts are the float32 owner's alone.
        if constexpr (integer_stores) {
            const auto mixed = mixed_storage_view();
            launch_rows(mixed.common, in, shots, caller_stream, [&](int s, std::size_t problems, bool first_two,
                                                                    bool solver) {
                if (typed_history()) {
                    gather_history_mixed_rows<Real><<<unsigned(problems), 32, 0, caller_stream>>>(
                        plan, mixed, mixed_history_view(), in, shots, s, first_two,
                        repair_target[s].data(), repair_llrs[s].data(), repair_output[s].data(),
                        repair_ok[s].data(), repair_active[s].data(), repair_ok[0].data(), solver);
                    return;
                }
                gather_mixed_rows<Real><<<unsigned(problems), 32, 0, caller_stream>>>(
                    plan, mixed, in, shots, s, first_two, repair_target[s].data(), repair_llrs[s].data(),
                    repair_output[s].data(), repair_ok[s].data(), repair_active[s].data(), repair_ok[0].data(), solver);
            });
        }
    }
    template <typename Code, bool PerPath>
    void launch_local_policy(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        if (segmented()) {
            launch_segmented_local<Code, PerPath>(in, shots, caller_stream);
            return;
        }
        // Path zero initialises each shot's repair counter. The following
        // kernel boundary precedes every repair read/write, so no reset kernel
        // or cross-block coordination is needed.
        if (options.node_lane_mode == SectorNodeLaneMode::Force)
            dispatch_trajectories<Code, true, PerPath>(in, shots, caller_stream);
        else dispatch_trajectories<Code, false, PerPath>(in, shots, caller_stream);
        if (options.repair == SectorRepair::None)
            return;
        if (sector_detail::sector_row_repair(options)) {
            launch_uniform_rows<Code, PerPath>(in, shots, caller_stream);
            return;
        }
        // The per-path repair: one chain whose problems are every (shot, path), each sector's solved in one
        // solver call.
        const auto problems = checked_product(shots, std::size_t(plan.paths));
        for (int s = 0; s < 2; ++s) {
            if (!repairs(s)) continue;
            if (typed_history()) {
                if constexpr (std::is_integral_v<Code>)
                    prepare_history_repair<Real, Code, PerPath><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                        plan, storage(), history_view<Code>(), in, 0, plan.paths, s, repair_target[s].data(),
                        repair_llrs[s].data(), repair_output[s].data(), repair_ok[s].data(),
                        repair_active[s].data(), repair_ok[0].data(), bool(lsd[s]) || bool(osd[s]));
            } else
                prepare_repair<Real, Code, PerPath><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                    plan, storage(), in, 0, plan.paths, s, repair_target[s].data(),
                    repair_llrs[s].data(), repair_output[s].data(), repair_ok[s].data(),
                    repair_active[s].data(), repair_ok[0].data(), bool(lsd[s]) || bool(osd[s]));
            prepare_first_stage<Code, PerPath>(in, shots, s, caller_stream);
            solve_repair(s, problems * repair_banks(s), caller_stream);
        }
        finish_repairs(storage(), in, problems, 0, plan.paths, caller_stream);
        finish_first_stage(in, shots, caller_stream);
    }
    template <typename Code>
    void launch_local(const std::uint8_t *in, std::size_t shots, cudaStream_t caller_stream) {
        if (plan.path_numerics) launch_local_policy<Code, true>(in, shots, caller_stream);
        else launch_local_policy<Code, false>(in, shots, caller_stream);
    }
    void launch_mixed_local(const std::uint8_t *in, std::size_t shots,
                            cudaStream_t caller_stream) {
        // Mixed cohorts are the float32 owner's alone.
        if constexpr (integer_stores) {
            if (segmented()) {
                launch_segmented_local<Real, false>(in, shots, caller_stream);
                return;
            }
            if (options.node_lane_mode == SectorNodeLaneMode::Force)
                dispatch_mixed_trajectories<true>(in, shots, caller_stream);
            else
                dispatch_mixed_trajectories<false>(in, shots, caller_stream);
            if (options.repair == SectorRepair::None)
                return;
            if (sector_detail::sector_row_repair(options)) {
                launch_mixed_rows(in, shots, caller_stream);
                return;
            }
            const auto mixed = mixed_storage_view();
            const auto problems = checked_product(shots, std::size_t(plan.paths));
            for (int sector = 0; sector < 2; ++sector) {
                if (!repairs(sector)) continue;
                if (typed_history())
                    prepare_history_mixed_repair<Real><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                        plan, mixed, mixed_history_view(), in, sector, repair_target[sector].data(), repair_llrs[sector].data(),
                        repair_output[sector].data(), repair_ok[sector].data(), repair_active[sector].data(),
                        repair_ok[0].data(), bool(lsd[sector]) || bool(osd[sector]));
                else
                    prepare_mixed_every_repair<Real><<<unsigned(problems), prepare_threads(problems), 0, caller_stream>>>(
                        plan, mixed, in, sector, repair_target[sector].data(), repair_llrs[sector].data(),
                        repair_output[sector].data(), repair_ok[sector].data(), repair_active[sector].data(),
                        repair_ok[0].data(), bool(lsd[sector]) || bool(osd[sector]));
                solve_repair(sector, problems, caller_stream);
            }
            finish_repairs(mixed.common, in, problems, 0, plan.paths, caller_stream);
        }
    }
    // The per-call resets of the state a call's kernels count into.
    void reset_converged_counts(std::size_t shots, cudaStream_t caller_stream) {
        // Plan::arrival reads the lower paths' convergence checkpoints while they run: no slot may hold a
        // previous call's (0x7f bytes are no checkpoint). A task that runs a shot's paths in turn clears them itself.
        if (plan.arrival && !plan.prefix)
            check(cudaMemsetAsync(path_conv.data(), 0x7f, checked_product(checked_product(shots, std::size_t(plan.paths)),
                      sizeof(int)), caller_stream), "reset sector path convergence");
        if (plan.first_stage)
            check(cudaMemsetAsync(stage0_saved.data(), 0, checked_product(shots, std::size_t(plan.paths)), caller_stream),
                  "reset sector first-stage states");
        if (plan.correction_limit)
            check(cudaMemsetAsync(conv_count.data(), 0,
                      checked_product(checked_product(shots, std::size_t(plan.checkpoints)), sizeof(int)),
                      caller_stream), "reset sector converged paths");
        if (refine_counts())
            check(cudaMemsetAsync(refine_shots.data(), 0, checked_product(shots, sizeof(unsigned)), caller_stream),
                  "reset sector refinement shots");
        if (refine_reset_in_launch)
            check(cudaMemsetAsync(refine_totals.data(), 0, kRefineWords * sizeof(unsigned long long), caller_stream),
                  "reset sector refinement counts");
    }
    void reset_slot_state(std::size_t shots, cudaStream_t caller_stream) {
        check(cudaMemsetAsync(error.data(), 0, sizeof(int), caller_stream), "reset sector error");
        if (plan.joint)
            check(cudaMemsetAsync(joint_count.data(), 0, sizeof(unsigned), caller_stream), "reset opened sector shots");
        if (segmented())
            check(cudaMemsetAsync(segment_flags.data(), 0,
                      checked_product(checked_product(shots, std::size_t(plan.paths)), sizeof(unsigned)),
                      caller_stream), "reset selected sector state");
        if (plan.first_path && !prefix_launch(shots))
            check(cudaMemsetAsync(lowest_valid.data(), 0x7f, checked_product(shots, sizeof(int)), caller_stream),
                  "reset sector proved paths");
    }
    void reset_call_state(std::size_t shots, cudaStream_t caller_stream) {
        reset_slot_state(shots, caller_stream);
        reset_converged_counts(shots, caller_stream);
    }
    // `lean`: finalise resets the call state for the next lean call. `joined`: the host joins the launch and gathers the
    // shots that it opened for the joint repair (gather_opened); every other launch repairs them at once.
    void launch(const std::uint8_t *in, std::uint8_t *out, SectorResult *result, std::size_t shots,
                cudaStream_t caller_stream, bool logical, int *packed_error = nullptr, bool lean = false, bool joined = false) {
        plan.prefix = prefix_launch(shots);
        plan.votes = voting_paths(shots) ? 0 : votes();  // a launch in two parts counts them after each (launch_votes)
        launch_shots = shots;
        if (!lean) {
            call_state_clean = false;
            reset_call_state(shots, caller_stream);
        } else reset_converged_counts(shots, caller_stream);
        if constexpr (integer_stores) {
            if (mixed_storage)
                launch_mixed_local(in, shots, caller_stream);
            else if (sector_path_message_precision(options, 0) == SerialEnsembleMessagePrecision::Int16)
                launch_local<std::int16_t>(in, shots, caller_stream);
            else if (sector_path_message_precision(options, 0) == SerialEnsembleMessagePrecision::Int8)
                launch_local<std::int8_t>(in, shots, caller_stream);
            else launch_local<Real>(in, shots, caller_stream);
        } else launch_local<Real>(in, shots, caller_stream);
        // A launch of fewer shots than multiprocessors finalises each shot on a 256-thread CTA (finalise).
        const unsigned threads = shots < std::size_t(launch_info.multiprocessors) ? 256 : 32;
        auto *flags = segmented() ? segment_flags.data() : nullptr;
        const auto finish = [&]<bool CaptureWork, bool Votes>() {
            if (lean)
                finalise<Real, CaptureWork, true, Votes><<<unsigned(shots), threads, 0, caller_stream>>>(
                    repaired_plan(), storage(), shots, out, result, logical, error.data(), packed_error, flags);
            else
                finalise<Real, CaptureWork, false, Votes><<<unsigned(shots), threads, 0, caller_stream>>>(
                    repaired_plan(), storage(), shots, out, result, logical, error.data(), packed_error);
        };
        const bool work = execution.collect_statistics && options.node_lane_mode == SectorNodeLaneMode::Force;
        if (plan.votes) work ? finish.template operator()<true, true>() : finish.template operator()<false, true>();
        else work ? finish.template operator()<true, false>() : finish.template operator()<false, false>();
        check(cudaGetLastError(), "launch sector trajectories");
        if (!plan.joint) return;
        const auto j = joint_launch(in, out, result, shots, packed_error);
        open_joint(j, caller_stream);
        if (joined) return;
        take_starts(j, 0, 0, shots, caller_stream);
        launch_joint(j, shots, caller_stream);
    }
    void transfer(std::size_t slot_index, std::size_t shots, bool logical, bool streamed) {
        const auto layout = result_layout(shots, std::size_t(logical ? plan.observables : plan.inputs));
        auto &slot = transport.slots[slot_index];
        auto *mapped = slot.pinned_result.device_data(layout.bytes);
        auto *packed = mapped ? mapped : slot.result.data();
        if (!streamed)
            slot.input.upload(slot.pinned_input.data(), shots * std::size_t(plan.detectors), stream);
        launch(slot.input.data(), packed + layout.output, reinterpret_cast<SectorResult *>(packed),
               shots, stream, logical, reinterpret_cast<int *>(packed + layout.error), lean_call, !streamed);
        if (!streamed && !mapped)
            slot.result.download(slot.pinned_result.data(), layout.bytes, stream);
    }
    void execute(std::size_t slot, std::size_t shots, bool logical, bool streamed) {
        const int first = first_part[slot] = voting_paths(shots);
        if (!execution.use_cuda_graph) {
            transfer(slot, shots, logical, streamed);
            return;
        }
        const std::size_t cached = graph_capacity();
        for (std::size_t i = 0; i < cached; ++i) {
            auto &entry = cache[i];
            if (entry.executable && entry.shots == shots && entry.logical == logical &&
                entry.slot == slot && entry.streamed == streamed && entry.lean == lean_call &&
                entry.first == first && entry.refine_reset == refine_reset_in_launch) {
                check(cudaGraphLaunch(entry.executable, stream), "replay sector graph");
                entry.age = ++age;
                ++launches;
                return;
            }
        }
        // Allocations precede capture; no warm inference is needed by these
        // kernels. Capture records commands, then this call executes once.
        auto &entry =
            *std::min_element(cache.begin(), cache.begin() + cached,
                              [](const Cache &a, const Cache &b) { return a.age < b.age; });
        entry.clear();
        capture_graph(stream, entry, [&] { transfer(slot, shots, logical, streamed); },
                      "capture sector graph", "finish sector capture", "instantiate sector graph");
        entry.shots = shots;
        entry.logical = logical;
        entry.slot = slot;
        entry.streamed = streamed;
        entry.lean = lean_call;
        entry.first = first;
        entry.refine_reset = refine_reset_in_launch;
        entry.age = ++age;
        ++captures;
        check(cudaGraphLaunch(entry.executable, stream), "launch captured sector graph");
        ++launches;
    }
