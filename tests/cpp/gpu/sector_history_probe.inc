// Private owner fixtures for the independently compiled typed-history probes.
// Keep access to workspace ownership here; device probe bodies and launch stubs
// live in sector_history_probe.cuh and sector_history_probe.cu.
#include "sector_history_probe.cuh"

struct SectorHistoryProbe {
    static void require(bool condition, const char *message) {
        if (!condition) throw std::runtime_error(message);
    }
    template <typename Code, int Width> static void generations() {
        constexpr int columns = 35;
        Buffer<Code> x, z, post, saved, reads;
        Buffer<int> nx, nz, count;
        x.reserve(columns); z.reserve(columns); post.reserve(columns); saved.reserve(columns);
        reads.reserve(3 * columns); nx.reserve(1); nz.reserve(1); count.reserve(2);
        VisitHistoryView<Code> view{x.data(), z.data(), nx.data(), nz.data()};
        history_generation_probe<Code, Width><<<1, Width>>>(view, post.data(), saved.data(), reads.data(), count.data());
        check(cudaGetLastError(), "history generation probe");
        std::vector<Code> got(3 * columns), snapshot(columns);
        std::array<int, 2> completed{};
        reads.download(got.data(), got.size(), nullptr);
        saved.download(snapshot.data(), snapshot.size(), nullptr);
        count.download(completed.data(), completed.size(), nullptr);
        check(cudaDeviceSynchronize(), "history generation join");
        require(completed[0] == 2 && completed[1] == 0, "history completed count crosses installations");
        if constexpr (std::is_floating_point_v<Code>)
            require(std::signbit(snapshot[3]) && !std::signbit(snapshot[10]),
                    "an equal signed zero replaces the earlier history value");
        for (int c = 0; c < columns; ++c) {
            require(got[c] == Code(c % 7 - 3), "zero-iteration repair reads a poisoned history plane");
            require(snapshot[c] == got[c], "a later visit overwrites the checkpoint snapshot");
            require(got[columns + c] == Code(c % 7 + 10), "zero-iteration second install reads stale history");
            const Code expected = c % 4 == 0 ? Code(-std::numeric_limits<Code>::max())
                : c % 4 == 2 ? Code(0) : Code(c % 7 + 10);
            require(got[2 * columns + c] == expected, "signed history minimum differs at an endpoint or tie");
        }
    }
    static std::shared_ptr<SectorModel> model(std::span<const double> probabilities = {}) {
        SectorModelInput input;
        input.detector_count = 6; input.observable_count = 1;
        input.detector_sector = {0, 0, 0, 1, 1, 1};
        input.parent_det_ptr = {0}; input.parent_obs_ptr = {0};
        const std::vector<std::vector<int>> supports = {
            {0, 3}, {1, 4}, {2, 5}, {0, 1, 3, 4}, {1, 2, 4, 5}, {0, 2, 3, 5},
            {0}, {1}, {2}, {3}, {4}, {5}, {0, 1, 2, 3, 4, 5}};
        for (std::size_t j = 0; j < supports.size(); ++j) {
            input.probabilities.push_back(probabilities.empty() ? (j % 5 == 0 ? .6 : .02 + .015 * j) : probabilities[j]);
            input.parent_det_ind.insert(input.parent_det_ind.end(), supports[j].begin(), supports[j].end());
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            // An observable that factors through sector zero's first local check.
            if (std::find(supports[j].begin(), supports[j].end(), 0) != supports[j].end()) input.parent_obs_ind.push_back(0);
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
        }
        return std::make_shared<SectorModel>(std::move(input));
    }
    template <typename Real>
    static SectorOptions<Real> literal_options(const SectorOptions<Real>& options,
            const std::vector<std::vector<int>>& orders, int path, bool repair = false) {
        auto local = options;
        local.paths = 1;
        local.message_frac_bits = options.path_message_frac_bits.empty() ? options.message_frac_bits
            : options.path_message_frac_bits[static_cast<std::size_t>(path)];
        local.path_message_frac_bits.clear();
        if (!options.path_min_sum_normalizations.empty())
            local.min_sum_normalization = options.path_min_sum_normalizations[static_cast<std::size_t>(path)];
        local.path_min_sum_normalizations.clear();
        local.explicit_orders = {orders[std::size_t(2 * path)], orders[std::size_t(2 * path + 1)]};
        local.explicit_axes = {sector_path_axis(options, path, 0), sector_path_axis(options, path, 1)};
        local.path_axes.clear(); local.layered = false;
        if (!repair) local.repair = SectorRepair::None;
        return local;
    }
    template <typename Real, SectorInterfaceRule Interface, typename Code, int Width> static void trajectory(bool vertical, int fraction, bool early = false) {
        constexpr int shots = 16;
        auto m = model();
        SectorOptions<Real> options;
        options.message_precision = sizeof(Code) == 1 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        options.message_frac_bits = fraction;
        options.paths = 2; options.passes = 4; options.iterations_per_sector = 3;
        options.iterations_per_pass = {3, 1, 2, 1};
        options.direction = SectorDirection::XFirst;
        options.stop_at_first_valid = false; options.stop_at_first_valid_path = false;
        options.local_check_interval = early ? 1 : 0; options.layered = false;
        options.interface_rule = Interface == SectorInterfaceRule::MinSum ? Interface : SectorInterfaceRule::Exact;
        options.exact_math = Interface == ExactLaneInterface ? SectorExactMath::Lane : SectorExactMath::Double;
        options.node_lane_mode = Interface == SectorInterfaceRule::MinSum ? SectorNodeLaneMode::Off : SectorNodeLaneMode::Force;
        options.axis = vertical ? SectorAxis::Vertical : SectorAxis::Horizontal;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        options.path_message_frac_bits = {fraction, sizeof(Code) == 1 ? (fraction + 1) % 4 : (fraction == 8 ? 5 : fraction + 1)};
        options.path_min_sum_normalizations = {.75f, .875f};
        SectorExecution execution;
        execution.cooperative_threads = Width; execution.chunk_shots = shots; execution.use_cuda_graph = false;
        SectorDecoderT<Real> owner(m, options, execution);
        auto &p = *owner.impl_;
        p.reserve(shots);
        auto final_options = options;
        final_options.llr_history = LlrHistoryMode::Final;
        SectorDecoderT<Real> final_owner(m, final_options, execution);
        final_owner.impl_->reserve(shots);
        const auto added = std::size_t(shots * options.paths) *
            (std::size_t(p.plan.sector[0].columns + p.plan.sector[1].columns) * sizeof(Code) + 2 * sizeof(int));
        require(owner.device_workspace_bytes() == final_owner.device_workspace_bytes() + added,
                "typed history workspace readback omits or double-counts its planes or counts");
        const auto before = p.template history_view<Code>();
        p.reserve(1);
        const auto after = p.template history_view<Code>();
        require(before.x == after.x && before.z == after.z && before.completed_x == after.completed_x &&
                before.completed_z == after.completed_z, "warm history reuse reallocates its sidecar");
        // A zero-work generation is a private reader invariant; public visit
        // budgets require positive entries. The trace installs the same prior
        // through the real body with its final visit's iteration allowance zero.
        Buffer<SectorPassPlan::Visit> schedule;
        std::vector<SectorPassPlan::Visit> visits_for_probe;
        for (int path = 0; path < options.paths; ++path) {
            const auto& path_visits = p.passes->visits(path);
            visits_for_probe.insert(visits_for_probe.end(), path_visits.begin(), path_visits.end());
            visits_for_probe.back().iterations = 0;
        }
        schedule.upload(visits_for_probe.data(), visits_for_probe.size(), p.stream);
        p.plan.schedule = schedule.data();
        options.iterations_per_pass.back() = 0;
        const auto slots = std::size_t(shots * options.paths);
        const int columns = std::max(p.plan.sector[0].columns, p.plan.sector[1].columns);
        const int visits = 4, iterations = 3;
        Buffer<Code> posts, folds;
        Buffer<int> completed, fold_counts;
        Buffer<std::uint8_t> input;
        std::vector<std::uint8_t> targets(std::size_t(shots * p.plan.detectors));
        for (int shot = 0; shot < shots; ++shot) for (int d = 0; d < p.plan.detectors; ++d)
            targets[shot * p.plan.detectors + d] = std::uint8_t(((37U * shot + 13U) >> d) & 1U);
        std::vector<sector_multipass_reference::HistoryTrace> literal(slots);
        for (std::size_t slot = 0; slot < slots; ++slot) {
            const auto local = literal_options(options, p.host_orders, int(slot % options.paths));
            const auto target = std::span<const std::uint8_t>(targets).subspan(
                (slot / options.paths) * p.plan.detectors, p.plan.detectors);
            (void)sector_multipass_reference::run<Code>(*m, local, target, nullptr, true, false, &literal[slot]);
        }
        input.upload(targets.data(), targets.size(), p.stream);
        posts.reserve(slots * visits * iterations * columns); folds.reserve(posts.capacity());
        completed.reserve(slots * visits); fold_counts.reserve(slots * visits * iterations);
        check(cudaMemsetAsync(completed.data(), 0, slots * visits * sizeof(int), p.stream), "history trace counts");
        check(cudaMemsetAsync(p.error.data(), 0, sizeof(int), p.stream), "history trace error");
        HistoryTraceView<Code> trace;
        static_cast<VisitHistoryView<Code>&>(trace) = p.template history_view<Code>();
        trace.post_trace = posts.data(); trace.fold_trace = folds.data(); trace.completed_trace = completed.data();
        trace.fold_counts = fold_counts.data();
        trace.visit_count = visits; trace.max_iterations = iterations; trace.stride = columns;
        history_trajectory_trace<Real, Interface, Code, Width><<<unsigned(slots), Width, 0, p.stream>>>(
            p.plan, p.storage(), trace, input.data(), p.error.data());
        check(cudaGetLastError(), "history trajectory trace");
        std::vector<SectorResult> path_results(slots);
        p.path_results.download(path_results.data(), slots, p.stream);
        std::vector<int> counts(slots * visits);
        completed.download(counts.data(), counts.size(), p.stream);
        check(cudaStreamSynchronize(p.stream), "history trace counts join");
        // Download only published rows; the unused tail is deliberately uninitialised.
        std::vector<Code> last(columns), current(columns), held(columns);
        std::vector<Code> expected_x(slots * p.plan.sector[0].columns);
        int shortened = 0;
        for (std::size_t slot = 0; slot < slots; ++slot) for (int visit = 0; visit < visits; ++visit) {
            const int count = counts[slot * visits + visit];
            require(std::size_t(count) == literal[slot].iterations[std::size_t(visit)].size(),
                    "completed iteration limit differs from the independent CPU reference");
            require(count >= (options.iterations_per_pass[visit] > 0) && count <= options.iterations_per_pass[visit],
                    "trace completed count is outside its visit budget");
            if (!early) require(count == options.iterations_per_pass[visit], "fixed-budget trace misses a completed iteration");
            shortened += count < options.iterations_per_pass[visit];
            const int n = p.plan.sector[visit % 2].columns;
            for (int k = 0; k < count; ++k) {
                const auto offset = ((slot * visits + visit) * iterations + k) * columns;
                check(cudaMemcpyAsync(current.data(), posts.data() + offset, n * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "trace post read");
                check(cudaMemcpyAsync(held.data(), folds.data() + offset, n * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "trace history read");
                int published_count = 0;
                check(cudaMemcpyAsync(&published_count, fold_counts.data() + offset / columns, sizeof(int), cudaMemcpyDeviceToHost, p.stream), "history fold count read");
                check(cudaStreamSynchronize(p.stream), "history trace row join");
                require(published_count == k + 1, "history count differs from the actual completed-iteration trace");
                for (int c = 0; c < n; ++c) {
                    const auto& reference = literal[slot].iterations[std::size_t(visit)][std::size_t(k)];
                    const int f = options.path_message_frac_bits[slot % options.paths];
                    if (std::ldexp(double(current[c]), -f) != reference.posterior[std::size_t(c)])
                        throw std::runtime_error("completed posterior differs from CPU reference: interface=" +
                            std::to_string(int(Interface)) + " real=" + std::to_string(sizeof(Real)) +
                            " code=" + std::to_string(sizeof(Code)) + " slot=" + std::to_string(slot) +
                            " visit=" + std::to_string(visit) + " iteration=" + std::to_string(k) +
                            " column=" + std::to_string(c));
                    require(std::ldexp(double(held[c]), -f) == reference.reliability[std::size_t(c)],
                            "completed history differs from the independent CPU reference");
                    if (k == 0 || current[c] < last[c]) last[c] = current[c];
                    require(last[c] == held[c], "trajectory history differs from independent completed-iteration fold");
                }
            }
            if (visit == 2) std::copy_n(last.begin(), n, expected_x.begin() + slot * n);
        }
        if (early) require(shortened > 0, "history trace misses early local convergence");
        // Each fixed-budget prefix runs through the existing history-off entry.
        // Its terminal posterior independently pins every recorded iteration, so a
        // trace cannot hide a change to the trajectory it observes.
        auto& replay = *final_owner.impl_;
        Buffer<SectorPassPlan::Visit> replay_visits;
        Buffer<std::size_t> replay_ptr;
        for (int visit = 0; visit < visits; ++visit) for (int k = 1; k <= options.iterations_per_pass[visit]; ++k) {
            std::vector<SectorPassPlan::Visit> prefix;
            std::vector<std::size_t> pointers{0};
            for (int path = 0; path < options.paths; ++path) {
                const auto& path_visits = replay.passes->visits(path);
                prefix.insert(prefix.end(), path_visits.begin(), path_visits.begin() + visit + 1);
                prefix.back().iterations = k;
                pointers.push_back(prefix.size());
            }
            replay_visits.upload(prefix.data(), prefix.size(), replay.stream);
            replay_ptr.upload(pointers.data(), pointers.size(), replay.stream);
            auto plan = replay.plan;
            plan.schedule = replay_visits.data(); plan.schedule_ptr = replay_ptr.data();
            replay.reset_call_state(shots, replay.stream);
            // A prefix ending before checkpoint 0 has no threshold publisher;
            // the private replay gives its unused best-effort tail a defined row.
            check(cudaMemsetAsync(replay.threshold.data(), 0, slots * row_words(plan.parents) * sizeof(unsigned), replay.stream), "history replay tail seed");
            trajectories<Real, Interface, false, Interface != SectorInterfaceRule::MinSum, Code, Width, true, false>
                <<<unsigned(slots), Width, 0, replay.stream>>>(plan, replay.storage(), input.data(), shots, replay.error.data());
            check(cudaGetLastError(), "history-off fixed-budget replay");
            const int n = plan.sector[visit % 2].columns;
            std::vector<Code> replay_post(slots * n);
            check(cudaMemcpyAsync(replay_post.data(), replay.posterior[visit % 2].data(),
                replay_post.size() * sizeof(Code), cudaMemcpyDeviceToHost, replay.stream), "history-off posterior read");
            check(cudaStreamSynchronize(replay.stream), "history-off replay join");
            for (std::size_t slot = 0; slot < slots; ++slot) {
                if (k > counts[slot * visits + visit]) continue;
                const auto offset = ((slot * visits + visit) * iterations + k - 1) * columns;
                check(cudaMemcpyAsync(current.data(), posts.data() + offset, n * sizeof(Code),
                    cudaMemcpyDeviceToHost, p.stream), "history trace replay read");
                check(cudaStreamSynchronize(p.stream), "history trace replay join");
                require(std::equal(current.begin(), current.begin() + n, replay_post.begin() + slot * n),
                    "history changes a fixed-budget posterior before repair");
            }
        }
        // The ordinary replay qualifies the trace; the owner dispatch must
        // then publish that same fold through its production repair chain.
        p.reset_call_state(shots, p.stream);
        check(cudaMemsetAsync(p.repair_llrs[0].data(), 0, expected_x.size() * sizeof(Real), p.stream), "history unused production rows");
        p.template launch_local_policy<Code, true>(input.data(), shots, p.stream);
        check(cudaGetLastError(), "history production repair chain");
        std::vector<std::uint8_t> production_active(slots);
        std::vector<Real> production_llrs(expected_x.size());
        p.repair_active[0].download(production_active.data(), slots, p.stream);
        p.repair_llrs[0].download(production_llrs.data(), production_llrs.size(), p.stream);
        check(cudaStreamSynchronize(p.stream), "history production row join");
        std::vector<int> x(slots), z(slots);
        check(cudaMemcpyAsync(x.data(), trace.completed_x, slots * sizeof(int), cudaMemcpyDeviceToHost, p.stream), "history X counts");
        check(cudaMemcpyAsync(z.data(), trace.completed_z, slots * sizeof(int), cudaMemcpyDeviceToHost, p.stream), "history Z counts");
        check(cudaStreamSynchronize(p.stream), "history counts join");
        for (std::size_t slot = 0; slot < slots; ++slot)
            require(x[slot] == counts[slot * visits + 2] && z[slot] == counts[slot * visits + 3], "visit reset retains an earlier sector generation");
        // Exercise the actual terminal and intervisit preparation entries. All
        // paths are eligible here; solver output is separate from the final
        // posterior hard seed. The zero-count Z plane is deliberately poisoned.
        check(cudaMemsetAsync(p.path_results.data(), 0, slots * sizeof(SectorResult), p.stream), "history reader eligibility");
        int repair_witnesses = 0;
        for (int sector = 0; sector < 2; ++sector) {
            const int n = p.plan.sector[sector].columns;
            const auto words = slots * std::size_t(n);
            std::vector<Code> final(words), selected(words);
            check(cudaMemcpyAsync(final.data(), p.posterior[sector].data(), words * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "history final codes");
            if (sector == 0)
                check(cudaMemcpyAsync(selected.data(), trace.x, words * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "history held codes");
            else
                check(cudaMemsetAsync(trace.z, 0x80, words * sizeof(Code), p.stream), "history no-iteration poison");
            check(cudaStreamSynchronize(p.stream), "history code join");
            if (sector == 1) selected = final;
            else require(selected == expected_x, "production history differs from the independent trace fold");
            check(cudaMemsetAsync(p.repair_ok[0].data(), 1, slots, p.stream), "history previous sector proof");
            auto reader_history = p.template history_view<Code>();
            prepare_history_repair<Real, Code, true><<<unsigned(slots), 32, 0, p.stream>>>(
                p.plan, p.storage(), reader_history, input.data(), 0, options.paths, sector,
                p.repair_target[sector].data(), p.repair_llrs[sector].data(), p.repair_output[sector].data(),
                p.repair_ok[sector].data(), p.repair_active[sector].data(), p.repair_ok[0].data(), true);
            check(cudaGetLastError(), "history terminal reader");
            std::vector<Real> reliability(words);
            std::vector<std::uint8_t> hard(words);
            p.repair_llrs[sector].download(reliability.data(), words, p.stream);
            p.repair_output[sector].download(hard.data(), words, p.stream);
            check(cudaStreamSynchronize(p.stream), "history terminal row join");
            if (sector == 0) for (std::size_t slot = 0; slot < slots; ++slot) if (production_active[slot])
                for (int c = 0; c < n; ++c)
                    require(reliability[slot * n + c] == Real(literal[slot].terminal[0].reliability[std::size_t(c)]),
                            "repair-eligible Exact/history row differs from the independent CPU reference");
            for (std::size_t c = 0; c < words; ++c) {
                const int path_fraction = options.path_message_frac_bits[(c / n) % options.paths];
                require(reliability[c] == std::ldexp(Real(selected[c]), -path_fraction), "repair does not dequantise the selected history code once");
                require(hard[c] == (final[c] <= 0), "history changes the final-posterior hard seed");
                if (sector == 0 && production_active[c / n])
                    require(production_llrs[c] == std::ldexp(Real(expected_x[c]), -path_fraction),
                            "production repair dispatch does not consume the independent history fold");
            }
            std::vector<std::uint8_t> active(slots);
            p.repair_active[sector].download(active.data(), slots, p.stream);
            check(cudaStreamSynchronize(p.stream), "history repair witness join");
            for (std::size_t slot = 0; slot < slots; ++slot) if (sector == 0 && active[slot] && production_active[slot] && !path_results[slot].proved)
                repair_witnesses += !std::equal(selected.begin() + slot * n, selected.begin() + (slot + 1) * n,
                                                final.begin() + slot * n);
            Buffer<std::size_t> cursors;
            Buffer<unsigned> flags;
            Buffer<std::uint8_t> hard_rows;
            std::vector<std::size_t> host_cursors(slots);
            std::vector<unsigned> host_flags(slots, SegmentState::Initialized | SegmentState::Pending);
            for (std::size_t slot = 0; slot < slots; ++slot) host_cursors[slot] = (slot % options.paths) * visits + sector;
            cursors.upload(host_cursors.data(), slots, p.stream);
            flags.upload(host_flags.data(), slots, p.stream);
            hard_rows.upload(hard.data(), words, p.stream);
            SegmentState segments;
            segments.cursor = cursors.data(); segments.flags = flags.data(); segments.hard[sector] = hard_rows.data();
            prepare_history_segmented_repair<Real, Code, true, true><<<unsigned(slots), 32, 0, p.stream>>>(
                p.plan, p.storage(), segments, p.template history_view<Code>(), input.data(), 0, options.paths, sector,
                p.repair_target[sector].data(), p.repair_llrs[sector].data(), p.repair_output[sector].data(),
                p.repair_ok[sector].data(), p.repair_active[sector].data(), p.repair_ok[0].data(), true, p.error.data());
            check(cudaGetLastError(), "history intervisit reader");
            std::vector<Real> intervisit(words);
            p.repair_llrs[sector].download(intervisit.data(), words, p.stream);
            check(cudaStreamSynchronize(p.stream), "history intervisit row join");
            require(intervisit == reliability, "terminal and intervisit readers select different history rows");
        }
        require(repair_witnesses > 0, "history oracle has no repair-eligible history-versus-final witness");
        int completed_total = 0;
        for (int count : counts) completed_total += count;
        std::printf("literal trace i%zu f%zu interface=%d width=%d axis=%c fractions=%d/%d early=%d: "
                    "%d completed, %d shortened, %d repair witnesses\n", 8 * sizeof(Code), 8 * sizeof(Real),
                    int(Interface), Width, vertical ? 'V' : 'H', options.path_message_frac_bits[0],
                    options.path_message_frac_bits[1], int(early), completed_total, shortened, repair_witnesses);
    }
    // Every saved byte and reader decision comes from the CPU recurrence.
    // Repeated pairs keep the same two numeric/order records at P2 and P8;
    // each cohort still owns and competes every path's separate bank.
    template <typename Code, typename Real = float>
    static void literal_checkpoints(const std::shared_ptr<SectorModel>& m, bool bounded, SectorInterfaceRule interface = SectorInterfaceRule::MinSum,
                                    SectorExactMath math = SectorExactMath::Auto) {
        constexpr int shots = 64;
        for (int paths : {2, 8}) {
            std::array<int, 2> reversals{};
            int compared = 0, changed_decisions = 0, overwritten = 0, cpu_shots = 0;
            std::uint64_t cpu_solves = 0;
            for (const auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical})
            for (const auto repair : {SectorRepair::SectorLsd, SectorRepair::SectorOsd}) {
                if (bounded && repair == SectorRepair::SectorOsd) continue;
                SectorOptions<Real> options;
                options.paths = paths; options.passes = 3; options.iterations_per_pass = {3, 1, 1};
                options.direction = SectorDirection::XFirst; options.axis = axis; options.layered = false;
                options.stop_at_first_valid = false; options.stop_at_first_valid_path = false;
                options.local_check_interval = 0; options.proof = SectorProof::LogicalSector;
                options.ensemble_b_price = false; options.interface_rule = interface; options.exact_math = math;
                options.message_precision = std::is_floating_point_v<Code> ? SerialEnsembleMessagePrecision::Float
                    : sizeof(Code) == 1 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
                options.llr_history = LlrHistoryMode::RoundMinimum; options.repair = repair;
                for (int path = 0; path < paths; ++path) {
                    if constexpr (!std::is_floating_point_v<Code>)
                        options.path_message_frac_bits.push_back(sizeof(Code) == 1 ? (path & 1 ? 3 : 1) : (path & 1 ? 8 : 5));
                    options.path_min_sum_normalizations.push_back(path & 1 ? .875f : .5f);
                    for (int s = 0; s < 2; ++s) {
                        const auto& g = m->local_graph(s);
                        const int count = axis == SectorAxis::Vertical ? g.columns : g.rows;
                        std::vector<int> order;
                        for (int k = 0; k < count; ++k) order.push_back(path & 1 ? count - 1 - k : k);
                        options.explicit_orders.push_back(std::move(order));
                    }
                }
                SectorExecution execution;
                execution.cooperative_threads = 32; execution.chunk_shots = shots; execution.use_cuda_graph = false;
                SectorDecoderT<Real> owner(m, options, execution);
                auto& p = *owner.impl_;
                p.reserve(shots);
                require(p.plan.first_stage && p.plan.proof_sector == 0, "literal P2/P8 fixture has no checkpoint-0 bank");
                const auto slots = std::size_t(shots * paths);
                const int sector = p.plan.proof_sector, columns = p.plan.sector[sector].columns;
                if constexpr (!std::is_floating_point_v<Code>) {
                    // Beside what a decoder of the final row holds: a history plane and a count a sector, and the saved final codes.
                    auto final_options = options;
                    final_options.llr_history = LlrHistoryMode::Final;
                    SectorDecoderT<Real> final_owner(m, final_options, execution);
                    final_owner.impl_->reserve(shots);
                    require(owner.device_workspace_bytes() == final_owner.device_workspace_bytes() + slots * (2 * sizeof(int) +
                                std::size_t(p.plan.sector[0].columns + p.plan.sector[1].columns + columns) * sizeof(Code)),
                            "the memory of the saved checkpoint is not in the decoder's account");
                }
                const auto saved_final = p.first_stage_view().posterior[sector];
                p.reserve(1);
                require(saved_final == p.first_stage_view().posterior[sector], "a smaller call moves the saved checkpoint");
                std::vector<std::uint8_t> targets(std::size_t(shots * p.plan.detectors));
                std::vector<sector_multipass_reference::HistoryTrace> reference(slots);
                std::vector<sector_multipass_reference::Result> expected;
                std::vector<std::uint8_t> needed(slots);
                for (int shot = 0; shot < shots; ++shot) {
                    auto target = std::span<std::uint8_t>(targets).subspan(std::size_t(shot * p.plan.detectors), p.plan.detectors);
                    for (int d = 0; d < p.plan.detectors; ++d) target[d] = m->syndrome_shift()[d] ^ std::uint8_t((shot >> d) & 1U);
                    bool proved = false;
                    for (int path = 0; path < paths; ++path) {
                        auto& ref = reference[std::size_t(shot * paths + path)];
                        const auto local = literal_options(options, p.host_orders, path);
                        (void)sector_multipass_reference::run<Code, Real>(*m, local, target, nullptr, true, false, &ref);
                        require(ref.checkpoints.size() == 2 && ref.checkpoints[0].checkpoint == 0,
                                "literal checkpoint reference misses checkpoint zero or its later visit");
                        proved |= ref.proved;
                    }
                    for (int path = 0; path < paths; ++path)
                        needed[std::size_t(shot * paths + path)] = !proved && !reference[std::size_t(shot * paths + path)].checkpoints[0].proved;
                    expected.push_back(sector_multipass_reference::run_paths(*m, options, target, p.host_orders, true));
                }
                {
                    // The reference's solve rule is the CPU decoder's: their solve counts agree shot by shot, in
                    // one-shot calls and in a batch.
                    ldpc::SectorDecoder<Real> cpu(m, options);
                    std::uint64_t total = 0;
                    for (int shot = 0; shot < shots; ++shot) {
                        const auto target = std::span<const std::uint8_t>(targets).subspan(
                            std::size_t(shot * p.plan.detectors), std::size_t(p.plan.detectors));
                        const auto want = std::uint64_t(
                            sector_multipass_reference::run_paths(*m, options, target, p.host_orders).repairs);
                        (void)cpu.decode_logical(ldpc::detail::SyndromeView(target.data(), target.size()));
                        require(cpu.counters().sector_repairs == want,
                                "one-shot CPU solve count differs from the independent CPU reference");
                        total += want;
                    }
                    const auto checks = std::size_t(p.plan.detectors), logicals = std::size_t(m->observable_count());
                    std::vector<std::uint8_t> logical(std::size_t(shots) * logicals);
                    cpu.batch_decode(ldpc::detail::SyndromeRowsView{targets.data(), checks, std::size_t(shots), checks},
                                     ldpc::detail::MutableRowsView{logical.data(), logicals, std::size_t(shots), logicals},
                                     nullptr, 1, true);
                    require(cpu.counters().sector_repairs == total,
                            "batch CPU solve count differs from the independent CPU reference");
                    cpu_shots += shots; cpu_solves += total;
                }
                Buffer<std::uint8_t> input;
                input.upload(targets.data(), targets.size(), p.stream);
                p.reset_call_state(shots, p.stream);
                p.template dispatch_trajectories<Code, false, true>(input.data(), shots, p.stream);
                check(cudaGetLastError(), "literal checkpoint trajectories");
                std::vector<std::uint8_t> saved(slots);
                std::vector<SectorResult> path_results(slots);
                p.stage0_saved.download(saved.data(), slots, p.stream);
                p.path_results.download(path_results.data(), slots, p.stream);
                check(cudaStreamSynchronize(p.stream), "literal checkpoint flags");
                std::vector<Code> final(columns), minimum(columns), live(columns);
                for (std::size_t slot = 0; slot < slots; ++slot) {
                    const auto& checkpoint = reference[slot].checkpoints[0];
                    require(saved[slot] == !checkpoint.proved && path_results[slot].proved == reference[slot].proved,
                            "saved checkpoint eligibility differs from the independent CPU reference");
                    if (!saved[slot]) continue;
                    check(cudaMemcpyAsync(final.data(), reinterpret_cast<Code*>(p.stage0_final.data()) + slot * columns,
                        columns * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "literal saved final codes");
                    check(cudaMemcpyAsync(minimum.data(), reinterpret_cast<Code*>(p.stage0_post.data()) + slot * columns,
                        columns * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "literal saved history codes");
                    const Code *history;
                    if constexpr (std::is_same_v<Code, Real>) history = p.history[sector].data();
                    else history = reinterpret_cast<Code *>(p.visit_history[sector].data());
                    check(cudaMemcpyAsync(live.data(), history + slot * columns,
                        columns * sizeof(Code), cudaMemcpyDeviceToHost, p.stream), "literal live history codes");
                    check(cudaStreamSynchronize(p.stream), "literal saved code join");
                    const auto& row = checkpoint.local[sector];
                    const int fraction = options.path_message_frac_bits.empty() ? 0 : options.path_message_frac_bits[slot % paths];
                    bool different = false;
                    for (int c = 0; c < columns; ++c) {
                        require(std::ldexp(double(final[c]), -fraction) == row.posterior[std::size_t(c)] &&
                                std::ldexp(double(minimum[c]), -fraction) == row.reliability[std::size_t(c)],
                                "saved checkpoint codes differ from the independent CPU reference");
                        different |= row.hard[std::size_t(c)] != (row.reliability[std::size_t(c)] <= 0);
                    }
                    if (needed[slot]) {
                        ++compared; changed_decisions += different; overwritten += minimum != live;
                        if (row.satisfied != row.history_satisfied) ++reversals[row.satisfied ? 1 : 0];
                    }
                }
                check(cudaMemsetAsync(p.repair_count.data(), 0, shots * sizeof(int), p.stream), "literal checkpoint solve reset");
                check(cudaMemsetAsync(p.repair_output[sector].data() + slots * columns, 0, slots * columns, p.stream), "literal unused hard rows");
                check(cudaMemsetAsync(p.repair_llrs[sector].data() + slots * columns, 0, slots * columns * sizeof(Real), p.stream), "literal unused repair rows");
                p.template prepare_first_stage<Code, true>(input.data(), shots, sector, p.stream);
                std::vector<Real> llrs(slots * columns);
                std::vector<std::uint8_t> hard(slots * columns), satisfied(slots), active(slots);
                std::vector<int> solves(shots), expected_solves(shots);
                check(cudaMemcpyAsync(llrs.data(), p.repair_llrs[sector].data() + slots * columns, llrs.size() * sizeof(Real), cudaMemcpyDeviceToHost, p.stream), "literal repair rows");
                check(cudaMemcpyAsync(hard.data(), p.repair_output[sector].data() + slots * columns, hard.size(), cudaMemcpyDeviceToHost, p.stream), "literal hard rows");
                check(cudaMemcpyAsync(satisfied.data(), p.repair_ok[sector].data() + slots, slots, cudaMemcpyDeviceToHost, p.stream), "literal satisfied flags");
                check(cudaMemcpyAsync(active.data(), p.repair_active[sector].data() + slots, slots, cudaMemcpyDeviceToHost, p.stream), "literal active flags");
                p.repair_count.download(solves.data(), solves.size(), p.stream);
                check(cudaStreamSynchronize(p.stream), "literal checkpoint reader join");
                for (std::size_t slot = 0; slot < slots; ++slot) {
                    const auto& row = reference[slot].checkpoints[0].local[sector];
                    require(satisfied[slot] == (needed[slot] && row.satisfied) &&
                            active[slot] == (needed[slot] && !row.satisfied),
                            "literal saved-bank satisfaction/active flags differ from the independent CPU reference");
                    expected_solves[slot / paths] += needed[slot] && !row.satisfied;
                    if (!needed[slot]) continue;
                    for (int c = 0; c < columns; ++c) {
                        require(hard[slot * columns + c] == row.hard[std::size_t(c)],
                                "literal saved-bank hard bytes differ from the independent CPU reference");
                        require(llrs[slot * columns + c] == Real(row.reliability[std::size_t(c)]),
                                "literal saved-bank repair row differs from the independent CPU reference");
                    }
                }
                require(solves == expected_solves, "literal saved-bank solve counts differ from the independent CPU reference");
                std::vector<std::uint8_t> output(std::size_t(shots * m->observable_count()));
                owner.batch_decode_flat(targets, shots, output, true);
                for (int shot = 0; shot < shots; ++shot) {
                    const auto& actual = owner.results()[shot]; const auto& ref = expected[shot];
                    require(std::equal(ref.logical.begin(), ref.logical.end(), output.begin() + shot * m->observable_count()),
                            "literal P2/P8 logical payload differs from the independent CPU reference");
                    if (!(actual.valid == ref.valid && actual.sector_only == ref.sector_only && actual.route == ref.route &&
                          actual.path == ref.path && actual.checkpoint == ref.checkpoint && actual.cost == ref.cost && actual.repairs == ref.repairs))
                        throw std::runtime_error("literal P2/P8 metadata differs from the independent CPU reference: i" +
                            std::to_string(8 * sizeof(Code)) + " P" + std::to_string(paths) +
                            " axis=" + std::to_string(int(axis)) + " repair=" + std::to_string(int(repair)) +
                            " shot=" + std::to_string(shot) + " route=" + std::to_string(int(actual.route)) + "/" + std::to_string(int(ref.route)) +
                            " path=" + std::to_string(actual.path) + "/" + std::to_string(ref.path) +
                            " checkpoint=" + std::to_string(actual.checkpoint) + "/" + std::to_string(ref.checkpoint) +
                            " cost=" + std::to_string(actual.cost) + "/" + std::to_string(ref.cost) +
                            " solves=" + std::to_string(actual.repairs) + "/" + std::to_string(ref.repairs));
                }
            }
            require(compared > 0 && changed_decisions > 0 && overwritten > 0 &&
                        (interface != SectorInterfaceRule::MinSum || (reversals[0] > 0 && reversals[1] > 0)),
                    "literal P2/P8 bank lacks a row that a later visit overwrites, or both eligible satisfaction reversals");
            std::printf("literal checkpoint %c%zu P%d: %d eligible, %d changed decisions, reversals %d/%d; reference "
                "solves equal the CPU decoder's on %d shots, one-shot and batch (%llu solves)\n",
                std::is_floating_point_v<Code> ? 'f' : 'i', 8 * sizeof(Code), paths, compared, changed_decisions,
                reversals[0], reversals[1], cpu_shots, static_cast<unsigned long long>(cpu_solves));
        }
    }
    template <typename Code, bool NodeWaves> static void resources() {
        SectorOptions<float> options;
        options.message_precision = sizeof(Code) == 1 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        options.paths = 4; options.correction_limit = 1; options.arrival_cutoff = true;
        options.stop_at_first_valid = true;
        options.stop_at_first_valid_path = false;
        options.interface_rule = SectorInterfaceRule::MinSum;
        options.node_lane_mode = NodeWaves ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        SectorExecution execution;
        execution.cooperative_threads = NodeWaves ? 128 : 32; execution.chunk_shots = 64;
        SectorDecoder owner(model(), options, execution);
        auto& p = *owner.impl_;
        for (bool prefix : {false, true}) {
            const auto kernel = p.template history_kernel<NodeWaves>(prefix);
            int blocks = 0;
            cudaFuncAttributes attributes{};
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, execution.cooperative_threads, 0), "history exact-entry occupancy");
            check(cudaFuncGetAttributes(&attributes, kernel), "history exact-entry resources");
            const auto& info = prefix ? owner.launch_info() : p.history_concurrent_info;
            require(info.active_blocks_per_sm == blocks && info.registers_per_thread == attributes.numRegs,
                "history resource query does not describe its exact entry");
            if (!prefix)
                require(p.concurrent_tasks(std::numeric_limits<std::size_t>::max()) ==
                    std::size_t(blocks) * owner.launch_info().multiprocessors,
                    "history concurrent capacity uses the prefix entry");
        }
        require(!owner.ordered_prefix(1) && owner.ordered_prefix(64), "history resource panel misses one launch form");
    }
    template <typename Real, SectorInterfaceRule Interface> static void trajectory_cases(bool bounded) {
        for (bool vertical : {false, true}) {
            trajectory<Real, Interface, std::int8_t, 32>(vertical, 1);
            trajectory<Real, Interface, std::int16_t, 32>(vertical, 6);
            if (!bounded) {
                trajectory<Real, Interface, std::int8_t, 32>(vertical, 1, true);
                trajectory<Real, Interface, std::int16_t, 32>(vertical, 6, true);
                trajectory<Real, Interface, std::int8_t, 64>(vertical, 0);
                trajectory<Real, Interface, std::int8_t, 128>(vertical, 3);
                trajectory<Real, Interface, std::int16_t, 64>(vertical, 5);
                trajectory<Real, Interface, std::int16_t, 128>(vertical, 8);
            }
        }
    }
#include "sector_history_h2_probe.inc"
    static void run(bool bounded) {
        generations<std::int8_t, 32>(); generations<std::int16_t, 128>();
        generations<float, 32>();
        resources<std::int8_t, false>(); resources<std::int16_t, true>();
        // These priors supply both final/history satisfaction reversals on
        // repair-eligible checkpoint banks under each integer format.
        constexpr std::array<double, 13> checkpoint_probabilities{
            .11408, .57776000000000005, .88688, .35024000000000005,
            .48848000000000003, .19952, .25712000000000002, .15151999999999999,
            .87056, .13711999999999999, .24176, .2072, .64207999999999998};
        const auto checkpoint_model = model(checkpoint_probabilities);
        literal_checkpoints<std::int8_t>(checkpoint_model, bounded);
        literal_checkpoints<std::int16_t>(checkpoint_model, bounded);
        literal_checkpoints<float>(checkpoint_model, bounded);
        trajectory_cases<float, SectorInterfaceRule::MinSum>(bounded);
        trajectory_cases<float, ExactLaneInterface>(bounded);
        trajectory_cases<float, SectorInterfaceRule::Exact>(bounded);
    }
};
void sector_integer_history_probe(bool bounded) {
    DeviceGuard guard(0);
    SectorHistoryProbe::run(bounded);
}

void sector_history_rows_probe(bool bounded) {
    DeviceGuard guard(0);
    SectorHistoryProbe::h2_run(bounded);
}
