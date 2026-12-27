// sector_joint_launch.inc
//
// SectorDecoderT<Real>::Impl's joint repair (sector_joint.cuh): its tables, its buffers and the order of its kernels.
//
// A fragment of sector_decoder.cu, included at its own site inside the struct; it is not a self-contained header.

    // Whether the device runs the joint repair where the CPU decoder does. It needs paths in one floating type, priors of
    // at most one half and the group price; a fault of more checks than a loop's mask has bits leaves it out as well.
    bool takes_joint_repair() const {
        const auto &ptr = model->parent_det_ptr();
        int most = 0;
        for (std::size_t f = 1; f < ptr.size(); ++f) most = std::max(most, ptr[f] - ptr[f - 1]);
        return options.joint_repair && reweight && plan.first_stage && plan.priced && !plan.negative &&
               !mixed_storage && model->logical_sector() == -1 && most <= 32;
    }
    struct DeviceJoint {
        Buffer<std::int64_t> price;
        Buffer<JointTables::Single> single[2];
        Buffer<int> fault_ptr, fault_check, check_ptr, check_fault, slot, targets;
        Buffer<std::uint64_t> key, filter, beside, row;
        Buffer<std::uint32_t> before;
        Buffer<sector_detail::JointLoopTables::Check> check;
        Buffer<SectorPassPlan::Visit> schedule;
        Buffer<std::size_t> schedule_ptr;
        Buffer<std::uint8_t> policy;
        Buffer<Real> alpha0[2], target[2];
        std::size_t bytes() const noexcept {
            std::size_t total = price.bytes() + fault_ptr.bytes() + fault_check.bytes() + check_ptr.bytes() +
                                check_fault.bytes() + slot.bytes() + targets.bytes() + key.bytes() + filter.bytes() +
                                beside.bytes() + row.bytes() + before.bytes() + check.bytes() + schedule.bytes() +
                                schedule_ptr.bytes() + policy.bytes();
            for (int s = 0; s < 2; ++s) total += single[s].bytes() + alpha0[s].bytes() + target[s].bytes();
            return total;
        }
    } joint_buffers;
    JointTables joint_tables;
    // What the trajectory kernels read in a pass: one path a slot, in the layers and numerics of path 0, that visits the
    // other sector and then the logical one beside the certified row of the sector before.
    Plan<Real> joint_plan{};
    PathExchanges<Real> joint_exchanges{};
    // What a launch opened: its count, which every launch finds at zero (reset_slot_state), and its lists.
    Buffer<unsigned> joint_count, joint_opened;
    Buffer<JointCandidate> joint_candidates;
    // The pool. A host call of several launches gathers their opened shots there, up to two launches' worth.
    static constexpr std::size_t kPooledLaunches = 2;
    Buffer<JointShot> pool_shots;
    Buffer<JointStart> pool_starts;
    Buffer<unsigned> pool_counts, pool_rows;  // JointPool::started and searched
    Buffer<std::uint8_t> pool_syndromes, pool_flips;
    std::size_t pool_room{}, pooled{};  // shots, of the host call
    // The answers of the pool's shots for the host.
    struct JointLayout {
        std::size_t call, error, output, bytes;
        JointLayout(std::size_t shots, std::size_t observables)
            : call(shots * sizeof(SectorResult)), error(call + shots * sizeof(std::size_t)), output(error + sizeof(int)),
              bytes(output + shots * observables) {}
    };
    Buffer<std::uint8_t> joint_packet;
    ResultStaging joint_staging{true};

    // After configure_exchanges, whose rule tables the passes share.
    void configure_joint() {
        if (!plan.joint) return;
        const auto &m = *model;
        auto &b = joint_buffers;
        const auto parents = std::size_t(m.parent_count());
        std::vector<std::int64_t> price;
        for (const double llr : m.llr()) price.push_back(sector_detail::whole_price(llr));
        upload(b.price, price);
        joint_tables.price = b.price.data();
        for (int s = 0; s < 2; ++s) {
            const auto &g = m.sector(s);
            std::vector<JointTables::Single> single(std::size_t(g.columns), {sector_detail::kJointImpossible, -1});
            for (std::size_t a = 0; a < single.size(); ++a)
                for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k) {
                    const int j = g.group_parent_ind[std::size_t(k)];
                    if (m.group_of(1 - s)[std::size_t(j)] < 0 && price[std::size_t(j)] < single[a].price)
                        single[a] = {price[std::size_t(j)], j};
                }
            upload(b.single[s], single);
            joint_tables.single[s] = b.single[s].data();
        }
        // The loops' tables are the CPU's.
        const sector_detail::JointLoops loops(m, sector_detail::commit_words(m, {}, -1));
        const auto host = loops.tables(m);
        auto view = host;
        view.llr = nullptr;
        view.twin = nullptr;
        const auto keep = [&](auto &buffer, auto &pointer, std::size_t count) {
            upload(buffer, std::span(pointer, count));
            pointer = buffer.data();
        };
        const auto checks = std::size_t(host.checks);
        const auto beside = host.check[checks].beside;
        const auto &last = host.check[checks - 1];
        std::size_t rows = 0;
        for (std::size_t w = last.beside; w < beside; ++w) rows += std::size_t(std::popcount(host.beside[w]));
        keep(b.fault_ptr, view.fault_ptr, parents + 1);
        keep(b.fault_check, view.fault_check, std::size_t(host.fault_ptr[parents]));
        keep(b.check_ptr, view.check_ptr, checks + 1);
        keep(b.check_fault, view.check_fault, std::size_t(host.check_ptr[checks]));
        keep(b.key, view.key, parents);
        keep(b.filter, view.filter, (host.slot_mask + 1) / 8);
        keep(b.check, view.check, checks + 1);
        keep(b.beside, view.beside, beside);
        keep(b.before, view.before, beside);
        keep(b.row, view.row, last.row + rows * std::size_t(last.row_words));
        std::vector<int> slot(host.slot, host.slot + host.slot_mask + 1);
        for (int &f : slot)
            for (int twin = f < 0 || !host.twin ? -1 : host.twin[f]; twin >= 0; twin = host.twin[twin])
                if (std::pair(price[std::size_t(twin)], twin) < std::pair(price[std::size_t(f)], f)) f = twin;
        upload(b.slot, slot);
        view.slot = b.slot.data();
        joint_tables.loops = view;
        joint_tables.twins = host.twin != nullptr;

        const int s = plan.proof_sector;
        std::vector<SectorPassPlan::Visit> visits(2);
        for (int i = 0; i < 2; ++i) {
            visits[std::size_t(i)].sector = i ? s : 1 - s;
            visits[std::size_t(i)].iterations = kJointIterations;
        }
        upload(b.schedule, visits);
        upload(b.schedule_ptr, std::vector<std::size_t>{0, visits.size()});
        joint_plan = plan;
        joint_plan.paths = 1;
        joint_plan.schedule = b.schedule.data();
        joint_plan.schedule_ptr = b.schedule_ptr.data();
        joint_plan.correction_limit = joint_plan.votes = 0;
        joint_plan.first_stage = joint_plan.priced = joint_plan.first_path = joint_plan.first_valid = false;
        joint_plan.arrival = joint_plan.prefix = joint_plan.joint = false;
        joint_exchanges = exchanges;
        upload(b.policy, std::vector<std::uint8_t>{9});  // a cold hard path that pauses at most once (PathExchanges)
        upload(b.targets, std::vector<int>{0});
        joint_exchanges.policy = b.policy.data();
        joint_exchanges.targets = b.targets.data();
        auto rule = options;
        if (const auto e = sector_path_exchange(options, 0); e.policy == SectorPriorPolicy::HardReweight)
            rule.interface_rule = SectorInterfaceRule::Exact;
        else rule.interface_rule = e.rule;
        std::vector<Real> alpha0, magnitude, phi;
        std::vector<double> wide, prefix;
        std::vector<std::uint8_t> negative;
        for (int t = 0; t < 2; ++t) {
            sector_detail::initial_local_priors<Real>(m, rule, t, alpha0, {magnitude, phi, wide, negative, prefix});
            const auto values = reweight->template targets<Real>(1 - t, alpha0, 1.0);
            std::vector<Real> target;
            for (const int id : reweight->target_rule(t)) target.push_back(values[std::size_t(id)]);
            upload(b.alpha0[t], alpha0);
            upload(b.target[t], target);
            joint_exchanges.alpha0[t] = b.alpha0[t].data();
            joint_exchanges.target[t] = b.target[t].data();
        }
    }
    template <class Visit> void visit_joint_buffers(std::size_t shots, std::size_t slots, Visit &&visit) {
        if (!plan.joint) return;
        visit(joint_count, 1);
        visit(joint_opened, shots);
        visit(joint_candidates, checked_product(slots, 2));
        const auto most = checked_product(shots, kPooledLaunches), starts = checked_product(most, most_starts());
        const auto observables = std::size_t(plan.observables);
        visit(pool_shots, most);
        visit(pool_counts, 2);
        visit(pool_starts, starts);
        visit(pool_rows, checked_product(starts, row_words(plan.sector[plan.proof_sector].original_columns)));
        visit(pool_syndromes, checked_product(most, std::size_t(plan.detectors)));
        visit(pool_flips, checked_product(most, observables));
        visit(joint_packet, JointLayout(most, observables).bytes);
    }
    std::size_t joint_bytes() const noexcept {
        return joint_count.bytes() + joint_opened.bytes() + joint_candidates.bytes() + pool_shots.bytes() +
               pool_counts.bytes() + pool_starts.bytes() + pool_rows.bytes() + pool_syndromes.bytes() + pool_flips.bytes() +
               joint_packet.bytes();
    }
    std::size_t most_starts() const noexcept { return std::min<std::size_t>(kJointStarts, 2 * std::size_t(plan.paths)); }
    JointLaunch<Real> joint_launch(const std::uint8_t *in, std::uint8_t *out, SectorResult *result, std::size_t shots,
                                   int *packed_error) {
        JointLaunch<Real> j;
        j.plan = plan;
        j.storage = storage();
        j.segments = segment_state();
        j.tables = joint_tables;
        j.work = {joint_count.data(), joint_opened.data(), joint_candidates.data()};
        j.pool = {pool_shots.data(), pool_syndromes.data(), pool_flips.data(), pool_counts.data(), pool_counts.data() + 1,
                  pool_starts.data(), pool_rows.data()};
        j.answers = {result, out, packed_error, nullptr};
        for (int s = 0; s < 2; ++s)
            j.solver[s] = {repair_target[s].data(), repair_llrs[s].data(), repair_output[s].data(), repair_ok[s].data(),
                           repair_active[s].data()};
        j.input = in;
        j.output = out;
        j.results = result;
        j.error = error.data();
        j.packed_error = packed_error;
        j.shots = shots;
        j.first_bank = checked_product(shots, std::size_t(plan.paths));
        j.votes = options.commit_votes ? votes() : 0;
        return j;
    }
    // Lists the shots of a launch that has ended for take_starts.
    void open_joint(const JointLaunch<Real> &j, cudaStream_t caller_stream) {
        const bool proofs = votes_on_commits(options);  // every path runs, and nothing but the votes ends a shot
        j.open(proofs, j.shots < std::size_t(launch_info.multiprocessors) ? 128 : 32, caller_stream);
        check(cudaGetLastError(), "open sector shots");
    }
    // The passes of the starts [first, first + count), the correction of each and its loops.
    void run_starts(const JointLaunch<Real> &j, std::size_t first, std::size_t count, unsigned blocks,
                    cudaStream_t caller_stream) {
        const int s = plan.proof_sector;
        // A slot without a start does nothing in a pass. The word needs Initialized beside Done: the trajectory kernels
        // clear the repair count of a fresh slot's shot, and a pass has more slots than the launch has shots.
        check(cudaMemsetAsync(segment_flags.data(), int(SegmentState::Initialized | SegmentState::Done),
                              count * sizeof(unsigned), caller_stream),
              "reset sector starts");
        for (int t = 0; t < 2; ++t)
            check(cudaMemsetAsync(repair_active[t].data(), 0, count, caller_stream), "reset sector starts");
        j.place(first, count, blocks, caller_stream);
        {
            struct Passes {
                Impl &owner;
                Plan<Real> plan = owner.plan;
                PathExchanges<Real> exchanges = owner.exchanges;
                explicit Passes(Impl &impl) : owner(impl) {
                    owner.plan = owner.joint_plan;
                    owner.exchanges = owner.joint_exchanges;
                }
                ~Passes() {
                    owner.plan = plan;
                    owner.exchanges = exchanges;
                }
            } passes{*this};
            for (const int t : {1 - s, s}) {
                if (plan.path_numerics) launch_reweight_advance<true>(j.input, count, 0, caller_stream);
                else launch_reweight_advance<false>(j.input, count, 0, caller_stream);
                j.prepare_pass(t, first, count, blocks, caller_stream);
                solve_rows(t, local_target[t].data(), count, caller_stream, false);
                if (t != s) j.share(first, count, blocks, caller_stream);
            }
        }
        j.join(first, count, blocks, caller_stream);
        check(cudaMemsetAsync(j.pool.searched, 0, sizeof(unsigned), caller_stream), "reset sector starts");
        j.loops(first, count, blocks, caller_stream);
    }
    // Blocks of a listed kernel: more than the device holds at once.
    unsigned listed_blocks(std::size_t entries) const {
        return unsigned(std::min(entries, 8 * std::size_t(launch_info.multiprocessors)));
    }
    // The opened shots of the launch, `most` of them at the most, from place `at` of the pool on.
    void take_starts(const JointLaunch<Real> &j, std::size_t at, std::size_t call_shot, std::size_t most,
                     cudaStream_t caller_stream) {
        if (!at) check(cudaMemsetAsync(pool_counts.data(), 0, sizeof(unsigned), caller_stream), "reset sector starts");
        j.take_starts(at, call_shot, listed_blocks(most), caller_stream);
    }
    // The joint repair of the pool's shots, `most` of them at the most.
    void launch_joint(const JointLaunch<Real> &j, std::size_t most, cudaStream_t caller_stream) {
        const auto slots = checked_product(capacity, std::size_t(plan.paths)), starts = checked_product(most, most_starts());
        for (std::size_t first = 0; first < starts; first += slots) {
            const auto count = std::min(slots, starts - first);
            run_starts(j, first, count, listed_blocks(count), caller_stream);
            j.choose(first, count, first + count == starts, listed_blocks(most), caller_stream);
        }
        if (lean_call) reset_slot_state(j.shots, caller_stream);  // the launch's finalise left it clean
        check(cudaGetLastError(), "launch sector joint repair");
    }
    // A host call: the pool's room for its shots, chunks of `chunk`. A one-shot chunk is repaired at once: its launch does
    // not count the opened shots from zero, launch_joint resets the count behind it.
    void open_pool(std::size_t shots, std::size_t chunk) {
        pool_room = chunk == 1 ? 1 : std::min(shots, kPooledLaunches * chunk);
        pooled = 0;
        if (plan.joint) joint_staging.reserve(std::min<std::size_t>(joint_layout().bytes, 4096));
    }
    JointLayout joint_layout() const { return JointLayout(pool_room, std::size_t(plan.observables)); }
    // The launch of a joined packet with the pool's answers in the host's packet.
    JointLaunch<Real> pooled_launch(std::size_t shots) {
        auto &slot = transport.slots[0];
        const auto layout = result_layout(shots, std::size_t(plan.observables));
        auto *mapped = slot.pinned_result.device_data(layout.bytes);
        auto *packed = mapped ? mapped : slot.result.data();
        auto j = joint_launch(slot.input.data(), packed + layout.output, reinterpret_cast<SectorResult *>(packed), shots,
                              reinterpret_cast<int *>(packed + layout.error));
        const auto at = joint_layout();
        auto *answers = joint_staging.device_data(at.bytes);
        if (!answers) answers = joint_packet.data();
        j.answers = {reinterpret_cast<SectorResult *>(answers), answers + at.output, reinterpret_cast<int *>(answers + at.error),
                     reinterpret_cast<std::size_t *>(answers + at.call)};
        return j;
    }
    // Takes the `opened` shots of a joined launch into the pool; `first` is the launch's first shot in the call. The
    // launch's slots are free then.
    void gather_opened(std::size_t first, std::size_t shots, std::size_t opened) {
        take_starts(pooled_launch(shots), pooled, first, opened, stream);
        pooled += opened;
    }
    // The joint repair of the gathered shots.
    void repair_gathered() {
        auto j = pooled_launch(1);
        j.pooled = pooled;
        launch_joint(j, pooled, stream);
        const auto at = joint_layout();
        if (joint_staging.device_data(at.bytes)) return;
        // The host gets the gathered shots alone.
        const JointLayout to(pooled, std::size_t(plan.observables));
        joint_staging.reserve(std::bit_ceil(to.bytes));
        const auto bring = [&](std::size_t place, std::size_t from, std::size_t bytes) {
            check(cudaMemcpyAsync(joint_staging.data() + place, joint_packet.data() + from, bytes, cudaMemcpyDeviceToHost,
                                  stream),
                  "download sector joint repair");
        };
        bring(0, 0, to.call);
        bring(to.call, at.call, to.error - to.call);
        bring(to.error, at.error, to.bytes - to.error);
    }
    // Joins it and empties the pool. Calls answer(shot, result, flips) for each shot and returns the error word.
    template <class Answer> int take_gathered(Answer &&answer) {
        const auto count = std::exchange(pooled, 0), observables = std::size_t(plan.observables);
        const auto at = joint_staging.device_data(joint_layout().bytes) ? joint_layout() : JointLayout(count, observables);
        check(cudaStreamSynchronize(stream), "join sector joint repair");
        const std::uint8_t *const packet = joint_staging.data();
        for (std::size_t k = 0; k < count; ++k) {
            std::size_t shot = 0;
            SectorResult result;
            std::memcpy(&shot, packet + at.call + k * sizeof(shot), sizeof(shot));
            std::memcpy(&result, packet + k * sizeof(result), sizeof(result));
            answer(shot, result, packet + at.output + k * observables);
        }
        int error = 0;
        std::memcpy(&error, packet + at.error, sizeof(error));
        return error;
    }
