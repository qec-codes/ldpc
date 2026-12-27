// sector_decoder_joint.inc
//
// SectorDecoder<T>'s joint repair, the last step of a shot whose paths end with corrections of more than one class
// (joint_ends): it repairs both sectors together from a few of them and takes the correction of the least whole price,
// the shot's answer so far among them. Its steps:
//
// 1. gather: the shot's candidates, which are the ends and, in a shot without a proof, the first-stage repairs
//    (select_first_stage); the cheapest ones of every class are the starts (joint_starts);
// 2. passes: from each start the other sector beside the start's solution, then the logical sector beside that
//    (joint_pass);
// 3. pair and price: the faults that two solutions stand for together (joint_correction, join_sectors);
// 4. loops: exchanges of a few faults that make them cheaper (joint_loops, JointLoops::improve);
// 5. choice: the cheapest correction of all starts, or the answer so far where that is a whole one and no dearer, or
//    where the cheapest correction is too long for the loops (joint_repair).
//
// A fragment of sector_decoder.tpp, included at its own site inside namespace
// ldpc; it is not a self-contained header.

// ---------------------------------------------------------------------------
// joint repair
// ---------------------------------------------------------------------------
// The shot in `lane`, whose candidates the selection leaves in ws.joint. `run(starts, count)` takes the starts through
// the steps 2 to 4 (joint_run): one thread all of them, a path team each on the next free member.
template <typename T>
template <class Run>
void SectorDecoder<T>::joint_repair(Workspace& ws, int lane, Run&& run) const {
    prepare_unique_exit(ws);
    if (unique_exit_ && ws.best_tier[static_cast<std::size_t>(lane)] == 0U && one_cheapest(ws, lane)) return;
    const int count = joint_starts(ws);
    ++ws.counters.joint_repairs;
    JointStart* const starts = ws.joint.starts.data();
    run(starts, count);
    const JointStart* best = starts;
    for (int i = 1; i < count; ++i)
        if (starts[i].price < best->price) best = starts + i;
    // The shot's answer so far, where it is a whole correction, stands unless this one is cheaper.
    const auto L = static_cast<std::size_t>(lane);
    std::int64_t least = sector_detail::kJointImpossible;
    if (ws.best_valid[L] && ws.best_tier[L] == 0U) {
        least = 0;
        for (const int j : ws.best_support[L].parents()) least += sector_detail::whole_price(model_->llr()[static_cast<std::size_t>(j)]);
    }
    // A price that the loops could not lower tells nothing against that answer.
    if (best->price >= least || std::ssize(best->faults.parents()) > sector_detail::JointLoops::kMostFaults) return;
    const ParentList faults = best->faults.parents();
    ws.best_support[L].assign(faults);
    ws.best_cost[L] = configuration_cost(faults);
    ws.best_tier[L] = 0U;  // both sectors: no other solution joins it
    ws.best_route[L] = static_cast<std::uint8_t>(SectorRoute::SectorRepair);
    ws.best_path[L] = best->path;
    ws.best_cycle[L] = best->cycle;
#ifndef NDEBUG
    std::vector<std::uint8_t> f(static_cast<std::size_t>(model_->parent_count()), 0U);
    for (const int j : faults) f[static_cast<std::size_t>(j)] = 1U;
    if (!model_->verify_syndrome(f.data(), ws.syndrome_rows[L]))
        LDPC_THROW("sector: a joint repair failed the original syndrome proof");
#endif
}

// A shot's ends as its candidates: each path's proof, or its repair where no path before it proved the whole syndrome
// (repair_outranked), by the priors' cost of its groups in the logical sector. Returns 0 where there is no end, 1 where
// all are of one class and 2 where they are of several, which opens the shot.
template <typename T>
template <class Held>
int SectorDecoder<T>::joint_ends(Workspace& ws, Held&& held) const {
    ws.joint.candidates.clear();
    bool whole = false;
    for (int k = 0; k < options_.paths; ++k) {
        const auto [src, lane] = held(k);
        if (src == nullptr) continue;
        const std::size_t at = static_cast<std::size_t>(k) * static_cast<std::size_t>(src->width) + static_cast<std::size_t>(lane);
        const std::uint8_t kind = src->kept_valid[at];
        if (kind == kNoEnd || (kind == kRepairEnd && whole)) continue;
        whole = whole || kind == kWholeEnd;
        const ParentList list = src->stages->terminal[at].parents();
        double cost = 0.0;
        for (const int a : logical_groups(ws, list, kind == kSectorEnd)) cost += static_cast<double>(alpha0_[joint_sector_][static_cast<std::size_t>(a)]);
        ws.joint.candidates.push_back({cost, joint_class(list, kind == kSectorEnd), list, kind == kSectorEnd, k, pass_plan_->checkpoint_count(k) - 1});
    }
    const auto& ends = ws.joint.candidates;
    if (ends.empty()) return 0;
    return 1 + std::ranges::any_of(ends, [&](const auto& c) { return c.word != ends.front().word; });
}

// The answer of a shot without a proof whose ends, at least one, agree: the repair of the least configuration cost,
// then the first by its parents.
template <typename T>
void SectorDecoder<T>::take_end(Workspace& ws, int lane) const {
    double least = 0.0;
    const typename Workspace::Joint::Candidate* best = nullptr;
    for (const auto& c : ws.joint.candidates)
        if (const double cost = configuration_cost(c.held);
            !best || cost < least || (cost == least && sector_detail::precedes(c.held, best->held))) {
            best = &c;
            least = cost;
        }
    take_repair(ws, lane, best->held, least, best->path, best->cycle);
}

// What a path's slot holds, as groups of the logical sector, and the word of its class.
template <typename T>
sector_detail::ParentList SectorDecoder<T>::logical_groups(Workspace& ws, ParentList held, bool groups) const {
    if (groups) return held;
    for (const int j : held)
        if (const int a = model_->group_of(joint_sector_)[static_cast<std::size_t>(j)]; a >= 0) ws.flips.flip(a);
    return ws.flips.take(ws.lift_nonzero.data());
}

template <typename T>
std::uint64_t SectorDecoder<T>::joint_class(ParentList held, bool groups) const noexcept {
    const std::vector<int>& member = model_->canonical_member(joint_sector_);
    std::uint64_t word = 0;
    for (const int i : held) word ^= joint_word_[static_cast<std::size_t>(groups ? member[static_cast<std::size_t>(i)] : i)];
    return word;
}

// The starts: the cheapest candidates in the order of their price, at most kJointClassStarts a class and kJointStarts
// in all, each solution of the logical sector once.
template <typename T>
int SectorDecoder<T>::joint_starts(Workspace& ws) const {
    auto& candidates = ws.joint.candidates;
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.price < b.price; });
    int count = 0;
    for (const auto& candidate : candidates) {
        const ParentList solution = logical_groups(ws, candidate.held, candidate.groups);
        int same_class = 0;
        bool known = false;
        for (int i = 0; i < count; ++i) {
            const JointStart& start = ws.joint.starts[static_cast<std::size_t>(i)];
            if (start.word != candidate.word) continue;
            ++same_class;
            known = known || std::ranges::equal(start.logical[0].parents(), solution);
        }
        if (known || same_class == kJointClassStarts) continue;
        JointStart& start = ws.joint.starts[static_cast<std::size_t>(count)];
        start.logical[0].assign(solution);
        start.word = candidate.word;
        start.path = candidate.path;
        start.cycle = candidate.cycle;
        if (++count == kJointStarts) break;
    }
    return count;
}

// The steps 2 to 4 of `count` starts of the shot in `lane`, one after another. Starts that meet the same solution of
// the other sector share the second pass, and those with the same correction its loops: the first one stands for both.
template <typename T>
void SectorDecoder<T>::joint_run(Workspace& ws, int lane, JointStart* starts, int count) const {
    ws.joint.ran = true;
    const auto earlier = [&](int i, auto&& same) { return std::find_if(starts, starts + i, same); };
    for (int i = 0; i < count; ++i) {
        JointStart& start = starts[i];
        start.solved = joint_pass(ws, lane, 1 - joint_sector_, start.logical[0].parents(), start.other);
        if (start.solved == 0) continue;
        const JointStart* const same = earlier(i, [&](const JointStart& s) {
            return s.solved > 0 && std::ranges::equal(s.other.parents(), start.other.parents());
        });
        if (same == starts + i) start.solved += joint_pass(ws, lane, joint_sector_, start.other.parents(), start.logical[1]);
        else if ((start.solved = same->solved) == 2) start.logical[1].assign(same->logical[1].parents());
    }
    for (int i = 0; i < count; ++i) joint_correction(ws, starts[i]);
    bool met = false;
    for (int i = count; i-- > 0;) {
        JointStart& start = starts[i];
        if (start.price >= sector_detail::kJointImpossible) continue;
        const JointStart* const same = earlier(i, [&](const JointStart& s) {
            return s.price == start.price && std::ranges::equal(s.faults.parents(), start.faults.parents());
        });
        if (same == starts + i) joint_loops(ws, start, std::exchange(met, true));
        else start.price = sector_detail::kJointImpossible;
    }
}

// One pass: sector `s` from cold messages in the layers of path 0, beside the groups `from` of the other sector, and an
// order-0 repair where BP leaves its checks unsatisfied. Returns whether `solution` holds its groups.
template <typename T>
bool SectorDecoder<T>::joint_pass(Workspace& ws, int lane, int s, ParentList from, sector_detail::PathSupport& solution) const {
    const auto W = static_cast<std::size_t>(ws.width);
    bind_path(ws, 0, true);
    SectorState& source = ws.sector[1 - s];
    invalidate_hard_state(source);
    std::fill(source.hard.begin(), source.hard.end(), std::uint8_t{0});
    for (const int a : from) source.hard[static_cast<std::size_t>(a) * W + static_cast<std::size_t>(lane)] = 1U;
    source.satisfied = source.satisfied_known = (1U << ws.width) - 1U;
    source.hard_valid = true;
    run_sector_visit(ws, 0, s, nullptr, false, false, kJointIterations, 1U << lane);
    if (!path_groups(ws, s, lane, ws.lift_u.data(), false)) return false;
    solution.assign(set_positions(ws.lift_u.data(), model_->sector(s).columns, ws.lift_nonzero));
    return true;
}

// The cheaper of the corrections that a start's other solution gives with the logical solution before it and with the
// one after it, the first on a tie.
template <typename T>
void SectorDecoder<T>::joint_correction(Workspace& ws, JointStart& start) const {
    auto& joint = ws.joint;
    start.price = sector_detail::kJointImpossible;
    for (int i = 0; i < start.solved; ++i) {
        ParentList solutions[2] = {start.logical[i].parents(), start.other.parents()};
        if (joint_sector_ == 1) std::swap(solutions[0], solutions[1]);
        const std::int64_t price = sector_detail::join_sectors(*model_, solutions, joint.join, joint.faults);
        if (price >= start.price) continue;
        start.price = price;
        start.faults.assign(joint.faults);
    }
}

// The loops that make a start's correction cheaper. `same_shot`: the workspace's last ones were for this shot too.
template <typename T>
void SectorDecoder<T>::joint_loops(Workspace& ws, JointStart& start, bool same_shot) const {
    auto& joint = ws.joint;
    const ParentList faults = start.faults.parents();
    joint.faults.assign(faults.begin(), faults.end());
    int count = static_cast<int>(joint.faults.size());
    start.price -= joint_tables_.improve(*model_, joint.loops, joint.faults.data(), count, same_shot);
    start.faults.assign(ParentList(joint.faults).first(static_cast<std::size_t>(count)));
}
