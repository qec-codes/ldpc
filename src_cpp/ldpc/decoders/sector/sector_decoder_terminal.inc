// sector_decoder_terminal.inc
//
// SectorDecoder<T>'s terminal stages, one lane at a time: the lane repair,
// the first-stage save, pricing and selection, the repair inputs and rows,
// the sector and full solves and the full fallback.
//
// A fragment of sector_decoder.tpp, included at its own site inside namespace
// ldpc; it is not a self-contained header.

// ---------------------------------------------------------------------------
// terminal stages, one lane at a time
// ---------------------------------------------------------------------------
template <typename T>
bool SectorDecoder<T>::repair_lane(Workspace& ws, int lane, int path) const {
#ifdef LDPC_SECTOR_SPLIT_TESTING
    if (path == sector_split_seam::cut_loser.load()) LDPC_THROW("sector: cut seam, the cut path's repair");
#endif
    const int gx = model_->sector(0).columns;
    const int proof = pass_plan_->proof_sector();
    std::uint8_t* u = ws.lift_u.data();
    for (int s = 0; s < 2; ++s) {
        // proof = logical_sector repairs (and reads) sector s alone, into u_s.
        if (proof >= 0 && s != proof) continue;
        if (!path_groups(ws, s, lane, u + (s == 0 || proof >= 0 ? 0 : gx))) return false;
    }
    const int last = pass_plan_->checkpoint_count(path) - 1;
    ParentList parents;
    if (proof >= 0) {
        const ParentList groups = set_positions(u, model_->sector(proof).columns, ws.lift_nonzero);
        parents = consider_sector(ws, lane, groups, sector_cost(groups), SectorRoute::SectorRepair, path, last);
    } else {
        gather_beliefs(ws, lane, ws.lift_seed.data());
        const auto lift = lift_repair(ws, lane, ws.lift_seed.data());
        if (!lift) return false;
        parents = *lift;
    }
    // The configuration cost, or 0 under ensemble_b_price, which ranks without it (select_first_stage folds the winner's).
    const double cost = ws.price_abar.empty() ? configuration_cost(parents) : 0.0;
    if (proof < 0) consider(ws, lane, parents, SectorRoute::SectorRepair, path, last, cost);
    ws.counters.sector_repair_valid += 1;
    // The first-stage repair keeps every path's terminal repair.
    if (!ws.kept_valid.empty()) ws.kept_cost[keep_end(ws, path, lane, kRepairEnd, parents)] = cost;
    return true;
}

template <typename T>
std::optional<sector_detail::ParentList> SectorDecoder<T>::lift_repair(Workspace& ws, [[maybe_unused]] int lane,
                                                                       const std::uint8_t* seed) const {
    if (!model_->lift().lift(ws.lift_u.data(), seed, ws.lift_out.data(), ws.lift_residual.data())) {
        ws.counters.repair_lift_infeasible += 1;
        return std::nullopt;
    }
#ifndef NDEBUG
    if (!model_->verify_syndrome(ws.lift_out.data(), ws.syndrome_rows[static_cast<std::size_t>(lane)]))
        LDPC_THROW("sector: locally certified lift failed original syndrome proof");
#endif
    return set_positions(ws.lift_out.data(), model_->parent_count(), ws.candidate);
}

template <typename T>
bool SectorDecoder<T>::first_stage_repair() const noexcept {
    // A CUDA twin runs it where the CUDA owner does: under proof = logical_sector, on one storage format.
    return sector_first_stage_repair(options_, options_.cuda_twin, pass_plan_->proof_sector() >= 0);
}

// A path that proved nothing at checkpoint 0 saves, per lane, what its repair would read there: per repaired
// sector the local satisfaction and hard bytes, or the repair inputs, and the thresholds as the lift's seed.
// The first stage runs on a shot no path proved, so a lane an earlier path on this workspace proved
// (lanes_proved, the workspace's own on the path team) saves nothing; the price publication is the tile's.
template <typename T>
void SectorDecoder<T>::save_first_stage(Workspace& ws, int path, std::uint32_t lanes) const {
    if (!lanes) return;
    const int W = ws.width;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    const int proof = pass_plan_->proof_sector();
    const std::uint32_t unproved = lanes & ~ws.lanes_proved;
    for (int s = 0; s < 2; ++s) {
        if (proof >= 0 && s != proof) continue;
        ensure_satisfied(ws, s, unproved);
        if (unproved & ws.sector[s].satisfied) ensure_hard_bytes(ws, s);
    }
    // ensemble_b_price: a soft path's price row (stash_price). Where the path never visits the other sector after
    // checkpoint 0, that sector's state stays the checkpoint-0 one to the path's end, so the row is taken there, for
    // a lane the path never proved (run_path); otherwise now. Without a group in the other sector every message is zero.
    const bool price = !ws.stages->price_offset.empty() && !ws.hard && model_->sector(1 - proof).columns != 0;
    bool at_end = price;
    if (price) {
        const auto& visits = pass_plan_->visits(path);
        std::size_t v = 0;
        while (v < visits.size() && visits[v].checkpoint != 0) ++v;
        for (++v; v < visits.size(); ++v) at_end &= visits[v].sector == proof;
    }
    if (at_end) ws.stash_lanes |= lanes;
    for (int l = 0; l < W; ++l) {
        if (!((unproved >> l) & 1U)) continue;
        const std::size_t at = static_cast<std::size_t>(path) * static_cast<std::size_t>(W) + static_cast<std::size_t>(l);
        ws.stage0_saved[at] = 1U;
        if (price && !at_end) stash_price(ws, path, l);
        for (int s = 0; s < 2; ++s) {
            if (proof >= 0 && s != proof) continue;
            SectorState& st = ws.sector[s];
            const bool satisfied = (st.satisfied >> l) & 1U;
            ws.stage0_satisfied[s][at] = satisfied;
            if (satisfied) {
                const std::size_t columns = static_cast<std::size_t>(model_->sector(s).columns);
                copy_lane(st.hard.data(), W, l, columns, ws.stages->hard[s].data() + at * columns);
            } else {
                const auto columns = static_cast<std::size_t>(model_->local_graph(s).columns);
                if (!ws.stages->input16[s].empty()) {
                    const bool history = options_.llr_history == LlrHistoryMode::RoundMinimum && st.history_rounds > 0;
                    const std::int16_t* const codes = history ? st.i16.history_codes() : st.i16.posterior.data();
                    copy_lane(codes, W, l, columns, ws.stages->input16[s].data() + at * columns);
                } else {
                    repair_inputs(ws, s, l, ws.stages->input[s].data() + at * columns);
                }
            }
#ifdef LDPC_SECTOR_TRACE_TESTING
            sector_detail::HardReweightAccess::snapshot(*this, ws, path, s, l);
#endif
        }
        if (proof < 0) gather_beliefs(ws, l, ws.stages->seed.data() + at * N);
    }
}

template <typename T>
bool SectorDecoder<T>::keeps_evidence(std::size_t path) const noexcept {
    const auto precision = path_precisions_[path];
    return options_.interface_rule == SectorInterfaceRule::Exact &&
           (precision == SerialEnsembleMessagePrecision::Int8 ||
            (precision == SerialEnsembleMessagePrecision::Int16 && sector_int16_codes(options_)));
}

template <typename T>
void SectorDecoder<T>::stash_price(Workspace& ws, int path, int lane) const {
    const auto W = static_cast<std::size_t>(ws.width), l = static_cast<std::size_t>(lane);
    const int proof = pass_plan_->proof_sector(), b = 1 - proof;
    const std::size_t at = ws.stages->price_offset[static_cast<std::size_t>(path)] + l;
    const SectorState& other = ws.sector[b];
    if (keeps_evidence(static_cast<std::size_t>(path))) {
        const auto groups = static_cast<std::size_t>(model_->sector(b).columns);
        std::int16_t* const out = ws.stages->price_evidence.data() + at * groups;
        if (ws.code16) copy_lane(other.i16.code_evidence.data(), ws.width, lane, groups, out);
        else copy_lane(other.i8.code_evidence.data(), ws.width, lane, groups, out);
        return;
    }
    // A deferred publication is made now, with the bytes its next reader would publish.
    publish_pending(ws, b);
    const auto& parents = model_->sector(proof).group_parent_ind;
    T* const out = ws.stages->price_source.data() + at * parents.size();
    const auto keep = [&](const auto& state) {
        for (std::size_t t = 0; t < parents.size(); ++t)
            out[t] = state.quantization.template dequantize<T>(state.code_n[static_cast<std::size_t>(parents[t]) * W + l]);
    };
    if (ws.code16) keep(other.i16);
    else if (ws.code) keep(other.i8);
    else for (std::size_t t = 0; t < parents.size(); ++t)
        out[t] = ws.n_zero[b] ? T(0) : ws.n[b][static_cast<std::size_t>(parents[t]) * W + l];
}

// Add what the path's `row` keeps for the parents of the proof sector's `group` to their `sums`.
template <typename T>
void SectorDecoder<T>::add_price_messages(const StageRows& stages, std::size_t path, std::size_t row, std::size_t group,
                                          double* sums) const {
    const int proof = pass_plan_->proof_sector(), b = 1 - proof;
    const SectorGraph& g = model_->sector(proof);
    const auto first = static_cast<std::size_t>(g.group_parent_ptr[group]);
    const auto count = static_cast<std::size_t>(g.group_parent_ptr[group + 1]) - first;
    if (!keeps_evidence(path)) {
        const T* const messages = stages.price_source.data() + row * g.group_parent_ind.size() + first;
        for (std::size_t t = 0; t < count; ++t) sums[t] += static_cast<double>(messages[t]);
        return;
    }
    const SectorGraph& other = model_->sector(b);
    const int* const parents = g.group_parent_ind.data() + first;
    const int* const group_of = model_->group_of(b).data();
    const std::int16_t* const evidence = stages.price_evidence.data() + row * static_cast<std::size_t>(other.columns);
    const auto add = [&](const auto& code, const auto& q) {
        for (std::size_t t = 0; t < count; ++t) {
            const auto j = static_cast<std::size_t>(parents[t]);
            if (group_of[j] < 0) continue;
            const auto a = static_cast<std::size_t>(group_of[j]);
            const bool alone = other.group_parent_ptr[a + 1] - other.group_parent_ptr[a] == 1;
            // the others' flags: an odd number of negative priors, a prior of zero
            const unsigned flags = alone ? 0U : code.negative[b][j];
            const int m = flags & 2U ? 0 : sector_detail::first_cycle_message(code.table, code.excl_phi[b][j], evidence[a], alone);
            sums[t] += static_cast<double>(q.template dequantize<T>(static_cast<typename std::decay_t<decltype(code.lambda)>::value_type>(flags & 1U ? -m : m)));
        }
    };
    const auto own = path_prior_index_[path];
    if (path_precisions_[path] == SerialEnsembleMessagePrecision::Int16) add(code16_interfaces_[own], path_numerics(path).q16);
    else add(code_interfaces_[own], path_numerics(path).q8);
}

// Repair each checkpoint-0 state `ws` saved for lane `lane`, as repair_lane repairs a terminal state, into its
// stage0_* slots with the lift's configuration cost (0 under ensemble_b_price).
template <typename T>
void SectorDecoder<T>::repair_first_stages(Workspace& ws, int lane) const {
    const int proof = pass_plan_->proof_sector();
    const int gx = model_->sector(0).columns;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    const auto repair = [&](std::size_t at, std::size_t path) {
        std::uint8_t* u = ws.lift_u.data();
        for (int s = 0; s < 2; ++s) {
            if (proof >= 0 && s != proof) continue;
            const std::size_t columns = static_cast<std::size_t>(model_->sector(s).columns);
            std::uint8_t* out = u + (s == 0 || proof >= 0 ? 0 : gx);
            if (ws.stage0_satisfied[s][at]) {
                std::copy_n(ws.stages->hard[s].data() + at * columns, columns, out);
                continue;
            }
            if (!ws.terminal->lsd[s] && !ws.terminal->osd[s]) return false;
            const auto n = static_cast<std::size_t>(model_->local_graph(s).columns);
            T* llrs = ws.terminal->local_llrs[s].data();
            if (!ws.stages->input16[s].empty()) {
                const auto& q = path_numerics(path).q16;
                const auto* in = ws.stages->input16[s].data() + at * n;
                for (std::size_t c = 0; c < n; ++c) llrs[c] = q.template dequantize<T>(in[c]);
            } else {
                std::copy_n(ws.stages->input[s].data() + at * n, n, llrs);
            }
#ifdef LDPC_SECTOR_TRACE_TESTING
            sector_detail::HardReweightAccess::repair_row(*this, ws, static_cast<int>(at) / ws.width, s, lane, true);
#endif
            ++ws.counters.sector_repairs;
            ++ws.counters.checkpoint0_repairs;
            const auto* solution = solve_sector(ws, s, lane);
            if (!solution) return false;
            std::copy_n(solution->data(), columns, out);
        }
        const auto parents = proof < 0
            ? lift_repair(ws, lane, ws.stages->seed.data() + at * N)
            : canonical_parents(ws, set_positions(u, model_->sector(proof).columns, ws.lift_nonzero));
        if (!parents) return false;
        ws.counters.sector_repair_valid += 1;
        ws.stages->first[at].assign(*parents);
        ws.stage0_cost[at] = ws.price_abar.empty() ? configuration_cost(*parents) : 0.0;
        return true;
    };
    for (int k = 0; k < options_.paths; ++k) {
        const std::size_t at = static_cast<std::size_t>(k) * static_cast<std::size_t>(ws.width) + static_cast<std::size_t>(lane);
        if (ws.stage0_saved[at])
            ws.stage0_ok[at] = static_cast<std::uint8_t>(repair(at, static_cast<std::size_t>(k)));
    }
}

// ensemble_b_price: a candidate's price sums, over the proof sector's groups its bits hold an odd number of parents
// of (u = A f), in ascending group order, abar_a: the exact group aggregate of clip(lambda_j + mean_j), mean_j the
// mean, in path order, of the soft paths' saved publications of the other sector. abar is computed only for a group
// some candidate touches, by the same arithmetic, and kept for the lane's other candidates (`ws`'s memo).
template <typename T>
template <class Held>
int SectorDecoder<T>::price_paths(Workspace& ws, Held&& held) const {
    int count = 0;
    for (int k = 0; k < options_.paths; ++k) {
        const auto [src, held_lane] = held(k);
        if (src == nullptr || path_exchange_[static_cast<std::size_t>(k)].policy == SectorPriorPolicy::HardReweight) continue;
        count += src->stage0_saved[static_cast<std::size_t>(k) * static_cast<std::size_t>(src->width) +
                                   static_cast<std::size_t>(held_lane)] != 0U;
    }
    if (++ws.price_generation == 0U) {  // a wrapped generation clears every stamp
        std::fill(ws.price_stamp.begin(), ws.price_stamp.end(), 0U);
        ws.price_generation = 1U;
    }
    return count;
}

template <typename T>
template <class Held>
double SectorDecoder<T>::candidate_price(Workspace& ws, Held&& held, int count, ParentList parents) const {
    const int proof = pass_plan_->proof_sector();
    const auto abar_of = [&](int a) {
        const auto A = static_cast<std::size_t>(a);
        if (ws.price_stamp[A] == ws.price_generation) return ws.price_abar[A];
        const SectorGraph& g = model_->sector(proof);
        const double cap = static_cast<double>(options_.llr_cap);
        const auto& lambda = model_->llr();
        const auto parents = std::span(g.group_parent_ind).subspan(static_cast<std::size_t>(g.group_parent_ptr[A]),
                                                                   static_cast<std::size_t>(g.group_parent_ptr[A + 1] - g.group_parent_ptr[A]));
        double* const sums = ws.price_sums.data();
        std::fill_n(sums, parents.size(), 0.0);
        for (int k = 0; k < options_.paths; ++k) {
            const auto [src, held_lane] = held(k);
            if (src == nullptr || path_exchange_[static_cast<std::size_t>(k)].policy == SectorPriorPolicy::HardReweight) continue;
            const std::size_t at = static_cast<std::size_t>(k) * static_cast<std::size_t>(src->width) + static_cast<std::size_t>(held_lane);
            if (!src->stage0_saved[at]) continue;
            const auto path = static_cast<std::size_t>(k);
            add_price_messages(*src->stages, path, src->stages->price_offset[path] + static_cast<std::size_t>(held_lane), A, sums);
        }
        double sum = 0.0;
        bool negative = false;
        for (std::size_t t = 0; t < parents.size(); ++t) {
            const double mean = count > 1 ? sums[t] / count : sums[t];
            const double m = std::clamp(lambda[static_cast<std::size_t>(parents[t])] + mean, -cap, cap);
            negative ^= m < 0.0;
            sum += sector_detail::phi_of(std::fabs(m));
        }
        const double magnitude = sector_detail::phi_of(sum);
        ws.price_stamp[A] = ws.price_generation;
        return ws.price_abar[A] = negative ? -magnitude : magnitude;
    };
    const auto& group_of = model_->group_of(proof);
    for (const int j : parents)
        if (const int a = group_of[static_cast<std::size_t>(j)]; a >= 0) ws.flips.flip(a);
    double price = 0.0;
    for (const int a : ws.flips.take(ws.lift_nonzero.data())) price += abar_of(a);
    return price;
}

template <typename T>
template <class Held>
void SectorDecoder<T>::select_first_stage(Workspace& ws, int lane, Held&& held, const double* prices) const {
    // Held corrections belong to the path slots and stay live through this selection.
    ParentList best;
    double best_cost = 0.0, best_price = 0.0;
    int best_path = -1, best_cycle = -1;
    // ensemble_b_price: each candidate's price (price_paths, candidate_price), or the team's from `prices`, at the
    // candidate's `slot` there ([path][terminal, first-stage]).
    const bool priced = !ws.price_abar.empty();
    const int count = priced && !prices ? price_paths(ws, held) : 0;
    ws.joint.candidates.clear();
    const auto offer = [&](ParentList parents, double cost, int path, int cycle, std::size_t slot) {
        const double price = !priced ? 0.0 : prices ? prices[slot] : candidate_price(ws, held, count, parents);
        if (joint_sector_ >= 0) ws.joint.candidates.push_back({priced ? price : cost, joint_class(parents, false), parents, false, path, cycle});
        if (best_path >= 0 && (priced ? !(price < best_price)
                                      : !(cost < best_cost || (cost == best_cost && sector_detail::precedes(parents, best)))))
            return;
        best = parents;
        best_cost = cost;
        best_price = price;
        best_path = path;
        best_cycle = cycle;
    };
    // The terminal repairs in path order, then the first-stage ones.
    for (int first = 0; first < 2; ++first)
        for (int k = 0; k < options_.paths; ++k) {
            const auto [src, held_lane] = held(k);
            if (src == nullptr) continue;
            const std::size_t at = static_cast<std::size_t>(k) * static_cast<std::size_t>(src->width) + static_cast<std::size_t>(held_lane);
            if (!first && src->kept_valid[at])
                offer(src->stages->terminal[at].parents(), src->kept_cost[at], k, pass_plan_->checkpoint_count(k) - 1,
                      2 * static_cast<std::size_t>(k));
            else if (first && src->stage0_saved[at] && src->stage0_ok[at])
                offer(src->stages->first[at].parents(), src->stage0_cost[at], k, 0, 2 * static_cast<std::size_t>(k) + 1);
        }
    // Under the price the candidates carry no cost: the winner's, by the same fold over the same parents.
    if (best_path >= 0) take_repair(ws, lane, best, priced ? configuration_cost(best) : best_cost, best_path, best_cycle);
}

// A repair as the answer of a shot without a proof.
template <typename T>
void SectorDecoder<T>::take_repair(Workspace& ws, int lane, ParentList parents, double cost, int path, int cycle) const {
    const std::size_t L = static_cast<std::size_t>(lane);
    ws.best_support[L].assign(parents);
    ws.best_cost[L] = cost;
    ws.best_valid[L] = 1U;
    ws.best_tier[L] = pass_plan_->proof_sector() >= 0 ? 1U : 0U;
    ws.best_route[L] = static_cast<std::uint8_t>(SectorRoute::SectorRepair);
    ws.best_path[L] = path;
    ws.best_cycle[L] = cycle;
}

// Shared local extraction/solve; no publication or parent proof here.
template <typename T>
const std::vector<std::uint8_t>* SectorDecoder<T>::solve_local_lane(Workspace& ws, int s, int lane, bool refine) const {
    SectorState& st = ws.sector[s];
    if (!ws.terminal->lsd[s] && !ws.terminal->osd[s]) return nullptr;
    repair_inputs(ws, s, lane, ws.terminal->local_llrs[s].data());
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::repair_row(*this, ws, -1, s, lane, false);
#endif
    if (certified_solves(ws)) st.repair_attempted |= 1U << lane;
    ++ws.counters.sector_repairs;
    const auto* solution = solve_sector(ws, s, lane, refine);
    if (solution && certified_solves(ws)) {
        const std::uint8_t* const row = solution->data();
        const std::size_t W = static_cast<std::size_t>(ws.width), n = solution->size();
        if (W == 1) std::copy_n(row, n, st.hard.data());
        else for (std::size_t c = 0; c < n; ++c) st.hard[c * W + static_cast<std::size_t>(lane)] = row[c];
        st.satisfied |= 1U << lane;
    }
    return solution;
}

template <typename T>
T SectorDecoder<T>::repair_input(Workspace& ws, int s, int c, int lane) const {
    SectorState& st = ws.sector[s];
    const auto index = static_cast<std::size_t>(c) * static_cast<std::size_t>(ws.width) + static_cast<std::size_t>(lane);
    // An integer posterior is dequantised; with repair_prior_residual the
    // consuming visit's float prior minus its dequantised code is added back
    // (in double), restoring the prior distinctions the code grid merged
    // before the solver orders the columns.
    // llr_history = RoundMinimum: the latest visit's plane, of the path's format, while it holds a completed iteration.
    const bool history = options_.llr_history == LlrHistoryMode::RoundMinimum && st.history_rounds > 0;
    const auto integer = [&](auto& state) -> T {
        const auto& q = state.quantization;
        const auto code = (history ? state.history_codes() : state.posterior.data())[index];
        if (!options_.repair_prior_residual) return q.template dequantize<T>(code);
        const double prior = st.prior_marginal
            ? static_cast<double>((st.marginal ? st.marginal : alpha0_[s].data())[static_cast<std::size_t>(c)])
            : static_cast<double>(st.new_prior[index]);
        return static_cast<T>(q.template dequantize<double>(code) +
                              (prior - q.template dequantize<double>(q.quantize(prior))));
    };
#ifdef LDPC_SECTOR_TRACE_TESTING
    const T value = ws.precision == SerialEnsembleMessagePrecision::Int16 ? integer(st.i16)
        : ws.precision == SerialEnsembleMessagePrecision::Int8 ? integer(st.i8)
        : history ? st.history[index] : st.posterior[index];
    return sector_detail::HardReweightAccess::repair_value(*this, ws, s, c, lane, value);
#else
    return ws.precision == SerialEnsembleMessagePrecision::Int16 ? integer(st.i16)
        : ws.precision == SerialEnsembleMessagePrecision::Int8 ? integer(st.i8)
        : history ? st.history[index] : st.posterior[index];
#endif
}

// The same values as repair_input column by column: the lane's float or dequantised plane, contiguous in a tile of one
// lane. The prior residual and the trace seam keep the per-column rule.
template <typename T>
void SectorDecoder<T>::repair_inputs(Workspace& ws, int s, int lane, T* out) const {
    const int columns = model_->local_graph(s).columns;
#ifndef LDPC_SECTOR_TRACE_TESTING
    if (!options_.repair_prior_residual) {
        SectorState& st = ws.sector[s];
        const std::size_t W = static_cast<std::size_t>(ws.width), first = static_cast<std::size_t>(lane);
        const bool history = options_.llr_history == LlrHistoryMode::RoundMinimum && st.history_rounds > 0;
        const auto read = [&](const auto* plane, const auto& value) {
            if (W == 1) for (int c = 0; c < columns; ++c) out[c] = value(plane[c]);
            else for (int c = 0; c < columns; ++c) out[c] = value(plane[static_cast<std::size_t>(c) * W + first]);
        };
        const auto dequantize = [&](auto& state) {
            read(history ? state.history_codes() : state.posterior.data(),
                 [&](auto code) { return state.quantization.template dequantize<T>(code); });
        };
        if (ws.precision == SerialEnsembleMessagePrecision::Int16) dequantize(st.i16);
        else if (ws.precision == SerialEnsembleMessagePrecision::Int8) dequantize(st.i8);
        else read((history ? st.history : st.posterior).data(), [](T value) { return value; });
        return;
    }
#endif
    for (int c = 0; c < columns; ++c) out[c] = repair_input(ws, s, c, lane);
}

namespace sector_detail {
// A path's sector row too small for its inverse L2 norm (l2_inverse returned
// +infinity), out of line: each entry scaled by kTinyRowScale and normalised by
// tiny_row_inverse into the first-two row, the SECS term clipped as
// add_to_rows clips it. `value(c)` reads entry c; rows are column-major,
// `width` lanes wide.
template <typename T, class Value>
LDPC_COLD void add_tiny_row(T* first_row, T* combined_row, const T* alpha0, int columns, std::size_t width,
                            std::size_t lane, bool first, bool combined, Value&& value) {
    const double inverse = tiny_row_inverse(columns, value);
    for (int c = 0; c < columns; ++c) {
        const std::size_t at = static_cast<std::size_t>(c) * width + lane;
        const T p = value(c);
        if (first) first_row[at] += static_cast<T>(static_cast<double>(p) * kTinyRowScale * inverse);
        if (combined) combined_row[at] += std::clamp(p - alpha0[static_cast<std::size_t>(c)], T(-8), T(8));
    }
}
}  // namespace sector_detail

// Only the workspace summing the paths needs cleared rows. Votes also supply the unresolved output.
template <typename T>
void SectorDecoder<T>::reset_rows(Workspace& ws) const noexcept {
    for (int s = 0; s < 2; ++s) {
        if (pass_plan_->proof_sector() >= 0 && s != pass_plan_->proof_sector()) continue;
        if (options_.failure_aggregate != SerialEnsembleFailureAggregate::Combined)
            std::fill(ws.row_first[s].begin(), ws.row_first[s].end(), T(0));
        if (options_.failure_aggregate != SerialEnsembleFailureAggregate::FirstTwo)
            std::fill(ws.row_combined[s].begin(), ws.row_combined[s].end(), T(0));
    }
    std::fill(ws.row_first_paths.begin(), ws.row_first_paths.end(), 0);
    std::fill(ws.row_paths.begin(), ws.row_paths.end(), 0);
    std::fill(ws.row_votes.begin(), ws.row_votes.end(), std::uint16_t(0));
}

// One path into a lane's rows, in path order: per sector a double sum of
// squares of its inputs in column order (the L2 norm, sector_detail::l2_inverse
// on an extreme row), then the first two
// paths' normalised inputs into the first-two row and every path's clipped
// SECS term into the combined row, summed in T.
template <typename T>
void SectorDecoder<T>::add_to_rows(Workspace& ws, int lane, std::array<const T*, 2> inputs, const std::uint8_t* f) const {
    const std::size_t W = static_cast<std::size_t>(ws.width), L = static_cast<std::size_t>(lane);
    const auto rows = options_.failure_aggregate;
    const bool first = rows != SerialEnsembleFailureAggregate::Combined && ws.row_first_paths[L] < 2;
    const bool combined = rows != SerialEnsembleFailureAggregate::FirstTwo;
    for (int s = 0; s < 2; ++s) {
        if (pass_plan_->proof_sector() >= 0 && s != pass_plan_->proof_sector()) continue;
        const int C = model_->local_graph(s).columns;
        const auto value = [row = inputs[static_cast<std::size_t>(s)]](int c) { return row[c]; };
        T *const first_row = ws.row_first[s].data(), *const combined_row = ws.row_combined[s].data();
        const T* const alpha0 = alpha0_[s].data();
        double sum = 0.0;
        if (first)
            for (int c = 0; c < C; ++c) sum += static_cast<double>(value(c)) * static_cast<double>(value(c));
        const double inverse = first ? sector_detail::l2_inverse(sum, C, value) : 1.0;
        if (inverse > std::numeric_limits<double>::max()) {
            // A row too small for its inverse: its exactly scaled entries take the scaled row's inverse norm.
            sector_detail::add_tiny_row(first_row, combined_row, alpha0, C, W, L, first, combined, value);
            continue;
        }
        for (int c = 0; c < C; ++c) {
            const std::size_t at = static_cast<std::size_t>(c) * W + L;
            const T p = value(c);
            if (first) first_row[at] += static_cast<T>(static_cast<double>(p) * inverse);
            if (combined) combined_row[at] += std::clamp(p - alpha0[c], T(-8), T(8));
        }
    }
    ws.row_first_paths[L] += first;
    ++ws.row_paths[L];
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    for (std::size_t j = 0; j < N; ++j) ws.row_votes[j * W + L] += f[j];
}

template <typename T>
void SectorDecoder<T>::accumulate_rows(Workspace& ws, std::uint32_t lanes) const {
    for (int l = 0; l < ws.width; ++l) {
        if (!((lanes >> l) & 1U)) continue;
        gather_beliefs(ws, l, ws.lift_seed.data());
        for (int s = 0; s < 2; ++s) repair_inputs(ws, s, l, ws.row_value[s].data());
        add_to_rows(ws, l, {ws.row_value[0].data(), ws.row_value[1].data()}, ws.lift_seed.data());
    }
}

// One row of a lane: per sector, the row's hard decisions when they satisfy
// the local syndrome, else one solve from the row (stopping at the first
// unsatisfied sector), then the lift from the strict-majority seed, whose
// local certificates prove the original syndrome. A repaired candidate reads
// back path 0 and its last checkpoint.
template <typename T>
bool SectorDecoder<T>::repair_row(Workspace& ws, int lane, bool first_two) const {
    const std::size_t W = static_cast<std::size_t>(ws.width), L = static_cast<std::size_t>(lane);
    const int count = first_two ? ws.row_first_paths[L] : ws.row_paths[L];
    const bool secs = !first_two;
    const int proof = pass_plan_->proof_sector();
    std::uint8_t* u = ws.lift_u.data();
    for (int s = 0, base = 0; s < 2; base += model_->sector(s).columns, ++s) {
        if (proof >= 0 && s != proof) continue;
        if (proof >= 0) base = 0;
        const SectorGraph& local = model_->local_graph(s);
        T* row = ws.row_value[s].data();
        const T* sum = (first_two ? ws.row_first[s] : ws.row_combined[s]).data();
        for (int c = 0; c < local.columns; ++c) {
            const T a = sum[static_cast<std::size_t>(c) * W + L];
            row[c] = secs ? alpha0_[s][static_cast<std::size_t>(c)] + T(1.5) / T(count) * a : a / T(count);
        }
        bool satisfied = true;
        for (int r = 0; r < local.rows && satisfied; ++r) {
            unsigned parity = (static_cast<unsigned>(ws.sector[s].syndrome_mask[static_cast<std::size_t>(r)]) >> lane) & 1U;
            for (int e = local.csr_ptr[static_cast<std::size_t>(r)]; e < local.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e)
                parity ^= row[local.csr_ind[static_cast<std::size_t>(e)]] <= T(0);
            satisfied = parity == 0U;
        }
        const std::vector<std::uint8_t>* solution = nullptr;
        if (!satisfied) {
            if (!ws.terminal->lsd[s] && !ws.terminal->osd[s]) return false;
            std::copy(row, row + local.columns, ws.terminal->local_llrs[s].begin());
            ++ws.counters.sector_repairs;
            solution = solve_sector(ws, s, lane);
            if (!solution) return false;
        }
        for (int a = 0; a < model_->sector(s).columns; ++a)
            u[static_cast<std::size_t>(base + a)] = solution ? (*solution)[static_cast<std::size_t>(a)] : row[a] <= T(0);
    }
    const int last = pass_plan_->checkpoint_count(0) - 1;
    if (proof >= 0) {
        const ParentList groups = set_positions(u, model_->sector(proof).columns, ws.lift_nonzero);
        consider_sector(ws, lane, groups, sector_cost(groups), SectorRoute::SectorRepair, 0, last);
    } else {
        std::uint8_t* seed = ws.lift_seed.data();
        const std::size_t N = static_cast<std::size_t>(model_->parent_count());
        for (std::size_t j = 0; j < N; ++j) seed[j] = sector_detail::row_majority(ws.row_votes[j * W + L], ws.row_paths[L]);
        const auto parents = lift_repair(ws, lane, seed);
        if (!parents) return false;
        consider(ws, lane, *parents, SectorRoute::SectorRepair, 0, last, configuration_cost(*parents));
    }
    ws.counters.sector_repair_valid += 1;
    return true;
}

template <typename T>
bool SectorDecoder<T>::repair_rows(Workspace& ws, int lane) const {
    switch (options_.failure_aggregate) {
        case SerialEnsembleFailureAggregate::FirstTwo: return repair_row(ws, lane, true);
        case SerialEnsembleFailureAggregate::Combined: return repair_row(ws, lane, false);
        case SerialEnsembleFailureAggregate::Both: {
            const bool first = repair_row(ws, lane, true);
            return repair_row(ws, lane, false) || first;
        }
    }
    return false;
}

template <typename T>
void SectorDecoder<T>::repair_visit(Workspace& ws, int s, std::uint32_t lanes) const {
    SectorState& st = ws.sector[s];
    // This check writes all lanes. Establish them before repaired writes so
    // a later subset request cannot overwrite a current solver solution.
    const std::uint32_t all = ws.width >= 32 ? ~0U : (1U << ws.width) - 1U;
    ensure_satisfied(ws, s, all);
    ensure_hard_bytes(ws, s);
    for (int lane = 0; lane < ws.width; ++lane) {
        const std::uint32_t bit = 1U << lane;
        if (!(lanes & bit) || (st.satisfied & bit) || (st.repair_attempted & bit)) continue;
        (void)solve_local_lane(ws, s, lane);
    }
}

// Every terminal solve reads its row through the repair hand-off sanitise
// (bp/shared/bp_numerics.hpp), in place on the workspace row; finite values
// pass bit for bit. A row finite by construction (repair_rows_finite_) skips it.
template <typename T>
const std::vector<std::uint8_t>* SectorDecoder<T>::solve_sector(Workspace& ws, int s, int lane, bool refine) const {
    ++ws.counters.sector_repairs_by_sector[static_cast<std::size_t>(s)];  // each caller counts sector_repairs
    std::vector<std::uint8_t>& syndrome = ws.terminal->local_syndrome[s];
    std::transform(ws.sector[s].syndrome_mask.data(), ws.sector[s].syndrome_mask.data() + syndrome.size(), syndrome.data(),
                   [lane](unsigned mask) { return static_cast<std::uint8_t>((mask >> lane) & 1U); });
    if (!repair_rows_finite_) bp::sanitize_handoff_llrs(ws.terminal->local_llrs[s].data(), ws.terminal->local_llrs[s].size());
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::solve(*this, ws, s);
#endif
    if (ws.terminal->lsd[s]) {
        ws.terminal->lsd[s]->set_refine(refine);
        const std::vector<std::uint8_t>& sol = ws.terminal->lsd[s]->solve(syndrome, ws.terminal->local_llrs[s]);
        if (options_.lsd.lsd_refine > 0) count_refine(ws, *ws.terminal->lsd[s], lane, s);
#ifdef LDPC_SECTOR_TRACE_TESTING
        sector_detail::HardReweightAccess::certificate(*this, ws, s, sol, ws.terminal->lsd[s]->last_satisfied());
#endif
        return ws.terminal->lsd[s]->last_satisfied() ? &sol : nullptr;
    }
    if (ws.terminal->osd[s]) {
        const std::vector<std::uint8_t>& sol = ws.terminal->osd[s]->solve(syndrome, ws.terminal->local_llrs[s]);
#ifdef LDPC_SECTOR_TRACE_TESTING
        sector_detail::HardReweightAccess::certificate(*this, ws, s, sol, ws.terminal->osd[s]->last_satisfied());
#endif
        return ws.terminal->osd[s]->last_satisfied() ? &sol : nullptr;
    }
    return nullptr;
}

template <typename T>
const std::vector<std::uint8_t>* SectorDecoder<T>::solve_full(Workspace& ws, int lane) const {
    bp::sanitize_handoff_llrs(ws.terminal->full_llrs.data(), ws.terminal->full_llrs.size());
    if (ws.terminal->lsd_full) {
        const std::vector<std::uint8_t>& sol = ws.terminal->lsd_full->solve(ws.terminal->full_syndrome, ws.terminal->full_llrs);
        if (options_.lsd.lsd_refine > 0) count_refine(ws, *ws.terminal->lsd_full, lane, -1);
        return ws.terminal->lsd_full->last_satisfied() ? &sol : nullptr;
    }
    if (ws.terminal->osd_full) {
        const std::vector<std::uint8_t>& sol = ws.terminal->osd_full->solve(ws.terminal->full_syndrome, ws.terminal->full_llrs);
        return ws.terminal->osd_full->last_satisfied() ? &sol : nullptr;
    }
    return nullptr;
}

template <typename T>
bool SectorDecoder<T>::full_fallback_lane(Workspace& ws, int lane) const {
    if (!ws.terminal->lsd_full && !ws.terminal->osd_full) return false;
    const int W = ws.width;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    const std::vector<double>& lam = model_->llr();
    ensure_code_rows(ws);
    for (std::size_t j = 0; j < N; ++j) {
        const std::size_t o = j * static_cast<std::size_t>(W) + static_cast<std::size_t>(lane);
        const auto codes = [&](const auto& x, const auto& z) {
            return static_cast<T>(lam[j]) + x.quantization.template dequantize<T>(x.code_n[o]) +
                   z.quantization.template dequantize<T>(z.code_n[o]);
        };
        ws.terminal->full_llrs[j] = ws.code16 ? codes(ws.sector[0].i16, ws.sector[1].i16)
            : ws.code ? codes(ws.sector[0].i8, ws.sector[1].i8)
            : static_cast<T>(lam[j]) + (ws.n_zero[0] ? T(0) : ws.n[0][o]) + (ws.n_zero[1] ? T(0) : ws.n[1][o]);
    }
    const int D = model_->detector_count();
    if (D) {
        const std::uint8_t* shifted = ws.shifted.data() + static_cast<std::size_t>(lane) * static_cast<std::size_t>(D);
        std::memcpy(ws.terminal->full_syndrome.data(), shifted, static_cast<std::size_t>(D));
    }
    ws.counters.full_fallbacks += 1;
    const std::vector<std::uint8_t>* sol = solve_full(ws, lane);
    if (!sol) return false;
#ifndef NDEBUG
    if (!model_->verify_syndrome(sol->data(), ws.syndrome_rows[static_cast<std::size_t>(lane)]))
        LDPC_THROW("sector: the full solver's correction failed the original syndrome proof");
#endif
    const ParentList parents = set_positions(sol->data(), model_->parent_count(), ws.candidate);
    consider(ws, lane, parents, SectorRoute::FullFallback, -1, -1, configuration_cost(parents));
    ws.counters.full_fallback_valid += 1;
    return true;
}

// The groups of sector `s` after its last visit: the hard decisions where they satisfy it, else one solve from its
// beliefs. A lane whose intervisit or auxiliary solve failed there gets no second one.
template <typename T>
bool SectorDecoder<T>::path_groups(Workspace& ws, int s, int lane, std::uint8_t* groups, bool refine) const {
    const SectorState& st = ws.sector[s];
    const auto columns = static_cast<std::size_t>(model_->sector(s).columns);
    const bool certified = certified_solves(ws);
    ensure_satisfied(ws, s, certified ? (1U << ws.width) - 1U : 1U << lane);
    const bool satisfied = (st.satisfied >> lane) & 1U;
    if (certified || satisfied) ensure_hard_bytes(ws, s);
    if (satisfied) {
        copy_lane(st.hard.data(), ws.width, lane, columns, groups);
        return true;
    }
    if (certified && ((st.repair_attempted >> lane) & 1U)) return false;
    const auto* const solved = solve_local_lane(ws, s, lane, refine);
    if (solved) std::copy_n(solved->data(), columns, groups);
    return solved != nullptr;
}

// ---------------------------------------------------------------------------
// proof = logical_sector: the other sector of a shot's choice, for a physical call
// ---------------------------------------------------------------------------
template <typename T>
std::uint32_t SectorDecoder<T>::join_lanes(Workspace& ws, const std::uint8_t* const* syndromes, std::uint8_t* const* rows,
                                           const int* cycles, int lanes, int path, bool packed) const {
    const int s = pass_plan_->proof_sector(), gx = model_->sector(0).columns;
    std::uint8_t* const own = ws.lift_u.data() + (s == 0 ? 0 : gx);
    std::uint8_t* const other = ws.lift_u.data() + (s == 0 ? gx : 0);
    const std::vector<int>&group_of = model_->group_of(s), &index = model_->original_index();
    load_tile(ws, syndromes, lanes);
    bind_path(ws, path);
    ws.counters.paths_rederived += static_cast<std::uint64_t>(lanes);
    const std::vector<SectorPassPlan::Visit>& visits = pass_plan_->visits(path);
    std::uint32_t active = (1U << lanes) - 1U, joined = 0;
    for (std::size_t v = 0; active && v < visits.size(); ++v) {
        const SectorPassPlan::Visit& visit = visits[v];
        run_sector_visit(ws, path, visit.sector, visit.marginal ? nullptr : ws.n[1 - visit.sector].data(),
                         path_exchange_[static_cast<std::size_t>(path)].warm && !visit.initial, visit.marginal,
                         visit.iterations, active, v + 1 == visits.size());
        std::uint32_t here = 0;
        for (int l = 0; l < lanes && visit.checkpoint >= 0; ++l) here |= std::uint32_t{cycles[l] == visit.checkpoint} << l;
        if (!here) continue;
        evaluate_candidates(ws, path, visit.checkpoint, 0U);  // the thresholds alone
        for (int l = 0; l < lanes; ++l) {
            if (!((here >> l) & 1U) || !path_groups(ws, 1 - s, l, other)) continue;
            std::fill_n(own, model_->sector(s).columns, std::uint8_t{0});
            for (std::size_t j = 0; j < group_of.size(); ++j) {
                const auto at = static_cast<std::size_t>(index[j]);
                const unsigned bit = packed ? static_cast<unsigned>(rows[l][at >> 3]) >> (at & 7U) : rows[l][at];
                if (group_of[j] >= 0) own[group_of[j]] ^= bit & 1U;
            }
            gather_beliefs(ws, l, ws.lift_seed.data());
            const auto parents = lift_repair(ws, l, ws.lift_seed.data());
            if (!parents) continue;
            publish_row<false>(*parents, rows[l], packed);
            joined |= 1U << l;
        }
        active &= ~here;
    }
    return joined;
}
