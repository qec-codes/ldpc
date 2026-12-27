// sector_decoder_paths.inc
//
// SectorDecoder<T>'s trajectory: one sector visit, the candidates (their
// evaluation, the lift and the logical-sector route) and one complete path
// with its binding and its two initial visits side by side.
//
// A fragment of sector_decoder.tpp, included at its own site inside namespace
// ldpc; it is not a self-contained header.

// ---------------------------------------------------------------------------
// one sector visit
// ---------------------------------------------------------------------------
template <typename T>
void SectorDecoder<T>::run_sector_visit(Workspace& ws, int path, int s,
                                        const T* source_other, bool warm, bool initial,
                                        int iterations, std::uint32_t lanes, bool final_visit) const {
    const SectorGraph& g = model_->sector(s);
    const SectorGraph& local = model_->local_graph(s);
    SectorState& st = ws.sector[s];
    const int W = ws.width;
    const T cap = options_.llr_cap;
    // This visit rewrites the sector's posterior in every lane (the prior
    // install ignores the active mask), so its check state is stale.
    invalidate_hard_state(st);
    st.prior_marginal = initial;
    st.marginal = path_alpha0(path, s);
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::begin_visit(*this, ws, path, s, warm, initial);
#endif

    // Cycle 0: every interface message is zero, so the sector prior is the
    // prepared aggregate alpha0 under either rule and no cavity is formed.
    if (initial && ws.precision == SerialEnsembleMessagePrecision::Float) {
        const T* a0 = path_alpha0(path, s);
        T* alpha = st.new_prior.data();
        if (W == 1) {
            std::copy(a0, a0 + local.columns, alpha);
        } else {
            for (int a = 0; a < local.columns; ++a) {
                T* out = alpha + static_cast<std::size_t>(a) * static_cast<std::size_t>(W);
                for (int l = 0; l < W; ++l) out[l] = a0[a];
            }
        }
    }
    sector_simd::InstallArgs<T> ia;  // floating local state
    ia.columns = local.columns;
    ia.edges = local.edge_count;
    ia.posterior = st.posterior.data();
    ia.new_prior = st.new_prior.data();
    ia.messages = st.messages.data();
    ia.csc_ptr = local.csc_ptr.data();
    ia.csc_edge = local.csc_edge.data();
    ia.warm = warm;
    // A warm feedback visit of a group rule in float, or of min-sum on the
    // i8 interface's codes, installs each group column in the aggregate's
    // loop; the auxiliary columns follow below (in quantized_visit for int8).
    const bool exact_rule = path_rule_[static_cast<std::size_t>(path)] == SectorInterfaceRule::Exact;
    const bool fused_install = !initial && warm && !exact_rule &&
                               (ws.precision == SerialEnsembleMessagePrecision::Float ||
                                ws.precision == SerialEnsembleMessagePrecision::Int8);
    // A hard path's warm consuming visit updates only the columns whose prior
    // changed (hard_reweight_prior): floating state refolds them; int16 state,
    // after an install of the path's initial codes under their headroom, adds
    // the change of code in every lane (the posterior is those codes plus the
    // stored messages exactly: an iteration stores neither into an inactive lane).
    // Every other install folds every column.
    const bool sparse_install = ws.hard && !initial && warm && !options_.hard_reweight_dense_install &&
        (ws.precision == SerialEnsembleMessagePrecision::Float ||
         (ws.precision == SerialEnsembleMessagePrecision::Int16 && st.i16.prior_headroom &&
          st.i16.installed_prior != nullptr && st.i16.installed_prior == st.i16.initial_prior));
    ws.pending[s] = false;  // this visit replaces the sector's evidence: a publication still waiting has no reader left
    // A settled team path abandons a consuming visit between its install's phases as it does between iterations
    // (nothing reads its state): after the other sector's deferred publication and after the aggregate. The code
    // interface's publication and aggregate read the same test between their slices, and a pass that returns
    // unfinished is followed by this one, which then holds.
    const auto settled = [&]() {
        return ws.visit_stop && ws.visit_stop(ws.visit_stop_context) && (ws.visit_stopped = true);
    };
    if (!initial) {
        sector_detail::seam_pass(2);
        const bool quiet = final_visit && quiet_aggregate(ws, s);
        sector_detail::seam_pass(1);
        if (!quiet) publish_pending(ws, 1 - s, true);
        sector_detail::seam_pass(0);
        if (settled()) return;
        // parent -> sector cavity m_{j->s} = clip(lambda_j + n_{other->j}),
        // then the entire sector input alpha; a group rule forms the cavity
        // in its own group loop. A hard path reads the other sector's
        // certified row instead.
        sector_detail::seam_pass(ws.hard ? 0 : 2);
        if (ws.hard) {
            hard_reweight_prior(ws, path, s, lanes, sparse_install);
        } else if (ws.code16) {
            if (auto& codes = st.i16; !quiet && !codes.fixed_aggregate) {
                codes.fixed_aggregate = model_->sector(1 - s).columns == 0 && code16_interfaces_.size() == 1 &&
                                        code_interfaces_.empty() && initial_headroom_i16_[s].size() == 1;
                code_aggregate<std::int16_t>(ws, s, false, !codes.fixed_aggregate);
                codes.initial_aggregate = codes.fixed_aggregate;
                for (int a = 0; a < local.columns && codes.initial_aggregate; ++a)
                    codes.initial_aggregate = codes.code_alpha[static_cast<std::size_t>(a * W)] == codes.initial_prior[a];
            }
        } else if (ws.code) {
            code_aggregate<std::int8_t>(ws, s, fused_install, true);
        } else if (exact_rule) {
            // The lane route's per-group aggregate forms the cavity in its
            // group loop; the cavity array is filled only for the other
            // routes and for the width-1 all-groups route, which reads it.
            ws.lane_other = source_other;
            if (aggregate_ != &SectorDecoder::exact_aggregate_lane || ws.width == 1) {
                sector_simd::ParentArgs<T> pa;
                pa.parents = model_->parent_count();
                pa.lambda = lambda_t_.data();
                pa.other = source_other;
                pa.out = ws.cavity.data();
                pa.cap = cap;
                pa.index = parents_in_sector_[s].data();
                pa.index_count = static_cast<int>(parents_in_sector_[s].size());
                // A dense parent pass fills the consuming sector's cavity with
                // contiguous SIMD lanes; the aggregate reads only its own parents.
                if constexpr (std::is_same_v<T, float>) {
                    if (W == 1 && (ws.kernels->isa == runtime::CpuSimdBackend::Avx2 ||
                                   ws.kernels->isa == runtime::CpuSimdBackend::Avx512
#if defined(__aarch64__)
                                   || ws.kernels->isa == runtime::CpuSimdBackend::Neon
#endif
                                   ) &&
                        pa.index_count >= pa.parents / 2 + pa.parents % 2)
                        pa.index = nullptr;
                }
                ws.kernels->parent_cavity(pa);
            }
            (this->*aggregate_)(ws, s, lanes);
        } else {
            group_aggregate(ws, s, source_other, fused_install ? &ia : nullptr);
        }
        sector_detail::seam_pass(0);
        if (settled()) return;
    }
    if (ws.precision == SerialEnsembleMessagePrecision::Int16) {
        quantized_visit(ws, path, s, warm, initial, iterations, lanes, st.i16, sparse_install ? local.columns : 0);
        if (ws.visit_stopped) return;
    } else if (ws.precision == SerialEnsembleMessagePrecision::Int8) {
        quantized_visit(ws, path, s, warm, initial, iterations, lanes, st.i8, fused_install ? g.columns : 0);
        if (ws.visit_stopped) return;
    } else {
    if (fused_install) {
        const std::size_t o = static_cast<std::size_t>(g.columns) * static_cast<std::size_t>(W);
        ia.columns = local.columns - g.columns;
        ia.posterior += o;
        ia.new_prior += o;
        ia.csc_ptr += g.columns;
    }
    if (!sparse_install) ws.kernels->install_prior(ia);
    {
        sector_simd::LocalVisitArgs<T> va;
        va.geo = geometry(local);
        va.tile.posterior = st.posterior.data();
        va.tile.messages = st.messages.data();
        va.tile.syndrome = st.syndrome_mask.data();
        va.tile.syndrome_bytes = st.syndrome_bytes.empty() ? nullptr : st.syndrome_bytes.data();
        va.tile.row_stash = ws.row_stash.empty() ? nullptr : ws.row_stash.data();
        va.tf.offset = options_.min_sum_offset;
        va.tf.normalization = ws.normalization;
        va.tf.clamp = options_.min_sum_clamp;
        va.tf.cap = cap;
        va.tf.default_transform = options_.min_sum_offset == T(0) &&
                                  ws.normalization == T(1) &&
                                  options_.min_sum_clamp == T(0);
        va.order = orders_[order_index(path, s)].data();
        va.iterations = iterations;
        va.check_interval = options_.local_check_interval;
        va.active_mask = lanes;
        va.stop = ws.visit_stop;
        va.stop_context = ws.visit_stop_context;
        const SectorAxis axis = sector_path_axis(options_, path, s);
        const auto visit_kernel = axis == SectorAxis::Vertical ? ws.kernels->local_visit_v_minsum
            : axis == SectorAxis::Flooding ? ws.kernels->local_visit_f_minsum : ws.kernels->local_visit_h_minsum;
        va.scratch = ws.scratch.data();
        // A new prior generation: the visit's own round-minimum plane, folded at each completed iteration.
        if (options_.llr_history == LlrHistoryMode::RoundMinimum) {
            st.history_rounds = 0;
            va.history = st.history.data();
        }
#ifdef LDPC_SECTOR_TRACE_TESTING
        sector_detail::HardReweightAccess::visit(*this, ws, path, s, va, visit_kernel);
#else
        visit_kernel(va);
#endif
        if (!va.stopped && va.stop && va.stop(va.stop_context)) va.stopped = true;
        // A settled team path abandons the visit: nothing reads its state, so neither the check nor the export runs.
        if (va.stopped) {
            ws.visit_stopped = true;
            return;
        }
        record_local_check(st, W, va.check_interval, va.iterations_executed, va.satisfied_mask, lanes);
        if (options_.llr_history == LlrHistoryMode::RoundMinimum) st.history_rounds = va.iterations_executed;
#ifdef LDPC_SECTOR_TRACE_TESTING
        sector_detail::HardReweightAccess::complete_visit(*this, ws, path, s);
#endif
        ws.counters.local_visits += 1;
        ws.counters.iterations_executed += static_cast<std::uint64_t>(va.iterations_executed);
        ws.counters.active_lane_iterations += va.active_lane_iterations;
        ws.counters.local_edge_iterations += static_cast<std::uint64_t>(local.edge_count) *
                                         static_cast<std::uint64_t>(va.iterations_executed);
    }
    if (ws.hard && posterior_finite_) {
        // A hard visit publishes nothing, so nothing reads its evidence, and its state is finite by construction.
    } else if (ws.hard) {
        // A hard visit publishes nothing, so nothing reads its evidence: only the export's validation runs,
        // |posterior| <= max over every local column of the visited lanes.
        bool finite = true;
        const auto Wz = static_cast<std::size_t>(W);
        if (W == 1) {
            // One lane: a contiguous, branch-free reduction.
            const T* posterior = st.posterior.data();
            if (lanes & 1U)
                for (std::size_t c = 0; c < static_cast<std::size_t>(local.columns); ++c)
                    finite &= std::fabs(posterior[c]) <= std::numeric_limits<T>::max();
        } else {
            for (std::size_t c = 0; c < static_cast<std::size_t>(local.columns); ++c)
                for (int l = 0; l < W; ++l)
                    if ((lanes >> l) & 1U)
                        finite &= std::fabs(st.posterior[c * Wz + static_cast<std::size_t>(l)]) <= std::numeric_limits<T>::max();
        }
        if (!finite) LDPC_THROW("sector: non-finite posterior");
    } else {
        sector_simd::EvidenceArgs<T> ea;
        ea.columns = g.columns;
        ea.messages = st.messages.data();
        ea.csc_ptr = local.csc_ptr.data();
        ea.csc_edge = local.csc_edge.data();
        ea.evidence = st.evidence.data();
        // Validate before proof/publication, including already satisfied
        // lanes, on every float visit whose state is not finite by
        // construction (posterior_finite_), as the CUDA twin does.
        ea.posterior = posterior_finite_ ? nullptr : st.posterior.data();
        ea.posterior_columns = local.columns;
        ea.active_mask = lanes;
        ws.kernels->export_evidence(ea);
        if (ea.nonfinite) LDPC_THROW("sector: non-finite posterior");
    }
    } // floating local state
    if (options_.intervisit_repair != SectorIntervisitRepair::Off &&
        (pass_plan_->proof_sector() < 0 || s == pass_plan_->proof_sector())) repair_visit(ws, s, lanes);
    // A hard path publishes nothing: its initial visits mark the sector's
    // messages zero, and every reader honours the mark. No later
    // visit reads n[s] before a publication rewrites it.
    if (ws.hard) {
        if (initial) ws.n_zero[s] = true;
        return;
    }
    ws.n_zero[s] = false;  // the publication below writes n[s]
    // A float path defers a consuming publication only where its aggregate kept the least cavities.
    if (ws.defer && (initial || ws.code16 || ws.code || (!ws.lane_cavity_min.empty() && !exact_lanes_[s].chunk.empty()))) {
        ws.pending[s] = true;
        ws.pending_initial[s] = initial;
        return;
    }
    // The publication: the proposal is the stored message and is written
    // straight into n[s].
    T* target = ws.n[s].data();
    if (ws.code16) {
        code_publish<std::int16_t>(ws, s, initial);
    } else if (ws.code) {
        code_publish<std::int8_t>(ws, s, initial);
    } else if (exact_rule) {
        (this->*exact_publish_)(ws, s, lanes, initial, target);
    } else {
        group_publish(ws, path, s, initial, target);
    }
    // Initial cached exclusions and every interface rule publish the same
    // original groups. Count each visited tile once, including a partial tile;
    // local auxiliaries and lane occupancy add no publications.
    ws.counters.interface_group_publications += static_cast<std::uint64_t>(g.columns);
}

// ---------------------------------------------------------------------------
// candidates
// ---------------------------------------------------------------------------
template <typename T>
void SectorDecoder<T>::gather_beliefs(const Workspace& ws, int lane, std::uint8_t* f) const {
    sector_detail::lane_bytes(ws.parent_mask.data(), static_cast<std::size_t>(model_->parent_count()), lane, f);
}

template <typename T>
sector_detail::ParentList SectorDecoder<T>::lane_parents(Workspace& ws, int lane, const std::uint16_t* masks,
                                                         ParentList list) const noexcept {
    if (ws.width == 1) return list;
    int* const out = ws.candidate.data();
    std::size_t count = 0;
    for (const int j : list) {
        out[count] = j;
        count += (static_cast<unsigned>(masks[j]) >> lane) & 1U;
    }
    return {out, count};
}

template <typename T>
void SectorDecoder<T>::consider(Workspace& ws, int lane, ParentList parents,
                                SectorRoute route, int path, int cycle, double cost,
                                bool sector_only) const {
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::candidate(*this, ws, path, cycle, route, cost, sector_only);
#endif
    sector_detail::PathSupport& best = ws.best_support[static_cast<std::size_t>(lane)];
    const std::uint8_t tier = sector_only;
    bool better = false;
    if (!ws.best_valid[static_cast<std::size_t>(lane)]) {
        better = true;
    } else if (tier != ws.best_tier[static_cast<std::size_t>(lane)]) {
        better = tier < ws.best_tier[static_cast<std::size_t>(lane)];
    } else if (cost < ws.best_cost[static_cast<std::size_t>(lane)]) {
        better = true;
    } else if (cost == ws.best_cost[static_cast<std::size_t>(lane)]) {
        // Same score: lexicographically smaller content wins; equal content
        // keeps the earlier (path, cycle) proof.
        better = sector_detail::precedes(parents, best.parents());
    }
    ws.counters.candidates_proven += 1;
    if (!better) return;
    best.assign(parents);
    ws.best_cost[static_cast<std::size_t>(lane)] = cost;
    ws.best_valid[static_cast<std::size_t>(lane)] = 1U;
    ws.best_tier[static_cast<std::size_t>(lane)] = tier;
    ws.best_route[static_cast<std::size_t>(lane)] = static_cast<std::uint8_t>(route);
    ws.best_path[static_cast<std::size_t>(lane)] = path;
    ws.best_cycle[static_cast<std::size_t>(lane)] = cycle;
    // The unique-optimum exit: a BP proof certified as the one cheapest correction of the shot's syndrome outranks
    // every candidate a later path or repair could offer (a dearer one, a sector-only one, or this content again,
    // which keeps this record), and the shot is proved, so no first-stage repair reads one either: the lane runs
    // no later checkpoint or path and publishes what running every path would. Only the lane's first such proof is
    // checked: a shot whose first proof does not certify runs as cost selection does.
    if (ws.exit_armed && !((ws.checked >> lane) & 1U) && !sector_only &&
        (route == SectorRoute::Threshold || route == SectorRoute::Lift)) {
        ws.checked |= 1U << lane;
        if (one_cheapest(ws, lane)) ws.certified |= 1U << lane;
    }
}

template <typename T>
bool SectorDecoder<T>::one_cheapest(Workspace& ws, int lane) const {
    const int D = model_->detector_count();
    const auto L = static_cast<std::size_t>(lane);
    const std::uint8_t* const shifted = ws.shifted.data() + L * static_cast<std::size_t>(D);
    const ParentList fired = ws.width == 1
        ? ParentList(ws.fired.data(), static_cast<std::size_t>(ws.fired_in[0] + ws.fired_in[1]))
        : set_positions(shifted, D, ws.optimum_scratch);
    return model_->unique_optimum(shifted, ws.best_cost[L], ws.best_support[L].parents(), fired, ws.optimum_y.data());
}

template <typename T>
bool SectorDecoder<T>::offer_word(Workspace& ws, int lane, std::uint64_t word, double cost, std::uint8_t tier) const noexcept {
    CommitVote& own = ws.own_vote[static_cast<std::size_t>(lane)];
    const CommitVote offered{cost, word, tier};
    if (((ws.own >> lane) & 1U) && !offered.precedes(own)) return false;
    ws.own |= 1U << lane;
    own = offered;
    return joint_proofs_;
}

template <typename T>
std::uint32_t SectorDecoder<T>::settled_lanes(Workspace& ws, std::uint32_t ran, int paths) const {
    const std::size_t M = static_cast<std::size_t>(options_.paths);
    std::uint32_t settled = 0;
    for (std::uint32_t rest = ran & ws.own; rest; rest &= rest - 1U) {
        const auto l = static_cast<std::size_t>(std::countr_zero(rest));
        std::uint64_t* const words = ws.vote_words.data() + l * M;
        const CommitVote& own = ws.own_vote[l];
        if (!ws.vote_count[l] || own.precedes(ws.best_vote[l])) ws.best_vote[l] = own;
        words[ws.vote_count[l]++] = own.word;
        if (settles(std::count(words, words + ws.vote_count[l], ws.best_vote[l].word), paths)) settled |= 1U << l;
    }
    return settled;
}

template <typename T>
void SectorDecoder<T>::keep_cheaper(Workspace& ws, std::size_t to, const Workspace& source, std::size_t from) const {
    if (!source.best_valid[from]) return;
    const ParentList kept = ws.best_support[to].parents(), candidate = source.best_support[from].parents();
    const bool same_tier = ws.best_valid[to] && source.best_tier[from] == ws.best_tier[to];
    bool better = !ws.best_valid[to] || (same_tier ? source.best_cost[from] < ws.best_cost[to]
                                                    : source.best_tier[from] < ws.best_tier[to]);
    if (!better && same_tier && source.best_cost[from] == ws.best_cost[to]) {
        // Same score: smaller content wins; the same content keeps the lower path id, which is what a
        // path-order scan with strict improvement keeps.
        better = sector_detail::precedes(candidate, kept) ||
                 (source.best_path[from] < ws.best_path[to] && std::ranges::equal(candidate, kept));
    }
    if (!better) return;
    ws.best_support[to].assign(candidate);
    ws.best_cost[to] = source.best_cost[from];
    ws.best_valid[to] = 1U;
    ws.best_tier[to] = source.best_tier[from];
    ws.best_route[to] = source.best_route[from];
    ws.best_path[to] = source.best_path[from];
    ws.best_cycle[to] = source.best_cycle[from];
}

// Outranked terminal repair: under proof = logical_sector a repaired candidate certifies the
// proof sector alone, so under cost selection it ranks after every whole-syndrome proof (consider): a lane that
// already holds one, from the zero seed or a lower path, takes no terminal repair, in a batch as in a one-shot
// call. Such a lane has a BP proof (or the seed), so no first-stage selection reads the kept repair. The path
// team publishes this rule's counts (run_single); the CUDA owner, whose paths have all joined by then, solves none
// where any path holds such a proof. Under correction_limit every route keeps its solves: the team's there follow the
// arrival order of the paths.
template <typename T>
bool SectorDecoder<T>::repair_outranked(const Workspace& ws, int lane) const {
#ifdef LDPC_SECTOR_SPLIT_TESTING
    if (sector_split_seam::repair_every_path.load(std::memory_order_relaxed)) return false;
#endif
    return pass_plan_->proof_sector() >= 0 && options_.correction_limit == 0 && !options_.stop_at_first_valid_path &&
           ws.best_valid[static_cast<std::size_t>(lane)] && ws.best_tier[static_cast<std::size_t>(lane)] == 0U;
}

// The tile's `lanes` run `path` on ws.one, one shot at a time, with the repair run_tile gives a lane its path did not
// prove, and each lane takes what its own path would have left in the tile: the path's best candidate under the same order,
// its kept terminal repair and its proof bit. What the first checkpoint saved is in the tile already. The result is the
// lanes that hold a candidate of the path.
template <typename T>
std::uint32_t SectorDecoder<T>::finish_whole(Workspace& ws, int path, std::uint32_t lanes) const {
    Workspace& one = *ws.one;
    std::uint32_t valid = 0;
    for (std::uint32_t rest = lanes; rest; rest &= rest - 1U) {
        const auto lane = static_cast<std::size_t>(std::countr_zero(rest));
        load_tile(one, &ws.syndrome_rows[lane], 1);
        one.first_stage = Workspace::FirstStage::Skip;  // the tile has what it needs of the first checkpoint
        prepare_unique_exit(one);
        one.exit_armed = ws.exit_armed && !((ws.checked >> lane) & 1U);
        bool holds = run_path(one, path, 1U, true) != 0U;
        ws.lanes_proved |= static_cast<std::uint32_t>(holds) << lane;
        ws.checked |= (one.checked & 1U) << lane;
        ws.certified |= (one.certified & 1U) << lane;
        if (!holds && sector_detail::sector_per_path_repair(options_) && !repair_outranked(ws, static_cast<int>(lane)))
            holds = repair_lane(one, 0, path);
        valid |= static_cast<std::uint32_t>(holds) << lane;
        keep_cheaper(ws, lane, one, 0);
        if (const auto from = static_cast<std::size_t>(path); !ws.kept_valid.empty() && one.kept_valid[from]) {
            const std::size_t to = from * static_cast<std::size_t>(ws.width) + lane;
            ws.stages->terminal[to].assign(one.stages->terminal[from].parents());
            ws.kept_cost[to] = one.kept_cost[from];
            ws.kept_valid[to] = one.kept_valid[from];
        }
        ws.refine_lanes |= (one.refine_lanes & 1U) << lane;
        ws.refine_full_lanes |= (one.refine_full_lanes & 1U) << lane;
        if (one.own & 1U) offer_word(ws, static_cast<int>(lane), one.own_vote[0].word, one.own_vote[0].cost, one.own_vote[0].tier);
    }
    ws.finished = lanes;
    return valid;
}

template <typename T>
std::uint32_t SectorDecoder<T>::evaluate_candidates(Workspace& ws, int path, int cycle,
                                                    std::uint32_t lanes) const {
    const int W = ws.width;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
#ifdef LDPC_SECTOR_SPLIT_TESTING
    // The evaluation seam: the loser's evaluation at the seam's checkpoint releases the prover as it ends, whether
    // or not it reached the seam's boundary.
    struct SeamRelease {
        bool armed;
        ~SeamRelease() {
            int idle = 0;
            if (armed) sector_split_seam::cut_stage.compare_exchange_strong(idle, 1);
        }
    } seam_release{path == sector_split_seam::cut_loser.load() && sector_split_seam::cut_evaluation.load() != 0 &&
                   cycle == sector_split_seam::cut_evaluation.load() / 8};
#endif
    // A float-interface checkpoint whose sector messages are all zero (a hard path's) thresholds lambda alone, so
    // after such a checkpoint of the same path it holds the thresholds, the proof and, for a lane whose local
    // decisions are unchanged, the lift that checkpoint had: every candidate it would offer was offered there
    // and cannot be better now (consider keeps an equal candidate's earlier proof). Such a candidate is counted,
    // as `consider` counts it, and not offered again.
    const bool zero_messages = !ws.code && !ws.code16 && ws.n_zero[0] && ws.n_zero[1];
    const bool same_thresholds = zero_messages && ws.memo_valid;
    // A path team's path the shot no longer needs ends its evaluation at a boundary of its work. Its settled test
    // (run_path's, read through the workspace as the visit kernels read it) holds from the moment no rule can select
    // the path, whatever it then proves: a lower path proved (first valid path), K paths had converged by the
    // previous checkpoint (the complete round), or K tickets are taken (arrival). The work left would price a
    // candidate nothing reads, so the evaluation returns what it has proved: nothing, and run_path ends the path
    // cut, or the thresholds' proof, which takes its convergence round and its ticket as ever. The memo describes
    // a whole evaluation, so an early return clears it. A tile gives no test.
    // `boundary`: 4 after the deferred publication and where the members' thresholds were cut (a code interface's
    // read the test inside and may return unfinished: nothing reads what they wrote), 1 after the thresholds' route,
    // 2 before the forest lift, 3 before the proof sector's tier. `proved`: whether the evaluation has proved a lane
    // by then.
    const auto settled = [&]([[maybe_unused]] int boundary, bool proved) noexcept {
        if (!ws.visit_stop) return false;
#ifdef LDPC_SECTOR_SPLIT_TESTING
        // The evaluation seam: the loser reports that it waits here and waits (bounded) until its test holds.
        if (path == sector_split_seam::cut_loser.load() &&
            boundary + 8 * cycle == sector_split_seam::cut_evaluation.load()) {
            int idle = 0;
            sector_split_seam::cut_stage.compare_exchange_strong(idle, 1);
            for (long spin = 0; spin < (1L << 24) && !ws.visit_stop(ws.visit_stop_context); ++spin)
                std::this_thread::yield();
        }
#endif
        if (!ws.visit_stop(ws.visit_stop_context)) return false;
        ws.memo_valid = false;
        ws.evaluation_stopped = !proved;
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (path == sector_split_seam::cut_loser.load())
            sector_split_seam::cut_evaluation_ended.store(boundary + (proved ? 16 : 0));
        sector_split_seam::evaluations_ended[proved ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
#endif
        return true;
    };
    // The thresholds' nonzero parents where they are found in member order (-1: the dense pass and its scan).
    int listed_parents = -1;
    ws.threshold_sector = -1;
    if (same_thresholds) {
    } else if (zero_messages) {
        // The thresholds are the prepared list (negative_parents_): the mask's earlier words are cleared as a
        // listed threshold clears them, the list's set, and the list is the nonzero scan's.
        const std::uint16_t all = static_cast<std::uint16_t>((1U << W) - 1U);
        if (ws.mask_listed) {
            for (const int j : ws.mask_list) ws.parent_mask[static_cast<std::size_t>(j)] = 0U;
        } else {
            std::fill(ws.parent_mask.begin(), ws.parent_mask.end(), std::uint16_t{0});
        }
        ws.mask_list.clear();
        for (const int j : negative_parents_) ws.parent_mask[static_cast<std::size_t>(j)] = all;
        ws.mask_listed = negative_parents_.empty();  // an empty list's words: none
        std::copy(negative_parents_.begin(), negative_parents_.end(), ws.nonzero_parents.begin());
        listed_parents = static_cast<int>(negative_parents_.size());
    } else if (ws.code16 || ws.code) {
        // An integer code interface: lambda_q + n_qX + n_qZ in int32.
        const auto thresholds = [&]<typename Q>(const sector_detail::BasicCodeInterface<Q>& code) {
            if (ws.defer) publish_threshold<Q>(ws);
            if (settled(4, false)) return false;
            if (ws.threshold_sector >= 0) {
                listed_parents = ws.threshold_sector == 2 ? listed_thresholds<Q>(ws) : member_thresholds<Q>(ws);
                return true;
            }
            ensure_code_rows(ws);
            const auto &x = code_state<Q>(ws.sector[0]), &z = code_state<Q>(ws.sector[1]);
            assert(!x.code_unwritten && !z.code_unwritten);
            sector_simd::ParentArgs<Q> pa;
            pa.parents = model_->parent_count();
            pa.lambda = code.lambda.data();
            pa.n_x = x.code_n.data();
            pa.n_z = z.code_n.data();
            pa.mask = ws.parent_mask.data();
            x.kernels.belief_hard(pa);
            ws.mask_listed = false;
            return true;
        };
        if (!(ws.code16 ? thresholds(*ws.code16) : thresholds(*ws.code))) return 0U;
    } else {
        ws.mask_listed = false;
        if (ws.defer) publish_float_threshold(ws);
        if (settled(4, false)) return 0U;
        sector_simd::ParentArgs<T> pa;
        pa.parents = model_->parent_count();
        pa.lambda = lambda_t_.data();
        pa.n_x = ws.n[0].data();
        pa.n_z = ws.n[1].data();
        pa.mask = ws.parent_mask.data();
        ws.kernels->belief_hard(pa);
    }
    if (listed_parents == kThresholdsCut) {  // the test holds from here on
        settled(4, false);
        return 0U;
    }
    std::uint32_t newly = 0, keep = 0;  // keep: the lanes whose path ends with its threshold proof so far
    // A publication never carries a solve: only a lift reading a sector's current solver output is a repair.
    // Route 1: thresholded combined beliefs, proven against the original syndrome for every lane at once. Each parent's
    // lane bits are one mask, which flips its detectors in the lane masks of the shifted syndrome through the parent ->
    // detector CSR; a lane whose bit is then set nowhere is proven. Only the parents with a nonzero mask contribute,
    // listed in ascending order, so each proven lane's cost is the same ascending sum of lambda as over every parent; an
    // unproven lane is never priced.
    std::uint32_t proven = lanes;
    if (same_thresholds) {
        proven &= ~ws.memo_bad;
        ws.counters.candidates_proven += static_cast<std::uint64_t>(std::popcount(proven));
        newly |= proven;
        proven = 0;
    } else {
        const std::uint16_t* pm = ws.parent_mask.data();
        const double* lam = model_->llr().data();
        int* nz = ws.nonzero_parents.data();
        const int K = listed_parents >= 0 ? listed_parents : ws.kernels->nonzero_masks(pm, static_cast<int>(N), nz);
        ws.nonzero_count = K;
        const int* pptr = model_->parent_det_ptr().data();
        const int* pind = model_->parent_det_ind().data();
        const auto each_detector = [&](const auto& visit) {
            for (int k = 0; k < K; ++k) {
                const std::size_t j = static_cast<std::size_t>(nz[k]);
                for (int p = pptr[j]; p < pptr[j + 1]; ++p) visit(static_cast<std::size_t>(pind[p]), pm[j]);
            }
        };
        // For one lane `left` counts the detectors left in each sector.
        std::uint16_t* const mask = ws.det_mask.data();
        const std::uint8_t* const sector = model_->detector_sector().data();
        const int proof = pass_plan_->proof_sector();
        int left[2] = {ws.fired_in[0], ws.fired_in[1]};
        each_detector([&](std::size_t d, std::uint16_t m) {
            mask[d] ^= m;
            if (W == 1) left[sector[d]] += 2 * mask[d] - 1;
        });
        std::uint32_t bad = left[0] + left[1] != 0, proof_bad = proof >= 0 && left[proof] != 0;
        for (std::size_t d = 0; W > 1 && d < ws.det_mask.size(); ++d) {
            bad |= mask[d];
            proof_bad |= sector[d] == proof ? mask[d] : 0U;
        }
        each_detector([&](std::size_t d, std::uint16_t m) { mask[d] ^= m; });
        ws.proof_bad = proof_bad;
        proven &= ~bad;
        ws.memo_bad = bad;
        double* cost = ws.lane_cost.data();
        for (int l = 0; l < W && proven; ++l) cost[l] = 0.0;
        for (int k = 0; k < K && proven; ++k) {
            const std::size_t j = static_cast<std::size_t>(nz[k]);
            std::uint32_t m = pm[j] & proven;
            while (m) {
                const int l = std::countr_zero(m);
                cost[l] += lam[j];
                m &= m - 1U;
            }
        }
        for (std::uint32_t rest = commit_word_.empty() ? 0U : proven; rest; rest &= rest - 1U) {
            const int l = std::countr_zero(rest);
            std::uint64_t word = 0;
            for (int k = 0; k < K; ++k)
                if ((pm[static_cast<std::size_t>(nz[k])] >> l) & 1U) word ^= commit_word_[static_cast<std::size_t>(nz[k])];
            if (offer_word(ws, l, word, cost[l], 0U)) keep |= 1U << l;
        }
    }
    for (int l = 0; l < W; ++l) {
        if (!((proven >> l) & 1U)) continue;
        newly |= 1U << l;
        // A whole-syndrome candidate dearer than the lane's whole-syndrome best is no better (consider), so its
        // parents are listed only as the path's end; it is counted as consider counts it.
        const std::size_t L = static_cast<std::size_t>(l);
        if (!((keep >> l) & 1U) && ws.best_valid[L] && ws.best_tier[L] == 0U && ws.lane_cost[L] > ws.best_cost[L]) {
            ws.counters.candidates_proven += 1;
            continue;
        }
        const ParentList parents = lane_parents(ws, l, ws.parent_mask.data(),
                                                {ws.nonzero_parents.data(), static_cast<std::size_t>(ws.nonzero_count)});
        if ((keep >> l) & 1U) keep_end(ws, path, l, kWholeEnd, parents);
        consider(ws, l, parents, SectorRoute::Threshold, path, cycle, ws.lane_cost[L]);
    }
    if (settled(1, newly != 0U)) return newly;
    // Route 2: locally valid hard decisions, lifted through the forest.
    std::uint32_t lift_lanes = lanes;
    for (int s = 0; s < 2; ++s) {
        // A sector not visited since its state was established (the other
        // sector of a serial checkpoint, or a sector whose visit ended in
        // its own local check) is not checked again.
        ensure_satisfied(ws, s, lanes);
        lift_lanes &= ws.sector[s].satisfied;
    }
    std::uint32_t lifted_lanes = 0, feasible_lanes = 0;
    if (lift_lanes) {
        if (settled(2, newly != 0U)) return newly;
        const std::uint32_t lift_repaired = (ws.sector[0].repair_attempted & ws.sector[0].satisfied) |
                                            (ws.sector[1].repair_attempted & ws.sector[1].satisfied);
        ensure_hard_bytes(ws, 0);
        ensure_hard_bytes(ws, 1);
        const int gx = model_->sector(0).columns;
        const int gz = model_->sector(1).columns;
        // A lane lifted at the previous checkpoint from the same thresholds and the same local decisions.
        std::uint32_t again = same_thresholds ? lift_lanes & ws.memo_lifted : 0U;
        for (int s = 0; s < 2 && again; ++s) {
            const std::uint8_t* now = ws.sector[s].hard.data();
            const std::uint8_t* then = ws.memo_hard[s].data();
            const std::size_t bytes = static_cast<std::size_t>(model_->sector(s).columns) * static_cast<std::size_t>(W);
            if (std::memcmp(now, then, bytes) == 0) continue;
            for (std::size_t i = 0; i < bytes; ++i)
                if (now[i] != then[i]) again &= ~(1U << (i % static_cast<std::size_t>(W)));
        }
        for (std::uint32_t m = again & ws.memo_feasible; m; m &= m - 1U) {
            const int l = std::countr_zero(m);
            ws.counters.candidates_proven += 1;
            if ((lift_repaired >> l) & 1U) ++ws.counters.sector_repair_valid;
            newly |= 1U << l;
        }
        lifted_lanes = lift_lanes;
        feasible_lanes = again & ws.memo_feasible;
        const std::uint32_t run = lift_lanes & ~again;
        const sector_detail::LiftPlan& forest = model_->lift();
        // A lifted lane: the current local certificates (a local check or a
        // certified local solve) and A f = u already imply the original
        // syndrome through H_s = Hbar_s A_s. Re-prove only in debug.
        const bool voting = !commit_word_.empty();
        const auto lifted = [&](int l, ParentList parents, double cost, std::uint64_t word) {
#ifndef NDEBUG
            ws.lift_out.assign(N, 0U);
            for (const int j : parents) ws.lift_out[static_cast<std::size_t>(j)] = 1U;
            if (!model_->verify_syndrome(ws.lift_out.data(), ws.syndrome_rows[static_cast<std::size_t>(l)]))
                LDPC_THROW("sector: locally certified lift failed original syndrome proof");
#endif
            if (voting && offer_word(ws, l, word, cost, 0U)) keep_end(ws, path, l, kWholeEnd, parents);
            consider(ws, l, parents, ((lift_repaired >> l) & 1U)
                ? SectorRoute::SectorRepair : SectorRoute::Lift, path, cycle, cost);
            if ((lift_repaired >> l) & 1U) ++ws.counters.sector_repair_valid;
            newly |= 1U << l;
            feasible_lanes |= 1U << l;
        };
        if (W > 1 && run) {
            // Lift the tile's lane words of the local decisions (the hard cache,
            // repaired lanes included). A permutation fixes every parent bit
            // independently of the seed. Otherwise one forest traversal serves the tile.
            // The words are sized on a workspace's first tile lift. A lane
            // lifted again from unchanged inputs is neither scored nor offered.
            const std::size_t words = static_cast<std::size_t>(forest.groups()) + N + forest.scratch_size();
            if (ws.lift_words.size() < words) ws.lift_words.resize(words);
            std::uint16_t* u = ws.lift_words.data();
            std::uint16_t* out = u + forest.groups();
            const std::size_t w = static_cast<std::size_t>(W);
            std::uint32_t feasible = run;
            if (permutation_sector_ >= 0) {
                const auto& parent = model_->sector(permutation_sector_).group_parent_ind;
                const auto* hard = ws.sector[permutation_sector_].hard.data();
                for (std::size_t a = 0; a < N; ++a)
                    out[parent[a]] = sector_detail::lane_word(hard + a * w, W);
            } else {
                sector_detail::lane_words(ws.sector[0].hard.data(), gx, W, u);
                sector_detail::lane_words(ws.sector[1].hard.data(), gz, W, u + gx);
                feasible &= ~static_cast<std::uint32_t>(forest.lift_lanes(u, ws.parent_mask.data(), out, out + N));
            }
            // Each feasible lane's J(f) from the words: configuration_cost's
            // ascending-parent sum of lambda in double, over the nonzero words
            // only (a zero bit adds nothing), so every lane's sequence is the
            // byte scorer's. Route 1 is done with these scratch arrays.
            const double* lam = model_->llr().data();
            int* nz = ws.lift_nonzero.data();  // its own list: parent_mask's stays for the logical-sector route
            double* cost = ws.lane_cost.data();
            const int K = feasible ? ws.kernels->nonzero_masks(out, static_cast<int>(N), nz) : 0;
            std::uint64_t word[16] = {};
            for (int l = 0; l < W; ++l) cost[l] = 0.0;
            for (int k = 0; k < K; ++k) {
                const std::size_t j = static_cast<std::size_t>(nz[k]);
                for (std::uint32_t m = out[j] & feasible; m; m &= m - 1U) {
                    const int l = std::countr_zero(m);
                    cost[l] += lam[j];
                    if (voting) word[l] ^= commit_word_[j];
                }
            }
            for (int l = 0; l < W; ++l) {
                if (!((feasible >> l) & 1U)) continue;
                lifted(l, lane_parents(ws, l, out, {nz, static_cast<std::size_t>(K)}), cost[l], word[l]);
            }
        } else if (W == 1 && (run & 1U)) {
            if (const auto parents = lift_listed(ws)) {
                std::uint64_t word = 0;
                for (const int j : *parents) word ^= voting ? commit_word_[static_cast<std::size_t>(j)] : 0U;
                lifted(0, *parents, configuration_cost(*parents), word);
            }
        }
        if (zero_messages)
            for (int s = 0; s < 2; ++s) ws.memo_hard[s].assign(ws.sector[s].hard.begin(), ws.sector[s].hard.begin() +
                static_cast<std::ptrdiff_t>(model_->sector(s).columns) * W);
    }
    ws.memo_valid = zero_messages;
    ws.memo_lifted = lifted_lanes;
    ws.memo_feasible = feasible_lanes;
    if (pass_plan_->proof_sector() >= 0 && !settled(3, newly != 0U))
        newly |= evaluate_logical_sector(ws, path, cycle, lanes);
    return newly;
}

// A f = u is linear over GF(2) and the forest fixed, so the schedule's flips are the XOR, over the seeded
// endpoints and the set group bits, of each one's tree path to its root, and a closed root's residual is the
// parity of the walks that end on it. The seed is parent_mask's nonzero list (one lane: its words are the
// seed's bytes), so a walk-by-walk lift reads neither every parent nor every group. Each walk is at most
// lift_height_ steps: where the walks could outnumber the schedule's steps the schedule runs, on the same inputs.
template <typename T>
std::optional<sector_detail::ParentList> SectorDecoder<T>::lift_listed(Workspace& ws) const {
    const sector_detail::LiftPlan& forest = model_->lift();
    const std::size_t gx = static_cast<std::size_t>(model_->sector(0).columns);
    const std::size_t gz = static_cast<std::size_t>(model_->sector(1).columns);
    const std::uint8_t* hard[2] = {ws.sector[0].hard.data(), ws.sector[1].hard.data()};
    // List each sector's set groups once. The count bounds the walk cost and the same indices start the walks.
    int* const x = ws.lift_nonzero.data();
    const int nx = kernels_.set_bytes(hard[0], static_cast<int>(gx), x);
    int* const z = nx ? x + nx : x;
    const int nz = kernels_.set_bytes(hard[1], static_cast<int>(gz), z);
    if (permutation_sector_ >= 0) {
        // At most one list is non-empty, so its indices are in that sector's group order.
        const int* parent = model_->sector(permutation_sector_).group_parent_ind.data();
        for (int i = 0; i < nx + nz; ++i) ws.flips.flip(parent[x[i]]);
        return ws.flips.take(ws.candidate.data());
    }
    const std::size_t walks = 2U * static_cast<std::size_t>(ws.nonzero_count) + static_cast<std::size_t>(nx + nz);
    if (walks * static_cast<std::size_t>(lift_height_) > gx + gz) {
        std::uint8_t* u = ws.lift_u.data();
        std::copy_n(hard[0], gx, u);
        std::copy_n(hard[1], gz, u + gx);
        gather_beliefs(ws, 0, ws.lift_seed.data());
        if (!forest.lift(u, ws.lift_seed.data(), ws.lift_out.data(), ws.lift_residual.data())) return std::nullopt;
        return set_positions(ws.lift_out.data(), model_->parent_count(), ws.candidate);
    }
    const auto parents = forest.tree_parents();
    const auto edges = forest.tree_edges();
    const auto endpoints = forest.endpoints();
    std::uint8_t* residual = ws.lift_residual.data();
    for (const int root : lift_closed_roots_) residual[static_cast<std::size_t>(root)] = 0U;
    const auto walk = [&](int v) {
        for (int up; (up = parents[static_cast<std::size_t>(v)]) >= 0; v = up)
            ws.flips.flip(edges[static_cast<std::size_t>(v)]);
        residual[static_cast<std::size_t>(v)] ^= 1U;  // its root (the free boundary's is never read)
    };
    for (int k = 0; k < ws.nonzero_count; ++k) {
        const int j = ws.nonzero_parents[static_cast<std::size_t>(k)];
        ws.flips.flip(j);
        const auto& ends = endpoints[static_cast<std::size_t>(j)];
        if (ends.a >= 0) walk(ends.a);
        if (ends.b >= 0) walk(ends.b);
    }
    for (int i = 0; i < nx; ++i) walk(x[i]);
    for (int i = 0; i < nz; ++i) walk(static_cast<int>(gx) + z[i]);
    const ParentList list = ws.flips.take(ws.candidate.data());
    for (const int root : lift_closed_roots_)
        if (residual[static_cast<std::size_t>(root)]) return std::nullopt;
    return list;
}

// Tier 2, after the whole-syndrome routes have read this checkpoint's thresholds (parent_mask). Route T: the
// thresholded beliefs satisfy sector s's original rows. Route L: sector s is locally satisfied and its latest
// visit consumed the other sector's publication. Each proven lane offers u_s's canonical lift.
template <typename T>
std::uint32_t SectorDecoder<T>::evaluate_logical_sector(Workspace& ws, int path, int cycle,
                                                        std::uint32_t lanes) const {
    const int W = ws.width;
    const int s = pass_plan_->proof_sector();
    const SectorGraph& g = model_->sector(s);
    const std::uint16_t* pm = ws.parent_mask.data();
    // The whole-syndrome check also records the proof sector's violated lanes. A repeated threshold
    // keeps both masks and the same nonzero list. The active set only shrinks within this path.
    const std::uint32_t proven = lanes & ~ws.proof_bad;
    // A path whose whole-syndrome proof is offered votes with that one, any other with its cheapest sector proof.
    const auto votes = [&](int lane) {
        return !commit_word_.empty() && !(((ws.own >> lane) & 1U) && ws.own_vote[static_cast<std::size_t>(lane)].tier == 0U);
    };
    // A whole-syndrome proof outranks every sector-only proof. Count the latter without
    // listing its groups, unless they vote.
    const auto idle = [&](int lane) {
        const auto l = static_cast<std::size_t>(lane);
        if (!ws.best_valid[l] || ws.best_tier[l] != 0U || votes(lane)) return false;
        ++ws.counters.candidates_proven;
        return true;
    };
    const auto offer = [&](int lane, ParentList groups, SectorRoute route) {
        const double cost = sector_cost(groups);
        if (votes(lane)) {
            std::uint64_t word = 0;
            for (const int a : groups) word ^= commit_group_word_[static_cast<std::size_t>(a)];
            if (offer_word(ws, lane, word, cost, 1U)) keep_end(ws, path, lane, kSectorEnd, groups);
        }
        consider_sector(ws, lane, groups, cost, route, path, cycle, true);
    };
    // Only parents in the threshold list can flip their group's parity.
    const std::vector<int>& group_of = model_->group_of(s);
    for (int l = 0; l < W; ++l) {
        if (!((proven >> l) & 1U) || idle(l)) continue;
        for (int k = 0; k < ws.nonzero_count; ++k) {
            const auto j = static_cast<std::size_t>(ws.nonzero_parents[static_cast<std::size_t>(k)]);
            if (group_of[j] >= 0 && ((pm[j] >> l) & 1U)) ws.flips.flip(group_of[j]);
        }
        offer(l, ws.flips.take(ws.lift_nonzero.data()), SectorRoute::Threshold);
    }
    std::uint32_t newly = proven;
    if (!((pass_plan_->visits(path)[static_cast<std::size_t>(cycle) + 1].consumed >> s) & 1U)) return newly;
    ensure_satisfied(ws, s, lanes);
    const std::uint32_t local = lanes & ws.sector[s].satisfied;
    if (!local) return newly;
    const std::uint32_t repaired = ws.sector[s].repair_attempted & ws.sector[s].satisfied;
    ensure_hard_bytes(ws, s);
    for (int l = 0; l < W; ++l) {
        if (!((local >> l) & 1U)) continue;
        const bool solved = (repaired >> l) & 1U;
        ws.counters.sector_repair_valid += solved;
        if (idle(l)) continue;
        const std::uint8_t* const hard = ws.sector[s].hard.data();
        std::uint8_t* const u = ws.lift_u.data();
        if (W > 1) copy_lane(hard, W, l, static_cast<std::size_t>(g.columns), u);
        offer(l, set_positions(W > 1 ? u : hard, g.columns, ws.lift_nonzero), solved ? SectorRoute::SectorRepair : SectorRoute::Lift);
    }
    return newly | local;
}

template <typename T>
double SectorDecoder<T>::sector_cost(ParentList groups) const noexcept {
    double cost = 0.0;
    for (const int a : groups) cost += static_cast<double>(alpha0_[pass_plan_->proof_sector()][static_cast<std::size_t>(a)]);
    return cost;
}

template <typename T>
sector_detail::ParentList SectorDecoder<T>::canonical_parents(Workspace& ws, ParentList groups) const {
    model_->canonical_lift(pass_plan_->proof_sector(), groups, [&](int j) { ws.flips.flip(j); });
    return ws.flips.take(ws.candidate.data());
}

// A tier-2 candidate: u_s's canonical lift (L f = Lbar u_s), scored sum_{u_a = 1} alpha0_{s,a}.
template <typename T>
sector_detail::ParentList SectorDecoder<T>::consider_sector(Workspace& ws, int lane, ParentList groups, double cost,
                                                            SectorRoute route, int path, int cycle, bool offer_only) const {
    // Count an outranked proof without forming its canonical lift.
    const std::size_t L = static_cast<std::size_t>(lane);
    if (offer_only && ws.best_valid[L] && (ws.best_tier[L] == 0U || cost > ws.best_cost[L])) {
        ws.counters.candidates_proven += 1;
        return {};
    }
    const ParentList parents = canonical_parents(ws, groups);
    consider(ws, lane, parents, route, path, cycle, cost, true);
    return parents;
}

// ---------------------------------------------------------------------------
// one complete path
// ---------------------------------------------------------------------------
template <typename T>
std::uint32_t SectorDecoder<T>::run_path(Workspace& ws, int path, std::uint32_t lanes,
                                        bool rederive, const std::atomic<int>* cutoff,
                                        int* converged,
                                        std::atomic<int>* arrival) const {
    bind_path(ws, path);
    // Every in-sector message is republished at cycle 0 and an out-of-sector
    // slot is never written, so the stored messages need no reset between
    // paths.
    std::uint32_t valid = 0;
    std::uint32_t active = lanes;
    bool cut = false;  // the settled test stopped this path
    ws.stash_lanes = 0;
    ws.finished = 0;
    ws.own = 0;
    ws.arrival_admitted = false;
    for (int l = 0; l < ws.width; ++l) {
        (rederive ? ws.counters.paths_rederived : ws.counters.paths_started) += ((lanes >> l) & 1U);
    }
    std::fill(ws.path_conv.begin(), ws.path_conv.end(), std::numeric_limits<int>::max());
    const std::vector<SectorPassPlan::Visit>& visits = pass_plan_->visits(path);
    const bool pair = ws.share && path < ws.share->leaders && splits_pair(path);
    // On the path team, whether the shot was settled without this path, read before each visit and before each
    // checkpoint's evaluation. Only a later path than a proved one stops (every earlier path completes, so
    // path-order selection is independent of worker completion order); under arrival, every path once K tickets
    // are taken; under the complete round, a path that had not converged by the previous checkpoint once K paths
    // had (the cutoff lies before this checkpoint). Such a path is no candidate, so it stops without evaluating.
#ifdef LDPC_SECTOR_SPLIT_TESTING
    int seam_tests = 0;
#endif
    const auto settled_without = [&](int checkpoint) {
#ifdef LDPC_SECTOR_SPLIT_TESTING
        // The pass seam: the loser reports that it waits inside the pass, at that reading of the test, and waits
        // (bounded) until the test holds; the readings of the wait are past the seam's.
        if (sector_split_seam::pass_now != 0 && path == sector_split_seam::cut_loser.load()) {
            const int seam = sector_split_seam::cut_pass.load();
            if (seam != 0 && sector_split_seam::pass_now == (seam & 7) && checkpoint + 1 == seam / 64 &&
                ++sector_split_seam::pass_reads == ((seam >> 3) & 7)) {
                int idle = 0;
                sector_split_seam::cut_stage.compare_exchange_strong(idle, 1);
                bool held = false;
                for (long spin = 0; spin < (1L << 24) && !(held = ws.visit_stop(ws.visit_stop_context)); ++spin)
                    std::this_thread::yield();
                if (held) sector_split_seam::cut_pass_ended.store(seam & 63);
            }
        }
        if (converged && checkpoint >= 1 && path == sector_split_seam::cut_loser.load() &&
            !sector_split_seam::cut_retire.load() && !sector_split_seam::cut_evaluation.load() &&
            !sector_split_seam::cut_pass.load() && seam_tests++ == 1) {
            int idle = 0;
            if (sector_split_seam::cut_stage.compare_exchange_strong(idle, 1))
                while (sector_split_seam::cut_stage.load() < 2) std::this_thread::yield();
        }
#endif
        if (cutoff && path > cutoff->load(std::memory_order_relaxed)) return true;
        if (arrival && arrival->load(std::memory_order_relaxed) >= options_.correction_limit) return true;
        return converged && checkpoint >= 1 &&
               std::atomic_ref<int>(converged[checkpoint - 1]).load(std::memory_order_relaxed) >=
                   options_.correction_limit;
    };
    // The same test inside a visit (the visit kernels read it through the workspace), so a settled path abandons
    // its visit within sixteen rows of a horizontal iteration (the node lane: at its next tile, for the cutoff's part
    // of the test, or at its round's end) or 64 columns of a vertical one, rather than at the visit's end, and inside
    // the checkpoint's evaluation, which it leaves between two routes (evaluate_candidates). Cleared on every exit.
    struct SettledVisit { const decltype(settled_without)* test; int checkpoint; } settled_visit{&settled_without, -1};
    struct StopGuard {
        Workspace& w;
        ~StopGuard() {
            w.visit_stop = w.pass_stop = nullptr;
            w.visit_stop_context = nullptr;
            w.cutoff = nullptr;
            w.visit_stopped = w.evaluation_stopped = false;
        }
    } stop_guard{ws};
    sector_detail::seam_pass(0);
    if (cutoff || arrival || converged) {
        ws.cutoff = cutoff;
        ws.cutoff_path = path;
        ws.visit_stop = +[](const void* c) noexcept {
            const auto* v = static_cast<const SettledVisit*>(c);
            return (*v->test)(v->checkpoint);
        };
        ws.pass_stop = votes_ > 0 ? nullptr : ws.visit_stop;
        ws.visit_stop_context = &settled_visit;
    }
    for (int visit_index = 0; visit_index < static_cast<int>(visits.size()); ++visit_index) {
        const SectorPassPlan::Visit& visit = visits[static_cast<std::size_t>(visit_index)];
        if (!active) break;
        if (ws.one && !rederive && visit_index > 0 && visits[static_cast<std::size_t>(visit_index - 1)].checkpoint == 0 &&
            sector_detail::lanes_finish_whole(std::popcount(active), ws.width)) {
            valid |= finish_whole(ws, path, active);
            ws.stash_lanes &= ~ws.lanes_proved;
            break;
        }
        if (settled_without(visit.checkpoint)) {
            cut = true;
            break;
        }
        const int sector = visit.sector;
        const T* source = visit.marginal ? nullptr : ws.n[1 - sector].data();
        settled_visit.checkpoint = visit.checkpoint;
        if (ws.share && visit_index > 1 && path >= ws.share->leaders)
            for (int k = 0; k < ws.share->leaders && !ws.share->paths[k].halves.help(ws.share->member); ++k) {}
        if (pair && visit_index == 0)
            run_visit_pair(ws, path, active);
        else if (!pair || visit_index > 1)
            run_sector_visit(ws, path, sector, source,
                             path_exchange_[static_cast<std::size_t>(path)].warm && !visit.initial, visit.marginal,
                             visit.iterations, active, visit_index + 1 == static_cast<int>(visits.size()));
        // A visit the settled test abandons, during its iterations or before its checkpoint, counts as no pass, so
        // every counted pass but a path's first is evaluated at its checkpoint (to its end, unless the test holds
        // inside the evaluation).
        if (ws.visit_stopped || (visit.checkpoint >= 0 && settled_without(visit.checkpoint))) {
            cut = true;
            break;
        }
        for (int l = 0; l < ws.width; ++l) {
            ws.counters.passes_run += ((active >> l) & 1U);
            if (!visit.marginal) ws.counters.feedback_visits += ((active >> l) & 1U);
        }
        if (visit.checkpoint < 0) continue;
        for (int l = 0; l < ws.width; ++l) {
            ws.counters.checkpoints_run += ((active >> l) & 1U);
        }
        // (A first-stage state read again proved nothing here, and a sector repair's holds no thresholds.)
        const bool state_only = ws.first_stage == Workspace::FirstStage::Only;
        const std::uint32_t newly = state_only && pass_plan_->proof_sector() >= 0
            ? 0U : evaluate_candidates(ws, path, visit.checkpoint, active);
        // The settled test held inside the evaluation before it had proved anything: the path ends cut, as after
        // a visit the test stopped.
        if (ws.evaluation_stopped) {
            cut = true;
            break;
        }
        valid |= newly;
        ws.lanes_proved |= newly;
        ws.stash_lanes &= ~newly;
        if (ws.leave && path == 0) {
            const std::uint32_t live = lanes & ~ws.certified;  // those this path proved without a certificate too
            if (sector_detail::tile_leaves(std::popcount(live), ws.width)) {
                ws.left = live;
                ws.left_proved = live & valid;
                ws.stash_lanes = 0;
                break;
            }
        }
        // In a mixed plan a two-pass path finishes at checkpoint 0. Its terminal solve covers that state.
        if (visit.checkpoint == 0 && !ws.stage0_saved.empty() && visits.size() > 2 &&
            ws.first_stage != Workspace::FirstStage::Skip)
            save_first_stage(ws, path, active & ~newly);
        if (state_only) break;
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (converged && visit.checkpoint == 0 && path == sector_split_seam::cut_loser.load() &&
            sector_split_seam::cut_retire.load()) {
            int idle = 0;
            if (sector_split_seam::cut_stage.compare_exchange_strong(idle, 1))
                while (sector_split_seam::cut_stage.load() < 2 ||
                       std::atomic_ref<int>(converged[0]).load() < options_.correction_limit)
                    std::this_thread::yield();
        }
#endif
        if (!ws.path_conv.empty()) {
            // A lane retiring below converges at this checkpoint. A lane still running when K paths have
            // converged by it (k_bound, or the path team's `converged` count) cannot converge by the final
            // cutoff, so it stops here; on the path team (one lane a workspace) that count is the settled test's,
            // so the path ends cut and runs no repair, as one the test stopped before this checkpoint.
            const std::uint32_t converging = visit.can_stop ? active & valid : 0U;
            if (arrival && converging)
                ws.arrival_admitted = arrival->fetch_add(1, std::memory_order_relaxed) < options_.correction_limit;
            for (int l = 0; l < ws.width; ++l) {
                if ((converging >> l) & 1U) {
                    ws.path_conv[static_cast<std::size_t>(l)] = visit.checkpoint;
                } else if (converged ? std::atomic_ref<int>(converged[visit.checkpoint]).load(std::memory_order_relaxed) >=
                                           options_.correction_limit
                                     : !ws.k_bound.empty() && ws.k_bound[static_cast<std::size_t>(l)] <= visit.checkpoint) {
                    active &= ~(1U << l);
                    if (converged) cut = true;
                }
            }
        }
        if (options_.stop_at_first_valid && visit.can_stop) active &= ~valid;
        active &= ~ws.certified;  // the unique-optimum exit (consider): no later checkpoint can matter
    }
    // The stashes save_first_stage left to the path's end, for the lanes it never proved (those an earlier path
    // proved saved nothing). A path the settled test cut is no candidate on a shot that has a proof, so no
    // first-stage repair reads its prices.
    if (ws.stash_lanes && !cut) {
        for (int l = 0; l < ws.width; ++l)
            if (((ws.stash_lanes & ~ws.lanes_proved) >> l) & 1U) stash_price(ws, path, l);
    }
    ws.stash_lanes = 0;
    ws.path_cut = cut;
    return valid;
}

template <typename T>
void SectorDecoder<T>::bind_path(Workspace& ws, int path, bool joint) const {
    const auto& numeric = path_numerics(static_cast<std::size_t>(path));
    ws.memo_valid = false;  // evaluate_candidates: no checkpoint of this path has run
    ws.precision = path_precisions_[static_cast<std::size_t>(path)];
    ws.normalization = numeric.normalization;
    ws.hard = joint || path_exchange_[static_cast<std::size_t>(path)].policy == SectorPriorPolicy::HardReweight;
    if (ws.hard) ws.targets = joint ? &joint_targets_ : &hard_targets_[static_cast<std::size_t>(path_targets_[static_cast<std::size_t>(path)])];
    if (ws.precision != SerialEnsembleMessagePrecision::Float) {
        for (int s = 0; s < 2; ++s) {
            auto& sector = ws.sector[s];
            if (ws.precision == SerialEnsembleMessagePrecision::Int16) {
                const auto block = path_i16_marginal_[static_cast<std::size_t>(path)];
                sector.i16.quantization = numeric.q16;
                sector.i16.initial_prior = initial_priors_i16_[s].empty() ? nullptr
                    : initial_priors_i16_[s].data() + block * alpha0_[s].size();
                sector.i16.prior_headroom = !initial_headroom_i16_[s].empty() && initial_headroom_i16_[s][block] != 0U;
            } else {
                sector.i8.quantization = numeric.q8;
                sector.i8.initial_prior = initial_priors_i8_[s].data() +
                    path_i8_marginal_[static_cast<std::size_t>(path)] * alpha0_[s].size();
            }
        }
    }
    // The path's code interface, of its own format (an int8 path, or an int16
    // path under sector_int16_codes)
    const auto own = path_prior_index_[static_cast<std::size_t>(path)];
    // A hard path publishes nothing and reads no interface, as a float hard path reads none.
    ws.code = ws.precision == SerialEnsembleMessagePrecision::Int8 && !ws.hard ? &code_interfaces_[own] : nullptr;
    ws.code_lanes = ws.code && !code_lanes_.empty() ? &code_lanes_[2U * own] : nullptr;
    ws.code16 = ws.precision == SerialEnsembleMessagePrecision::Int16 && !ws.hard && sector_int16_codes(options_)
        ? &code16_interfaces_[own] : nullptr;
    ws.code_lanes16 = ws.code16 && !code_lanes16_.empty() ? &code_lanes16_[2U * own] : nullptr;
    ws.defer = ws.code16 ? defers_publication<std::int16_t>(ws)
             : ws.code   ? defers_publication<std::int8_t>(ws)
                         : defers_float_publication(ws, path);
    ws.pending[0] = ws.pending[1] = false;
    ws.quiet_sector = -1;
}

template <typename T>
bool SectorDecoder<T>::splits_pair(int path) const noexcept {
    const std::vector<SectorPassPlan::Visit>& visits = pass_plan_->visits(path);
    return options_.intervisit_repair == SectorIntervisitRepair::Off &&
           visits.size() >= 2 && visits[0].marginal && visits[1].marginal && visits[0].checkpoint < 0 &&
           visits[0].sector != visits[1].sector;
}

// An initial visit rewrites every field of its sector it later reads, so another member's workspace needs only the shot's
// local syndromes (load_tile) and the path's numerics. That member ends its visit by swapping its state of the sector for
// the path's: the path's own member is at the other sector, whose visit reads nothing of this one.
template <typename T>
void SectorDecoder<T>::run_visit_pair(Workspace& ws, int path, std::uint32_t lanes) const {
    bool stopped = false;  // another member's visit
    // The path's own part is its first visit, whose state its later visits of that sector go on from, unless the second
    // visit's sector has more edges: the other member starts its own path late by the part it takes.
    const auto edges = [&](int visit) { return model_->local_graph(pass_plan_->visits(path)[visit].sector).edge_count; };
    const int longer = edges(1) > edges(0);
    ws.share->visits().run(2, ws.share->member, [&](int part, int member) {
        const SectorPassPlan::Visit& visit = pass_plan_->visits(path)[static_cast<std::size_t>(part ^ longer)];
        const int s = visit.sector;
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (path == (part ? sector_split_seam::helper_throw : sector_split_seam::worker_throw).load(std::memory_order_relaxed))
            LDPC_THROW("sector: split seam, visit " + std::to_string(part));
#endif
        const bool mine = member == ws.share->member;
        if (ws.visit_stop && ws.visit_stop(ws.visit_stop_context)) {  // as run_path before a visit
            (mine ? ws.visit_stopped : stopped) = true;
            return;
        }
        Workspace& own = mine ? ws : *single_workspaces_[static_cast<std::size_t>(member)];
        const detail::ScopeExit untested([&]() noexcept {
            if (mine) return;
            own.visit_stop = nullptr;
            own.visit_stop_context = nullptr;
            own.visit_stopped = false;
        });
        if (!mine) {
            bind_path(own, path);
            own.visit_stop = ws.visit_stop;
            own.visit_stop_context = ws.visit_stop_context;
        }
        run_sector_visit(own, path, s, nullptr, path_exchange_[static_cast<std::size_t>(path)].warm && !visit.initial, true,
                         visit.iterations, lanes);
        if (mine) return;
        stopped = own.visit_stopped;
        std::swap(ws.sector.at[s], own.sector.at[s]);
        std::swap(ws.n[s], own.n[s]);
        std::swap(ws.n_zero[s], own.n_zero[s]);
        ws.pending[s] = own.pending[s];
        ws.pending_initial[s] = own.pending_initial[s];
    });
    ws.visit_stopped |= stopped;
}
