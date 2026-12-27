// sector_decoder_entries.inc
//
// SectorDecoder<T>'s public entry points: the path team and its helpers, the
// path capacity, decode and decode_logical, the
// single-shot route (decode_shot, which answers the all-zero shifted syndrome
// itself, and run_single, with the persistent-team rule) and the batch rows.
//
// A fragment of sector_decoder.tpp, included at its own site inside namespace
// ldpc; it is not a self-contained header.

// ---------------------------------------------------------------------------
// public entry points
// ---------------------------------------------------------------------------
template <typename T>
int SectorDecoder<T>::path_team(int num_threads, int paths) const noexcept {
    if (paths == 0) paths = options_.paths;
#ifdef _OPENMP
    if (paths <= 1 || num_threads < 0 || num_threads == 1 || worker_rule_.cap() <= 1 ||
        omp_get_level() != 0 || detail::team_job_depth() != 0) return 1;
    // One path worker per physical core within the process budget and pool cap, for the count that a batch resolves.
    return worker_rule_.target(static_cast<std::size_t>(paths), detail::one_worker_a_core(
        batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::ForceSingle>(num_threads)));
#else
    (void)num_threads;
#endif
    return 1;
}

// A hand-over to a member on another L3 domain costs more than its visit saves: members share a path only where the whole
// team fits in the caller's domain. Apple silicon reports no L3; the cores of one L2 are the domain there.
template <typename T>
bool SectorDecoder<T>::in_one_domain(int threads) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    const int domain = static_cast<int>(runtime::darwin::cpu_topology().cores_per_l2);
#else
    const int domain = detail::calling_thread_team_cpus().domain_cores;
#endif
    return domain <= 0 || threads <= domain;
}

// A helper sharing a core with its worker through SMT stalls the team, so the split counts physical cores; an
// unspecified request keeps one thread a worker.
template <typename T>
int SectorDecoder<T>::split_helpers(int num_threads, int workers) const noexcept {
    if (!pair_split_ || workers < 2 || num_threads < 2 * workers || !in_one_domain(2 * workers)) return 0;
    return runtime::physical_core_budget() >= 2 * workers && runtime::hardware_worker_budget() >= 2 * workers
        ? workers : 0;
}

template <typename T>
PathCapacity SectorDecoder<T>::path_capacity() const noexcept {
    int workers = 1;
#ifdef _OPENMP
    if (worker_rule_.cap() > 1) workers = std::min(worker_rule_.cap(), detail::path_thread_capacity());
#endif
    return make_path_capacity(options_.paths, options_.paths, workers);
}

template <typename T>
bool SectorDecoder<T>::batch_uses_single_route(std::size_t shots, int num_threads, std::size_t nonzero,
                                               int paths) const noexcept {
    if (shots == 0 || options_.force_lane_width != 0) return false;
    if (shots == 1 || nonzero == 1) return true;
    const runtime::CallBudgetScope budget_scope;
    // Only the automatic count forms the team for a batch; an explicit count deals tiles.
    const int team = num_threads == 0 ? path_team(0, paths) : 1;
    if (team <= 1) return false;
    // The base rule, on the call's non-zero shots: no more of them than the team has workers. Every other call is
    // decided on its rows, zero rows included, so calls of one size take one route each call (decided on the
    // non-zero shots alone, a size whose non-zero count straddles the bound switches routes call by call, and a
    // tile region right after the path team's call shares its cores with the team's waiting workers).
    if (nonzero <= static_cast<std::size_t>(team)) return true;
    // The one-sector form (first valid path, every detector in one sector) runs its shots in turn on the team while
    // no more shots than the team has workers.
    if (options_.stop_at_first_valid_path && (model_->sector(0).rows == 0 || model_->sector(1).rows == 0))
        return shots <= static_cast<std::size_t>(team);
    // On two sectors each shot keeps every team worker busy on its paths, so the shots run in turn on the team while
    // the tiles would use no more workers than the team: up to team x lane width shots, the width capped at
    // kInTurnLaneCap, the widest at which that has been read (both routes publish the same bytes).
    const int lanes = std::min(kernels_.width, kInTurnLaneCap);
    if (shots > static_cast<std::size_t>(team) * static_cast<std::size_t>(std::max(1, lanes))) return false;
#ifdef _OPENMP
    // One shot fills a node worker. Once there are more shots than path workers, on x86 also no fewer than paths,
    // deal them independently if the batch can staff at least the same team.
    const int least = node_batch() ? 1 : paths > 0 ? paths : options_.paths;
    if (shots > static_cast<std::size_t>(team) && shots >= static_cast<std::size_t>(least) && node_visits() &&
        omp_get_thread_limit() >= team) return false;
#endif
    return true;
}

namespace sector_detail {
inline constexpr const char* kLogicalSectorPhysicalRefusal =
    "sector: a window under proof = logical_sector commits the logical sector only, so it publishes logical calls only";
// A window's model certifies its logical sector only inside its window, whose enclosing model shows the support.
inline constexpr const char* kLogicalSectorWindowModelRefusal =
    "sector: proof = logical_sector on a window's model certifies through its window only: decode through "
    "the window: Vibe(model, detector_rounds=..., window=...)";
}  // namespace sector_detail

template <typename T>
const std::vector<std::uint8_t>& SectorDecoder<T>::decode(detail::SyndromeView syndrome,
                                                          int num_threads) {
    const bool joins = pass_plan_->proof_sector() >= 0;
    if (joins && model_->logical_sector() != -1) {
        reset_call_witness();
        LDPC_THROW(sector_detail::kLogicalSectorWindowModelRefusal);
    }
    decode_shot(syndrome, num_threads);
    if (joins) join_shot(syndrome.data(), last_bits_.data(), false);
    return last_bits_;
}

template <typename T>
void SectorDecoder<T>::decode_shot(detail::SyndromeView syndrome, int num_threads, bool validated, bool logical,
                                   sector_detail::PathJobHost* host, std::vector<int>* support) {
    if (support) support->clear();
    // Reset before validation, as batch_decode does: a rejected call must not
    // republish the previous call's counters.
    reset_call_witness();
    terminal_pool_.deactivate();
    counters_.lane_width = single_kernels_.width;
    counters_.kernel = single_kernel_name_;
    if (!validated && !prevalidated_row_.matches(syndrome)) {
        syndrome_detail::validate(syndrome, model_->detector_count());
    }
    // For a zero shifted syndrome with non-negative costs, f = 0 is a
    // cheapest proof. Publish its fixed correction without reading a
    // workspace. An interrupted solve can leave refinement flags there.
    if (!model_->any_negative_llr() &&
        std::equal(syndrome.begin(), syndrome.end(), model_->syndrome_shift().begin())) {
        counters_.shots = counters_.tiles = counters_.zero_syndrome = 1;
        counters_.workers_used = 1;
        counters_.path_capacity = make_path_capacity(options_.paths, options_.paths, 0);
        last_result_ = ShotResult{SectorRoute::ZeroSyndrome, true, 0.0, -1, -1};
        if (support) return;  // window_support: no parent is deterministic, so f = 0 is the empty list
        const std::vector<std::uint8_t>& row = logical ? model_->logical_shift() : model_->fixed_bits();
        std::copy(row.begin(), row.end(), logical ? last_logicals_.begin() : last_bits_.begin());
        return;
    }
    const runtime::CallBudgetScope budget_scope;
    int workers = host ? options_.paths : path_team(num_threads);
    if (worker_terminals()) workers = prepare_terminal_workers(workers);
    const int helpers = host ? 0 : split_helpers(num_threads, workers);
    if (!host && !helpers) workers = shot_team(workers);
    prepare_single_workspaces(workers + helpers);
    counters_.workers_used = workers + helpers;
    Workspace& w0 = single_workspace(0);
    run_single(w0, syndrome.data(), workers, helpers,
               num_threads == 0 && workers > 1 ? runtime::hardware_worker_budget() : num_threads, host);
    // The paths ran on the team the call was given (its workers, not their helpers), or in turn on the caller.
    counters_.path_capacity = make_path_capacity(
        options_.paths, options_.paths,
        counters_.paths_started || counters().paths_started ? std::min(workers, counters_.workers_used) : 0);
    last_result_.route = static_cast<SectorRoute>(w0.best_route[0]);
    last_result_.valid = w0.best_valid[0] != 0U;
    last_result_.cost = w0.best_cost[0];
    last_result_.path = w0.best_path[0];
    last_result_.cycle = w0.best_cycle[0];
    const ParentList parents = w0.best_support[0].parents();
    // The call's row of the one correction it chose: a logical call reads only the logical row, a physical one only the
    // physical row, a window's only the list.
    if (support) support->assign(parents.begin(), parents.end());
    else publish_row(parents, logical ? last_logicals_.data() : last_bits_.data(), logical);
}

template <typename T>
const std::vector<int>* SectorDecoder<T>::window_support(detail::SyndromeView syndrome, int num_threads) {
    if (!batch_uses_single_route(1, num_threads) || model_->parent_count() != model_->input_parent_count()) return nullptr;
    decode_shot(syndrome, num_threads, true, false, nullptr, &last_support_);
    return &last_support_;
}

// The unique-optimum exit's certificate scratch, allocated on a workspace's first use.
template <typename T>
void SectorDecoder<T>::prepare_unique_exit(Workspace& ws) const {
    if (!unique_exit_ || !ws.optimum_y.empty()) return;
    ws.optimum_scratch.assign(static_cast<std::size_t>(model_->detector_count()), 0);
    ws.optimum_y.assign(static_cast<std::size_t>(model_->detector_count()), 0.0);
}

// The members' counts of the last path team, once. An open job can leave members out, as can a short OpenMP team.
template <typename T>
void SectorDecoder<T>::add_team_counters() const noexcept {
    std::uint64_t started = 0;
    for (int w = 0; w < uncounted_members_; ++w) {
        const Workspace& ws = *single_workspaces_[static_cast<std::size_t>(w)];
        if (ws.team_call != team_call_) continue;
        started += ws.counters.paths_started;
        if (w > 0) counters_.accumulate(ws.counters);
    }
    if (uncounted_members_ > 0 && uncounted_paths_ > 0)
        counters_.paths_skipped += static_cast<std::uint64_t>(uncounted_paths_) - started;
    uncounted_members_ = 0;
}

// The members that one shot's paths take of a team of `workers`. On Apple silicon a member off the fast-class cores enters
// and leaves a job some tenths of a microsecond after the others, and runs its paths slower: a short shot
// (deal_first_claims) does not earn that back, so its team stays within the fast class. Which member runs which path
// decides no byte.
template <typename T>
int SectorDecoder<T>::shot_team(int workers) const noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    bool short_shot = short_shot_;
#ifdef LDPC_SECTOR_SPLIT_TESTING
    short_shot = short_shot && !sector_split_seam::whole_team.load(std::memory_order_relaxed);
#endif
    if (const int fast = runtime::darwin::fast_level_cpus(); short_shot && fast > 1) return std::min(workers, fast);
#endif
    return workers;
}

namespace sector_detail {
// The shots that go through the rounds of commit_votes together, in tiles a worker (at most twice as many): they bound what
// unsettled shots carry from path to path, and are enough that the wait at the end of a round stays small beside it.
inline constexpr std::size_t kCarriedTiles = 256;

// The order in which a team of `workers` starts a shot's paths, by their `expected` times. A shot that waits for every
// path (`needed` 0) starts the longest first. Where a path can end the shot, `needed` counts the paths up to the first
// that can: the team starts with its lowest paths, those needed in front and then the longest; the others follow by
// number.
inline void order_team_paths(const std::vector<std::int64_t>& expected, int needed, int workers,
                             std::vector<int>& order) {
    order.resize(expected.size());
    std::iota(order.begin(), order.end(), 0);
    const auto at = [&](int k) { return order.begin() + std::min<std::ptrdiff_t>(k, std::ssize(order)); };
    std::stable_sort(at(needed), needed > 0 ? at(std::max(needed, workers)) : order.end(), [&](int a, int b) {
        return expected[static_cast<std::size_t>(a)] > expected[static_cast<std::size_t>(b)];
    });
}
}  // namespace sector_detail

#if defined(__APPLE__) && defined(__aarch64__)
// The first claims of the team (Apple silicon, where the team's eight paths can outnumber the fast-class cores): the
// first paths of the team's order (sector_detail::order_team_paths), one a member, dealt from the front to the members
// on a fast-class core and from the back to the others: the caller's core now, a worker's as it last claimed. A member
// tries its own dealt path and then takes the first one left, so every path is claimed whatever members run, and a
// stale class costs time alone. A deal like the last one writes nothing, so the workers read it in their own caches.
// Each new order also says whether the shots are short (shot_team): kShortShotNs is the work, all paths together, at
// which a team of the fast class and one of eight members take the same time.
inline bool on_fast_core() noexcept {
    std::size_t cpu = 0;
    return pthread_cpu_number_np(&cpu) == 0 && static_cast<int>(cpu) >= runtime::darwin::fast_level_first_cpu();
}

template <typename T>
void SectorDecoder<T>::deal_first_claims(int workers, int paths) {
    // The first calls sort more often, since the times start at zero.
    if (path_order_.size() != static_cast<std::size_t>(paths) || static_cast<int>(first_claims_.size()) != workers ||
        team_call_ % kSortCalls == 0 || std::has_single_bit(team_call_)) {
        std::vector<std::int64_t> ticks(static_cast<std::size_t>(paths));
        for (std::size_t k = 0; k < ticks.size(); ++k)
            ticks[k] = std::atomic_ref(path_claims_[k].expected).load(std::memory_order_relaxed);
        sector_detail::order_team_paths(ticks, needed_paths(), workers, path_order_);
        short_shot_ = runtime::darwin::ticks_to_ns(std::accumulate(ticks.begin(), ticks.end(), std::int64_t{0})) < kShortShotNs;
    }
    first_claims_.resize(static_cast<std::size_t>(workers), paths);
    member_class_.resize(static_cast<std::size_t>(workers));
    if (const bool fast = on_fast_core(); member_class_[0].fast != fast) member_class_[0].fast = fast;
    std::size_t front = 0, back = std::min(path_order_.size(), static_cast<std::size_t>(workers));
    for (int member = 0; member < workers; ++member) {
        const bool fast = member_class_[static_cast<std::size_t>(member)].fast;
        const int path = front == back ? paths : fast ? path_order_[front++] : path_order_[--back];
        if (int& to = first_claims_[static_cast<std::size_t>(member)]; to != path) to = path;
    }
#ifdef LDPC_SECTOR_SPLIT_TESTING
    unsigned dealt = 0U;
    for (const int path : first_claims_) dealt |= path < std::min(paths, 32) ? 1U << path : 0U;
    sector_split_seam::first_dealt.store(dealt);
#endif
}
#endif

// One shot in lane 0 of the W = 1 workspaces. `workers == 1` is the tiled
// route on one lane; `workers > 1` runs the paths on a worker team and then
// applies the same selection and terminal stage as the tiled route.
template <typename T>
void SectorDecoder<T>::run_single(Workspace& w0, const std::uint8_t* syndrome, int workers, int helpers,
                                  [[maybe_unused]] int requested, [[maybe_unused]] sector_detail::PathJobHost* host) {
    const std::uint8_t* rows[16] = {nullptr};
    rows[0] = syndrome;
    add_team_counters();  // the previous shot's, before its members clear them
    w0.counters.reset();
    uncounted_paths_ = 0;
    // Each worker clears its own counters on entry. Publish just this call's work, including on a rethrow.
    const detail::ScopeExit publish([&]() noexcept {
        counters_.accumulate(w0.counters);
        uncounted_members_ = workers + helpers;
    });
    if (workers == 1) {
        prepare_unique_exit(w0);
        run_tile(w0, rows, 1, true);
        return;
    }
#ifdef _OPENMP
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    const std::uint64_t team_call = w0.team_call = ++team_call_;
    // Both callers answer ordinary zero rows first. With negative costs, f = 0 competes as
    // the first candidate on a zero shifted target. Otherwise each member can load in parallel.
    const auto& shift = model_->syndrome_shift();
    const bool seeded = model_->any_negative_llr() && std::equal(shift.begin(), shift.end(), syndrome);
    const bool load_in_team = !seeded;
    if (!load_in_team) load_tile(w0, rows, 1);
    w0.counters.tiles += 1;
    w0.counters.shots += 1;
    const int M = options_.paths;
    const bool limited = options_.correction_limit > 0;
    // Sized by the path count: a model with
    // no stochastic parent has N = 0 and every slot is empty. The guard vector
    // is assigned last, so an allocation that throws leaves the guard unmet and
    // the next call sizes every vector again.
    // Each path's bits slot starts on its own cache line (S bytes a slot), as does its record, so the workers
    // filing their paths share no line.
    const std::size_t S = (N + 63U) & ~std::size_t{63};
    const bool staged = first_stage_repair();
    if (path_records_.size() != static_cast<std::size_t>(M)) {
        if (limited) team_converged_.assign(static_cast<std::size_t>(pass_plan_->checkpoint_count()), 0);
        if (staged && options_.ensemble_b_price && pass_plan_->proof_sector() >= 0)
            path_price_.assign(2 * static_cast<std::size_t>(M), 0.0);
        if (sector_detail::sector_row_repair(options_)) {
            path_bits_.assign(static_cast<std::size_t>(M) * S, 0U);
            path_rows_.assign(static_cast<std::size_t>(M) * static_cast<std::size_t>(
                model_->local_graph(0).columns + model_->local_graph(1).columns), T(0));
        }
        if (votes_ > 0) path_votes_.assign(static_cast<std::size_t>(M), PathVote{});
        path_claims_.assign(static_cast<std::size_t>(M), PathClaim{});
        path_parts_ = std::make_unique<PathParts[]>(static_cast<std::size_t>(M));
        path_records_.assign(static_cast<std::size_t>(M), PathRecord{});
    }
    // A seeded shot runs path 0 only under stop_at_first_valid_path (the
    // tiled route stops it there because a proof already exists).
    const int paths_to_run = (seeded && options_.stop_at_first_valid_path) ? 1 : M;
    int caller_last_path = -1;  // the path workspace 0 ran last (the terminal stage's)
    // the outranked terminal repair on the team (run_tile's rule: cost selection under proof = logical_sector). A
    // path that ends unproved solves no repair where the seed or a lower path's whole-syndrome proof is already
    // final: a path sets `whole` on its record once, after its run, so a set flag never changes, and such a proof
    // outranks the repaired candidate whichever paths end first. Which solves ran therefore follows the arrival
    // order, and the counts do not: each repair counts apart (path_repairs_, cleared as its path's repair starts)
    // and joins the call's counters after the join only where no lower path holds a proof, which is where a tile
    // solves. A solve the rule drops ran before the lower proof arrived; a path the rule keeps saw no lower flag, so
    // it ran.
    bool outrank = pass_plan_->proof_sector() >= 0 && !limited && !options_.stop_at_first_valid_path &&
                   sector_detail::sector_per_path_repair(options_);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    outrank = outrank && !sector_split_seam::repair_every_path.load(std::memory_order_relaxed);
#endif
    if (outrank && path_repairs_.size() != static_cast<std::size_t>(M)) path_repairs_.resize(static_cast<std::size_t>(M));
    // How path k's BP ended in this call (PathRecord::bp).
    const auto bp_state = [&](int k) {
        const std::uint64_t word =
            std::atomic_ref(path_records_[static_cast<std::size_t>(k)].bp).load(std::memory_order_acquire);
        return (word >> 2) == team_call ? static_cast<std::uint8_t>(word & 3U) : PathRecord::kRunning;
    };
    const auto any_proved = [&]() {
        for (int k = 0; k < paths_to_run; ++k)
            if (bp_state(k) >= PathRecord::kProved) return true;
        return false;
    };
    // Each path has one atomic claim (PathClaim). It communicates ownership only. The team join publishes results,
    // including when the caller finishes before all workers enter. The caller claims its first path before the job, so
    // it runs one whatever the workers do.
    int first_path = 0;
#if defined(__APPLE__) && defined(__aarch64__)
    deal_first_claims(workers, paths_to_run);
    first_path = first_claims_.front();
#endif
    std::atomic_ref(path_claims_[static_cast<std::size_t>(first_path)].call).store(team_call, std::memory_order_relaxed);
    const auto claim = [&](int k) {
        std::atomic_ref call(path_claims_[static_cast<std::size_t>(k)].call);
        std::uint64_t seen = call.load(std::memory_order_relaxed);
        return seen != team_call && call.compare_exchange_strong(seen, team_call, std::memory_order_relaxed);
    };
    // The paths that give parts to other members (TeamShare): every path where the team has helpers; else, where a visit
    // is worth its hand-over, the first paths that can settle the shot, since most shots end with them. As many of the
    // members that start on a later path then first take an initial visit of one of those each.
    const int leaders = helpers ? paths_to_run
                      : pair_shared_ && !host && needed_paths() < std::min(workers, paths_to_run) && in_one_domain(workers)
                      ? needed_paths() : 0;
    for (int k = 0; k < leaders; ++k) path_parts_[static_cast<std::size_t>(k)].visits.reset();
    // Where the member that starts on `path` stands among those. Its own path ends later by that visit, so the hard paths
    // come first: they publish nothing and end before the soft ones where a shot needs every path.
    const auto place = [&](int path) {
        const auto soft = [&](int p) { return path_exchange_[static_cast<std::size_t>(p)].policy != SectorPriorPolicy::HardReweight; };
        int before = 0;
        for (int p = leaders; p < std::min(workers, paths_to_run); ++p)
            before += soft(p) != soft(path) ? soft(path) : p < path;
        return before;
    };
    // The paths whose BP has not ended. Relaxed, as is the cutoff below: they end a member's help and order no data.
    struct alignas(128) { std::atomic<int> count; } running{paths_to_run};
    // A member with no path of its own left: the lowest path no member has claimed; on Apple silicon the first one left
    // in the team's order (order 1), or for a first claim made on a slower core (-1) the last one, of the paths the
    // team starts with where a path can end the shot. Order 0 is the path order there too.
    const auto claim_next = [&]([[maybe_unused]] int order) {
#if defined(__APPLE__) && defined(__aarch64__)
        const int start = needed_paths() > 0 ? std::min(workers, paths_to_run) : paths_to_run;
        for (int i = 0; i < paths_to_run; ++i) {
            const int at = order < 0 && i < start ? start - 1 - i : i;
            const int k = order == 0 ? i : path_order_[static_cast<std::size_t>(at)];
            if (claim(k)) return k;
        }
#else
        for (int k = 1; k < paths_to_run; ++k)  // path 0 is the caller's
            if (claim(k)) return k;
#endif
        return paths_to_run;
    };
    // On a cache line of its own: every later path reads it all the time, and it changes once or twice a shot.
    struct alignas(128) { std::atomic<int> path; } cut{paths_to_run};
    std::atomic<int>& cutoff = cut.path;
    // The votes on the team (commit_votes; settled_lanes' rule after each path): the first path by which the paths up to
    // it, every one filed, settle what the window commits, else the path count. Each path's vote is its own, so what a
    // tile finds is found by the member that files the last of them. `filed` is stored and read in one order for all
    // members, so of two that file at the same moment at least one reads both.
    const bool voting = votes_ > 0;
    const auto settled_path = [&]() {
        const PathVote* best = nullptr;
        for (int m = 0; m < paths_to_run; ++m) {
            const PathVote& vote = path_votes_[static_cast<std::size_t>(m)];
            if (std::atomic_ref(const_cast<std::uint64_t&>(vote.filed)).load(std::memory_order_seq_cst) != team_call) break;
            if (!vote.voted) continue;
            if (!best || vote.own.precedes(best->own)) best = &vote;
            int votes = 0;
            for (int i = 0; i <= m; ++i) {
                const PathVote& other = path_votes_[static_cast<std::size_t>(i)];
                votes += other.voted && other.own.word == best->own.word;
            }
            if (settles(votes, m + 1)) return m;
        }
        return paths_to_run;
    };
    // arrival_cutoff: the team's tickets, taken as convergences arrive;
    // a path whose first ticket is below K is a candidate, and once K are taken every other path stops at its
    // next visit boundary (no per-checkpoint count).
    std::atomic<int> tickets{0};
    std::atomic<int>* const arrival = limited && options_.arrival_cutoff ? &tickets : nullptr;
    // correction_limit: [checkpoint] the paths seen converging by it, as the tiled route counts them; a
    // path still running at a checkpoint where it reaches K cannot converge by the final cutoff and stops.
    int* const converged = limited && !arrival ? team_converged_.data() : nullptr;
    if (converged) std::fill(team_converged_.begin(), team_converged_.end(), 0);
    w0.counters.arrival_shots += arrival != nullptr;
    // The per-path body can throw (a repair solve under the every-path
    // policy: a solver's own validation, or an allocation), so it runs
    // under the repository's containment and the first failure is rethrown
    // on the calling thread after the region.
    detail::BatchShotFailure failure;
    int path_team_width = workers + helpers;  // the threads the path region ran (a short team runs fewer)
    // the team's places, as the serial ensemble's member team opens them: where the places list SMT siblings side
    // by side and the team fits on distinct cores (runtime::TeamCorePlacement::spreads), it opens with
    // proc_bind(spread), so no two members share a core; a team narrower than its
    // request (path_team caps it at the physical cores) also runs under runtime::TeamCorePlacement. Placement
    // only: the answer is the team's whatever the cores.
    // A host places its team itself.
    const int team_threads = host ? 1 : workers + helpers;
    const bool spread_clause = runtime::TeamCorePlacement::spreads(team_threads);
    const bool first_stage = !w0.stage0_saved.empty() && !seeded;
    // A spread clause belongs to the OpenMP region. The shared helper handles close bindings and the remaining declines.
    // The path job is open (detail::TeamJob::Open): its paths and their parts are claimed, so a worker that has not
    // entered when the caller runs out of both is left out and the call does not wait for it.
    auto* team = spread_clause ? nullptr : detail::calling_thread_team(team_threads);
    const bool own_team = host || team != nullptr;
    // The persistent team's places are its own; an OpenMP region's narrowed team takes runtime::TeamCorePlacement.
    const runtime::TeamCorePlacement cores(team_threads, own_team ? team_threads : std::max(requested, team_threads),
                                           spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
    const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : team_threads, spread_clause);
    // The first-stage repair on the team. It runs only where no path's BP proved the shot, and it reads only what the
    // paths saved by the end of their BP (under ensemble_b_price, every soft path's publication). Where a joint repair may
    // follow it runs after the paths, for a shot whose ends disagree alone. Elsewhere it joins them: each path
    // publishes how its BP ended. A worker whose own paths proved nothing has no path left to claim, so it waits for
    // the last BP, or leaves at the first proof; then it repairs the checkpoint-0 states its workspace saved and
    // prices them with its paths' terminal repairs. The other workers may still solve their terminal repairs.
    const auto bp_ended = [&](int k, std::uint8_t state) {
        std::atomic_ref(path_records_[static_cast<std::size_t>(k)].bp).store((team_call << 2) | state, std::memory_order_release);
        running.count.fetch_sub(1, std::memory_order_relaxed);
    };
    // A member with no path left to claim takes the parts that running paths give, the lowest path's first, until every
    // path's BP has ended or the shot is settled or failed.
    const auto help_paths = [&](int member) {
        const auto open = [&]() {
            return leaders > 0 && running.count.load(std::memory_order_relaxed) > 0 && !failure.skip(paths_to_run) &&
                   (!voting || cutoff.load(std::memory_order_relaxed) == paths_to_run);
        };
        for (detail::SpinWait wait; open();) {
            bool helped = false;
            for (int i = 0; i < leaders && !helped; ++i)
                helped = path_parts_[static_cast<std::size_t>(i)].visits.help(member) ||
                         path_parts_[static_cast<std::size_t>(i)].halves.help(member);
            if (helped) {
                wait = detail::SpinWait();
                if (member == 0) caller_last_path = -1;  // the visit took the place of that path's state
            } else if (!wait.pause()) {
                detail::SpinWait::hint();
                std::this_thread::yield();
            }
        }
    };
    const auto every_bp_unproved = [&]() {
        detail::SpinWait wait;
        while (!failure.skip(paths_to_run)) {  // a path that failed publishes no end
            int ended = 0;
            for (; ended < paths_to_run; ++ended) {
                const std::uint8_t state = bp_state(ended);
                if (state >= PathRecord::kProved) return false;
                if (state == PathRecord::kRunning) break;
            }
            if (ended == paths_to_run) return true;
            if (!wait.pause()) {
                detail::SpinWait::hint();
                std::this_thread::yield();
            }
        }
        return false;
    };
    const auto first_stage_body = [&](Workspace& ws, int tid) {
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if ((sector_split_seam::first_stage_throw.load() >> tid) & 1U)
            LDPC_THROW("sector: first-stage seam, workspace " + std::to_string(tid));
#endif
        repair_first_stages(ws, 0);
        if (path_price_.empty()) return;
        const auto held = [&](int k) {
            const int worker = path_records_[static_cast<std::size_t>(k)].worker;
            return std::pair<const Workspace*, int>(worker < 0 ? nullptr : &single_workspace(worker), 0);
        };
        const int count = price_paths(ws, held);
        for (int k = 0; k < paths_to_run; ++k) {
            if (path_records_[static_cast<std::size_t>(k)].worker != tid) continue;
            const auto at = static_cast<std::size_t>(k);  // the team's workspaces are one lane wide
            if (ws.kept_valid[at])
                path_price_[2 * at] = candidate_price(ws, held, count, ws.stages->terminal[at].parents());
            if (ws.stage0_saved[at] && ws.stage0_ok[at])
                path_price_[2 * at + 1] = candidate_price(ws, held, count, ws.stages->first[at].parents());
        }
    };
    const auto team_body = [&](int member, int width) {
      const runtime::TeamCorePlacement::Pin pin(cores, member);
#ifdef LDPC_SECTOR_SPLIT_TESTING
      if (member < 64) {
          // A persistent-team worker is no OpenMP thread, and libgomp binds a thread that asks its place to the
          // first place: the place that holds the CPU it runs on, read from the place list.
          int place = own_team ? -1 : omp_get_place_num();
#if defined(__linux__)
          if (own_team) {
              const int cpu = sched_getcpu();
              place = -1;
              for (int p = 0; p < omp_get_num_places() && place < 0; ++p) {
                  std::vector<int> ids(static_cast<std::size_t>(omp_get_place_num_procs(p)));
                  omp_get_place_proc_ids(p, ids.data());
                  if (std::find(ids.begin(), ids.end(), cpu) != ids.end()) place = p;
              }
          }
#endif
          sector_split_seam::member_place[member].store(place);
      }
#endif

      if (member > 0) {
          Workspace& ws = single_workspace(member);
          ws.counters.reset();
          if (member < workers && worker_terminals()) ws.terminal = &terminal_for_worker(member);
          load_tile(ws, rows, 1);
          ws.team_call = team_call;
      } else if (load_in_team) {
          load_tile(w0, rows, 1);
      }
      if (member >= workers) {
        help_paths(member);
      } else {
      bool own_path = true;  // the member's first claim: its own path
      const bool alone = std::min(width, workers) == 1;
      std::uint8_t own_bp = PathRecord::kRunning;  // the furthest state the member's own paths reached
#ifdef LDPC_SECTOR_SPLIT_TESTING
      const int schedule = sector_split_seam::path_schedule.load();
      const int claimants = std::min(width, workers);
      int forced = schedule == 1 ? paths_to_run - 1 : (member + 1) % claimants;  // this member's next forced claim
#endif
      // Votes settle a shot once every path up to the settling one is filed, so no path left to claim counts.
      while (!voting || cutoff.load(std::memory_order_relaxed) == paths_to_run) {
        int k = paths_to_run;
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (schedule == 1) {
            if (member == 0 && forced >= 0) k = forced--;
        } else if (schedule == 2) {
            k = std::min(forced, paths_to_run);
            forced += claimants;
        } else
#endif
        if (own_path) {
            int first = member, order = 1;
#if defined(__APPLE__) && defined(__aarch64__)
            // A member whose core changed class since the deal leaves its dealt path to the others. A worker alone in
            // the region runs the paths in order, so none runs ahead of a lower one that may end it.
            const bool fast = on_fast_core();
            MemberClass& dealt = member_class_[static_cast<std::size_t>(member)];
            first = dealt.fast == fast ? first_claims_[static_cast<std::size_t>(member)] : paths_to_run;
            if (dealt.fast != fast) dealt.fast = fast;
            order = fast ? 1 : -1;
            if (alone && first_path != 0) {
                std::atomic_ref(path_claims_[static_cast<std::size_t>(first_path)].call).store(0U, std::memory_order_relaxed);
                claim(first_path = 0);
            }
#endif
            // A path opens its visits as soon as its member has loaded the shot; one that opens none soon is not waited for.
            const int leader = leaders > 0 && width > leaders && first >= leaders && first < paths_to_run ? place(first) : leaders;
            if (leader < leaders) {
                detail::TeamParts& parts = path_parts_[static_cast<std::size_t>(leader)].visits;
                for (int poll = 0; poll < 64 && !parts.help(member) && !parts.opened(); ++poll) detail::SpinWait::hint();
            }
            k = member == 0 ? first_path : first < paths_to_run && claim(first) ? first : claim_next(order);
        } else {
            k = claim_next(alone ? 0 : 1);
        }
        own_path = false;
        if (k >= paths_to_run) {
            help_paths(member);
            break;
        }
        PathRecord& record = path_records_[static_cast<std::size_t>(k)];
        record.valid = record.admitted = record.repaired = 0U;
        record.worker = -1;
        if (k > cutoff.load(std::memory_order_relaxed) || failure.skip(k) ||
            (arrival && arrival->load(std::memory_order_relaxed) >= options_.correction_limit)) {
            bp_ended(k, PathRecord::kUnproved);
            continue;
        }
#ifdef LDPC_SECTOR_SPLIT_TESTING
        // The concurrent-members rendezvous (bounded): a path enters once `member_rendezvous` paths have, so a team as
        // wide runs every one of them at once, each on a worker of its own (a waiting worker claims no other path).
        if (const int target = sector_split_seam::member_rendezvous.load(); target > 0) {
            sector_split_seam::member_arrived.fetch_add(1);
            long spin = 0;
            for (; sector_split_seam::member_arrived.load() < target && spin < (1L << 22); ++spin)
                std::this_thread::yield();
            if (sector_split_seam::member_arrived.load() < target) sector_split_seam::member_rendezvous_missed.fetch_add(1);
        }
#endif
        detail::run_contained(failure, k, [&]() {
            const int tid = member;
            Workspace& ws = single_workspace(tid);
            ws.best_valid[0] = 0U;
            if (staged) path_records_[static_cast<std::size_t>(k)].worker = tid;
#ifdef LDPC_SECTOR_SPLIT_TESTING
            if (k == sector_split_seam::bp_throw.load()) LDPC_THROW("sector: BP seam, path " + std::to_string(k));
#endif
#if defined(__APPLE__) && defined(__aarch64__)
            const std::uint64_t path_t0 = mach_absolute_time();
#endif
            // No other path ends path 0, or the path of a member that runs them all.
            const bool ends = k > 0 && !alone && (options_.stop_at_first_valid_path || voting);
            const TeamShare share{path_parts_.get(), k, tid, leaders};
            const std::uint32_t valid = [&]() {
                ws.share = leaders > 0 && width > leaders ? &share : nullptr;  // else no member is free to help
                const detail::ScopeExit alone_again([&]() noexcept { ws.share = nullptr; });
                return run_path(ws, k, 1U, false, ends ? &cutoff : nullptr, converged, arrival);
            }();
#if defined(__APPLE__) && defined(__aarch64__)
            {
                std::atomic_ref<std::int64_t> expected(path_claims_[static_cast<std::size_t>(k)].expected);
                const std::int64_t v = expected.load(std::memory_order_relaxed);
                expected.store(v + (static_cast<std::int64_t>(mach_absolute_time() - path_t0) - v) / 8, std::memory_order_relaxed);
            }
#endif
            const std::uint8_t state = !valid ? PathRecord::kUnproved
                : ws.best_valid[0] && ws.best_tier[0] == 0U ? PathRecord::kWhole : PathRecord::kProved;
            own_bp = std::max(own_bp, state);
            bp_ended(k, state);
            if (arrival) {
                // A path the arrival cutoff stopped is no candidate and runs no repair.
                if (ws.path_cut) {
                    ++ws.counters.paths_cancelled;
                    return;
                }
                path_records_[static_cast<std::size_t>(k)].admitted = ws.arrival_admitted;
            }
            if (converged && ws.path_conv[0] < pass_plan_->checkpoint_count()) {
                for (int c = ws.path_conv[0]; c < pass_plan_->checkpoint_count(); ++c) {
#ifdef LDPC_SECTOR_SPLIT_TESTING
                    if (k == sector_split_seam::cut_prover.load() && width > 1) {
                        int waiting = 1;
                        if (c > ws.path_conv[0]) sector_split_seam::cut_stage.compare_exchange_strong(waiting, 2);
                        while (sector_split_seam::cut_stage.load() < (c > ws.path_conv[0] ? 3 : 1))
                            std::this_thread::yield();
                        // Its first count is the K-th: the other provers' are in before it, whenever their workers ran.
                        while (c == ws.path_conv[0] &&
                               std::atomic_ref<int>(converged[c]).load(std::memory_order_relaxed) + 1 <
                                   options_.correction_limit)
                            std::this_thread::yield();
                    }
#endif
                    std::atomic_ref<int>(converged[c]).fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (k > cutoff.load(std::memory_order_relaxed)) {
                ++ws.counters.paths_cancelled;
                return;
            }
            // K convergences decided the shot (under arrival, K tickets), or the settled test cut the path (it read
            // an earlier checkpoint's count, which can reach K before the last one does): a repaired path is no
            // candidate.
            const bool decided = ws.path_cut ||
                (converged ? std::atomic_ref<int>(converged[pass_plan_->checkpoint_count() - 1])
                                 .load(std::memory_order_relaxed) >= options_.correction_limit
                           : arrival && arrival->load(std::memory_order_relaxed) >= options_.correction_limit);
            if (sector_detail::sector_per_path_repair(options_) && !valid && !decided) {
                bool outranked = outrank && seeded;
                for (int lower = 0; outrank && !outranked && lower < k; ++lower)
                    outranked = bp_state(lower) == PathRecord::kWhole;
#ifdef LDPC_SECTOR_SPLIT_TESTING
                if (outranked) sector_split_seam::repairs_outranked[0].fetch_add(1, std::memory_order_relaxed);
#endif
                if (!outrank) {
                    repair_lane(ws, 0, k);
                } else if (!outranked) {
                    // The repair's counters and refine marks, apart from the workspace's until the join.
                    struct Apart {
                        Workspace& w; PathRepair& r;
                        void swap() noexcept {
                            std::swap(w.counters, r.counters);
                            std::swap(w.refine_lanes, r.refine_lanes);
                            std::swap(w.refine_full_lanes, r.refine_full_lanes);
                        }
                        Apart(Workspace& w_, PathRepair& r_) noexcept : w(w_), r(r_) { swap(); }
                        ~Apart() { swap(); }
                    } apart{ws, path_repairs_[static_cast<std::size_t>(k)] = PathRepair{}};
                    path_records_[static_cast<std::size_t>(k)].repaired = 1U;
                    repair_lane(ws, 0, k);
                }
            }
            if (sector_detail::sector_row_repair(options_) && !valid) {
                // The path's repair inputs and thresholds, for the rows after the join.
                T* inputs = path_rows_.data() + static_cast<std::size_t>(k) * (path_rows_.size() / static_cast<std::size_t>(M));
                for (int s = 0, base = 0; s < 2; base += model_->local_graph(s).columns, ++s)
                    repair_inputs(ws, s, 0, inputs + base);
                if (N) gather_beliefs(ws, 0, path_bits_.data() + static_cast<std::size_t>(k) * S);
            }
            record.valid = ws.best_valid[0];
            if (limited) record.conv = ws.path_conv[0];
            if (ws.best_valid[0]) {
                // Stop the later paths first, then file the correction. The cutoff only tells later paths to stop: the
                // merge finds the proof through the record, after the join, and a filing that throws fails the call.
                if (options_.stop_at_first_valid_path) {
#ifdef LDPC_SECTOR_SPLIT_TESTING
                    // The evaluation and pass seams: the prover lowers the cutoff once the loser waits there.
                    if (k == sector_split_seam::cut_prover.load() && width > 1 &&
                        (sector_split_seam::cut_evaluation.load() || sector_split_seam::cut_pass.load()))
                        for (long spin = 0; spin < (1L << 24) && sector_split_seam::cut_stage.load() < 1; ++spin)
                            std::this_thread::yield();
#endif
                    int previous = cutoff.load(std::memory_order_relaxed);
                    while (k < previous && !cutoff.compare_exchange_weak(
                        previous, k, std::memory_order_relaxed, std::memory_order_relaxed)) {}
                }
                record.support.assign(ws.best_support[0].parents());
                record.cost = ws.best_cost[0];
                record.route = ws.best_route[0];
                record.tier = ws.best_tier[0];
                record.cycle = ws.best_cycle[0];
            }
            if (voting) {
                PathVote& vote = path_votes_[static_cast<std::size_t>(k)];
                vote.voted = (ws.own & 1U) != 0U;
                vote.own = ws.own_vote[0];
                std::atomic_ref(vote.filed).store(team_call, std::memory_order_seq_cst);
                const int settled = settled_path();
#ifdef LDPC_SECTOR_SPLIT_TESTING
                // The pass seam: the member that settles the shot lowers the cutoff once the loser waits there.
                if (settled < paths_to_run && width > 1 && sector_split_seam::cut_pass.load())
                    for (long spin = 0; spin < (1L << 24) && sector_split_seam::cut_stage.load() < 1; ++spin)
                        std::this_thread::yield();
#endif
                int previous = cutoff.load(std::memory_order_relaxed);
                while (settled < previous && !cutoff.compare_exchange_weak(previous, settled, std::memory_order_relaxed)) {}
            }
            if (tid == 0) caller_last_path = k;
        });
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (k == sector_split_seam::cut_loser.load())
            sector_split_seam::cut_stage.store(sector_split_seam::cut_stage.load() == 2 ? 3 : 4);
#endif
      }
      if (first_stage && joint_sector_ < 0 && own_bp == PathRecord::kUnproved && every_bp_unproved())
          detail::run_contained(failure, paths_to_run + member, [&]() { first_stage_body(single_workspace(member), member); });
      }
      if (member == 0) path_team_width = width;
    };
    int path_region = workers + helpers;
#ifdef LDPC_SECTOR_SPLIT_TESTING
    if (const int width = sector_split_seam::path_region_width.load(); width > 0) path_region = width;
#endif
    detail::TeamJob path_job = detail::TeamJob::Open;
#ifdef LDPC_SECTOR_SPLIT_TESTING
    // The forced schedule 2 deals the paths by member, so it needs every member.
    if (sector_split_seam::path_schedule.load() == 2) path_job = detail::TeamJob::EveryMember;
#endif
    const auto on_team = [&](int members, const auto& body, detail::TeamJob job) {
        if (host) {
            host->run(members, body, job);
        } else if (own_team) {
            team->run(members, body, job);
        } else if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(members)) proc_bind(spread)
            body(omp_get_thread_num(), omp_get_num_threads());
        } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(members))
            body(omp_get_thread_num(), omp_get_num_threads());
        }
    };
    on_team(path_region, team_body, path_job);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    // The pass seam's count of the marks a deferred threshold left set: every member that entered the region has
    // ended its paths, so the caller reads the team's workspaces.
    for (int w = 0; w < workers; ++w) {
        const auto left = [](const auto& marks) {
            sector_split_seam::marks_left.fetch_add(
                static_cast<long>(std::count_if(marks.begin(), marks.end(), [](auto m) { return m != 0U; })),
                std::memory_order_relaxed);
        };
        for (const auto& marked : single_workspace(w).publish_marked) left(marked);
        left(single_workspace(w).code_lane_negative);
    }
#endif
    // The team the call was given: a short grant runs every path on fewer workers (and no helper).
    counters_.workers_used = path_team_width;
    // The last path that counts: the one that settled the shot under votes_, else every path.
    const int last_path = voting && !failure.skip(paths_to_run) ? settled_path() : paths_to_run;
    // The path-order rule's repair counts: a path's repair counts where neither the seed nor a lower path holds a
    // whole-syndrome proof.
    for (int k = 0; outrank && k < paths_to_run; ++k) {
        if (!path_records_[static_cast<std::size_t>(k)].repaired) continue;
        bool kept = !seeded && k <= last_path;
        for (int lower = 0; kept && lower < k; ++lower) kept = bp_state(lower) != PathRecord::kWhole;
        const PathRepair& repair = path_repairs_[static_cast<std::size_t>(k)];
#ifdef LDPC_SECTOR_SPLIT_TESTING
        if (!kept) sector_split_seam::repairs_outranked[1].fetch_add(1, std::memory_order_relaxed);
#endif
        if (!kept) continue;
        w0.counters.accumulate(repair.counters);
        w0.refine_lanes |= repair.refine_lanes;
        w0.refine_full_lanes |= repair.refine_full_lanes;
    }
    failure.rethrow_if_failed();
    uncounted_paths_ = paths_to_run;
    // The tiled route's selection, applied in path order: the first proven
    // path when the ensemble stops at the first valid path, else the lowest
    // (cost, content, path, cycle) over every proven path; then the seeded
    // f = 0, which `consider` keeps only where it is the better proof
    // (exactly the tiled route's outcome, where the seed was inserted first).
    w0.best_valid[0] = 0U;
    // The seed is inserted first, as the tiled route does, so a path proof
    // with the same content keeps the seed's route label.
    if (seeded) consider(w0, 0, {}, SectorRoute::ZeroSyndrome, -1, -1, 0.0);
    // correction_limit: every path ran to its own convergence or to a checkpoint by which K had converged,
    // and the cutoff is the earliest checkpoint by which K of them had converged (none: every proven path
    // competes).
    int limit_cutoff = std::numeric_limits<int>::max();
    // arrival_cutoff: once any path converged, the candidates are the admitted paths; a shot with no converged
    // path is the complete-round shot.
    const bool raced = arrival && tickets.load(std::memory_order_relaxed) > 0;
    for (int c = 0; limited && !raced && c < pass_plan_->checkpoint_count() && limit_cutoff == std::numeric_limits<int>::max(); ++c)
        if (std::count_if(path_records_.begin(), path_records_.end(),
                          [c](const PathRecord& r) { return r.conv <= c; }) >= options_.correction_limit)
            limit_cutoff = c;
    // The winning correction takes the caller's slot once, after the merge. `winner` stays null where no path takes it:
    // the seed, where it competes, is already in it, and no list precedes its empty one.
    const PathRecord* winner = nullptr;
    bool stopped = false;
    for (int k = 0; k < paths_to_run && k <= last_path && !stopped; ++k) {
        const PathRecord& record = path_records_[static_cast<std::size_t>(k)];
        if (!record.valid) continue;
        if (raced) {
            // The admitted convergences, and the repaired paths (which never converged), as on the tiled route.
            if (!record.admitted &&
                record.conv != std::numeric_limits<int>::max())
                continue;
        } else if (limited && record.conv > limit_cutoff) {
            continue;
        }
        // consider()'s rule: a lower tier, or the same tier and strictly lower cost, or equal cost and smaller
        // content; an equal candidate keeps the earlier one.
        bool take = !w0.best_valid[0];
        const std::uint8_t tier = record.tier;
        if (!take && tier != w0.best_tier[0]) {
            take = tier < w0.best_tier[0];
        } else if (!take) {
            take = record.cost < w0.best_cost[0] ||
                   (record.cost == w0.best_cost[0] && winner &&
                    sector_detail::precedes(record.support.parents(), winner->support.parents()));
        }
        if (take) {
            winner = &record;
            w0.best_cost[0] = record.cost;
            w0.best_valid[0] = 1U;
            w0.best_tier[0] = tier;
            w0.best_route[0] = record.route;
            w0.best_path[0] = k;
            w0.best_cycle[0] = record.cycle;
        }
        // The tiled route stops a lane at the first path that proved it.
        if (options_.stop_at_first_valid_path) stopped = true;
    }
    if (winner) w0.best_support[0].assign(winner->support.parents());
    // The first-stage repair, as on the tiled route: each path's saved states are on the worker that ran it.
    const bool proved = any_proved();
    if (first_stage && (!proved || (joint_proofs_ && cutoff.load(std::memory_order_relaxed) == paths_to_run))) {
        const auto held = [&](int k) {
            const int worker = path_records_[static_cast<std::size_t>(k)].worker;
            return std::pair<const Workspace*, int>(worker < 0 ? nullptr : &single_workspace(worker), 0);
        };
        const int classes = joint_sector_ >= 0 ? joint_ends(w0, held) : 0;
        // Calls work(i, member) for i < count, each i on the next free member of the team.
        const auto share = [&](int count, auto&& work) {
            std::atomic<int> next{0};
            on_team(std::min(workers, count), [&](int member, int) {
                const runtime::TeamCorePlacement::Pin pin(cores, member);
                detail::run_contained(failure, member, [&]() {
                    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) work(i, member);
                });
            }, detail::TeamJob::Open);
            failure.rethrow_if_failed();
        };
        if (!proved && classes == 1) take_end(w0, 0);
        else if (!proved) {
            if (joint_sector_ >= 0)
                share(workers, [&](int i, int) {
                    if (Workspace& ws = single_workspace(i); ws.team_call == team_call) first_stage_body(ws, i);
                });
            select_first_stage(w0, 0, held, path_price_.empty() ? nullptr : path_price_.data());
        }
        if (classes > 1)
            joint_repair(w0, 0, [&](JointStart* starts, int count) {
                if (workers == 1) return joint_run(w0, 0, starts, count);
                share(count, [&](int i, int member) {
                    Workspace& ws = single_workspace(member);
                    if (ws.team_call != team_call) {  // it entered no path of this shot
                        ws.counters.reset();
                        load_tile(ws, rows, 1);
                        ws.team_call = team_call;
                    }
                    if (member > 0) ws.terminal = &terminal_for_worker(member);
                    joint_run(ws, 0, starts + i, 1);
                });
            });
    }
    // Same terminal stage as the tiled route, on workspace 0, which holds
    // whatever path thread 0 ran last; a lane no path proved ran every path.
    if (!w0.best_valid[0] && sector_detail::sector_row_repair(options_)) {
        reset_rows(w0);
        const std::size_t stride = path_rows_.size() / static_cast<std::size_t>(M);
        const int columns0 = model_->local_graph(0).columns;
        for (int k = 0; k < paths_to_run; ++k) {
            const T* inputs = path_rows_.data() + static_cast<std::size_t>(k) * stride;
            add_to_rows(w0, 0, {inputs, inputs + columns0},
                        N ? path_bits_.data() + static_cast<std::size_t>(k) * S : path_bits_.data());
        }
    }
    terminal_stage(w0, w0.best_valid[0] ? 0U : 1U, caller_last_path);
    ++route_count(w0.counters, static_cast<SectorRoute>(w0.best_route[0]));
    if (options_.lsd.lsd_refine > 0) {
        // One shot, repaired on every path worker's workspace: fold their lane-0 marks into w0.
        const auto collect = [&](const Workspace& other) {
            if (other.team_call != team_call) return;  // no tile loaded on this worker
            w0.refine_lanes |= other.refine_lanes;
            w0.refine_full_lanes |= other.refine_full_lanes;
        };
        for (int w = 1; w < workers; ++w) collect(single_workspace(w));
        count_refine_shot(w0, 0);
    }
#else
    (void)workers;
    (void)helpers;
    prepare_unique_exit(w0);
    run_tile(w0, rows, 1, true);
#endif
}

template <typename T>
const std::vector<std::uint8_t>& SectorDecoder<T>::decode_logical(detail::SyndromeView syndrome,
                                                                  int num_threads) {
    if (pass_plan_->proof_sector() >= 0 && model_->logical_sector() != -1) {
        reset_call_witness();
        LDPC_THROW(sector_detail::kLogicalSectorWindowModelRefusal);
    }
    decode_shot(syndrome, num_threads, false, true);
    return last_logicals_;
}

template <typename T>
void SectorDecoder<T>::batch_decode_rows(detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
                                         std::uint8_t* route_out, int num_threads, bool logical_output,
                                         bool window_witness, bool packed) {
    reset_call_witness();
    terminal_pool_.deactivate();
    counters_.lane_width = kernels_.width;
    counters_.kernel = kernels_.name;
    if (!logical_output && !window_witness && pass_plan_->proof_sector() >= 0)
        return batch_decode_joined(syndromes, out, route_out, num_threads, packed);
    if (!window_witness && pass_plan_->proof_sector() >= 0 && model_->logical_sector() != -1)
        LDPC_THROW(sector_detail::kLogicalSectorWindowModelRefusal);
    const std::size_t shots = syndromes.shots;
    const std::size_t width = static_cast<std::size_t>(
        logical_output ? model_->observable_count() : model_->input_parent_count());
    if (out.shots != shots || out.width != width) {
        LDPC_THROW("sector: batch output block shape does not match the model");
    }
    const int D = model_->detector_count();
    const std::size_t row_bytes = packed ? (width + 7) / 8 : width;  // of a published row
    // A shot's detectors a byte each: the caller's row, or the packed one unpacked into place `lane` of `own`.
    const auto shot_row = [&](std::vector<std::uint8_t>& own, int lane, std::size_t shot) {
        const std::uint8_t* const row = syndromes.row(shot).data();
        if (!packed) return row;
        const std::size_t at = static_cast<std::size_t>(lane) * static_cast<std::size_t>(D);
        if (own.size() < at + static_cast<std::size_t>(D)) own.resize(static_cast<std::size_t>(kernels_.width) * static_cast<std::size_t>(D));
        detail::expand_packed_row(row, own.data() + at, static_cast<std::size_t>(D));
        return static_cast<const std::uint8_t*>(own.data() + at);
    };
    // The validation walk classifies every row as zero / non-zero; with no
    // deterministic-parent shift (every committed circuit) that is exactly
    // the compaction question, so the rows are not walked a second time. A
    // block lent as binary is only classified, and a window that lends its
    // classification has made that walk.
    syndrome_detail::ZeroSyndromeClassification walked;
    const auto* lent = prevalidated_batch_.classification(syndromes);
    // A multi-row call makes the walk, and the weight walk below, on the team its tiles run on (team_validation.hpp,
    // the width is the team's): one worker a core, as below. A walk at the bare request is wider than the tiles on a
    // set with SMT siblings, and its spare threads spin through them.
    int walk_team = 1;
    if (shots > 1) {
        walk_team = batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::HonourRequest>(num_threads);
        walk_team = std::min(walk_team, detail::smt_worker_count(walk_team, 0));
    }
    std::vector<std::uint32_t> packed_weight;  // of every packed row: its walk, which has nothing to test
    if (packed) {
        syndrome_detail::validate_batch_shape(syndromes, D);
        packed_weight.resize(shots);
        syndrome_detail::row_weights_on_team(syndromes, nullptr, shots, packed_weight.data(), walk_team, true);
        walked.reset(shots);
        for (std::size_t shot = 0; shot < shots; ++shot)
            if (packed_weight[shot]) walked.mark_nonzero(shot);
    } else if (lent == nullptr) {
        syndrome_detail::validate_batch_on_team(syndromes, D, &walked, prevalidated_batch_.binary(syndromes), walk_team);
    }
    const syndrome_detail::ZeroSyndromeClassification& classification = lent != nullptr ? *lent : walked;
    if (shots == 0) return;
    // Windows and ordinary one-row batches share the dedicated path team.
    // An explicit lane width remains a tiled-kernel control, including W=1.
    if (shots == 1 && batch_uses_single_route(shots, num_threads)) {
        // The row is validated above, as is the physical-call refusal.
        decode_shot({shot_row(unpacked_row_, 0, 0), static_cast<std::size_t>(D)}, num_threads, true, logical_output);
        const auto& result = logical_output ? last_logicals_ : last_bits_;
        if (packed) detail::pack_binary_row(result.data(), out.row(0).data(), width);
        else std::copy(result.begin(), result.end(), out.row(0).begin());
        if (route_out) route_out[0] = static_cast<std::uint8_t>(last_result_.route);
        // A zero shifted syndrome is answered before any workspace is loaded (decode_shot).
        return;
    }
    const std::vector<std::uint8_t>& shift = model_->syndrome_shift();
    const bool negative = model_->any_negative_llr();
    bool any_shift = false;
    for (int d = 0; d < D && !any_shift; ++d) any_shift = shift[static_cast<std::size_t>(d)] != 0U;
    // Zero-shot compaction. A shot whose shifted syndrome is all zero (and
    // no negative LLR competes) is f = 0 without any BP; it is answered here
    // and never occupies a lane, so every tile carries only shots that need
    // the trajectory. This is the same answer the tiled route gives such a
    // shot, published without the tile.
    std::vector<std::size_t> pending;
    // A narrow output without a shift takes f = 0's row everywhere first, and the shots decoded below overwrite theirs.
    std::array<std::uint8_t, 64> constant{};
    bool filled = !negative && !any_shift && width > 0 && row_bytes <= constant.size() && out.stride == row_bytes;
    if (filled) {
        publish_row({}, constant.data(), logical_output, packed);
        filled = std::all_of(constant.begin(), constant.begin() + static_cast<std::ptrdiff_t>(row_bytes),
                             [&](std::uint8_t v) { return v == constant.front(); });
    }
    if (filled) {
        std::memset(out.data, constant.front(), shots * row_bytes);
        if (route_out) std::memset(route_out, static_cast<int>(SectorRoute::ZeroSyndrome), shots);
        pending.resize(classification.nonzero_count + 1U);
        std::size_t n = 0;
        for (std::size_t i = 0; i < shots; ++i) {
            pending[n] = i;
            n += classification.shot_is_nonzero[i] != 0U;
        }
        pending.resize(n);
        counters_.shots += shots - n;
        counters_.zero_syndrome += shots - n;
    } else {
        pending.reserve(shots);
    }
    const std::uint8_t* zero_row = nullptr;
    for (std::size_t i = 0; i < shots && !filled; ++i) {
        bool zero = !negative;
        if (zero) {
            if (any_shift) {
                const std::uint8_t* row = shot_row(unpacked_row_, 0, i);
                for (int d = 0; d < D && zero; ++d) zero = ((row[d] ^ shift[static_cast<std::size_t>(d)]) & 1U) == 0U;
            } else {
                zero = classification.shot_is_nonzero[i] == 0U;
            }
        }
        if (zero) {
            // f = 0's row is a constant of the call: published once, then copied.
            std::uint8_t* const row = out.row(i).data();
            if (zero_row) {
                std::memcpy(row, zero_row, row_bytes);
            } else {
                publish_row({}, row, logical_output, packed);
                zero_row = row;
            }
            if (route_out) route_out[i] = static_cast<std::uint8_t>(SectorRoute::ZeroSyndrome);
            counters_.shots += 1;
            counters_.zero_syndrome += 1;
        } else {
            pending.push_back(i);
        }
    }
    if (pending.empty()) return;
    const runtime::CallBudgetScope budget_scope;
    // Under the automatic team a batch too small for the tiles to use more
    // workers than the path team (batch_uses_single_route) runs each shot, in
    // order, on that team; a larger batch, or an explicit count, deals shot
    // tiles to the workers below. Both publish the same bytes.
    if (num_threads == 0 && batch_uses_single_route(shots, 0, pending.size())) {
        int workers = shot_team(path_team(0));
        if (worker_terminals()) workers = prepare_terminal_workers(workers);
        prepare_single_workspaces(workers);
        counters_.lane_width = single_kernels_.width;
        counters_.kernel = single_kernel_name_;
        counters_.workers_used = workers;
        Workspace& w0 = single_workspace(0);
        for (const std::size_t shot : pending) {
            run_single(w0, shot_row(unpacked_row_, 0, shot), workers, 0, 0);
            write_lane(w0, 0, out.row(shot).data(), logical_output, packed);
            if (route_out) route_out[shot] = w0.best_route[0];
        }
        counters_.path_capacity = make_path_capacity(
            options_.paths, options_.paths, counters().paths_started ? std::min(workers, counters_.workers_used) : 0);
        return;
    }
    // Heavy-first tiles. A tile runs until its slowest lane, and a shot's work grows with its syndrome weight, so
    // the shots are tiled in descending weight (stable): lanes of one tile finish closer together and the
    // heaviest tiles are dealt first. Each lane decodes its own shot alone, so the order moves only the tile
    // counters (iterations_executed, local_edge_iterations, interface_group_publications), never an output.
    {
        std::vector<std::uint32_t> weight(pending.size());
        if (packed)
            for (std::size_t i = 0; i < pending.size(); ++i) weight[i] = packed_weight[pending[i]];
        else syndrome_detail::row_weights_on_team(syndromes, pending.data(), pending.size(), weight.data(), walk_team);
        // The stable descending order, by counting: a weight is at most
        // D, so the order costs one pass over the shots.
        std::uint32_t top = 0;
        for (const std::uint32_t w : weight) top = std::max(top, w);
        std::vector<std::size_t> slot(static_cast<std::size_t>(top) + 2U, 0U);
        for (const std::uint32_t w : weight) ++slot[static_cast<std::size_t>(top - w) + 1U];
        for (std::size_t w = 1; w < slot.size(); ++w) slot[w] += slot[w - 1U];
        std::vector<std::size_t> ordered(pending.size());
        for (std::size_t i = 0; i < pending.size(); ++i) ordered[slot[static_cast<std::size_t>(top - weight[i])]++] = pending[i];
        pending.swap(ordered);
    }
    int workers = batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::ForceSingle>(num_threads);
    [[maybe_unused]] const int requested_workers = workers;
    workers = batch_team(pending.size(), workers);
    // The call's tile set for that team (batch_lanes), and the workers its tiles staff; workers_used reads back what ran.
    // The cache is priced for the whole team, also where a few shots staff only part of it: fewer lanes then staff more
    // workers. Whether that or wider tiles in the larger cache of fewer workers is faster depends on the processor.
    int W = batch_lanes(pending.size(), workers);
    const auto tiles = sector_detail::sector_tile_count(pending.size(), static_cast<std::size_t>(W));
    workers = static_cast<int>(std::min<std::int64_t>(workers, tiles));
    workers = prepare_terminal_workers(workers);
    struct NarrowCall {
        bool& on;
        ~NarrowCall() { on = false; }
    } narrow_call{narrow_call_};
    narrow_call_ = has_narrow_ && W == narrow_kernels_.width;
    // The whole-shot set, one lane in place of the tiles: each worker decodes whole shots, one at a time and heaviest
    // first, on the single-shot route with one worker (width 1, the batch-one kernel) on a workspace and repair state
    // of its own, and publishes each as the batch-one route does. Every set decodes each shot alone, so the rows are
    // the same; the counters read back what ran.
    bool whole = W < kernels_.width && !narrow_call_;
    counters_.lane_width = W;
    counters_.kernel = whole ? single_kernel_name_ : narrow_call_ ? narrow_kernels_.name : kernels_.name;
    // Beside a tile of int16 node visits each worker keeps a workspace of that set too, for the shots its tiles hand over
    // (Workspace::one, tiles_refilled). An explicit lane width keeps every shot in its tile.
    const bool singles = whole || (node_visits() && !sector_detail::sector_row_repair(options_));
    if (singles) prepare_whole_workspaces(workers, pending.size());
    if (!whole) prepare_workspaces(workers);
    // The two rounds of tiles where the unique-optimum exit can apply (unique_exit_). In the first, a tile that the exit
    // leaves few lanes stops at that checkpoint of its first path (Workspace::leave), and the shots of those lanes fill
    // tiles of their own in the second, or run whole where they are too few (tiles_refilled). A shot is published once.
    // The second round takes the shots path 0 left unproved first (`proved`): the later paths tend to leave the same
    // shots unproved at their first checkpoint, so the last visits, which run for those lanes alone, fill fewer tiles.
    // It arms no exit: a shot's first proof is nearly always path 0's, whose check the first round made. Nor does a batch of
    // fewer tiles (tiles_run_twice), whose lanes stay where they are: the tile's later paths cost it the same without them.
    // Under votes_ the tiles are filled again after every path (run_tile's `carried`), so a settled shot frees its
    // lane. Shots too few to fill tiles go on whole from the path they wait for, and those no path proved at a checkpoint
    // end whole with their first-stage repair. The batch goes through these rounds one block of shots at a time
    // (kCarriedTiles), which bounds what the unsettled ones carry.
    const bool votes = !whole && votes_ > 0 && singles && options_.paths > 1 &&
                       sector_detail::tiles_run_twice(tiles, W, workers);
    const bool two_rounds = !whole && !votes && !options_.path_refill && unique_exit_ &&
                            sector_detail::tiles_run_twice(tiles, W, workers);
    std::vector<std::uint8_t> proved(two_rounds ? shots : 0U, 0U);
    const auto each_workspace = [&, tiled = !whole](const auto& use) {
        for (int w = 0; w < workers; ++w) {
            if (tiled) use(workspace(w));
            if (singles) use(whole_workspace(w));
        }
    };
    each_workspace([](Workspace& ws) { ws.counters.reset(); });
    detail::BatchShotFailure failure;
    int refill_path = 0;
    // Under votes_ `pending` holds the slots of the block's carries, else shots.
    const std::size_t blocks = !votes ? 1U : std::max<std::size_t>(1U, pending.size() / (sector_detail::kCarriedTiles *
                                                 static_cast<std::size_t>(W) * static_cast<std::size_t>(workers)));
    const std::size_t block_shots = (pending.size() + blocks - 1U) / blocks;
    std::vector<VoteCarry> carries(votes ? block_shots : 0U);
    std::vector<std::size_t> order;
    if (votes) order.swap(pending);
    const auto shot_of = [&](std::size_t entry) { return votes ? carries[entry].shot : entry; };
    // A hard visit can refine a shot that a later path proves. Keep the
    // two accounting bits by shot ID as compaction changes lanes. Reuse
    // our own classification storage and never write a borrowed block.
    std::vector<std::uint8_t> refill_marks;
    if (!whole && options_.path_refill && options_.paths > 1 && options_.lsd.lsd_refine > 0) {
        refill_marks = std::move(walked.shot_is_nonzero);
        refill_marks.resize(shots);
    }
    int ran = 1;  // the widest team a round ran (a short grant runs fewer than `workers`)
    const auto body = [&](std::int64_t tile, int tid) {
        detail::run_contained(failure, tile, [&]() {
            if (whole) {
                Workspace& ws = whole_workspace(tid);
                const std::size_t entry = pending[static_cast<std::size_t>(tile)], shot = shot_of(entry);
                const std::uint8_t* row = shot_row(ws.unpacked_rows, 0, shot);
                prepare_unique_exit(ws);
                VoteCarry* const carried = votes ? &carries[entry] : nullptr;
                run_tile(ws, &row, 1, refill_path == 0 || votes, false, votes ? &carried : nullptr, votes ? refill_path : 0);
                write_lane(ws, 0, out.row(shot).data(), logical_output, packed);
                if (route_out) route_out[shot] = ws.best_route[0];
                return;
            }
            Workspace& ws = workspace(tid);
            const std::size_t first = static_cast<std::size_t>(tile) * static_cast<std::size_t>(W);
            const int lanes = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(W), pending.size() - first));
            const std::uint8_t* rows[16] = {nullptr};
            std::size_t shot_at[16] = {0};
            for (int l = 0; l < lanes; ++l) {
                shot_at[l] = shot_of(pending[first + static_cast<std::size_t>(l)]);
                rows[l] = shot_row(ws.unpacked_rows, l, shot_at[l]);
            }
            if (!options_.path_refill) {
                prepare_unique_exit(ws);
                ws.one = singles ? &whole_workspace(tid) : nullptr;
                if (votes) {
                    VoteCarry* carried[16] = {nullptr};
                    for (int l = 0; l < lanes; ++l) carried[l] = &carries[pending[first + static_cast<std::size_t>(l)]];
                    run_tile(ws, rows, lanes, true, false, carried, refill_path);
                    finish_tile(ws, lanes, out, shot_at, route_out, logical_output, packed);
                    for (int l = 0; l < lanes; ++l)
                        if (!((ws.left >> l) & 1U)) pending[first + static_cast<std::size_t>(l)] = shots;
                    return;
                }
                run_tile(ws, rows, lanes, two_rounds && refill_path == 0, two_rounds && refill_path == 0);
                finish_tile(ws, lanes, out, pending.data() + first, route_out, logical_output, packed);
                for (int l = 0; two_rounds && l < lanes; ++l) {
                    std::size_t& shot = pending[first + static_cast<std::size_t>(l)];
                    if ((ws.left >> l) & 1U) proved[shot] = (ws.left_proved >> l) & 1U;
                    else shot = shots;  // disjoint slot; stable compaction after the join, as below
                }
                return;
            }
            // Independent paths cold-start. Only shot IDs and refinement
            // accounting cross a refill boundary.
            load_tile(ws, rows, lanes);
            if (refill_path && !refill_marks.empty()) {
                for (int lane = 0; lane < lanes; ++lane) {
                    const auto marks = refill_marks[pending[first + static_cast<std::size_t>(lane)]];
                    ws.refine_lanes |= (marks & 1U) << lane;
                    ws.refine_full_lanes |= ((marks >> 1) & 1U) << lane;
                }
            }
            ++ws.counters.tiles;
            if (refill_path == 0) ws.counters.shots += static_cast<std::uint64_t>(lanes);
            const std::uint32_t active = (1U << lanes) - 1U;
            std::uint32_t valid = run_path(ws, refill_path, active);
            if (sector_detail::sector_per_path_repair(options_)) {
                for (int lane = 0; lane < lanes; ++lane)
                    if (((valid >> lane) & 1U) == 0U && repair_lane(ws, lane, refill_path))
                        valid |= 1U << lane;
            }
            const bool last = refill_path + 1 == options_.paths;
            if (last && sector_detail::sector_row_repair(options_) && (active & ~valid)) {
                // The rows sum every path in path order: re-derive them for the lanes no path proved.
                reset_rows(ws);
                for (int path = 0; path < options_.paths; ++path) {
                    run_path(ws, path, active & ~valid, true);
                    accumulate_rows(ws, active & ~valid);
                }
            }
            if (last) terminal_stage(ws, active & ~valid, refill_path);
            for (int lane = 0; lane < lanes; ++lane) {
                const auto index = first + static_cast<std::size_t>(lane);
                const auto shot = pending[index];
                if (!last && !ws.best_valid[static_cast<std::size_t>(lane)]) {
                    if (!refill_marks.empty())
                        refill_marks[shot] = static_cast<std::uint8_t>(
                            ((ws.refine_lanes >> lane) & 1U) | (((ws.refine_full_lanes >> lane) & 1U) << 1));
                    continue;
                }
                write_lane(ws, lane, out.row(shot).data(), logical_output, packed);
                if (route_out) route_out[shot] = ws.best_route[static_cast<std::size_t>(lane)];
                ++route_count(ws.counters, static_cast<SectorRoute>(ws.best_route[static_cast<std::size_t>(lane)]));
                if (options_.lsd.lsd_refine > 0) count_refine_shot(ws, lane);
                pending[index] = shots; // disjoint slot; stable compaction after the join
            }
        });
    };
    const int rounds = whole ? 1 : votes ? options_.paths + 1 : options_.path_refill ? options_.paths : two_rounds ? 2 : 1;  // a whole shot runs its own paths
    const int tile_lanes = W;
    std::size_t taken = 0;  // of `order`
    for (;; ++refill_path) {
        if (votes && pending.empty() && taken < order.size()) {  // the next block
            pending.resize(std::min(block_shots, order.size() - taken));
            for (std::size_t slot = 0; slot < pending.size(); ++slot) {
                pending[slot] = slot;
                carries[slot].shot = order[taken++];
            }
            refill_path = 0;
            whole = false;
            W = tile_lanes;
        }
        if (refill_path == rounds || pending.empty()) break;
        if (((two_rounds || votes) && refill_path && singles && !whole && !sector_detail::tiles_refilled(pending.size(), W, workers)) ||
            (votes && refill_path == options_.paths)) {
            whole = true;
            W = 1;
        }
        const auto tile_count = sector_detail::sector_tile_count(pending.size(), static_cast<std::size_t>(W));
        [[maybe_unused]] const int round_workers = static_cast<int>(std::min<std::int64_t>(workers, tile_count));
#ifdef _OPENMP
        if (round_workers > 1) {
            // The team's places, as the path team's: spread where the places pair SMT siblings and the team fits
            // on distinct cores, and TeamCorePlacement for a team narrower than its request. Placement only.
            const bool spread_clause = runtime::TeamCorePlacement::spreads(round_workers);
            const runtime::TeamCorePlacement cores(round_workers, std::max(requested_workers, round_workers),
                                                   spread_clause || omp_get_proc_bind() == omp_proc_bind_spread);
            const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : round_workers, spread_clause);
            // Tiles are dealt one at a time, heaviest first (above): a tile is many shots' work, so the
            // dealing costs nothing beside it and no worker waits on a static share of heavy tiles.
            const auto team = [&]() {
                const runtime::TeamCorePlacement::Pin pin(cores, omp_get_thread_num());
                if (omp_get_thread_num() == 0) ran = std::max(ran, omp_get_num_threads());
                // The parallel region joins before error publication, refill compaction and reduction.
#pragma omp for schedule(dynamic, 1) nowait
                for (std::int64_t tile = 0; tile < tile_count; ++tile) body(tile, omp_get_thread_num());
            };
            if (spread_clause) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(round_workers)) proc_bind(spread)
                team();
            } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(round_workers))
                team();
            }
        } else
#endif
        {
            for (std::int64_t tile = 0; tile < tile_count; ++tile) body(tile, 0);
        }
        if (failure.skip(tile_count)) break;
        if (votes && whole) pending.clear();  // whole shots are published
        else if (rounds > 1) std::erase(pending, shots);
        if (two_rounds) std::stable_partition(pending.begin(), pending.end(), [&](std::size_t shot) { return !proved[shot]; });
        if (options_.path_refill && !whole) ++counters_.path_refill_passes;
    }
    counters_.workers_used = ran;
    each_workspace([&](Workspace& ws) { counters_.accumulate(ws.counters); });
    // A tile's worker runs its shots' paths in turn.
    counters_.path_capacity = make_path_capacity(options_.paths, options_.paths, counters_.paths_started ? 1 : 0);
    failure.rethrow_if_failed();
}

template <typename T>
void SectorDecoder<T>::join_shot(const std::uint8_t* syndrome, std::uint8_t* row, bool packed) {
    if (last_result_.route == SectorRoute::ZeroSyndrome) return;  // answered before a workspace was loaded
    Workspace& ws = single_workspace(0);
    const Choice choice = choice_of(ws, 0);
    if (choice.path < 0) return;
    add_team_counters();
    ws.counters.reset();
    if (!join_lanes(ws, &syndrome, &row, &choice.cycle, 1, choice.path, packed)) {
        count_unjoined(ws.counters, choice.route);
        last_result_.route = SectorRoute::Unresolved;
        last_result_.valid = false;
    }
    counters_.accumulate(ws.counters);
}

// The shots are decoded first, on the routes of a logical batch. Those left to join then fill tiles by path and
// checkpoint, or run one at a time where they fill too few.
template <typename T>
void SectorDecoder<T>::batch_decode_joined(detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
                                           std::uint8_t* route_out, int num_threads, bool packed) {
    if (model_->logical_sector() != -1) LDPC_THROW(sector_detail::kLogicalSectorWindowModelRefusal);
    choices_.assign(out.shots, Choice{});
    {
        chosen_rows_ = out;
        chosen_rows_.stride = std::max<std::size_t>(1U, out.stride);
        const detail::ScopeExit noted([&]() noexcept { chosen_rows_ = {}; });
        batch_decode_rows(syndromes, out, route_out, num_threads, false, true, packed);
    }
    if (out.shots == 1 && batch_uses_single_route(1, num_threads)) {
        join_shot(packed ? unpacked_row_.data() : syndromes.data, out.data, packed);
        if (route_out) route_out[0] = static_cast<std::uint8_t>(last_result_.route);
        return;
    }
    const auto choice = [&](std::size_t shot) -> const Choice& { return choices_[shot]; };
    std::vector<std::size_t> open;
    for (std::size_t shot = 0; shot < out.shots; ++shot)
        if (choice(shot).path >= 0) open.push_back(shot);
    if (open.empty()) return;
    std::stable_sort(open.begin(), open.end(), [&](std::size_t a, std::size_t b) {
        return std::pair(choice(a).path, choice(a).cycle) < std::pair(choice(b).path, choice(b).cycle);
    });
    const runtime::CallBudgetScope budget_scope;
    int workers = batch_team(open.size(),
                             batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::ForceSingle>(num_threads));
    const int W = sector_detail::tiles_refilled(open.size(), kernels_.width, workers) ? batch_lanes(open.size(), workers) : 1;
    std::vector<std::size_t> tiles{0};  // where each tile starts in `open`, and the end
    for (std::size_t at = 1; at <= open.size(); ++at)
        if (at == open.size() || at - tiles.back() == static_cast<std::size_t>(W) ||
            choice(open[at]).path != choice(open[at - 1]).path) tiles.push_back(at);
    const int count = static_cast<int>(tiles.size()) - 1;
    workers = prepare_terminal_workers(std::min(workers, count));
    const detail::ScopeExit wide([&]() noexcept { narrow_call_ = false; });
    narrow_call_ = has_narrow_ && W == narrow_kernels_.width;
    const bool whole = W < kernels_.width && !narrow_call_;
    if (whole) prepare_whole_workspaces(workers, open.size());
    else prepare_workspaces(workers);
    const auto workspace_of = [&](int w) -> Workspace& { return whole ? whole_workspace(w) : workspace(w); };
    for (int w = 0; w < workers; ++w) workspace_of(w).counters.reset();
    const std::size_t D = syndromes.checks;
    detail::BatchShotFailure failure;
    std::atomic<int> next{0};
    batch_detail::run_worker_team(workers, [&](int tid) {
        for (int tile; (tile = next.fetch_add(1, std::memory_order_relaxed)) < count;)
            detail::run_contained(failure, tile, [&]() {
                Workspace& ws = workspace_of(tid);
                const std::size_t* const shots = open.data() + tiles[static_cast<std::size_t>(tile)];
                const int lanes = static_cast<int>(tiles[static_cast<std::size_t>(tile) + 1U] - tiles[static_cast<std::size_t>(tile)]);
                const std::uint8_t* rows[16] = {nullptr};
                std::uint8_t* joined[16] = {nullptr};
                int cycles[16] = {0};
                if (packed && ws.unpacked_rows.size() < static_cast<std::size_t>(ws.width) * D)
                    ws.unpacked_rows.resize(static_cast<std::size_t>(ws.width) * D);
                for (int l = 0; l < lanes; ++l) {
                    rows[l] = syndromes.row(shots[l]).data();
                    if (packed) {
                        std::uint8_t* const own = ws.unpacked_rows.data() + static_cast<std::size_t>(l) * D;
                        detail::expand_packed_row(rows[l], own, D);
                        rows[l] = own;
                    }
                    joined[l] = out.row(shots[l]).data();
                    cycles[l] = choice(shots[l]).cycle;
                }
                const std::uint32_t done = join_lanes(ws, rows, joined, cycles, lanes, choice(shots[0]).path, packed);
                for (int l = 0; l < lanes; ++l) {
                    if ((done >> l) & 1U) continue;
                    count_unjoined(ws.counters, choice(shots[l]).route);
                    if (route_out) route_out[shots[l]] = static_cast<std::uint8_t>(SectorRoute::Unresolved);
                }
            });
    });
    for (int w = 0; w < workers; ++w) counters_.accumulate(workspace_of(w).counters);
    failure.rethrow_if_failed();
}
