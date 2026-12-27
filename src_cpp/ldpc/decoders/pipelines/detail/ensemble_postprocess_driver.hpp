// detail/ensemble_postprocess_driver.hpp
//
// The stages around the repair in the ensemble pipelines that need no state of the pipeline
// (ensemble_pipeline_core.hpp): size a chunk of BP shots, run a parallel region and raise its first error, run the BP
// stage with its compaction of failed shots, and run the repair stage with its count of solves. The adapters of the two
// solvers are here as well. Internal; the public headers include it.
//
// - Every route must mark a solve before it starts and publish the count before it raises anything, so that the count
//   is right after an error too.
// - A chunk of the first stage holds at most as many shots as the byte bound has rows for, and at least one, so the
//   staged rows do not grow with the call.
//
// EnsemblePostprocessAdapter states what an adapter gives: `solve`, `solve_logical` and `last_satisfied` for each shot,
// and `clone_for_worker` when the pool grows. LsdSolverAdapter and OsdSolverAdapter reach the prevalidated entries of
// their solver, since the pipeline has checked the input. They also forward the setters of the logical observables.
// This is not a general interface for repair solvers.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_POSTPROCESS_DRIVER_HPP
#define LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_POSTPROCESS_DRIVER_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "../../../core/error.hpp"
#include "../../../core/pcm.hpp"
#include "../../bp/shared/bp_row_cache.hpp"
#include "../../core/batch_types.hpp"
#include "../../core/detail/batch_shot_failure.hpp"
#include "../../core/detail/flat_rows.hpp"
#include "../../core/detail/pool_rule.hpp"
#include "../../core/detail/scope_exit.hpp"
#include "../../core/logical_observables.hpp"
#include "../../ensemble/serial_ensemble_options.hpp"
#include "../../ensemble/serial_ensemble_team.hpp"
#include "../../lsd/lsd_decoder.hpp"
#include "../../osd/osd_decoder.hpp"
#include "../../../runtime/cpu_topology.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef LDPC_ENSEMBLE_REPAIR_SPY
#include <mutex>
#endif

namespace ldpc {
namespace detail {

#ifdef LDPC_ENSEMBLE_REPAIR_SPY
// The test-only repair-solve spy. It exists for one statement no published
// counter can make: that the repair stage performs exactly the solves a
// failed shot is due (one per distinct handed-over row,
// ensemble_detail::failure_row_count; the member rows under
// repair_each_member), zero on a converged shot, and on the rows
// the ensemble handed over. The pipelines' own
// `{lsd,osd}_invocations` sum the marks the body sets before each solve, so
// they count attempts and cannot say that a solve ran or which row it read;
// the spy records the calls themselves and their input rows.
//
// Only the tests/cpp target that defines LDPC_ENSEMBLE_REPAIR_SPY compiles
// this block and the calls that record.
//
// The log is process-wide because the adapters are cloned per worker and a
// batch solves from several of them at once; the mutex is what makes the
// record set well defined under that. A spy build is never a timing build.
struct RepairSolveRecord {
    std::vector<uint8_t> syndrome;
    std::vector<double> llrs;
    bool logical = false;
};

inline std::vector<RepairSolveRecord>& repair_solve_log() {
    static std::vector<RepairSolveRecord> log;
    return log;
}

inline std::mutex& repair_solve_log_mutex() {
    static std::mutex guard;
    return guard;
}

inline void clear_repair_solve_log() {
    const std::lock_guard<std::mutex> guard(repair_solve_log_mutex());
    repair_solve_log().clear();
}

// Widened to `double` whatever the ensemble's `T`, so one probe can compare an
// f32 and an f64 pipeline's handoff with the same reference vector.
template <typename T>
inline void record_repair_solve(detail::SyndromeView syndrome,
                                std::span<const T> llrs,
                                bool logical) {
    RepairSolveRecord record;
    record.syndrome.assign(syndrome.begin(), syndrome.end());
    record.llrs.reserve(llrs.size());
    for (const T value : llrs) {
        record.llrs.push_back(static_cast<double>(value));
    }
    record.logical = logical;
    const std::lock_guard<std::mutex> guard(repair_solve_log_mutex());
    repair_solve_log().push_back(std::move(record));
}
#endif  // LDPC_ENSEMBLE_REPAIR_SPY

// The seconds an ensemble call spends in its order-0 repair
// (counters['repair_solve_seconds']). Off unless `collect_statistics` is set,
// and then no clock is read. Each worker's adapter keeps its own sum; the
// pipeline adds them when the property is read.
class SolveClock {
public:
    // Both are per-call state, cleared where the invocation counters are.
    void set_solve_clock(bool enabled) noexcept { solve_clock_ = enabled; }
    void reset_solve_nanos() noexcept { solve_nanos_ = 0; }
    bool solve_clock() const noexcept { return solve_clock_; }
    uint64_t solve_nanos() const noexcept { return solve_nanos_; }

protected:
    // `fn` is the solve. The result is a reference into the solver's own
    // storage and is returned unchanged; only the wall time around it is new.
    template <typename Fn>
    const std::vector<uint8_t>& timed_solve(Fn&& fn) {
        if (!solve_clock_) {
            return fn();
        }
        const auto started = std::chrono::steady_clock::now();
        const auto publish_time = ScopeExit([this, started]() noexcept {
            solve_nanos_ += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started)
                    .count());
        });
        return fn();
    }

private:
    bool solve_clock_ = false;
    uint64_t solve_nanos_ = 0;
};

// The operations either pipeline performs on its order-0 solver: one solve,
// its logical form and the satisfaction answer (those three per repaired
// shot) plus the clone the worker pool is built from, which runs at pool
// setup, once per worker-count change. All four are
// required here, because an adapter that dropped
// any of them would fail to compile in the stage-two bodies anyway: far from
// this concept, and with a message about the call.
// No other per-shot operation is reachable through an adapter, so adding a
// solver cannot smuggle a new semantic hook into the shared stages.
// (Adapters additionally forward the logical-observable configuration setters;
// those run once per configuration change, so they are not
// part of this concept.)
template <typename A, typename T>
concept EnsemblePostprocessAdapter =
    requires(A& adapter, const A& const_adapter,
             detail::SyndromeView syndrome,
             std::span<const T> llrs, int thread_budget) {
        { adapter.solve(syndrome, llrs, thread_budget) }
            -> std::same_as<const std::vector<uint8_t>&>;
        { adapter.solve_logical(syndrome, llrs, thread_budget) }
            -> std::same_as<const std::vector<uint8_t>&>;
        { const_adapter.last_satisfied() } -> std::same_as<bool>;
        { const_adapter.clone_for_worker() } -> std::same_as<A>;
        { const_adapter.retained_bytes() } -> std::same_as<std::size_t>;
        { const_adapter.retained_byte_ceiling() }
            -> std::same_as<std::size_t>;
        { adapter.parallel_budgets_offered() } -> std::same_as<uint64_t>;
        { adapter.parallel_budgets_granted() } -> std::same_as<uint64_t>;
        { adapter.parallel_teams_opened() } -> std::same_as<uint64_t>;
        { adapter.parallel_actual_workers_max() } -> std::same_as<int>;
    };

// The sentences a declined tail-solver request publishes. `tail_solver
// = Parallel` asks for a team inside one shot's solve.
//
// The solver's contract decides whether it gets one, and where it does not
// the request is declined with one of these, never raised: the shot is solved
// serially, with the same correction. See SerialEnsembleTailSolver.
inline constexpr const char* kTailSolverNestedReason =
    "the parallel tail solve would nest inside the repair stage's "
    "shot-parallel region";
inline constexpr const char* kTailSolverNoEntryReason =
    "this build has no cluster-parallel tail solve";
inline constexpr const char* kTailSolverWorkerBudgetReason =
    "the parallel tail solve resolved to one available worker";
inline constexpr const char* kTailSolverOsdNoEntryReason =
    "the order-0 OSD tail has no cluster-parallel solve";
inline constexpr const char* kTailSolverBypassReason =
    "a one-member ensemble runs its plain decoder, "
    "which owns no ensemble tail";

// The refusals both ensemble pipelines raise, named once; the sentences that
// name a family ("ensemble LSD failed to ...") stay with that family.
inline constexpr const char* kRepairEachMemberIntegerReason =
    "repair_each_member requires the float member store (precision 'f32' or 'f64')";
inline constexpr const char* kRepairEachMemberForceReason =
    "repair_each_member runs the scalar member loop: simd_mode=Force asks for "
    "the cross-shot route, whose members stay in tile lanes";
inline constexpr const char* kRepairEachMemberAutoReason =
    "repair_each_member runs the scalar member loop";
inline constexpr const char* kFlatOutputShapeReason =
    "flat batch output block does not match the call shape";
inline constexpr const char* kBatchAggregateOverflowReason =
    "batch aggregate allocation size overflow";
inline constexpr const char* kFailureAggregateOverflowReason =
    "failure aggregate size overflow";
inline constexpr const char* kFailureAggregateCountReason =
    "failure aggregate count disagrees with failure shots";

// LSD-0 adapter. A narrow friend of LsdDecoder<T>: the pipeline has already
// validated the syndrome and keeps the compact LLR buffer stable for the
// synchronous stage, so the borrowed prevalidated entries are the correct
// ones and public `solve` would revalidate per shot.
template <typename T>
class LsdSolverAdapter : public SolveClock {
public:
    // `refine_max` is the owner's refinement bound (lsd_options.hpp): the CPU
    // sector-passing decoder alone passes kSectorLsdRefineMax.
    LsdSolverAdapter(const PCM& pcm, LsdOptions<T> options, int refine_max = kLsdRefineMax)
        : solver_(pcm, options, refine_max) {}

    // `thread_budget` caps the team. One is the serial solve, said
    // explicitly. Above one is an explicit width the caller owns the cores
    // for. Zero says the caller stated no width and the solver is to resolve
    // one itself, on physical cores, which is
    // why the guard below tests for one rather than for "one or less".
    //
    // The dispatch seam, and why it is a `requires`. The
    // cluster-parallel solve (LSD (P), the same decoder making the same
    // decisions with one round phase shared across a team) exists on the LSD
    // solver and not on the OSD one: where the entry exists a budget above one
    // reaches it; where it does not, the budget is declined and the shot is
    // solved serially, which is the same correction either way. What a caller
    // must not have to guess is which of those happened, so both are counted:
    // `offered` is what the dispatch asked for, `granted` what the solver
    // actually took.
    const std::vector<uint8_t>& solve(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget = 1) {
#ifdef LDPC_ENSEMBLE_REPAIR_SPY
        record_repair_solve<T>(syndrome, llrs, /*logical=*/false);
#endif
        const auto count = ScopeExit([this]() noexcept { count_refine(); });
        return timed_solve([&]() -> const std::vector<uint8_t>& {
            if (thread_budget == 1) {
                return solver_.solve_prevalidated(syndrome, llrs);
            }
            ++parallel_budgets_offered_;
            if constexpr (requires {
                              solver_.solve_prevalidated_parallel(
                                  syndrome, llrs, thread_budget);
                          }) {
                const ParallelWitnessGuard witness(*this);
                return solver_.solve_prevalidated_parallel(
                    syndrome, llrs, thread_budget);
            } else {
                return solver_.solve_prevalidated(syndrome, llrs);
            }
        });
    }
    const std::vector<uint8_t>& solve_logical(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget = 1) {
#ifdef LDPC_ENSEMBLE_REPAIR_SPY
        record_repair_solve<T>(syndrome, llrs, /*logical=*/true);
#endif
        const auto count = ScopeExit([this]() noexcept { count_refine(); });
        return timed_solve([&]() -> const std::vector<uint8_t>& {
            if (thread_budget == 1) {
                return solver_.solve_logical_prevalidated(syndrome, llrs);
            }
            ++parallel_budgets_offered_;
            if constexpr (requires {
                              solver_.solve_logical_prevalidated_parallel(
                                  syndrome, llrs, thread_budget);
                          }) {
                const ParallelWitnessGuard witness(*this);
                return solver_.solve_logical_prevalidated_parallel(
                    syndrome, llrs, thread_budget);
            } else {
                return solver_.solve_logical_prevalidated(syndrome, llrs);
            }
        });
    }
    // True where a budget can reach a team at all, asked of the same
    // expression the seam above dispatches on, so the answer and the dispatch
    // cannot drift apart. The pipelines read it to publish the decline reason
    // a caller sees.
    static constexpr bool has_cluster_parallel_solve() noexcept {
#if defined(_OPENMP)
        return requires(LsdDecoder<T>& solver, detail::SyndromeView syndrome,
                        std::span<const T> llrs) {
            solver.solve_prevalidated_parallel(syndrome, llrs, 2);
        };
#else
        return false;
#endif
    }
    // The cluster-parallel entry is production-compiled; the one
    // build without it is a build without OpenMP, which has no team to run it.
    static constexpr const char* cluster_parallel_absent_reason() noexcept {
        return kTailSolverNoEntryReason;
    }
    // The dispatch witnesses. The parallel solve publishes the serial solve's
    // bytes by construction, so no output comparison can tell a budget that
    // was spent from one that was declined. These three are what a route test
    // asserts instead, and they are per call: the owning pipeline clears them
    // where it clears its invocation count.
    //
    //   offered: solves this call handed a budget above one. The dispatch
    //     request: it depends on the configuration and the call shape only.
    //   granted; solves whose budget survived the solver's own contract
    //     (OpenMP present, nesting level zero, more than one processor). Zero
    //     wherever the cluster-parallel entry does not exist.
    //   teams: solves in which some round's work estimate reached the
    //     solver's gate and a team was really opened. Bounded above by
    //     `granted`; a shot too small to earn one leaves it
    //     at zero, which is the gate working.
    uint64_t parallel_budgets_offered() const noexcept {
        return parallel_budgets_offered_;
    }
    uint64_t parallel_budgets_granted() const noexcept {
        return parallel_budgets_granted_;
    }
    uint64_t parallel_teams_opened() const noexcept {
        return parallel_teams_opened_;
    }
    int parallel_actual_workers_max() const noexcept {
        return parallel_actual_workers_max_;
    }
    void reset_parallel_witness() noexcept {
        parallel_budgets_offered_ = 0;
        parallel_budgets_granted_ = 0;
        parallel_teams_opened_ = 0;
        parallel_actual_workers_max_ = 0;
    }
#ifdef LDPC_LSD_TRACE
    // Test-only sector traces borrow the solver's existing decision sink.
    void set_trace_sink(std::vector<long long>* sink) { solver_.set_trace_sink(sink); }
#endif
    bool last_satisfied() const noexcept {
        return solver_.last_satisfied();
    }
    std::size_t retained_bytes() const noexcept {
        return solver_.retained_bytes();
    }
    std::size_t retained_byte_ceiling() const noexcept {
        return solver_.retained_byte_ceiling();
    }
    // LsdDecoder's bounded retention: the ceiling a clone of this solver is
    // priced at once bound, and the call that bounds one (an owner's
    // additional worker slot; the owner itself keeps its retention).
    std::size_t bounded_retained_byte_ceiling() const noexcept {
        return solver_.bounded_retained_byte_ceiling();
    }
    void bound_retention() noexcept { solver_.bound_retention(); }
    LsdSolverAdapter clone_for_worker() const {
        LsdSolverAdapter clone(solver_, CloneTag{});
        clone.set_solve_clock(solve_clock());
        return clone;
    }
    void set_logical_observables(const PCM& logical_pcm, bool logical_only) {
        solver_.set_logical_observables(logical_pcm, logical_only);
    }
    void clear_logical_observables() { solver_.clear_logical_observables(); }
    void set_logical_only(bool enabled) { solver_.set_logical_only(enabled); }
    // At construction only: the LSD refinement's prior weights and constants
    // (LsdDecoder::set_refine_priors); worker clones copy them.
    const LsdOptions<T>& options() const noexcept { return solver_.options(); }
    void set_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights,
                           lsd_detail::RefineConstants constants) {
        solver_.set_refine_priors(std::move(weights), constants);
    }
    void set_refine(bool on) noexcept { solver_.set_refine(on); }
    // The last solve's refinement statistics, or null while lsd_refine is 0.
    const lsd_detail::RefineState* refine_state() const noexcept { return solver_.refine_state(); }
    // The refinement's counts of this worker's solves this call, accumulated
    // only under the statistics switch (the solve clock), cleared with it.
    const lsd_detail::RefineTotals& refine_totals() const noexcept { return refine_totals_; }
    lsd_detail::RefineTotals& refine_totals() noexcept { return refine_totals_; }
    void reset_refine_totals() noexcept { refine_totals_ = {}; }

private:
    struct CloneTag {};
    LsdSolverAdapter(const LsdDecoder<T>& src, CloneTag)
        : solver_(src, typename LsdDecoder<T>::CloneTag{}) {}

    void count_refine() noexcept {
        const lsd_detail::RefineState* const state = solver_.refine_state();
        if (state == nullptr || !solve_clock()) return;
        refine_totals_.solves += state->collecting > 0;
        refine_totals_.admissions += static_cast<std::uint64_t>(state->admissions);
        refine_totals_.witnesses += static_cast<std::uint64_t>(state->captures);
        refine_totals_.moves += static_cast<std::uint64_t>(state->moves);
        refine_totals_.arena_full += state->full;
    }
    lsd_detail::RefineTotals refine_totals_{};

    // Read straight off the solve that just ran, and read on the throwing
    // path too: a solve that raises still spent the budget it was handed, and
    // the enclosing stage publishes its invocation count from the attempt
    // marks before it rethrows, so a witness skipped here would report zero
    // grants against a non-zero invocation exactly where a failure most needs
    // describing. A scope guard is all that is needed: the readback happens
    // on the way out, whichever way that is.
    void record_parallel_witness() noexcept {
        if constexpr (requires(const LsdDecoder<T>& solver) {
                          solver.last_parallel_budget_granted();
                          solver.last_parallel_team_opened();
                          solver.last_parallel_actual_worker_width();
                      }) {
            parallel_budgets_granted_ +=
                solver_.last_parallel_budget_granted() ? 1U : 0U;
            parallel_teams_opened_ +=
                solver_.last_parallel_team_opened() ? 1U : 0U;
            parallel_actual_workers_max_ = std::max(
                parallel_actual_workers_max_,
                solver_.last_parallel_actual_worker_width());
        }
    }
    struct ParallelWitnessGuard {
        explicit ParallelWitnessGuard(LsdSolverAdapter& owner) noexcept
            : owner_(owner) {}
        ~ParallelWitnessGuard() { owner_.record_parallel_witness(); }
        ParallelWitnessGuard(const ParallelWitnessGuard&) = delete;
        ParallelWitnessGuard& operator=(const ParallelWitnessGuard&) = delete;
        LsdSolverAdapter& owner_;
    };

    LsdDecoder<T> solver_;
    uint64_t parallel_budgets_offered_ = 0;
    uint64_t parallel_budgets_granted_ = 0;
    uint64_t parallel_teams_opened_ = 0;
    int parallel_actual_workers_max_ = 0;
};

// OSD-0 adapter. The same narrow friendship for OsdDecoder<T>, whose
// prevalidated solve is private, with MaintainedPipelineCore<BpOsdFamily<T>>
// (the BP+OSD-0 core) among its other friends.
// OSD's own finiteness scan of caller-supplied LLRs stays: it is part of that
// decoder's contract and is what rejects a non-finite aggregate before the
// dense elimination reads it.
template <typename T>
class OsdSolverAdapter : public SolveClock {
public:
    OsdSolverAdapter(const PCM& pcm, OsdOptions<T> options)
        : solver_(pcm, options) {}

    // The same shape as the LSD-0 adapter, and the same seam, so the two
    // pipelines' stage-two bodies stay one body. order-0 OSD has no
    // cluster-parallel solve: its repair is one dense elimination over the
    // ranked columns, not a wavefront of independent clusters, so there is no
    // round phase to share and no entry for the seam to find. A budget
    // offered here is therefore always declined: counted, so the caller can
    // see that it was asked for and refused, and reported through the
    // pipeline's decline reason.
    const std::vector<uint8_t>& solve(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget = 1) {
#ifdef LDPC_ENSEMBLE_REPAIR_SPY
        record_repair_solve<T>(syndrome, llrs, /*logical=*/false);
#endif
        if (thread_budget != 1) {
            ++parallel_budgets_offered_;
        }
        return timed_solve([&]() -> const std::vector<uint8_t>& {
            return solver_.solve_prevalidated(syndrome, llrs);
        });
    }
    const std::vector<uint8_t>& solve_logical(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget = 1) {
#ifdef LDPC_ENSEMBLE_REPAIR_SPY
        record_repair_solve<T>(syndrome, llrs, /*logical=*/true);
#endif
        if (thread_budget != 1) {
            ++parallel_budgets_offered_;
        }
        return timed_solve([&]() -> const std::vector<uint8_t>& {
            return solver_.solve_logical_prevalidated(syndrome, llrs);
        });
    }
    static constexpr bool has_cluster_parallel_solve() noexcept {
        return false;
    }
    // Not a build fact here, and the sentence says so: order-0 OSD's repair
    // is one dense elimination over the ranked columns, so there is no round
    // phase for a team to share on any build.
    static constexpr const char* cluster_parallel_absent_reason() noexcept {
        return kTailSolverOsdNoEntryReason;
    }
    uint64_t parallel_budgets_offered() const noexcept {
        return parallel_budgets_offered_;
    }
    uint64_t parallel_budgets_granted() const noexcept { return 0U; }
    uint64_t parallel_teams_opened() const noexcept { return 0U; }
    int parallel_actual_workers_max() const noexcept { return 0; }
    void reset_parallel_witness() noexcept {
        parallel_budgets_offered_ = 0;
    }
    bool last_satisfied() const noexcept {
        return solver_.last_satisfied();
    }
    std::size_t retained_bytes() const noexcept {
        return solver_.retained_bytes();
    }
    std::size_t retained_byte_ceiling() const noexcept {
        return solver_.retained_byte_ceiling();
    }
    OsdSolverAdapter clone_for_worker() const {
        OsdSolverAdapter clone(*this, CloneTag{});
        clone.set_solve_clock(solve_clock());
        return clone;
    }
    // No byte row: this adapter is reached only from the ensemble repair pool,
    // and the pipeline restores the row (restore_byte_row) before any
    // physical call of a logical-only owner, so here (and only here) the
    // stronger promise that no caller will ask this solver for bytes is
    // checkable. It buys the pool one full-length correction row per clone.
    // A further-row hand-off (failure_aggregate = both) scores up to four
    // physical corrections even on a logical-only route, so its pipeline keeps
    // the byte row.
    void set_logical_observables(const PCM& logical_pcm, bool logical_only) {
        solver_.set_logical_observables(logical_pcm, logical_only);
        solver_.set_retires_byte_row(logical_only && !keeps_byte_row_);
    }
    void clear_logical_observables() { solver_.clear_logical_observables(); }
    // The byte row is restored before the mode leaves logical-only (the one
    // step that allocates) and retired after the mode enters it, so a failed
    // call leaves the solver on its previous mode and staging.
    void set_logical_only(bool enabled) {
        if (!enabled) {
            solver_.set_retires_byte_row(false);
        }
        solver_.set_logical_only(enabled);
        if (enabled) {
            solver_.set_retires_byte_row(!keeps_byte_row_);
        }
    }
    void keep_byte_row() { keeps_byte_row_ = true; }
    // Restores a retired byte row for an explicit physical call; whether the
    // row was retired. The next logical-only reconfiguration retires it again.
    bool restore_byte_row() {
        if (!solver_.retires_byte_row_) {
            return false;
        }
        solver_.set_retires_byte_row(false);
        return true;
    }
    // The OSD refinement's prior weights (osd_refine > 0).
    void set_osd_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights) {
        solver_.set_osd_refine_priors(std::move(weights));
    }
    int osd_refine_witnesses() const noexcept { return solver_.osd_refine_witnesses(); }

private:
    struct CloneTag {};
    OsdSolverAdapter(const OsdSolverAdapter& src, CloneTag)
        : solver_(src.solver_, typename OsdDecoder<T>::CloneTag{}),
          keeps_byte_row_(src.keeps_byte_row_) {}

    OsdDecoder<T> solver_;
    bool keeps_byte_row_ = false;
    uint64_t parallel_budgets_offered_ = 0;
};

static_assert(EnsemblePostprocessAdapter<LsdSolverAdapter<float>, float>,
              "LsdSolverAdapter<float> must satisfy the narrow adapter shape");
static_assert(EnsemblePostprocessAdapter<OsdSolverAdapter<double>, double>,
              "OsdSolverAdapter<double> must satisfy the narrow adapter shape");

// One complete expensive-repair worker. Keeping the solver and its optional
// scratch, a further-row hand-off's physical row (`hard`), in one object makes publication atomic and gives
// runtime::WorkerPool one complete post-solve retained-byte ceiling to price. A solver whose adapter has bounded
// retention (LSD-0) is bounded at construction and priced at that bound; the configured owner keeps its own.
// The actual-retention answer remains a diagnostic; admission uses the
// conservative solver/scratch ceiling. Immutable matrix state shared by all
// clones remains excluded by each solver's documented retained-byte contract.
template <typename Adapter, typename T>
struct EnsembleRepairWorkerSlot {
    EnsembleRepairWorkerSlot(Adapter&& repair_in,
                             std::size_t bit_count,
                             bool hard_row = false,
                             bool member_rows = false)
        : repair(std::move(repair_in)) {
        // A pool slot's solver runs under bounded retention where its adapter
        // has one, and heap_byte_ceiling() prices it at that bound.
        if constexpr (requires(Adapter& adapter) { adapter.bound_retention(); }) {
            repair.bound_retention();
        }
        if (hard_row || member_rows) {
            hard.assign(bit_count, 0U);
        }
        if (member_rows) {
            best.assign(bit_count, 0U);
        }
    }

    std::size_t retained_bytes() const noexcept {
        std::size_t bytes = repair.retained_bytes();
        bytes = retained_ceiling_add(bytes, hard.capacity());
        return retained_ceiling_add(bytes, best.capacity());
    }

    static std::size_t heap_byte_ceiling(const Adapter& repair,
                                         std::size_t bit_count,
                                         bool hard_row = false,
                                         bool member_rows = false) noexcept {
        std::size_t bytes = 0;
        if constexpr (requires(const Adapter& adapter) { adapter.bounded_retained_byte_ceiling(); }) {
            bytes = repair.bounded_retained_byte_ceiling();
        } else {
            bytes = repair.retained_byte_ceiling();
        }
        if (hard_row || member_rows) {
            bytes = retained_ceiling_add(bytes, bit_count);
        }
        if (member_rows) {
            bytes = retained_ceiling_add(bytes, bit_count);
        }
        return bytes;
    }

    Adapter repair;
    std::vector<uint8_t> hard;
    // repair_each_member: the cheapest member candidate so far.
    std::vector<uint8_t> best;
};

#ifndef NDEBUG
// Debug-build reproof that a published physical correction satisfies the
// requested syndrome. The maintained solvers already prove it; this is the
// wrapper's redundant CSR check and never runs in a release build.
inline void verify_correction(const PCM& pcm,
                              detail::SyndromeView syndrome,
                              detail::SyndromeView correction,
                              const char* unsatisfied_error) {
    if (correction.size() != static_cast<size_t>(pcm.bit_count)) {
        LDPC_THROW("decoder produced a correction with the wrong size");
    }
    for (uint8_t value : correction) {
        if (value > 1) {
            LDPC_THROW("decoder produced a non-binary correction");
        }
    }
    for (int row = 0; row < pcm.check_count; ++row) {
        uint8_t parity = 0;
        for (int edge = pcm.csr_ptr[static_cast<size_t>(row)];
             edge < pcm.csr_ptr[static_cast<size_t>(row + 1)];
             ++edge) {
            parity ^= correction[static_cast<size_t>(
                pcm.csr_ind[static_cast<size_t>(edge)])];
        }
        if (parity != syndrome[static_cast<size_t>(row)]) {
            LDPC_THROW(unsatisfied_error);
        }
    }
}
#endif

// A stage-one chunk holds as many shots as the call's flush bound F holds
// staged rows for (at least one), so its transient aggregate block is at most
// max(F, r) for a row of r bytes however large the batch, and one chunk pays
// one team fork, join and
// merge. F is a memory share (min(256 MiB, A / 4), or 256 MiB unread), never
// a function of the batch, so a large batch never allocates a [batch][bit]
// block. A staged row is the ensemble's handoff_width() values: four times
// the bits under a resolved 'both'. The block lives for the call
// (run_stage_one_chunks) and is never initialised: only a failed shot's row is
// written and read, so a page no failed shot touches is never faulted in.
inline size_t stage_one_chunk_capacity(size_t batch_size, size_t row_bytes,
                                       size_t flush_bytes) {
    return std::min(batch_size,
                    std::max<size_t>(size_t{1},
                                     flush_bytes / std::max<size_t>(row_bytes, 1)));
}

// Append one finished chunk's failures to the stable compact staging, in
// ascending shot order. `aggregate_llrs` stays [failure][bit], never
// [shot][bit].
template <typename T>
inline void compact_chunk_failures(
    size_t chunk_begin,
    size_t chunk_size,
    size_t bits,
    const std::vector<uint8_t>& batch_failed,
    const T* chunk_aggregate_llrs,
    std::vector<size_t>& failure_shots,
    std::vector<T>& aggregate_llrs) {
    const auto failed_begin =
        batch_failed.begin() + static_cast<std::ptrdiff_t>(chunk_begin);
    const size_t chunk_failures = static_cast<size_t>(
        std::count(failed_begin,
                   failed_begin + static_cast<std::ptrdiff_t>(chunk_size),
                   uint8_t{1}));
    const size_t first_failure = failure_shots.size();
    const size_t total_failures = first_failure + chunk_failures;
    failure_shots.resize(total_failures);
    aggregate_llrs.resize(total_failures * bits);
    size_t failure = first_failure;
    for (size_t local = 0; local < chunk_size; ++local) {
        const size_t shot = chunk_begin + local;
        if (batch_failed[shot] == 0) {
            continue;
        }
        failure_shots[failure] = shot;
        if (bits != 0) {
            const T* source = chunk_aggregate_llrs + local * bits;
            std::copy(source,
                      source + static_cast<std::ptrdiff_t>(bits),
                      aggregate_llrs.begin() +
                          static_cast<std::ptrdiff_t>(failure * bits));
        }
        ++failure;
    }
}

// The one parallel-region skeleton both pipelines use for every batch stage:
// a static-scheduled region over `count` items and the shared containment
// (decoders/core/detail/batch_shot_failure.hpp). No C++ exception may cross an
// OpenMP boundary, so the body's throw is captured here and rethrown by the
// caller after it has published whatever the contract says survives a throw.
//
// The containment keeps the lowest failing item index (batch_shot_failure.hpp):
// a stage-one item is a shot within its chunk, and a stage-two item is a
// failed shot in ascending shot order (compact_chunk_failures() puts them
// there), so in both stages the index the caller hears about is the earliest
// shot that failed.
//
// The team never shrinks. `team_width` is the call's resolved width. A stage
// with fewer workers than that (the repair stage's pool target is the failed
// shot count) still opens its region at the call width at level zero, and the
// threads at or above `thread_count` take no item: a narrower team would make
// the runtime release pool threads that the next full-width region recreates,
// and fresh threads queue behind spinning ones. The first `thread_count`
// threads take exactly the contiguous blocks schedule(static) gives them, so
// the item, worker and clone of every body call are unchanged. A runtime that
// staffs fewer threads (OMP_THREAD_LIMIT, OMP_DYNAMIC) has its staffed threads
// deal the same items among themselves, so no item is left unrun.
template <typename Body>
inline void run_captured_parallel_for(
    size_t count,
    int thread_count,
    BatchShotFailure& failure,
    Body body,
    [[maybe_unused]] int team_width = 0) {
    // A one-item (or one-worker) stage has no parallel work to distribute.
    // Execute it directly: no serialised OpenMP region opens. At
    // level zero a serialised region would make a batch-one latency tail look
    // nested to LSD and suppress its own cluster team; inside an outer region
    // it would be a real nested `num_threads(1)` construct.
    if (count <= 1U || thread_count <= 1) {
        for (int index = 0; index < static_cast<int>(count); ++index) {
            run_contained(failure, index, [&]() {
                body(static_cast<size_t>(index), 0);
            });
        }
        return;
    }
#ifdef _OPENMP
    if (team_width > thread_count && omp_get_level() == 0) {
        const int items = static_cast<int>(count);
        // Both teams open through the shared opener (batch_types.hpp):
        // proc_bind(spread) where the places pair SMT siblings and the team
        // fits on distinct cores, the bind-var elsewhere.
        batch_detail::open_worker_team(team_width, [&] {
            // The blocks are dealt over the threads the runtime staffed, which
            // OMP_THREAD_LIMIT or OMP_DYNAMIC can make fewer than
            // `thread_count`: every item then still runs, on a clone below
            // `thread_count`. A full team deals exactly the blocks above.
            const int active = std::min(thread_count, omp_get_num_threads());
            const int base = items / active, extra = items % active;
            const int thread = omp_get_thread_num();
            if (thread < active) {
                // schedule(static)'s blocks: the first `extra` threads take one more.
                const int begin = thread * base + std::min(thread, extra);
                const int end = begin + base + (thread < extra ? 1 : 0);
                for (int index = begin; index < end; ++index) {
                    run_contained(failure, index, [&]() {
                        body(static_cast<size_t>(index), thread);
                    });
                }
            }
        });
        return;
    }
#endif
    const auto items_loop = [&]() {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int index = 0; index < static_cast<int>(count); ++index) {
        run_contained(failure, index, [&]() {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            body(static_cast<size_t>(index), thread);
        });
    }
    };
#ifdef _OPENMP
    batch_detail::open_worker_team(thread_count, items_loop);
#else
    items_loop();
#endif
}

// repair_each_member (opt-in): the member candidates of a failed shot. Every
// member's own hand-off row, in member-ID order, from the ensemble's state
// after the shot (no member's BP runs again): its round-minimum plane under
// llr_history = 'round_minimum' (every member keeps one under the option),
// else its final posterior. They are staged after the aggregate row(s), so a
// shot's staged row is handoff_width() + member_count x bits values and stays
// within the call's flush bound like any other row.
template <typename Ensemble, typename T>
inline T* append_member_rows(const Ensemble& ensemble, T* out) {
    const size_t bits = ensemble.last_aggregate_llrs().size();
    for (size_t member = 0; member < static_cast<size_t>(ensemble.member_count()); ++member) {
        const T* row = ensemble.member_repair_row(member);
        out = std::copy(row, row + static_cast<std::ptrdiff_t>(bits), out);
    }
    return out;
}

// Publish one completed BP stage. Success publication remains a callback so
// physical copies and packed logical projection keep their own access
// and proof rules. Metadata is written in one exception order:
// iterations first, success output before flags, failure flag before staging.
// A failed shot stages its hand-off row, `width` = ensemble.handoff_width().
template <typename Ensemble, typename T, typename PublishSuccess>
inline void publish_stage_one_shot(
    const Ensemble& ensemble, size_t shot, size_t local, size_t width,
    std::vector<int>* out_iters, std::vector<uint8_t>* out_converged,
    std::vector<int>* out_members, std::vector<uint8_t>* out_used_repair,
    std::vector<uint8_t>& failed, T* aggregate_staging,
    PublishSuccess&& publish_success, bool member_rows = false) {
    if (out_iters) (*out_iters)[shot] = ensemble.last_iters();
    if (ensemble.last_converged()) {
        publish_success();
        if (out_converged) (*out_converged)[shot] = 1;
        if (out_members) (*out_members)[shot] = ensemble.last_selected_member();
    } else {
        failed[shot] = 1;
        if (out_used_repair) (*out_used_repair)[shot] = 1;
        const auto& aggregate = ensemble.last_aggregate_llrs();
        const auto further = ensemble.last_further_rows_llrs();
        T* const row = aggregate_staging + local * width;
        T* const next = std::copy(further.begin(), further.end(),
                                  std::copy(aggregate.begin(), aggregate.end(), row));
        if (member_rows) {
            append_member_rows(ensemble, next);
        }
    }
}

// The one failed shot's hand-off row: the ensemble's aggregate itself, or
// under a resolved 'both' that row followed by the further rows, in `scratch`,
// and under repair_each_member every member's row after them.
template <typename Ensemble, typename T>
inline const std::vector<T>& single_handoff_row(const Ensemble& ensemble,
                                                std::vector<T>& scratch,
                                                bool member_rows = false) {
    const auto further = ensemble.last_further_rows_llrs();
    const auto& aggregate = ensemble.last_aggregate_llrs();
    if (further.empty() && !member_rows) {
        return aggregate;
    }
    const size_t bits = aggregate.size();
    scratch.resize(bits + further.size() +
                   (member_rows ? static_cast<size_t>(ensemble.member_count()) * bits : 0));
    T* next = std::copy(further.begin(), further.end(),
                        std::copy(aggregate.begin(), aggregate.end(), scratch.data()));
    if (member_rows) {
        append_member_rows(ensemble, next);
    }
    return scratch;
}

// The ordinary hand-off has up to four rows. Per-member repair can
// also fill an eight-worker team. A larger cohort uses successive turns,
// keeping the slot list and the parallel result storage bounded.
inline constexpr size_t kMaxRepairTeam = 8;

template <typename Adapter>
struct RepairSlots {
    std::span<Adapter* const> extra;
    int member_width = 0;
};

// Each turn lends the owner and its admitted clones one independent
// row apiece. A short grant deals the same slots across fewer workers.
// The caller counts attempts before launch, then reads the candidates
// and exceptions in row order. One remaining row runs on the owner.
template <typename Adapter, typename RowOf, typename Mark, typename Consider>
inline void solve_repair_rows(Adapter& repair, detail::SyndromeView syndrome,
                              size_t count, RowOf&& row_of, int thread_budget,
                              Mark&& mark, Consider&& consider, RepairSlots<Adapter> slots) {
    const auto extra = slots.extra;
    size_t next = 0;
    if (!extra.empty()) {
        assert(extra.size() < kMaxRepairTeam);
        const int region_width = slots.member_width <= static_cast<int>(kMaxRepairTeam) ? slots.member_width : 0;
        const auto solver = [&](size_t i) -> Adapter& { return i ? *extra[i - 1] : repair; };
        while (count - next > 1) {
            const size_t turn = std::min(count - next, extra.size() + 1);
            std::array<const std::vector<uint8_t>*, kMaxRepairTeam> trials{};
            std::array<std::exception_ptr, kMaxRepairTeam> errors{};
            for (size_t i = 0; i < turn; ++i) mark(next + i);
            const int width = static_cast<int>(turn);
            ensemble_detail::run_member_team(width, width, [&](int worker, const ensemble_detail::TeamSync& team) {
                const auto [first, last] = team.slice(width, worker);
                for (int row = first; row < last; ++row) {
                    const auto i = static_cast<size_t>(row);
                    try {
                        trials[i] = &solver(i).solve(syndrome, row_of(next + i), 1);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
            }, false, region_width);
            for (size_t i = 0; i < turn; ++i) {
                if (errors[i]) std::rethrow_exception(errors[i]);
                consider(next + i, *trials[i], solver(i).last_satisfied());
            }
            next += turn;
        }
    }
    for (; next < count; ++next) {
        mark(next);
        const auto& trial = repair.solve(syndrome, row_of(next), thread_budget);
        consider(next, trial, repair.last_satisfied());
    }
}

// repair_each_member: one solve per member after the aggregate solves.
// Keep the cheapest valid member, breaking ties by member ID. It replaces
// the aggregate unless that aggregate is valid and strictly cheaper.
template <typename Adapter, typename Ensemble, typename RowOf, typename Mark>
inline bool solve_each_member(Adapter& repair, const Ensemble& ensemble,
                              detail::SyndromeView syndrome, RowOf&& row_of,
                              int thread_budget, bool aggregate_satisfied, Mark&& mark,
                              std::span<uint8_t> out, std::vector<uint8_t>& best,
                              RepairSlots<Adapter> slots = {}) {
    bool have = false;
    const auto consider = [&](size_t, const std::vector<uint8_t>& candidate, bool valid) {
        if (valid && (!have || ensemble.prior_cost_less(std::span<const uint8_t>(candidate),
                                                       std::span<const uint8_t>(best)))) {
            std::copy(candidate.begin(), candidate.end(), best.begin());
            have = true;
        }
    };
    solve_repair_rows(repair, syndrome, static_cast<size_t>(ensemble.member_count()), row_of,
                      thread_budget, [&](size_t) { mark(); }, consider, slots);
    if (have && (!aggregate_satisfied ||
                 !ensemble.prior_cost_less(std::span<const uint8_t>(out),
                                           std::span<const uint8_t>(best)))) {
        std::copy(best.begin(), best.end(), out.begin());
        return true;
    }
    return aggregate_satisfied;
}

// The first-two, SECS, final first-two and all-member rows, in selection
// order. Equal rows have the same solve. Keep just the first occurrence,
// including when the round minimum and the final posterior coincide.
template <typename T>
struct DistinctRepairRows {
    static constexpr size_t capacity = ensemble_detail::failure_row_count(
        3, SerialEnsembleFailureAggregate::Both);
    std::array<std::span<const T>, capacity> rows;
    size_t count = 1;

    DistinctRepairRows(std::span<const T> published, std::span<const T> further) {
        rows[0] = published;
        const size_t bits = published.size();
        if (!further.empty() && (!bits || further.size() % bits || further.size() / bits >= capacity)) {
            LDPC_THROW(kFailureAggregateCountReason);
        }
        for (size_t offset = 0; offset < further.size(); offset += bits) {
            const auto row = further.subspan(offset, bits);
            size_t i = 0;
            while (i < count && std::memcmp(rows[i].data(), row.data(), row.size_bytes()) != 0) ++i;
            if (i == count) rows[count++] = row;
        }
    }
};

// The caller marks row zero. A tie keeps the earlier row. With no
// satisfying correction row zero stays published.
template <typename Adapter, typename Ensemble, typename T, typename Mark>
inline bool solve_best_of_rows(Adapter& repair, const Ensemble& ensemble,
                               detail::SyndromeView syndrome,
                               const DistinctRepairRows<T>& distinct, int thread_budget,
                               Mark&& mark, std::span<uint8_t> out,
                               RepairSlots<Adapter> slots = {}) {
    bool satisfied = false;
    const auto consider = [&](size_t index, const std::vector<uint8_t>& trial, bool valid) {
        if (index == 0 || (valid && (!satisfied ||
                ensemble.prior_cost_less(trial, std::span<const uint8_t>(out))))) {
            std::copy(trial.begin(), trial.end(), out.begin());
            satisfied = valid;
        }
    };
    solve_repair_rows(repair, syndrome, distinct.count, [&](size_t i) { return distinct.rows[i]; },
                      thread_budget, [&](size_t i) { if (i) mark(); }, consider, slots);
    return satisfied;
}

// The complete stage-one loop of a multi-member scalar batch, shared by the
// pipeline core's physical and logical routes:
// chunk the batch so transient aggregate storage stays bounded, run the chunk
// in a captured region, then compact that chunk's failures stably in
// ascending shot order. `body(shot, local, thread, staging)` is the only part
// that differs between the callers; it must mark `batch_failed[shot]` and stage
// the aggregate at `staging[local * bits]` for a failed shot, and write the
// shot's own output for a converged one. The chunk block `staging` is this
// call's, uninitialised (a converged shot's row is never read) and released
// on return, so retained bytes stay a function of the shape. The compact staging is
// repaired by `flush()` and cleared before a chunk's failures would take it
// past `flush_bytes`, and again once it reaches that bound, so beside the
// chunk block it never holds more than one chunk's rows. It is reserved to
// them once per call and so never reallocates: stage one stages at most
// 2 max(F, r) for a row of r bytes (the one-row floor), never every failure's
// row, and each failure is still repaired once, into its own row.
//
// A stage-one error stops the call at its shot. The failures staged below it
// are flushed first, so the raised error is the lowest failing shot's in
// either stage, at every thread count and chunk geometry.
template <typename T, typename Body, typename Flush>
inline void run_stage_one_chunks(
    size_t batch_size,
    size_t bits,
    int thread_count,
    BatchShotFailure& failure,
    const std::vector<uint8_t>& batch_failed,
    std::vector<size_t>& failure_shots,
    std::vector<T>& aggregate_llrs,
    Body body,
    size_t flush_bytes,
    Flush flush) {
    const size_t chunk_capacity =
        stage_one_chunk_capacity(batch_size, bits * sizeof(T), flush_bytes);
    const size_t flush_values = flush_bytes / sizeof(T);
    const auto chunk_aggregate_llrs =
        std::make_unique_for_overwrite<T[]>(chunk_capacity * bits);
    // The preflush keeps the compact block within one chunk's rows.
    aggregate_llrs.reserve(chunk_capacity * bits);
    failure_shots.reserve(chunk_capacity);
    for (size_t chunk_begin = 0;
         chunk_begin < batch_size;
         chunk_begin += chunk_capacity) {
        const size_t chunk_size = std::min(
            chunk_capacity, batch_size - chunk_begin);
        run_captured_parallel_for(
            chunk_size, thread_count, failure,
            [&](size_t local, int thread) {
                body(chunk_begin + local, local, thread,
                     chunk_aggregate_llrs.get());
            });
        const bool stage_one_failed = failure.failed();
        const size_t compacted =
            stage_one_failed ? static_cast<size_t>(failure.index())
                             : chunk_size;
        // Repair what is staged first where this chunk's failures would take
        // the compact block past F.
        const auto chunk_failed =
            batch_failed.begin() + static_cast<std::ptrdiff_t>(chunk_begin);
        if (!aggregate_llrs.empty() &&
            aggregate_llrs.size() +
                    static_cast<size_t>(std::count(
                        chunk_failed,
                        chunk_failed + static_cast<std::ptrdiff_t>(compacted),
                        uint8_t{1})) *
                        bits >
                flush_values) {
            flush();
            failure_shots.clear();
            aggregate_llrs.clear();
        }
        // The stable ascending-shot compaction of this chunk's failures into
        // the [failure][bit] block, shared by every scalar route; on a
        // stage-one error, of the shots below it.
        compact_chunk_failures(chunk_begin, compacted, bits, batch_failed,
                               chunk_aggregate_llrs.get(), failure_shots,
                               aggregate_llrs);
        if (stage_one_failed ||
            (aggregate_llrs.size() >= flush_values &&
             !aggregate_llrs.empty())) {
            flush();
            failure_shots.clear();
            aggregate_llrs.clear();
        }
        failure.rethrow_if_failed();
    }
}

// The stage-two region: each compacted failure's repair solves (one per distinct
// handed-over row, then one per member under repair_each_member), per-worker exception capture (no C++ exception may cross an
// OpenMP boundary), then the invocation count published from the attempt
// marks and the first captured error rethrown. `invoked` must be pre-sized to
// the failure count and holds each failure's solve count, written by the body
// before each solve, so an invocation that throws is still counted. The count
// is added to `out_invocations`, which the caller zeroes once per call, so the
// stages of one call sum.
template <typename Body>
inline void run_failure_stage(size_t failure_count,
                              int thread_count,
                              int team_width,
                              BatchShotFailure& failure,
                              const std::vector<uint8_t>& invoked,
                              uint64_t& out_invocations,
                              Body body) {
    run_captured_parallel_for(failure_count, thread_count, failure, body, team_width);
    // Published before the rethrow: an attempted solve is counted even when it
    // is the solve that raised.
    for (const uint8_t solves : invoked) {
        out_invocations += solves;
    }
    failure.rethrow_if_failed();
}

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_POSTPROCESS_DRIVER_HPP
