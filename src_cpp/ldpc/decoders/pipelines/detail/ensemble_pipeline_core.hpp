// detail/ensemble_pipeline_core.hpp
//
// EnsemblePipelineCore<Family>, the one body of EnsembleLsdDecoder and
// EnsembleOsdDecoder: a serial-schedule ensemble of BP decoders, then an
// order-0 repair of the shots that no member solved. Internal; the two public
// headers include it.
//
// A Family names what the two decoders do not share: the public class, the
// repair options, the solver adapter, the pipeline for one member, the error
// messages, two construction hooks, and `kClusterTail`, whether one repair can
// use a team. There are exactly two families. A new difference between the
// decoders becomes a member of the family, never a second copy of a route.
//
// - The repair runs only where every member failed, on the rows that
//   failure_aggregate names, up to four a shot by default. A repeated row is
//   solved once, and the cheapest correction is kept
//   (detail::solve_best_of_rows).
// - In a batch, BP runs first over all shots; the failed ones are compacted in
//   order, repaired in a second parallel region, and written back to their own
//   rows. ensemble_postprocess_driver.hpp holds the stages that need no state
//   of the pipeline.
// - There is no nested parallelism: the workers call the solver's single
//   prevalidated entry, never its batch.
// - One member bypasses the ensemble. The call goes to BpLsdDecoder or
//   BpOsdDecoder with the full BP options, and the repair reads the raw
//   posterior.
// - A logical batch never stores a [shot][bit] matrix of corrections.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_HPP
#define LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_HPP

#include "../../../core/error.hpp"
#include "../../../core/pcm_graph.hpp"
#include "../../core/batch_types.hpp"
#include "../../core/detail/flat_batch_boundary.hpp"
#include "../../core/detail/canonical_syndrome.hpp"
#include "../../core/detail/flat_rows.hpp"
#include "../../core/detail/pool_rule.hpp"
#include "../../core/detail/scope_exit.hpp"
#include "../../core/logical_observables.hpp"
#include "../../ensemble/serial_schedule_ensemble.hpp"
#include "../../../runtime/worker_pool.hpp"
#include "ensemble_postprocess_driver.hpp"

#include <optional>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {

#ifdef LDPC_PCM_GRAPH_TESTING
struct PcmGraphOwnershipTestAccess;
#endif

namespace detail {

struct WindowMatrixAccess;

// The pools (decoders/core/detail/pool_rule.hpp). The clones of the first stage
// hold BP only, and one repair pool serves every route. Its cap comes from
// runtime::cpu_budget(), never from omp_get_max_threads(), and each call lowers
// it to the live affinity and to the rows to repair. The pool admits as many
// clones as fit a byte budget at their largest size after a solve: by default
// what the requested width needs, at least 256 MiB and at most 12 GiB, or the
// `repair_pool_budget_bytes` that a caller names. If not even one clone fits,
// the configured solver repairs serially. Clones are kept between calls, also
// after a smaller one; only a change of configuration or destruction releases
// them.
template <class Family>
class EnsemblePipelineCore {
    using T = typename Family::Scalar;
    using Owner = typename Family::Owner;
    using Options = typename Family::Options;
    using Adapter = typename Family::Adapter;
    // The family's solver runs the LSD refinement (LSD, not OSD).
    static constexpr bool kRefines = requires(Adapter& adapter) { adapter.reset_refine_totals(); };
    // Close the shot once on its owning adapter, after any extra row
    // solvers have folded their counts into that adapter.
    struct RefineShot {
        explicit RefineShot(Adapter& adapter) noexcept : adapter_(&adapter) {
            if constexpr (kRefines) before_ = adapter.refine_totals();
        }
        RefineShot(const RefineShot&) = delete;
        RefineShot& operator=(const RefineShot&) = delete;
        ~RefineShot() {
            if constexpr (kRefines) adapter_->refine_totals().close_shot(before_);
        }
        Adapter* adapter_;
        lsd_detail::RefineTotals before_{};
    };
    using Direct = typename Family::Direct;
    // The public class builds through the constructors below and reads its
    // family's counters; the three seams reach the private flat entry and the
    // graph.
    friend Owner;
    friend struct WindowMatrixAccess;
    friend struct FlatBatchAccess;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct ldpc::PcmGraphOwnershipTestAccess;
#endif

public:
    // As SerialScheduleEnsemble::update_channel_probs(). The repair solver
    // reads its reliabilities with every shot and keeps nothing of the channel
    // but the refinement's prior weights.
    template <typename Commit = detail::RunNow>
    void update_channel_probs(const std::vector<T>& channel_probs, Commit commit = {}) {
        Owner next(owner(), channel_probs);
        RefinementWeights weights;
        if (repair_) weights = refinement_weights(*repair_, channel_probs);
        commit([&] {
            if (ensemble_) {
                ensemble_->hand_over_members(*next.ensemble_);
                set_refinement_weights(*repair_, std::move(weights));
                next.repair_ = std::move(repair_);
            }
            static_cast<Owner&>(*this) = std::move(next);
        });
    }
    // The values are not checked; see BpDecoder::update_llrs(). An ensemble
    // reads each within the LLRs of its error probabilities, 0 to 1/2.
    template <typename Commit = detail::RunNow>
    void update_llrs(std::span<const float> llrs, Commit commit = {}) { load_llrs(llrs, commit); }
    template <typename Commit = detail::RunNow>
    void update_llrs(std::span<const double> llrs, Commit commit = {}) { load_llrs(llrs, commit); }

    const std::vector<uint8_t>& decode(
        const std::vector<uint8_t>& syndrome);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    void set_logical_observables(const PCM& logical_pcm,
                                 bool enable_logical_only = true);
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return logical_enabled_; }
    int logical_observable_count() const noexcept {
        return logical_enabled_ ? logical_pcm_.check_count : 0;
    }
    bool get_logical_only() const noexcept { return logical_only_; }
    void set_logical_only(bool enabled);

    // The decoder's own ISA cap (`backend=`), forwarded to the ensemble that
    // owns the BP routes it can cap.
    // The M = 1 bypass builds a direct pipeline, so
    // the cap goes to whichever stage-one object this decoder actually has.
    // Sending it to only one of the two is how a bypassed decoder would
    // silently keep running uncapped.
    // Every worker pool is released, so the next batch clones the capped
    // stages: a retained stage-one clone carries the cap it was cloned with.
    void set_backend_request(const char* request) {
        if (ensemble_) {
            ensemble_->set_backend_request(request);
        }
        if (direct_pipeline_) {
            direct_pipeline_->set_backend_request(request);
        }
        invalidate_worker_caches();
    }
    const char* backend_request_name() const noexcept {
        if (ensemble_) {
            return ensemble_->backend_request_name();
        }
        return direct_pipeline_ ? direct_pipeline_->backend_request_name()
                                : "auto";
    }
    // The maintained pipeline's internal LLR channel, reached through the
    // one-member bypass (MaintainedPipelineCore::update_llrs); an
    // ensemble takes probabilities alone (null channel).
    const std::vector<T>* channel_llrs() const noexcept {
        return direct_pipeline_ ? &direct_pipeline_->channel_llrs() : nullptr;
    }

    // `packed_syndromes` is the optional bit-packed mirror of `syndromes`;
    // see ldpc::PackedSyndromeRows. It is forwarded unchanged to the
    // ensemble's cross-shot driver and read by nothing else: the direct
    // pipeline, the per-shot fallback and the whole repair stage take the
    // byte rows, so it can only remove reads. `out_used_repair` is the
    // family's used flag (`used_lsd` / `used_osd`).
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out_decodings,
                      std::vector<int>* out_iters = nullptr,
                      std::vector<uint8_t>* out_bp_converged = nullptr,
                      std::vector<int>* out_selected_members = nullptr,
                      std::vector<uint8_t>* out_used_repair = nullptr,
                      int num_threads = 0,
                      const PackedSyndromeRows* packed_syndromes = nullptr);
    void batch_decode_logical(
        const std::vector<std::vector<uint8_t>>& syndromes,
        std::vector<std::vector<uint8_t>>& out_logicals,
        std::vector<int>* out_iters = nullptr,
        std::vector<uint8_t>* out_bp_converged = nullptr,
        std::vector<int>* out_selected_members = nullptr,
        std::vector<uint8_t>* out_used_repair = nullptr,
        int num_threads = 0,
        const PackedSyndromeRows* packed_syndromes = nullptr);

    // The `last_*` family describes a single-shot call. Every
    // accessor from here to last_candidate_count(), and the
    // family's `last_used_*`, is published by decode() /
    // decode_logical() and by nothing else: a batch call
    // answers per shot through its own output blocks and
    // publishes only its batch-wide totals on this object.
    //
    // So after a one-row batch_decode() `last_used_*` reads false while
    // the invocation count reads one, as after a batch of any size.
    bool last_converged() const noexcept { return last_converged_; }
    bool last_converged_bp() const noexcept { return last_bp_converged_; }
    int last_iters() const noexcept { return last_iterations_; }
    int last_selected_member() const noexcept {
        return last_selected_member_;
    }
    SerialEnsembleAxis last_selected_axis() const noexcept {
        return last_selected_axis_;
    }
    int last_candidate_count() const noexcept {
        return last_candidate_count_;
    }
    // Diagnostic probe: how many post-processor solver
    // clones this decoder is holding right now. Always 0 on the one-member
    // bypass, which owns no pool.
    //
    // One pool per family. Every multi-member batch route (scalar,
    // cross-shot SIMD and path-parallel alike) repairs on this one pool, so
    // the number below is the whole of this decoder's repair-solver
    // retention. Stage-one clones are BP-only and carry no solver.
    //
    // Grow-only. The pool only ever appends, up to a cap frozen when the
    // decoder was configured from the machine's worker budget, and each call
    // activates a prefix of it. A
    // smaller or zero-failure call therefore reports the same number as the
    // fail-heavy call before it: that is the retention contract;
    // `postprocess_active_workers()` is the number that follows the
    // call.
    int postprocess_pool_size() const noexcept {
        return repair_pool_.constructed();
    }
    // ---- Requested-only pool diagnostics ---------------------------------
    // The three requested-pool numbers. Like every other counter on this
    // surface they are published only when `collect_statistics` was set at
    // construction: a decoder that did not ask to be measured reports 0 and
    // pays nothing.
    //
    // How many pool slots the last call actually used:
    // `min(cap, resolved_threads, failed_shots)`, the widest of its repair
    // stages. A single shot counts the extra slots used beside its owner
    // for distinct aggregate rows. A BP success uses no repair slots.
    int postprocess_active_workers() const noexcept {
        return ensemble_options_.collect_statistics ? repair_peak_active_ : 0;
    }
    // How many pool activations in this decoder's life appended to the pool
    // (a call activates once, or once per staged flush). One fail-heavy call
    // after a small one is one growth; alternating batch sizes forever is
    // still that same number.
    uint64_t postprocess_pool_growth_count() const noexcept {
        return ensemble_options_.collect_statistics
                   ? repair_pool_.growth_events()
                   : 0U;
    }
    // Retained mutable repair payload: solver slots and their optional
    // scratch. Compatibility row staging is call-local. Shared immutable
    // matrices and the separate one-member bypass are not charged per clone.
    uint64_t postprocess_retained_bytes() const noexcept;
    // The LSD refinement's counts of the last call (the lsd_refine_* keys),
    // summed over the adapters that ran it, under collect_statistics; null
    // when the family has no refinement, lsd_refine is 0 or statistics are off.
    std::optional<lsd_detail::RefineTotals> refine_totals() const noexcept {
        if constexpr (kRefines) {
            if (!ensemble_options_.collect_statistics || repair_options_.lsd_refine == 0) return std::nullopt;
            lsd_detail::RefineTotals totals;
            if (repair_) totals.add(repair_->refine_totals());
            for (int slot = 0; slot < repair_pool_.constructed(); ++slot)
                totals.add(repair_pool_[static_cast<size_t>(slot)].repair.refine_totals());
            return totals;
        }
        return std::nullopt;
    }
    // The seconds the last call spent inside the post-processor (SolveClock in
    // decoders/pipelines/detail/ensemble_postprocess_driver.hpp), summed over
    // the pool workers that ran it. Published only when `collect_statistics` was set
    // at construction; off, no clock is read at all and this reads 0.0.
    // It measures the adapter, so the one-member bypass (which repairs on
    // its own maintained pipeline and never touches the pool) reads 0.0 as
    // well. Diagnostic: it never influences an output or a route.
    double postprocess_solve_seconds() const noexcept {
        if (!ensemble_options_.collect_statistics) {
            return 0.0;
        }
        uint64_t nanos = repair_ ? repair_->solve_nanos() : uint64_t{0};
        for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
            nanos += repair_pool_[static_cast<size_t>(slot)]
                         .repair.solve_nanos();
        }
        return static_cast<double>(nanos) * 1e-9;
    }
    int member_count() const noexcept {
        return static_cast<int>(members_.size());
    }
    // The path capacity record (decoders/core/path_capacity.hpp), the configuration's and the last call's,
    // forwarded from the ensemble this pipeline owns; the one-member bypass runs one path on one thread.
    PathCapacity path_capacity() const noexcept {
        return ensemble_ ? ensemble_->path_capacity() : make_path_capacity(1, 1, path_thread_capacity());
    }
    PathCapacity last_path_capacity() const noexcept {
        return ensemble_ ? ensemble_->last_path_capacity() : make_path_capacity(1, 1, 1);
    }
    // The preparation witness, forwarded from the ensemble this pipeline
    // owns and from every worker clone it has built: a pipeline's own
    // one-time work is the repair pool, which its pool-growth counters
    // already publish, and everything else that prepares once lives on the
    // ensemble. The one-member bypass populates direct_pipeline_ and no
    // ensemble at all, so there is nothing to forward and the witness is 0:
    // the same guard every other accessor on this class carries.
    uint64_t preparations_performed() const noexcept {
        uint64_t total = ensemble_ ? ensemble_->preparations_performed() : 0;
        for (const auto& worker : tls_pool_.slots()) {
            if (worker && worker->ensemble_) {
                total += worker->ensemble_->preparations_performed();
            }
        }
        return total;
    }
    int correction_limit() const noexcept {
        return ensemble_options_.correction_limit;
    }
    // The two opt-in policy fields, reported for provenance.
    SerialEnsembleConvergenceCheck convergence_check() const noexcept {
        return ensemble_options_.convergence_check;
    }
    SerialEnsembleFailureAggregate failure_aggregate() const noexcept {
        return ensemble_options_.failure_aggregate;
    }
    // What it runs (serial_ensemble_multi_row_repair).
    SerialEnsembleFailureAggregate resolved_failure_aggregate() const noexcept {
        return ensemble_detail::resolved_failure_aggregate(
            ensemble_options_.failure_aggregate,
            ensemble_detail::serial_ensemble_multi_row_repair(ensemble_options_, members_.size()));
    }
    const char* failure_aggregation_policy() const noexcept {
        return ensemble_detail::failure_aggregation_policy(
            members_.size(), resolved_failure_aggregate());
    }

    // The round-minimum history that runs: the configured value, resolved
    // at construction (serial_ensemble_effective_llr_history).
    LlrHistoryMode llr_history() const noexcept {
        return ensemble_options_.llr_history;
    }
    SerialEnsembleScoreArithmetic score_arithmetic() const noexcept {
        return ensemble_options_.score_arithmetic;
    }
    // Opt-in, default off: a failed shot also repairs every member's own row
    // and keeps the cheapest correction (detail::solve_each_member), so it
    // takes member_count + 1 solves (up to + 3 under a resolved 'both' above
    // two members: its four rows, a repeated row solved once). A
    // one-member decoder accepts it and is unchanged.
    bool repair_each_member() const noexcept { return repair_each_member_; }
    // Who solves the tail; see SerialEnsembleTailSolver. Also a
    // property of this pipeline (the bare ensemble
    // has no tail to solve), so it is answered here. Order-0 OSD has no
    // cluster-parallel solve (`kClusterTail` false): its repair is one dense
    // elimination over the ranked columns, so the keyword is accepted and
    // `Parallel` is declined with that reason, and a
    // configuration can name a tail policy once and hand it to either family.
    SerialEnsembleTailSolver tail_solver() const noexcept {
        return tail_solver_;
    }
    // Why the last call's parallel tail request was not spent, or the empty
    // string when none was made or it was. A team cannot be requested away
    // from the shapes the solver's contract admits, so the request is
    // declined, and this is where the caller is told.
    // Per call, cleared with the invocation count.
    const char* tail_solver_decline_reason() const noexcept {
        return tail_solver_decline_reason_ != nullptr
                   ? tail_solver_decline_reason_
                   : "";
    }
    // The dispatch witnesses; see detail::LsdSolverAdapter. Bytes cannot
    // answer whether a budget was spent, because the parallel solve publishes
    // the serial solve's bytes, so these three are what a route test asserts.
    // Behind `collect_statistics`, like every other counter on this class.
    // Without a cluster tail `granted` and `teams` are zero by construction
    // and are published so both families answer the same questions.
    uint64_t postprocess_parallel_budgets_offered() const noexcept {
        return tail_witness(
            [](const auto& pipeline) { return pipeline.last_cluster_budget_offered(); },
            [](const Adapter& adapter) { return adapter.parallel_budgets_offered(); }, std::plus{});
    }
    uint64_t postprocess_parallel_budgets_granted() const noexcept {
        return tail_witness(
            [](const auto& pipeline) { return pipeline.last_cluster_budget_granted(); },
            [](const Adapter& adapter) { return adapter.parallel_budgets_granted(); }, std::plus{});
    }
    uint64_t postprocess_parallel_teams_opened() const noexcept {
        return tail_witness(
            [](const auto& pipeline) { return pipeline.last_cluster_team_opened(); },
            [](const Adapter& adapter) { return adapter.parallel_teams_opened(); }, std::plus{});
    }
    // Largest actual OpenMP width admitted by any cluster team in the most
    // recent call. Unlike the resolved/requested budget this is read from
    // inside the region, so a runtime-contracted team cannot be reported as
    // parallel speed evidence. Zero means that no cluster team opened.
    int postprocess_parallel_actual_workers_max() const noexcept {
        return tail_witness(
            [](const auto& pipeline) { return pipeline.last_cluster_actual_workers(); },
            [](const Adapter& adapter) { return adapter.parallel_actual_workers_max(); },
            [](int a, int b) { return std::max(a, b); });
    }
    // Output-neutral, so the pipeline forwards it purely for provenance.
    bool collect_statistics() const noexcept {
        return ensemble_options_.collect_statistics;
    }
    bool require_schedule_diversity() const noexcept {
        return ensemble_options_.require_schedule_diversity;
    }
    // -----------------------------------------------------------------------
    // Option read-back; see SerialScheduleEnsemble for the contract. Each
    // accessor reports the value one constructor keyword was given and does
    // nothing else. The repair solver's own controls are read back by the
    // family's public class.
    // -----------------------------------------------------------------------
    int max_iterations() const noexcept {
        return ensemble_options_.bp.max_iterations;
    }
    T min_sum_offset() const noexcept {
        return ensemble_options_.bp.min_sum_offset;
    }
    T min_sum_normalization() const noexcept {
        return ensemble_options_.bp.min_sum_normalization;
    }
    T min_sum_clamp() const noexcept {
        return ensemble_options_.bp.min_sum_clamp;
    }
    SerialEnsembleSimdMode simd_mode() const noexcept {
        return ensemble_options_.simd_mode;
    }
    SerialEnsembleExecutionPolicy execution_policy() const noexcept {
        return ensemble_options_.execution_policy;
    }
    SerialEnsembleNodeLaneMode node_lane_mode() const noexcept {
        return ensemble_options_.node_lane_mode;
    }
    SerialEnsembleVerticalWaveMode vertical_wave_mode() const noexcept {
        return ensemble_options_.vertical_wave_mode;
    }
    SerialEnsembleChunkByteBudget chunk_byte_budget() const noexcept {
        return ensemble_options_.chunk_byte_budget;
    }
    // The message store's precision and Q-format; see
    // SerialEnsembleMessagePrecision. `message_frac_bits` is validated and
    // kept at every precision, whether or not the format is on.
    SerialEnsembleMessagePrecision message_precision() const noexcept {
        return ensemble_options_.message_precision;
    }
    int message_frac_bits() const noexcept {
        return ensemble_options_.message_frac_bits;
    }
    bool sticky_posterior() const noexcept {
        return ensemble_options_.sticky_posterior;
    }
    bool arrival_cutoff() const noexcept {
        return ensemble_options_.arrival_cutoff;
    }
    // The int8 store's test surface, forwarded; see the ensemble's own.
    const std::vector<std::int8_t>& int8_member_posteriors() const noexcept {
        static const std::vector<std::int8_t> kNone;
        return ensemble_ ? ensemble_->int8_member_posteriors() : kNone;
    }
    const std::vector<int>& int8_member_iterations() const noexcept {
        static const std::vector<int> kNone;
        return ensemble_ ? ensemble_->int8_member_iterations() : kNone;
    }
    int int8_frac_bits() const noexcept {
        return ensemble_ ? ensemble_->int8_frac_bits() : 0;
    }
    const quantization::QuantizationReport* quantization_report() const noexcept {
        return ensemble_ ? ensemble_->quantization_report() : nullptr;
    }
    const typename SerialScheduleEnsemble<T>::Int8PosteriorBlock&
    int8_batch_member_posteriors() const noexcept {
        static const typename SerialScheduleEnsemble<T>::Int8PosteriorBlock kNone;
        return ensemble_ ? ensemble_->int8_batch_member_posteriors() : kNone;
    }
    int int8_cross_shot_width() const noexcept {
        return ensemble_ ? ensemble_->int8_cross_shot_width() : 1;
    }
    uint64_t int8_member_rows_vectorized() const noexcept {
        return ensemble_ ? ensemble_->int8_member_rows_vectorized() : 0;
    }
    // Provenance, not a generator input; an explicit member cohort reports 0.
    uint64_t seed() const noexcept {
        return ensemble_options_.member_seed;
    }
    // Which family drew the member set, and under which colouring. See
    // SerialEnsembleOptions::member_family: provenance, not a generator
    // input, and an explicitly supplied cohort reports the defaults because
    // `members` is that cohort's source.
    SerialEnsembleMemberFamily member_family() const noexcept {
        return ensemble_options_.member_family;
    }
    SerialEnsembleColouring layered_colouring() const noexcept {
        return ensemble_options_.layered_colouring.strategy;
    }
    // The configured repair-pool byte budget, as
    // given: 0 is the scaled default.
    size_t repair_pool_budget_bytes() const noexcept {
        return repair_options_.repair_pool_budget_bytes;
    }
    // The sentence the last call's repair-pool admission declined by when its
    // retained-memory budget priced fewer clones than a stage asked for;
    // empty when it did not. `repair_pool_budget_bytes` moves it.
    const char* postprocess_budget_decline_reason() const noexcept {
        // The one-member bypass owns no repair pool of its own: the clones a
        // batch on that route is priced for are the maintained pipeline's, so
        // that pipeline's admission is the one that declined and its sentence
        // is the one to publish (forwarded here just as the tail reason
        // above is, and for the same reason).
        if (direct_pipeline_) {
            return direct_pipeline_->batch_worker_budget_decline_reason();
        }
        return postprocess_budget_decline_reason_;
    }
    // The narrowing record of the last call (runtime::TeamNarrowing): the
    // last repair stage of the call whose byte budget admitted fewer workers
    // than it asked for (zero slots: the owner repairs alone), empty when
    // none did; the one-member bypass forwards its pipeline's, as above.
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        if (direct_pipeline_) {
            return direct_pipeline_->last_batch_team_narrowing();
        }
        return last_batch_team_narrowing_;
    }
    const std::vector<SerialEnsembleMember>& members() const noexcept {
        return members_;
    }
    const std::vector<SerialScheduleFingerprint>& fingerprints() const noexcept {
        static const std::vector<SerialScheduleFingerprint> empty;
        return ensemble_ ? ensemble_->fingerprints() : empty;
    }
    // Throws when a converged member index is 64 or more; the two-word form
    // below covers every admitted member count.
    uint64_t last_converged_member_mask() const {
        if (ensemble_) {
            return ensemble_->last_converged_member_mask();
        }
        return last_bp_converged_ ? uint64_t{1} : uint64_t{0};
    }
    std::array<uint64_t, 2> last_converged_member_mask_words() const noexcept {
        return ensemble_ ? ensemble_->last_converged_member_mask_words()
                         : std::array<uint64_t, 2>{
                               last_bp_converged_ ? uint64_t{1} : uint64_t{0},
                               uint64_t{0}};
    }
    int effective_distinct_schedules() const noexcept;
    int distinct_member_orders() const noexcept;
    // Members equal to an earlier member; 0 on the one-member bypass.
    int explicit_duplicate_count() const noexcept;
    const SerialEnsembleCounters& ensemble_counters() const noexcept;
    // Prepared within-shot route readback of stage one (see
    // SerialScheduleEnsemble::prepared_within_shot_route). The one-member
    // route owns no ensemble and answers through
    // ensemble_detail::maintained_bypass_route, the helper the bare
    // ensemble's bypass calls: a one-shot batch names the maintained
    // pipeline's native flat-batch object (the ordinary result entry's
    // witness), and a single-shot decode, a batch outside the native subset or
    // a batch below the BP stage's per-shot crossover (runtime/call_shape.hpp)
    // names the BP stage's configured single-shot kernel. The ensemble's node
    // lane and vertical wave are not asked.
    typename SerialScheduleEnsemble<T>::PreparedWithinShotRoute
    prepared_within_shot_route(std::size_t shots, bool batch_entry,
                               int num_threads = 0) {
        if (ensemble_) {
            return ensemble_->prepared_within_shot_route(shots, batch_entry,
                                                         num_threads);
        }
        return ensemble_detail::maintained_bypass_route<
            typename SerialScheduleEnsemble<T>::PreparedWithinShotRoute>(
            direct_pipeline_.get(), members_, ensemble_options_.simd_mode,
            shots, batch_entry);
    }
    int bit_count() const noexcept { return pcm_->bit_count; }
    int check_count() const noexcept { return pcm_->check_count; }

private:
    struct CloneTag {};

    // Reached only through the family's public constructor, which carries
    // the defaults and owns the keyword set.
    EnsemblePipelineCore(const PCM& pcm,
                         const std::vector<T>& channel_probs,
                         std::vector<SerialEnsembleMember> members,
                         SerialEnsembleOptions<T> ensemble_options,
                         Options repair_options,
                         SerialEnsembleTailSolver tail_solver,
                         bool repair_each_member = false);
    // The one construction body. `prepared` is null, or the stage-one ensemble
    // of the same graph, members and options on another channel.
    EnsemblePipelineCore(detail::PcmGraphPtr graph,
                         const std::vector<T>& channel_probs,
                         std::vector<SerialEnsembleMember> members,
                         SerialEnsembleOptions<T> ensemble_options,
                         Options repair_options,
                         SerialEnsembleTailSolver tail_solver,
                         bool repair_each_member,
                         const SerialScheduleEnsemble<T>* prepared);
    // `src` on another channel, without its float member decoders and its
    // repair solver. For update_channel_probs().
    EnsemblePipelineCore(const EnsemblePipelineCore& src,
                         const std::vector<T>& channel_probs);
    template <typename Source, typename Commit>
    void load_llrs(std::span<const Source> llrs, Commit commit) {
        if (direct_pipeline_) {
            direct_pipeline_->update_llrs(llrs);
            return;
        }
        static const T bound = bsc_prob_to_llr<T>(T(0)), least = bsc_prob_to_llr<T>(T(0.5));
        ensemble_->load_llrs(llrs, bound, least, commit);
        if (refinement_witnesses(*repair_) != 0) {
            const auto weights = std::make_shared<const std::vector<std::int64_t>>(
                channel_detail::fixed_prior_weights_from_llrs<T>(ensemble_->channel_llrs_));
            set_refinement_weights(*repair_, weights);
            for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
                set_refinement_weights(repair_pool_[static_cast<size_t>(slot)].repair, weights);
            }
        }
    }
    static int refinement_witnesses(const Adapter& repair);
    // The prior weights that the solver's refinement reads; null without one.
    using RefinementWeights = std::shared_ptr<const std::vector<std::int64_t>>;
    static RefinementWeights refinement_weights(const Adapter& repair,
                                                const std::vector<T>& channel_probs);
    static void set_refinement_weights(Adapter& repair, RefinementWeights weights);
    // Stage-one clone. It owns an ensemble clone and no solver: the repair
    // pool is separate and lives on the parent.
    EnsemblePipelineCore(const EnsemblePipelineCore& src, CloneTag);
    const Owner& owner() const noexcept {
        return static_cast<const Owner&>(*this);
    }
    // The single-shot one-member route. It allows an unresolved shot (it
    // publishes the row and the satisfaction flag).
    const std::vector<uint8_t>& run_direct_prevalidated(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state,
        bool want_logical);
    const std::vector<uint8_t>& run_physical_prevalidated(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state);
#ifndef NDEBUG
    void verify_correction(detail::SyndromeView syndrome,
                           detail::SyndromeView correction) const;
#endif
    // Returns whether the row has at least one set check; see
    // syndrome_detail::validate.
    bool validate_syndrome(detail::SyndromeView syndrome) const;
    // One validation for both routes, in the walk that also classifies. The
    // ensemble route leaves the answer on the ensemble, where its policy, its
    // cross-shot compaction, its backends and its finaliser read it. The
    // maintained one-member bypass owns no ensemble, so this facade retains
    // the same answer and forwards it to the maintained flat engine.
    // A block the calling window has already validated and classified (its
    // marker, installed for one synchronous call) is not walked again: the
    // ensemble receives the window's classification through its own marker,
    // and the one-member bypass takes a copy of the flags.
    template <typename Rows>
    void validate_and_classify_batch(const Rows& syndromes) {
        if constexpr (std::is_same_v<Rows, detail::SyndromeRowsView>) {
            if (const auto* parent = prevalidated_batch_.classification(syndromes)) {
                if (ensemble_) {
                    FlatBatchAccess::with_classified(*ensemble_, syndromes, *parent, [&] {
                        ensemble_->validate_and_classify_batch(syndromes);
                    });
                } else {
                    direct_shot_class_ = *parent;
                }
                return;
            }
            // A block borrowed as binary (FlatBatchAccess::with_binary_rows)
            // is walked once, for its classification only.
            if (prevalidated_batch_.binary(syndromes)) {
                if (ensemble_) {
                    FlatBatchAccess::with_binary_rows(*ensemble_, syndromes, true, [&] {
                        ensemble_->validate_and_classify_batch(syndromes);
                    });
                } else {
                    syndrome_detail::validate_batch_on_team(
                        syndromes, pcm_->check_count, &direct_shot_class_, true,
                        syndrome_detail::walk_team());
                }
                return;
            }
        }
        if (ensemble_) {
            ensemble_->validate_and_classify_batch(syndromes);
        } else if constexpr (std::is_same_v<Rows, detail::SyndromeRowsView>) {
            syndrome_detail::validate_batch_on_team(
                syndromes, pcm_->check_count, &direct_shot_class_, false,
                syndrome_detail::walk_team());
        } else {
            syndrome_detail::validate_batch(
                syndromes, pcm_->check_count, &direct_shot_class_);
        }
    }
    int resolve_thread_count(int requested) const;
    // The entry transition for priced cross-shot storage, forwarded to the
    // ensemble this pipeline owns; see
    // SerialScheduleEnsemble::release_priced_simd_scratch(). Every public
    // entry here calls it after validating its input and before growing
    // anything, because a pipeline call is an entry path to that scratch too.
    // A maintained-decoder bypass owns no ensemble and no cross-shot scratch.
    void release_priced_simd_scratch() noexcept {
        if (ensemble_) {
            ensemble_->release_priced_simd_scratch();
        }
    }
    void release_priced_simd_scratch(size_t shots, int threads) noexcept {
        if (ensemble_) {
            ensemble_->release_priced_simd_scratch(shots, threads);
        }
    }
    // Drop every cached worker clone and its scratch. The three
    // observable-configuration setters (set_logical_observables,
    // clear_logical_observables, set_logical_only) each must do this, because
    // a retained clone still carries the old observable configuration and
    // would answer the next batch with it.
    void invalidate_worker_caches();
    // An explicit physical call on a logical-only owner: a repair that retired
    // its byte row (the OSD adapter) restores it, and the pool re-clones from
    // the restored solver.
    void prepare_physical_repair() {
        if constexpr (requires(Adapter& adapter) { adapter.restore_byte_row(); }) {
            if (repair_ && repair_->restore_byte_row()) repair_pool_.clear();
        }
    }
    // Both size their pool under the pool rule
    // (decoders/core/detail/pool_rule.hpp) and return the count they
    // activated, which is at most the frozen cap. Callers must use the
    // returned value as their worker count: the pool is what the parallel
    // region indexes.
    int prepare_tls(int thread_count);
    int prepare_repair_workers(int worker_count, bool owner_works = false);
    // The activation prefix of the stage-one pool. Slots beyond it are
    // retained but inert: they contribute no counter and answer no shot.
    std::span<std::unique_ptr<Owner>> active_workers() noexcept {
        return tls_pool_.active_slots();
    }
    std::span<const std::unique_ptr<Owner>> active_workers()
        const noexcept {
        return tls_pool_.active_slots();
    }
    // A member-team shot can spend the joined workers on independent
    // repairs. The batch entry keeps its own flags and satisfaction rule.
    bool can_share_rows() const noexcept;
    template <typename Mark>
    bool repair_one(detail::SyndromeView syndrome, bool logical, std::span<uint8_t> result,
                    int budget, Mark&& mark);
    void record_satisfaction(size_t shot, bool satisfied);
    bool multiple_rows() const noexcept {
        return ensemble_detail::has_further_failure_rows(
            members_.size(), resolved_failure_aggregate());
    }
    bool repair_scratch() const noexcept {
        return multiple_rows() || repair_each_member_;
    }
    // A failed shot's staged row: the aggregate, a resolved 'both''s further
    // rows, then under repair_each_member each member's row. The compact staging
    // is [failure][row], so it holds member_count x bits more per failure and
    // stays within the call's flush bound, never [batch][member][bit].
    size_t staged_row_width() const noexcept {
        return ensemble_->handoff_width() +
               (repair_each_member_ ? members_.size() * static_cast<size_t>(pcm_->bit_count) : 0);
    }
    // A staged repair uses a physical scratch row on a logical route
    // with several candidates. Each active worker owns its row.
    struct PostprocessWorker {
        Adapter* repair;
        std::vector<uint8_t>* hard;
        std::vector<uint8_t>* best;
    };
    using RepairWorkerSlot = detail::EnsembleRepairWorkerSlot<Adapter, T>;
    // One repair pool per family. Every multi-member batch route (scalar,
    // cross-shot SIMD and path-parallel) repairs through this, so there is
    // exactly one place solver clones are constructed and exactly one number
    // to report. With no slot admitted the configured owner repairs serially.
    struct RepairPool {
        EnsemblePipelineCore* owner;
        int prepare(int worker_count) const {
            return std::max(1, owner->prepare_repair_workers(worker_count));
        }
        PostprocessWorker worker(int thread) const {
            if (owner->repair_pool_.active() == 0) {
                return PostprocessWorker{
                    owner->repair_.get(),
                    owner->repair_scratch()
                        ? &owner->repair_hard_scratch_ : nullptr,
                    &owner->repair_best_scratch_};
            }
            const auto slot = static_cast<size_t>(thread);
            auto& worker = owner->repair_pool_[slot];
            return PostprocessWorker{
                &worker.repair,
                owner->repair_scratch()
                    ? &worker.hard : nullptr,
                &worker.best};
        }
    };
    // The single stage-two body every multi-member batch route uses. Reads a
    // compact [failure][bit] aggregate and its failure-shot list (owned either
    // by this pipeline or, on the cross-shot route, by the ensemble), performs
    // the distinct repairs for each failure into the original shot row and adds
    // them to repair_invocations_, which the route zeroes once per call (a
    // scalar call runs one stage per bound of staged failures). It resolves a
    // shot budget and publishes a shape decline; only a cluster tail can grant
    // the budget.
    //
    // `out_used_repair` is optional and is written from the attempt mark: the
    // element for a failure's shot is set in the same statement group that
    // marks the invocation counter, after the worker pool has been prepared
    // and immediately before that failure's solve. The PathParallelLatency
    // route passes it, because its one flag would otherwise be published
    // before the pool is built and would read 1 against an invocation count of
    // 0 if a clone allocation raised. Routes that publish the flag from stage
    // one pass nullptr.
    void run_postprocess_stage(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        const std::vector<size_t>& failure_shots,
        std::span<const T> aggregate_llrs,
        int thread_count,
        bool want_logical,
        std::vector<uint8_t>* out_used_repair = nullptr,
        int solve_thread_budget = 1);
    void reset_last_state();
    // The private flat batch entry point; see
    // decoders/core/detail/flat_rows.hpp. Reached only through
    // detail::FlatBatchAccess, so the two shipped nested signatures gain no
    // flat overload. `out` must already address `syndromes.shots` rows of the
    // route's width; the engine writes every byte, and zeroes the block if
    // the call raises.
    void batch_decode_flat(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        bool want_logical,
        const PackedSyndromeRows* packed_syndromes = nullptr,
        detail::BatchSatisfaction satisfaction = {});
    // The body of the two nested public batch entries, which forward to it;
    // `kLogical` selects logical or physical output rows.
    template <bool kLogical>
    void batch_decode_nested(
        const std::vector<std::vector<uint8_t>>& syndromes,
        std::vector<std::vector<uint8_t>>& out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        const PackedSyndromeRows* packed_syndromes);
    // The routed engines. Input is validated, output is sized, and neither is
    // ever a nested container.
    void batch_decode_direct(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        bool want_logical);
    // `kLogical` selects logical or physical output rows.
    template <bool kLogical>
    void batch_decode_multi(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        const PackedSyndromeRows* packed_syndromes);
    // span_target_tiles is forwarded unchanged to
    // SerialScheduleEnsemble::batch_decode_horizontal_simd(): the shipped
    // target under Force, and otherwise the rung the pipeline's own Auto
    // decision adopted. floor_policy is forwarded the same way and
    // for the same reason; the pipeline makes the sole Auto-adoption
    // decision here, so it is the caller that knows whether the chunk about
    // to be executed is the one Force asked for or the one Auto priced. The
    // parameter has no default: the stage-one body above is the only
    // caller, and a default would let a second caller silently pick
    // the wrong partition.
    void batch_decode_multi_simd(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        size_t span_target_tiles,
        ensemble_simd::HorizontalChunkFloorPolicy floor_policy,
        const PackedSyndromeRows* packed_syndromes,
        bool want_logical);
    // The same shape for the int8 member store's own engine: the
    // member-major whole-batch driver in place of stage one, then the
    // failure pair it leaves and the repair stage that consumes it.
    void batch_decode_multi_int8(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_bp_converged,
        std::vector<int>* out_selected_members,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        bool want_logical);
    // The repair stage both routes above end with, on the compact failure
    // pair the ensemble left.
    // `stage_team_cap` above one caps the stage's shot team at the width of
    // the OpenMP team that ran before it (the cross-shot stream team); zero
    // or one leaves the resolved request.
    void repair_compact_failures(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<uint8_t>* out_used_repair,
        int num_threads,
        bool want_logical,
        int stage_team_cap = 0);

    // Borrowed only during the validating flat call and cleared on every
    // return or exception. Worker stages read it; the owner is single-use.
    detail::BatchSatisfaction batch_satisfaction_;

    detail::PcmGraphPtr graph_storage_;
    const PCM* pcm_;
    std::vector<SerialEnsembleMember> members_;
    SerialEnsembleOptions<T> ensemble_options_;
    Options repair_options_;

    // Exactly one execution shape is populated.
    std::unique_ptr<Direct> direct_pipeline_;
    std::unique_ptr<SerialScheduleEnsemble<T>> ensemble_;
    // Present on the parent only; stage-one clones carry no solver.
    std::unique_ptr<Adapter> repair_;
    // Call-scoped classification owned by the one-member facade. There is no
    // ensemble object on that route, and the maintained flat pipeline consumes
    // this result of the facade's sole validation walk without rescanning.
    syndrome_detail::ZeroSyndromeClassification direct_shot_class_;
    // A calling window's validated block for one synchronous call
    // (FlatBatchAccess::with_classified); copies never inherit it.
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;

    PCM logical_pcm_;
    bool logical_enabled_ = false;
    bool logical_only_ = false;
    std::vector<uint8_t> output_;
    std::vector<uint8_t> logical_output_;
    // repair_each_member (opt-in) and the owner's cheapest-member scratch; a
    // pooled worker holds its own (EnsembleRepairWorkerSlot::best).
    bool repair_each_member_ = false;
    std::vector<uint8_t> repair_best_scratch_;
    // Who solves the tail, and what the last call's request came to.
    // The reason is a pointer to a static sentence: it is
    // set on the way into a stage and read after it, so it cannot outlive
    // what it describes.
    SerialEnsembleTailSolver tail_solver_ = SerialEnsembleTailSolver::Auto;
    const char* tail_solver_decline_reason_ = nullptr;
    std::vector<uint8_t> repair_hard_scratch_;

    bool last_converged_ = false;
    bool last_bp_converged_ = false;
    bool last_used_repair_ = false;
    int last_iterations_ = 0;
    int last_selected_member_ = -1;
    SerialEnsembleAxis last_selected_axis_ =
        SerialEnsembleAxis::HorizontalChecks;
    int last_candidate_count_ = 0;
    // A per-call counter, single shot or batch, maintained unconditionally on
    // every route; the family's `*_invocations()` reads it.
    uint64_t repair_invocations_ = 0;
    // Per-call, cleared wherever `repair_invocations_` is: the accumulators
    // live on the adapters, one per worker, so this walks them. With
    // statistics off no adapter's clock runs (the flag is fixed at
    // construction), every accumulator stays zero, and the walk is skipped.
    void reset_repair_witnesses() noexcept {
        repair_invocations_ = 0;
        repair_peak_active_ = 0;
        postprocess_budget_decline_reason_ = "";
        last_batch_team_narrowing_ = {};
        reset_solve_clock();
        reset_parallel_witness();
    }
    void reset_solve_clock() noexcept {
        if (!ensemble_options_.collect_statistics) {
            return;
        }
        if (repair_) {
            repair_->reset_solve_nanos();
            if constexpr (kRefines) repair_->reset_refine_totals();
        }
        for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
            repair_pool_[static_cast<size_t>(slot)]
                .repair.reset_solve_nanos();
            if constexpr (kRefines) repair_pool_[static_cast<size_t>(slot)].repair.reset_refine_totals();
        }
    }
    // The tail-solver witnesses live on the same adapters, one per worker, so
    // they are cleared and read the same way the solve clock is.
    void reset_parallel_witness() noexcept {
        tail_solver_decline_reason_ = nullptr;
        if constexpr (Family::kClusterTail) {
            if (direct_pipeline_) {
                direct_pipeline_->reset_cluster_witness_for_ensemble();
            }
        }
        if (repair_) {
            repair_->reset_parallel_witness();
        }
        for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
            repair_pool_[static_cast<size_t>(slot)]
                .repair.reset_parallel_witness();
        }
    }
    // One witness of the last call: under a cluster tail the one-member bypass's
    // own pipeline answers it, otherwise the repairs of the owner and its pool,
    // joined by `fold`.
    template <typename OfDirect, typename OfRepair, typename Fold>
    auto tail_witness([[maybe_unused]] OfDirect of_direct, OfRepair of_repair,
                      Fold fold) const noexcept {
        using Count = std::invoke_result_t<OfRepair, const Adapter&>;
        if (!ensemble_options_.collect_statistics) {
            return Count{0};
        }
        if constexpr (Family::kClusterTail) {
            if (direct_pipeline_) {
                return static_cast<Count>(of_direct(*direct_pipeline_));
            }
        }
        Count value = repair_ ? of_repair(*repair_) : Count{0};
        for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
            value = fold(value, of_repair(repair_pool_[static_cast<size_t>(slot)].repair));
        }
        return value;
    }
    // The width one solve may spend inside itself, decided once, here, for
    // every route of this pipeline. See ensemble_pipeline_core.tpp.
    int tail_solve_budget(int requested_threads) const;
    // Complete a requested tail team's record of the call after the solver has
    // published its offered/granted counters. `nested_context` names a real
    // enclosing OpenMP/stage team; otherwise a zero grant means the process
    // could admit only one worker. Safe on the exception path.
    void publish_tail_solver_decline(bool nested_context) noexcept;
    // The maintained one-member bypass performs no ensemble work, but
    // retains the same per-call Auto fallback explanation as the bare
    // ensemble surface.
    SerialEnsembleCounters direct_counters_;

    // Stage-one clones, BP only. They carry no solver and no repair scratch:
    // the repair pool below is the only place a solver clone lives.
    runtime::WorkerPool<Owner, detail::PoolRule> tls_pool_;
    std::vector<size_t> failure_shots_;
    std::vector<uint8_t> batch_failed_;
    // One byte per compacted failure records whether its solve was actually
    // entered. Reused across calls so exception-path counter publication does
    // not add per-call allocation churn.
    std::vector<uint8_t> batch_repair_invoked_;
    // Per-call staging for scalar BP failures: the compact [failure][bit]
    // aggregate, never [shot][bit], released with the call (the stage-one
    // chunk block is run_stage_one_chunks's own).
    std::vector<T> batch_aggregate_llrs_;
    // The one expensive repair pool. Its frozen machine cap and live call
    // target come from the native topology service; its admitted prefix is
    // also limited by a retained-byte budget priced against the conservative
    // complete post-solve ceiling of one slot. That budget defaults to what
    // the requested width would price (floor 256 MiB, ceiling
    // `runtime::kScaledExpensiveWorkerPoolBudgetCeilingBytes`) and is the
    // caller's own figure when `repair_pool_budget_bytes` is set. One complete
    // slot contains the solver and all its optional scratch and is
    // published atomically.
    runtime::WorkerPool<RepairWorkerSlot, detail::PoolRule> repair_pool_;
    // Written by every prepare_repair_workers, over the stages of one call; a
    // static string or the empty string, so a copy owns nothing.
    const char* postprocess_budget_decline_reason_ = "";
    runtime::TeamNarrowing last_batch_team_narrowing_{};
    int repair_peak_active_ = 0;
};

}  // namespace detail
}  // namespace ldpc

#include "ensemble_pipeline_core.tpp"

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_HPP
