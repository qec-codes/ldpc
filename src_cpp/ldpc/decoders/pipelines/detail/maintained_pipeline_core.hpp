// detail/maintained_pipeline_core.hpp
//
// MaintainedPipelineCore<Family>, the one body of BpLsdDecoder and
// BpOsdDecoder: BP first, and exactly one order-0 repair for a shot that BP
// does not solve. It owns the staging, the worker clones, the logical output,
// the channel updates and the counters. No BP, LSD or OSD algorithm is here.
// Internal; the two public headers include it.
//
// A Family names what the two decoders do not share: the public class
// (`Owner`), the solver and its options, the ensemble pipeline that uses this
// one for a single member, the error messages, and three facts: `kClusterTail`
// (one solve can use a team), `kDealsShotsDynamically` (how the scalar batch
// deals shots) and `kObservableWidthReason`. There are exactly two families. A
// new difference becomes a member of the family, never a second copy of a
// route.
//
// - A worker clone copies the parent's BP and solver and owns its buffers, so
//   the path of a shot neither allocates nor locks.
// - Flat min-sum batches that qualify run BP over many shots at once
//   (maintained_repair_batch_driver.hpp), on the same pool.
// - With llr_history = RoundMinimum (the default is Final) a failed shot hands
//   over the minimum of its posteriors over all completed rounds
//   (decoders/core/llr_history.hpp). bp_.decoding_llrs stays the last
//   posterior, and a solved shot never reads the history. If a route kept no
//   history for a failed shot, the scalar BP stage decodes the shot again
//   first.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_HPP
#define LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_HPP

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "../../../core/pcm.hpp"
#include "../../bp/cpu/bp_decoder.hpp"
#include "../../bp/shared/bp_options.hpp"
#include "../../core/batch_types.hpp"
#include "../../core/detail/batch_shot_failure.hpp"
#include "../../core/detail/smt_worker_rule.hpp"
#include "../../core/detail/flat_batch_boundary.hpp"
#include "../../core/detail/flat_rows.hpp"
#include "../../core/detail/pool_rule.hpp"
#include "../../core/detail/scope_exit.hpp"
#include "../../lsd/lsd_options.hpp"
#include "maintained_repair_batch_driver.hpp"
#include "../../../runtime/worker_pool.hpp"

namespace ldpc {

#ifdef LDPC_PCM_GRAPH_TESTING
struct PcmGraphOwnershipTestAccess;
#endif
#ifdef LDPC_REPAIR_HANDOFF_TESTING
struct RepairHandoffTestAccess;
#endif

namespace detail {

struct WindowMatrixAccess;
template <class Family>
class EnsemblePipelineCore;

template <class Family>
class MaintainedPipelineCore {
    using T = typename Family::Scalar;
    using Owner = typename Family::Owner;
    using Solver = typename Family::Solver;
    using Options = typename Family::Options;
    // The public class reads its family's state; the one-member ensemble
    // bypass, the batch driver and the three seams reach the private
    // prevalidated, counted and flat entries and the graph.
    friend Owner;
    friend class EnsemblePipelineCore<typename Family::Ensemble>;
    friend struct MaintainedRepairBatchDriver<T>;
    friend struct WindowMatrixAccess;
    friend struct FlatBatchAccess;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct ldpc::PcmGraphOwnershipTestAccess;
#endif
#ifdef LDPC_REPAIR_HANDOFF_TESTING
    // tests/cpp/repair_handoff_sanitize.cpp hands a hostile row to the
    // private repair entry (a friend declaration emits no code).
    friend struct ldpc::RepairHandoffTestAccess;
#endif

public:
    // The message type this pipeline's BP stage was instantiated at,
    // published for the same reason the bare decoder publishes it: a
    // caller holding only the decoder can price a
    // within-shot route at its own width.
    using message_type = T;

    struct CloneTag {};

    const std::vector<uint8_t>& decode(
        const std::vector<uint8_t>& syndrome);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    void set_logical_observables(const PCM& logical_pcm, bool enable_logical_only = true);
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return bp_.has_logical_observables(); }
    int logical_observable_count() const noexcept { return bp_.logical_observable_count(); }
    bool get_logical_only() const noexcept { return logical_only_; }
    void set_logical_only(bool enabled);

    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out_decodings,
                      std::vector<int>* out_iters = nullptr,
                      int num_threads = 0);
    void batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                              std::vector<std::vector<uint8_t>>& out_logicals,
                              std::vector<int>* out_iters = nullptr,
                              int num_threads = 0);

    bool last_converged() const noexcept { return last_converged_; }
    bool last_converged_bp() const noexcept { return last_bp_converged_; }
    // Number of rows in the most recent public batch whose BP stage failed
    // and therefore invoked the repair solve. An
    // unconditional production-route witness, so
    // production benchmarks can prove that a tail cell did real repair work.
    uint64_t last_batch_bp_failed_shots() const noexcept {
        return last_batch_bp_failed_shots_;
    }
    int last_iters() const noexcept { return bp_.last_iters(); }
    bool flooding_edge_simd_active() const noexcept {
        return bp_.flooding_edge_simd_active();
    }
    int flooding_edge_simd_width() const noexcept {
        return bp_.flooding_edge_simd_width();
    }
    runtime::CpuSimdBackend flooding_edge_simd_backend() const noexcept {
        return bp_.flooding_edge_simd_backend();
    }
    bool serial_horizontal_edge_simd_active() const noexcept {
        return bp_.serial_horizontal_edge_simd_active();
    }
    int serial_horizontal_edge_simd_width() const noexcept {
        return bp_.serial_horizontal_edge_simd_width();
    }
    // The horizontal node-lane device, forwarded on the same terms: a route
    // fact of the BP stage this pipeline owns.
    bool serial_horizontal_wave_active() const noexcept {
        return bp_.serial_horizontal_wave_active();
    }
    int serial_horizontal_wave_width() const noexcept {
        return bp_.serial_horizontal_wave_width();
    }
    const bp_simd::HorizontalWaveDecision&
    serial_horizontal_wave_decision() const noexcept {
        return bp_.serial_horizontal_wave_decision();
    }
    // The prepared batch route for route readback: the BP stage's native
    // admission, and the kernel plan of a flat batch of `shots` shots called
    // with `num_threads`.
    bool prepared_native_batch() const noexcept {
        return bp_.prepared_native_batch();
    }
    const runtime::RouteKernelPlan& prepared_batch_plan(std::size_t shots, int num_threads) const {
        const int target = tls_pool_.target(shots, resolve_thread_count(num_threads));
        // The repair budget can narrow the team.
        const int threads = std::max(1, std::min(target, tls_pool_.resolved_budget_slot_cap(
                                                             repair_pool_budget_bytes(), worker_retained_byte_ceiling())));
        return maintained_batch_plan(bp_detail::native_batch_workers(
            shots, MaintainedRepairBatchDriver<T>::claim_block(owner(), shots, target, logical_only_), threads));
    }
    std::size_t prepared_flat_batch_vector_bytes(std::size_t shots) const {
        return bp_.prepared_flat_batch_vector_bytes(shots);
    }
    // Whether a native flat batch, or a claim of one, with `shots` engine
    // shots decodes shot by shot on the BP stage's single-shot route
    // (runtime/call_shape.hpp): the rule the counted flat entry and the
    // batch driver's claims apply, and the route readback names.
    bool prepared_per_shot_route(std::size_t shots) const noexcept {
        return bp_.prepared_per_shot_route(shots);
    }
    // Whether this pipeline's flat batch of `shots` engine shots called with
    // `num_threads` runs every claim on that route (its own claim cut).
    bool prepared_batch_per_shot_route(std::size_t shots, int num_threads,
                                       bool logical) const {
        return bp_.prepared_native_batch() && bp_.max_iterations > 0 &&
               MaintainedRepairBatchDriver<T>::every_claim_per_shot(
                   owner(), shots, num_threads, logical);
    }
    BpSchedule get_schedule() const { return bp_.get_schedule(); }
    BpCheckUpdate get_check_update() const noexcept {
        return bp_options_.check_update;
    }
    // The repair solver's configured options, as constructed.
    const Options& repair_options() const noexcept { return repair_.options(); }

    // The decoder's own ISA cap (`backend=`), forwarded to the BP stage that
    // owns every route it can cap. Retained worker clones are released so the
    // next batch clones the cap.
    void set_backend_request(const char* request) {
        bp_.set_backend_request(request);
        tls_pool_.clear();
    }
    const char* backend_request_name() const noexcept {
        return bp_.backend_request_name();
    }
    // The channel updates. Probabilities take the BP stage's own two-domain
    // calculation (update_channels), exactly what the constructor runs; LLRs
    // replace the priors exactly as given, so a prior may be exactly neutral
    // (0) or above one half (negative). The repair solver holds no channel of
    // its own; with lsd_refine on it holds the refinement's prior weights,
    // which each update replaces (from the probabilities, or from the LLRs as
    // given). A refused update changes nothing. Retained worker clones are
    // released, as the observable setters release them, so the next batch
    // clones the new channel, and the published posterior is withdrawn.
    // The refinement's weights are built from the argument before BP takes it
    // (the argument may alias channel_llrs(), which BP overwrites) and handed
    // over after, so a refused or failed update changes neither.
    void update_channel_probs(const std::vector<T>& probs) {
        auto weights = refine_weights(probs, false);
        bp_.update_channels(probs);
        install_refine(std::move(weights));
        tls_pool_.clear();
        posterior_published_ = false;
    }
    // The values are not checked; see BpDecoder::update_llrs().
    void update_llrs(std::span<const float> llrs) { load_llrs(llrs); }
    void update_llrs(std::span<const double> llrs) { load_llrs(llrs); }
    const std::vector<T>& channel_llrs() const noexcept {
        return bp_.get_channel_llrs();
    }
    int bit_count() const noexcept { return pcm_->bit_count; }
    int check_count() const noexcept { return pcm_->check_count; }
    // The authoritative retrievable order is always the inner BP's
    // stored vector.
    const std::vector<int>& bit_order() const { return bp_.bit_order(); }
    const std::vector<int>& check_order() const { return bp_.check_order(); }
    // The layered update configuration of the BP stage. One
    // decoder, one order, so these forward: a pipeline
    // that reported its own answer would be a second authority on which order
    // its BP stage follows.
    bool layered() const noexcept { return bp_.layered(); }
    int layer_count() const noexcept { return bp_.layer_count(); }
    int serial_check_row_pair_steps() const noexcept {
        return bp_.serial_check_row_pair_steps();
    }
    // Option read-back for the BP half of this pipeline: the values these
    // four constructor keywords were given, reported off the
    // cached construction options, so a caller
    // reads back what they passed. The pipeline exposes no setter for any of
    // them, so the two can never disagree.
    int max_iterations() const noexcept { return bp_options_.max_iterations; }
    T min_sum_offset() const noexcept { return bp_options_.min_sum_offset; }
    T min_sum_normalization() const noexcept {
        return bp_options_.min_sum_normalization;
    }
    T min_sum_clamp() const noexcept { return bp_options_.min_sum_clamp; }
    // The opt-in semantics option this pipeline carries, reported for
    // provenance: which posterior row a BP-failed shot hands over.
    LlrHistoryMode llr_history() const noexcept { return llr_history_; }
    // Repair solves the most recent public call attempted, single shot or
    // batch: each counted before its solve, so a solve that raises counts,
    // and published before the call raises. Zero after construction.
    uint64_t last_repair_invocations() const noexcept {
        return last_repair_invocations_;
    }
    // BP's posterior LLRs of the most recent public single-shot call, as the
    // pipeline holds them after the call (a failed shot's row after the
    // hand-off sanitise, which passes every finite value bit for bit; under
    // the round-minimum history the sanitise runs on the plane instead and
    // this row is BP's final posterior as published). Empty after
    // construction, a channel update, a batch, and a call that raised.
    std::span<const T> published_posterior() const noexcept {
        return posterior_published_ ? std::span<const T>(bp_.decoding_llrs)
                                    : std::span<const T>();
    }

    // ---- The batch worker pool -------------------------------------------
    // Diagnostics for the grow-only worker pool this decoder's batch APIs run
    // on (`decoders/core/detail/pool_rule.hpp`, the ensemble classes' rule
    // too): a cap frozen from the machine's worker budget at
    // construction, a per-call target of `min(cap, resolved_threads, shots)`,
    // grow-only construction and an activation prefix. A smaller call
    // therefore reports the same pool size as the larger one before it
    // (that is the retention contract), while
    // `batch_worker_active_workers()` follows the last call that reached the
    // pool, and the residual clamp the cap buys is that a request for more
    // workers than the machine has cores runs on `cap` of them rather than
    // oversubscribing. Only a configuration change releases the pool.
    //
    // "reached the pool" is the exact boundary, and it is narrower
    // than "the last call". Public batch validation runs before
    // any pool work, so a call rejected by the preflight (a
    // wrong-width row, an unusable argument) leaves the previous
    // call's active count standing: it never asked the pool for
    // anything, so there was nothing for the pool to record.
    // Every failure mode from the preparation onwards does clear
    // it (see prepare_tls), so the count always names workers
    // that ran, in the last call that reached the pool.
    int batch_worker_pool_size() const noexcept {
        return tls_pool_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return tls_pool_.active();
    }
    uint64_t batch_worker_pool_growth_count() const noexcept {
        return tls_pool_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept { return tls_pool_.cap(); }
    // The configured clone-pool byte budget, as
    // given: 0 is the scaled default.
    size_t repair_pool_budget_bytes() const noexcept {
        return repair_.options().repair_pool_budget_bytes;
    }
    // The sentence the last admission declined by when its retained-memory
    // budget priced fewer clones than the call asked for; empty when it did
    // not. `repair_pool_budget_bytes` is what a caller changes to move it.
    const char* batch_worker_budget_decline_reason() const noexcept {
        return batch_worker_budget_decline_reason_;
    }
    // The narrowing record of the last batch (runtime::TeamNarrowing): set
    // when the pool's byte budget admitted fewer workers than the call asked
    // for (zero clones: this pipeline alone), empty otherwise.
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        return last_batch_team_narrowing_;
    }

private:
    // Construction, reached only through the public classes. The PCM
    // overload is the value-semantics and validation boundary. The graph
    // overload is the internal composed-owner seam: the one-member ensemble
    // pipeline has already captured and validated this immutable graph before
    // it decides that the bypass applies, so accepting that snapshot here
    // avoids recapturing a second complete CSR+CSC image.
    MaintainedPipelineCore(const PCM& pcm,
                           const std::vector<T>& channel_probs,
                           BpOptions<T> bp_options,
                           Options repair_options,
                           const std::vector<int>* bit_order,
                           const std::vector<int>* check_order,
                           LlrHistoryMode llr_history = LlrHistoryMode::Final);
    MaintainedPipelineCore(PcmGraphPtr graph,
                           const std::vector<T>& channel_probs,
                           BpOptions<T> bp_options,
                           Options repair_options,
                           const std::vector<int>* bit_order,
                           const std::vector<int>* check_order,
                           LlrHistoryMode llr_history = LlrHistoryMode::Final);
    MaintainedPipelineCore(const MaintainedPipelineCore& src, CloneTag);
    Owner& owner() noexcept { return static_cast<Owner&>(*this); }
    const Owner& owner() const noexcept {
        return static_cast<const Owner&>(*this);
    }

    // Called through the private flat binding seam before Python syndrome
    // conversion or output allocation.  The validating flat entry resets
    // again: it is also an internal C++ public-boundary twin.
    void reset_batch_bp_failed_witness() noexcept {
        last_batch_team_narrowing_ = {};
        last_batch_bp_failed_shots_ = 0;
        last_repair_invocations_ = 0;
        posterior_published_ = false;
        last_flat_batch_used_native_ = false;
        last_flat_batch_native_vector_bytes_ = 0;
        last_flat_batch_exceptional_reruns_ = 0;
        last_flat_batch_per_shot_ = false;
    }

    // Batch body shared by batch_decode and batch_decode_logical. When
    // out_repair_invocations is non-null it publishes the number of shots
    // whose BP stage failed and therefore ran one repair solve; the
    // one-member ensemble bypass reads its invocation count off this route.
    void batch_decode_counted(
        const std::vector<std::vector<uint8_t>>& syndromes,
        std::vector<std::vector<uint8_t>>& out_decodings,
        std::vector<int>* out_iters,
        int num_threads,
        bool want_logical,
        uint64_t* out_repair_invocations);
    // The flat twin. Its caller has already validated the rows (the
    // ensemble pipeline's public entry does, once) and has already sized
    // `out`; this entry makes the strong initialisation (a shot a raising
    // batch never reached reads as zeros) because it does not own the block.
    // See decoders/core/detail/flat_rows.hpp.
    void batch_decode_counted_flat(
        SyndromeRowsView syndromes,
        MutableRowsView out_decodings,
        std::vector<int>* out_iters,
        int num_threads,
        bool want_logical,
        uint64_t* out_repair_invocations,
        bool allow_native,
        const syndrome_detail::ZeroSyndromeClassification*
            prevalidated_classification = nullptr,
        BatchSatisfaction satisfaction = {});
    // The validating flat entry, and the language binding's whole route in:
    // the binding reaches it through detail::FlatBatchAccess, so the shipped
    // nested signatures gain no flat overload. It differs from the counted
    // flat entry above in exactly one respect (it walks the rows) because
    // that one's caller, the ensemble pipeline, has walked them already. The
    // observables question is asked first, so the shipped error precedence of
    // the nested entry is the precedence here too.
    void batch_decode_flat(
        SyndromeRowsView syndromes,
        MutableRowsView out_decodings,
        std::vector<int>* out_iters,
        int num_threads,
        bool want_logical,
        BatchSatisfaction satisfaction = {});
    // The engine both shapes share: it addresses one row at a time, so the
    // flat views and the nested ones (the direct row path the nested entry
    // takes) both satisfy it. It zeroes nothing (`run_one_prevalidated`
    // writes every byte of the row it is handed), so whoever allocated the
    // rows owns their initialisation.
    template <typename InRows, typename OutRows>
    void run_batch_counted_rows(
        InRows syndromes,
        OutRows out_decodings,
        std::vector<int>* out_iters,
        int num_threads,
        bool want_logical,
        uint64_t* out_repair_invocations,
        const syndrome_detail::ZeroSyndromeClassification* classification,
        BatchSatisfaction satisfaction = {});
    // out_repair_invocations, when non-null, is incremented before the repair
    // solve this shot performs (never after it returns), so a solve that
    // raises is still counted as the one attempt the shot was allowed. Every
    // caller that maintains a counter (the batch loop, the one-member
    // ensemble bypass) passes its own slot straight through rather than
    // deducing the count from state published on the way out.
    // `repair_thread_budget` above one is offered only by the one-member
    // ensemble bypass, and only a cluster tail spends it (Family::kClusterTail).
    // `nonzero` is the row's zero classification, already known to the caller,
    // so the BP stage installs it.
    void run_one_prevalidated(SyndromeView syndrome,
                              bool nonzero,
                              MutableRowView out,
                              bool want_logical,
                              int repair_thread_budget,
                              uint64_t* out_repair_invocations = nullptr);
    // The only repair entry used by scalar and native BP failures. The
    // invocation is recorded before the solve, and exactly one solve follows.
    // `llrs` is the worker's own posterior row: the hand-off sanitises it in
    // place (bp::sanitize_handoff_llr) before the solve reads it. With the
    // round-minimum history `llrs` is the shot's plane when
    // `llrs_are_history` (a cross-shot stream wrote it, or a sub-width claim
    // copied the plane its scalar stage kept); otherwise it is replaced by
    // bp_'s plane, and a row that is not bp_.decoding_llrs was staged by a
    // batch route that kept no plane (the scalar references, the one-shot
    // flooding object), so the shot is decoded again on bp_ first
    // (bp_.decoding_llrs passed means bp_ decoded this shot).
    void repair_failed_bp_shot(
        SyndromeView syndrome,
        std::span<T> llrs,
        MutableRowView out,
        bool want_logical,
        int repair_thread_budget,
        uint64_t* out_repair_invocations,
        bool llrs_are_history = false);
    // The batch driver's two history questions: whether this pipeline keeps
    // the plane, and the plane bp_ kept for the shot it just decoded.
    bool maintained_round_history() const noexcept {
        return llr_history_ == LlrHistoryMode::RoundMinimum;
    }
    std::span<T> maintained_round_history_row() noexcept {
        return bp_.round_history_handoff();
    }
    // The values of the plane's lanes that one batch worker keeps; zero
    // without the history.
    std::size_t maintained_history_lanes() const noexcept {
        return maintained_round_history()
                   ? static_cast<std::size_t>(std::max(0, pcm_->bit_count)) *
                         (bpsimd::active_vector_bytes() / sizeof(T))
                   : 0;
    }
    // The kernel plan of a native batch with `workers` workers
    // (BpExecutor::batch_plan): a worker's block of lanes is the engine's
    // workspace and those of the plane.
    const runtime::RouteKernelPlan& maintained_batch_plan(int workers) const {
        const auto& executor = bp_.executor_;
        return executor.batch_plan(
            bp_detail::native_interframe_workspace_bytes<T>(executor.plan(), bp_.native_batch_args(false)) +
                maintained_history_lanes() * sizeof(T),
            workers);
    }

    // Narrow member wrappers around BpDecoder's private maintained-adoption
    // seam. This body is already its friend; keeping these operations here
    // avoids widening BpDecoder's friend or public surface for the batch
    // driver.
    bp_detail::BpNativeAdoptionPolicy<T>
    maintained_native_adoption_policy() const noexcept {
        return bp_.native_adoption_policy();
    }
    bool maintained_native_admitted(
        const bp_detail::BpNativeAdoptionPolicy<T>& policy) const noexcept {
        return bp_.executor_.admits_native_adoption(policy);
    }
    // The bare maintained batch's call-shape rule (runtime/call_shape.hpp)
    // over this call's engine shots: true when the claim is too narrow for
    // the cross-shot lanes and the BP stage's single-shot object decodes it.
    bool maintained_per_shot_route(
        const syndrome_detail::ZeroSyndromeClassification& classification,
        size_t shots) const noexcept {
        return bp_.prepared_per_shot_route(
            bp_.allows_zero_syndrome_shortcut() ? classification.nonzero_count
                                                : shots);
    }
    std::size_t maintained_per_shot_crossover() const noexcept {
        return bp_.per_shot_crossover();
    }
    const bp_detail::BpPlan& maintained_native_plan() const noexcept {
        return bp_.executor_.plan();
    }
    bpsimd::EngineArgs<T> maintained_native_args(bool logical) const {
        return bp_.native_batch_args(logical);
    }
    void maintained_native_execute(
        const bpsimd::EngineArgs<T>& args,
        const bp_detail::BpNativeAdoptionPolicy<T>& policy) {
        bp_.executor_.run_native_adopted(args, policy);
    }
    const std::vector<uint8_t>& maintained_scalar_rerun(
        SyndromeView syndrome, bool nonzero) {
        return bp_.decode_prevalidated(syndrome, nonzero);
    }
    void publish_maintained_bp_success(
        const std::vector<uint8_t>& decoded,
        MutableRowView out,
        bool want_logical) const {
        if (want_logical) {
            bp_.compute_logicals_into(decoded, out);
        } else {
            std::copy(decoded.begin(), decoded.end(), out.begin());
        }
    }
    // The correction, or with `want_logical` the prediction, of a validated row.
    const std::vector<uint8_t>& decode_prevalidated(
        SyndromeView syndrome,
        bool nonzero,
        bool want_logical,
        uint64_t* out_repair_invocations,
        int repair_thread_budget);
    // Sizes the pool under the shared pool rule and returns the count it
    // activated, which is what the batch loop must use as its worker count:
    // the parallel region indexes the pool.
    int prepare_tls(int thread_count, size_t shots);
    int resolve_thread_count(int num_threads) const;
    // Validate every syndrome's length and binary entries before the OpenMP
    // batch loop, so a malformed shot raises cleanly instead of letting an
    // exception escape the parallel region (which would call std::terminate).
    void validate_syndrome_batch(const std::vector<std::vector<uint8_t>>& syndromes) const;
    // The flat twin of the check above: the same contract and the same
    // error precedence over one block.
    void validate_syndrome_batch(SyndromeRowsView syndromes) const;

    // Full mutable heap of one retained pipeline clone: BP message/schedule
    // state, the solver's one-shot high-water state, and wrapper staging.
    // Immutable graph allocations and the solver's matrix
    // index are shared and are not multiplied.
    // A worker clone's repair solver runs under bounded retention where the
    // solver has one (prepare_tls bounds it), so the pool prices a slot by
    // worker_retained_byte_ceiling(); this pipeline's own solver keeps its
    // retention and its ceiling.
    size_t retained_byte_ceiling() const noexcept { return clone_byte_ceiling(repair_.retained_byte_ceiling()); }
    size_t worker_retained_byte_ceiling() const noexcept {
        if constexpr (requires(const Solver& solver) { solver.bounded_retained_byte_ceiling(); }) {
            return clone_byte_ceiling(repair_.bounded_retained_byte_ceiling());
        } else {
            return retained_byte_ceiling();
        }
    }
    size_t clone_byte_ceiling(size_t repair_ceiling) const noexcept {
        size_t bytes = retained_ceiling_add(
            bp_.retained_byte_ceiling(), repair_ceiling);
        const auto add = [&bytes](size_t count, size_t width) noexcept {
            bytes = retained_ceiling_add(
                bytes, retained_ceiling_mul(count, width));
        };
        add(output_.capacity(), 1U);
        add(logical_output_.capacity(), 1U);
        const auto native_args = bp_.native_batch_args(false);
        const size_t bits = static_cast<size_t>(std::max(0, pcm_->bit_count));
        bytes = retained_ceiling_add(
            bytes,
            MaintainedRepairBatchScratch<T>::retained_byte_ceiling(
                bits,
                bp_detail::native_interframe_workspace_bytes<T>(
                    bp_.executor_.plan(), native_args),
                maintained_history_lanes()));
        return bytes;
    }

    BpOptions<T> bp_options_;
    // Whether the last single shot offered its solve a budget above one:
    // written only under a cluster tail (Family::kClusterTail); the
    // one-member ensemble bypass is the one caller that offers one.
    bool last_cluster_budget_offered_ = false;

    BpDecoder<T> bp_;
    // Non-owning convenience pointer into bp_'s immutable PcmGraph. Declared
    // after bp_ so lifetime follows from object layout.
    const PCM* pcm_;
    Solver repair_;
    bool logical_only_ = false;
    bool last_converged_ = false;
    bool last_bp_converged_ = false;
    uint64_t last_batch_bp_failed_shots_ = 0;
    // The family counter (last_repair_invocations) and whether bp_.decoding_llrs
    // holds the posterior of a completed public single-shot call.
    uint64_t last_repair_invocations_ = 0;
    bool posterior_published_ = false;
    bool last_flat_batch_used_native_ = false;
    size_t last_flat_batch_native_vector_bytes_ = 0;
    size_t last_flat_batch_exceptional_reruns_ = 0;
    // Whether the last counted flat batch ran every live shot on the BP
    // stage's single-shot route (runtime/call_shape.hpp): the whole-call
    // per-shot route, or a batch driver call whose every claim went shot by
    // shot. BpDecoder's witness of the same name; the one-member ensemble
    // bypass then names the single-shot object.
    bool last_flat_batch_per_shot_ = false;
    std::vector<uint8_t> output_;
    std::vector<uint8_t> logical_output_;
    // Validates the history mode and has bp_ keep (or drop) its plane.
    void prepare_round_history(LlrHistoryMode llr_history);
    // The refinement's prior weights from a channel (null while the keyword is
    // 0), and their hand-over to the repair solver (nothing for null).
    template <typename Source>
    void load_llrs(std::span<const Source> llrs) {
        bp_.update_llrs(llrs);
        prepare_refine(channel_llrs(), true);
        tls_pool_.clear();
        posterior_published_ = false;
    }
    std::shared_ptr<const std::vector<std::int64_t>> refine_weights(const std::vector<T>& channel,
                                                                    bool is_llrs) const;
    void install_refine(std::shared_ptr<const std::vector<std::int64_t>> weights);
    void prepare_refine(const std::vector<T>& channel, bool is_llrs = false) {
        install_refine(refine_weights(channel, is_llrs));
    }

    MaintainedRepairBatchScratch<T> maintained_native_scratch_;
    // A caller's borrow of a block it knows is binary, for one synchronous
    // flat call (FlatBatchAccess::with_binary_rows); a clone starts empty.
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;

    runtime::WorkerPool<Owner, detail::PoolRule> tls_pool_;
    // Written by every prepare_tls; a static string or the empty string, so a
    // clone copies a pointer and owns nothing.
    const char* batch_worker_budget_decline_reason_ = "";
    runtime::TeamNarrowing last_batch_team_narrowing_{};
    // C++ default Final; bp_ keeps the plane when RoundMinimum. The Python
    // central classes resolve an omitted llr_history to RoundMinimum where
    // the plane exists (f32/f64, not the ratio update), so a Python caller
    // and a C++ caller with every default differ here. Last, so no member
    // before it moves.
    LlrHistoryMode llr_history_ = LlrHistoryMode::Final;
};

}  // namespace detail
}  // namespace ldpc

#include "maintained_pipeline_core.tpp"

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_HPP
