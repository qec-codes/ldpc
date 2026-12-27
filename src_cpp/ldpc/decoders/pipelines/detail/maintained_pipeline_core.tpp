// detail/maintained_pipeline_core.tpp
//
// Definitions of MaintainedPipelineCore<Family>, the one body of BpLsdDecoder
// and BpOsdDecoder (maintained_pipeline_core.hpp). Where the two differ, a
// definition branches on the member of the family that names the difference.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_TPP
#define LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_TPP

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

namespace ldpc {
namespace detail {

// A single-shot entry's own row as the one-row block ZeroRowsOnUnwind takes.
inline MutableRowsView single_row(std::vector<uint8_t>& row) noexcept {
    return MutableRowsView{row.data(), row.size(), 1, row.size()};
}

template <class Family>
MaintainedPipelineCore<Family>::MaintainedPipelineCore(
    const PCM& pcm,
    const std::vector<T>& channel_probs,
    BpOptions<T> bp_options,
    Options repair_options,
    const std::vector<int>* bit_order,
    const std::vector<int>* check_order,
    LlrHistoryMode llr_history)
    : MaintainedPipelineCore(capture_pcm_graph(pcm), channel_probs, std::move(bp_options), std::move(repair_options),
                             bit_order, check_order, llr_history) {}

template <class Family>
MaintainedPipelineCore<Family>::MaintainedPipelineCore(
    PcmGraphPtr graph,
    const std::vector<T>& channel_probs,
    BpOptions<T> bp_options,
    Options repair_options,
    const std::vector<int>* bit_order,
    const std::vector<int>* check_order,
    LlrHistoryMode llr_history)
    : bp_options_(validated_min_sum_transforms(bp_options)),
      bp_(std::move(graph),
          BpChannelInput<T>::from_probabilities(channel_probs),
          bp_options.max_iterations,
          bp_options.check_syndrome,
          1,
          bp_options.min_sum_offset,
          bp_options.min_sum_normalization,
          bp_options.min_sum_clamp,
          bp_options.product_sum_offset,
          bp_options.product_sum_normalization,
          bp_options.product_sum_clamp,
          bit_order,
          check_order,
          bp_options.schedule,
          bp_options.check_update,
          bp_options_.layered,
          bp_options_.layers ? &*bp_options_.layers : nullptr),
      pcm_(&bp_.immutable_pcm()),
      repair_(*pcm_, repair_options) {
    // Through the setter, whose configuration-version increment tells the
    // retained worker clones to synchronise.
    bp_.set_syndrome_check_interval(bp_options.syndrome_check_interval);
    output_.assign(static_cast<size_t>(pcm_->bit_count), 0U);
    prepare_round_history(llr_history);
    prepare_refine(channel_probs);
}

template <class Family>
MaintainedPipelineCore<Family>::MaintainedPipelineCore(
    const MaintainedPipelineCore& src, CloneTag)
    : bp_options_(src.bp_options_),
      bp_(src.bp_, typename BpDecoder<T>::CloneTag{}),
      pcm_(&bp_.immutable_pcm()),
      repair_(src.repair_, typename Solver::CloneTag{}),
      logical_only_(src.logical_only_) {
    // CloneTag shares graph/configuration geometry but intentionally leaves
    // channel/config payloads unsynchronised; replay both versioned blocks
    // once before this pipeline can enter a worker pool.
    src.bp_.sync_thread_local_decoder(bp_);
    output_.assign(static_cast<size_t>(pcm_->bit_count), 0U);
    // The BP clone does not carry the plane (the flag is not part of the
    // block clones synchronise), so the owner turns it on in each clone.
    prepare_round_history(src.llr_history_);
    if (repair_.has_logical_observables()) {
        logical_output_.assign(
            static_cast<size_t>(repair_.logical_observable_count()), 0U);
    }
}

// The refinement's prior weights (lsd_refine, osd_refine) from a channel, or
// null while the keyword is 0; install_refine hands them to the repair solver
// (its clones share them) and does nothing for null.
template <class Family>
std::shared_ptr<const std::vector<std::int64_t>> MaintainedPipelineCore<Family>::refine_weights(
    const std::vector<T>& channel, bool is_llrs) const {
    bool on = false;
    if constexpr (requires { repair_.osd_refine_witnesses(); }) {
        on = repair_.osd_refine_witnesses() > 0;
    } else {
        on = repair_.options().lsd_refine > 0;
    }
    if (!on) return nullptr;
    return std::make_shared<const std::vector<std::int64_t>>(
        is_llrs ? channel_detail::fixed_prior_weights_from_llrs<T>(channel)
                : channel_detail::fixed_prior_weights_from_probs<T>(channel));
}

template <class Family>
void MaintainedPipelineCore<Family>::install_refine(std::shared_ptr<const std::vector<std::int64_t>> weights) {
    if (!weights) return;
    if constexpr (requires { repair_.set_osd_refine_priors(nullptr); }) {
        repair_.set_osd_refine_priors(std::move(weights));
    } else {
        repair_.set_refine_priors(std::move(weights),
                                  lsd_detail::refine_pipeline_constants(repair_.options().lsd_refine));
    }
}

// The BP stage keeps the round-minimum plane only for a pipeline asked for
// it; a default decoder binds its default drivers and allocates nothing.
template <class Family>
void MaintainedPipelineCore<Family>::prepare_round_history(
    LlrHistoryMode llr_history) {
    if (llr_history != LlrHistoryMode::Final &&
        llr_history != LlrHistoryMode::RoundMinimum) {
        LDPC_THROW("llr_history must be Final or RoundMinimum");
    }
    bp_.set_round_minimum_history(llr_history ==
                                  LlrHistoryMode::RoundMinimum);
    llr_history_ = llr_history;
}

template <class Family>
void MaintainedPipelineCore<Family>::run_one_prevalidated(
    SyndromeView syndrome,
    bool nonzero,
    MutableRowView out,
    bool want_logical,
    int repair_thread_budget,
    uint64_t* out_repair_invocations) {
    if constexpr (Family::kClusterTail) {
        last_cluster_budget_offered_ = false;
    }
    // Every shot rewrites bp_.decoding_llrs; only the public single-shot
    // entries publish it again, once their call completes.
    posterior_published_ = false;
    const bool zero = !nonzero && bp_.allows_zero_syndrome_shortcut();
    const auto& bp_decoding = zero ? bp_.decode_prevalidated_zero_syndrome()
                                   : bp_.decode_prevalidated(syndrome, nonzero);
    last_bp_converged_ = bp_.last_converged();
    if (last_bp_converged_) {
        last_converged_ = true;
        if (zero) {  // no bit is flipped, so no observable is
            std::fill(out.begin(), out.end(), std::uint8_t{0});
        } else if (want_logical) {
            bp_.compute_logicals_into(bp_decoding, out);
        } else {
            std::copy(bp_decoding.begin(), bp_decoding.end(), out.begin());
        }
        return;
    }
    repair_failed_bp_shot(
        syndrome, bp_.decoding_llrs, out, want_logical,
        repair_thread_budget, out_repair_invocations);
}

template <class Family>
void MaintainedPipelineCore<Family>::repair_failed_bp_shot(
    SyndromeView syndrome,
    std::span<T> llrs,
    MutableRowView out,
    bool want_logical,
    int repair_thread_budget,
    uint64_t* out_repair_invocations,
    bool llrs_are_history) {
    // BP failed, so this shot reaches the repair solve. Marked here, before
    // the solve: a solve that raises must still count as the one attempt this
    // shot was allowed, and a count deduced after the call returns cannot.
    if (out_repair_invocations) {
        ++(*out_repair_invocations);
    }
    // A cluster tail spends a budget above one on its cluster-parallel solve;
    // every other call runs the serial prevalidated solve.
    if constexpr (Family::kClusterTail) {
        last_cluster_budget_offered_ = repair_thread_budget != 1;
    } else {
        static_cast<void>(repair_thread_budget);
    }
    if (llr_history_ == LlrHistoryMode::RoundMinimum && !llrs_are_history) {
        // A row that is not bp_'s own posterior was staged by a batch route
        // that kept no plane (the streams and the sub-width claims hand theirs
        // over as `llrs_are_history`): the shot is decoded again here, on the
        // scalar authority that route matches bit for bit, so the plane is
        // this shot's. One extra BP decode per such failed shot, only with
        // the history on.
        if (llrs.data() != bp_.decoding_llrs.data()) {
            const bool nonzero =
                std::any_of(syndrome.begin(), syndrome.end(),
                            [](uint8_t value) { return value != 0U; });
            bp_.decode_prevalidated(syndrome, nonzero);
            assert(!bp_.last_converged());
        }
        llrs = bp_.round_history_handoff();
    }
    const auto solve_physical =
        [&](SyndromeView target, std::span<const T> solve_llrs)
            -> const std::vector<uint8_t>& {
        if constexpr (Family::kClusterTail) {
            if (repair_thread_budget != 1) {
                return repair_.solve_prevalidated_parallel(
                    target, solve_llrs, repair_thread_budget);
            }
        }
        return repair_.solve_prevalidated(target, solve_llrs);
    };
    const auto solve_logical =
        [&](SyndromeView target, std::span<const T> solve_llrs)
            -> const std::vector<uint8_t>& {
        if constexpr (Family::kClusterTail) {
            if (repair_thread_budget != 1) {
                return repair_.solve_logical_prevalidated_parallel(
                    target, solve_llrs, repair_thread_budget);
            }
        }
        return repair_.solve_logical_prevalidated(target, solve_llrs);
    };
    // The hand-off sanitise, in place on this worker's own posterior row.
    // Every BP posterior is finite (bounded priors and minima, alpha <= 1),
    // so it passes bit for bit; the solver's own finiteness refusal stays
    // behind it.
    bp::sanitize_handoff_llrs(llrs.data(), llrs.size());
    if (want_logical) {
        const auto& logicals = solve_logical(syndrome, llrs);
        std::copy(logicals.begin(), logicals.end(), out.begin());
    } else {
        const auto& correction = solve_physical(syndrome, llrs);
        std::copy(correction.begin(), correction.end(), out.begin());
    }
    last_converged_ = repair_.last_satisfied();
}

template <class Family>
const std::vector<uint8_t>& MaintainedPipelineCore<Family>::decode(
    const std::vector<uint8_t>& syndrome) {
    last_repair_invocations_ = 0;
    posterior_published_ = false;
    const bool nonzero = syndrome_detail::validate(syndrome, pcm_->check_count);
    // run_one_prevalidated writes every byte of the row on every path (the
    // batch engine's contract, gated by the overwrite poison), so the row is
    // zeroed only if the call unwinds.
    const ZeroRowsOnUnwind zero_if_raised(single_row(output_));
    run_one_prevalidated(syndrome, nonzero, output_, false, 1,
                         &last_repair_invocations_);
    posterior_published_ = true;
    return output_;
}

template <class Family>
const std::vector<uint8_t>& MaintainedPipelineCore<Family>::decode_prevalidated(
    SyndromeView syndrome,
    bool nonzero,
    bool want_logical,
    uint64_t* out_repair_invocations,
    int repair_thread_budget) {
    std::vector<uint8_t>& out = want_logical ? logical_output_ : output_;
    const ZeroRowsOnUnwind zero_if_raised(single_row(out));
    run_one_prevalidated(syndrome, nonzero, out, want_logical,
                         repair_thread_budget, out_repair_invocations);
    return out;
}

template <class Family>
const std::vector<uint8_t>& MaintainedPipelineCore<Family>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    last_repair_invocations_ = 0;
    posterior_published_ = false;
    if (!repair_.has_logical_observables()) {
        LDPC_THROW("logical observables not set");
    }
    const bool nonzero = syndrome_detail::validate(syndrome, pcm_->check_count);
    const ZeroRowsOnUnwind zero_if_raised(single_row(logical_output_));
    run_one_prevalidated(syndrome, nonzero, logical_output_, true, 1,
                         &last_repair_invocations_);
    posterior_published_ = true;
    return logical_output_;
}

template <class Family>
void MaintainedPipelineCore<Family>::set_logical_observables(
    const PCM& logical_pcm, bool enable_logical_only) {
    if constexpr (Family::kObservableWidthReason != nullptr) {
        if (logical_pcm.bit_count != pcm_->bit_count) {
            LDPC_THROW(Family::kObservableWidthReason);
        }
        if (logical_pcm.check_count == 0) {
            clear_logical_observables();
            return;
        }
    }
    // Prepare, then commit: the output row and the rollback copy are
    // allocated first, each stage's setter is strongly exception-safe, and a
    // repair stage that refuses restores BP's previous matrix, so a failure
    // never leaves BP's projection wider than this pipeline's row. The restore
    // runs BP's allocating setter: an allocation failure inside it propagates
    // with BP on the new matrix, and the caller must set the matrix again.
    const auto rows = static_cast<size_t>(logical_pcm.check_count);
    std::vector<uint8_t> grown;  // grow-only, as an assign keeps the row
    if (logical_output_.capacity() < rows) grown.assign(rows, 0U);
    const bool bp_had = bp_.logical_enabled;
    const PCM bp_old = bp_had ? bp_.logical_pcm : PCM();
    const bool bp_old_only = bp_.get_logical_only();
    bp_.set_logical_observables(logical_pcm, enable_logical_only);
    try {
        repair_.set_logical_observables(logical_pcm, enable_logical_only);
    } catch (...) {
        if (bp_had) {
            bp_.set_logical_observables(bp_old, bp_old_only);
        } else {
            bp_.clear_logical_observables();
        }
        throw;
    }
    logical_only_ =
        repair_.has_logical_observables() && enable_logical_only;
    if (grown.empty()) logical_output_.assign(rows, 0U); else logical_output_.swap(grown);
    // Drop any cached clones so the next batch rebuilds them with the new
    // logical configuration.
    tls_pool_.clear();
}

template <class Family>
void MaintainedPipelineCore<Family>::clear_logical_observables() {
    bp_.clear_logical_observables();
    repair_.clear_logical_observables();
    logical_only_ = false;
    logical_output_.clear();
    tls_pool_.clear();
}

template <class Family>
void MaintainedPipelineCore<Family>::set_logical_only(bool enabled) {
    logical_only_ = enabled;
    bp_.set_logical_only(enabled);
    repair_.set_logical_only(enabled);
    tls_pool_.clear();
}

template <class Family>
int MaintainedPipelineCore<Family>::resolve_thread_count(
    int num_threads) const {
    // One worker a physical core: two on one core would share its
    // caches. The rows do not depend on the number of workers.
    return detail::one_worker_a_core(batch_detail::resolve_thread_count<
        batch_detail::SerialThreadFallback::ForceSingle>(num_threads));
}

// The pool rule (decoders/core/detail/pool_rule.hpp), the same one the
// ensemble classes run on. The pool only ever appends, up to a cap frozen
// from the machine's worker budget, and each call activates its own prefix,
// so a decoder alternating an eight-shot batch with a one-shot batch keeps
// every pipeline clone: inner BP, inner solver and their scratch.
template <class Family>
int MaintainedPipelineCore<Family>::prepare_tls(int thread_count, size_t shots) {
    // The diagnostic describes the last attempted call. The runtime owner's
    // `activate()` clears the active prefix before its reserve or first slot
    // build, and this explicit deactivation keeps the boundary at function
    // entry. Retained clones and the grow-only invariant are untouched:
    // `deactivate()` moves the active prefix and nothing else.
    tls_pool_.deactivate();
    const int target = tls_pool_.target(shots, thread_count);
    const size_t slot = worker_retained_byte_ceiling();
    size_t budget = 0;
    const int admitted = tls_pool_.activate_with_resolved_budget(
        target, repair_.options().repair_pool_budget_bytes, slot, [&](int) {
            auto clone = std::make_unique<Owner>(owner(), CloneTag{});
            if constexpr (requires(Solver& solver) { solver.bound_retention(); }) {
                static_cast<MaintainedPipelineCore&>(*clone).repair_.bound_retention();
            }
            return clone;
        }, &budget);
    batch_worker_budget_decline_reason_ =
        admitted < target ? runtime::kExpensiveWorkerPoolBudgetDeclineReason
                          : "";
    last_batch_team_narrowing_ = runtime::team_narrowing(
        target, std::max(admitted, 1), decltype(tls_pool_)::complete_slot_byte_ceiling(slot), budget);
    return admitted;
}

// Pre-flight every syndrome's length and binary entries on the calling thread.
// Worker calls use the private prevalidated path, so every malformed input must
// be rejected here before outputs are resized or the OpenMP region begins.
// Runtime failures are contained per shot and rethrown after the region.
template <class Family>
void MaintainedPipelineCore<Family>::validate_syndrome_batch(
    const std::vector<std::vector<uint8_t>>& syndromes) const {
    syndrome_detail::validate_batch(syndromes, pcm_->check_count);
}

template <class Family>
void MaintainedPipelineCore<Family>::validate_syndrome_batch(
    SyndromeRowsView syndromes) const {
    syndrome_detail::validate_batch(syndromes, pcm_->check_count);
}

template <class Family>
void MaintainedPipelineCore<Family>::batch_decode(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_decodings,
    std::vector<int>* out_iters,
    int num_threads) {
    // A public batch attempt owns a fresh witness even when a preflight below
    // rejects it before workers run.
    last_batch_bp_failed_shots_ = 0;
    posterior_published_ = false;
    const ScopeExit publish([this]() noexcept {
        last_repair_invocations_ = last_batch_bp_failed_shots_;
    });
    batch_detail::reject_outer_alias(syndromes, out_decodings);
    batch_decode_counted(
        syndromes, out_decodings, out_iters, num_threads, false,
        &last_batch_bp_failed_shots_);
}

template <class Family>
void MaintainedPipelineCore<Family>::batch_decode_logical(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_logicals,
    std::vector<int>* out_iters,
    int num_threads) {
    last_batch_bp_failed_shots_ = 0;
    posterior_published_ = false;
    const ScopeExit publish([this]() noexcept {
        last_repair_invocations_ = last_batch_bp_failed_shots_;
    });
    batch_detail::reject_outer_alias(syndromes, out_logicals);
    batch_decode_counted(
        syndromes, out_logicals, out_iters, num_threads, true,
        &last_batch_bp_failed_shots_);
}

template <class Family>
void MaintainedPipelineCore<Family>::batch_decode_counted(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_decodings,
    std::vector<int>* out_iters,
    int num_threads,
    bool want_logical,
    uint64_t* out_repair_invocations) {
    if (want_logical && !repair_.has_logical_observables()) {
        LDPC_THROW("logical observables not set");
    }
    validate_syndrome_batch(syndromes);
    const size_t output_width =
        want_logical
            ? static_cast<size_t>(repair_.logical_observable_count())
            : static_cast<size_t>(pcm_->bit_count);
    // The direct row path. The engine below addresses one row at a time and a
    // nested row is already contiguous, so this call needs no flatten, no flat
    // output block and no scatter, and no second zero: the rows this entry
    // allocates are the caller-visible contract (a row no worker reached reads
    // as zeros, a row a worker completed is its result, written in place) and
    // the engine writes every byte of every row it reaches.
    run_batch_counted_rows(
        make_nested_syndrome_rows(
            syndromes, static_cast<size_t>(pcm_->check_count)),
        allocate_nested_rows(
            out_decodings, syndromes.size(), output_width),
        out_iters, num_threads, want_logical, out_repair_invocations,
        /*classification=*/nullptr);
}

// The validating flat entry. The binding hands it a caller's own block, so
// the rows are walked here, after the observables question (which is the
// order the nested entry answers them in) and the counted flat entry below
// then does the geometry check, the strong initialisation and the decode. A
// block the binding borrowed as binary is walked for the classification only.
template <class Family>
void MaintainedPipelineCore<Family>::batch_decode_flat(
    SyndromeRowsView syndromes,
    MutableRowsView out_decodings,
    std::vector<int>* out_iters,
    int num_threads,
    bool want_logical,
    BatchSatisfaction satisfaction) {
    reset_batch_bp_failed_witness();
    // The family counter of this call: the batch's repair attempts, copied
    // on every exit, a raise included.
    const ScopeExit publish([this]() noexcept {
        last_repair_invocations_ = last_batch_bp_failed_shots_;
    });
    if (want_logical && !repair_.has_logical_observables()) {
        LDPC_THROW("logical observables not set");
    }
    syndrome_detail::reject_output_overlap(
        syndromes, out_decodings, "syndrome and output blocks must not overlap");
    syndrome_detail::ZeroSyndromeClassification classification;
    // The walk runs on the team the call's claims run on (team_validation.hpp).
    syndrome_detail::validate_batch_on_team(
        syndromes, pcm_->check_count, &classification,
        prevalidated_batch_.binary(syndromes),
        syndromes.shots > 1 ? resolve_thread_count(num_threads) : 1);
    batch_decode_counted_flat(syndromes, out_decodings, out_iters, num_threads,
                              want_logical, &last_batch_bp_failed_shots_,
                              /*allow_native=*/true,
                              &classification, satisfaction);
}

template <class Family>
void MaintainedPipelineCore<Family>::batch_decode_counted_flat(
    SyndromeRowsView syndromes,
    MutableRowsView out_decodings,
    std::vector<int>* out_iters,
    int num_threads,
    bool want_logical,
    uint64_t* out_repair_invocations,
    bool allow_native,
    const syndrome_detail::ZeroSyndromeClassification*
        prevalidated_classification,
    BatchSatisfaction satisfaction) {
    last_flat_batch_used_native_ = false;
    last_flat_batch_native_vector_bytes_ = 0;
    last_flat_batch_exceptional_reruns_ = 0;
    last_flat_batch_per_shot_ = false;
    if (want_logical && !repair_.has_logical_observables()) {
        LDPC_THROW("logical observables not set");
    }
    const size_t output_width =
        want_logical
            ? static_cast<size_t>(repair_.logical_observable_count())
            : static_cast<size_t>(pcm_->bit_count);
    if (out_decodings.shots != syndromes.shots ||
        out_decodings.width != output_width) {
        LDPC_THROW("flat batch output block does not match the call shape");
    }
    // The flat caller's strong initialisation, at the boundary that owns it:
    // this entry does not allocate the block, so the guarantee is made here.
    // The engine writes every byte of every row and zeroes nothing, so the
    // block is zeroed only if the call raises.
    const ZeroRowsOnUnwind zero_if_raised(out_decodings);
    // The call-shape rule of the bare maintained batch
    // (runtime/call_shape.hpp): a claim too narrow to fill the cross-shot
    // lanes decodes shot by shot on the BP stage's single-shot object
    // (the maintained edge row, for instance). Selection
    // never changes a decoded bit. A classification that does not cover the
    // call is left to the driver, which refuses it.
    const bool per_shot =
        allow_native && prevalidated_classification != nullptr &&
        prevalidated_classification->covers(syndromes.shots) &&
        maintained_per_shot_route(*prevalidated_classification,
                                  syndromes.shots);
    last_flat_batch_per_shot_ = per_shot;
    if (!per_shot && MaintainedRepairBatchDriver<T>::run(
            owner(), syndromes, out_decodings, out_iters, num_threads,
            want_logical, out_repair_invocations,
            allow_native,
            prevalidated_classification,
            Family::kBatchUnsatisfiedReason,
            satisfaction)) {
        return;
    }
    run_batch_counted_rows(syndromes, out_decodings, out_iters, num_threads,
                           want_logical, out_repair_invocations,
                           prevalidated_classification, satisfaction);
}

template <class Family>
template <typename InRows, typename OutRows>
void MaintainedPipelineCore<Family>::run_batch_counted_rows(
    InRows syndromes,
    OutRows out_decodings,
    std::vector<int>* out_iters,
    int num_threads,
    bool want_logical,
    uint64_t* out_repair_invocations,
    const syndrome_detail::ZeroSyndromeClassification* classification,
    BatchSatisfaction satisfaction) {
    const size_t batch_size = syndromes.shots;
    // The batch's zero classification, when the caller's walk produced one
    // for exactly this call; otherwise each shot recovers its own.
    const bool classified =
        classification != nullptr && classification->covers(batch_size);
    // No output zero here: `run_one_prevalidated` writes every byte of the row
    // it is handed on every path it can take (BP converged, BP failed and the
    // solve answered, physical or logical), and each of those writes is
    // size-checked against the row. Whoever allocated the rows owns their
    // initialisation: batch_decode_counted_flat() for a flat block, the
    // nested entry's allocate_nested_rows() for a nested one. The claim
    // is gated: see poison_rows_for_overwrite_check().
    poison_rows_for_overwrite_check(out_decodings);
    if (out_iters) {
        out_iters->assign(batch_size, 0);
    }
    if (out_repair_invocations) {
        *out_repair_invocations = 0;
    }
    last_batch_team_narrowing_ = {};
    if (batch_size == 0) {
        // Nothing to run: activate nothing and retain everything, which is
        // the pool rule's own answer for an empty call.
        tls_pool_.deactivate();
        return;
    }
    // The activated count: the parallel region indexes
    // the pool, so the pool rule's target is this call's worker count.
    const int pooled_threads =
        prepare_tls(resolve_thread_count(num_threads), batch_size);
    const int thread_count = std::max(1, pooled_threads);
    // One containment for every per-shot loop in the tree
    // (decoders/core/detail/batch_shot_failure.hpp): the lowest failing shot
    // index is reported, whatever the thread count.
    BatchShotFailure failure;
    // Per-shot satisfaction: an accuracy endpoint counts an invalid final
    // syndrome as a failure, so a shot the solve could not satisfy marks its
    // worker, and the batch either raises below (the default, the C++ nested
    // entries) or records the shot's row as unproved through the
    // satisfaction seam (`allow_unresolved`, every binding batch); it never
    // returns an unsatisfying correction as though it were an answer.
    std::vector<uint8_t> thread_failed(
        static_cast<size_t>(thread_count), 0U);
    std::vector<uint64_t> thread_repair_invocations(
        out_repair_invocations ? static_cast<size_t>(thread_count) : 0U,
        uint64_t{0});
    auto* failed_ptr = thread_failed.data();
    auto* repair_count_ptr = out_repair_invocations
        ? thread_repair_invocations.data()
        : nullptr;
    int* it_ptr = out_iters ? out_iters->data() : nullptr;
    const auto decode_shot = [&](int shot, int thread) {
        run_contained(failure, shot, [&]() {
            Owner& worker = pooled_threads == 0
                                ? owner()
                                : tls_pool_[static_cast<size_t>(thread)];
            // The per-thread slot is handed to the shot so the attempt is
            // marked before its solve. Counting here, after the call returns,
            // would lose exactly the attempt that raised.
            const auto row = syndromes.row(static_cast<size_t>(shot));
            const bool nonzero =
                classified
                    ? !classification->is_zero(static_cast<size_t>(shot))
                    : std::any_of(row.begin(), row.end(),
                                  [](uint8_t value) { return value != 0U; });
            worker.run_one_prevalidated(
                row, nonzero,
                out_decodings.row(static_cast<size_t>(shot)),
                want_logical,
                /*repair_thread_budget=*/1,
                repair_count_ptr
                    ? &repair_count_ptr[static_cast<size_t>(thread)]
                    : nullptr);
            if (it_ptr) {
                it_ptr[static_cast<size_t>(shot)] = worker.last_iters();
            }
            satisfaction.record(static_cast<size_t>(shot),
                                worker.last_converged());
            if (!worker.last_converged()) {
                failed_ptr[static_cast<size_t>(thread)] = 1U;
            }
        });
    };
    // Neither deal can change an output: shot i is read from row i and
    // written to row i, and the two per-worker accumulators are order-free
    // reductions (`thread_failed` OR-ed, `thread_repair_invocations` summed).
    const int shots = static_cast<int>(batch_size);
    if constexpr (Family::kDealsShotsDynamically) {
        batch_detail::run_bp_shots(shots, batch_size, thread_count,
                                   decode_shot);
    } else {
        batch_detail::run_static_shots(shots, thread_count, decode_shot);
    }
    // Published before either raise. The invocation counter is maintained
    // unconditionally, so a caller that catches the satisfaction error (or
    // a worker error) still reads the number of repair solves this batch
    // actually attempted.
    if (out_repair_invocations) {
        uint64_t total = 0;
        for (uint64_t count : thread_repair_invocations) {
            total += count;
        }
        *out_repair_invocations = total;
    }
    failure.rethrow_if_failed();
    // Raised after the exception rethrow: a worker throw is the more specific
    // diagnosis and must not be masked by the satisfaction check that a
    // half-finished batch would also trip.
    for (uint8_t failed : thread_failed) {
        if (failed != 0U && !satisfaction.allow_unresolved) {
            LDPC_THROW(Family::kBatchUnsatisfiedReason);
        }
    }
}

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_MAINTAINED_PIPELINE_CORE_TPP
