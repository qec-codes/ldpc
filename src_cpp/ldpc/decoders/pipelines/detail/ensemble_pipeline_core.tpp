// detail/ensemble_pipeline_core.tpp
//
// Definitions of EnsemblePipelineCore<Family> (ensemble_pipeline_core.hpp). A
// batch runs BP and the repair in two parallel regions, so that failed shots
// can be compacted in order and each gets its repair solves, one for each
// distinct row (failure_row_count).
//
// - An exception never leaves an OpenMP region: each worker records its own,
//   and the first is raised after the region.
// - Where the two decoders differ, the code asks the family
//   (`Family::kClusterTail`, its messages, its two hooks). Nothing is written
//   twice.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_TPP
#define LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_TPP

#include "../../core/detail/canonical_syndrome.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <string>
#include <utility>

// The per-shot failure flags and every failure staging buffer are released
// with the call, and the failed rows are repaired whenever they reach the
// call's flush bound F, so retained bytes never scale with the shot count.
// The scope guard, the bounded stage-one chunk, the stable compaction, the
// composition helpers and the stage-two region live in
// ensemble_postprocess_driver.hpp; the solver is reached through that
// header's narrow adapters.
namespace ldpc {
namespace detail {

// The lists of a batch that tell of each shot, those that the caller asked for, before its first shot.
inline void clear_shot_lists(size_t shots, std::vector<int>* iterations, std::vector<uint8_t>* bp_converged,
                             std::vector<int>* selected_members, std::vector<uint8_t>* used_repair) {
    if (iterations) iterations->assign(shots, 0);
    if (bp_converged) bp_converged->assign(shots, 0U);
    if (selected_members) selected_members->assign(shots, -1);
    if (used_repair) used_repair->assign(shots, 0U);
}

template <class Family>
EnsemblePipelineCore<Family>::EnsemblePipelineCore(
    const PCM& pcm,
    const std::vector<T>& channel_probs,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> ensemble_options,
    Options repair_options,
    SerialEnsembleTailSolver tail_solver,
    bool repair_each_member)
    : EnsemblePipelineCore(detail::capture_pcm_graph(pcm), channel_probs,
                           std::move(members), std::move(ensemble_options),
                           std::move(repair_options), tail_solver,
                           repair_each_member, nullptr) {}

template <class Family>
EnsemblePipelineCore<Family>::EnsemblePipelineCore(
    const EnsemblePipelineCore& src,
    const std::vector<T>& channel_probs)
    : EnsemblePipelineCore(src.graph_storage_, channel_probs, src.members_,
                           src.ensemble_options_, src.repair_options_,
                           src.tail_solver_, src.repair_each_member_,
                           src.ensemble_.get()) {
    // Set on `src` after its construction, so not among its options.
    if (direct_pipeline_) direct_pipeline_->set_backend_request(src.backend_request_name());
    if (src.logical_enabled_) {
        set_logical_observables(src.logical_pcm_, src.logical_only_);
    }
}

template <class Family>
int EnsemblePipelineCore<Family>::refinement_witnesses(const Adapter& repair) {
    if constexpr (requires { repair.osd_refine_witnesses(); }) {
        return repair.osd_refine_witnesses();
    } else {
        return repair.options().lsd_refine;
    }
}

template <class Family>
typename EnsemblePipelineCore<Family>::RefinementWeights
EnsemblePipelineCore<Family>::refinement_weights(const Adapter& repair,
                                                 const std::vector<T>& channel_probs) {
    if (refinement_witnesses(repair) == 0) return nullptr;
    return std::make_shared<const std::vector<std::int64_t>>(
        channel_detail::fixed_prior_weights_from_probs<T>(channel_probs));
}

template <class Family>
void EnsemblePipelineCore<Family>::set_refinement_weights(Adapter& repair,
                                                          RefinementWeights weights) {
    if (!weights) return;
    if constexpr (requires { repair.set_osd_refine_priors(nullptr); }) {
        repair.set_osd_refine_priors(std::move(weights));
    } else {
        repair.set_refine_priors(std::move(weights),
                                 lsd_detail::refine_pipeline_constants(repair.options().lsd_refine));
    }
}

template <class Family>
EnsemblePipelineCore<Family>::EnsemblePipelineCore(
    detail::PcmGraphPtr graph,
    const std::vector<T>& channel_probs,
    std::vector<SerialEnsembleMember> members,
    SerialEnsembleOptions<T> ensemble_options,
    Options repair_options,
    SerialEnsembleTailSolver tail_solver,
    bool repair_each_member,
    const SerialScheduleEnsemble<T>* prepared)
    : graph_storage_(std::move(graph)),
      pcm_(&graph_storage_->pcm()),
      members_(std::move(members)),
      ensemble_options_(ensemble_options),
      repair_options_(repair_options),
      repair_each_member_(repair_each_member),
      tail_solver_(tail_solver) {
    ensemble_options_.message_frac_bits = resolved_message_frac_bits(ensemble_options_, members_);
    validate_serial_ensemble_tail_solver(tail_solver_);
    // The further rows reach the repair.
    ensemble_options_.multi_row_repair = true;
    // The round-minimum history's effective value, after multi_row_repair (it
    // decides which failure rows exist): the default resolves to Final where
    // it does not reach (serial_ensemble_validation.hpp), and the M = 1
    // bypass and the stage-one ensemble both receive what runs.
    ensemble_options_.llr_history =
        serial_ensemble_effective_llr_history(ensemble_options_, members_);
    // Every member keeps its own hand-off row under the option.
    ensemble_options_.member_repair_rows = repair_each_member_ && members_.size() > 1;
    // The family's own refusal (OSD: the order), here in the refusal order,
    // so its message names the pipeline the caller constructed and no
    // ensemble scratch is built for a configuration that cannot run.
    Family::validate(repair_options_);
    // One validator, shared with SerialScheduleEnsemble: every enumeration,
    // every message and the order a multiply-wrong configuration is refused
    // in are the ensemble's own. It is run for every member count: where an
    // ensemble is built it revalidates the same options with the same
    // function, so both surfaces name the same first fault; where the bypass
    // is taken there is no ensemble to do it, and this call is what stops the
    // direct bypass from accepting values the ensemble refuses.
    validate_serial_ensemble_configuration<T>(ensemble_options_, members_, *pcm_);
    // The predicate is the ensemble's own, so a forced (and therefore an
    // int16) one-member pipeline builds the ensemble the bare class builds.
    const bool bypass_applies =
        serial_ensemble_one_member_bypass_applies<T>(
            ensemble_options_, members_.size());
    // repair_each_member reads every member's row from the float member
    // decoders after the shot, on the scalar member loop and the member team;
    // a one-member decoder has no member but the one it repairs.
    if (repair_each_member_ && !bypass_applies) {
        if (ensemble_options_.message_precision != SerialEnsembleMessagePrecision::Float) {
            LDPC_THROW(detail::kRepairEachMemberIntegerReason);
        }
        if (ensemble_options_.simd_mode == SerialEnsembleSimdMode::Force) {
            LDPC_THROW(detail::kRepairEachMemberForceReason);
        }
    }
    if (bypass_applies) {
        const auto& member = members_.front();
        // The maintained pipeline owns channel-size and finite-value
        // validation for this direct bypass; do not scan the same immutable
        // vector twice here.
        const std::vector<int>* bit_order = nullptr;
        const std::vector<int>* check_order = nullptr;
        BpSchedule schedule = BpSchedule::SerialHorizontalCheckwise;
        if (member.axis == SerialEnsembleAxis::HorizontalChecks) {
            check_order = &member.order;
        } else {
            bit_order = &member.order;
            schedule = BpSchedule::SerialVerticalBitwise;
        }
        auto direct_bp_options = ensemble_options_.bp;
        direct_bp_options.schedule = schedule;
        direct_bp_options.check_update = BpCheckUpdate::MinSum;
        direct_pipeline_ = std::unique_ptr<Direct>(
            new Direct(
                graph_storage_, channel_probs, direct_bp_options,
                repair_options_, bit_order, check_order,
                ensemble_options_.llr_history));
        // Carry the checkpoint policy into the maintained decoder the bypass
        // owns; without this the M = 1 guard cells would silently run the
        // default semantics.
        if (ensemble_options_.convergence_check ==
            SerialEnsembleConvergenceCheck::EveryLayer) {
            direct_pipeline_->bp_.set_serial_layer_checkpoints(true);
        }
    } else {
        // The public boundary already captured and validated this graph. Share
        // that exact immutable snapshot
        // with stage one.
        const auto channel =
            SerialScheduleEnsemble<T>::ChannelInput::from_probabilities(channel_probs);
        ensemble_ = std::unique_ptr<SerialScheduleEnsemble<T>>(
            prepared != nullptr
                ? new SerialScheduleEnsemble<T>(*prepared, channel)
                : new SerialScheduleEnsemble<T>(graph_storage_, channel, members_,
                                                ensemble_options_));
        if (prepared == nullptr) {
            repair_ = std::make_unique<Adapter>(*pcm_, repair_options_);
            repair_->set_solve_clock(ensemble_options_.collect_statistics);
            // The family's adapter hook (OSD: keep the byte row further rows score).
            Family::prepare_adapter(*repair_, multiple_rows() || repair_each_member_);
            set_refinement_weights(*repair_, refinement_weights(*repair_, channel_probs));
        }
    }
    if (!direct_pipeline_) {
        output_.assign(static_cast<size_t>(pcm_->bit_count), 0);
        if (multiple_rows() || repair_each_member_) {
            repair_hard_scratch_.assign(static_cast<size_t>(pcm_->bit_count), 0U);
        }
        if (repair_each_member_) {
            repair_best_scratch_.assign(static_cast<size_t>(pcm_->bit_count), 0U);
        }
    }
    // The options' `backend=` cap reaches every object this decoder owns at
    // construction, as a later set_backend_request would: the ensemble has
    // already validated and prepared under it, and this configures the
    // one-member bypass's direct pipeline.
    if (ensemble_options_.backend_forced) {
        set_backend_request(runtime::backend_name(ensemble_options_.backend_cap));
    }
}

template <class Family>
EnsemblePipelineCore<Family>::EnsemblePipelineCore(
    const EnsemblePipelineCore& src,
    CloneTag)
    : graph_storage_(src.graph_storage_),
      pcm_(&graph_storage_->pcm()),
      members_(src.members_),
      ensemble_options_(src.ensemble_options_),
      repair_options_(src.repair_options_),
      logical_pcm_(src.logical_pcm_),
      logical_enabled_(src.logical_enabled_),
      logical_only_(src.logical_only_),
      repair_each_member_(src.repair_each_member_),
      tail_solver_(src.tail_solver_) {
    // Only a multi-member owner builds stage-one clones; the one-member
    // bypass runs every route on its own maintained pipeline.
    assert(src.ensemble_ && !src.direct_pipeline_);
    ensemble_ = std::unique_ptr<SerialScheduleEnsemble<T>>(
        new SerialScheduleEnsemble<T>(
            *src.ensemble_,
            typename SerialScheduleEnsemble<T>::CloneTag{}));
    // A worker clone owns its own counters record; the parent adopts the
    // backend provenance it wrote once the stage-one region closes.
    //
    // Stage one only. A worker clone runs BP and nothing else: the solver
    // and its LLR/hard scratch are absent, because repair
    // happens on the parent's one repair pool. A solver per stage-one
    // clone would be a second pool that no probe reports and no cap bounds,
    // with the elimination storage of a whole solver for every worker.
    output_.assign(static_cast<size_t>(pcm_->bit_count), 0);
    if (logical_enabled_) {
        logical_output_.assign(
            static_cast<size_t>(logical_pcm_.check_count), 0);
    }
}

template <class Family>
bool EnsemblePipelineCore<Family>::validate_syndrome(
    detail::SyndromeView syndrome) const {
    // One walk, both answers; the single-shot entries carry the "is it all
    // zero?" half into the decode. See syndrome_detail::validate.
    return syndrome_detail::validate(syndrome, pcm_->check_count);
}

#ifndef NDEBUG
template <class Family>
void EnsemblePipelineCore<Family>::verify_correction(
    detail::SyndromeView syndrome,
    detail::SyndromeView correction) const {
    detail::verify_correction(
        *pcm_, syndrome, correction, Family::kUnsatisfiedReason);
}
#endif

template <class Family>
void EnsemblePipelineCore<Family>::reset_last_state() {
    last_converged_ = false;
    last_bp_converged_ = false;
    last_used_repair_ = false;
    last_iterations_ = 0;
    last_selected_member_ = -1;
    last_selected_axis_ = members_.front().axis;
    last_candidate_count_ = 0;
    reset_repair_witnesses();
    // A single shot activates slots only for distinct repair rows.
    repair_pool_.deactivate();
}

template <class Family>
const std::vector<uint8_t>&
EnsemblePipelineCore<Family>::run_direct_prevalidated(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state,
    bool want_logical) {
    // Cleared before the maintained call, so a throw from inside the bypass
    // leaves this wrapper reporting this shot (nothing attempted yet)
    // and nothing of the previous shot on this clone.
    reset_last_state();
    direct_counters_ = {};
    // The maintained M=1 pipeline owns the same tail as the ensemble adapter.
    // Pass this wrapper's resolved tail policy explicitly so its public
    // environment default cannot override Serial/Auto, and so
    // Parallel reaches a cluster tail's team. A family without a
    // cluster tail offers its bypass nothing.
    const int cluster_budget =
        Family::kClusterTail ? tail_solve_budget(0) : 1;
#ifdef _OPENMP
    const bool entered_from_outer_region =
        Family::kClusterTail && omp_get_level() > 0;
#else
    const bool entered_from_outer_region = false;
#endif
    // Publish a route decline even when the maintained solve throws: its
    // invocation mark is written before the solve, so this scope exit can
    // distinguish a real tail attempt from a BP-success call. A granted
    // level-zero route may still choose not to open a team on a small shot;
    // that is a work-gate result and has no decline reason. Without a cluster
    // tail the bypass owns no ensemble tail, and a Parallel request that
    // reached a solve says exactly that.
    auto publish_direct_decline = detail::ScopeExit(
        [this, cluster_budget, entered_from_outer_region]() noexcept {
            if constexpr (Family::kClusterTail) {
                if (repair_invocations_ == 0U || cluster_budget == 1) {
                    return;
                }
                if (entered_from_outer_region) {
                    tail_solver_decline_reason_ =
                        detail::kTailSolverNestedReason;
                } else if (!Adapter::has_cluster_parallel_solve()) {
                    tail_solver_decline_reason_ =
                        Adapter::cluster_parallel_absent_reason();
                } else if (!direct_pipeline_
                                ->last_cluster_budget_granted()) {
                    tail_solver_decline_reason_ =
                        detail::kTailSolverWorkerBudgetReason;
                }
            } else {
                static_cast<void>(cluster_budget);
                static_cast<void>(entered_from_outer_region);
                if (tail_solver_ == SerialEnsembleTailSolver::Parallel &&
                    repair_invocations_ != 0U) {
                    tail_solver_decline_reason_ =
                        detail::kTailSolverBypassReason;
                }
            }
        });

    // The M = 1 bypass is one BP+repair call, so the stage
    // boundary is inside the maintained pipeline.
    const bool timed = ensemble_options_.collect_statistics;
    // The maintained bypass marks the attempt on its own repair stage, before
    // the solve, straight into this wrapper's counter. Copying a count out
    // after the call returned read zero for the one shot the contract exists
    // for: the shot whose solve raised.
    const auto& result = direct_pipeline_->decode_prevalidated(
        syndrome, state == ensemble_detail::ShotSyndromeState::Nonzero,
        want_logical, &repair_invocations_, cluster_budget);
    // Publish wrapper state only after the maintained bypass returns.
    if (timed &&
        ensemble_options_.simd_mode ==
            SerialEnsembleSimdMode::Auto) {
        direct_counters_.auto_fallback_reason =
            ensemble_detail::kSingleShotAutoReason;
    }
    last_converged_ = direct_pipeline_->last_converged();
    last_bp_converged_ = direct_pipeline_->last_converged_bp();
    last_used_repair_ = !last_bp_converged_;
    last_iterations_ = direct_pipeline_->last_iters();
    // Iteration zero is the algebraic zero-syndrome fast path; no maintained
    // BP executor ran, so the reset Scalar/W1 provenance is already exact.
    if (last_iterations_ != 0) {
        ensemble_detail::publish_maintained_single_shot_backend(
            direct_counters_, *direct_pipeline_, members_.front().axis);
    }
    last_selected_member_ = last_bp_converged_ ? 0 : -1;
    last_selected_axis_ = members_.front().axis;
    last_candidate_count_ = last_bp_converged_ ? 1 : 0;
    // The counter is not recomputed here: the bypass already wrote it before
    // its solve, which is the only placement that survives a raising solve.
    // On this (returned normally) path the two agree by construction.
    assert(repair_invocations_ == (last_used_repair_ ? 1U : 0U));
    return result;
}

template <class Family>
bool EnsemblePipelineCore<Family>::can_share_rows() const noexcept {
#ifdef _OPENMP
    if (omp_get_level() != 0) return false;
#endif
    return tail_solver_ == SerialEnsembleTailSolver::Auto && repair_scratch() &&
           ensemble_->member_team_granted_ > 1 &&
           ensemble_->member_team_serves(1);
}

// A single failed shot. The physical and logical entries make the same
// selection. Only a logical call with just one repair can project directly.
template <class Family>
template <typename Mark>
bool EnsemblePipelineCore<Family>::repair_one(detail::SyndromeView syndrome, bool logical,
                                              std::span<uint8_t> result, int budget, Mark&& mark) {
    const auto& aggregate = ensemble_->last_aggregate_llrs();
    if (budget != 1 && !Adapter::has_cluster_parallel_solve()) {
        tail_solver_decline_reason_ = Adapter::cluster_parallel_absent_reason();
    }
    const RefineShot refine_shot(*repair_);
#ifdef _OPENMP
    const bool nested = omp_get_level() > 0;
#else
    const bool nested = false;
#endif
    const auto publish = detail::ScopeExit([this, nested]() noexcept { publish_tail_solver_decline(nested); });
    if (logical && !repair_scratch()) {
        mark();
        const auto& prediction = repair_->solve_logical(syndrome, aggregate, budget);
        std::copy(prediction.begin(), prediction.end(), result.begin());
        return repair_->last_satisfied();
    }

    const auto out = logical ? std::span<uint8_t>(repair_hard_scratch_) : result;
    bool satisfied;
    if (repair_scratch()) {
        const DistinctRepairRows<T> distinct(aggregate, ensemble_->last_further_rows_llrs());
        // Reuse the same admitted slots for both sets of rows. Every
        // clone uses the batch pool's cap, byte budget and retention.
        std::array<Adapter*, kMaxRepairTeam - 1> extra{};
        const size_t count = repair_each_member_ ? std::max(distinct.count, members_.size()) : distinct.count;
        int admitted = 0;
        if (count > 1 && can_share_rows()) {
            const int target = repair_pool_.target(std::min(count, kMaxRepairTeam) - 1,
                                                   ensemble_->member_team_granted_ - 1);
            admitted = prepare_repair_workers(target, true);
            for (size_t i = 0; i < static_cast<size_t>(admitted); ++i)
                extra[i] = &repair_pool_[i].repair;
        }
        const RepairSlots<Adapter> slots{{extra.data(), static_cast<size_t>(admitted)},
                                         ensemble_->member_team_granted_};
        // These slots start with zero counts. Fold them into this shot
        // before RefineShot closes it, including when a solve throws.
        const auto fold = detail::ScopeExit([&]() noexcept {
            if constexpr (kRefines) {
                for (auto* slot : slots.extra) {
                    repair_->refine_totals().add(slot->refine_totals());
                    slot->reset_refine_totals();
                }
            }
        });
        mark();
        satisfied = detail::solve_best_of_rows(
            *repair_, *ensemble_, syndrome, distinct, budget, mark, out, slots);
        if (repair_each_member_) {
            const size_t bits = static_cast<size_t>(pcm_->bit_count);
            satisfied = detail::solve_each_member(
                *repair_, *ensemble_, syndrome,
                [&](size_t member) {
                    return std::span<const T>(ensemble_->member_repair_row(member), bits);
                },
                budget, satisfied, mark, out, repair_best_scratch_, slots);
        }
    } else {
        mark();
        const auto& kept = repair_->solve(syndrome, aggregate, budget);
        satisfied = repair_->last_satisfied();
        std::copy(kept.begin(), kept.end(), out.begin());
    }
    if (logical) compute_logical_observables_into(logical_pcm_, out, result);
    return satisfied;
}

template <class Family>
const std::vector<uint8_t>&
EnsemblePipelineCore<Family>::run_physical_prevalidated(
    detail::SyndromeView syndrome,
    ensemble_detail::ShotSyndromeState state) {
    const runtime::CallBudgetScope budget_scope;
    if (direct_pipeline_) {
        return run_direct_prevalidated(syndrome, state, false);
    }
    prepare_physical_repair();

    reset_last_state();
    const auto& bp_correction =
        ensemble_->decode_prevalidated(
            syndrome,
            ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly,
            state);
    last_bp_converged_ = ensemble_->last_converged();
    last_iterations_ = ensemble_->last_iters();
    last_selected_member_ = ensemble_->last_selected_member();
    last_selected_axis_ = ensemble_->last_selected_axis();
    last_candidate_count_ = ensemble_->last_candidate_count();
    if (last_bp_converged_) {
        {
            std::copy(bp_correction.begin(), bp_correction.end(),
                      output_.begin());
        }
        last_converged_ = true;
    } else {
        last_converged_ = repair_one(syndrome, false, output_, tail_solve_budget(0), [this] {
            ++repair_invocations_;
            last_used_repair_ = true;
        });
    }
#ifndef NDEBUG
    if (last_converged_) {
        verify_correction(syndrome, output_);
    }
#endif
    return output_;
}

template <class Family>
const std::vector<uint8_t>& EnsemblePipelineCore<Family>::decode(
    const std::vector<uint8_t>& syndrome) {
    if (&syndrome == &output_) {
        // The caller handed back the row this owner published, which the
        // repair overwrites before its last read: decode an owned copy.
        const std::vector<uint8_t> target(syndrome);
        return decode(target);
    }
    // Preflight can reject before a route resets; see batch_decode_flat().
    reset_repair_witnesses();
    const ensemble_detail::ShotSyndromeState state =
        validate_syndrome(syndrome)
            ? ensemble_detail::ShotSyndromeState::Nonzero
            : ensemble_detail::ShotSyndromeState::Zero;
    // The entry transition (see
    // SerialScheduleEnsemble::release_priced_simd_scratch): validated,
    // and nothing of this call is allocated yet. A repair pipeline reaches the
    // cross-shot backend through the ensemble it owns, so its own entries are
    // entry paths to that scratch and hand back a team an earlier batch left
    // resident before this call grows anything.
    release_priced_simd_scratch();
    return run_physical_prevalidated(syndrome, state);
}

template <class Family>
const std::vector<uint8_t>& EnsemblePipelineCore<Family>::decode_logical(
    const std::vector<uint8_t>& syndrome) {
    // Preflight can reject before a route resets; see batch_decode_flat().
    reset_repair_witnesses();
    if (!logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    const ensemble_detail::ShotSyndromeState state =
        validate_syndrome(syndrome)
            ? ensemble_detail::ShotSyndromeState::Nonzero
            : ensemble_detail::ShotSyndromeState::Zero;
    // The entry transition; see decode() above.
    release_priced_simd_scratch();
    const runtime::CallBudgetScope budget_scope;
    if (direct_pipeline_) {
        return run_direct_prevalidated(syndrome, state, true);
    }

    reset_last_state();
    ensemble_->decode_prevalidated(
        syndrome, ensemble_detail::PhysicalOutputMaterialisation::None,
        state);
    last_bp_converged_ = ensemble_->last_converged();
    last_iterations_ = ensemble_->last_iters();
    last_selected_member_ = ensemble_->last_selected_member();
    last_selected_axis_ = ensemble_->last_selected_axis();
    last_candidate_count_ = ensemble_->last_candidate_count();
    if (last_bp_converged_) {
        ensemble_->publish_selected_logical(
            static_cast<size_t>(last_selected_member_),
            detail::MutableRowView(logical_output_));
        last_converged_ = true;
    } else {
        last_converged_ = repair_one(syndrome, true, logical_output_, tail_solve_budget(0), [this] {
            ++repair_invocations_;
            last_used_repair_ = true;
        });
    }
    return logical_output_;
}

template <class Family>
void EnsemblePipelineCore<Family>::set_logical_observables(
    const PCM& logical_pcm,
    bool enable_logical_only) {
    PCM canonical(logical_pcm.check_count, logical_pcm.bit_count,
                  logical_pcm.csr_ptr, logical_pcm.csr_ind);
    if (canonical.bit_count != pcm_->bit_count) {
        LDPC_THROW("logical observable bit_count does not match decoder");
    }
    if (canonical.check_count == 0) {
        clear_logical_observables();
        return;
    }
    // Prepare, then commit: the output row is allocated first, each stage's
    // setter is strongly exception-safe, and a repair solver that refuses
    // restores the ensemble's previous matrix (this pipeline's own record of
    // it), so a failure leaves the three in agreement. The restore runs the
    // ensemble's allocating setter: an allocation failure inside it propagates
    // with the ensemble on the new matrix, and the caller must set it again.
    if (direct_pipeline_) {
        direct_pipeline_->set_logical_observables(canonical, enable_logical_only);
    } else {
        const auto rows = static_cast<size_t>(canonical.check_count);
        std::vector<uint8_t> grown;  // grow-only, as an assign keeps the row
        if (logical_output_.capacity() < rows) grown.assign(rows, 0);
        ensemble_->set_logical_observables(canonical, enable_logical_only);
        // Null on a stage-one clone, which owns no solver.
        if (repair_) {
            try {
                repair_->set_logical_observables(canonical, enable_logical_only);
            } catch (...) {
                if (logical_enabled_) {
                    ensemble_->set_logical_observables(logical_pcm_, logical_only_);
                } else {
                    ensemble_->clear_logical_observables();
                }
                throw;
            }
        }
        if (grown.empty()) logical_output_.assign(rows, 0); else logical_output_.swap(grown);
    }
    logical_pcm_ = std::move(canonical);
    logical_enabled_ = true;
    logical_only_ = enable_logical_only;
    invalidate_worker_caches();
}

template <class Family>
void EnsemblePipelineCore<Family>::clear_logical_observables() {
    logical_pcm_ = PCM();
    logical_enabled_ = false;
    logical_only_ = false;
    logical_output_.clear();
    if (direct_pipeline_) {
        direct_pipeline_->clear_logical_observables();
    } else {
        ensemble_->clear_logical_observables();
        if (repair_) {
            repair_->clear_logical_observables();
        }
    }
    invalidate_worker_caches();
}

template <class Family>
void EnsemblePipelineCore<Family>::set_logical_only(bool enabled) {
    // The repair solver's staging is the one step that can fail (it restores
    // a byte row), so it runs first and a failure changes no stage.
    if (direct_pipeline_) {
        direct_pipeline_->set_logical_only(enabled);
    } else {
        if (repair_) {
            repair_->set_logical_only(enabled);
        }
        ensemble_->set_logical_only(enabled);
    }
    logical_only_ = enabled;
    invalidate_worker_caches();
}

template <class Family>
void EnsemblePipelineCore<Family>::invalidate_worker_caches() {
    // A reconfiguration is one of the two events that may release a pool:
    // a retained clone carries the old observable configuration and would
    // answer the next batch with it. An ordinary smaller or zero-failure call
    // may not; see decoders/core/detail/pool_rule.hpp.
    tls_pool_.clear();
    repair_pool_.clear();
    repair_peak_active_ = 0;
}

template <class Family>
int EnsemblePipelineCore<Family>::resolve_thread_count(int requested) const {
#ifdef _OPENMP
    // The nesting rule, applied to the whole pipeline call: see
    // SerialScheduleEnsemble::resolve_thread_count(). A configured
    // AsyncMemberCohort that arrives at any non-zero OpenMP nesting level
    // resolves to one worker for every region of this call (stage one,
    // stage two and
    // the ensemble underneath), so no construct of the call opens a nested
    // team whatever the process nesting policy is.
    if (ensemble_options_.execution_policy ==
            SerialEnsembleExecutionPolicy::AsyncMemberCohort &&
        omp_get_level() > 0) {
        return 1;
    }
#endif
    // The shared resolver; the fallback names what a
    // build without OpenMP does with an explicit request.
    return batch_detail::resolve_thread_count<
        batch_detail::SerialThreadFallback::ForceSingle>(requested);
}

template <class Family>
int EnsemblePipelineCore<Family>::prepare_tls(int thread_count) {
    // The pool rule: a batch of one shot after a batch of eight retains the
    // seven BP clones it does not use, and the next batch of eight reuses
    // them.
    const int active = tls_pool_.activate(
        tls_pool_.target(static_cast<size_t>(thread_count), thread_count),
        [&](int) {
            return std::unique_ptr<Owner>(new Owner(owner(), CloneTag{}));
        });
    for (const auto& worker : tls_pool_.active_slots()) worker->ensemble_->follow_channel(*ensemble_);
    return active;
}

// The one place a repair solver clone is constructed. Grow-only: a call that
// needs fewer workers than the pool already holds constructs nothing and
// destroys nothing, and a call that needs more appends only the affordable
// difference. The activated prefix is this call's; slots beyond it are inert.
template <class Family>
int EnsemblePipelineCore<Family>::prepare_repair_workers(int worker_count, bool owner_works) {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t heap_ceiling = RepairWorkerSlot::heap_byte_ceiling(
        *repair_, bits, multiple_rows(), repair_each_member_);
    size_t budget = 0;
    const int admitted = repair_pool_.activate_with_resolved_budget(
        worker_count, repair_options_.repair_pool_budget_bytes,
        heap_ceiling, [&](int) {
            return std::make_unique<RepairWorkerSlot>(
                repair_->clone_for_worker(), bits, multiple_rows(),
                repair_each_member_);
        }, &budget);
    // A stage the budget narrowed records it (zero slots: the owner repairs
    // alone); the call's batch entry cleared the record, so the last
    // narrowed stage of the call is the one published.
    if (const auto record = runtime::team_narrowing(
            worker_count + int(owner_works), std::max(admitted + int(owner_works), 1),
            decltype(repair_pool_)::complete_slot_byte_ceiling(heap_ceiling), budget);
        record.reason) {
        last_batch_team_narrowing_ = record;
    }
    // The call's figures over every stage it repairs in: the widest prefix a
    // stage activated, and the sentence of any stage the budget declined.
    repair_peak_active_ = std::max(repair_peak_active_, admitted);
    if (admitted < worker_count) {
        postprocess_budget_decline_reason_ =
            runtime::kExpensiveWorkerPoolBudgetDeclineReason;
    }
    return admitted;
}

template <class Family>
uint64_t EnsemblePipelineCore<Family>::postprocess_retained_bytes() const noexcept {
    if (!ensemble_options_.collect_statistics) {
        return 0U;
    }
    // A nested batch's flat blocks are call-local and released with
    // the call, so there is nothing of theirs left to count here.
    size_t bytes = repair_pool_.retained_bytes();
    const auto add_retained = [&bytes](size_t retained) noexcept {
        bytes = detail::retained_ceiling_add(bytes, retained);
    };
    // The per-shot failure flags, released with each call.
    add_retained(batch_failed_.capacity());
    // The single-shot repair borrows its aggregate LLR row and retains no
    // copy. Every pooled solver's actual grow-only elimination state is counted;
    // immutable graph/matrix state shared by all clones is not.
    if (repair_) {
        // The configured owner is outside the additional-pool byte budget
        // and is reported separately here. It is also the serial fallback
        // when one complete extra slot cannot fit.
        add_retained(repair_->retained_bytes());
        add_retained(repair_hard_scratch_.capacity());
        add_retained(repair_best_scratch_.capacity());
    }
    return static_cast<uint64_t>(bytes);
}

template <class Family>
void EnsemblePipelineCore<Family>::record_satisfaction(size_t shot, bool satisfied) {
    batch_satisfaction_.record(shot, satisfied);
    if (!satisfied && !batch_satisfaction_.allow_unresolved) LDPC_THROW(Family::kBatchUnsatisfiedReason);
}

template <class Family>
void EnsemblePipelineCore<Family>::run_postprocess_stage(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    const std::vector<size_t>& failure_shots,
    std::span<const T> aggregate_llrs,
    int thread_count,
    bool want_logical,
    std::vector<uint8_t>* out_used_repair,
    int solve_thread_budget) {
    const RepairPool pool{this};
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    // A failed shot's staged row: the aggregate, then a resolved 'both''s
    // further rows, then under repair_each_member every member's row.
    const size_t width = staged_row_width();
    // The invocation count, solve clock and tail witness are the call's: its
    // route resets them once, so every stage a call runs (a scalar call
    // repairs each bound of staged failures as it fills) adds to them.
    batch_repair_invoked_.assign(failure_shots.size(), uint8_t{0});
    if (width != 0 &&
        failure_shots.size() > std::numeric_limits<size_t>::max() / width) {
        LDPC_THROW(detail::kFailureAggregateOverflowReason);
    }
    if (aggregate_llrs.size() != failure_shots.size() * width) {
        LDPC_THROW(detail::kFailureAggregateCountReason);
    }
    // Where the call's remaining parallelism goes. This stage spreads shots
    // over workers when there is useful shot-level work. A one-shot,
    // one-worker stage runs directly outside OpenMP, so the width can instead
    // be handed to that solve and spent across the shot's own clusters.
    // Multi-worker stages own their OpenMP region; a solve reached from one
    // therefore cannot open a nested cluster team.
    //
    // Anything but one is a budget worth handing over: above one is an
    // explicit width, and zero says the caller stated none and the solver is
    // to resolve one itself. Either is refused unless this really is the
    // single failed shot the stage has left, and a refusal says so.
    if (failure_shots.empty()) {
        // Zero failures: no solve, no active worker, and the pool is retained
        // exactly as it stands. The per-call output, invocation and exception
        // state above and below is cleared; the storage stays. A call
        // whose earlier stages solved keeps the workers they activated.
        if (repair_invocations_ == 0U) {
            repair_pool_.deactivate();
        }
        return;
    }
    // After the zero-failure return: a call in which BP proved
    // every shot asked no solve for anything, so there is no request to
    // decline and the reason stays empty. It is a
    // per-call fact about solves that ran.
    const bool wants_team = solve_thread_budget != 1;
    const int shot_budget =
        (wants_team && failure_shots.size() == 1) ? solve_thread_budget : 1;
    // min(cap, resolved_threads, failed_shots).
    // Excess failures reuse this prefix.
    const int worker_count = pool.prepare(
        repair_pool_.target(failure_shots.size(), thread_count));
#ifdef _OPENMP
    const bool entered_from_outer_region = omp_get_level() > 0;
#else
    const bool entered_from_outer_region = false;
#endif
    const bool stage_team_owns_parallelism =
        wants_team && shot_budget == 1 && worker_count > 1;
    // A request this stage cannot spend: the shot-count rule refused it, or
    // the solver has no cluster-parallel entry to spend it on at all.
    const char* shape_decline_reason = nullptr;
    if (wants_team &&
        (shot_budget == 1 || !Adapter::has_cluster_parallel_solve())) {
        if (!Adapter::has_cluster_parallel_solve()) {
            shape_decline_reason = Adapter::cluster_parallel_absent_reason();
        } else if (stage_team_owns_parallelism ||
                   entered_from_outer_region) {
            shape_decline_reason = detail::kTailSolverNestedReason;
        } else {
            shape_decline_reason = detail::kTailSolverWorkerBudgetReason;
        }
    }
    const auto publish_tail_decline = detail::ScopeExit(
        [this, entered_from_outer_region,
         shape_decline_reason]() noexcept {
            // A call that failed while preparing its pool made no solve
            // request. Only an attempt mark may publish a shape decline.
            if (repair_invocations_ != 0U &&
                tail_solver_decline_reason_ == nullptr &&
                shape_decline_reason != nullptr) {
                tail_solver_decline_reason_ = shape_decline_reason;
            }
            publish_tail_solver_decline(entered_from_outer_region);
        });
    detail::BatchShotFailure failure;
    detail::run_failure_stage(
        failure_shots.size(), worker_count, thread_count, failure,
        batch_repair_invoked_, repair_invocations_,
        [&](size_t failure_index, int thread) {
            const size_t shot = failure_shots[failure_index];
            const PostprocessWorker worker = pool.worker(thread);
            // The compact failure block is immutable for this whole captured
            // stage, so each worker can lend its disjoint row directly to the
            // solver.
            const std::span<const T> aggregate_row =
                std::span<const T>(aggregate_llrs).subspan(
                    failure_index * width, bits);
            auto& decoder = *worker.repair;
            const RefineShot refine_shot(decoder);
            // Marked before the solve, so a solve that throws is still
            // counted as the one attempt this shot is allowed. The public
            // used flag is published from this same mark when the route
            // asked for it, so the flag and the counter can never disagree:
            // both exist only once the pool is built and the solve is about
            // to run.
            batch_repair_invoked_[failure_index] = 1;
            if (out_used_repair != nullptr) {
                (*out_used_repair)[shot] = 1;
            }
            const std::vector<uint8_t>* delta = nullptr;
            bool satisfied = false;
            if (multiple_rows() || repair_each_member_) {
                // Physical solves; a logical row projects the kept one.
                const std::span<uint8_t> kept =
                    want_logical ? std::span<uint8_t>(*worker.hard)
                                 : out.row(shot);
                if (multiple_rows()) {
                    satisfied = detail::solve_best_of_rows(
                        decoder, *ensemble_, syndromes.row(shot),
                        DistinctRepairRows<T>(aggregate_row, std::span<const T>(aggregate_llrs).subspan(
                            failure_index * width + bits, ensemble_->handoff_width() - bits)),
                        shot_budget,
                        [&] { ++batch_repair_invoked_[failure_index]; }, kept);
                } else {
                    const auto& first = decoder.solve(syndromes.row(shot), aggregate_row,
                                                      shot_budget);
                    std::copy(first.begin(), first.end(), kept.begin());
                    satisfied = decoder.last_satisfied();
                }
                if (repair_each_member_) {
                    const size_t members_offset =
                        ensemble_->handoff_width();
                    satisfied = detail::solve_each_member(
                        decoder, *ensemble_, syndromes.row(shot),
                        [&](size_t member) {
                            return std::span<const T>(aggregate_llrs).subspan(
                                failure_index * width + members_offset + member * bits, bits);
                        },
                        shot_budget, satisfied,
                        [&] { ++batch_repair_invoked_[failure_index]; }, kept,
                        *worker.best);
                }
                if (want_logical) {
                    compute_logical_observables_into(logical_pcm_, kept,
                                                     out.row(shot));
                }
            } else {
                if (want_logical) {
                    delta = &decoder.solve_logical(
                        syndromes.row(shot), aggregate_row, shot_budget);
                } else {
                    delta = &decoder.solve(syndromes.row(shot), aggregate_row,
                                           shot_budget);
                }
                std::copy(delta->begin(), delta->end(),
                          out.row(shot).begin());
            }
            if (delta != nullptr) {
                satisfied = decoder.last_satisfied();
            }
            record_satisfaction(shot, satisfied);
#ifndef NDEBUG
            if (satisfied && !want_logical) {
                verify_correction(syndromes.row(shot), out.row(shot));
            }
#endif
        });
}

// Who solves the tail, resolved once for every route of this pipeline. `Serial` and `Auto` give a solve no team: the
// round that one would share out is shorter than the barrier behind it. `Parallel` gives one under any policy and on
// any route, and the routes below decline it where the solver's contract cannot spend it. The solver bounds the width
// by the physical cores.
//
// What cannot move: the bytes. The parallel tail solve is the serial tail
// solve with one round phase shared out, over the same clusters in the same
// order, so this decides a schedule and the counters and the decline reason
// are the only surfaces that can see it.
template <class Family>
int EnsemblePipelineCore<Family>::tail_solve_budget(int requested_threads) const {
    // An explicit request keeps its width: the member team's resolver returns one inside an outer region or without
    // OpenMP, and those are the declined requests that the solver must still see, to publish offered=1 and the reason.
    // The one-member bypass has a team to give only where its tail is a cluster solve.
    if (tail_solver_ != SerialEnsembleTailSolver::Parallel || (!ensemble_ && !Family::kClusterTail)) return 1;
    return std::max(0, requested_threads);
}

template <class Family>
void EnsemblePipelineCore<Family>::publish_tail_solver_decline(
    bool nested_context) noexcept {
    if (tail_solver_decline_reason_ != nullptr || direct_pipeline_) {
        return;
    }
    uint64_t offered = repair_ ? repair_->parallel_budgets_offered() : 0U;
    uint64_t granted = repair_ ? repair_->parallel_budgets_granted() : 0U;
    for (int slot = 0; slot < repair_pool_.constructed(); ++slot) {
        const auto& repair =
            repair_pool_[static_cast<size_t>(slot)].repair;
        offered += repair.parallel_budgets_offered();
        granted += repair.parallel_budgets_granted();
    }
    if (offered == 0U || granted != 0U) {
        return;
    }
    if (!Adapter::has_cluster_parallel_solve()) {
        tail_solver_decline_reason_ =
            Adapter::cluster_parallel_absent_reason();
    } else if (nested_context) {
        tail_solver_decline_reason_ = detail::kTailSolverNestedReason;
    } else {
        tail_solver_decline_reason_ = detail::kTailSolverWorkerBudgetReason;
    }
}

template <class Family>
void EnsemblePipelineCore<Family>::batch_decode_multi_simd(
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
    bool want_logical) {
    // This wrapper is a separate entry from the bare ensemble's batch driver,
    // so it asks the ensemble to prepare the route it selected. In particular,
    // an all-vertical Int16 set owns CSC/bit-order scratch that is
    // disjoint from both Float pointers below this abstraction boundary.
    ensemble_->ensure_selected_cross_shot_simd_prepared();
    // The driver repairs its staged pair each time it reaches the bound; this
    // last stage repairs what remains.
    auto repair_staged = [&] {
        repair_compact_failures(
            syndromes, out, out_used_repair, num_threads, want_logical,
            ensemble_->stream_team_width_);
    };
    ensemble_->batch_decode_horizontal_simd(
        syndromes, out, out_iters, out_bp_converged,
        out_selected_members, num_threads, want_logical,
        want_logical
            ? ensemble_detail::PhysicalOutputMaterialisation::None
            : ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly,
        span_target_tiles, floor_policy, packed_syndromes,
        /*publish_failed_logical_output=*/false,
        [](void* stage) { (*static_cast<decltype(repair_staged)*>(stage))(); },
        &repair_staged);
    repair_staged();
}

template <class Family>
void EnsemblePipelineCore<Family>::batch_decode_multi_int8(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    bool want_logical) {
    // Stage one is the whole-batch driver here: the int8 member
    // store's own engine decodes the chunk member-major and
    // leaves exactly the failure pair the repair stage below consumes. The
    // stage that follows is unchanged: same compacted inputs, same solve
    // budget.
    auto repair_staged = [&] {
        repair_compact_failures(
            syndromes, out, out_used_repair, num_threads, want_logical);
    };
    ensemble_->batch_decode_int8_member_major(
        syndromes, out, out_iters, out_bp_converged,
        out_selected_members, num_threads, want_logical,
        want_logical
            ? ensemble_detail::PhysicalOutputMaterialisation::None
            : ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly,
        /*collect_failures=*/true,
        /*publish_failed_logical_output=*/false,
        [](void* stage) { (*static_cast<decltype(repair_staged)*>(stage))(); },
        &repair_staged);
    repair_staged();
}

template <class Family>
void EnsemblePipelineCore<Family>::repair_compact_failures(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    bool want_logical,
    int stage_team_cap) {
    // The ensemble owns these compact buffers until its next decode. The
    // repair stage is synchronous and does not re-enter the ensemble, so
    // borrowing avoids a second [failure][bit] copy while preserving their
    // lifetime.
    const auto& failure_shots = ensemble_->simd_failure_shots_;
    const auto& aggregate_llrs = ensemble_->batch_aggregate_llrs_;
    // Never reached under repair_each_member: those routes decline (cross-shot
    // tiles) or are refused (integer stores) at construction.
    assert(!repair_each_member_);
    // batch_decode_multi() zeroed both flag rows for the call; a call repairs
    // its staged pair once per bound, so each stage only marks its own shots.
    for (size_t shot : failure_shots) {
        batch_failed_[shot] = 1;
        if (out_used_repair) {
            (*out_used_repair)[shot] = 1;
        }
    }
    // The stage's shot team opens no wider than the OpenMP team before it, so
    // the pool neither grows nor shrinks between the two; a one-worker team
    // before it opened no OpenMP team and caps nothing. The one-shot tail
    // budget below still reads the request.
    int stage_threads = resolve_thread_count(num_threads);
    if (stage_team_cap > 1) {
        stage_threads = std::min(stage_threads, stage_team_cap);
    }
    run_postprocess_stage(
        syndromes, out, failure_shots, aggregate_llrs,
        stage_threads, want_logical,
        nullptr, tail_solve_budget(num_threads));
}

// Stage one and the repair stage of one flat block. `kLogical` selects the
// output: physical rows, or logical rows projected from the selected member's
// packed hard decision (no physical correction matrix is materialised).
template <class Family>
template <bool kLogical>
void EnsemblePipelineCore<Family>::batch_decode_multi(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    // Physical rows keep converged members' corrections; logical rows read
    // the selected member's packed hard decision instead.
    constexpr auto kMaterialisation =
        kLogical ? ensemble_detail::PhysicalOutputMaterialisation::None
                 : ensemble_detail::PhysicalOutputMaterialisation::ConvergedOnly;
    if constexpr (!kLogical) prepare_physical_repair();
    const size_t batch_size = syndromes.shots;
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (bits != 0 &&
        batch_size > std::numeric_limits<size_t>::max() / bits) {
        LDPC_THROW(detail::kBatchAggregateOverflowReason);
    }
    // The zero the nested `out.assign(shots, vector(bits, 0))` performed, on
    // the flat block: a shot a raising batch never reached must read as
    // zeros. Stage one and the repair stage write every byte of every row,
    // so the block is zeroed only if the call raises.
    const detail::ZeroRowsOnUnwind zero_if_raised(out);
    clear_shot_lists(batch_size, out_iters, out_bp_converged, out_selected_members, out_used_repair);
    // The per-shot failure flags and every failure staging buffer (this
    // pipeline's and the ensemble's) are released with the call, so retained
    // bytes never scale with the shot count or a call's failures.
    const auto release_failed = detail::ScopeExit([this]() noexcept {
        std::vector<uint8_t>().swap(batch_failed_);
        std::vector<uint8_t>().swap(batch_repair_invoked_);
        std::vector<size_t>().swap(failure_shots_);
        std::vector<T>().swap(batch_aggregate_llrs_);
        ensemble_->release_failure_staging();
    });
    batch_failed_.assign(batch_size, 0);
    batch_aggregate_llrs_.clear();
    failure_shots_.clear();
    reset_repair_witnesses();
    ensemble_->counters_ = {};
    ensemble_->publish_classification_scans();
    if (batch_size == 0) {
        if (ensemble_options_.collect_statistics &&
            ensemble_options_.simd_mode ==
            SerialEnsembleSimdMode::Auto) {
            ensemble_->counters_.auto_fallback_reason =
                "the batch is empty";
        }
        // No shots, so no failures, so no active worker, and the pool a
        // previous fail-heavy call built is retained.
        repair_pool_.deactivate();
        return;
    }
    const runtime::CallBudgetScope budget_scope;
    if (ensemble_->member_team_in_turn(batch_size, num_threads)) {
        if (ensemble_options_.collect_statistics) {
            if (ensemble_options_.simd_mode ==
                SerialEnsembleSimdMode::Auto) {
                ensemble_->counters_.auto_fallback_reason =
                    ensemble_detail::kMemberTeamAutoReason;
            } else if (ensemble_options_.simd_mode ==
                           SerialEnsembleSimdMode::Force &&
                       !ensemble_->int16_messages()) {
                // The cohort's batch-one delegate under Force; see the bare
                // ensemble's batch route.
                ensemble_->counters_.auto_fallback_reason =
                    ensemble_simd::kForcedActiveLaneFloorReason;
            }
        }
        // The public pipeline batch entry already preflighted these shots.
        // Call the composed member-parallel body directly to retain the
        // requested thread count without repeating the ensemble batch
        // validation: the node-lane team when the gate admits the member set,
        // the scalar team when it does not. One entry point for every
        // PathParallelLatency caller, so the pipelines cannot drift away from
        // the bare ensemble's own batch route.
        // Each shot in turn, BP and then its one repair, exactly as the
        // one-row call runs it: a failed shot is repaired before the next
        // shot overwrites the ensemble's aggregate it hands over, so nothing
        // is staged beyond that one row. The invocation count, solve clock
        // and tail witness add up over the shots' stages.
        repair_pool_.deactivate();
        for (size_t shot = 0; shot < batch_size; ++shot) {
            ensemble_->run_path_parallel_shot(
                syndromes.row(shot), num_threads, kMaterialisation,
                SerialScheduleEnsemble<T>::shot_state(
                    ensemble_->shot_class_, shot));
            if (out_iters) {
                (*out_iters)[shot] = ensemble_->last_iterations_;
            }
            if (out_bp_converged) {
                (*out_bp_converged)[shot] =
                    ensemble_->last_converged_ ? 1U : 0U;
            }
            if (out_selected_members) {
                (*out_selected_members)[shot] =
                    ensemble_->last_selected_member_;
            }
            if (ensemble_->last_converged()) {
                if constexpr (kLogical) {
                    ensemble_->publish_selected_logical(
                        static_cast<size_t>(
                            ensemble_->last_selected_member_),
                        out.row(shot));
                } else {
#ifndef NDEBUG
                    verify_correction(syndromes.row(shot),
                                      ensemble_->output_);
#endif
                    std::copy(ensemble_->output_.begin(),
                              ensemble_->output_.end(),
                              out.row(shot).begin());
                }
                continue;
            }
            // One failed shot. Each solve is marked after pool growth,
            // before it starts, even if its solver throws. Sharing distinct
            // rows uses the same owner and pool as a single decode.
            batch_failed_[shot] = 1;
            const int budget = tail_solve_budget(num_threads);
            if (can_share_rows()) {
                const bool satisfied = repair_one(
                    syndromes.row(shot), kLogical, out.row(shot), budget, [&] {
                        ++repair_invocations_;
                        if (out_used_repair) (*out_used_repair)[shot] = 1;
                    });
                record_satisfaction(shot, satisfied);
#ifndef NDEBUG
                if (satisfied && !kLogical) verify_correction(syndromes.row(shot), out.row(shot));
#endif
                continue;
            }
            failure_shots_.assign(size_t{1}, shot);
            run_postprocess_stage(
                syndromes, out, failure_shots_,
                detail::single_handoff_row(*ensemble_, batch_aggregate_llrs_,
                                           repair_each_member_), 1,
                kLogical, out_used_repair, budget);
        }
        return;
    }
    // The call's one memory reading, before any route is priced or grows.
    ensemble_->prepare_call_memory(syndromes.shots, num_threads);
    ensemble_simd::HorizontalAutoPolicyDecision auto_decision;
    if (ensemble_options_.simd_mode ==
        SerialEnsembleSimdMode::Auto) {
        auto_decision =
            ensemble_->horizontal_auto_decision(
                syndromes, num_threads, ensemble_->shot_class_);
        if (ensemble_options_.collect_statistics &&
            !auto_decision.adopt) {
            ensemble_->counters_.auto_fallback_reason =
                auto_decision.fallback_reason;
        }
    }
    // Force keeps its literal meaning for every call that can fill the
    // documented lane floor, and runs the scalar ensemble backend below it.
    const bool force_floor_fallback =
        ensemble_options_.simd_mode ==
            SerialEnsembleSimdMode::Force &&
        ensemble_->horizontal_force_below_active_lane_floor(
            ensemble_->shot_class_, ensemble_->resolve_thread_count(num_threads));
    if (force_floor_fallback &&
        ensemble_options_.collect_statistics) {
        ensemble_->counters_.auto_fallback_reason =
            ensemble_simd::kForcedActiveLaneFloorReason;
    }
    // Vertical Int16 has two disjoint shapes: a multi-shot cross-shot tile on
    // bit permutations/CSC, and the batch-one wave/scalar executor. Resolve
    // that shape before the generic Force branch so a vertical order can never
    // reach the horizontal check-order object.
    const bool vertical_int16 = ensemble_->vertical_int16_route();
    const bool vertical_int16_tile =
        ensemble_->vertical_int16_cross_shot_route(syndromes.shots);
    // The int8 member store's own engine, asked first. It is a whole-batch
    // driver, so it replaces stage one, and it
    // leaves the compacted failure pair the repair stage consumes. Asked
    // before the per-shot predicate below, because that predicate publishes a
    // decline by name and this route is not one.
    //
    // Asked after the float lane-floor question above,
    // which the bare ensemble asks after this one.
    //
    // The order moves no output and no route: the Force
    // branch below still reads what that question computes,
    // and the precision parity grid asserts that the
    // post-processor moves the BP route on none of its
    // rows, at every precision and on both axes.
    if (ensemble_->int8_batch_route(syndromes.shots,
                                    ensemble_->resolve_thread_count(num_threads))) {
        batch_decode_multi_int8(
            syndromes, out, out_iters, out_bp_converged,
            out_selected_members, out_used_repair, num_threads, kLogical);
        return;
    }
    // The int8 member store's own per-shot route; see
    // SerialScheduleEnsemble::pipeline_int8_per_shot_route(). Not a pure
    // predicate: under Force with statistics on it also publishes the decline
    // by name, so it is called exactly once per dispatch.
    const bool int8_per_shot = ensemble_->pipeline_int8_per_shot_route();
    // repair_each_member stages every member's row from the scalar member
    // decoders, so the cross-shot tile route (which keeps members in lanes)
    // declines; Force was refused at construction.
    if (repair_each_member_ && auto_decision.adopt) {
        auto_decision.adopt = false;
        if (ensemble_options_.collect_statistics) {
            ensemble_->counters_.auto_fallback_reason = detail::kRepairEachMemberAutoReason;
        }
    }
    const bool use_horizontal_simd =
        !int8_per_shot && (!vertical_int16 || vertical_int16_tile) &&
        ((ensemble_options_.simd_mode ==
              SerialEnsembleSimdMode::Force &&
          !force_floor_fallback) ||
         auto_decision.adopt);
    if (use_horizontal_simd) {
        batch_decode_multi_simd(
            syndromes, out, out_iters, out_bp_converged,
            out_selected_members, out_used_repair, num_threads,
            auto_decision.span_target_tiles,
            // The worker-floor escape is Force's; an adopted Auto call
            // executes the chunk its own mirror priced, which is BudgetLast.
            auto_decision.adopt
                ? ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast
                : ensemble_simd::HorizontalChunkFloorPolicy::WorkerFloor,
            packed_syndromes, kLogical);
        return;
    }
    std::string auto_fallback_reason =
        std::move(
            ensemble_->counters_.auto_fallback_reason);
    // The activated count: the pool rule may hold the
    // stage-one pool at the cap frozen when this decoder was configured, and
    // the parallel region below indexes the pool.
    const int thread_count = prepare_tls(std::min(
        resolve_thread_count(num_threads),
        static_cast<int>(batch_size)));
    for (auto& worker : active_workers()) {
        worker->ensemble_->counters_.selected_backend =
            SerialEnsembleBackend::Scalar;
        worker->ensemble_->counters_.selected_vector_width = 1;
        if (ensemble_options_.collect_statistics) {
            worker->ensemble_->counters_ = {};
        }
        // Batch owns the counter lifecycle. Keep this set even when detailed
        // statistics are disabled so trusted per-shot entries do not clear a
        // worker counter object on every shot.
        worker->ensemble_->accumulate_counters_ = true;
        // The node-lane object is a batch-one latency device, and the bare
        // ensemble gates it here too (see serial_ensemble_batch.tpp's worker
        // prep): without the gate a multi-shot pipeline batch would reach
        // this loop shot by shot and let every worker clone adopt the device
        // per shot, each building its own O(member_count x edge_count)
        // layouts (an unpriced per-worker allocation on the throughput
        // route). Clones are reused across calls, so this is rewritten every
        // batch and read at use time.
        worker->ensemble_->node_lane_allowed_ = batch_size == 1;
    }
    auto reset_counter_accumulation =
        detail::ScopeExit([this]() noexcept {
            for (auto& worker : active_workers()) {
                worker->ensemble_->accumulate_counters_ = false;
            }
        });

    // Each compacted failure receives its repair solves (the banner's rule);
    // its shot row takes the kept correction or its logical projection.
    const auto repair_staged = [&] {
        run_postprocess_stage(
            syndromes, out, failure_shots_, batch_aggregate_llrs_,
            thread_count, kLogical,
            nullptr, tail_solve_budget(num_threads));
    };
    // Stage one: BP only. The chunking, the captured parallel region, the
    // first-error rethrow and the stable ascending-shot compaction are the
    // shared driver's; only this per-shot body is the pipeline's. A chunk
    // holds as many shots as the call's flush bound F
    // (scalar_staging_flush_bytes(): min(256 MiB, A / 4) on a call that read
    // memory, which a call whose staging could exceed 64 MiB does here,
    // 256 MiB otherwise) holds hand-off rows, successful corrections stay in place, and no
    // [batch][bit] aggregate is allocated. A logical BP success copies the row that
    // SerialScheduleEnsemble staged for the selected member. The compact [failure][bit] block is repaired
    // before a chunk's failures would take it past F and whenever it reaches
    // F, so a call stages at most 2 max(F, r), r the row's bytes (that block
    // and one chunk, the one-row floor included) however many
    // of its shots fail; a stage-two error raised there ends the call before
    // the later chunks' stage one.
    const size_t flush_bytes = ensemble_->scalar_staging_flush_bytes(batch_size);
    detail::BatchShotFailure failure;
    detail::run_stage_one_chunks(
        batch_size, staged_row_width(), thread_count, failure,
        batch_failed_, failure_shots_, batch_aggregate_llrs_,
        [&](size_t shot, size_t local, int thread, T* staging) {
            auto& worker = tls_pool_[static_cast<size_t>(thread)];
            [[maybe_unused]] const auto& correction =
                worker.ensemble_->decode_prevalidated(
                    syndromes.row(shot), kMaterialisation,
                    SerialScheduleEnsemble<T>::shot_state(
                        ensemble_->shot_class_, shot));
            detail::publish_stage_one_shot(
                *worker.ensemble_, shot, local, staged_row_width(), out_iters,
                out_bp_converged, out_selected_members, out_used_repair,
                batch_failed_, staging, [&] {
                if constexpr (kLogical) {
                    worker.ensemble_->publish_selected_logical(
                        static_cast<size_t>(
                            worker.ensemble_->last_selected_member_),
                        out.row(shot));
                } else {
#ifndef NDEBUG
                    worker.verify_correction(syndromes.row(shot), correction);
#endif
                    std::copy(correction.begin(), correction.end(),
                              out.row(shot).begin());
                }
                }, repair_each_member_);
        },
        flush_bytes, repair_staged);
    for (auto& worker : active_workers()) {
        worker->ensemble_->accumulate_counters_ = false;
    }
    reset_counter_accumulation.release();
    ensemble_->counters_ = {};
    ensemble_->publish_classification_scans();
    // The executor half of the same route statement, and the reason when the
    // asynchronous cohort was configured and did not run. One shared
    // implementation on the ensemble; see publish_non_cross_shot_executor().
    ensemble_->publish_non_cross_shot_executor(
        thread_count, syndromes.shots, auto_fallback_reason);
    ensemble_->counters_.auto_fallback_reason =
        std::move(auto_fallback_reason);
    // The bare ensemble's own reducer, so the route publishes every counter
    // the bare ensemble's identical route does.
    if (ensemble_options_.collect_statistics) {
        for (const auto& worker : active_workers()) {
            merge_worker_counters(
                ensemble_->counters_, worker->ensemble_->counters_);
        }
        if (vertical_int16) {
            // The route the quantiser's telemetry would otherwise never
            // reach, for the bare ensemble's reason: the fixed-point
            // configuration counters are set, so the
            // reducer above cannot carry them up from a clone, and the loop
            // this tail closes is the only multi-shot route this family has.
            ensemble_->publish_fixed_point_configuration_counters();
        }
    }
    // The executed backend, below the Force floor as on every other call of
    // this loop (the bare ensemble's rule; see run_batch_flat()).
    for (const auto& worker : active_workers()) {
        adopt_worker_backend_provenance(
            ensemble_->counters_, worker->ensemble_->counters_);
    }

    // The failures staged since the last bound.
    repair_staged();
}

template <class Family>
void EnsemblePipelineCore<Family>::batch_decode_direct(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    bool want_logical) {
    const bool ordinary_result_only =
        out_bp_converged == nullptr &&
        out_selected_members == nullptr && out_used_repair == nullptr;
    // Cleared before the delegation: a call that raises must
    // publish this call's state. The maintained batch
    // interleaves BP and the repair per
    // shot in one parallel region, so it has no fallback-stage boundary of
    // its own to time, and this route's documented solve-seconds reading is
    // 0.0, including on the call that raises.
    direct_counters_ = {};
    reset_repair_witnesses();
    // The ordinary one-member result+iteration API delegates to the
    // maintained pipeline's flat batch entry.
    if (ordinary_result_only) {
        // The maintained pipeline is strict: an unsatisfiable batch raises.
        direct_pipeline_->batch_decode_counted_flat(
            syndromes, out, out_iters, num_threads, want_logical,
            &repair_invocations_,
            ensemble_detail::maintained_bypass_takes_native_batch(
                ensemble_options_.simd_mode, *direct_pipeline_),
            &direct_shot_class_, batch_satisfaction_);
        // A batch that ran every live shot on the BP stage's single-shot
        // route (a sub-width batch, or one whose every claim compacted below
        // the crossover) executed that route's object (the bare ensemble's
        // bypass rule).
        if (direct_pipeline_->last_flat_batch_per_shot_ && !members_.empty()) {
            ensemble_detail::publish_maintained_single_shot_backend(
                direct_counters_, *direct_pipeline_, members_.front().axis);
        } else {
            ensemble_detail::publish_maintained_flat_batch_backend(
                direct_counters_,
                direct_pipeline_->last_flat_batch_used_native_,
                direct_pipeline_->last_flat_batch_native_vector_bytes_,
                sizeof(T));
        }
    }
    if (ensemble_options_.collect_statistics &&
        ensemble_options_.simd_mode ==
            SerialEnsembleSimdMode::Auto) {
        direct_counters_.auto_fallback_reason =
            syndromes.empty()
                ? "the batch is empty"
                : "a one-member ensemble runs its plain decoder";
    }
    if (ordinary_result_only) {
        return;
    }

    // Diagnostic one-member calls requesting per-shot stage metadata run their
    // shots in order on this owner's own maintained pipeline. No stage-one
    // clone is built, so no repair solver exists beside the maintained
    // pipeline's own pool (the pool rule). The ordinary result+iterations API
    // above remains an exact maintained batch bypass.
    const size_t batch_size = syndromes.shots;
    const detail::ZeroRowsOnUnwind zero_if_raised(out);
    clear_shot_lists(batch_size, out_iters, out_bp_converged, out_selected_members, out_used_repair);
    const auto release_failed = detail::ScopeExit([this]() noexcept {
        std::vector<uint8_t>().swap(batch_failed_);
        std::vector<uint8_t>().swap(batch_repair_invoked_);
    });
    batch_failed_.assign(batch_size, 0);
    if (batch_size == 0) {
        repair_pool_.deactivate();
        return;
    }
#ifdef _OPENMP
    const bool entered_from_outer_region =
        Family::kClusterTail && omp_get_level() > 0;
#else
    const bool entered_from_outer_region = false;
#endif
    // With one diagnostic shot the call's requested width belongs to that
    // shot's solve. With more than one, each shot's solve stays serial, so
    // the request resolves to one worker per solve. Without a cluster tail
    // the bypass owns no ensemble tail and this route publishes nothing.
    const int cluster_budget =
        Family::kClusterTail
            ? tail_solve_budget(batch_size == 1U ? num_threads : 1)
            : 1;
    const bool wants_tail_team =
        Family::kClusterTail &&
        tail_solver_ == SerialEnsembleTailSolver::Parallel &&
        num_threads != 1;
    detail::BatchShotFailure failure;
    detail::run_captured_parallel_for(
        batch_size, 1, failure,
        [&](size_t shot, int) {
            // The maintained pipeline writes the mark before its solve, so it
            // is already set when the solve itself raises; read from a
            // ScopeExit so the mark survives every exit of the body.
            uint64_t attempts = 0;
            auto mark_attempt =
                detail::ScopeExit([this, &attempts, shot]() noexcept {
                    batch_failed_[shot] = attempts != 0U ? 1U : 0U;
                });
            const auto row = syndromes.row(shot);
            const auto& result = direct_pipeline_->decode_prevalidated(
                row, syndrome_detail::walk_row<false>(row.data(), row.size()),
                want_logical, &attempts, cluster_budget);
            const bool converged = direct_pipeline_->last_converged();
            if (!converged && !batch_satisfaction_.allow_unresolved) {
                LDPC_THROW(Family::kBatchUnsatisfiedReason);
            }
            std::copy(result.begin(), result.end(), out.row(shot).begin());
            batch_satisfaction_.record(shot, converged);
            const bool bp_converged = direct_pipeline_->last_converged_bp();
            if (out_iters) {
                (*out_iters)[shot] = direct_pipeline_->last_iters();
            }
            if (out_bp_converged) {
                (*out_bp_converged)[shot] = bp_converged ? 1U : 0U;
            }
            if (out_selected_members) {
                (*out_selected_members)[shot] = bp_converged ? 0 : -1;
            }
            if (out_used_repair) {
                (*out_used_repair)[shot] = bp_converged ? 0U : 1U;
            }
        });
    // Published before the rethrow, exactly like the multi-member stage two.
    repair_invocations_ = static_cast<uint64_t>(
        std::count(batch_failed_.begin(), batch_failed_.end(), uint8_t{1}));
    // A configured Parallel policy is not itself a request: if BP repaired
    // every row, no solve asked for a team and the per-call decline reason
    // stays empty. A one-shot call that was offered the team and not granted
    // it reads the maintained pipeline's own witness.
    if constexpr (Family::kClusterTail) {
        if (repair_invocations_ != 0U && wants_tail_team) {
            if (!Adapter::has_cluster_parallel_solve()) {
                tail_solver_decline_reason_ =
                    Adapter::cluster_parallel_absent_reason();
            } else if (entered_from_outer_region) {
                tail_solver_decline_reason_ = detail::kTailSolverNestedReason;
            } else if (batch_size > 1U ||
                       !direct_pipeline_->last_cluster_budget_granted()) {
                tail_solver_decline_reason_ =
                    detail::kTailSolverWorkerBudgetReason;
            }
        }
    }
    failure.rethrow_if_failed();
}

template <class Family>
void EnsemblePipelineCore<Family>::batch_decode(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_decodings,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    batch_decode_nested<false>(
        syndromes, out_decodings, out_iters, out_bp_converged,
        out_selected_members, out_used_repair, num_threads, packed_syndromes);
}

template <class Family>
void EnsemblePipelineCore<Family>::batch_decode_logical(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out_logicals,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    batch_decode_nested<true>(
        syndromes, out_logicals, out_iters, out_bp_converged,
        out_selected_members, out_used_repair, num_threads, packed_syndromes);
}

// The two nested entries' one body; `kLogical` selects the output rows.
template <class Family>
template <bool kLogical>
void EnsemblePipelineCore<Family>::batch_decode_nested(
    const std::vector<std::vector<uint8_t>>& syndromes,
    std::vector<std::vector<uint8_t>>& out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    const PackedSyndromeRows* packed_syndromes) {
    // Preflight can reject before a route resets; see batch_decode_flat().
    reset_repair_witnesses();
    batch_detail::reject_outer_alias(syndromes, out);
    batch_detail::reject_row_alias(syndromes, out_bp_converged);
    batch_detail::reject_row_alias(syndromes, out_used_repair);
    batch_detail::reject_row_alias(out, out_bp_converged);
    batch_detail::reject_row_alias(out, out_used_repair);
    batch_detail::reject_same_output_alias(
        out_iters, out_selected_members);
    batch_detail::reject_same_output_alias(
        out_bp_converged, out_used_repair);
    if constexpr (kLogical) {
        if (!logical_enabled_) {
            LDPC_THROW(kLogicalObservablesNotSetReason);
        }
    }
    // One validation, for both routes, before anything is allocated: the
    // maintained one-member batch receives a prevalidated block.
    validate_and_classify_batch(syndromes);
    if (!direct_pipeline_) {
        // The entry transition; see decode() above.
        release_priced_simd_scratch(syndromes.size(), num_threads);
    }
    // The one boundary flatten and the one boundary scatter of a
    // nested batch; a caller holding a contiguous block reaches
    // batch_decode_flat() and pays neither.
    // Both flat blocks are sized for this call and released with it, so a
    // large nested batch leaves nothing resident on the decoder object.
    detail::OwnedRows nested_input;
    detail::OwnedRows nested_output;
    detail::run_nested_batch(
        syndromes, out, static_cast<size_t>(pcm_->check_count),
        kLogical ? static_cast<size_t>(logical_pcm_.check_count)
                 : static_cast<size_t>(pcm_->bit_count),
        nested_input, nested_output,
        [&](detail::SyndromeRowsView flat_in,
            detail::MutableRowsView flat_out) {
            if (direct_pipeline_) {
                batch_decode_direct(
                    flat_in, flat_out, out_iters, out_bp_converged,
                    out_selected_members, out_used_repair, num_threads,
                    kLogical);
            } else {
                batch_decode_multi<kLogical>(
                    flat_in, flat_out, out_iters, out_bp_converged,
                    out_selected_members, out_used_repair, num_threads,
                    packed_syndromes);
            }
        });
}

// The private flat entry point; see decoders/core/detail/flat_rows.hpp. Same
// order of business as the two nested entry points, with the boundary
// conversions gone.
template <class Family>
void EnsemblePipelineCore<Family>::batch_decode_flat(
    detail::SyndromeRowsView syndromes,
    detail::MutableRowsView out,
    std::vector<int>* out_iters,
    std::vector<uint8_t>* out_bp_converged,
    std::vector<int>* out_selected_members,
    std::vector<uint8_t>* out_used_repair,
    int num_threads,
    bool want_logical,
    const PackedSyndromeRows* packed_syndromes,
    detail::BatchSatisfaction satisfaction) {
    // Preflight can reject before a route resets its work state. Publish only
    // repair attempts from this call, including to a composing window's catch.
    reset_repair_witnesses();
    batch_detail::reject_same_output_alias(
        out_iters, out_selected_members);
    batch_detail::reject_same_output_alias(
        out_bp_converged, out_used_repair);
    if (want_logical && !logical_enabled_) {
        LDPC_THROW(kLogicalObservablesNotSetReason);
    }
    syndrome_detail::reject_output_overlap(
        syndromes, out, "syndrome and output blocks must not overlap");
    {
        // The walk runs on the team the call's shots run on (team_validation.hpp,
        // the width is the team's). On the cross-shot route that is the stream
        // team, so the request goes through that team's SMT rule at its own
        // price. The price reads the active shots, which this walk is about to
        // count: every shot of the call stands in for them. The direct route
        // has no ensemble and walks at the request. The walk's answer does not
        // depend on its width.
        int walk_workers = syndromes.shots > 1 ? resolve_thread_count(num_threads) : 1;
        if (ensemble_ && walk_workers > 1) {
            walk_workers = std::min(
                walk_workers, ensemble_simd::horizontal_resolve_available_threads(
                                  walk_workers, ensemble_->cross_shot_worker_hot_bytes(
                                                    walk_workers, syndromes.shots)));
        }
        const syndrome_detail::WalkTeamScope walk_scope(walk_workers);
        validate_and_classify_batch(syndromes);
    }
    const size_t width =
        want_logical ? static_cast<size_t>(logical_pcm_.check_count)
                     : static_cast<size_t>(pcm_->bit_count);
    if (out.shots != syndromes.shots || out.width != width) {
        LDPC_THROW(detail::kFlatOutputShapeReason);
    }
    batch_satisfaction_ = satisfaction;
    auto clear_satisfaction = detail::ScopeExit([this]() noexcept {
        batch_satisfaction_ = {};
    });
    if (satisfaction.output && syndromes.shots != 0) {
        std::fill_n(satisfaction.output, syndromes.shots, uint8_t{1});
    }
    if (direct_pipeline_) {
        batch_decode_direct(
            syndromes, out, out_iters, out_bp_converged,
            out_selected_members, out_used_repair, num_threads, want_logical);
        return;
    }
    release_priced_simd_scratch(syndromes.shots, num_threads);
    if (want_logical) {
        batch_decode_multi<true>(
            syndromes, out, out_iters, out_bp_converged,
            out_selected_members, out_used_repair, num_threads,
            packed_syndromes);
    } else {
        batch_decode_multi<false>(
            syndromes, out, out_iters, out_bp_converged,
            out_selected_members, out_used_repair, num_threads,
            packed_syndromes);
    }
}

template <class Family>
int EnsemblePipelineCore<Family>::effective_distinct_schedules() const noexcept {
    return ensemble_ ? ensemble_->effective_distinct_schedules() : 1;
}

template <class Family>
int EnsemblePipelineCore<Family>::distinct_member_orders() const noexcept {
    return ensemble_ ? ensemble_->distinct_member_orders() : 1;
}

template <class Family>
int EnsemblePipelineCore<Family>::explicit_duplicate_count() const noexcept {
    return ensemble_ ? ensemble_->explicit_duplicate_count() : 0;
}

template <class Family>
const SerialEnsembleCounters&
EnsemblePipelineCore<Family>::ensemble_counters() const noexcept {
    return ensemble_ ? ensemble_->counters() : direct_counters_;
}

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_ENSEMBLE_PIPELINE_CORE_TPP
