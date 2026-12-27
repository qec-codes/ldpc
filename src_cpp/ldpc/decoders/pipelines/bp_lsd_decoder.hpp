// bp_lsd_decoder.hpp
//
// BpLsdDecoder<T>, BP with LSD-0 repair on the CPU. BP runs first. If it does
// not solve the shot, its posterior LLRs, or their round-minimum history when
// `llr_history` asks for it (the default is Final), go to LsdDecoder<T>.
//
// The pipeline itself is detail::MaintainedPipelineCore
// (detail/maintained_pipeline_core.hpp), shared with BpOsdDecoder. This file
// holds only what is LSD's own: `detail::BpLsdFamily<T>` names the solver, its
// options, its error messages and the three facts in which the two pipelines
// differ, and the class adds its constructors, its counter and its read-backs.
// No BP or LSD algorithm belongs here.

#ifndef LDPC_DECODERS_PIPELINES_BP_LSD_DECODER_HPP
#define LDPC_DECODERS_PIPELINES_BP_LSD_DECODER_HPP

#include <cstdint>
#include <utility>
#include <vector>

#include "../lsd/lsd_decoder.hpp"
#include "detail/maintained_pipeline_core.hpp"

namespace ldpc {

template <typename T>
class BpLsdDecoder;

namespace detail {

template <typename T>
struct EnsembleLsdFamily;

template <typename T>
struct BpLsdFamily {
    using Scalar = T;
    using Owner = BpLsdDecoder<T>;
    using Solver = LsdDecoder<T>;
    using Options = LsdOptions<T>;
    // The one-member ensemble+LSD-0 pipeline delegates to this one.
    using Ensemble = EnsembleLsdFamily<T>;
    // LSD-0 has a cluster-parallel solve: a budget above one, which only the
    // one-member ensemble bypass offers (its tail_solver), may open a team.
    static constexpr bool kClusterTail = true;
    // The scalar batch loop deals shots statically: its per-shot cost shows
    // no straggler tax for a chunk cursor to remove.
    static constexpr bool kDealsShotsDynamically = false;
    // A wrong-width observable matrix is refused at this pipeline's own
    // boundary, in this sentence, before BP sees it; an empty one
    // clears the observables.
    static constexpr const char* kObservableWidthReason =
        "logical observable bit_count does not match decoder";
    static constexpr const char* kBatchUnsatisfiedReason =
        "BP+LSD failed to satisfy one or more batch syndromes";
};

}  // namespace detail

template <typename T>
class BpLsdDecoder
    : public detail::MaintainedPipelineCore<detail::BpLsdFamily<T>> {
    using Core = detail::MaintainedPipelineCore<detail::BpLsdFamily<T>>;
    // The one-member ensemble bypass builds this pipeline on its own graph
    // and clears its cluster witnesses before a batch.
    friend class detail::EnsemblePipelineCore<detail::EnsembleLsdFamily<T>>;

public:
    using typename Core::CloneTag;

    // Full-option construction keeps the C++ surface aligned with the
    // Python BP+LSD min-sum controls and is also used by the serial-ensemble
    // one-member bypass.
    BpLsdDecoder(const PCM& pcm,
                 const std::vector<T>& channel_probs,
                 BpOptions<T> bp_options,
                 LsdOptions<T> lsd_options = {},
                 const std::vector<int>* bit_order = nullptr,
                 const std::vector<int>* check_order = nullptr,
                 LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Core(pcm, channel_probs, std::move(bp_options),
               std::move(lsd_options), bit_order, check_order,
               llr_history) {}
    BpLsdDecoder(const BpLsdDecoder& src, CloneTag tag) : Core(src, tag) {}

    // LSD-0 solves the most recent public call attempted (the core's family
    // counter, under its family's name), and the four configured LSD-0
    // controls.
    uint64_t lsd_invocations() const noexcept {
        return this->last_repair_invocations();
    }
    int bits_per_step() const noexcept {
        return this->repair_options().bits_per_step;
    }
    int candidate_tie_shift() const noexcept {
        return this->repair_options().candidate_tie_shift;
    }
    int small_cluster_enum_max_bits() const noexcept {
        return this->repair_options().small_cluster_enum_max_bits;
    }
    int lsd_refine() const noexcept {
        return this->repair_options().lsd_refine;
    }

    // Single-shot LSD cluster-team witnesses. Only the M=1 ensemble bypass
    // hands this pipeline a budget above one (its tail_solver); the public
    // entries and batch workers always pass one.
    bool last_cluster_budget_offered() const noexcept {
        return this->last_cluster_budget_offered_;
    }
    bool last_cluster_budget_granted() const noexcept {
        return !this->last_bp_converged_ &&
               this->repair_.last_parallel_budget_granted();
    }
    bool last_cluster_team_opened() const noexcept {
        return !this->last_bp_converged_ &&
               this->repair_.last_parallel_team_opened();
    }
    int last_cluster_actual_workers() const noexcept {
        return !this->last_bp_converged_
                   ? this->repair_.last_parallel_actual_worker_width()
                   : 0;
    }

private:
    // The composed-owner seam (see the core's graph constructor).
    BpLsdDecoder(detail::PcmGraphPtr graph,
                 const std::vector<T>& channel_probs,
                 BpOptions<T> bp_options,
                 LsdOptions<T> lsd_options,
                 const std::vector<int>* bit_order,
                 const std::vector<int>* check_order,
                 LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Core(std::move(graph), channel_probs, std::move(bp_options),
               std::move(lsd_options), bit_order, check_order,
               llr_history) {}

    // The M=1 ensemble bypass owns this maintained pipeline but its batch
    // route runs serial per-shot clones.  Clear owner-only single-shot LSD
    // witnesses before that delegation so a preceding parallel decode cannot
    // leak into the batch's route record.
    void reset_cluster_witness_for_ensemble() noexcept {
        this->last_cluster_budget_offered_ = false;
        this->repair_.parallel_stats_ = {};
    }
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_BP_LSD_DECODER_HPP
