// bp_osd_decoder.hpp
//
// BpOsdDecoder<T>, BP with OSD-0 repair on the CPU. BP runs first. If it does
// not solve the shot, its posterior LLRs, or their round-minimum history when
// `llr_history` asks for it (the default is Final), go to OsdDecoder<T>, which
// returns a correction that satisfies the syndrome whenever one exists.
//
// The pipeline itself is detail::MaintainedPipelineCore
// (detail/maintained_pipeline_core.hpp), shared with BpLsdDecoder. This file
// holds only what is OSD's own: `detail::BpOsdFamily<T>` names the solver, its
// options, its error messages and the three facts in which the two pipelines
// differ, and the class adds its constructors, its counter and its refinement
// read-back. No BP or OSD algorithm belongs here.

#ifndef LDPC_DECODERS_PIPELINES_BP_OSD_DECODER_HPP
#define LDPC_DECODERS_PIPELINES_BP_OSD_DECODER_HPP

#include <cstdint>
#include <utility>
#include <vector>

#include "../osd/osd_decoder.hpp"
#include "detail/maintained_pipeline_core.hpp"

namespace ldpc {

template <typename T>
class BpOsdDecoder;

namespace detail {

template <typename T>
struct EnsembleOsdFamily;

template <typename T>
struct BpOsdFamily {
    using Scalar = T;
    using Owner = BpOsdDecoder<T>;
    using Solver = OsdDecoder<T>;
    using Options = OsdOptions<T>;
    // The one-member ensemble+OSD-0 pipeline delegates to this one.
    using Ensemble = EnsembleOsdFamily<T>;
    // Order-0 OSD is one dense elimination with no round phase for a team to
    // share: every solve is the serial prevalidated one.
    static constexpr bool kClusterTail = false;
    // The scalar batch loop deals shots dynamically above the measured floor
    // (batch_detail::run_bp_shots): the early-exiting BP stage in front
    // leaves stragglers a static block waits on.
    static constexpr bool kDealsShotsDynamically = true;
    // No pipeline-level width check: BP's own refuses a wrong-width
    // observable matrix, in BP's sentence.
    static constexpr const char* kObservableWidthReason = nullptr;
    static constexpr const char* kBatchUnsatisfiedReason =
        "BP+OSD failed to satisfy one or more batch syndromes";
};

}  // namespace detail

template <typename T>
class BpOsdDecoder
    : public detail::MaintainedPipelineCore<detail::BpOsdFamily<T>> {
    using Core = detail::MaintainedPipelineCore<detail::BpOsdFamily<T>>;
    // The one-member ensemble bypass builds this pipeline on its own graph.
    friend class detail::EnsemblePipelineCore<detail::EnsembleOsdFamily<T>>;

public:
    using typename Core::CloneTag;

    // Full-option construction keeps the C++ surface aligned with the Python
    // BP+OSD min-sum controls, mirroring BpLsdDecoder<T>, and carries the
    // full BP configuration a one-member ensemble bypass needs.
    BpOsdDecoder(const PCM& pcm,
                 const std::vector<T>& channel_probs,
                 BpOptions<T> bp_options,
                 OsdOptions<T> osd_options = {},
                 const std::vector<int>* bit_order = nullptr,
                 const std::vector<int>* check_order = nullptr,
                 LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Core(pcm, channel_probs, std::move(bp_options),
               std::move(osd_options), bit_order, check_order,
               llr_history) {}
    BpOsdDecoder(const BpOsdDecoder& src, CloneTag tag) : Core(src, tag) {}

    // The configured refinement count, and the OSD-0 solves the most recent
    // public call attempted (the core's family counter, under its family's name).
    int osd_refine() const noexcept { return this->repair_options().osd_refine; }
    uint64_t osd_invocations() const noexcept {
        return this->last_repair_invocations();
    }

private:
    // The composed-owner seam (see the core's graph constructor).
    BpOsdDecoder(detail::PcmGraphPtr graph,
                 const std::vector<T>& channel_probs,
                 BpOptions<T> bp_options,
                 OsdOptions<T> osd_options,
                 const std::vector<int>* bit_order,
                 const std::vector<int>* check_order,
                 LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Core(std::move(graph), channel_probs, std::move(bp_options),
               std::move(osd_options), bit_order, check_order,
               llr_history) {}
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_BP_OSD_DECODER_HPP
