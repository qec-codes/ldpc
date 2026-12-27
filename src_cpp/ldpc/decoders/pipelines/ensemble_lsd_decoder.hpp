// ensemble_lsd_decoder.hpp
//
// EnsembleLsdDecoder<T>, a serial-schedule ensemble with LSD-0 repair on the
// CPU. SerialScheduleEnsemble<T> picks the best correction among the members
// that solve the shot. If none does, LSD solves the rows that the ensemble
// hands over (failure_aggregate,
// ensemble/serial_ensemble_failure_aggregation.hpp) and the cheapest correction
// is kept. With one member the call goes to BpLsdDecoder<T>.
//
// The pipeline itself is detail::EnsemblePipelineCore
// (detail/ensemble_pipeline_core.hpp), shared with EnsembleOsdDecoder. This
// file holds only what is LSD's own: `detail::EnsembleLsdFamily<T>` with the
// options, the adapter and the error messages, and the constructors and
// read-backs of the class. LSD can solve one shot with a team (`kClusterTail =
// true`), so `tail_solver` applies here.

#ifndef LDPC_DECODERS_PIPELINES_ENSEMBLE_LSD_DECODER_HPP
#define LDPC_DECODERS_PIPELINES_ENSEMBLE_LSD_DECODER_HPP

#include "../lsd/lsd_decoder.hpp"
#include "bp_lsd_decoder.hpp"
#include "detail/ensemble_pipeline_core.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace ldpc {

template <typename T>
class EnsembleLsdDecoder;

namespace detail {

template <typename T>
struct EnsembleLsdFamily {
    using Scalar = T;
    using Owner = EnsembleLsdDecoder<T>;
    using Options = LsdOptions<T>;
    using Adapter = LsdSolverAdapter<T>;
    using Direct = BpLsdDecoder<T>;
    static constexpr bool kClusterTail = true;
    static constexpr const char* kUnsatisfiedReason =
        "ensemble LSD failed to satisfy the requested syndrome";
    static constexpr const char* kBatchUnsatisfiedReason =
        "ensemble LSD failed to satisfy a batch syndrome";
    // LSD-0 has no option of its own to refuse and no adapter to prepare.
    static void validate(const Options&) noexcept {}
    static void prepare_adapter(Adapter&, bool) noexcept {}
};

}  // namespace detail

template <typename T>
class EnsembleLsdDecoder
    : public detail::EnsemblePipelineCore<detail::EnsembleLsdFamily<T>> {
    using Core = detail::EnsemblePipelineCore<detail::EnsembleLsdFamily<T>>;
    // The core builds this class's stage-one clones.
    friend Core;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct PcmGraphOwnershipTestAccess;
#endif
public:
    EnsembleLsdDecoder(const PCM& pcm,
                       const std::vector<T>& channel_probs,
                       std::vector<SerialEnsembleMember> members,
                       SerialEnsembleOptions<T> ensemble_options,
                       LsdOptions<T> lsd_options = {},
                       SerialEnsembleTailSolver tail_solver =
                           SerialEnsembleTailSolver::Auto,
                       bool repair_each_member = false)
        : Core(pcm, channel_probs, std::move(members),
               std::move(ensemble_options), std::move(lsd_options),
               tail_solver, repair_each_member) {}

    // Move-safe by construction; see SerialScheduleEnsemble. The stage record
    // and the ensemble-to-pipeline redirection both live in heap storage
    // owned through a `unique_ptr`, so a move transfers the owner and leaves
    // every recorder pointer bound to the record it was bound to.
    EnsembleLsdDecoder(EnsembleLsdDecoder&&) = default;
    EnsembleLsdDecoder& operator=(EnsembleLsdDecoder&&) = default;

    // A single-shot fact, like the core's `last_*` family.
    bool last_used_lsd() const noexcept { return this->last_used_repair_; }
    // A per-call counter, single shot or batch, unlike the `last_*` family.
    uint64_t lsd_invocations() const noexcept {
        return this->repair_invocations_;
    }
    // The LSD-0 growth controls, read back here because this pipeline is the
    // only place a caller can set them on an ensemble.
    int bits_per_step() const noexcept {
        return this->repair_options_.bits_per_step;
    }
    int candidate_tie_shift() const noexcept {
        return this->repair_options_.candidate_tie_shift;
    }
    int lsd_refine() const noexcept {
        return this->repair_options_.lsd_refine;
    }

private:
    EnsembleLsdDecoder(const EnsembleLsdDecoder& src,
                       typename Core::CloneTag tag)
        : Core(src, tag) {}
    EnsembleLsdDecoder(const EnsembleLsdDecoder& src,
                       const std::vector<T>& channel_probs)
        : Core(src, channel_probs) {}
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_ENSEMBLE_LSD_DECODER_HPP
