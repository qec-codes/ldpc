// ensemble_osd_decoder.hpp
//
// EnsembleOsdDecoder<T>, a serial-schedule ensemble with OSD-0 repair on the
// CPU. SerialScheduleEnsemble<T> picks the best correction among the members
// that solve the shot. If none does, OSD solves the rows that the ensemble
// hands over (failure_aggregate,
// ensemble/serial_ensemble_failure_aggregation.hpp) and the cheapest correction
// is kept. With one member the call goes to BpOsdDecoder<T>.
//
// The pipeline itself is detail::EnsemblePipelineCore
// (detail/ensemble_pipeline_core.hpp), shared with EnsembleLsdDecoder. This
// file holds only what is OSD's own: `detail::EnsembleOsdFamily<T>` with the
// options, the adapter and the error messages, and the constructors and
// read-backs of the class.
//
// OSD-0 is one dense elimination that a team cannot share (`kClusterTail =
// false`), so `tail_solver = Parallel` is declined with that reason. A clone
// holds C*ceil(N/64)*8 bytes of packed rows for C checks and N bits, which is
// why the repair pool is kept between calls.

#ifndef LDPC_DECODERS_PIPELINES_ENSEMBLE_OSD_DECODER_HPP
#define LDPC_DECODERS_PIPELINES_ENSEMBLE_OSD_DECODER_HPP

#include "../osd/osd_decoder.hpp"
#include "bp_osd_decoder.hpp"
#include "detail/ensemble_pipeline_core.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace ldpc {

template <typename T>
class EnsembleOsdDecoder;

namespace detail {

template <typename T>
struct EnsembleOsdFamily {
    using Scalar = T;
    using Owner = EnsembleOsdDecoder<T>;
    using Options = OsdOptions<T>;
    using Adapter = OsdSolverAdapter<T>;
    using Direct = BpOsdDecoder<T>;
    static constexpr bool kClusterTail = false;
    static constexpr const char* kUnsatisfiedReason =
        "ensemble OSD failed to satisfy the requested syndrome";
    static constexpr const char* kBatchUnsatisfiedReason =
        "ensemble OSD failed to satisfy a batch syndrome";
    // This pipeline runs order 0; decoders/higher_order/ holds the higher
    // orders. OsdDecoder refuses another order too; it is refused here first,
    // so that the message names this pipeline.
    static void validate(const Options& options) {
        if (options.osd_order != 0) {
            LDPC_THROW("ensemble OSD pipeline supports osd_order = 0 only");
        }
    }
    // A hand-off of several rows (or per-member repair) scores physical
    // corrections even on a logical-only route, so its solver keeps the byte row.
    static void prepare_adapter(Adapter& adapter, bool multiple_rows) {
        if (multiple_rows) {
            adapter.keep_byte_row();
        }
    }
};

}  // namespace detail

template <typename T>
class EnsembleOsdDecoder
    : public detail::EnsemblePipelineCore<detail::EnsembleOsdFamily<T>> {
    using Core = detail::EnsemblePipelineCore<detail::EnsembleOsdFamily<T>>;
    // The core builds this class's stage-one clones.
    friend Core;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct PcmGraphOwnershipTestAccess;
#endif
public:
    EnsembleOsdDecoder(const PCM& pcm,
                       const std::vector<T>& channel_probs,
                       std::vector<SerialEnsembleMember> members,
                       SerialEnsembleOptions<T> ensemble_options,
                       OsdOptions<T> osd_options = {},
                       SerialEnsembleTailSolver tail_solver =
                           SerialEnsembleTailSolver::Auto,
                       bool repair_each_member = false)
        : Core(pcm, channel_probs, std::move(members),
               std::move(ensemble_options), std::move(osd_options),
               tail_solver, repair_each_member) {}

    // Move-safe by construction; see SerialScheduleEnsemble. The stage record
    // and the ensemble-to-pipeline redirection both live in heap storage
    // owned through a `unique_ptr`, so a move transfers the owner and leaves
    // every recorder pointer bound to the record it was bound to.
    EnsembleOsdDecoder(EnsembleOsdDecoder&&) = default;
    EnsembleOsdDecoder& operator=(EnsembleOsdDecoder&&) = default;

    // A single-shot fact, like the core's `last_*` family.
    bool last_used_osd() const noexcept { return this->last_used_repair_; }
    // The configured refinement count, and the solve counter: maintained on
    // every route (direct, scalar batch, SIMD batch, logical), per call.
    int osd_refine() const noexcept { return this->repair_options_.osd_refine; }
    uint64_t osd_invocations() const noexcept {
        return this->repair_invocations_;
    }
    // Always 0: the constructor rejects every other order, and
    // decoders/higher_order/ holds those. Reported so that the keyword a
    // caller may pass is one they can read back.
    int osd_order() const noexcept { return this->repair_options_.osd_order; }

private:
    EnsembleOsdDecoder(const EnsembleOsdDecoder& src,
                       typename Core::CloneTag tag)
        : Core(src, tag) {}
    EnsembleOsdDecoder(const EnsembleOsdDecoder& src,
                       const std::vector<T>& channel_probs)
        : Core(src, channel_probs) {}
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_ENSEMBLE_OSD_DECODER_HPP
