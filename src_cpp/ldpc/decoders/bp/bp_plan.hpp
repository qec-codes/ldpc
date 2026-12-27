// bp_plan.hpp
//
// BpPlan, what the BP executors derive from a matrix once: a canonical snapshot
// of the caller's PCM (core/PcmGraph, both CSR and CSC) and the geometry that
// follows from it.
//
// The snapshot is complete before the plan is published and never changes.
// Copies of a plan share it; none of them borrows or modifies the caller's PCM.

#ifndef LDPC_DECODERS_BP_BP_PLAN_HPP
#define LDPC_DECODERS_BP_BP_PLAN_HPP

#include "../../core/error.hpp"
#include "../../core/pcm_graph.hpp"
#include "../../runtime/backend_registry.hpp"
#include "../core/logical_projection_plan.hpp"
#include "shared/bp_enums.hpp"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace ldpc::bp_detail {

// One capability table, split by semantics. The maintained
// scalar dispatcher remains the full oracle; the native direct executor is a
// min-sum acceleration subset. AVX2/AVX-512 are backend choices inside that
// subset and never expand the accepted schedule/update surface.
struct BpExecutorCapabilities final {
    static constexpr bool maintained_schedule(BpSchedule schedule) noexcept {
        return schedule == BpSchedule::Flooding ||
               schedule == BpSchedule::SingleScanFlooding ||
               schedule == BpSchedule::SerialVerticalBitwise ||
               schedule == BpSchedule::SerialHorizontalCheckwise;
    }

    static constexpr bool maintained_scalar(
        BpSchedule schedule, BpCheckUpdate update) noexcept {
        if (!maintained_schedule(schedule)) {
            return false;
        }
        if (schedule == BpSchedule::Flooding ||
            schedule == BpSchedule::SingleScanFlooding) {
            return update == BpCheckUpdate::MinSum ||
                   update == BpCheckUpdate::ProductSum ||
                   update == BpCheckUpdate::ProductSumProbabilityRatios;
        }
        return update == BpCheckUpdate::MinSum ||
               update == BpCheckUpdate::ProductSum;
    }

    static constexpr bool native_direct(
        BpSchedule schedule, BpCheckUpdate update) noexcept {
        return update == BpCheckUpdate::MinSum &&
               (schedule == BpSchedule::Flooding ||
                schedule == BpSchedule::SingleScanFlooding ||
                schedule == BpSchedule::SerialVerticalBitwise ||
                schedule == BpSchedule::SerialHorizontalCheckwise);
    }
};

class BpPlan final {
public:
    explicit BpPlan(
        const PCM& pcm, BpSchedule schedule,
        BpCheckUpdate update = BpCheckUpdate::MinSum)
        : BpPlan(::ldpc::detail::capture_pcm_graph(pcm), schedule, update) {}

    explicit BpPlan(
        ::ldpc::detail::PcmGraphPtr graph, BpSchedule schedule,
        BpCheckUpdate update = BpCheckUpdate::MinSum)
        : storage_(make_storage(std::move(graph), schedule, update)) {}

    const PCM& pcm() const noexcept {
        return storage_->graph->pcm();
    }
    const ::ldpc::detail::PcmGraphPtr& graph() const noexcept {
        return storage_->graph;
    }
    BpSchedule schedule() const noexcept { return storage_->schedule; }
    BpCheckUpdate check_update() const noexcept { return storage_->update; }

    // Configuration changes replace only the small execution record. The
    // canonical graph and optional logical projection remain shared. The
    // maintained dispatcher owns pair-specific diagnostics; BpExecutor owns
    // the narrower native-capability check.
    BpPlan with_execution(BpSchedule schedule,
                          BpCheckUpdate update) const {
        if (schedule == storage_->schedule && update == storage_->update) {
            return *this;
        }
        return BpPlan(make_storage(storage_->graph, schedule, update),
                      logical_projection_, logical_word_projection_,
                      backend_cap_, backend_forced_);
    }

    bool is_layered() const noexcept {
        return storage_->schedule == BpSchedule::SerialHorizontalCheckwise;
    }
    // Classic and fused flooding have the same complete-iteration recurrence:
    // every check reads the prior iteration and the completed check scan is
    // then folded into the next posterior. The native executor implements
    // that recurrence with the fused posterior ping-pong representation for
    // both public spellings. A checked full-payload equivalence gate protects
    // this implementation substitution.
    bool uses_flooding_recurrence() const noexcept {
        return storage_->schedule == BpSchedule::Flooding ||
               storage_->schedule == BpSchedule::SingleScanFlooding;
    }
    bool is_vertical() const noexcept {
        return storage_->schedule == BpSchedule::SerialVerticalBitwise;
    }

    int check_count() const noexcept { return storage_->graph->check_count(); }
    int bit_count() const noexcept { return storage_->graph->bit_count(); }
    int edge_count() const noexcept { return storage_->graph->edge_count(); }
    int max_row_degree() const noexcept {
        return storage_->graph->max_row_degree();
    }
    int max_col_degree() const noexcept {
        return storage_->graph->max_col_degree();
    }
    const int* csr_ptr() const noexcept {
        return pcm().csr_ptr.data();
    }
    const int* csr_ind() const noexcept {
        return pcm().csr_ind.data();
    }
    const int* csc_ptr() const noexcept {
        return pcm().csc_ptr.data();
    }
    const int* csc_ind() const noexcept {
        return pcm().csc_ind.data();
    }
    const int* csc_edge() const noexcept {
        return pcm().csc_edge.data();
    }

    bool has_logical_projection() const noexcept {
        return logical_projection_ != nullptr;
    }
    int logical_count() const noexcept {
        return logical_projection_ == nullptr
                   ? 0
                   : logical_projection_->logical_count();
    }
    const detail::PackedLogicalProjectionPlan* logical_projection()
        const noexcept {
        return logical_projection_.get();
    }
    // The same matrix in the representation its shape selects (Auto), with
    // the sparse column form, for the one-row byte publication; null when Auto
    // selects CSR, where the CSR plan above already is that representation.
    const detail::PackedLogicalProjectionPlan* logical_word_projection()
        const noexcept {
        return logical_word_projection_.get();
    }

    // A plan update replaces the plan. The graph Storage stays
    // shared while a newly installed logical plan owns the strict canonical
    // CSR representation used by lane-mask projection, beside its Auto twin.
    BpPlan with_logical_projection(const PCM& logical_pcm) const {
        if (logical_pcm.bit_count != bit_count()) {
            LDPC_THROW("logical observables bit_count does not match the PCM");
        }
        if (logical_pcm.check_count == 0) {
            return without_logical_projection();
        }
        auto projection =
            std::make_shared<const detail::PackedLogicalProjectionPlan>(
                detail::PackedLogicalProjectionPlan::build(
                    logical_pcm, detail::PackedLogicalProjectionMode::Csr));
        auto words = detail::PackedLogicalProjectionPlan::build(
            logical_pcm, detail::PackedLogicalProjectionMode::Auto,
            /*sparse_columns=*/true);
        std::shared_ptr<const detail::PackedLogicalProjectionPlan> word_plan;
        if (words.mode() != detail::PackedLogicalProjectionMode::Csr) {
            word_plan = std::make_shared<
                const detail::PackedLogicalProjectionPlan>(std::move(words));
        }
        return BpPlan(storage_, std::move(projection), std::move(word_plan),
                      backend_cap_, backend_forced_);
    }

    BpPlan without_logical_projection() const noexcept {
        return BpPlan(storage_, nullptr, nullptr, backend_cap_,
                      backend_forced_);
    }

    // The decoder's own ISA cap (`backend=`), carried on the plan because the
    // plan is what every executor and every batch driver already holds. It is
    // a cap: it can only narrow what the route policy would otherwise choose,
    // and it reaches the kernels because BpExecutor bakes it into the stored
    // RouteKernelPlan. `forced == false` is `backend='auto'`.
    BpPlan with_backend_cap(bool forced,
                            runtime::CpuSimdBackend cap) const noexcept {
        return BpPlan(storage_, logical_projection_,
                      logical_word_projection_, cap, forced);
    }
    bool backend_forced() const noexcept { return backend_forced_; }
    runtime::CpuSimdBackend backend_cap() const noexcept {
        return backend_cap_;
    }

private:
    struct Storage {
        ::ldpc::detail::PcmGraphPtr graph;
        BpSchedule schedule = kDefaultBpSchedule;
        BpCheckUpdate update = BpCheckUpdate::MinSum;
    };

    static std::shared_ptr<const Storage> make_storage(
        ::ldpc::detail::PcmGraphPtr graph,
        BpSchedule schedule,
        BpCheckUpdate update) {
        if (!graph) {
            LDPC_THROW("BP execution plan requires a PCM graph");
        }

        auto storage = std::make_shared<Storage>();
        storage->graph = std::move(graph);
        storage->schedule = schedule;
        storage->update = update;
        return storage;
    }

    BpPlan(
        std::shared_ptr<const Storage> storage,
        std::shared_ptr<const detail::PackedLogicalProjectionPlan> projection,
        std::shared_ptr<const detail::PackedLogicalProjectionPlan>
            word_projection,
        runtime::CpuSimdBackend backend_cap = runtime::CpuSimdBackend::Avx512,
        bool backend_forced = false)
        : storage_(std::move(storage)),
          logical_projection_(std::move(projection)),
          logical_word_projection_(std::move(word_projection)),
          backend_cap_(backend_cap),
          backend_forced_(backend_forced) {}

    std::shared_ptr<const Storage> storage_;
    std::shared_ptr<const detail::PackedLogicalProjectionPlan>
        logical_projection_;
    std::shared_ptr<const detail::PackedLogicalProjectionPlan>
        logical_word_projection_;
    runtime::CpuSimdBackend backend_cap_ = runtime::CpuSimdBackend::Avx512;
    bool backend_forced_ = false;
};

}  // namespace ldpc::bp_detail

#endif  // LDPC_DECODERS_BP_BP_PLAN_HPP
