// axis_layer_plan.hpp
//
// AxisLayerPlan: the layers, the waves and the transposed matrix of one axis of
// a parity-check matrix, built once and shared by the layered member generator,
// the schedule fingerprint, the node-lane layout and the vertical wave kernel.
// axis_layering.hpp has the algorithms and the notation; this header keeps
// their results.
//
// - A layer is one class of the plan's partition of the axis: the colouring, or
//   the caller's `layers=`. A wave is one level of a given order. Only the
//   units of a wave are known to commute, so a kernel that vectorises asks
//   wave_decomposition(), never the layers.
// - A plan is immutable once built and handed out as shared_ptr<const
//   AxisLayerPlan>. It borrows the matrix, which must stay alive and unchanged;
//   the ensembles pass the matrix of their own PcmGraph.
// - Cache plans per owner (AxisLayerPlanCache), never per process.
// - The colouring is built on first use, under a once-flag. Do not call
//   retained_bytes() while another thread may be building it.

#ifndef LDPC_UTILS_AXIS_LAYER_PLAN_HPP
#define LDPC_UTILS_AXIS_LAYER_PLAN_HPP

#include "axis_layering.hpp"

#include "../core/error.hpp"
#include "../core/pcm.hpp"
#include "../runtime/memory/retained_bytes.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace ldpc {
namespace axis_layering {

// A layered order is another schedule than the free permutation, and BP depends
// on the order, so a layered and a plain decoder are not expected to agree byte
// for byte. A supplied partition that equals the colouring, in the same block
// order, is the same decoder.
//
// Where a plan's layer partition came from (the two layer sources).
// A supplied partition is neither coloured nor canonicalised; the source tells
// it from a colouring with the same blocks.
enum class LayerSource { Colouring, Supplied };

// One (PCM, axis) decomposition. Immutable after build().
class AxisLayerPlan {
public:
    // Builds the transpose, the layer partition, the layer block offsets and
    // (on the vertical axis) the CSC extras the column-iteration kernels
    // address their per-edge buffers with.
    //
    // `supplied_layers` is the caller's `layers=`: when non-null it replaces
    // the canonical colouring with the caller's own exact cover of the axis,
    // validated by `axis_layering::colouring_from_groups` at this call (which
    // is construction time for every production caller) and kept in the
    // caller's own group order, because the layer order is the schedule. When
    // it is null the plan builds the canonical colouring lazily.
    // Everything downstream (the layer blocks, the identity
    // order, the wave decomposition, the geometry the route policy prices)
    // reads the same two accessors either way, which is what keeps one code
    // path for both sources.
    static std::shared_ptr<const AxisLayerPlan> build(
        const PCM& pcm,
        bool horizontal,
        const std::vector<std::vector<int>>* supplied_layers = nullptr,
        SerialEnsembleColouringSpec spec = {}) {
        auto plan = std::shared_ptr<AxisLayerPlan>(new AxisLayerPlan());
        validate_colouring_spec(spec);
        if (supplied_layers != nullptr && !is_default_colouring(spec))
            LDPC_THROW("supplied layers conflict with a colouring strategy");
        plan->colouring_spec_ = spec;
        plan->horizontal_ = horizontal;
        plan->check_count_ = pcm.check_count;
        plan->bit_count_ = pcm.bit_count;
        plan->edge_count_ = pcm.edge_count;
        plan->build_storage(pcm);
        plan->rebind_incidence(pcm);
        if (supplied_layers != nullptr) {
            // `layers=` is validated here, at construction.
            plan->layer_source_ = LayerSource::Supplied;
            plan->supplied_layers_ = *supplied_layers;
            plan->colouring_ = axis_layering::colouring_from_groups(
                plan->supplied_layers_, plan->unit_count(), horizontal);
            plan->build_layer_blocks();
        }
        return plan;
    }

    bool horizontal() const noexcept { return horizontal_; }
    int unit_count() const noexcept {
        return horizontal_ ? check_count_ : bit_count_;
    }
    int opposite_count() const noexcept {
        return horizontal_ ? bit_count_ : check_count_;
    }
    int check_count() const noexcept { return check_count_; }
    int bit_count() const noexcept { return bit_count_; }
    int edge_count() const noexcept { return edge_count_; }

    // Owned heap payload, excluding this object, borrowed incidence and the
    // shared_ptr control block. Do not call while a lazy builder is active.
    std::size_t retained_bytes() const noexcept {
        runtime::memory::RetainedBytes bytes;
        bytes.vector(storage_ptr_);
        bytes.vector(storage_ind_);
        bytes.vector(csc_edge_);
        bytes.vector(colouring_.layer_of);
        bytes.vector(colouring_.layers);
        for (const auto& layer : colouring_.layers) bytes.vector(layer);
        bytes.vector(layered_identity_);
        bytes.vector(sorted_layer_sizes_);
        bytes.vector(supplied_layers_);
        for (const auto& layer : supplied_layers_) bytes.vector(layer);
        return bytes.bytes();
    }

    const AxisIncidence& incidence() const noexcept { return incidence_; }

    // The colouring is built on first use. The transpose costs O(nnz) and
    // DSATUR O(sum of conflict degrees), and the trace fingerprint, which every
    // ensemble construction computes, needs the incidence view alone. A
    // once-flag guards the build, because the workers of a member team share
    // one const plan. A supplied partition was installed by build() and is
    // never coloured.
    const Colouring& colouring() const {
        if (layer_source_ == LayerSource::Supplied) {
            return colouring_;
        }
        std::call_once(colouring_once_, [this] {
            colouring_ = build_colouring(incidence_, LayerBalance::None, colouring_spec_);
            build_layer_blocks();
        });
        return colouring_;
    }
    // The caller's own group list, empty on a colouring-derived plan. Kept so
    // the owner-scoped cache can tell one supplied request from another
    // without a second key, and so a decoder can report what it was given.
    const std::vector<std::vector<int>>& supplied_layers() const noexcept {
        return supplied_layers_;
    }
    int layer_count() const {
        return static_cast<int>(colouring().layers.size());
    }
    // The true minimum and the true median layer size (the median is the
    // `KernelRequest` layer-geometry size), which a mean
    // cannot stand in for: one long layer and a hundred short ones has a
    // healthy mean and packs nothing. Computed on the sorted multiset of block
    // sizes, exactly as `summarise_wave_units` does for the ensemble's pooled
    // wave sizes, so the single-path and ensemble routes price one quantity.
    // The lower median (`(n - 1) / 2` of the ascending sizes) is the same
    // convention that function uses.
    std::size_t min_layer_size() const {
        const std::vector<std::size_t>& sizes = sorted_layer_sizes();
        return sizes.empty() ? 0U : sizes.front();
    }
    std::size_t median_layer_size() const {
        const std::vector<std::size_t>& sizes = sorted_layer_sizes();
        return sizes.empty() ? 0U : sizes[(sizes.size() - 1U) / 2U];
    }

    // The canonical layered order: the colouring's layers, in canonical layer
    // order, concatenated. This is member zero of every layered family, and it
    // is the order the layered fast path below recognises fastest.
    const std::vector<int>& layered_identity_order() const {
        (void)colouring();
        return layered_identity_;
    }

    // Borrow a complete immutable PCM CSC when available; otherwise keep an
    // owned transpose. Neither path mutates the caller's cache. Edge ids are
    // exposed on the vertical axis only; both paths scatter in CSR order.
    const std::vector<int>& csc_ptr() const noexcept { return borrowed_csc_ ? pcm_->csc_ptr : storage_ptr_; }
    const std::vector<int>& csc_ind() const noexcept { return borrowed_csc_ ? pcm_->csc_ind : storage_ind_; }
    const std::vector<int>& csc_edge() const noexcept { return borrowed_csc_ && !horizontal_ ? pcm_->csc_edge : csc_edge_; }

    // Why the units of a wave commute: level(u) is one more than the highest
    // level of an earlier unit that conflicts with u. Two units of one level
    // therefore share no entry of the other axis, so they touch different
    // messages, summaries and posteriors. Reordering them reorders whole
    // independent updates and never a floating-point sum. Any route that tiles
    // waves gives the same bytes for one order at every register width and
    // thread count.
    //
    // Layer blocks are another partition (tests/cpp/axis_layer_plan.cpp). They
    // fix the highest level in a block, not the level of each unit: a unit
    // without a conflicting predecessor lands in an earlier wave than its
    // block, so neither partition refines the other. For a layered order every
    // level is at most the index of the block plus one, so there are at most as
    // many waves as layers. Publishing the blocks too would give two answers to
    // which units commute; the layered generator, which wants blocks, reads
    // colouring().
    //
    // The wave decomposition of `order`, always through the shared level pass
    // (the layer blocks are not a shortcut for it, see above).
    // `unit_scratch`/`opposite_scratch` are caller-owned so a whole member set
    // decomposes with two allocations.
    void wave_decomposition(std::span<const int> order,
                            WaveDecomposition& out,
                            std::vector<int>& unit_scratch,
                            std::vector<int>& opposite_scratch) const {
        build_wave_decomposition(
            incidence_.unit_ptr, incidence_.unit_ind, order,
            unit_count(), opposite_count(), out, unit_scratch,
            opposite_scratch);
    }

private:
    AxisLayerPlan() = default;

    void build_storage(const PCM& pcm) {
        borrowed_csc_ = pcm.has_csc();
        if (borrowed_csc_) return;
        // One transpose walk that also records the CSR edge id per column
        // entry: the same two-pass histogram + cursor scatter
        // `axis_layering::build_transpose` performs, with the edge id kept.
        storage_ptr_.assign(static_cast<std::size_t>(pcm.bit_count) + 1, 0);
        storage_ind_.assign(static_cast<std::size_t>(pcm.edge_count), 0);
        if (!horizontal_) {
            csc_edge_.assign(static_cast<std::size_t>(pcm.edge_count), 0);
        }
        for (int edge = 0; edge < pcm.edge_count; ++edge) {
            ++storage_ptr_[static_cast<std::size_t>(
                pcm.csr_ind[static_cast<std::size_t>(edge)] + 1)];
        }
        for (int column = 0; column < pcm.bit_count; ++column) {
            storage_ptr_[static_cast<std::size_t>(column + 1)] +=
                storage_ptr_[static_cast<std::size_t>(column)];
        }
        std::vector<int> cursor = storage_ptr_;
        for (int row = 0; row < pcm.check_count; ++row) {
            const int begin = pcm.csr_ptr[static_cast<std::size_t>(row)];
            const int end = pcm.csr_ptr[static_cast<std::size_t>(row + 1)];
            for (int slot = begin; slot < end; ++slot) {
                const int column = pcm.csr_ind[static_cast<std::size_t>(slot)];
                const int target = cursor[static_cast<std::size_t>(column)]++;
                storage_ind_[static_cast<std::size_t>(target)] = row;
                if (!horizontal_) {
                    csc_edge_[static_cast<std::size_t>(target)] = slot;
                }
            }
        }
    }

    // The two incidence views, bound once after the storage vectors have
    // reached their final size. One of them borrows the matrix's own CSR
    // arrays, exactly as `axis_incidence` does.
    void rebind_incidence(const PCM& pcm) {
        pcm_ = &pcm;
        if (horizontal_) {
            incidence_.unit_ptr = pcm.csr_ptr.data();
            incidence_.unit_ind = pcm.csr_ind.data();
            incidence_.opposite_ptr = csc_ptr().data();
            incidence_.opposite_ind = csc_ind().data();
            incidence_.unit_count = pcm.check_count;
            incidence_.opposite_count = pcm.bit_count;
        } else {
            incidence_.unit_ptr = csc_ptr().data();
            incidence_.unit_ind = csc_ind().data();
            incidence_.opposite_ptr = pcm.csr_ptr.data();
            incidence_.opposite_ind = pcm.csr_ind.data();
            incidence_.unit_count = pcm.bit_count;
            incidence_.opposite_count = pcm.check_count;
        }
        // The plan borrows CSR and, when already prepared, CSC arrays,
        // exactly as `axis_incidence` does. It is therefore valid only while
        // the matrix it was built from is alive and structurally unchanged.
        // Production satisfies that contract with its immutable PcmGraph;
        // the cache's identity/shape check validates reuse and
        // detects no mutation of a caller-owned PCM.
    }

    // Ascending block sizes, built with the blocks and cached beside them.
    const std::vector<std::size_t>& sorted_layer_sizes() const {
        (void)colouring();
        return sorted_layer_sizes_;
    }

    void build_layer_blocks() const {
        layered_identity_.clear();
        layered_identity_.reserve(static_cast<std::size_t>(unit_count()));
        for (std::size_t layer = 0; layer < colouring_.layers.size(); ++layer) {
            for (const int unit : colouring_.layers[layer]) {
                layered_identity_.push_back(unit);
            }
        }
        sorted_layer_sizes_.clear();
        sorted_layer_sizes_.reserve(colouring_.layers.size());
        for (const std::vector<int>& block : colouring_.layers) {
            sorted_layer_sizes_.push_back(block.size());
        }
        std::sort(sorted_layer_sizes_.begin(), sorted_layer_sizes_.end());
    }

    bool horizontal_ = true;
    int check_count_ = 0;
    int bit_count_ = 0;
    int edge_count_ = 0;
    const PCM* pcm_ = nullptr;
    bool borrowed_csc_ = false;
    std::vector<int> storage_ptr_;
    std::vector<int> storage_ind_;
    std::vector<int> csc_edge_;
    AxisIncidence incidence_;
    // Lazily built, then immutable; see colouring(). `mutable` because the
    // plan is published const and the build is idempotent under the flag.
    mutable std::once_flag colouring_once_;
    mutable Colouring colouring_;
    mutable std::vector<int> layered_identity_;
    mutable std::vector<std::size_t> sorted_layer_sizes_;
    // Set once by build(), before the plan is published, so the two supplied
    // fields need no `mutable` and no flag of their own.
    SerialEnsembleColouringSpec colouring_spec_{};
    LayerSource layer_source_ = LayerSource::Colouring;
    std::vector<std::vector<int>> supplied_layers_;

    friend class AxisLayerPlanCache;
};

// Owner-scoped cache of the two axis plans of one matrix.
//
// Not process-global and not keyed on a bare pointer alone. One instance per
// consumer that wants the reuse (the ensemble holds one); every handout is a
// `shared_ptr<const AxisLayerPlan>`, so a member team's workers share one
// immutable copy. Production passes the ensemble's immutable PcmGraph PCM.
// A caller that instead caches a mutable PCM must clear this cache before any
// structural mutation; identity plus dimensions cannot detect an in-place
// rewrite with the same shape and edge count.
// A supplied partition gets its own slot per axis. The two are
// different decompositions of the same (matrix, axis)
// and a consumer that wants one must never be handed the other, so the reuse
// check is "same matrix and the same groups": the groups being the only
// thing that distinguishes two supplied requests. The comparison is O(units)
// on a hit and happens once per construction, against a colouring that is
// O(sum of conflict degrees) to rebuild, so it pays for itself immediately.
class AxisLayerPlanCache {
public:
    // Each slot owns a distinct plan. Member aliases add no second payload;
    // control blocks and the cache object are charged by the enclosing owner.
    std::size_t retained_bytes() const noexcept {
        runtime::memory::RetainedBytes bytes;
        for (const auto* slot : {&horizontal_, &vertical_,
                                 &horizontal_supplied_, &vertical_supplied_}) {
            if (*slot) {
                bytes.add(sizeof(AxisLayerPlan));
                bytes.add((*slot)->retained_bytes());
            }
        }
        return bytes.bytes();
    }

    std::shared_ptr<const AxisLayerPlan> get(
        const PCM& pcm,
        bool horizontal,
        const std::vector<std::vector<int>>* supplied_layers = nullptr,
        SerialEnsembleColouringSpec spec = {}) {
        if (supplied_layers != nullptr) {
            auto& slot = horizontal ? horizontal_supplied_ : vertical_supplied_;
            if (slot && matches(*slot, pcm) &&
                slot->supplied_layers() == *supplied_layers && slot->colouring_spec_ == spec) {
                return slot;
            }
            slot = AxisLayerPlan::build(pcm, horizontal, supplied_layers, spec);
            return slot;
        }
        auto& slot = horizontal ? horizontal_ : vertical_;
        if (slot && matches(*slot, pcm) && slot->colouring_spec_ == spec) {
            return slot;
        }
        slot = AxisLayerPlan::build(pcm, horizontal, nullptr, spec);
        return slot;
    }

    void clear() noexcept {
        horizontal_.reset();
        vertical_.reset();
        horizontal_supplied_.reset();
        vertical_supplied_.reset();
    }

private:
    static bool matches(const AxisLayerPlan& plan, const PCM& pcm) noexcept {
        return plan.pcm_ == &pcm && plan.check_count_ == pcm.check_count &&
               plan.bit_count_ == pcm.bit_count &&
               plan.edge_count_ == pcm.edge_count;
    }

    std::shared_ptr<const AxisLayerPlan> horizontal_;
    std::shared_ptr<const AxisLayerPlan> vertical_;
    std::shared_ptr<const AxisLayerPlan> horizontal_supplied_;
    std::shared_ptr<const AxisLayerPlan> vertical_supplied_;
};

}  // namespace axis_layering
}  // namespace ldpc

#endif  // LDPC_UTILS_AXIS_LAYER_PLAN_HPP
