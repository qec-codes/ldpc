// higher_order_decoder.hpp
//
// BpHigherOrderDecoder<T, Order0>: BP with OSD-E/OSD-CS (Order0 = OsdDecoder<T>) or LSD-E/LSD-CS
// (Order0 = LsdDecoder<T>) repair, the pipeline behind ldpc._order. It is one more family of MaintainedPipelineCore,
// so BP, the hand-off row, the batches and the logical output are BpOsdDecoder's and BpLsdDecoder's own.
//
// The repair solves the shot at order 0, then searches (order_search.hpp): OSD over every column, LSD over the
// columns of each cluster the order-0 solve formed. The cost is the sum of log(1/p) over the correction, in the
// fixed point of the refinement's priors, and a result never costs more than order 0's.
//
// With osd_refine or lsd_refine the order-0 solver's own refinement runs after the search, from the search's
// correction. What starts it: OSD refines every shot it satisfies; LSD refines each cluster whose part of the search's
// correction weighs refine_pipeline_constants' gate, 40, or more. It weighs log((1 - p) / p), and its result never
// weighs more than the search's.
//
// Constraints: the order is positive (order 0 is BpOsdDecoder and BpLsdDecoder); the small-cluster enumeration does
// not combine with it.

#ifndef LDPC_DECODERS_HIGHER_ORDER_HIGHER_ORDER_DECODER_HPP
#define LDPC_DECODERS_HIGHER_ORDER_HIGHER_ORDER_DECODER_HPP

#include "order_search.hpp"

#include "../core/channel_llr.hpp"
#include "../core/detail/scope_exit.hpp"
#include "../core/logical_projection_plan.hpp"
#include "../lsd/lsd_decoder.hpp"
#include "../osd/osd_decoder.hpp"
#include "../pipelines/detail/maintained_pipeline_core.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc {

template <typename T, class Order0>
class BpHigherOrderDecoder;

template <class Base>
struct HigherOrderOptions : Base {
    OrderMethod method = OrderMethod::CombinationSweep;
    int order = 0;
};

namespace detail {

// The order-0 solvers' one friend here: an order-0 solve, the search by `visit`, which reads and writes `correction`,
// and the solver's refinement of the result where refine_ holds its state.
struct HigherOrderAccess {
    // `visit` sees each cluster of the solve, whose exit trim, which may release them, comes last.
    template <typename T, class Visit>
    static void solve(LsdDecoder<T>& lsd, SyndromeView syndrome, std::span<const T> llrs, int order,
                      std::vector<std::uint8_t>& correction, Visit&& visit) {
        const ScopeExit trim([&lsd]() noexcept { lsd.trim_transient_retention(); });
        const bool satisfied = lsd.finish_solve(syndrome, lsd.run_wavefront(syndrome, llrs));
        correction = lsd.decoding_;
        if (!satisfied) return;
        for (int id = 0; id < lsd.live_clusters_; ++id) grow(lsd, id, syndrome, llrs, order);
        for (int id = 0; id < lsd.live_clusters_; ++id) {
            const lsd_detail::Cluster& cluster = lsd.clusters_[static_cast<std::size_t>(id)];
            if (!cluster.active || !cluster.valid) continue;
            visit(cluster.bits, cluster.solver.basis_size());
            if (!lsd.refine_) continue;
            for (const int bit : cluster.bits)  // what the gate weighs and the descent changes
                if (correction[static_cast<std::size_t>(bit)] != lsd.decoding_[static_cast<std::size_t>(bit)])
                    lsd.toggle_correction(bit);
        }
        if (!lsd.refine_ || !lsd.refine_gate()) return;
        take_loops(lsd);
        lsd.refine_grow(syndrome, llrs);
        lsd_detail::RefineState& state = *lsd.refine_;
        if (state.full) return;
        std::fill(state.held.begin(), state.held.end(), 0);
        for (const int owner : state.run_owner)
            if (owner >= 0) ++state.held[static_cast<std::size_t>(owner)];
        lsd.refine_descend();
        correction = lsd.decoding_;
    }
    // The solver keeps lsd_refine at 0, so that its order-0 solve leaves the refinement to the end of `solve`.
    template <typename T>
    static void set_refine_priors(LsdDecoder<T>& lsd, std::shared_ptr<const std::vector<std::int64_t>> weights, int count) {
        if (!lsd.refine_) lsd.refine_ = std::make_unique<lsd_detail::RefineState>();
        lsd.refine_->weights = std::move(weights);
        lsd.refine_->constants = lsd_detail::refine_pipeline_constants(count);
    }

    template <typename T, class Visit>
    static void solve(OsdDecoder<T>& osd, SyndromeView syndrome, std::span<const T> llrs,
                      std::vector<std::uint8_t>& correction, Visit&& visit) {
        Gf2RowEchelonSolver& rows = osd.row_solver_;
        osd.last_satisfied_ = rows.solve(syndrome, llrs.data(), true);
        correction = rows.decoding();
        if (!osd.last_satisfied_) return;
        visit();
        if (!osd.refine_) return;
        // The search's correction takes the place of order 0's in the row solver, which lists a written column once.
        auto& listed = osd.refine_->mark;
        for (const int bit : rows.solution_columns()) listed[static_cast<std::size_t>(bit)] = 1U;
        for (std::size_t bit = 0; bit < correction.size(); ++bit)
            if (correction[bit] != rows.decoding()[bit])
                rows.toggle_solution_column(static_cast<int>(bit), true, std::exchange(listed[bit], 1U) != 0U);
        for (const int bit : rows.solution_columns()) listed[static_cast<std::size_t>(bit)] = 0U;
        osd.refine_after_order0(syndrome, llrs, true);
        correction = rows.decoding();
    }
    template <typename T>
    static std::size_t retained_byte_ceiling(const OsdDecoder<T>& osd) noexcept { return osd.retained_byte_ceiling(); }
    template <typename T>
    static std::size_t retained_byte_ceiling(const LsdDecoder<T>& lsd) noexcept { return lsd.retained_byte_ceiling(); }
    template <typename T>
    static std::size_t bounded_retained_byte_ceiling(const LsdDecoder<T>& lsd) noexcept {
        return lsd.bounded_retained_byte_ceiling();
    }
    template <typename T>
    static void bound_retention(LsdDecoder<T>& lsd) noexcept { lsd.bound_retention(); }

private:
    // The free columns a collecting cluster holds before its growth, as witnesses beside the count it grows for. A held
    // column reduces to zero again: a pivot against itself, which leaves no witness, a free one against its pivots.
    template <typename T>
    static void take_loops(LsdDecoder<T>& lsd) {
        lsd_detail::RefineState& state = *lsd.refine_;
        for (int id = 0; id < lsd.live_clusters_; ++id) {
            if (state.gated[static_cast<std::size_t>(id)] == 0U) continue;
            lsd_detail::Cluster& cluster = lsd.clusters_[static_cast<std::size_t>(id)];
            int left = static_cast<int>(cluster.bits.size()) - cluster.solver.basis_size();
            for (std::size_t at = 0; left > 0 && at < cluster.bits.size(); ++at) {
                const std::size_t before = state.run_bits.size();
                cluster.solver.add_column(cluster.bits[at], cluster.bits[at], &state.run_bits);
                if (state.run_bits.size() == before) continue;
                state.run_end.push_back(state.run_bits.size());
                state.run_owner.push_back(id);
                --left;
            }
        }
    }
    // The turn of cluster `id`, in slot order. While it has fewer than `order` free columns it takes its lowest-LLR
    // neighbour, one a step, for at most `order` steps and one more than its size at the start. A step that meets
    // another cluster goes on with their union, in the slot that keeps it; the union of two valid clusters is valid.
    template <typename T>
    static void grow(LsdDecoder<T>& lsd, int id, SyndromeView syndrome, std::span<const T> llrs, int order) {
        const auto slot = [&lsd](int at) -> auto& { return lsd.clusters_[static_cast<std::size_t>(at)]; };
        const int steps = std::min(order, static_cast<int>(slot(id).bits.size()) + 1);
        for (int step = 0; step < steps; ++step) {
            lsd_detail::Cluster& cluster = slot(id);
            if (!cluster.active || !cluster.valid ||
                static_cast<int>(cluster.bits.size()) - cluster.solver.basis_size() >= order)
                return;
            const int bit = cluster.heap_active ? lsd.heap_best_candidate(cluster) : lsd.find_best_candidate(cluster);
            if (bit < 0) return;
            cluster.valid = false;  // a growth step passes a valid cluster over
            lsd.apply_growth_step(id, bit, syndrome, llrs);
            id = lsd.bit_owner(bit);
            slot(id).valid = true;
        }
    }
};

template <typename T, class Order0>
class HigherOrderSolver {
    static constexpr bool kLsd = std::is_same_v<Order0, LsdDecoder<T>>;

public:
    using Options = HigherOrderOptions<std::conditional_t<kLsd, LsdOptions<T>, OsdOptions<T>>>;
    struct CloneTag {};

    HigherOrderSolver(const PCM& pcm, Options options)
        : options_(checked(options)), pcm_(&pcm), order0_(pcm, order0_options(options)),
          search_(pcm, options.method, options.order), correction_(static_cast<std::size_t>(pcm.bit_count)) {
        if constexpr (!kLsd) rank_ = search_.matrix_rank();
    }
    HigherOrderSolver(const HigherOrderSolver& src, CloneTag)
        : options_(src.options_), pcm_(src.pcm_), order0_(src.order0_, typename Order0::CloneTag{}),
          search_(*src.pcm_, src.options_.method, src.options_.order), rank_(src.rank_), weights_(src.weights_),
          correction_(src.correction_.size()), projection_(src.projection_), logicals_(src.logicals_.size()) {}

    const Options& options() const noexcept { return options_; }

    const std::vector<std::uint8_t>& solve_prevalidated(SyndromeView syndrome, std::span<const T> llrs) {
        if constexpr (kLsd) {
            const auto search = [&](const std::vector<int>& bits, int rank) {
                auto& columns = search_.columns();
                columns.clear();
                for (const int bit : bits) columns.push_back({llrs[static_cast<std::size_t>(bit)], bit});
                search_.run(rank, weights_->data(), correction_.data());
            };
            HigherOrderAccess::solve(order0_, syndrome, llrs, options_.order, correction_, search);
        } else {
            HigherOrderAccess::solve(order0_, syndrome, llrs, correction_, [&]() {
                auto& columns = search_.columns();
                columns.clear();
                for (std::size_t bit = 0; bit < llrs.size(); ++bit) columns.push_back({llrs[bit], static_cast<int>(bit)});
                search_.run(rank_, weights_->data(), correction_.data());
            });
        }
        return correction_;
    }
    const std::vector<std::uint8_t>& solve_logical_prevalidated(SyndromeView syndrome, std::span<const T> llrs) {
        projection_->project_unpacked(solve_prevalidated(syndrome, llrs), logicals_);
        return logicals_;
    }
    bool last_satisfied() const noexcept { return order0_.last_satisfied(); }

    // The seam through which the pipeline hands a repair the channel's prior weights, log((1 - p) / p) in fixed
    // point, at construction and at every channel update. The refinement takes them as they are; the search costs a
    // column log(1 / p).
    int osd_refine_witnesses() const noexcept { return options_.order; }
    void set_osd_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> odds) {
        auto weights = std::make_shared<std::vector<std::int64_t>>();
        const double unit = static_cast<double>(channel_detail::fixed_prior_weight(1.0));
        for (const std::int64_t fixed : *odds) {
            const double llr = static_cast<double>(fixed) / unit;
            const double cost = std::max(llr, 0.0) + std::log1p(std::exp(-std::abs(llr)));
            weights->push_back(channel_detail::fixed_prior_weight(cost));
        }
        weights_ = std::move(weights);
        if constexpr (!kLsd) order0_.set_osd_refine_priors(std::move(odds));
        else if (options_.lsd_refine > 0) HigherOrderAccess::set_refine_priors(order0_, std::move(odds), options_.lsd_refine);
    }

    void set_logical_observables(const PCM& logical, bool) {
        projection_ = std::make_shared<const PackedLogicalProjectionPlan>(PackedLogicalProjectionPlan::build(logical));
        logicals_.assign(static_cast<std::size_t>(logical.check_count), 0U);
    }
    void clear_logical_observables() {
        projection_.reset();
        logicals_.clear();
    }
    bool has_logical_observables() const noexcept { return projection_ != nullptr; }
    int logical_observable_count() const noexcept { return static_cast<int>(logicals_.size()); }
    void set_logical_only(bool) noexcept {}

    std::size_t retained_byte_ceiling() const noexcept {
        return own_bytes(HigherOrderAccess::retained_byte_ceiling(order0_));
    }
    // LSD's: the bounded retention of a worker clone.
    std::size_t bounded_retained_byte_ceiling() const noexcept requires kLsd {
        return own_bytes(HigherOrderAccess::bounded_retained_byte_ceiling(order0_));
    }
    void bound_retention() noexcept requires kLsd { HigherOrderAccess::bound_retention(order0_); }

private:
    static Options checked(Options options) {
        if constexpr (kLsd) {
            if (options.small_cluster_enum_max_bits != 0)
                LDPC_THROW("small_cluster_enum_max_bits does not combine with a higher order");
            checked_lsd_refine(options.lsd_refine);
        }
        return options;
    }
    static Options order0_options(Options options) {
        if constexpr (kLsd) options.lsd_refine = 0;
        return options;
    }
    std::size_t own_bytes(std::size_t order0) const noexcept {
        return retained_ceiling_add(order0, search_.retained_bytes() + correction_.capacity() + logicals_.capacity());
    }

    Options options_;
    const PCM* pcm_;  // the pipeline's shared graph
    Order0 order0_;
    OrderSearch<T> search_;
    int rank_ = 0;  // OSD's: the matrix's
    std::shared_ptr<const std::vector<std::int64_t>> weights_;
    std::vector<std::uint8_t> correction_;
    std::shared_ptr<const PackedLogicalProjectionPlan> projection_;
    std::vector<std::uint8_t> logicals_;
};

template <typename T, class Order0>
struct HigherOrderFamily {
    using Scalar = T;
    using Owner = BpHigherOrderDecoder<T, Order0>;
    using Solver = HigherOrderSolver<T, Order0>;
    using Options = typename Solver::Options;
    using Ensemble = void;
    static constexpr bool kClusterTail = false;
    static constexpr bool kDealsShotsDynamically = true;
    static constexpr const char* kObservableWidthReason = nullptr;
    static constexpr const char* kBatchUnsatisfiedReason = "the repair failed to satisfy one or more batch syndromes";
};

}  // namespace detail

template <typename T, class Order0>
class BpHigherOrderDecoder : public detail::MaintainedPipelineCore<detail::HigherOrderFamily<T, Order0>> {
    using Core = detail::MaintainedPipelineCore<detail::HigherOrderFamily<T, Order0>>;

public:
    using typename Core::CloneTag;
    using Options = typename detail::HigherOrderFamily<T, Order0>::Options;

    BpHigherOrderDecoder(const PCM& pcm, const std::vector<T>& channel_probs, BpOptions<T> bp_options, Options options,
                         const std::vector<int>* bit_order = nullptr, const std::vector<int>* check_order = nullptr,
                         LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Core(pcm, channel_probs, std::move(bp_options), std::move(options), bit_order, check_order, llr_history) {}
    BpHigherOrderDecoder(const BpHigherOrderDecoder& src, CloneTag tag) : Core(src, tag) {}

    const Options& repair() const noexcept { return this->repair_options(); }
    std::uint64_t repair_invocations() const noexcept { return this->last_repair_invocations(); }
};

template <typename T>
using BpOsdHigherOrderDecoder = BpHigherOrderDecoder<T, OsdDecoder<T>>;
template <typename T>
using BpLsdHigherOrderDecoder = BpHigherOrderDecoder<T, LsdDecoder<T>>;

}  // namespace ldpc

#endif  // LDPC_DECODERS_HIGHER_ORDER_HIGHER_ORDER_DECODER_HPP
