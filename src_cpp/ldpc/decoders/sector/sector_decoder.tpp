// sector_decoder.tpp
//
// The member functions of SectorDecoder<T>. sector_decoder.hpp includes this file once, at its end, and states what the
// decoder does.
//
// Four parts are in fragments, each included at its place below:
//
// - sector_decoder_rules.inc: the exact parity rule and the integer codes.
// - sector_decoder_paths.inc: one visit of a sector, the candidates and a complete path.
// - sector_decoder_terminal.inc: the stages after the last path.
// - sector_decoder_entries.inc: the public functions.
//
// The compile-time hooks on visits and repair rows are active only in the test that observes them.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_DECODER_TPP
#define LDPC_DECODERS_SECTOR_SECTOR_DECODER_TPP

#include "../../utils/axis_orders.hpp"
#include "shared/sector_initial_priors.hpp"
#include "shared/sector_schedule.hpp"
#include "shared/sector_execution.hpp"
#include "../../runtime/cpu_topology.hpp"
#include "../bp/cpu/support/decision_parity.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <bit>
#include <cassert>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>
#include <utility>

namespace ldpc {

namespace sector_detail {
// The rows' strict majority of the paths' thresholds (a tie reads 0): the lift seed and an unresolved
// shot's best effort read this one rule (the CUDA gather writes both from one).
inline bool row_majority(std::uint16_t votes, int paths) noexcept { return 2 * int(votes) > paths; }
// The group members a pass over a sector's groups runs between two readings of a team path's settled test
// (sector_simd::GroupArgs::stop); the pass seam's stride where a sector probe sets one.
inline int settled_test_members() noexcept {
#ifdef LDPC_SECTOR_SPLIT_TESTING
    if (const int forced = sector_split_seam::pass_stride.load(std::memory_order_relaxed); forced > 0) return forced;
#endif
    return sector_simd::kSettledTestMembers;
}
// The pass seam (sector_decoder.hpp): the pass the calling thread enters, 0 as it leaves one. Nothing elsewhere.
inline void seam_pass([[maybe_unused]] int pass) noexcept {
#ifdef LDPC_SECTOR_SPLIT_TESTING
    sector_split_seam::pass_now = pass;
    sector_split_seam::pass_reads = 0;
#endif
}
// The lanes of one chunk of kGroupBucketLanes codes where a + b is negative, as bits (no sum may overflow).
inline unsigned negative_sums(const std::int32_t* a, const std::int32_t* b) noexcept {
    static_assert(kGroupBucketLanes == 16);
#if defined(__SSE2__) && !defined(LDPC_NO_ISA_DISPATCH)
    const auto sum = [&](int l) {
        return _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + l)),
                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + l)));
    };
    // The saturating packs keep every sign.
    return static_cast<unsigned>(_mm_movemask_epi8(
        _mm_packs_epi16(_mm_packs_epi32(sum(0), sum(4)), _mm_packs_epi32(sum(8), sum(12)))));
#else
    unsigned bits = 0;
    for (int l = 0; l < kGroupBucketLanes; ++l) bits |= static_cast<unsigned>(a[l] + b[l] < 0) << l;
    return bits;
#endif
}
} // namespace sector_detail

// ---------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------
template <typename T>
typename SectorDecoder<T>::Prepared SectorDecoder<T>::prepare(const std::shared_ptr<const SectorModel>& model,
                                                              const SectorOptions<T>& options) {
    if (!model) LDPC_THROW("sector: model must not be null");
    validate_sector_options(options);
    if (options.path_refill && model->any_negative_llr())
        LDPC_THROW("sector: path_refill requires nonnegative physical priors");
    Prepared prepared{SectorPassPlan(*model, options), prepare_sector_orders(*model, options), nullptr};
    if (sector_uses_hard_reweight(options)) {
        // A window prepares rules from its own parents and groups; its numeric targets use its own alpha0.
        prepared.reweight = std::make_shared<sector_detail::HardReweightPlan>(model);
    }
    if constexpr (std::is_same_v<T, float>) {
        (void)sector_simd::select_sector_kernels_f32(options.backend_cap, options.force_lane_width);
    } else if (options.path_message_precisions.empty()
        ? options.message_precision != SerialEnsembleMessagePrecision::Float
        : std::any_of(options.path_message_precisions.begin(), options.path_message_precisions.end(),
                      [](auto precision) { return precision != SerialEnsembleMessagePrecision::Float; })) {
        if (options.force_lane_width > 1)
            LDPC_THROW("sector: the float64 decoder runs integer local state on the width-1 body only");
    } else {
        (void)sector_simd::select_sector_kernels_f64(options.backend_cap, options.force_lane_width);
    }
    return prepared;
}

template <typename T>
void SectorDecoder<T>::validate_preparation(const std::shared_ptr<const SectorModel>& model,
                                           const SectorOptions<T>& options) {
    (void)prepare(model, options);
}

template <typename T>
SectorDecoder<T>::SectorDecoder(std::shared_ptr<const SectorModel> model,
                                SectorOptions<T> options)
    : model_(std::move(model)), options_(options) {
    // The one validator shared with the bindings' pre-construction check, so
    // the constructor and validate_preparation refuse with the same messages;
    // the constructor keeps the pass plan and the orders it prepared.
    Prepared prepared = prepare(model_, options_);
    path_precisions_.reserve(static_cast<std::size_t>(options_.paths));
    for (int path = 0; path < options_.paths; ++path)
        path_precisions_.push_back(sector_path_message_precision(options_, path));
    path_numerics_ = sector_detail::prepare_sector_path_numerics(options_);
    pass_plan_ = std::make_unique<const SectorPassPlan>(std::move(prepared.passes));
    for (int path = 0; path < options_.paths && !pair_split_; ++path) pair_split_ = splits_pair(path);
    pair_shared_ = splits_pair(0) && visit_work(0, 1) >= kSharedVisitEdges;
    path_rule_.assign(static_cast<std::size_t>(options_.paths), options_.interface_rule);
    for (int path = 0; path < options_.paths; ++path) {
        path_exchange_.push_back(sector_path_exchange(options_, path));
        path_rule_[static_cast<std::size_t>(path)] = path_exchange_.back().rule;
    }
    reweight_ = std::move(prepared.reweight);
    aggregate_ = options_.llr_cap > T(60) ? &SectorDecoder::exact_aggregate_boxplus
                                         : &SectorDecoder::exact_aggregate;
    exact_publish_ = options_.llr_cap > T(60) ? &SectorDecoder::exact_extrinsic_boxplus
                                             : &SectorDecoder::exact_extrinsic;
    exact_lane_ = sector_exact_lane(options_);
    if constexpr (std::is_same_v<T, float>) {
        // Validated: float32, llr_cap <= 60, an exact aggregate and a
        // consuming visit.
        if (exact_lane_) {
            aggregate_ = &SectorDecoder::exact_aggregate_lane;
            exact_publish_ = &SectorDecoder::exact_extrinsic_lane;
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        kernels_ = sector_simd::select_sector_kernels_f32(options_.backend_cap, options_.force_lane_width);
        // The narrow batch set beside an automatic AVX-512 table (batch_lanes), where the cap admits AVX2.
        if (kernels_.width == 16 && options_.force_lane_width == 0) {
            try {
                narrow_kernels_ = sector_simd::select_sector_kernels_f32(options_.backend_cap, 8);
                has_narrow_ = true;
            } catch (const std::exception&) {
            }
        }
        // One shot occupies one lane: the single-shot routes run a W = 1
        // table, which is output-identical to every vector object (the probe
        // holds them byte for byte) and does no work for empty lanes, the
        // scalar definition compiled into the widest admitted flagged object
        // ("avx2-w1-fma": hardware FMA and rounding in the phi polynomial),
        // or the baseline scalar body when the cap admits none.
        single_kernels_ = sector_simd::select_sector_single_kernels_f32(options_.backend_cap);
    } else {
        // The four-lane AVX2 table serves float local state; integer local
        // state pairs a double interface with the width-1 integer body, so it
        // keeps the scalar body (the integer tables have no four-lane form).
        // One shot runs the width-1 scalar body, as the float32 decoder's
        // single-shot routes run a width-1 table.
        single_kernels_ = sector_simd::select_sector_kernels_f64(options_.backend_cap, 1);
        const bool integer_path = std::any_of(path_precisions_.begin(), path_precisions_.end(),
            [](auto precision) { return precision != SerialEnsembleMessagePrecision::Float; });
        kernels_ = integer_path ? single_kernels_
            : sector_simd::select_sector_kernels_f64(options_.backend_cap, options_.force_lane_width);
    }
    if (kernels_.width > 16) {
        LDPC_THROW("sector: lane width above 16 is not representable in the row masks");
    }
    if (std::find(path_precisions_.begin(), path_precisions_.end(), SerialEnsembleMessagePrecision::Float) !=
        path_precisions_.end())
        single_kernel_name_ = single_kernels_.name;
    else if (path_precisions_.front() == SerialEnsembleMessagePrecision::Int16)
        single_kernel_name_ = sector_simd::select_sector_single_kernels_i16(single_kernels_.isa).name;
    else
        single_kernel_name_ = sector_simd::select_sector_single_kernels_i8(single_kernels_.isa).name;
    for (int s = 0; s < 2; ++s) {
        // Each parent projects to at most one group per sector. As many non-empty groups as
        // parents therefore make this projection a permutation of the stochastic parents.
        if (model_->sector(s).columns > 0 && model_->sector(s).columns == model_->parent_count() &&
            model_->sector(1 - s).columns == 0)
            permutation_sector_ = s;
        const std::vector<int>& g = model_->group_of(s);
        for (int j = 0; j < model_->parent_count(); ++j) {
            if (g[static_cast<std::size_t>(j)] >= 0) {
                parents_in_sector_[s].push_back(j);
            }
        }
    }
    orders_ = std::move(prepared.orders);
    build_repair_templates();
    // Per order: 1 where it names every row of its sector exactly once (an iteration in it writes every message).
    order_full_.assign(orders_.size(), 0U);
    for (std::size_t i = 0; i < orders_.size(); ++i) {
        const int rows = model_->local_graph(static_cast<int>(i % 2U)).rows;
        if (orders_[i].size() != static_cast<std::size_t>(rows)) continue;
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(rows), 0U);
        bool full = true;
        for (const int r : orders_[i]) {
            if (r < 0 || r >= rows || seen[static_cast<std::size_t>(r)]) { full = false; break; }
            seen[static_cast<std::size_t>(r)] = 1U;
        }
        order_full_[i] = full ? 1U : 0U;
    }
    if (options_.commit_columns.empty() && model_->observable_count() == 0) options_.commit_votes = 0;
    votes_ = options_.commit_votes;
    // The joint repair weighs a correction by the faults of both sectors, so it needs a record whose earlier commits were
    // whole. A window under proof = logical_sector commits a solution of one sector: what stays open in the other would
    // count against the likelier correction of the next window.
    const bool commits_one_sector = pass_plan_->proof_sector() >= 0 && model_->logical_sector() != -1;
    if (const int s = pass_plan_->inferred_sector(); s >= 0 && options_.joint_repair && !commits_one_sector && !options_.cuda_twin &&
                                                     reweight_ && first_stage_repair()) {
        joint_sector_ = s;
        joint_word_ = sector_detail::commit_words(*model_, options_.commit_columns, s);
        if (votes_ == 0 && votes_on_commits(options_)) votes_ = options_.paths;
        joint_proofs_ = votes_ > 0;
        joint_tables_ = sector_detail::JointLoops(*model_, sector_detail::commit_words(*model_, {}, -1), options_.backend_cap);
    }
    if (votes_ > 0) commit_word_ = sector_detail::commit_words(*model_, options_.commit_columns, pass_plan_->proof_sector());
    set_priors();
    build_node_lane_bank();
#if defined(__aarch64__)
    // The read-back of the row-method node lane: the int16 single-shot table's name gains "-row" where a
    // decoder whose cap admits NEON holds an admitted layout (node_lane_round_row).
    if (node_lane_round_row() && !node_layouts_.empty() && std::string(single_kernel_name_) == "neon-w1-edge")
        single_kernel_name_ = "neon-w1-edge-row";
#endif
    last_bits_.assign(static_cast<std::size_t>(model_->input_parent_count()), 0U);
    last_logicals_.assign(static_cast<std::size_t>(model_->observable_count()), 0U);
    if (model_->observable_count() <= 64) {
        observable_words_.assign(static_cast<std::size_t>(model_->parent_count()), 0U);
        for (std::size_t j = 0; j < observable_words_.size(); ++j)
            for (int p = model_->parent_obs_ptr()[j]; p < model_->parent_obs_ptr()[j + 1]; ++p)
                observable_words_[j] ^= std::uint64_t{1} << model_->parent_obs_ind()[static_cast<std::size_t>(p)];
    }
    prepare_workspaces(1);
    counters_.lane_width = kernels_.width;
    counters_.kernel = kernels_.name;
    // The pass plan holds the certified sector; the enclosing model is construction authority only.
    if (options_.proof == SectorProof::LogicalSector && model_->logical_sector() != -1)
        options_.window_proof_model.reset();
}

template <typename T>
void SectorDecoder<T>::set_priors() {
    // The int8 interface runs on codes; every other path's group rule reads the layout at width 1.
    if (std::is_same_v<T, float> &&
        std::find_if(path_rule_.begin(), path_rule_.end(),
                     [](auto rule) { return rule != SectorInterfaceRule::Exact; }) != path_rule_.end() &&
        std::find_if(path_precisions_.begin(), path_precisions_.end(),
                     [](auto p) { return p != SerialEnsembleMessagePrecision::Int8; }) != path_precisions_.end())
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& g = model_->sector(s);
            group_buckets_[s] = sector_detail::prepare_minsum_group_lanes<T>(g.columns, g.group_parent_ptr.data(),
                g.group_parent_ind.data(), model_->llr().data(), model_->parent_count(), options_.llr_cap);
        }
    lambda_t_.resize(model_->llr().size());
    negative_parents_.clear();
    for (std::size_t j = 0; j < lambda_t_.size(); ++j) {
        lambda_t_[j] = static_cast<T>(model_->llr()[j]);
        if (lambda_t_[j] < T(0)) negative_parents_.push_back(static_cast<int>(j));
    }
    const sector_detail::LiftPlan& forest = model_->lift();
    const auto parents = forest.tree_parents();
    lift_closed_roots_.clear();
    for (int v = 0; v < forest.groups(); ++v)
        if (parents[static_cast<std::size_t>(v)] < 0) lift_closed_roots_.push_back(v);
    lift_height_ = 0;
    for (const int height : forest.tree_heights()) lift_height_ = std::max(lift_height_, height);
    build_initial_tables();
    prepare_refine_priors();
    build_path_tables();
    build_integer_initial_priors();
    certify_finiteness();
    quantization_report_.reset();
    quiet_exchanges_.clear();
    quiet_shots_ = 0;
    set_node_priors();
    fired_fraction_ = -1.0;
    unique_exit_ = options_.paths > 1 && !options_.stop_at_first_valid_path && options_.correction_limit == 0 &&
                   !options_.cuda_twin && model_->certifies_optimum() &&
                   model_->detector_count() <= SectorModel::kUniqueExitMaxDetectors &&
                   (options_.commit_votes == 0 || model_->optimum_check_is_light());
    commit_group_word_.clear();
    if (const int s = pass_plan_->proof_sector(); s >= 0 && !commit_word_.empty())
        for (const int member : model_->canonical_member(s))
            commit_group_word_.push_back(commit_word_[static_cast<std::size_t>(member)]);
    for (const auto* pool : {&workspaces_, &narrow_workspaces_, &single_workspaces_, &whole_workspaces_})
        for (const auto& ws : *pool) bind_priors(*ws);
    if (marginal_tables_)
        for (int s = 0; s < 2; ++s) marginal_tables_[static_cast<std::size_t>(s)].clear();
}

template <typename T>
void SectorDecoder<T>::certify_finiteness() {
    // The finiteness certificate (posterior_finite_): the largest prior a floating visit can install, the
    // cap and the local column degree, in double, with a wide margin for the rounding of stored deltas. A
    // non-finite prior makes the peak infinite (std::max would keep the peak past a NaN), so the certificate
    // fails and the posterior checks run.
    double peak = static_cast<double>(options_.llr_cap);
    const auto widen = [&peak](const std::vector<T>& values) {
        for (const T value : values) {
            const double v = static_cast<double>(value);
            peak = std::isfinite(v) ? std::max(peak, std::fabs(v)) : std::numeric_limits<double>::infinity();
        }
    };
    for (int s = 0; s < 2; ++s) widen(alpha0_[s]);
    for (const RuleTables& tables : rule_tables_)
        for (int s = 0; s < 2; ++s) widen(tables.alpha0[s]);
    for (const HardTargets& targets : hard_targets_)
        for (int s = 0; s < 2; ++s) widen(targets.source[s]);
    const int degree = std::max(model_->local_graph(0).max_col_degree, model_->local_graph(1).max_col_degree);
    posterior_finite_ = std::isfinite(peak) &&
        peak + static_cast<double>(degree) * static_cast<double>(options_.llr_cap) <=
            static_cast<double>(std::numeric_limits<T>::max()) / 16.0;
    repair_rows_finite_ = posterior_finite_ ||
        std::none_of(path_precisions_.begin(), path_precisions_.end(),
                     [](SerialEnsembleMessagePrecision p) { return p == SerialEnsembleMessagePrecision::Float; });
}

// What a workspace holds of the priors: its integer paths' first codes, the aggregate that stays at them, and each
// sector's class row, which is as long as the interface with the most class slots needs (and the zero slot behind them).
template <typename T>
void SectorDecoder<T>::bind_priors(Workspace& ws) const {
    const auto bind = [&](auto& state, int s, const auto& priors, const auto& lanes, const auto& classes) {
        state.initial_prior = priors.data();
        state.installed_prior = nullptr;
        state.code_class_of = nullptr;
        if (lanes.empty() || state.kernels.group_bucket_lanes != sector_detail::kGroupBucketLanes ||
            !state.kernels.code_class_initial)
            return;
        std::size_t most = 0;
        for (std::size_t i = static_cast<std::size_t>(s); i < classes.size(); i += 2U)
            most = std::max(most, static_cast<std::size_t>(classes[i].slots));
        state.code_class.assign(most + static_cast<std::size_t>(sector_detail::kGroupBucketLanes), 0);
    };
    for (int s = 0; s < 2; ++s) {
        SectorState& st = ws.sector[s];
        if (!initial_priors_i8_[s].empty()) bind(st.i8, s, initial_priors_i8_[s], code_lanes_, code_classes_);
        if (initial_priors_i16_[s].empty()) continue;
        bind(st.i16, s, initial_priors_i16_[s], code_lanes16_, code_classes16_);
        st.i16.fixed_aggregate = st.i16.initial_aggregate = false;
    }
}

template <typename T>
template <typename Real>
void SectorDecoder<T>::install_llrs(std::span<const Real> llrs) {
    if (!own_model_) {
        installed_llrs_ = model_->llr();
        model_ = own_model_ = std::make_shared<SectorModel>(*model_);
    }
    own_model_->update_llrs(llrs, reweight_ || options_.path_refill ? 0.0 : -SectorModel::kLlrBound);
    bool changed = false;
    for (int s = 0; s < 2; ++s) touched_[s].assign(static_cast<std::size_t>(model_->sector(s).columns), 0U);
    for (std::size_t j = 0; j < installed_llrs_.size(); ++j) {
        if (installed_llrs_[j] == model_->llr()[j]) continue;
        installed_llrs_[j] = model_->llr()[j];
        changed = true;
        for (int s = 0; s < 2; ++s)
            if (const int a = model_->group_of(s)[j]; a >= 0) touched_[s][static_cast<std::size_t>(a)] = 1U;
    }
    if (changed && reweight_) reweight_->update(model_);
    if (changed) set_priors();
    reset_call_witness();
    counters_.lane_width = kernels_.width;
    counters_.kernel = kernels_.name;
}

// Every order-0 solver is a prevalidated adapter (the ensemble post-process
// driver's) built from the configured options. The sector repair has already
// formed a binary local syndrome and finite clipped reliabilities, and the
// full fallback reads the clipped interface messages, so the per-solve
// revalidation of the public entry is not repeated.
template <typename T>
void SectorDecoder<T>::build_repair_templates() {
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->local_graph(s);
        if (options_.repair == SectorRepair::None || g.rows == 0 || g.columns == 0) continue;
        const PCM local(g.rows, g.columns, g.csr_ptr, g.csr_ind);
        if (options_.repair == SectorRepair::SectorLsd) {
            terminal_owner_.lsd[s] = std::make_unique<LsdSolver>(local, options_.lsd, kSectorLsdRefineMax);
        } else {
            terminal_owner_.osd[s] = std::make_unique<OsdSolver>(local, options_.osd);
        }
    }
    if (options_.fallback != SectorFallback::None &&
        model_->detector_count() > 0 && model_->parent_count() > 0) {
        PCM pcm(model_->detector_count(), model_->parent_count(),
                model_->det_parent_ptr(), model_->det_parent_ind());
        if (options_.fallback == SectorFallback::FullLsd) {
            terminal_owner_.lsd_full = std::make_unique<LsdSolver>(pcm, options_.lsd, kSectorLsdRefineMax);
        } else {
            terminal_owner_.osd_full = std::make_unique<OsdSolver>(pcm, options_.osd);
        }
    }
    allocate_terminal_scratch(terminal_owner_);
    // Price complete post-solve heap ownership before any clone admission.
    // The configured owner is unavoidable and outside the additional-pool
    // budget; scalar and vector workspaces borrow this same owner at slot 0.
    // A slot's LSD solvers run under bounded retention (clone_terminal), so
    // they are priced at its ceiling, a function of the local graph's shape.
    const auto price = [&](const auto& solver) {
        if (solver) terminal_heap_byte_ceiling_ = detail::retained_ceiling_add(
            terminal_heap_byte_ceiling_, detail::retained_ceiling_add(
                sizeof(*solver), slot_solver_ceiling(*solver)));
    };
    for (int s = 0; s < 2; ++s) {
        price(terminal_owner_.lsd[s]); price(terminal_owner_.osd[s]);
    }
    price(terminal_owner_.lsd_full); price(terminal_owner_.osd_full);
    const auto price_scratch = [&](const auto& values) {
        terminal_heap_byte_ceiling_ = detail::retained_ceiling_add(terminal_heap_byte_ceiling_,
            detail::retained_ceiling_mul(2U, detail::retained_ceiling_mul(values.size(), sizeof(values[0]))));
    };
    for (int s = 0; s < 2; ++s) {
        price_scratch(terminal_owner_.local_syndrome[s]); price_scratch(terminal_owner_.local_llrs[s]);
    }
    price_scratch(terminal_owner_.full_syndrome); price_scratch(terminal_owner_.full_llrs);
}

template <typename T>
void SectorDecoder<T>::prepare_refine_priors() {
    const int witnesses = options_.lsd.lsd_refine;
    if (witnesses == 0) return;
    // `solver` reads one solver of a terminal state: the owner's and those of the pool's slots share the weights.
    const auto install = [&](const auto& solver, const std::vector<double>& priors) {
        LsdSolver* const own = solver(terminal_owner_);
        if (!own) return;
        const auto weights =
            std::make_shared<const std::vector<std::int64_t>>(channel_detail::fixed_prior_weights(priors));
        const auto constants = lsd_detail::refine_sector_constants(witnesses);
        const std::size_t before = slot_solver_ceiling(*own);
        own->set_refine_priors(weights, constants);
        terminal_heap_byte_ceiling_ = detail::retained_ceiling_add(
            terminal_heap_byte_ceiling_, slot_solver_ceiling(*own) - before);
        for (int slot = 0; slot < terminal_pool_.constructed(); ++slot)
            solver(terminal_pool_[static_cast<std::size_t>(slot)])->set_refine_priors(weights, constants);
    };
    for (int s = 0; s < 2; ++s)
        install([s](const TerminalState& state) { return state.lsd[s].get(); },
                std::vector<double>(alpha0_[s].begin(), alpha0_[s].end()));
    install([](const TerminalState& state) { return state.lsd_full.get(); }, model_->llr());
}

template <typename T>
void SectorDecoder<T>::allocate_terminal_scratch(TerminalState& terminal) const {
    for (int s = 0; s < 2; ++s) {
        if (terminal.lsd[s] || terminal.osd[s]) {
            const SectorGraph& graph = model_->local_graph(s);
            terminal.local_syndrome[s].assign(static_cast<std::size_t>(graph.rows), 0U);
            terminal.local_llrs[s].assign(static_cast<std::size_t>(graph.columns), T(0));
        }
    }
    if (terminal.lsd_full || terminal.osd_full) {
        terminal.full_syndrome.assign(static_cast<std::size_t>(model_->detector_count()), 0U);
        terminal.full_llrs.assign(static_cast<std::size_t>(model_->parent_count()), T(0));
    }
}

template <typename T>
std::unique_ptr<typename SectorDecoder<T>::TerminalState> SectorDecoder<T>::clone_terminal() const {
    auto slot = std::make_unique<TerminalState>();
    for (int s = 0; s < 2; ++s) {
        if (terminal_owner_.lsd[s]) slot->lsd[s] = std::make_unique<LsdSolver>(
            terminal_owner_.lsd[s]->clone_for_worker());
        if (terminal_owner_.osd[s]) slot->osd[s] = std::make_unique<OsdSolver>(
            terminal_owner_.osd[s]->clone_for_worker());
    }
    if (terminal_owner_.lsd_full) slot->lsd_full = std::make_unique<LsdSolver>(
        terminal_owner_.lsd_full->clone_for_worker());
    if (terminal_owner_.osd_full) slot->osd_full = std::make_unique<OsdSolver>(
        terminal_owner_.osd_full->clone_for_worker());
    // The slot's price (build_repair_templates) is its LSD solvers' bounded
    // ceiling: bound them before any solve runs on them.
    for (auto& lsd : slot->lsd)
        if (lsd) lsd->bound_retention();
    if (slot->lsd_full) slot->lsd_full->bound_retention();
    allocate_terminal_scratch(*slot);
    return slot;  // append only after the whole slot has been constructed
}

template <typename T>
std::vector<std::size_t> SectorDecoder<T>::terminal_retained_bytes() const {
    const auto bytes = [](const TerminalState& terminal) {
        std::size_t total = 0;
        const auto solver = [&](const auto& owned) {
            if (owned) total = detail::retained_ceiling_add(total, sizeof(*owned) + owned->retained_bytes());
        };
        const auto scratch = [&](const auto& values) { total += values.capacity() * sizeof(values[0]); };
        for (int s = 0; s < 2; ++s) {
            solver(terminal.lsd[s]); solver(terminal.osd[s]);
            scratch(terminal.local_syndrome[s]); scratch(terminal.local_llrs[s]);
        }
        solver(terminal.lsd_full); solver(terminal.osd_full);
        scratch(terminal.full_syndrome); scratch(terminal.full_llrs);
        return total;
    };
    std::vector<std::size_t> out{bytes(terminal_owner_)};
    for (int slot = 0; slot < terminal_pool_.constructed(); ++slot)
        out.push_back(bytes(terminal_pool_[static_cast<std::size_t>(slot)]));
    return out;
}

template <typename T>
int SectorDecoder<T>::prepare_terminal_workers(int workers) {
    if (!terminal_heap_byte_ceiling_) return workers;
    // Complete additional owners use the maintained process-share policy only
    // when appending; smaller and warm calls keep retained slots without I/O.
    std::size_t budget = 0;
    const int additional = terminal_pool_.activate_with_resolved_budget(
        workers - 1, 0, terminal_heap_byte_ceiling_,
        [&](int) { return clone_terminal(); }, &budget);
    // A narrower team says why (a warm pool already holds the team, so only an
    // admission that priced the budget can narrow it).
    if (additional + 1 < workers)
        counters_.team_narrowing = runtime::team_narrowing(workers, additional + 1, terminal_slot_byte_ceiling(), budget);
    return additional + 1;
}

template <typename T>
typename SectorDecoder<T>::TerminalState& SectorDecoder<T>::terminal_for_worker(int worker) noexcept {
    return worker == 0 || !terminal_heap_byte_ceiling_ ? terminal_owner_
        : terminal_pool_[static_cast<std::size_t>(worker - 1)];
}

template <typename T>
void SectorDecoder<T>::allocate_workspace(Workspace& ws, const sector_simd::Kernels<T>& kernels,
                                           TerminalState& terminal, std::shared_ptr<StageRows> shared) const {
    ws.terminal = &terminal;
    const int width = kernels.width;
    const std::size_t W = static_cast<std::size_t>(width);
    ws.width = width;
    ws.kernels = &kernels;
    // The integer local state runs the table of the float table's width and
    // object: a width-1 float table (the baseline body or a flagged object's
    // width-1 FMA table) pairs with that object's width-1 integer table.
    const auto has_precision = [&](SerialEnsembleMessagePrecision precision) {
        return std::find(path_precisions_.begin(), path_precisions_.end(), precision) !=
            path_precisions_.end();
    };
    const bool has_float = has_precision(SerialEnsembleMessagePrecision::Float);
    const bool has_i16 = has_precision(SerialEnsembleMessagePrecision::Int16);
    const bool has_i8 = has_precision(SerialEnsembleMessagePrecision::Int8);
    // The float interface state (an int8 path keeps its interface in codes,
    // and so does an int16 path under sector_int16_codes).
    const bool codes16 = has_i16 && sector_int16_codes(options_);
    const bool float_interface = this->float_interface();
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->local_graph(s);
        SectorState& st = ws.sector[s];
        const std::size_t C = static_cast<std::size_t>(g.columns);
        const std::size_t R = static_cast<std::size_t>(g.rows);
        const std::size_t E = static_cast<std::size_t>(g.edge_count);
        // a code interface's codes: an int8 path's (the i8 state) or an int16
        // path's (the i16 state)
        const auto prepare_codes = [&](auto& state) {
            using Q = typename std::decay_t<decltype(state.posterior)>::value_type;
            state.code_alpha.assign(W == 1 ? sector_detail::QuietExchange::row(g.columns) : C * W, Q(0));
            // (the codes behind it stay 0: a member without a group reads the first of them)
            state.code_evidence.assign(static_cast<std::size_t>(model_->sector(s).columns) * W + sector_detail::QuietExchange::kScreen, Q(0));
            state.code_n.assign(N * W, Q(0));
            state.code_dirty_valid = false;  // (the record names rows of the previous width)
            state.code_dirty.reserve(static_cast<std::size_t>(model_->sector(s).columns));  // a threshold never allocates
            if (std::is_same_v<Q, std::int8_t> && width == 1) state.code_word.assign(N, 0);
        };
        auto prepare_integer = [&](auto& state, auto selected) {
            using Q = typename std::decay_t<decltype(state.posterior)>::value_type;
            state.kernels = selected;
            const auto found = std::find_if(path_precisions_.begin(), path_precisions_.end(),
                [](auto precision) {
                    if constexpr (std::is_same_v<Q, std::int16_t>)
                        return precision == SerialEnsembleMessagePrecision::Int16;
                    else return precision == SerialEnsembleMessagePrecision::Int8;
                });
            const auto path = static_cast<std::size_t>(found - path_precisions_.begin());
            const auto& numeric = path_numerics(path);
            if constexpr (std::is_same_v<Q, std::int16_t>) state.quantization = numeric.q16;
            else state.quantization = numeric.q8;
            state.integer_evidence = sector_simd::integer_evidence_exact(g.max_col_degree, state.quantization.storage_cap);
            state.posterior.assign(C * W, Q(0));
            state.messages.assign(W == 1 ? std::max(E, node_slot_extent_[s]) : E * W, Q(0));
            state.message_layout = -1;
            if constexpr (std::is_same_v<Q, std::int16_t>) {
                if (codes16) prepare_codes(state);
                // the batch tile's pair iteration, bound once here under its admission
                if (const auto pairs = sector_simd::select_sector_pair_visit_i16(state.kernels);
                    pairs && pair_iteration_admitted(g))
                    state.kernels.local_visit_h_minsum = pairs;
            } else {
                prepare_codes(state);
            }
        };
        if (has_i16)
            prepare_integer(st.i16, width == 1 ? sector_simd::select_sector_single_kernels_i16(kernels.isa)
                                               : sector_simd::select_sector_kernels_i16(kernels.isa));
        if (has_i8)
            prepare_integer(st.i8, width == 1 ? sector_simd::select_sector_single_kernels_i8(kernels.isa)
                                              : sector_simd::select_sector_kernels_i8(kernels.isa));
        if (has_float) st.posterior.assign(C * W, T(0));
        if (has_float || (has_i16 && options_.prior_policy != SectorPriorPolicy::FixedMarginals) ||
            (has_i8 && reweight_))
            st.new_prior.assign(C * W, T(0));
        if (float_interface) st.evidence.assign(C * W, T(0));
        if (has_float) st.messages.assign(E * W, T(0));
        st.hard.assign(C * W, 0U);
        st.syndrome_mask.assign(R, 0U);
        if (width == 1) st.syndrome_bytes.assign(R, 0U);
    }
    // The scratch of the flooding or vertical visits (LocalVisitArgs::scratch), in the paths' local formats.
    int scratch = 0;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->local_graph(s);
        if (sector_uses_flooding(options_)) scratch = std::max(scratch, g.columns);
        else if (sector_uses_vertical(options_, s)) scratch = std::max(scratch, g.rows + g.edge_count);
    }
    if (scratch > 0) {
        const std::size_t plane = static_cast<std::size_t>(scratch) * W;
        if (has_float) ws.scratch.assign(plane, T(0));
        if (has_i16) ws.scratch16.assign(plane, std::int16_t{0});
        if (has_i8) ws.scratch8.assign(plane, std::int8_t{0});
    }
    if (float_interface) {
        ws.n[0].assign(N * W, T(0));
        ws.n[1].assign(N * W, T(0));
        ws.cavity.assign(N * W, T(0));
        // the deferred cycle-0 threshold's group scratch (publish_float_threshold), its list at full capacity so
        // a threshold never allocates (a failed push would leave its group marked)
        if (width == 1)
            for (int s = 0; s < 2; ++s) {
                ws.negative_groups[s].assign(static_cast<std::size_t>(model_->sector(s).columns) + 1U, 0);
                ws.publish_marked[s].assign(static_cast<std::size_t>(model_->sector(s).columns), 0U);
                ws.publish_list[s].reserve(static_cast<std::size_t>(model_->sector(s).columns));
            }
    }
    if (width == 1 &&
        (kernels.isa == runtime::CpuSimdBackend::Avx2 || kernels.isa == runtime::CpuSimdBackend::Avx512
#if defined(__aarch64__)
         || kernels.isa == runtime::CpuSimdBackend::Neon
#endif
        )) {
        // the vector objects' width-1 tables visit a row's edges in vector
        // lanes and their int16 visit may take the node lane; the integer
        // formats stage the posterior for both
        std::size_t columns = 0, degree = 0;
        for (int s = 0; s < 2; ++s) {
            columns = std::max(columns, static_cast<std::size_t>(model_->local_graph(s).columns));
            degree = std::max(degree, static_cast<std::size_t>(model_->local_graph(s).max_row_degree));
        }
        // (and one spare word: the padded node-lane slot map's inactive lanes land past a sector's columns)
        const std::size_t spare = columns + 1U;
        ws.row_stash.assign((degree + 15U) / 16U * 16U, 0);
        std::size_t slots = 0, tile_slots = 0, tiles = 0, linked = 0;
        for (const auto& layout : node_layouts_) {
            if (!layout.reads.kinds.empty()) linked = std::max(linked, layout.reads.base + layout.slot_col.size());
            slots = std::max(slots, static_cast<std::size_t>(layout.slot_count) * static_cast<std::size_t>(layout.width));
            tile_slots = std::max(tile_slots,
                                  static_cast<std::size_t>(layout.max_tile_slots) * static_cast<std::size_t>(layout.width));
            tiles = std::max(tiles, static_cast<std::size_t>(layout.tile_count));
        }
        for (const auto& row : row_links_) columns = std::max(columns, row.size());
        ws.posterior16.assign(linked, 0);
        if (has_i16 || has_i8) ws.posterior32.assign(std::max(columns, spare), 0);
        if (has_i16 && slots != 0) {
            ws.node_c2b.assign(slots, 0);
            ws.node_pass_one.assign(tile_slots, 0);
            ws.node_tile_syndrome.assign(node_layouts_.size() * tiles, 0U);
            ws.node_tile_shot.assign(node_layouts_.size(), 0U);
        }
    }
    if (has_i8 || codes16) {
        if (has_i8) ws.code_cavity.assign(N * W, 0);
        if (codes16) ws.code_cavity16.assign(N * W, 0);
        // the exact rule's Phi cache (the min-sum bodies never read it)
        if (options_.interface_rule == SectorInterfaceRule::Exact) ws.code_cavity_phi.assign(N * W, 0);
        if (W > 1)
            ws.code_threshold_bound.assign(static_cast<std::size_t>(model_->sector(0).columns +
                                                                    model_->sector(1).columns) * W, 0);
        if (options_.interface_rule == SectorInterfaceRule::Exact && W > 1)
            ws.code_group_min.assign(static_cast<std::size_t>(std::max(model_->sector(0).columns,
                                                                       model_->sector(1).columns)) * W, 0);
        // a width-1 integer table that reads the exact all-groups lanes
        const bool lanes8 = has_i8 && !code_lanes_.empty() &&
            ws.sector[0].i8.kernels.group_bucket_lanes == sector_detail::kGroupBucketLanes;
        const bool lanes16 = codes16 && !code_lanes16_.empty() &&
            ws.sector[0].i16.kernels.group_bucket_lanes == sector_detail::kGroupBucketLanes;
        const std::size_t code_rows = lanes8 || lanes16 ? static_cast<std::size_t>(sector_detail::kGroupBucketLanes) : W;
        ws.code_prefix.assign(static_cast<std::size_t>(model_->census().max_group_size) * code_rows, 0);
        if (lanes8 || lanes16) {
            std::size_t members = 0, row = N, chunk_lanes = 0;
            const auto lanes_of = [&](const auto& x) {
                members = std::max(members, x.lanes.parent.size());
                chunk_lanes = std::max(chunk_lanes, static_cast<std::size_t>(x.lanes.chunks()) *
                                                        static_cast<std::size_t>(sector_detail::kGroupBucketLanes));
            };
            if (lanes8) for (const auto& x : code_lanes_) lanes_of(x);
            if (lanes16) for (const auto& x : code_lanes16_) lanes_of(x);
            for (int s = 0; s < 2; ++s) row = std::max(row, static_cast<std::size_t>(model_->sector(s).columns));
            ws.code_lane_cavity.assign(members, 0);
            ws.mask_list.reserve(N);
            ws.mask_next.reserve(N);
            ws.code_lane_min.assign(chunk_lanes, 0);
            ws.code_lane_negative.assign(chunk_lanes / sector_detail::kGroupBucketLanes, 0U);
            ws.code_lane_phi.assign(members, 0);
            ws.code_lane_stage.assign(row, 0);
            if (lanes16 && ws.sector[0].i16.kernels.quiet_terms) {
                const int columns = std::max(model_->sector(0).columns, model_->sector(1).columns);
                const std::size_t entries = sector_detail::QuietExchange::row(columns);
                ws.quiet_change.assign(entries + sector_detail::QuietExchange::kSpare, 0);
                ws.quiet_limit.assign(entries, 0);
                ws.quiet_marks.assign(static_cast<std::size_t>(columns), 0U);
                ws.quiet_marked.assign(static_cast<std::size_t>(columns), 0);
                ws.quiet_more_change = ws.quiet_change;
                ws.quiet_more_marks = ws.quiet_marks;
                ws.quiet_more_marked = ws.quiet_marked;
            }
        }
        for (int s = 0; s < 2; ++s) {
            ws.negative_groups[s].assign(static_cast<std::size_t>(model_->sector(s).columns) + 1U, 0);
            ws.publish_marked[s].assign(static_cast<std::size_t>(model_->sector(s).columns), 0U);
            ws.publish_list[s].reserve(static_cast<std::size_t>(model_->sector(s).columns));  // as above
        }
    }
    const bool lane_exact = sector_exact_lane(options_);
    const bool exact_rule = std::find(path_rule_.begin(), path_rule_.end(), SectorInterfaceRule::Exact) !=
                            path_rule_.end();
    const std::size_t max_group = static_cast<std::size_t>(model_->census().max_group_size);
    if (float_interface && exact_rule && !lane_exact) {
        ws.exact_prefix.assign(max_group + 1U, 0.0);
    }
    // a table running the width-1 all-groups route reads 16-lane rows
    const std::size_t rows = kernels.group_bucket_lanes ? static_cast<std::size_t>(kernels.group_bucket_lanes) : W;
    if (float_interface && lane_exact) {
        // The lane aggregate's phi cache follows its member layout; the
        // width-1 all-groups route includes the layout's padding lanes.
        std::size_t members = 0;
        for (int s = 0; s < 2; ++s) members = std::max(members, model_->sector(s).group_parent_ind.size());
        ws.lane_member_phi.assign(members * W, T(0));
        ws.lane_member_mask.assign(members, 0U);
        if (W == 1) {
            std::size_t slots = N;
            if (kernels.group_bucket_lanes)
                for (int s = 0; s < 2; ++s) slots = std::max(slots, exact_lanes_[s].lanes.parent.size());
            ws.lane_cavity_phi.assign(slots, T(0));
        }
        ws.lane_prefix.assign(max_group * rows, T(0));
        if (W == 1 && kernels.group_bucket_lanes) {
            std::size_t chunks = 0;
            for (int s = 0; s < 2; ++s) chunks = std::max(chunks, static_cast<std::size_t>(exact_lanes_[s].lanes.chunks()));
            ws.lane_cavity_min.assign(chunks * static_cast<std::size_t>(sector_detail::kGroupBucketLanes), T(0));
        }
    } else if (float_interface && exact_rule && options_.llr_cap <= T(60)) {
        // the exact aggregate's phi tables
        const std::size_t G = static_cast<std::size_t>(std::max(model_->sector(0).columns, model_->sector(1).columns));
        ws.cavity_phi.assign(N * W, 0.0);
        ws.group_parity.assign(G * W, 0U);
        ws.group_zero.assign(G * W, 0);
        ws.group_zero_j.assign(G * W, -1);
        // the cycle-0 publication's class rows on the all-groups route
        if (kernels.group_bucket_lanes) ws.lane_prefix.assign(max_group * rows, T(0));
    }
    ws.flips.resize(N);
    ws.candidate.assign(std::max({N, static_cast<std::size_t>(model_->local_graph(0).rows),
                                  static_cast<std::size_t>(model_->local_graph(1).rows)}), 0);
    ws.lift_seed.assign(N, 0U);
    ws.lift_out.assign(N, 0U);
    if (votes_ > 0) {
        ws.own_vote.assign(W, {});
        ws.best_vote.assign(W, {});
        ws.vote_words.assign(W * static_cast<std::size_t>(options_.paths), 0U);
        ws.vote_count.assign(W, 0);
    }
    ws.lift_u.assign(static_cast<std::size_t>(model_->group_count()), 0U);
    ws.lift_residual.assign(model_->lift().scratch_size(), 0U);
    ws.shifted.assign(W * static_cast<std::size_t>(model_->detector_count()), 0U);
    ws.det_mask.assign(static_cast<std::size_t>(model_->detector_count()), 0U);
    ws.fired.assign(width == 1 ? static_cast<std::size_t>(model_->detector_count()) : 0U, 0);
    ws.fired_in[0] = ws.fired_in[1] = 0;
    ws.parent_mask.assign(N, 0U);
    ws.mask_list.clear();
    ws.mask_listed = true;
    ws.nonzero_parents.assign(N, 0);
    ws.lift_nonzero.assign(W == 1 ? static_cast<std::size_t>(model_->group_count()) : N, 0);
    ws.lane_cost.assign(W, 0.0);
    ws.syndrome_rows.assign(W, nullptr);
    // correction_limit retains one block of W candidates per checkpoint after the lanes' own block
    // (see Workspace::path_conv), then one of the repaired candidates.
    const std::size_t checkpoints = static_cast<std::size_t>(pass_plan_->checkpoint_count());
    const std::size_t blocks = options_.correction_limit > 0 ? checkpoints + 2U : 1U;
    ws.best_support.resize(blocks * W);
    ws.best_cost.assign(blocks * W, 0.0);
    ws.best_valid.assign(blocks * W, 0U);
    ws.best_tier.assign(blocks * W, 0U);
    ws.best_route.assign(blocks * W, static_cast<std::uint8_t>(SectorRoute::Unresolved));
    ws.best_path.assign(blocks * W, -1);
    ws.best_cycle.assign(blocks * W, -1);
    if (options_.correction_limit > 0) {
        ws.k_bound.assign(W, std::numeric_limits<int>::max());
        ws.conv_count.assign(W * checkpoints, 0);
    }
    if (first_stage_repair()) {
        const std::size_t PW = static_cast<std::size_t>(options_.paths) * W;
        const int proof = pass_plan_->proof_sector();
        ws.stage0_saved.assign(PW, 0U);
        const bool price = options_.ensemble_b_price && proof >= 0;
        if (!shared) {
            shared = std::make_shared<StageRows>();
            bool compact = codes16 && !has_i8 && !has_float;
#ifdef LDPC_SECTOR_TRACE_TESTING
            compact = false;  // the trace seam can replace a repair value
#endif
            shared->terminal.resize(PW);
            shared->first.resize(PW);
            if (proof < 0) shared->seed.resize(PW * N);
            for (int s = 0; s < 2; ++s) {
                if (proof >= 0 && s != proof) continue;
                shared->hard[s].resize(PW * static_cast<std::size_t>(model_->sector(s).columns));
                const auto entries = PW * static_cast<std::size_t>(model_->local_graph(s).columns);
                if (compact) shared->input16[s].resize(entries);
                else shared->input[s].resize(entries);
            }
            if (price && !model_->sector(proof).group_parent_ind.empty()) {
                std::size_t rows[2] = {0, 0};  // of messages, of evidence
                for (std::size_t k = 0; k < path_exchange_.size(); ++k) {
                    auto& own = rows[keeps_evidence(k)];
                    shared->price_offset.push_back(own);
                    if (path_exchange_[k].policy != SectorPriorPolicy::HardReweight) own += W;
                }
                shared->price_source.resize(rows[0] * model_->sector(proof).group_parent_ind.size());
                shared->price_evidence.resize(rows[1] * static_cast<std::size_t>(model_->sector(1 - proof).columns));
            }
        }
        ws.stages = std::move(shared);
        for (int s = 0; s < 2; ++s)
            if (proof < 0 || s == proof) ws.stage0_satisfied[s].assign(PW, 0U);
        ws.kept_cost.assign(PW, 0.0);
        ws.kept_valid.assign(PW, 0U);
        ws.stage0_cost.assign(PW, 0.0);
        ws.stage0_ok.assign(PW, 0U);
        if (price) {
            const SectorGraph& g = model_->sector(proof);
            ws.price_abar.assign(static_cast<std::size_t>(g.columns), 0.0);
            ws.price_stamp.assign(static_cast<std::size_t>(g.columns), 0U);
            ws.price_generation = 0;
            int parents = 0;
            for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) parents = std::max(parents, g.group_parent_ptr[a + 1] - g.group_parent_ptr[a]);
            ws.price_sums.assign(static_cast<std::size_t>(parents), 0.0);
        }
    }
    if (options_.correction_limit > 0) ws.path_conv.assign(W, std::numeric_limits<int>::max());
    if (sector_detail::sector_row_repair(options_)) {
        for (int s = 0; s < 2; ++s) {
            const std::size_t C = static_cast<std::size_t>(model_->local_graph(s).columns);
            ws.row_first[s].assign(C * W, T(0));
            ws.row_combined[s].assign(C * W, T(0));
            ws.row_value[s].assign(C, T(0));
        }
        ws.row_first_paths.assign(W, 0);
        ws.row_paths.assign(W, 0);
        ws.row_votes.assign(N * W, 0U);
    }
    ws.zero_syndrome_row.assign(static_cast<std::size_t>(model_->detector_count()), 0U);
    if (joint_sector_ >= 0) {
        ws.joint.candidates.reserve(2U * static_cast<std::size_t>(options_.paths));
        joint_tables_.prepare(ws.joint.loops);
    }
    if (reweight_) {
        std::size_t columns = 0;
        for (int s = 0; s < 2; ++s)
            columns = std::max(columns, static_cast<std::size_t>(model_->local_graph(s).columns));
        if (W > 1)
            ws.hard_row.assign(static_cast<std::size_t>(std::max(model_->sector(0).columns, model_->sector(1).columns)), 0U);
        ws.hard_touched.assign(columns, 0);
        ws.hard_changed.assign(columns, 0);
        ws.hard_mark.assign(columns, 0U);
        ws.hard_old.assign(columns, T(0));
    }
    if (options_.llr_history == LlrHistoryMode::RoundMinimum)
        for (int s = 0; s < 2; ++s) {
            const std::size_t C = static_cast<std::size_t>(model_->local_graph(s).columns) * W;
            if (has_float) ws.sector[s].history.assign(C, T(0));
            if (has_i16) ws.sector[s].i16.history.assign(C, 0);
            if (has_i16 && W == 1) ws.sector[s].i16.numbered_history.assign(C, 0);
            if (has_i8) ws.sector[s].i8.history.assign(C, 0);
        }
    bind_priors(ws);
    ws.counters.reset();
}

template <typename T>
typename SectorDecoder<T>::Workspace& SectorDecoder<T>::workspace(int index) {
    return narrow_call_ ? *narrow_workspaces_[static_cast<std::size_t>(index)] : *workspaces_[static_cast<std::size_t>(index)];
}

template <typename T>
void SectorDecoder<T>::prepare_workspaces(int workers) {
    auto& pool = narrow_call_ ? narrow_workspaces_ : workspaces_;
    while (static_cast<int>(pool.size()) < workers) {
        auto ws = std::make_unique<Workspace>();
        allocate_workspace(*ws, narrow_call_ ? narrow_kernels_ : kernels_, terminal_for_worker(static_cast<int>(pool.size())));
        pool.push_back(std::move(ws));
    }
}

// The team of `resolved` threads that `shots` shots staff, one a worker, and one worker a core: a sibling adds little
// on a long tile, and on a short one the pair spends more in the team's waits than it gains. One inside
// another team.
template <typename T>
int SectorDecoder<T>::batch_team([[maybe_unused]] std::size_t shots, [[maybe_unused]] int resolved) const noexcept {
#ifdef _OPENMP
    if (omp_get_level() != 0 || detail::team_job_depth() != 0) return 1;
    const int workers = std::max(1, worker_rule_.target(shots, resolved));
    return std::min(workers, detail::smt_worker_count(workers, 0));
#else
    return 1;
#endif
}

// Whether whole shots at their best rate outrun tiles whose rounds outgrow the core's L2: where one shot fills the vectors,
// against sixteen lanes always, and against eight, half a vector on AVX2, where beliefs cross between the sectors and the
// shots are sparse (kSparseFiredFraction).
template <typename T>
bool SectorDecoder<T>::whole_shots_lead() const {
    if (!node_lanes_filled_ || !node_lanes()) return false;
    if (kernels_.width > 8) return true;
    if (fired_fraction_ < 0.0) fired_fraction_ = model_->fired_fraction();
    return sectors_exchange() && fired_fraction_ < sector_detail::kSparseFiredFraction;
}

// The lanes of a batch's tiles for `shots` shots on a team of `workers`: the wide set's while it fits the worker's cache
// (sector_detail::tiles_fit), then the narrow set's while that fits, then 1, whole shots on the single-shot route. Where
// one shot fills the lanes (node_visits) nothing is gained by fewer lanes, and shots too few to fill the team's tiles
// (sector_detail::tiles_staffed) run whole. With a check after every iteration a whole shot leaves its visit once it is
// satisfied, while a tile runs on for its slowest lane: such a tile, where whole shots run at their best rate
// (best_whole_rounds), is priced by its rounds alone (rounds_fit), and one whose rounds outgrow the core's L2 gives way to
// whole shots that fill the vectors (whole_shots_lead).
// Vertical paths in int16 leave most lanes empty within one shot (column_batch): such a batch runs full tiles at any
// size, unless its orders are generated layers and its shots fill less than one tile for each worker. The narrow set's
// workspaces are grown on first use, so its bytes are the wide workspace's by lane. An explicit lane width keeps its tiles.
template <typename T>
int SectorDecoder<T>::batch_lanes(std::size_t shots, int workers) const {
    if (node_batch()) return 1;
    if (workspaces_.empty() || kernels_.width < 2 || options_.force_lane_width != 0) return kernels_.width;
    if (column_batch() && every_path_stores(SerialEnsembleMessagePrecision::Int16)) {
        const bool few = !sector_detail::tiles_staffed(shots, kernels_.width, workers, 1);
        return few && options_.layered && whole_shot_options() ? 1 : kernels_.width;
    }
    const std::size_t cache = runtime::worker_cache_bytes(static_cast<std::size_t>(workers));
    const bool nodes = node_visits();
    if (nodes && !sector_detail::tiles_staffed(shots, kernels_.width, workers)) return 1;
    if (nodes && best_whole_rounds()) {
        const std::size_t round = round_bytes(), l2 = runtime::worker_l2_bytes();
        if (l2 != 0 && round > l2 && whole_shots_lead()) return 1;
        return sector_detail::rounds_fit(round, l2, cache) ? kernels_.width : 1;
    }
    const double share = every_path_stores(SerialEnsembleMessagePrecision::Int8) ? sector_detail::kInt8WorkspaceShare
                                                                                 : sector_detail::kWorkspaceShare;
    const std::size_t bytes = priced_workspace_bytes(), lane = bytes / static_cast<std::size_t>(kernels_.width);
    if (sector_detail::tiles_fit(bytes, cache, share)) return kernels_.width;
    if (has_narrow_ && !nodes && sector_detail::tiles_fit(lane * static_cast<std::size_t>(narrow_kernels_.width), cache, share))
        return narrow_kernels_.width;
    return 1;
}

template <typename T>
typename SectorDecoder<T>::Workspace& SectorDecoder<T>::single_workspace(int index) {
    return *single_workspaces_[static_cast<std::size_t>(index)];
}

template <typename T>
typename SectorDecoder<T>::Workspace& SectorDecoder<T>::whole_workspace(int index) {
    return *whole_workspaces_[static_cast<std::size_t>(index)];
}

// One width-1 workspace a worker of the whole-shot set, each with its own terminal state (worker 0 the owner's):
// the workers repair concurrently, so no two share one (the single-shot team's may, where its repair runs on one).
template <typename T>
void SectorDecoder<T>::prepare_whole_workspaces(int workers, std::size_t shots) {
    while (static_cast<int>(whole_workspaces_.size()) < workers) {
        auto ws = std::make_unique<Workspace>();
        allocate_workspace(*ws, single_kernels_, terminal_for_worker(static_cast<int>(whole_workspaces_.size())));
        ws->marginals = marginal_tables();
        whole_workspaces_.push_back(std::move(ws));
    }
    prepare_quiet_exchanges(*whole_workspaces_.front(), shots);
}

template <typename T>
sector_detail::MarginalTable* SectorDecoder<T>::marginal_tables() {
#ifndef LDPC_SECTOR_TRACE_TESTING
    if (!marginal_tables_prepared_ && single_kernels_.isa != runtime::CpuSimdBackend::Scalar &&
        node_layouts_.size() < orders_.size())
        marginal_tables_ = sector_detail::MarginalTable::prepare(*model_, *pass_plan_, options_);
    marginal_tables_prepared_ = true;
#endif
    return marginal_tables_.get();
}

template <typename T>
void SectorDecoder<T>::prepare_single_workspaces(int members) {
    while (static_cast<int>(single_workspaces_.size()) < members) {
        auto ws = std::make_unique<Workspace>();
        // A path worker takes its own terminal state as it enters run_single's team.
        allocate_workspace(*ws, single_kernels_, terminal_owner_,
                           single_workspaces_.empty() ? nullptr : single_workspaces_.front()->stages);
        ws->marginals = marginal_tables();
        single_workspaces_.push_back(std::move(ws));
    }
    prepare_quiet_exchanges(*single_workspaces_.front(), 1);
}

template <typename T>
std::size_t SectorDecoder<T>::state_bytes(const SectorState& st) noexcept {
    std::size_t bytes = 0;
    const auto add = [&](const auto& v) { bytes += v.capacity() * sizeof(v[0]); };
    add(st.posterior); add(st.messages); add(st.new_prior);
    auto add_integer = [&](const auto& q) { add(q.posterior); add(q.messages);
        add(q.code_alpha); add(q.history); add(q.numbered_history); };
    add_integer(st.i16); add_integer(st.i8);
    add(st.syndrome_mask); add(st.syndrome_bytes); add(st.hard);
    add(st.history);
    return bytes;
}

// The bytes of a tile that its rounds read and write: the state of each sector and the rows the two sectors exchange
// (sectors_exchange). The rows a path saves for its repair are written once a path, and stay out.
template <typename T>
std::size_t SectorDecoder<T>::round_bytes() const noexcept {
    if (workspaces_.empty()) return 0;
    const Workspace& ws = *workspaces_.front();
    return state_bytes(ws.sector[0]) + state_bytes(ws.sector[1]) + ws.scratch.size() * sizeof(T) +
           ws.scratch16.size() * sizeof(std::int16_t) + ws.scratch8.size() + (sectors_exchange() ? exchange_bytes(ws) : 0);
}

template <typename T>
std::size_t SectorDecoder<T>::exchange_bytes(const Workspace& ws) noexcept {
    std::size_t bytes = 0;
    const auto add = [&](const auto& v) { bytes += v.capacity() * sizeof(v[0]); };
    auto add_integer = [&](const auto& q) { add(q.code_evidence); add(q.code_n); add(q.code_word); add(q.code_class); };
    for (const auto& st : ws.sector.at) { add(st->evidence); add_integer(st->i16); add_integer(st->i8); }
    add(ws.n[0]); add(ws.n[1]);
    add(ws.cavity); add(ws.code_cavity); add(ws.code_prefix); add(ws.code_cavity_phi); add(ws.code_cavity16);
    add(ws.code_lane_cavity); add(ws.code_lane_phi); add(ws.code_lane_stage); add(ws.code_lane_min); add(ws.code_lane_negative);
    add(ws.code_group_min); add(ws.code_threshold_bound);
    add(ws.exact_prefix); add(ws.lane_cavity_phi); add(ws.lane_prefix); add(ws.lane_member_phi); add(ws.lane_member_mask);
    add(ws.lane_cavity_min);
    add(ws.cavity_phi); add(ws.group_parity); add(ws.group_zero); add(ws.group_zero_j);
    return bytes;
}

template <typename T>
std::size_t SectorDecoder<T>::workspace_bytes() const noexcept {
    if (workspaces_.empty()) return 0;
    const Workspace& ws = *workspaces_.front();
    std::size_t bytes = state_bytes(ws.sector[0]) + state_bytes(ws.sector[1]) + exchange_bytes(ws);
    const auto add = [&](const auto& v) { bytes += v.capacity() * sizeof(v[0]); };
    add(ws.mask_list); add(ws.mask_next);
    add(ws.posterior32); add(ws.posterior16); add(ws.row_stash); add(ws.node_c2b); add(ws.node_pass_one); add(ws.node_tile_syndrome);
    add(ws.scratch); add(ws.scratch16); add(ws.scratch8);
    add(ws.shifted); add(ws.fired); add(ws.best_support); add(ws.flips.bits); add(ws.candidate);
    add(ws.optimum_scratch); add(ws.optimum_y);
    for (int s = 0; s < 2; ++s) { add(ws.row_first[s]); add(ws.row_combined[s]); add(ws.row_value[s]); }
    add(ws.row_first_paths); add(ws.row_paths); add(ws.row_votes);
    if (ws.stages) {
        add(ws.stage0_saved); add(ws.stages->seed); add(ws.stages->terminal); add(ws.kept_valid); add(ws.kept_cost);
        add(ws.stages->first); add(ws.stage0_ok); add(ws.stage0_cost);
        add(ws.price_abar); add(ws.price_stamp); add(ws.price_sums);
        const auto& rows = *ws.stages;
        add(rows.price_offset); add(rows.price_evidence); add(rows.price_source);
        for (int s = 0; s < 2; ++s) { add(ws.stage0_satisfied[s]); add(rows.hard[s]); add(rows.input[s]); add(rows.input16[s]); }
    }
    return bytes;
}

// The price of a tile outside layered int16, in the unit of its share (kWorkspaceShare): the workspace with the rows a
// path saves at full precision, since a packed row takes less memory and as much work, and every correction at a byte a
// parent.
template <typename T>
std::size_t SectorDecoder<T>::priced_workspace_bytes() const noexcept {
    std::size_t bytes = workspace_bytes();
    if (workspaces_.empty()) return bytes;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    bytes += N * workspaces_.front()->best_support.size();
    if (!workspaces_.front()->stages) return bytes;
    const auto& rows = *workspaces_.front()->stages;
    bytes += N * (rows.first.size() + rows.terminal.size());
    const auto held = [](const auto& v) { return v.capacity() * sizeof(v[0]); };
    for (const auto& input : rows.input16) bytes += input.capacity() * sizeof(T) - held(input);
    if (rows.price_offset.empty()) return bytes;
    const auto parents = model_->sector(pass_plan_->proof_sector()).group_parent_ind.size();
    bytes -= held(rows.price_offset) + held(rows.price_evidence) + held(rows.price_source);
    return bytes + rows.price_offset.size() * static_cast<std::size_t>(workspaces_.front()->width) * parents * sizeof(T);
}

#include "sector_decoder_rules.inc"

#include "sector_decoder_paths.inc"

#include "sector_decoder_terminal.inc"

#include "sector_decoder_joint.inc"

// ---------------------------------------------------------------------------
// tile orchestration
// ---------------------------------------------------------------------------
template <typename T>
void SectorDecoder<T>::load_tile(Workspace& ws, const std::uint8_t* const* rows, int lanes) const {
    const int W = ws.width;
    const int D = model_->detector_count();
    const std::vector<std::uint8_t>& shift = model_->syndrome_shift();
    for (int l = 0; l < W; ++l) {
        const bool present = l < lanes;
        const std::uint8_t* src = present ? rows[l] : ws.zero_syndrome_row.data();
        ws.syndrome_rows[static_cast<std::size_t>(l)] = src;
        // (the row, the shift and the workspace bytes are three objects: stated, so the byte loop vectorises)
        std::uint8_t* LDPC_RESTRICT dst = D ? ws.shifted.data() + static_cast<std::size_t>(l) * static_cast<std::size_t>(D)
                                             : ws.shifted.data();
        const std::uint8_t* LDPC_RESTRICT row = src;
        const std::uint8_t* LDPC_RESTRICT flip = shift.data();
        for (int d = 0; d < D; ++d) dst[d] = static_cast<std::uint8_t>((row[d] ^ flip[d]) & 1U);
        ws.best_valid[static_cast<std::size_t>(l)] = 0U;
        ws.best_route[static_cast<std::size_t>(l)] = static_cast<std::uint8_t>(SectorRoute::Unresolved);
        ws.best_path[static_cast<std::size_t>(l)] = -1;
        ws.best_cycle[static_cast<std::size_t>(l)] = -1;
        ws.best_cost[static_cast<std::size_t>(l)] = 0.0;
    }
    const bool rewritten = model_->rewrite_plan(0).active() || model_->rewrite_plan(1).active();
    if (W == 1) {
        // One lane: the detectors that fire and those of the workspace's last shot are the only words to change.
        const std::uint8_t* const sector = model_->detector_sector().data();
        const int* const row = model_->row_of_detector().data();
        const auto put = [&](std::uint8_t bit) {
            for (int i = 0; i < ws.fired_in[0] + ws.fired_in[1]; ++i) {
                const auto d = static_cast<std::size_t>(ws.fired[static_cast<std::size_t>(i)]);
                ws.det_mask[d] = bit;
                if (rewritten) continue;
                SectorState& st = ws.sector[sector[d]];
                st.syndrome_mask[static_cast<std::size_t>(row[d])] = bit;
                st.syndrome_bytes[static_cast<std::size_t>(row[d])] = bit;
            }
        };
        put(0U);
        ws.fired_in[0] = 0;
        ws.fired_in[1] = kernels_.set_bytes(ws.shifted.data(), D, ws.fired.data());
        put(1U);
        for (int i = 0, count = ws.fired_in[1]; i < count; ++i) {
            const int s = sector[ws.fired[static_cast<std::size_t>(i)]];
            ws.fired_in[0] += 1 - s;
            ws.fired_in[1] -= 1 - s;
        }
    } else {
        // Each detector's lane word, a lane's 0/1 bytes ORed in at its bit: one contiguous pass a lane.
        std::uint16_t* LDPC_RESTRICT mask = ws.det_mask.data();
        const std::uint8_t* LDPC_RESTRICT bytes = ws.shifted.data();
        for (int d = 0; d < D; ++d) mask[d] = bytes[d];
        for (int l = 1; l < W; ++l) {
            const std::uint8_t* LDPC_RESTRICT lane = bytes + static_cast<std::size_t>(l) * static_cast<std::size_t>(D);
            for (int d = 0; d < D; ++d) mask[d] = static_cast<std::uint16_t>(mask[d] | (static_cast<unsigned>(lane[d]) << l));
        }
    }
    // A refill can assign a different shot to a lane. Reset here even
    // if an exception prevented the previous tile from being counted.
    ws.refine_lanes = ws.refine_full_lanes = 0U;
    ++ws.loaded_shots;
    for (int s = 0; s < 2; ++s) {
        SectorState& st = ws.sector[s];
        st.satisfied = 0;
        invalidate_hard_state(st);
        if (W == 1 && !rewritten) continue;
        model_->initialise_local_syndrome(s, ws.det_mask.data(), st.syndrome_mask.data());
        for (std::size_t r = 0; r < st.syndrome_bytes.size(); ++r)
            st.syndrome_bytes[r] = static_cast<std::uint8_t>(st.syndrome_mask[r] & 1U);
    }
    if (options_.correction_limit > 0) {
        // No path has converged yet, so no lane has a cutoff bound; the path team also runs on these.
        std::fill(ws.path_conv.begin(), ws.path_conv.end(), std::numeric_limits<int>::max());
        std::fill(ws.k_bound.begin(), ws.k_bound.end(), std::numeric_limits<int>::max());
        std::fill(ws.conv_count.begin(), ws.conv_count.end(), 0);
        std::fill(ws.best_valid.begin() + W, ws.best_valid.end(), 0U);
    }
    std::fill(ws.stage0_saved.begin(), ws.stage0_saved.end(), 0U);
    std::fill(ws.kept_valid.begin(), ws.kept_valid.end(), 0U);
    ws.lanes_proved = 0;
    ws.certified = 0;
    ws.checked = 0;
    ws.exit_armed = false;
    ws.leave = false;
    ws.first_stage = Workspace::FirstStage::Save;
    ws.joint.ran = false;
    ws.left = ws.left_proved = ws.finished = 0;
    ws.own = 0;
    std::fill(ws.vote_count.begin(), ws.vote_count.end(), 0);
}

template <typename T>
void SectorDecoder<T>::save_votes(Workspace& ws, int lane, int path, VoteCarry& carry) const {
    const auto l = static_cast<std::size_t>(lane);
    carry.valid = ws.best_valid[l];
    carry.tier = ws.best_tier[l];
    carry.route = ws.best_route[l];
    carry.cost = ws.best_cost[l];
    carry.path = ws.best_path[l];
    carry.cycle = ws.best_cycle[l];
    carry.best = ws.best_vote[l];
    carry.proved = static_cast<std::uint8_t>((ws.lanes_proved >> lane) & 1U);
    carry.checked = static_cast<std::uint8_t>((ws.checked >> lane) & 1U);
    carry.marks = static_cast<std::uint8_t>(((ws.refine_lanes >> lane) & 1U) | (((ws.refine_full_lanes >> lane) & 1U) << 1));
    ws.refine_lanes &= ~(1U << lane);
    ws.refine_full_lanes &= ~(1U << lane);
    const std::uint64_t* const words = ws.vote_words.data() + l * static_cast<std::size_t>(options_.paths);
    carry.words.assign(words, words + ws.vote_count[l]);
    const ParentList best = ws.best_support[l].parents();
    carry.support.assign(best.begin(), best.end());
    if (path == 0) {
        carry.ends.clear();
        carry.end_support.clear();
    }
    if (ws.kept_valid.empty() || (carry.proved && !joint_proofs_)) return;
    const std::size_t at = static_cast<std::size_t>(path) * static_cast<std::size_t>(ws.width) + l;
    if (!ws.kept_valid[at]) return;
    const ParentList held = ws.stages->terminal[at].parents();
    carry.ends.push_back({ws.kept_cost[at], path, held.size(), ws.kept_valid[at]});
    carry.end_support.insert(carry.end_support.end(), held.begin(), held.end());
}

template <typename T>
void SectorDecoder<T>::load_votes(Workspace& ws, int lane, const VoteCarry& carry) const {
    const auto l = static_cast<std::size_t>(lane);
    ws.best_valid[l] = carry.valid;
    ws.best_tier[l] = carry.tier;
    ws.best_route[l] = carry.route;
    ws.best_cost[l] = carry.cost;
    ws.best_path[l] = carry.path;
    ws.best_cycle[l] = carry.cycle;
    ws.best_vote[l] = carry.best;
    ws.lanes_proved |= static_cast<std::uint32_t>(carry.proved) << lane;
    ws.refine_lanes |= static_cast<std::uint32_t>(carry.marks & 1U) << lane;
    ws.refine_full_lanes |= static_cast<std::uint32_t>(carry.marks >> 1) << lane;
    ws.checked |= static_cast<std::uint32_t>(carry.checked) << lane;
    std::copy(carry.words.begin(), carry.words.end(), ws.vote_words.data() + l * static_cast<std::size_t>(options_.paths));
    ws.vote_count[l] = static_cast<int>(carry.words.size());
    ws.best_support[l].assign(carry.support);
    // Only a whole shot ends here, and a proved one takes no first-stage repair.
    if (ws.width > 1 || (carry.proved && !joint_proofs_)) return;
    ParentList rest = carry.end_support;
    for (const auto& end : carry.ends) {
        ws.kept_cost[keep_end(ws, end.path, 0, static_cast<PathEnd>(end.kind), rest.first(end.weight))] = end.cost;
        rest = rest.subspan(end.weight);
    }
}

template <typename T>
void SectorDecoder<T>::run_tile(Workspace& ws, const std::uint8_t* const* rows, int lanes, bool exit, bool leave,
                                VoteCarry* const* carried, int first) const {
    const int W = ws.width;
    const int D = model_->detector_count();
    load_tile(ws, rows, lanes);
    ws.exit_armed = exit && unique_exit_;
    ws.leave = leave && ws.exit_armed;
    ws.counters.tiles += 1;
    std::uint32_t pending = 0;
    std::uint32_t seeded = 0;
    const bool limited = options_.correction_limit > 0;
    // arrival_cutoff in path order: a lane admits the convergences of the paths it runs until K have converged
    // on it, then leaves the later paths.
    const bool arrival = limited && options_.arrival_cutoff;
    for (int l = 0; l < lanes; ++l) {
        ws.counters.shots += 1;
        const std::uint8_t* shifted = D ? ws.shifted.data() + static_cast<std::size_t>(l) * static_cast<std::size_t>(D)
                                       : ws.shifted.data();
        bool zero = W > 1 || ws.fired_in[0] + ws.fired_in[1] == 0;
        for (int d = 0; W > 1 && d < D && zero; ++d) zero = shifted[d] == 0U;
        if (zero && !model_->any_negative_llr()) {
            // The all-zero shifted syndrome: f = 0 is a proof and, with no
            // negative LLR, the cheapest one (answered without BP).
            ws.best_support[static_cast<std::size_t>(l)].assign({});
            ws.best_valid[static_cast<std::size_t>(l)] = 1U;
            ws.best_tier[static_cast<std::size_t>(l)] = 0U;
            ws.best_cost[static_cast<std::size_t>(l)] = 0.0;
            ws.best_route[static_cast<std::size_t>(l)] = static_cast<std::uint8_t>(SectorRoute::ZeroSyndrome);
        } else if (zero) {
            // With p > 1/2 parents f = 0 is a proof but not necessarily the
            // cheapest: it is seeded as the first candidate and path 0 (every
            // path without stop_at_first_valid_path) competes against it. Under
            // correction_limit it competes at the end, first, with the admitted paths.
            if (!limited && first == 0) consider(ws, l, {}, SectorRoute::ZeroSyndrome, -1, -1, 0.0);
            seeded |= 1U << l;
            pending |= 1U << l;
        } else {
            pending |= 1U << l;
        }
    }
    // Complete paths, in path order. Under the per-path repair a lane this
    // path did not prove is repaired now, from this path's state, and the
    // repaired candidate competes like any proof; under row repair it is
    // added to the lane's rows. A lane the unique-optimum exit certified
    // (consider) runs no later checkpoint (run_path) or path.
    std::uint32_t active = pending;
    const bool every_path = sector_detail::sector_per_path_repair(options_);
    const bool row_repair = sector_detail::sector_row_repair(options_);
    const int checkpoints = pass_plan_->checkpoint_count();
    // A lane is decided once K paths converged on it, and then takes no repaired candidate; under arrival any
    // convergence makes the admitted paths its candidates.
    const auto converged = [&](int l) {
        return ws.conv_count[static_cast<std::size_t>(l) * static_cast<std::size_t>(checkpoints) +
                             static_cast<std::size_t>(checkpoints - 1)];
    };
    const auto decided = [&](int l) {
        return arrival ? converged(l) >= options_.correction_limit
                       : ws.k_bound[static_cast<std::size_t>(l)] != std::numeric_limits<int>::max();
    };
    const bool one_path = carried && W > 1;
    if (one_path) ws.first_stage = Workspace::FirstStage::Skip;
    const int end = one_path ? first + 1 : options_.paths;
    for (int l = 0; first > 0 && l < lanes; ++l) load_votes(ws, l, *carried[l]);
    for (int k = first; k < end && active; ++k) {
        // Under correction_limit best_* holds this path's own best candidate until it is filed below.
        if (limited)
            for (int l = 0; l < lanes; ++l)
                if ((pending >> l) & 1U) {
                    ws.best_valid[static_cast<std::size_t>(l)] = 0U;
                }
        const std::uint32_t ran = active;
        std::uint32_t valid = run_path(ws, k, ran);
        if (ws.left) {  // the other lanes are certified, and those that left are another tile's shots
            pending &= ~ws.left;
            ws.counters.shots -= static_cast<std::uint64_t>(std::popcount(ws.left));
            break;
        }
        if (limited) {
            // File each lane's candidate under the checkpoint its path converged at, count the convergence
            // and refresh the lane's cutoff bound. The last checkpoint can always stop a path, so a proof
            // without convergence belongs to a path cut before the lane's cutoff and is never admitted. Under
            // arrival every convergence a running lane sees is admitted and filed in the first block, and the
            // lane leaves the later paths once K have converged on it (its bound stays unset).
            for (int l = 0; l < lanes; ++l) {
                if (!((pending >> l) & 1U)) continue;
                const int conv = ws.path_conv[static_cast<std::size_t>(l)];
                if (conv >= checkpoints) continue;
                keep_cheaper(ws, static_cast<std::size_t>((1 + (arrival ? 0 : conv)) * W + l), ws,
                             static_cast<std::size_t>(l));
                int* count = ws.conv_count.data() + static_cast<std::size_t>(l) * static_cast<std::size_t>(checkpoints);
                for (int c = conv; c < checkpoints; ++c) ++count[c];
                if (arrival) {
                    if (count[checkpoints - 1] >= options_.correction_limit) active &= ~(1U << l);
                    continue;
                }
                int& bound = ws.k_bound[static_cast<std::size_t>(l)];
                bound = std::numeric_limits<int>::max();
                for (int c = 0; c < checkpoints && bound == std::numeric_limits<int>::max(); ++c)
                    if (count[c] >= options_.correction_limit) bound = c;
            }
        }
        if (every_path) {
            for (int l = 0; l < lanes; ++l) {
                if (((ran & ~valid & ~ws.finished) >> l) & 1U) {
                    // K convergences decided this lane: its paths outside them are no candidates.
                    if (limited && decided(l)) continue;
                    if (repair_outranked(ws, l)) {
#ifndef NDEBUG
                        if (!(((ws.lanes_proved | seeded) >> l) & 1U))
                            LDPC_THROW("sector: a whole-syndrome best on a lane no checkpoint proved or seeded");
#endif
                        continue;
                    }
                    if (repair_lane(ws, l, k)) {
                        valid |= 1U << l;
                        if (limited) keep_cheaper(ws, static_cast<std::size_t>((checkpoints + 1) * W + l), ws, static_cast<std::size_t>(l));
                    }
                }
            }
        }
        if (row_repair && (ran & ~valid)) {
            // Only lanes that fail path 0 can reach the later paths.
            if (k == 0) reset_rows(ws);
            accumulate_rows(ws, ran & ~valid);
        }
        if (options_.stop_at_first_valid_path) {
            active &= ~(valid | seeded);
        }
        active &= ~ws.certified;
        if (votes_ > 0) active &= ~settled_lanes(ws, ran, k + 1);
    }
    if (one_path) {
        // A lane settled or certified ends here. After the last path the others go on as whole shots where a first-stage or a
        // joint repair may follow.
        ws.left = end < options_.paths || joint_proofs_ ? active : ws.stage0_saved.empty() ? 0U : active & ~ws.lanes_proved;
        for (std::uint32_t rest = ws.left; rest; rest &= rest - 1U)
            save_votes(ws, std::countr_zero(rest), first, *carried[std::countr_zero(rest)]);
        ws.counters.shots -= static_cast<std::uint64_t>(std::popcount(ws.left));
        pending &= ~ws.left;
    }
    if (limited) {
        // Each pending lane's answer: the seed first, then the best candidate of the paths converged at or
        // before the lane's cutoff (the earliest checkpoint by which K paths converged), or of every path
        // when no cutoff exists. Under arrival the repaired candidates of the paths the lane ran compete too
        // (none runs a repair once K have converged on it).
        for (int l = 0; l < lanes; ++l) {
            if (!((pending >> l) & 1U)) continue;
            ws.best_valid[static_cast<std::size_t>(l)] = 0U;
            if ((seeded >> l) & 1U) consider(ws, l, {}, SectorRoute::ZeroSyndrome, -1, -1, 0.0);
            const int cutoff = ws.k_bound[static_cast<std::size_t>(l)];
            const int last = cutoff == std::numeric_limits<int>::max() ? checkpoints - 1 : cutoff;
            for (int block = 1; block <= 1 + last; ++block) {
                keep_cheaper(ws, static_cast<std::size_t>(l), ws, static_cast<std::size_t>(block * W + l));
            }
            if (arrival || cutoff == std::numeric_limits<int>::max())
                keep_cheaper(ws, static_cast<std::size_t>(l), ws, static_cast<std::size_t>((checkpoints + 1) * W + l));
        }
    }
    // The first-stage repair: a lane no path's BP proved takes the cheapest of every path's repairs, terminal or
    // first-stage, by the group price under proof = logical_sector (ensemble_b_price), else by configuration cost.
    if (!ws.stage0_saved.empty()) {
        std::uint32_t unproved = pending & ~seeded & ~ws.lanes_proved;
        const auto here = [&](int l) { return [&ws, l](int) { return std::pair<const Workspace*, int>(&ws, l); }; };
        const auto joint = [&](int l) {
            joint_repair(ws, l, [&](JointStart* starts, int count) { joint_run(ws, l, starts, count); });
        };
        // The joint repair opens a shot whose ends are of more than one class. One whose ends agree repairs no first stage.
        // A shot with a proof takes part where every path ran and nothing ended it.
        const std::uint32_t proved = joint_proofs_ ? active & ws.lanes_proved & ~(seeded | ws.certified | ws.left) : 0U;
        std::uint32_t split = 0;
        for (std::uint32_t rest = joint_sector_ >= 0 ? unproved | proved : 0U; rest; rest &= rest - 1U) {
            const int l = std::countr_zero(rest), classes = joint_ends(ws, here(l));
            if (classes > 1 && ((proved >> l) & 1U)) joint(l);
            else if (classes > 1) split |= 1U << l;
            else if (classes == 1 && ((unproved >> l) & 1U)) {
                take_end(ws, l);
                unproved &= ~(1U << l);
            }
        }
        ws.first_stage = Workspace::FirstStage::Only;  // the paths before `first` ran in tiles, which save no state
        for (int k = 0; unproved && k < first; ++k)
            if (pass_plan_->visits(k).size() > 2) run_path(ws, k, unproved, true);
        ws.first_stage = Workspace::FirstStage::Save;
        for (; unproved; unproved &= unproved - 1U) {
            const int l = std::countr_zero(unproved);
            repair_first_stages(ws, l);
            select_first_stage(ws, l, here(l));
            if ((split >> l) & 1U) joint(l);
        }
    }
    std::uint32_t need = 0;
    for (int l = 0; l < lanes; ++l) {
        if (!ws.best_valid[static_cast<std::size_t>(l)]) need |= 1U << l;
    }
    need &= ~ws.left;
    // A lane without a proof ran every path (no path was cut for it, since a cut needs K
    // converged paths), so the workspace holds the last path's state for it, unless it finished that path elsewhere, an
    // earlier path ran again or another lane took the joint repair.
    terminal_stage(ws, need, first > 0 || ws.joint.ran || (need & ws.finished) ? -1 : options_.paths - 1);
    for (int l = 0; l < lanes; ++l) {
        if ((ws.left >> l) & 1U) continue;
        ++route_count(ws.counters, static_cast<SectorRoute>(ws.best_route[static_cast<std::size_t>(l)]));
        if (options_.lsd.lsd_refine > 0) count_refine_shot(ws, l);
    }
}

template <typename T>
void SectorDecoder<T>::count_refine(Workspace& ws, const LsdSolver& solver, int lane, int sector) const {
    const lsd_detail::RefineState* const state = solver.refine_state();
    if (state == nullptr) return;
    const std::uint32_t bit = std::uint32_t{1} << lane;
    if (state->collecting > 0) {
        ++ws.counters.lsd_refine_solves;
        ws.refine_lanes |= bit;
    }
    ws.counters.lsd_refine_admissions += static_cast<std::uint64_t>(state->admissions);
    ws.counters.lsd_refine_witnesses += static_cast<std::uint64_t>(state->captures);
    ws.counters.lsd_refine_moves += static_cast<std::uint64_t>(state->moves);
    if (sector >= 0) {
        const std::size_t s = static_cast<std::size_t>(sector);
        ws.counters.lsd_refine_solves_by_sector[s] += state->collecting > 0 ? 1U : 0U;
        ws.counters.lsd_refine_witnesses_by_sector[s] += static_cast<std::uint64_t>(state->captures);
        ws.counters.lsd_refine_moves_by_sector[s] += static_cast<std::uint64_t>(state->moves);
    }
    if (state->full) {
        ++ws.counters.lsd_refine_arena_full;
        ws.refine_full_lanes |= bit;
    }
}

template <typename T>
void SectorDecoder<T>::count_refine_shot(Workspace& ws, int lane) noexcept {
    const std::uint32_t bit = std::uint32_t{1} << lane;
    ws.counters.lsd_refine_shots += (ws.refine_lanes & bit) != 0U;
    ws.counters.lsd_refine_arena_full_shots += (ws.refine_full_lanes & bit) != 0U;
    ws.refine_lanes &= ~bit;
    ws.refine_full_lanes &= ~bit;
}

// The counter of a route. Every shot is counted in exactly one of them, that of its published route (the repair and
// fallback counters count solves and their successes, which are work witnesses).
template <typename T>
std::uint64_t& SectorDecoder<T>::route_count(Counters& counters, SectorRoute route) noexcept {
    switch (route) {
        case SectorRoute::ZeroSyndrome: return counters.zero_syndrome;
        case SectorRoute::Threshold: return counters.threshold_valid;
        case SectorRoute::Lift: return counters.lift_valid;
        case SectorRoute::SectorRepair: return counters.sector_repair_routes;
        case SectorRoute::FullFallback: return counters.full_fallback_routes;
        case SectorRoute::Unresolved: break;
    }
    return counters.unresolved;
}

// The terminal stage, one definition for the tiled route and the path-parallel
// route so the two publish the same bytes: the row repair of a lane no path
// proved (its rows already hold every path), then the explicit full fallback
// from the last path's state, then the best-effort row of an Unresolved lane:
// the rows' majority seed under row repair, else the last path's thresholded
// beliefs. `held_path` names the path whose state the workspace holds for the
// `need` lanes on entry (-1 when unknown).
template <typename T>
void SectorDecoder<T>::terminal_stage(Workspace& ws, std::uint32_t need, int held_path) const {
    if (!need) return;
    const int W = ws.width;
    const std::size_t N = static_cast<std::size_t>(model_->parent_count());
    const int canonical = options_.paths - 1;
    const bool rows = sector_detail::sector_row_repair(options_);
    if (rows)
        for (int l = 0; l < W; ++l)
            if (((need >> l) & 1U) && repair_rows(ws, l)) need &= ~(1U << l);
    if (!need) return;
    if (held_path != canonical && (!rows || options_.fallback != SectorFallback::None)) {
        run_path(ws, canonical, need, true);
        held_path = canonical;
    }
    if (options_.fallback != SectorFallback::None) {
        for (int l = 0; l < W; ++l) {
            if (!((need >> l) & 1U)) continue;
            if (full_fallback_lane(ws, l)) need &= ~(1U << l);
        }
    }
    for (int l = 0; l < W; ++l) {
        if (!((need >> l) & 1U)) continue;
        // Best effort for an unresolved shot, published beside the Unresolved route byte.
        std::uint8_t* const best = ws.lift_seed.data();
        if (rows)
            for (std::size_t j = 0; j < N; ++j)
                best[j] = sector_detail::row_majority(
                    ws.row_votes[j * static_cast<std::size_t>(W) + static_cast<std::size_t>(l)],
                    ws.row_paths[static_cast<std::size_t>(l)]);
        else gather_beliefs(ws, l, best);
        ws.best_support[static_cast<std::size_t>(l)].assign(set_positions(best, model_->parent_count(), ws.candidate));
    }
}

template <typename T>
template <bool Logical>
void SectorDecoder<T>::publish_row(ParentList parents, std::uint8_t* out, bool packed) const {
    // The row of the empty correction, and the flips of each set parent: its input index, or its observables.
    const std::vector<std::uint8_t>& base = Logical ? model_->logical_shift() : model_->fixed_bits();
    if (packed) detail::pack_binary_row(base.data(), out, base.size());
    else std::copy(base.begin(), base.end(), out);
    const auto flip = [&](int at) {
        if (packed) out[at >> 3] ^= static_cast<std::uint8_t>(1U << (at & 7));
        else out[at] ^= 1U;
    };
    if constexpr (!Logical) {
        for (const int j : parents) flip(model_->original_index()[static_cast<std::size_t>(j)]);
    } else if (!observable_words_.empty()) {  // at most 64 observables: a packed word a parent
        std::uint64_t word = 0;
        for (const int j : parents) word ^= observable_words_[static_cast<std::size_t>(j)];
        for (; word; word &= word - 1U) flip(std::countr_zero(word));
    } else {
        const int* const ptr = model_->parent_obs_ptr().data();
        for (const int j : parents)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) flip(model_->parent_obs_ind()[static_cast<std::size_t>(p)]);
    }
}

template <typename T>
double SectorDecoder<T>::configuration_cost(ParentList parents) const noexcept {
    const double* const llr = model_->llr().data();
    double cost = 0.0;
    for (const int j : parents) cost += llr[j];
    return cost;
}

template <typename T>
void SectorDecoder<T>::finish_tile(Workspace& ws, int lanes, detail::MutableRowsView out,
                                   const std::size_t* shots, std::uint8_t* route_out,
                                   bool logical_output, bool packed) const {
    for (int l = 0; l < lanes; ++l) {
        if ((ws.left >> l) & 1U) continue;
        write_lane(ws, l, out.row(shots[l]).data(), logical_output, packed);
        if (route_out) route_out[shots[l]] = ws.best_route[static_cast<std::size_t>(l)];
    }
}

#include "sector_decoder_entries.inc"

// ---------------------------------------------------------------------------
// group interface rules (floating and int16 local state)
// ---------------------------------------------------------------------------
// The aggregate forms each member's cavity m_{j->s} = clip(lambda_j +
// n_{other->j}) in its group loop and writes the sector input alpha; with
// `install` set it also installs the group columns of a warm visit.
template <typename T>
void SectorDecoder<T>::group_aggregate(Workspace& ws, int s, const T* source_other,
                                       const sector_simd::InstallArgs<T>* install) const {
    const SectorGraph& g = model_->sector(s);
    sector_simd::GroupArgs<T> ga;
    ga.columns = g.columns;
    ga.group_parent_ptr = g.group_parent_ptr.data();
    ga.group_parent_ind = g.group_parent_ind.data();
    ga.cavity = ws.cavity.data();
    ga.lambda = lambda_t_.data();
    ga.other = source_other;
    ga.alpha = ws.sector[s].new_prior.data();
    ga.install = install;
    ga.cap = options_.llr_cap;
    set_group_buckets(ws, s, ga);
    ws.kernels->minsum_aggregate(ga);
}

// The publication of the visit's evidence back to the parents: cycle 0 from
// the prepared exclusions of the other members' priors, later visits from
// the cavities the aggregate stored.
template <typename T>
void SectorDecoder<T>::group_publish(Workspace& ws, int path, int s, bool initial, T* target) const {
    assert(float_interface());
    const SectorGraph& g = model_->sector(s);
    sector_simd::GroupArgs<T> ga;
    ga.columns = g.columns;
    ga.group_parent_ptr = g.group_parent_ptr.data();
    ga.group_parent_ind = g.group_parent_ind.data();
    ga.cavity = ws.cavity.data();
    ga.evidence = ws.sector[s].evidence.data();
    ga.out = target;
    ga.cap = options_.llr_cap;
    set_group_buckets(ws, s, ga);
    if (initial) {
        ga.excl_mag = path_excl_mag(path, s);
        ga.excl_neg = path_excl_neg(path, s);
        ws.kernels->minsum_extrinsic_initial(ga);
    } else {
        ws.kernels->minsum_extrinsic(ga);
    }
}

// ---------------------------------------------------------------------------
// per-path exchange records and the hard-reweight path
// ---------------------------------------------------------------------------
// One table per distinct non-configured rule of the paths, from the shared
// preparation (the configured rule's tables are alpha0_ and excl0_*); and per
// distinct (cycle-0 table, weight) of the hard paths, the prepared targets of
// each source sector from that table's alpha0 of the target sector.
template <typename T>
void SectorDecoder<T>::build_path_tables() {
    rule_tables_.clear();
    hard_targets_.clear();
    path_table_.assign(static_cast<std::size_t>(options_.paths), -1);
    path_targets_.assign(static_cast<std::size_t>(options_.paths), -1);
    std::vector<T> phi;
    std::vector<double> wide, prefix;
    for (int path = 0; path < options_.paths; ++path) {
        const SectorInterfaceRule rule = path_exchange_[static_cast<std::size_t>(path)].rule;
        if (rule == options_.interface_rule) continue;
        auto found = std::find_if(rule_tables_.begin(), rule_tables_.end(),
                                  [rule](const RuleTables& t) { return t.rule == rule; });
        if (found == rule_tables_.end()) {
            RuleTables tables;
            tables.rule = rule;
            SectorOptions<T> o = options_;
            o.interface_rule = rule;
            for (int s = 0; s < 2; ++s)
                sector_detail::initial_local_priors<T>(*model_, o, s, tables.alpha0[s],
                    {tables.excl_mag[s], phi, wide, tables.excl_neg[s], prefix}, float_interface());
            rule_tables_.push_back(std::move(tables));
            found = rule_tables_.end() - 1;
        }
        path_table_[static_cast<std::size_t>(path)] = static_cast<int>(found - rule_tables_.begin());
    }
    if (!reweight_) return;
    const auto prepare = [&](HardTargets& targets, int path, double weight) {
        targets.weight = weight;
        targets.table = path_table_[static_cast<std::size_t>(path)];
        for (int source = 0; source < 2; ++source)
            targets.source[source] = reweight_->targets<T>(source,
                std::span<const T>(path_alpha0(path, 1 - source), static_cast<std::size_t>(model_->local_graph(1 - source).columns)), weight);
    };
    if (joint_sector_ >= 0) prepare(joint_targets_, 0, 1.0);
    for (int path = 0; path < options_.paths; ++path) {
        const SectorPathExchange& e = path_exchange_[static_cast<std::size_t>(path)];
        if (e.policy != SectorPriorPolicy::HardReweight) continue;
        const int table = path_table_[static_cast<std::size_t>(path)];
        auto found = std::find_if(hard_targets_.begin(), hard_targets_.end(), [&](const HardTargets& h) {
            return h.table == table && h.weight == e.hard_reweight_weight;
        });
        if (found == hard_targets_.end()) {
            prepare(hard_targets_.emplace_back(), path, e.hard_reweight_weight);
            found = hard_targets_.end() - 1;
        }
        path_targets_[static_cast<std::size_t>(path)] = static_cast<int>(found - hard_targets_.begin());
    }
}

template <typename T>
const T* SectorDecoder<T>::path_alpha0(int path, int s) const noexcept {
    const int table = path_table_[static_cast<std::size_t>(path)];
    return table < 0 ? alpha0_[s].data() : rule_tables_[static_cast<std::size_t>(table)].alpha0[s].data();
}

template <typename T>
const T* SectorDecoder<T>::path_excl_mag(int path, int s) const noexcept {
    const int table = path_table_[static_cast<std::size_t>(path)];
    return table < 0 ? excl0_mag_[s].data() : rule_tables_[static_cast<std::size_t>(table)].excl_mag[s].data();
}

template <typename T>
const std::uint8_t* SectorDecoder<T>::path_excl_neg(int path, int s) const noexcept {
    const int table = path_table_[static_cast<std::size_t>(path)];
    return table < 0 ? excl0_neg_[s].data() : rule_tables_[static_cast<std::size_t>(table)].excl_neg[s].data();
}

template <typename T>
bool SectorDecoder<T>::worker_terminals() const noexcept {
    return sector_detail::sector_per_path_repair(options_) ||
           options_.intervisit_repair != SectorIntervisitRepair::Off || reweight_ != nullptr;
}

// The certified source row of each lane is the opposite sector's local proof,
// else one order-0 projected repair of its current posterior (counted, and
// standing as its certified decisions until its next visit, as an intervisit
// solve does), else none. Every lane's prior is the path's cycle-0 marginal,
// lowered on the certified lanes by the rules of their row; under `sparse` the
// posterior of every column whose prior differs from the sector's last install
// is refolded (prior, then the column's messages in CSC order: warm_fold's
// arithmetic) and every other column keeps its posterior. Only the columns the
// last install or this certificate lowers can differ, so the work is
// O(columns) compares and O(lowered) folds per lane; every other install
// resets the priors in one pass over the columns. On int16 state `sparse`
// means the last install was the path's initial codes under their headroom
// (run_sector_visit): the posterior is those codes plus the stored messages
// with no saturation, a lowered prior's code lies in [1, initial code], so the
// dense install's codes are the posterior plus the change of code, added on
// the columns this certificate lowers (the install's one saturating adddelta).
template <typename T>
void SectorDecoder<T>::hard_reweight_prior(Workspace& ws, int path, int s, std::uint32_t lanes,
                                           bool sparse) const {
    const int source = 1 - s;
    SectorState& from = ws.sector[source];
    const std::uint32_t all = ws.width >= 32 ? ~0U : (1U << ws.width) - 1U;
    // Establish every lane before a repaired write, so a later check cannot overwrite it.
    ensure_satisfied(ws, source, all);
    ensure_hard_bytes(ws, source);
    if (ws.terminal->lsd[source] || ws.terminal->osd[source]) {
        for (int lane = 0; lane < ws.width; ++lane) {
            const std::uint32_t bit = 1U << lane;
            if (!(lanes & bit) || (from.satisfied & bit) || (from.repair_attempted & bit)) continue;
            ++ws.counters.auxiliary_repairs;
            if (solve_local_lane(ws, source, lane)) ++ws.counters.auxiliary_repair_valid;
        }
    }
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::source_certificate(*this, ws, path, source);
#endif
    const SectorGraph& local = model_->local_graph(s);
    SectorState& st = ws.sector[s];
    const std::size_t W = static_cast<std::size_t>(ws.width);
    const T* a0 = path_alpha0(path, s);
    const int groups = model_->sector(source).columns;
    const T* targets = ws.targets->source[source].data();
    std::uint8_t* mark = ws.hard_mark.data();
    T* old = ws.hard_old.data();
    int* changed = ws.hard_changed.data();
    const bool refold = sparse && ws.precision == SerialEnsembleMessagePrecision::Float;
    auto& codes = st.i16;
    const bool delta = sparse && ws.precision == SerialEnsembleMessagePrecision::Int16;
    // Without a refold no column's old prior is read: every lane returns to alpha0, a column's lane row at a time
    // (an equal prior keeps its bits, as the refold's scan keeps them).
    if (!refold && W == 1) {
        // One lane: a contiguous select the compiler vectorises.
        T* lane = st.new_prior.data();
        for (int c = 0; c < local.columns; ++c) lane[c] = lane[c] == a0[c] ? lane[c] : a0[c];
    } else if (!refold) {
        for (int c = 0; c < local.columns; ++c) {
            T* lane = st.new_prior.data() + static_cast<std::size_t>(c) * W;
            for (std::size_t l = 0; l < W; ++l) lane[l] = lane[l] == a0[c] ? lane[l] : a0[c];
        }
    }
    for (std::size_t l = 0; l < W; ++l) {
        T* prior = st.new_prior.data() + l;
        // Candidates (refold only): every column the last install lowered (reset
        // to alpha0) and every column this certificate lowers, each once with its old prior.
        int count = 0;
        for (int c = 0; refold && c < local.columns; ++c) {
            T& value = prior[static_cast<std::size_t>(c) * W];
            if (value == a0[c]) continue;
            old[c] = value;
            mark[c] = 1U;
            value = a0[c];
            changed[count++] = c;
        }
        if (((lanes & from.satisfied) >> l) & 1U) {
            const std::uint8_t* row = from.hard.data();
            if (W > 1) {
                copy_lane(from.hard.data(), ws.width, static_cast<int>(l), static_cast<std::size_t>(groups), ws.hard_row.data());
                row = ws.hard_row.data();
            }
            int* touched = ws.hard_touched.data();
            const int lowered = reweight_->install_targets(source, row, targets, a0, prior, W, touched);
            for (int k = 0; k < lowered; ++k) {
                const int c = touched[k];
                if (delta) {
                    const auto i = static_cast<std::size_t>(c) * W;
                    const auto& q = codes.quantization;
                    codes.posterior[i + l] = q.update_posterior(codes.posterior[i + l],
                        q.quantize(static_cast<double>(prior[i])), codes.initial_prior[c]);
                }
                if (!refold || mark[c]) continue;
                old[c] = a0[c];
                mark[c] = 1U;
                changed[count++] = c;
            }
        }
        for (int k = 0; k < count; ++k) {
            const auto c = static_cast<std::size_t>(changed[k]);
            mark[c] = 0U;
            if (prior[c * W] == old[c]) continue;
            T value = prior[c * W];
            for (int e = local.csc_ptr[c]; e < local.csc_ptr[c + 1]; ++e)
                value += st.messages[static_cast<std::size_t>(local.csc_edge[static_cast<std::size_t>(e)]) * W + l];
            st.posterior[c * W + l] = value;
        }
    }
    if (delta) codes.installed_prior = nullptr;  // the posterior now starts from the lowered codes
}

// A width-1 workspace whose table runs the all-groups entries reads the
// sector's layout; every other workspace leaves the fields empty and runs the
// per-group bodies.
template <typename T>
void SectorDecoder<T>::set_group_buckets(const Workspace& ws, int s, sector_simd::GroupArgs<T>& ga) const noexcept {
    const sector_detail::MinSumGroupLanes<T>& b = group_buckets_[s];
    if (ws.width != 1 || ws.kernels->group_bucket_lanes != sector_detail::kGroupBucketLanes || b.lanes.chunk.empty())
        return;
    ga.bucket_chunks = b.lanes.chunks();
    ga.bucket_chunk = b.lanes.chunk.data();
    ga.bucket_group = b.lanes.group.data();
    ga.bucket_parent = b.lanes.parent.data();
    ga.bucket_lambda = b.lanes.lambda.data();
    ga.bucket_excl_mag = b.excl_mag.data();
    ga.bucket_excl_neg = b.excl_neg.data();
}

// The exact entries read the exact all-groups layout on such a workspace
// (an exact phi-form owner); the cycle-0 publication also reads the classes
// over it and the workspace's 16-lane class rows.
template <typename T>
template <typename Args>
void SectorDecoder<T>::set_exact_lanes(Workspace& ws, int s, Args& a) const noexcept {
    assert(float_interface());
    const sector_detail::ExactGroupLanes<T>& x = exact_lanes_[s];
    if (ws.width != 1 || ws.kernels->group_bucket_lanes != sector_detail::kGroupBucketLanes || x.chunk.empty()) return;
    a.bucket_chunks = x.lanes.chunks();
    a.bucket_chunk = x.lanes.chunk.data();
    a.bucket_group = x.lanes.group.data();
    a.bucket_parent = x.lanes.parent.data();
    if constexpr (std::is_same_v<Args, sector_simd::ExactInitialArgs<T>>) {
        a.lane_class_chunk = x.chunk.data();
        a.lane_class_slot = x.slot.data();
        a.lane_class_negative = x.negative.data();
        a.lane_class_phi = x.phi.data();
        a.lane_scratch = ws.lane_prefix.data();
    }
}

// The exact code entries read the interface's all-groups lanes on a width-1
// workspace whose integer table runs them (its scratch is sized then).
template <typename T>
template <typename Q>
void SectorDecoder<T>::set_code_lanes(Workspace& ws, int s, sector_simd::GroupArgs<Q>& ga) const noexcept {
    const auto* lanes = group_lanes<Q>(ws);
    if (lanes == nullptr || ws.code_lane_stage.empty() || ws.width != 1) return;
    const sector_detail::CodeGroupLanes<Q>& x = lanes[s];
    if (x.lanes.chunk.empty()) return;
    ga.bucket_chunks = x.lanes.chunks();
    ga.bucket_chunk = x.lanes.chunk.data();
    ga.bucket_group = x.lanes.group.data();
    ga.bucket_parent = x.lanes.parent.data();
    ga.bucket_lambda = x.lanes.lambda.data();
    ga.bucket_excl_neg = x.parity.data();
    ga.bucket_excl_zero = x.zero.data();
    ga.bucket_excl_phi = x.excl_phi.data();
    ga.bucket_cavity = ws.code_lane_cavity.data();
    ga.bucket_cavity_phi = ws.code_lane_phi.data();
    ga.bucket_stage = ws.code_lane_stage.data();
    ga.bucket_cavity_min = ws.code_lane_min.data();
    // The constant rows read lambda_q as the cavity: exact where the path's cap is the interface's cap code,
    // which bounds every lambda_q (both are the format's code of llr_cap).
    if (ga.table != nullptr && ga.cap == ga.table->C) {
        ga.bucket_constant = x.constant.data();
        ga.bucket_constant_phi = x.constant_phi.data();
    }
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SECTOR_DECODER_TPP
