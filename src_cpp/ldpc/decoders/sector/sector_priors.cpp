// sector_priors.cpp
//
// What follows from the priors of a sector model: the canonical lift, the cost
// bound of the unique optimum, the rules of hard reweighting and the priors and
// exclusions in integer codes. A constructor and an update of the priors both
// run these functions, and each writes its tables in place, so an update keeps
// their memory.
//
// Compiled with the package's baseline instructions, like every caller.

#include "sector_code_lanes.hpp"
#include "shared/sector_model.hpp"
#include "shared/sector_phi_table.hpp"
#include "shared/sector_reweight_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ldpc {

namespace sector_detail {

void LiftPlan::grow(const std::vector<double>& cost) {
    const int boundary = groups_;
    const bool priced = cost.size() == endpoints_.size();
    const auto before = [&](int x, int y) {
        const double a = priced ? std::fabs(cost[static_cast<std::size_t>(x)]) : 0.0;
        const double b = priced ? std::fabs(cost[static_cast<std::size_t>(y)]) : 0.0;
        return a != b ? a < b : x < y;
    };
    const std::size_t vertices = static_cast<std::size_t>(groups_) + 1;
    parent_.assign(vertices, -2);
    parent_edge_.assign(vertices, -1);
    order_.clear();
    order_.reserve(vertices);
    steps_.clear();
    closed_roots_.clear();
    // The free-boundary component is rooted at the boundary first, so
    // every vertex with a path to a boundary parent lifts freely; the
    // remaining components are closed and carry a root parity proof.
    for (int pass = 0; pass <= groups_; ++pass) {
        const int root = pass == 0 ? boundary : pass - 1;
        if (parent_[static_cast<std::size_t>(root)] != -2) {
            continue;
        }
        parent_[static_cast<std::size_t>(root)] = -1;
        const std::size_t start = order_.size();
        order_.push_back(root);
        for (std::size_t k = start; k < order_.size() && order_.size() < vertices; ++k) {
            const int v = order_[k];
            const std::size_t found = order_.size();
            for (int p = adj_ptr_[static_cast<std::size_t>(v)];
                 p < adj_ptr_[static_cast<std::size_t>(v) + 1]; ++p) {
                const auto u = static_cast<std::size_t>(adj_vertex_[static_cast<std::size_t>(p)]);
                const int edge = adj_edge_[static_cast<std::size_t>(p)];
                if (parent_[u] == -2) {
                    parent_[u] = v;
                    parent_edge_[u] = edge;
                    order_.push_back(static_cast<int>(u));
                } else if (parent_[u] == v && before(edge, parent_edge_[u])) {
                    parent_edge_[u] = edge;
                }
            }
            if (order_.size() < vertices)
                std::sort(order_.begin() + static_cast<std::ptrdiff_t>(found), order_.end(), [&](int x, int y) {
                    return before(parent_edge_[static_cast<std::size_t>(x)], parent_edge_[static_cast<std::size_t>(y)]);
                });
        }
    }
    // `lift`'s schedule: the reverse BFS order's non-root vertices
    // (children before parents), the boundary dropped, the closed roots
    // after. A root's residual is final once its own component's vertices
    // ran and components are disjoint, so checking every root last decides
    // what checking each in order does. The parents and edges stay the
    // forest's own arrays (tree_parents, tree_edges).
    for (std::size_t k = order_.size(); k-- > 0;) {
        const int v = order_[k];
        if (v == boundary) continue;
        (parent_[static_cast<std::size_t>(v)] < 0 ? closed_roots_ : steps_).push_back(v);
    }
    closed_components_ = static_cast<int>(closed_roots_.size());
}

}  // namespace sector_detail

template <typename Real>
void SectorModel::update_llrs(std::span<const Real> llrs, double least) {
    // + 0.0 turns -0.0 into 0.0
    const auto bounded = [least](double llr) { return (llr < kLlrBound ? (llr > least ? llr : least) : kLlrBound) + 0.0; };
    const std::size_t n = llr_.size();
    bool changed = false;
    const auto write = [&](std::size_t j, Real given) {
        const double llr = bounded(static_cast<double>(given));
        changed |= llr != llr_[j];
        llr_[j] = llr;
    };
    if (n == fixed_bits_.size()) {
        const std::size_t count = std::min(n, llrs.size());
        for (std::size_t j = 0; j < count; ++j) write(j, llrs[j]);
    } else {
        for (std::size_t j = 0; j < n; ++j)
            if (const auto parent = static_cast<std::size_t>(original_index_[j]); parent < llrs.size()) write(j, llrs[parent]);
    }
    if (changed) prepare_priors();
}
template void SectorModel::update_llrs<float>(std::span<const float>, double);
template void SectorModel::update_llrs<double>(std::span<const double>, double);

void SectorModel::prepare_priors() {
    lift_.grow(llr_);
    // Canonical-lift tables: f0 = [lambda < 0], each group's f0 parity and its cheapest member (least
    // |lambda|, the lowest parent id on ties: a group lists its members in ascending order).
    canonical_f0_.resize(llr_.size());
    census_.negative_llr_parents = 0;
    for (std::size_t j = 0; j < llr_.size(); ++j) {
        canonical_f0_[j] = llr_[j] < 0.0;
        census_.negative_llr_parents += canonical_f0_[j];
    }
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = sectors_[s];
        canonical_parity_[s].resize(static_cast<std::size_t>(g.columns));
        canonical_member_[s].resize(static_cast<std::size_t>(g.columns));
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) {
            int member = -1;
            double least = 0.0;
            std::uint8_t parity = 0U;
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k) {
                const int j = g.group_parent_ind[static_cast<std::size_t>(k)];
                const double cost = std::fabs(llr_[static_cast<std::size_t>(j)]);
                parity ^= canonical_f0_[static_cast<std::size_t>(j)];
                if (member < 0 || cost < least) {
                    member = j;
                    least = cost;
                }
            }
            canonical_parity_[s][a] = parity;
            canonical_member_[s][a] = member;
        }
    }
    // unique_optimum's cost bound. A sum of n positive doubles rounds by at most (n + 2) 2^-52 of itself,
    // generously: the decoder's cost sums (n up to the parent count), y and the dual sums (n up to the
    // largest parent degree, plus two). With the cheapest prior c_min, a correction x other than E then
    // scores J(x) - J(E) >= (margin - 2 e_y - e_sum) c_min - (e_y + 2 e_sum) J(E) in the decoder's
    // arithmetic, positive below the bound.
    double cheapest = std::numeric_limits<double>::infinity();
    int degree = 0;
    for (std::size_t j = 0; j < llr_.size(); ++j) {
        cheapest = std::min(cheapest, llr_[j]);
        degree = std::max(degree, parent_det_ptr_[j + 1] - parent_det_ptr_[j]);
    }
    const auto rounding = [](double terms) { return (terms + 2.0) * 0x1p-52; };
    const double e_sum = rounding(static_cast<double>(llr_.size())), e_y = rounding(degree + 2.0);
    const double room = kOptimumMargin - 2.0 * e_y - e_sum;
    if (!llr_.empty() && cheapest > 0.0 && room > 0.0)
        optimum_cost_bound_ = cheapest * room / (e_y + 2.0 * e_sum) * (1.0 - e_sum);
    else
        optimum_cost_bound_ = 0.0;
    // unique_optimum's tables: on each detector the cheapest parent's cost and index, and the cheapest cost
    // among its other parents (infinity for none).
    if (detector_count_ > kUniqueExitMaxDetectors) return;
    other_cost_.resize(2 * static_cast<std::size_t>(detector_count_));
    other_parent_.resize(static_cast<std::size_t>(detector_count_));
    for (std::size_t d = 0; d < static_cast<std::size_t>(detector_count_); ++d) {
        double first = std::numeric_limits<double>::infinity(), second = first;
        int cheapest_parent = -1;
        for (int p = det_parent_ptr_[d]; p < det_parent_ptr_[d + 1]; ++p) {
            const int q = det_parent_ind_[static_cast<std::size_t>(p)];
            const double cost = llr_[static_cast<std::size_t>(q)];
            if (cost < first) {
                second = first;
                first = cost;
                cheapest_parent = q;
            } else {
                second = std::min(second, cost);
            }
        }
        other_cost_[2 * d] = first;
        other_cost_[2 * d + 1] = second;
        other_parent_[d] = cheapest_parent;
    }
}

void SectorModel::prepare_near() {
    if (detector_count_ > kUniqueExitMaxDetectors) return;
    std::vector<std::vector<int>> shared(static_cast<std::size_t>(detector_count_));
    near_.assign(static_cast<std::size_t>(detector_count_), {});
    near_parent_ptr_.push_back(0);
    for (int d = 0; d < detector_count_; ++d) {
        for (int p = det_parent_ptr_[static_cast<std::size_t>(d)]; p < det_parent_ptr_[static_cast<std::size_t>(d) + 1]; ++p) {
            const int q = det_parent_ind_[static_cast<std::size_t>(p)];
            for (int t = parent_det_ptr_[static_cast<std::size_t>(q)]; t < parent_det_ptr_[static_cast<std::size_t>(q) + 1]; ++t)
                if (const int e = parent_det_ind_[static_cast<std::size_t>(t)]; e > d) shared[static_cast<std::size_t>(e)].push_back(q);
        }
        near_ptr_.push_back(static_cast<int>(near_parent_ptr_.size()) - 1);
        for (int e = d + 1; e < detector_count_; ++e) {
            std::vector<int>& both = shared[static_cast<std::size_t>(e)];
            if (both.empty()) continue;
            near_[static_cast<std::size_t>(d)][static_cast<std::size_t>(e / 64)] |= std::uint64_t{1} << (e % 64);
            near_parent_ind_.insert(near_parent_ind_.end(), both.begin(), both.end());
            near_parent_ptr_.push_back(static_cast<int>(near_parent_ind_.size()));
            both.clear();
        }
    }
}

double SectorModel::fired_fraction() const {
    std::vector<double> bias(llr_.size());
    for (std::size_t j = 0; j < llr_.size(); ++j) bias[j] = std::tanh(0.5 * std::fabs(llr_[j]));
    double fraction = 0.0;
    for (std::size_t d = 0; d < static_cast<std::size_t>(detector_count_); ++d) {
        double even = 1.0;
        for (int p = det_parent_ptr_[d]; p < det_parent_ptr_[d + 1]; ++p)
            even *= bias[static_cast<std::size_t>(det_parent_ind_[static_cast<std::size_t>(p)])];
        fraction += 0.5 * (1.0 - even) / detector_count_;
    }
    return fraction;
}

namespace sector_detail {

HardReweightPlan::HardReweightPlan(std::shared_ptr<const SectorModel> model) : model_(std::move(model)) {
    if (!model_) LDPC_THROW("sector: prior_policy = hard_reweight requires a sector model");
    const SectorModel& m = *model_;
    if (m.census().negative_llr_parents != 0)
        LDPC_THROW("sector: prior_policy = hard_reweight refuses signed priors (a parent with probability "
                   "above 1/2); its rules combine probabilities of at most 1/2");
    if (m.census().fixed_one_parents != 0)
        LDPC_THROW("sector: prior_policy = hard_reweight refuses deterministic (p = 1) parents; their fixed "
                   "offset is outside the rules' parent model");
    const auto support = SectorPassPlan::logical_support(m);
    if (support.nonempty && !support.sector[0] && !support.sector[1])
        LDPC_THROW("sector: prior_policy = hard_reweight requires the observables to factor through one "
                   "sector's group parities");
    for (int s = 0; s < 2; ++s) {
        // The pairs (a, b) of each source group a that share a parent, and the pair of each member of a.
        const auto si = static_cast<std::size_t>(s), ti = static_cast<std::size_t>(1 - s);
        const SectorGraph& g = m.sector(s);
        const std::vector<int>& target_of = m.group_of(1 - s);
        std::vector<int> targets, source;  // source: each rule's
        rule_ptr_[si].assign(1, 0);
        rule_ptr_[si].reserve(static_cast<std::size_t>(g.columns) + 1);
        member_rule_[si].assign(g.group_parent_ind.size(), -1);
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) {
            const auto target = [&](int k) {
                return target_of[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)])];
            };
            targets.clear();
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k)
                if (target(k) >= 0) targets.push_back(target(k));
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k)
                if (target(k) >= 0)
                    member_rule_[si][static_cast<std::size_t>(k)] = rule_ptr_[si].back() +
                        static_cast<int>(std::lower_bound(targets.begin(), targets.end(), target(k)) - targets.begin());
            source.insert(source.end(), targets.size(), static_cast<int>(a));
            rule_target_[si].insert(rule_target_[si].end(), targets.begin(), targets.end());
            rule_ptr_[si].push_back(static_cast<int>(source.size()));
        }
        rule_llr_[si].resize(source.size());
        // Target lists of the opposite sector: a counting sort over rule
        // IDs keeps each list in (source, rule) order.
        target_ptr_[ti].assign(static_cast<std::size_t>(m.sector(1 - s).columns) + 1, 0);
        for (const int b : rule_target_[si]) ++target_ptr_[ti][static_cast<std::size_t>(b) + 1];
        for (std::size_t b = 1; b < target_ptr_[ti].size(); ++b) target_ptr_[ti][b] += target_ptr_[ti][b - 1];
        target_source_[ti].assign(source.size(), 0);
        target_rule_[ti].assign(source.size(), 0);
        std::vector<int> fill(target_ptr_[ti].begin(), target_ptr_[ti].end() - 1);
        for (std::size_t k = 0; k < source.size(); ++k) {
            const auto slot = static_cast<std::size_t>(fill[static_cast<std::size_t>(rule_target_[si][k])]++);
            target_source_[ti][slot] = source[k];
            target_rule_[ti][slot] = static_cast<int>(k);
        }
    }
    update(model_);
}

void HardReweightPlan::update(std::shared_ptr<const SectorModel> model) {
    model_ = std::move(model);
    const auto xor_probability = [](double p, double q) { return p + q - 2.0 * p * q; };
    const double at_ceiling = std::log((1.0 - kHardReweightRatioCeiling) / kHardReweightRatioCeiling);
    const auto& lambda = model_->llr();
    probability_.resize(lambda.size(), -1.0);
    std::vector<std::uint8_t> changed(lambda.size());
    for (std::size_t j = 0; j < lambda.size(); ++j) {
        const double e = std::exp(-lambda[j]), p = e / (1.0 + e);
        changed[j] = p != probability_[j];
        probability_[j] = p;
    }
    for (int s = 0; s < 2; ++s) {
        const auto si = static_cast<std::size_t>(s);
        const SectorGraph& g = model_->sector(s);
        std::vector<double>& rules = rule_llr_[si];
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) {
            const auto first = static_cast<std::size_t>(rule_ptr_[si][a]);
            const auto last = static_cast<std::size_t>(rule_ptr_[si][a + 1]);
            if (first == last) continue;
            std::uint8_t any = 0;
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k)
                any |= changed[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)])];
            if (!any) continue;
            // P_a, and P_ab in the place of each rule's LLR, over the members in ascending order
            double p = 0.0;
            for (std::size_t k = first; k < last; ++k) rules[k] = 0.0;
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k) {
                const double q = probability_[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)])];
                p = xor_probability(p, q);
                if (const int rule = member_rule_[si][static_cast<std::size_t>(k)]; rule >= 0)
                    rules[static_cast<std::size_t>(rule)] = xor_probability(rules[static_cast<std::size_t>(rule)], q);
            }
            for (std::size_t k = first; k < last; ++k) {
                const double rho = rules[k] / p;
                rules[k] = rho < kHardReweightRatioCeiling ? std::log((1.0 - rho) / rho) : at_ceiling;
            }
        }
    }
}

template <typename Q>
void set_code_priors(const SectorModel& model, const Quantization<Q>& q, bool minsum, BasicCodeInterface<Q>& code) {
    const int C = q.cap, top = std::numeric_limits<Q>::max();
    const auto& t = code.table;
    const std::size_t parents = model.llr().size();
    const bool made = code.lambda.size() == parents;
    code.lambda.resize(parents);
    quantize_priors(q, model.llr().data(), parents, C, code.lambda.data());
    std::vector<std::uint64_t> keys;
    for (int s = 0; s < 2; ++s) {
        const auto& g = model.sector(s);
        const auto columns = static_cast<std::size_t>(g.columns);
        if (!made || code.excl_mag[s].size() != parents) {  // a parent with no group in this sector keeps these values
            code.excl_mag[s].assign(parents, static_cast<Q>(top));
            code.excl_phi[s].assign(parents, 0);
            code.negative[s].assign(parents, 0U);
        }
        if (minsum) {
            for (std::size_t a = 0; a < columns; ++a) {
                const int k0 = g.group_parent_ptr[a], k1 = g.group_parent_ptr[a + 1];
                int min1 = top, min2 = top, nonpos = 0;
                for (int k = k0; k < k1; ++k) {
                    const int m = code.lambda[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)])];
                    const int magnitude = m < 0 ? -m : m;
                    min2 = std::min(std::max(magnitude, min1), min2);
                    min1 = std::min(magnitude, min1);
                    nonpos ^= m <= 0;
                }
                for (int k = k0; k < k1; ++k) {
                    const auto j = static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)]);
                    const int m = code.lambda[j], magnitude = m < 0 ? -m : m;
                    code.excl_mag[s][j] = static_cast<Q>(k1 - k0 == 1 ? top : magnitude == min1 ? min2 : min1);
                    code.negative[s][j] = static_cast<std::uint8_t>(nonpos ^ (m <= 0));
                }
            }
            continue;
        }
        const std::size_t members = g.group_parent_ind.size();
        if (code.initial_order[s].size() != members) {
            code.initial_order[s] = g.group_parent_ind;
            code.half_prior_limit[s].resize(columns);
            code.initial_prior[s].resize(members + code.kMemberPad);
            code.initial_other[s].assign(members + code.kMemberPad, model.sector(1 - s).columns);
            code.initial_row[s].resize(members);
            code.initial_run_ptr[s].assign(columns + 1, 0);
        }
        code.initial_run_phi[s].resize(members);
        code.initial_run_inv[s].resize(members);
        keys.resize(static_cast<std::size_t>(std::max(model.census().max_group_size, 1)));
        std::uint64_t* const key = keys.data();
        const std::int32_t* const rank = code.code_rank.data() + C;
        const int* const other = model.group_of(1 - s).data();
        const int none = model.sector(1 - s).columns;
        const std::int32_t* const bound = code.message_bound.data();
        const Q* const lambda = code.lambda.data();
        int* const order = code.initial_order[s].data();
        std::int32_t *const run_phi = code.initial_run_phi[s].data(), *const run_inv = code.initial_run_inv[s].data();
        std::int32_t *const excl_phi = code.excl_phi[s].data(), *const row = code.initial_row[s].data();
        int runs = 0;
        for (std::size_t a = 0; a < columns; ++a) {
            const int k0 = g.group_parent_ptr[a], n = g.group_parent_ptr[a + 1] - k0;
            // The members by rank and then by parent, sorted from the order they stand in, which other priors often keep.
            int sum = 0, parity = 0, zeros = 0, least = top;
            for (int k = 0; k < n; ++k) {
                const int j = order[k0 + k], m = lambda[j], magnitude = m < 0 ? -m : m;
                const std::uint64_t own = std::uint64_t{static_cast<std::uint32_t>(rank[m])} << 32 | static_cast<std::uint32_t>(j);
                int at = k;
                for (; n <= 32 && at > 0 && key[at - 1] > own; --at) key[at] = key[at - 1];
                key[at] = own;
                sum += static_cast<int>(t.phi[static_cast<std::size_t>(magnitude)]);
                parity ^= m < 0;
                zeros += m == 0;
                least = std::min(least, magnitude);
            }
            if (n > 32 && !std::is_sorted(key, key + n)) std::sort(key, key + n);
            // The first evidence whose message exceeds half the least prior: a bound is at least its own index.
            int first = std::min(least / 2 + 1, C + 1);
            while (first > 0 && bound[first - 1] > least / 2) --first;
            code.half_prior_limit[s][a] = static_cast<Q>(1 - first);
            const int first_run = runs;
            for (int k = 0; k < n; ++k) {
                const auto j = static_cast<int>(key[k] & 0xffffffffU);
                const int m = lambda[j], at = k0 + k;
                const int excl = sum - static_cast<int>(t.phi[static_cast<std::size_t>(m < 0 ? -m : m)]);
                const unsigned flags = static_cast<unsigned>(parity ^ (m < 0)) | (zeros != (m == 0) ? 2U : 0U);
                if (k == 0 || run_phi[runs - 1] != excl) {
                    run_phi[runs] = excl;
                    run_inv[runs++] = t.inv(excl);
                }
                order[at] = j;
                excl_phi[j] = excl;
                code.negative[s][static_cast<std::size_t>(j)] = static_cast<std::uint8_t>(flags);
                code.initial_prior[s][static_cast<std::size_t>(at)] = static_cast<Q>(m);
                code.initial_other[s][static_cast<std::size_t>(at)] = other[j] < 0 ? none : other[j];
                row[at] = (flags & 2U) ? 0 : static_cast<std::int32_t>(1U + 2U * static_cast<unsigned>(runs - first_run - 1) + (flags & 1U));
            }
            code.initial_run_ptr[s][a + 1] = runs;
        }
        code.initial_run_phi[s].resize(static_cast<std::size_t>(runs));
        code.initial_run_inv[s].resize(static_cast<std::size_t>(runs));
    }
}
template void set_code_priors(const SectorModel&, const Quantization<std::int8_t>&, bool, BasicCodeInterface<std::int8_t>&);
template void set_code_priors(const SectorModel&, const Quantization<std::int16_t>&, bool, BasicCodeInterface<std::int16_t>&);

}  // namespace sector_detail

}  // namespace ldpc
