// shared/sector_reweight_plan.hpp
//
// HardReweightPlan, the rules by which a certified hard decision in one sector
// lowers priors in the other. It is built once from a SectorModel and read by
// every path, lane and worker; other priors change only the numbers in it
// (update). The rules are those of hard reweighting between
// two sectors (docs/sector_passing.md), applied by one update that does not
// depend on their order (install_targets).
//
// - Every update starts from the target sector's own initial priors. Nothing
//   accumulates from one certificate to the next, and a target that no rule
//   lowers keeps its prior bit for bit.
// - A rule lowers the prior of a group, never that of a parent, so the messages
//   between the sectors do not change.
// - Refused by name: a parent with probability above 1/2, a parent that always
//   happens, and observables that factor through neither sector.
// - Construction allocates, and targets() that returns its values.
//   install_targets reads the plan and the caller's scratch and allocates
//   nothing.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWEIGHT_PLAN_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWEIGHT_PLAN_HPP

#include "../../../core/error.hpp"
#include "sector_model.hpp"
#include "sector_pass_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {

inline constexpr double kHardReweightRatioCeiling = 0.499;

// The rules. Parent j has p_j = 1 / (1 + exp(lambda_j)). For a source group a
// of one sector and a target group b of the other,
//
//     P_a = XOR_prob{p_j : j in G_a},  P_ab = XOR_prob{p_j : j in G_a and G_b},
//     rho = min(P_ab / P_a, 0.499),    r_ab = log((1 - rho) / rho),
//
// where p XOR q = p + q - 2pq accumulates in ascending parent order. Every pair
// (a, b) with P_ab > 0 is one rule, and P_ab holds every shared parent, so no
// pair occurs twice. The ratio is a heuristic, not the exact conditional
// probability of the two parities.
//
// Storage. For each source sector, a CSR over its groups in the order (source,
// target) with the LLR of each rule; the position of a rule is its ID. For each
// target group, the ascending list of (source, rule ID). The CPU applies the
// first, a device may give each target one thread over the second, and both
// give the same priors.
//
// The weight. targets() gives each rule the value t_ab = min(alpha0_b, alpha0_b
// + w (r_ab - alpha0_b)), and an active rule lowers its target to min(alpha_b,
// t_ab). The minimum is associative and commutative, so any division of the
// work gives the same result. w = 3/4 is the default, and w = 1 gives
// min(alpha0_b, r_ab).
class HardReweightPlan {
public:
    explicit HardReweightPlan(std::shared_ptr<const SectorModel> model);
    // The rules' LLRs under the priors of `model`, a model of the same parents without a negative LLR, written in place.
    void update(std::shared_ptr<const SectorModel> model);

    const SectorModel& model() const noexcept { return *model_; }
    // Rules whose source groups are in sector s (targets in 1 - s).
    std::size_t rule_count(int s) const noexcept { return rule_llr_[static_cast<std::size_t>(s)].size(); }
    std::span<const int> rule_ptr(int s) const noexcept { return rule_ptr_[static_cast<std::size_t>(s)]; }
    std::span<const int> rule_target(int s) const noexcept { return rule_target_[static_cast<std::size_t>(s)]; }
    // The rule's unquantised LLR log((1 - rho) / rho).
    std::span<const double> rule_llr(int s) const noexcept { return rule_llr_[static_cast<std::size_t>(s)]; }
    // Per target group of sector t: its source groups (in 1 - t) and rule IDs.
    std::span<const int> target_ptr(int t) const noexcept { return target_ptr_[static_cast<std::size_t>(t)]; }
    std::span<const int> target_source(int t) const noexcept { return target_source_[static_cast<std::size_t>(t)]; }
    std::span<const int> target_rule(int t) const noexcept { return target_rule_[static_cast<std::size_t>(t)]; }

    // One target value per rule of source sector `source`, in rule order, from
    // the decoder's own priors of the target groups (`alpha0`, one per group
    // of 1 - source) and the weight w in (0, 1]: min(alpha0_b, alpha0_b +
    // w (r_ab - alpha0_b)), formed in double and kept at or below alpha0_b in T.
    template <typename T>
    std::vector<T> targets(int source, std::span<const T> alpha0, double weight = 0.75) const {
        std::vector<T> out;
        targets(source, alpha0, weight, out);
        return out;
    }
    // The same, written into `out`.
    template <typename T>
    void targets(int source, std::span<const T> alpha0, double weight, std::vector<T>& out) const {
        if (source < 0 || source > 1) LDPC_THROW("sector: prior_policy = hard_reweight needs a source sector 0 or 1");
        if (!(weight > 0.0 && weight <= 1.0))
            LDPC_THROW("sector: prior_policy = hard_reweight needs a weight in (0, 1]");
        const auto s = static_cast<std::size_t>(source);
        if (alpha0.size() < static_cast<std::size_t>(model_->sector(1 - source).columns))
            LDPC_THROW("sector: prior_policy = hard_reweight needs one prior per target group");
        out.resize(rule_target_[s].size());
        for (std::size_t k = 0; k < out.size(); ++k) {
            const T base = alpha0[static_cast<std::size_t>(rule_target_[s][k])];
            const double value = static_cast<double>(base) + weight * (rule_llr_[s][k] - static_cast<double>(base));
            out[k] = std::min(base, static_cast<T>(value));
        }
    }

    // Lowers each target b of the active rules of `hard` to min(alpha_b, t)
    // (alpha[b * stride], which holds a bit copy of alpha0 on entry; `targets`
    // from targets(source, alpha0, w)) and lists each lowered target once in
    // `touched` (capacity: the target groups); returns how many. alpha only
    // decreases, so alpha_b == alpha0_b marks a target no rule has lowered.
    template <typename T>
    int install_targets(int source, const std::uint8_t* hard, const T* targets, const T* alpha0, T* alpha,
                        std::size_t stride, int* touched) const noexcept {
        const int* target = rule_target_[static_cast<std::size_t>(source)].data();
        int count = 0;
        for_each_rule(source, hard, [&](int k) {
            const auto b = static_cast<std::size_t>(target[k]);
            T& value = alpha[b * stride];
            if (!(targets[k] < value)) return;
            if (value == alpha0[b]) touched[count++] = target[k];
            value = targets[k];
        });
        return count;
    }

private:
    // Calls f(rule ID) for every rule of every set bit of `hard`, in ascending
    // source ID, then rule ID. A certified row has few set bits, so eight clear
    // bytes are skipped at a time.
    template <typename F>
    void for_each_rule(int source, const std::uint8_t* hard, F&& f) const noexcept {
        const int* ptr = rule_ptr_[static_cast<std::size_t>(source)].data();
        const int groups = model_->sector(source).columns;
        for (int a = 0; a < groups; ++a) {
            if (a % 8 == 0 && a + 8 <= groups) {
                std::uint64_t word;
                std::memcpy(&word, hard + a, sizeof(word));
                if (!(word & 0x0101010101010101ULL)) {
                    a += 7;
                    continue;
                }
            }
            if (!(hard[a] & 1U)) continue;
            for (int k = ptr[a]; k < ptr[a + 1]; ++k) f(k);
        }
    }

    std::shared_ptr<const SectorModel> model_;
    std::array<std::vector<int>, 2> rule_ptr_, rule_target_, target_ptr_, target_source_, target_rule_;
    std::array<std::vector<int>, 2> member_rule_;  // the rule of each member of a source group, -1 for one with no target
    std::array<std::vector<double>, 2> rule_llr_;
    std::vector<double> probability_;
};

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWEIGHT_PLAN_HPP
