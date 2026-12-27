// The plan of hard reweighting (sector/shared/sector_reweight_plan.hpp) against its definition written out over every pair of
// groups, and the sector models made from another one by new probabilities against the compiler's.
#include "ldpc/decoders/sector/shared/sector_quantization_report.hpp"
#include "ldpc/decoders/sector/shared/sector_reweight_plan.hpp"
#include "support/allocation_fault.hpp"
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

void allocation_probe::admit(std::size_t, bool) { allocation_fault::admission(); }

namespace {

using namespace ldpc;
using namespace ldpc::sector_detail;
using namespace ldpc_test;
using Model = std::shared_ptr<const SectorModel>;
using Rng = std::mt19937_64;

Model compile(const SectorModelInput& in, SectorDecomposition decomposition = SectorDecomposition::Compact, bool rewritten = false) {
    SectorRewriteOptions rewrite;
    if (rewritten) rewrite.max_bicliques = 4, rewrite.max_row_xors = 2;
    return std::make_shared<const SectorModel>(in, decomposition, rewrite);
}

// The decoder's own first priors of the groups of a sector.
std::vector<float> first_priors(const Model& model, int sector, SectorInterfaceRule rule = SectorOptions<float>{}.interface_rule) {
    SectorOptions<float> o;
    o.interface_rule = rule;
    std::vector<float> alpha0, magnitude, phi;
    std::vector<double> wide, prefix;
    std::vector<std::uint8_t> negative;
    initial_local_priors<float>(*model, o, sector, alpha0, {magnitude, phi, wide, negative, prefix});
    return alpha0;
}

template <typename X, typename Y>
bool same(const X& x, const Y& y) {
    return std::equal(x.begin(), x.end(), y.begin(), y.end());
}
bool near(std::span<const double> found, const std::vector<double>& values) {
    return std::equal(found.begin(), found.end(), values.begin(), values.end(), [](double x, double y) { return std::fabs(x - y) < 1e-4; });
}

// X detectors 0, 1 and Z detector 2. The X groups are a0 = {.1, .02} and a1 = {.03}, the Z group is b0 = {.02, .03, .05}, and
// the observable is a1.
std::vector<Fault> toy(std::vector<Fault> more = {}) {
    std::vector<Fault> faults{{.1, {0}, {}}, {.02, {0, 2}, {}}, {.03, {1, 2}, {0}}, {.05, {2}, {}}};
    faults.insert(faults.end(), more.begin(), more.end());
    return faults;
}
Model toy_model(std::vector<Fault> more = {}) { return compile(make_input(toy(std::move(more)), {0, 0, 1}, 1)); }

// By hand: P(a0) = .1 + .02 - 2 x .002 = .116, P(a1) = .03, P(b0) = .09392. The ratios are a0 to b0 .02 / .116, a1 to b0 1,
// held at .499, b0 to a0 .02 / .09392 and b0 to a1 .03 / .09392; b0 starts at 2.26668, and a target goes three quarters of
// the way to its rule.
void by_hand() {
    const Model model = toy_model();
    const HardReweightPlan plan(model);
    expect(&plan.model() == model.get(), "the plan keeps its model");
    expect(near(plan.rule_llr(0), {1.56860, .004000}) && near(plan.rule_llr(1), {1.30725, .756435}), "the rules by hand");
    const std::vector<float> alpha0 = first_priors(model, 1);
    const auto targets = plan.targets<float>(0, alpha0), whole = plan.targets<float>(0, alpha0, 1.0);
    expect(near(std::vector<double>(alpha0.begin(), alpha0.end()), {2.26668}) && near(std::vector<double>(targets.begin(), targets.end()), {1.74312, .56967}),
           "the targets by hand");
    expect(whole == std::vector<float>{static_cast<float>(plan.rule_llr(0)[0]), static_cast<float>(plan.rule_llr(0)[1])}, "the whole way to the rules");
    for (const double weight : {0.0, 1.5}) expect_refusal([&] { (void)plan.targets<float>(0, alpha0, weight); }, "prior_policy = hard_reweight needs a weight in (0, 1]");
    expect_refusal([&] { (void)plan.targets<float>(0, std::span<const float>{}); }, "prior_policy = hard_reweight needs one prior per target group");

    // Rules above the exact first priors of their targets lower nothing. A rule at the exact prior lowers the prior of min-sum,
    // which is above it.
    const auto lowered = [](const Model& of, int source, const std::vector<float>& from, float& now) {
        const HardReweightPlan rules(of);
        const std::uint8_t set = 1;
        int touched = -1;
        now = from[0];
        const int count = rules.install_targets(source, &set, rules.targets<float>(source, from).data(), from.data(), &now, 1, &touched);
        expect(rules.rule_count(source) == 1 && (count == 0 || touched == 0), "one rule");
        return count;
    };
    float now = 0;
    const Model rare = compile(make_input({{.01, {0, 1}, {}}, {.3, {0}, {}}, {.3, {1}, {}}}, {0, 1}, 1));
    for (const int source : {0, 1}) {
        const auto exact = first_priors(rare, 1 - source);
        expect(lowered(rare, source, exact, now) == 0 && same_bits(now, exact[0]), "a rule above the prior of its target");
    }
    const auto minsum = [&](const Model& of) { return first_priors(of, 1, SectorInterfaceRule::MinSum); };
    const Model edge = compile(make_input({{.1, {0, 1}, {}}, {.49875, {1}, {}}}, {0, 1}, 1));
    expect(lowered(edge, 0, minsum(edge), now) == 1 && now < minsum(edge)[0] && std::fabs(now - .004256F) < 2e-5F, "a rule at the exact prior");
}

void refusals() {
    const auto refused = [](const Model& model, const std::string& reason) {
        const std::string text = refusal([&] { const HardReweightPlan plan(model); });
        expect(text.find("prior_policy = hard_reweight") != std::string::npos && text.find(reason) != std::string::npos, "expected \"" + reason + "\", but: " + text);
    };
    refused(nullptr, "requires a sector model");
    refused(toy_model({{.7, {0}, {}}}), "refuses signed priors");
    refused(toy_model({{1.0, {0, 2}, {}}}), "refuses deterministic (p = 1) parents");
    refused(compile(make_input({{.1, {0}, {}}, {.02, {0, 2}, {0}}, {.03, {1, 2}, {}}, {.05, {2}, {}}}, {0, 0, 1}, 1)), "requires the observables to factor");
    const HardReweightPlan silent(toy_model({{0.0, {0, 2}, {}}})), plain(toy_model());
    for (const int s : {0, 1})
        expect(same(silent.rule_ptr(s), plain.rule_ptr(s)) && same(silent.rule_target(s), plain.rule_target(s)) && same(silent.rule_llr(s), plain.rule_llr(s)), "a parent that never happens changes a rule");
}

// Models of parents with repeated detectors, repeated events and priors of 0 and 1/2, in any split of the detectors.
SectorModelInput random_input(Rng& rng) {
    const auto draw = [&](std::uint64_t below) { return static_cast<int>(rng() % below); };
    std::vector<std::uint8_t> sectors(static_cast<std::size_t>(2 + draw(7)));
    for (auto& s : sectors) s = static_cast<std::uint8_t>(draw(2));
    std::vector<Fault> faults;
    for (int parents = 1 + draw(14); parents > 0; --parents) {
        Fault fault{std::uniform_real_distribution<double>(0.0005, 0.45)(rng), {}, {}};
        if (!faults.empty() && draw(5) == 0) {
            fault.dets = faults.back().dets;
        } else {
            for (int k = 1 + draw(4); k > 0; --k) fault.dets.push_back(draw(sectors.size()));
            const int kind = draw(10);
            if (kind < 2) fault.p = kind == 0 ? 0.0 : 0.5;
        }
        faults.push_back(fault);
    }
    return make_input(faults, sectors, 1);
}

// Every rule and list of the plan, then its updates on random rows in the lanes of a tile: each target gets the least value of
// its active rules, whatever their order, is listed once, and keeps its bits where no rule lowers it.
std::size_t check_plan(const Model& model, const SectorModelInput& input, Rng& rng, const std::string& label) {
    const SectorModel& m = *model;
    const HardReweightPlan plan(model);
    // The probability that an odd number happens of the parents in group a of sector s and, unless b < 0, in group b of the other.
    const auto odd = [&](int s, int a, int b) {
        std::pair<double, bool> sum{0.0, false};
        for (int j = 0; j < m.parent_count(); ++j) {
            if (at(m.group_of(s), j) != a || (b >= 0 && at(m.group_of(1 - s), j) != b)) continue;
            const double p = at(input.probabilities, at(m.original_index(), j));
            sum = {sum.first * (1.0 - p) + p * (1.0 - sum.first), true};
        }
        return sum;
    };
    for (const int s : {0, 1}) {
        const int sources = m.sector(s).columns, targets = m.sector(1 - s).columns;
        std::vector<int> ptr{0}, target;
        std::vector<std::vector<std::pair<int, int>>> of_target(static_cast<std::size_t>(targets));  // (source, rule)
        bool llrs = true;
        for (int a = 0; a < sources; ++a) {
            for (int b = 0; b < targets; ++b) {
                const auto [joint, shared] = odd(s, a, b);
                if (!shared) continue;
                const double ratio = std::min(joint / odd(s, a, -1).first, 0.499), llr = std::log((1.0 - ratio) / ratio);
                const std::size_t rule = target.size();
                llrs = llrs && rule < plan.rule_count(s) && std::fabs(plan.rule_llr(s)[rule] - llr) <= 1e-12 * std::fabs(llr);
                at(of_target, b).emplace_back(a, static_cast<int>(rule));
                target.push_back(b);
            }
            ptr.push_back(static_cast<int>(target.size()));
        }
        expect(llrs && same(plan.rule_ptr(s), ptr) && same(plan.rule_target(s), target), label + ": rules");
        std::vector<int> list_ptr{0}, list_source, list_rule;
        for (const auto& list : of_target) {
            for (const auto& [a, rule] : list) list_source.push_back(a), list_rule.push_back(rule);
            list_ptr.push_back(static_cast<int>(list_rule.size()));
        }
        expect(same(plan.target_ptr(1 - s), list_ptr) && same(plan.target_source(1 - s), list_source) && same(plan.target_rule(1 - s), list_rule), label + ": lists of the targets");

        constexpr int lanes = 4;
        std::vector<float> alpha0(static_cast<std::size_t>(targets)), tile;
        for (auto& value : alpha0) value = std::uniform_real_distribution<float>(0.0F, 9.0F)(rng);
        if (targets != 0) alpha0[rng() % alpha0.size()] = -1.0F;  // which no rule lowers
        for (const float value : alpha0) tile.insert(tile.end(), lanes, value);
        const double weight = rng() % 2 ? 0.75 : std::uniform_real_distribution<double>(0.05, 1.0)(rng);
        const auto values = plan.targets<float>(s, std::span<const float>(alpha0), weight);
        bool formula = values.size() == target.size();
        for (std::size_t k = 0; formula && k < target.size(); ++k) {
            const float base = at(alpha0, target[k]);
            formula = values[k] == std::min(base, static_cast<float>(static_cast<double>(base) + weight * (plan.rule_llr(s)[k] - static_cast<double>(base))));
        }
        expect(formula, label + ": targets");
        std::vector<int> touched(alpha0.size() + 1);
        std::vector<float> least = tile;
        for (int lane = 0; lane < lanes; ++lane) {
            // A dense row, a sparse one, one bit anywhere and the last bit alone: rows are read eight bytes at a time.
            std::vector<std::uint8_t> row(static_cast<std::size_t>(sources) + 1);
            for (int a = 0; a < sources; ++a) at(row, a) = lane < 2 && rng() % (lane == 0 ? 3 : 16) == 0;
            if (lane >= 2 && sources != 0) at(row, lane == 2 ? static_cast<int>(rng() % static_cast<std::uint64_t>(sources)) : sources - 1) = 1;
            std::vector<int> lowered;
            for (int b = 0; b < targets; ++b) {
                float& value = at(least, b * lanes + lane);
                for (const auto& [a, rule] : at(of_target, b)) if (at(row, a)) value = std::min(value, at(values, rule));
                if (value < at(alpha0, b)) lowered.push_back(b);
            }
            const std::size_t before = allocation_fault::allocations;
            const int count = plan.install_targets(s, row.data(), values.data(), alpha0.data(), tile.data() + (targets != 0 ? lane : 0), lanes, touched.data());
            const bool none = allocation_fault::allocations == before;  // the text of a failure allocates
            expect(none, label + ": an update allocates");
            std::sort(touched.begin(), touched.begin() + count);
            expect(std::equal(touched.begin(), touched.begin() + count, lowered.begin(), lowered.end()), label + ": the list of the lowered targets");
        }
        expect(same_bits(tile, least), label + ": the least value of the active rules");
    }
    return plan.rule_count(0) + plan.rule_count(1);
}

std::size_t unique_optima = 0;

void check_same_model(const SectorModel& made, const SectorModel& compiled, const std::string& label) {
    expect(same(made.llr(), compiled.llr()) && same(made.original_index(), compiled.original_index()) && same(made.fixed_bits(), compiled.fixed_bits()) &&
               same(made.syndrome_shift(), compiled.syndrome_shift()) && same(made.logical_shift(), compiled.logical_shift()), label + ": parents");
    expect(std::memcmp(&made.census(), &compiled.census(), sizeof(SectorModel::Census)) == 0 && made.certifies_optimum() == compiled.certifies_optimum() &&
               made.fired_fraction() == compiled.fired_fraction(), label + ": census");
    const auto &x = made.lift(), &y = compiled.lift();
    expect(same(x.tree_parents(), y.tree_parents()) && same(x.tree_edges(), y.tree_edges()) && same(x.tree_order(), y.tree_order()) &&
               x.closed_components() == y.closed_components(), label + ": lift");
    for (const int s : {0, 1}) {
        const SectorGraph &g = made.local_graph(s), &h = compiled.local_graph(s);
        expect(same(made.canonical_parity(s), compiled.canonical_parity(s)) && same(made.canonical_member(s), compiled.canonical_member(s)) && same(g.csr_ptr, h.csr_ptr) &&
                   same(g.csr_ind, h.csr_ind) && same(g.group_parent_ptr, h.group_parent_ptr) && same(g.group_parent_ind, h.group_parent_ind), label + ": graph");
    }
    // Each parent alone, as the correction of its own detectors.
    std::vector<double> scratch(static_cast<std::size_t>(made.detector_count()));
    for (int j = 0; j < made.parent_count(); ++j) {
        std::vector<std::uint8_t> bits(static_cast<std::size_t>(made.parent_count())), syndrome(scratch.size());
        at(bits, j) = 1;
        const auto begin = made.parent_det_ind().begin();
        const std::vector<int> parents{j}, fired(begin + at(made.parent_det_ptr(), j), begin + at(made.parent_det_ptr(), j + 1));
        for (const int d : fired) at(syndrome, d) = 1;
        const auto unique = [&](const SectorModel& m) { return m.unique_optimum(syndrome.data(), m.configuration_cost(bits.data()), parents, fired, scratch.data()); };
        const bool certified = unique(compiled);
        unique_optima += certified;
        expect(unique(made) == certified, label + ": unique optimum");
    }
}

// The model of `input`, with observables and with parents at 0 and 1, twice given other probabilities for the rest.
void check_other_probabilities(SectorModelInput input, SectorDecomposition decomposition, bool rewritten, Rng& rng, const std::string& label) {
    input.parent_obs_ptr = {0};
    for (double& p : input.probabilities) {
        if (rng() % 8 == 0) p = static_cast<double>(rng() % 2);
        if (rng() % 3 == 0) input.parent_obs_ind.push_back(0);
        input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
    }
    Model model = compile(input, decomposition, rewritten);
    for (const double most : {0.999, 0.2}) {
        std::uniform_real_distribution<double> any(0.001, most);
        const double tie = any(rng);
        for (double& p : input.probabilities)
            if (p > 0.0 && p < 1.0) p = rng() % 3 ? any(rng) : tie;
        model = std::make_shared<const SectorModel>(*model, input.probabilities);
        check_same_model(*model, *compile(input, decomposition, rewritten), label);
    }
    // No parent comes to 0 or 1, and none leaves it.
    for (std::size_t j = 0; j < input.probabilities.size(); ++j) {
        for (const double p : {0.0, 0.25, 1.0}) {
            auto other = input.probabilities;
            const double now = std::exchange(other[j], p);
            expect(model->keeps_fixed_parents(other) == (now == 0.0 || now == 1.0 ? p == now : p == 0.25), label + ": the parents at 0 and 1");
        }
    }
    expect(!model->keeps_fixed_parents(std::span<const double>(input.probabilities).subspan(1)), label + ": a probability too few");
}

}  // namespace

int main() {
    by_hand();
    refusals();
    Rng rng(20261031);
    std::size_t rules = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const auto input = random_input(rng);
        const auto decomposition = trial % 2 ? SectorDecomposition::Parent : SectorDecomposition::Compact;
        const std::string label = "model " + std::to_string(trial);
        rules += check_plan(compile(input, decomposition, trial % 3 == 0), input, rng, label);
        check_other_probabilities(input, decomposition, trial % 3 == 0, rng, label);
    }
    expect(rules >= 500 && unique_optima >= 500, "the random models have few rules, or few corrections with a certificate");
    // 21 source groups, so that a row spans three words and a tail, on three targets.
    std::vector<Fault> faults;
    std::vector<std::uint8_t> sectors(24, 0);
    std::fill(sectors.begin() + 21, sectors.end(), std::uint8_t{1});
    for (int i = 0; i < 21; ++i) faults.push_back({0.002 + 0.001 * i, {i, 21 + i % 3}, {}});
    for (const int d : {21, 22, 23}) faults.push_back({0.05, {d}, {}});
    const auto wide = make_input(faults, sectors, 1);
    for (int repeat = 0; repeat < 40; ++repeat) expect(check_plan(compile(wide), wide, rng, "a wide model") >= 21, "a wide model loses a rule");
    return finish();
}
