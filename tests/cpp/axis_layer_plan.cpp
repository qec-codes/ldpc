// Colourings, layer plans and waves (utils/axis_layer_plan.hpp and the headers it stands on), on both axes of random,
// layered and extreme graphs.
//
// The conflicts of a graph are written out pair by pair, and everything is held to them: DSATUR to a plain search over all
// units, the waves of an order to its longest chains of conflicts, every class to be free of conflicts.

#include "support/check.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/core/pcm.hpp"
#include "ldpc/utils/axis_layer_plan.hpp"
#include "ldpc/utils/axis_layering.hpp"
#include "ldpc/utils/axis_orders.hpp"
#include "ldpc/utils/lane_colouring.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace ldpc_test;
using namespace ldpc::axis_layering;
using ldpc::PCM;
using Strategy = ldpc::SerialEnsembleColouring;
using Spec = ldpc::SerialEnsembleColouringSpec;
using Groups = std::vector<std::vector<int>>;

// A graph with rows of different length, some empty where `least` is 0.
PCM random_graph(int checks, int bits, int least, int most, std::uint64_t seed) {
    SplitMix64 random(seed);
    Groups rows;
    for (int row = 0; row < checks; ++row) {
        rows.push_back(shuffled(random, bits));
        rows.back().resize(static_cast<std::size_t>(least) + random.bounded(static_cast<std::size_t>(most - least + 1)));
        std::sort(rows.back().begin(), rows.back().end());
    }
    return pcm_from_rows(bits, rows);
}

// Twelve rows of two neighbouring bits and one of every third bit: a wide class and a narrow one.
PCM band_graph() {
    return pcm_where(13, 24, [](int row, int bit) { return row < 12 ? bit / 2 == row : bit % 3 == 0; });
}

std::vector<int> flattened(const Groups& groups) {
    std::vector<int> units;
    for (const auto& group : groups) units.insert(units.end(), group.begin(), group.end());
    return units;
}

// The rows of a graph, or its columns, and the units that share an entry with each.
struct Axis {
    const PCM& pcm;
    bool horizontal;
    std::string name;
    std::vector<std::set<int>> units, conflicts;

    Axis(const PCM& graph, bool rows, const std::string& of) : pcm(graph), horizontal(rows), name(of + (rows ? " rows" : " columns")) {
        units.resize(static_cast<std::size_t>(rows ? pcm.check_count : pcm.bit_count));
        for (int row = 0; row < pcm.check_count; ++row)
            for (int edge = at(pcm.csr_ptr, row); edge < at(pcm.csr_ptr, row + 1); ++edge)
                at(units, rows ? row : at(pcm.csr_ind, edge)).insert(rows ? at(pcm.csr_ind, edge) : row);
        conflicts.resize(units.size());
        for (int a = 0; a < count(); ++a)
            for (int b = 0; b < a; ++b)
                if (std::any_of(at(units, a).begin(), at(units, a).end(), [&](int entry) { return at(units, b).contains(entry); })) {
                    at(conflicts, a).insert(b);
                    at(conflicts, b).insert(a);
                }
    }
    int count() const { return static_cast<int>(units.size()); }
    std::vector<int> all() const {
        std::vector<int> order(units.size());
        std::iota(order.begin(), order.end(), 0);
        return order;
    }

    // Each unit once, in classes without a conflict.
    void check(const Colouring& colouring, const std::string& what) const {
        auto covered = flattened(colouring.layers);
        std::sort(covered.begin(), covered.end());
        expect(covered == all(), name + ": " + what + " is no cover");
        for (std::size_t layer = 0; layer < colouring.layers.size(); ++layer)
            for (const int unit : colouring.layers[layer]) {
                expect(at(colouring.layer_of, unit) == static_cast<int>(layer), name + ": " + what + " names another class");
                for (const int other : at(conflicts, unit))
                    expect(at(colouring.layer_of, other) != static_cast<int>(layer), name + ": " + what + " has a class with a conflict");
            }
    }
    // A unit's wave follows those of the units before it that it conflicts with, and no wave comes later than it must. The
    // units of a wave keep their order.
    void check(const std::vector<int>& order, const WaveDecomposition& waves, const std::string& what) const {
        std::vector<int> level(units.size(), 0);
        int depth = 0;
        for (const int unit : order) {
            for (const int other : at(conflicts, unit)) at(level, unit) = std::max(at(level, unit), at(level, other));
            depth = std::max(depth, ++at(level, unit));
        }
        std::vector<int> begin{0, 0}, ordered;
        for (int wave = 1; wave <= depth; ++wave) {
            for (const int unit : order)
                if (at(level, unit) == wave) ordered.push_back(unit);
            begin.push_back(static_cast<int>(ordered.size()));
        }
        expect(waves.wave_count == depth && waves.wave_begin == begin && waves.ordered == ordered, name + ": the waves of " + what);
    }
};

WaveDecomposition waves_of(const AxisLayerPlan& plan, const std::vector<int>& order) {
    WaveDecomposition waves;
    std::vector<int> units, opposites;
    plan.wave_decomposition(order, waves, units, opposites);
    return waves;
}

// DSATUR over all units at every step: most colours about it, then most conflicts, then the least index.
std::vector<int> plain_dsatur(const Axis& axis) {
    std::vector<int> colours(axis.units.size(), -1);
    for (int step = 0; step < axis.count(); ++step) {
        int best = -1;
        std::set<int> about_best;
        for (int unit = 0; unit < axis.count(); ++unit) {
            if (at(colours, unit) >= 0) continue;
            std::set<int> about;
            for (const int other : at(axis.conflicts, unit))
                if (at(colours, other) >= 0) about.insert(at(colours, other));
            if (best < 0 || std::pair(about.size(), at(axis.conflicts, unit).size()) > std::pair(about_best.size(), at(axis.conflicts, best).size())) {
                best = unit;
                about_best = std::move(about);
            }
        }
        while (about_best.contains(at(colours, best) + 1)) ++at(colours, best);
        ++at(colours, best);
    }
    return colours;
}

std::size_t balance_cost(const Axis& axis, const Colouring& colouring, LayerBalance balance) {
    std::size_t cost = 0;
    for (const auto& layer : colouring.layers) {
        std::size_t load = 0;
        for (const int unit : layer) load += balance == LayerBalance::Degree ? std::max<std::size_t>(1, at(axis.units, unit).size()) : 1;
        cost += load * load;
    }
    return cost;
}

// Random paths against the generator written out; layered ones are whole blocks, in an order that the next path reverses.
void check_paths(const Axis& axis, const AxisLayerPlan& plan, const Spec& spec) {
    constexpr std::uint64_t kSeed = 0x5EC7000000000001U;
    for (const int stream : {0, 1}) {
        for (const bool layered : {false, true}) {
            const auto draw = [&](int count) {
                return build_path_orders(plan.incidence(), count, kSeed, stream, axis.horizontal, layered, LayerBalance::None, layered ? spec : Spec{});
            };
            const auto paths = draw(16), prefix = draw(5);
            expect(std::equal(prefix.begin(), prefix.end(), paths.begin()), axis.name + ": a path depends on how many are drawn");
            std::vector<int> partner;
            for (int path = 0; path < 16; ++path) {
                const auto& order = at(paths, path);
                axis.check(order, waves_of(plan, order), "a path");
                if (!layered) {
                    std::vector<int> expected = axis.all();
                    SplitMix64 random(kSeed ^ (static_cast<std::uint64_t>(path) * 0x9E3779B97F4A7C15U) ^
                                      (static_cast<std::uint64_t>(stream + 1) * 0xC2B2AE3D27D4EB4FU) ^ (axis.horizontal ? 0U : 0x165667B19E3779F9U));
                    if (path != 0) shuffle(random, expected);
                    expect(order == expected, axis.name + ": another random path");
                    continue;
                }
                std::vector<int> blocks;
                Groups groups;
                for (const int unit : order) {
                    const int layer = at(plan.colouring().layer_of, unit);
                    if (blocks.empty() || blocks.back() != layer) {
                        blocks.push_back(layer);
                        groups.push_back(at(plan.colouring().layers, layer));
                    }
                }
                expect(flattened(groups) == order && static_cast<int>(blocks.size()) == plan.layer_count(), axis.name + ": a layered path cuts a block");
                expect(waves_of(plan, order).wave_count <= plan.layer_count(), axis.name + ": more waves than classes");
                if (path == 0) expect(blocks == lead_layer_order(plan.incidence(), plan.colouring()), axis.name + ": the first path has its own block order");
                if (path % 2 == 1) {
                    std::reverse(blocks.begin(), blocks.end());
                    expect(blocks == partner, axis.name + ": an odd path reverses the one before it");
                }
                partner = blocks;
            }
        }
    }
}

// Layers from the caller are taken in the caller's order; each unit must be there once, and may conflict within its layer.
void check_supplied(const Axis& axis, const AxisLayerPlan& plan) {
    const auto build = [&](const Groups& groups) { return AxisLayerPlan::build(axis.pcm, axis.horizontal, &groups); };
    Groups layers = plan.colouring().layers;
    for (int turn = 0; turn < 2; ++turn, std::reverse(layers.begin(), layers.end())) {
        const auto supplied = build(layers);
        expect(supplied->colouring().layers == layers && supplied->supplied_layers() == layers && supplied->layered_identity_order() == flattened(layers) &&
                   supplied->layer_count() == plan.layer_count() && supplied->min_layer_size() == plan.min_layer_size() &&
                   supplied->median_layer_size() == plan.median_layer_size(), axis.name + ": supplied layers give another plan");
        axis.check(supplied->colouring(), "the supplied layers");
    }
    const std::vector<int> all = axis.all();
    const auto whole = build({all});
    expect(whole->layer_count() == 1 && whole->layered_identity_order() == all, axis.name + ": one layer of every unit");
    axis.check(all, waves_of(*whole, all), "one layer of every unit");
    const auto and_unit = [&](int unit) {
        Groups groups{all};
        groups.front().push_back(unit);
        return groups;
    };
    const auto refused = [&](const Groups& groups, const char* why) { expect_refusal([&] { build(groups); }, why, axis.name + ": supplied layers"); };
    refused({all, {}}, "is empty");
    refused(and_unit(axis.count()), "outside [0, ");
    refused(and_unit(axis.count()), axis_unit_noun(axis.horizontal));
    refused(and_unit(-1), "outside [0, ");
    refused(and_unit(0), "repeats");
    refused({all, {0}}, "repeats");
    refused({{all.begin(), all.end() - 1}}, "do not cover the axis");
    refused({}, "do not cover the axis");

    const auto no_order = [&](std::vector<int> order, const char* why) { expect_refusal([&] { waves_of(plan, order); }, why, axis.name + ": an order"); };
    no_order({all.begin(), all.end() - 1}, "does not match");
    for (const auto& [unit, why] : std::vector<std::pair<int, const char*>>{{-1, "out-of-range"}, {axis.count(), "out-of-range"}, {all.back(), "repeats"}}) {
        auto order = all;
        order.front() = unit;
        no_order(order, why);
    }
}

// One plan for each graph, axis and strategy, with its bytes; and everything a plan gives.
void check_plans(const PCM& pcm, const std::string& name) {
    for (const bool horizontal : {true, false}) {
        const Axis axis(pcm, horizontal, name);
        AxisLayerPlanCache cache;
        for (const Spec& spec : {Spec{}, Spec{Strategy::Dsatur}, Spec{Strategy::WeightAscending}}) {
            const auto other = cache.get(pcm, horizontal, nullptr, Spec{spec.strategy == Strategy::Dsatur ? Strategy::WeightAscending : Strategy::Dsatur});
            const auto plan = cache.get(pcm, horizontal, nullptr, spec);
            const auto cold = plan->retained_bytes();
            expect(plan->horizontal() == horizontal && plan != other && cache.get(pcm, horizontal, nullptr, spec) == plan, axis.name + ": the cached plan");
            axis.check(plan->colouring(), "the plan's colouring");
            expect(plan->retained_bytes() > cold && cache.retained_bytes() == sizeof(AxisLayerPlan) + plan->retained_bytes(), axis.name + ": bytes of the cached plan");
            expect(plan->colouring().layers == build_colouring(plan->incidence(), LayerBalance::None, spec).layers &&
                       plan->layered_identity_order() == flattened(plan->colouring().layers) &&
                       plan->layer_count() == static_cast<int>(plan->colouring().layers.size()), axis.name + ": the plan has another colouring");
            check_paths(axis, *plan, spec);
            check_supplied(axis, *plan);
        }
    }
    // The columns of a plan are the matrix's, borrowed where the matrix has them.
    PCM prepared = pcm;
    prepared.ensure_csc();
    const auto own = AxisLayerPlan::build(pcm, false), borrowed = AxisLayerPlan::build(prepared, false);
    expect(own->csc_ptr() == prepared.csc_ptr && own->csc_ind() == prepared.csc_ind && own->csc_edge() == prepared.csc_edge, name + ": columns");
    expect(&borrowed->csc_ptr() == &prepared.csc_ptr && &borrowed->csc_ind() == &prepared.csc_ind && &borrowed->csc_edge() == &prepared.csc_edge,
           name + ": the columns of a prepared matrix are copied");
}

// DSATUR against the plain search. Balancing keeps the number of classes and does not raise its cost.
void check_colourings(const PCM& pcm, const std::string& name) {
    for (const bool horizontal : {true, false}) {
        const Axis axis(pcm, horizontal, name);
        const auto plan = AxisLayerPlan::build(pcm, horizontal);
        const Colouring raw = dsatur_colouring(plan->incidence()), canonical = build_colouring(plan->incidence());
        expect(raw.layer_of == plain_dsatur(axis), axis.name + ": another DSATUR colouring");
        verify_layer_pairs_conflict(plan->incidence(), raw);
        for (const auto balance : {LayerBalance::None, LayerBalance::Nodes, LayerBalance::Degree}) {
            const Colouring balanced = build_colouring(plan->incidence(), balance);
            axis.check(balanced, "a balanced colouring");
            expect(balanced.layers == build_colouring(plan->incidence(), balance).layers, axis.name + ": balancing is not deterministic");
            expect(balanced.layers.size() == canonical.layers.size() && balance_cost(axis, balanced, balance) <= balance_cost(axis, canonical, balance),
                   axis.name + ": balancing opens a class or raises the cost");
        }
    }
}

// A ring of 192 units, each in conflict with those at the listed distances: DSATUR's classes are uneven, and the classes for
// lanes are at most as many, in at most three quarters of the tiles. Two classes that fill their tiles stay.
void check_lane_classes() {
    constexpr int kUnits = 192, kWidth = 16;
    const auto tiles_of = [](const Colouring& colouring) {
        std::size_t tiles = 0;
        for (const auto& layer : colouring.layers) tiles += (layer.size() + kWidth - 1U) / kWidth;
        return tiles;
    };
    for (const std::vector<int>& distances : Groups{{1, 10, 20, 25, 26, 58, 72, 87, 91, 92, 95}, {1}}) {
        Groups pairs;
        for (const int distance : distances)
            for (int unit = 0; unit < kUnits; ++unit) pairs.push_back({unit, (unit + distance) % kUnits});
        const PCM pcm = pcm_from_columns(kUnits, pairs);
        const auto plan = AxisLayerPlan::build(pcm, true);
        const Colouring base = build_colouring(plan->incidence());
        Colouring lanes = base, again = base;
        fill_lanes(plan->incidence(), lanes);
        fill_lanes(plan->incidence(), again);
        const bool uneven = distances.size() > 1;
        expect(lanes.layers == again.layers && (lanes.layers != base.layers) == uneven, "the classes for lanes");
        expect(!uneven || (lanes.layers.size() <= base.layers.size() && 4 * tiles_of(lanes) <= 3 * tiles_of(base)), "the classes for lanes save too little");
        Axis(pcm, true, "ring").check(lanes, "the classes for lanes");
    }
}

void check_edges() {
    // Four classes of one unit: unit 2 has the most entries, shares none with unit 3 and most with unit 0. The heaviest class
    // leads, the one that shares least with it ends, and the rest chain inwards.
    const PCM four = pcm_from_rows(6, {{0, 1, 3}, {2, 3, 4}, {0, 1, 2, 5}, {4}});
    const auto plan = AxisLayerPlan::build(four, true);
    expect(lead_layer_order(plan->incidence(), {{0, 1, 2, 3}, {{0}, {1}, {2}, {3}}}) == std::vector<int>{2, 0, 1, 3}, "the order of the first path's blocks");

    // Rows 0 and 1 conflict, 2 and 3 are free.
    const PCM pair(4, 2, {0, 1, 2, 2, 2}, {0, 0});
    const auto free = AxisLayerPlan::build(pair, true);
    const auto& incidence = free->incidence();
    const auto verify = [&](const Groups& groups) { verify_layer_pairs_conflict(incidence, colouring_from_groups(groups, 4, true)); };
    expect_refusal([&] { verify({{0}, {1}, {2, 3}}); }, "commuting layers");
    expect_refusal([&] { verify({{2}, {0, 1}, {3}}); }, "not proper");  // named before the pair without a conflict
    const Axis axis(pair, true, "pair");
    expect(balance_cost(axis, build_colouring(incidence, LayerBalance::Nodes), LayerBalance::Nodes) <
               balance_cost(axis, build_colouring(incidence), LayerBalance::Nodes), "balancing moves no unit");
    expect_refusal([&] { build_colouring(incidence, static_cast<LayerBalance>(999)); }, "invalid layer balance");
    expect(!refusal([&] { build_colouring(incidence, LayerBalance::None, {static_cast<Strategy>(99)}); }).empty(), "an unknown strategy is taken");

    // An incidence may list an entry twice, which a matrix refuses; it is one conflict.
    const int ptr[] = {0, 2, 3}, ind[] = {0, 0, 0}, opposite_ptr[] = {0, 3}, opposite_ind[] = {0, 0, 1};
    constexpr int kMany = 2048;
    const PCM clique = pcm_where(kMany, 1, [](int, int) { return true; }), isolated = pcm_where(kMany, kMany, [](int, int) { return false; });
    const auto one_column = AxisLayerPlan::build(clique, true), no_entry = AxisLayerPlan::build(isolated, true);
    for (const Strategy strategy : {Strategy::Dsatur, Strategy::WeightAscending}) {
        const auto classes = [&](const AxisIncidence& of) { return build_colouring(of, LayerBalance::None, {strategy}).layers.size(); };
        expect(classes({ptr, ind, opposite_ptr, opposite_ind, 2, 1}) == 2, "an entry listed twice");
        expect(classes(no_entry->incidence()) == 1, "units without a conflict");
        if (strategy == Strategy::WeightAscending) expect(classes(one_column->incidence()) == kMany, "units that all conflict");
    }

    const PCM empty(0, 0, {0}, {});
    for (const bool horizontal : {true, false}) {
        const auto nothing = AxisLayerPlan::build(empty, horizontal);
        const auto waves = waves_of(*nothing, {});
        expect(waves.wave_count == 0 && waves.ordered.empty() && waves.wave_begin == std::vector<int>{0, 0} && nothing->colouring().layers.empty(), "an empty axis");
        expect(build_path_orders(nothing->incidence(), 64, 19, 0, horizontal, true) == Groups(64), "the paths of an empty axis");
    }
}

}  // namespace

int main() {
    check_plans(band_graph(), "band");
    check_plans(random_graph(24, 60, 1, 5, 11), "24 x 60");
    check_plans(random_graph(40, 40, 0, 8, 12345), "40 x 40");
    check_plans(random_graph(7, 200, 1, 3, 99), "7 x 200");
    check_plans(random_graph(64, 31, 1, 6, 7), "64 x 31");
    check_colourings(pcm_where(7, 11, [](int, int) { return false; }), "no entry");
    for (int seed = 0; seed < 48; ++seed) check_colourings(random_graph(5 + seed % 19, 7 + seed % 23, 0, 7, static_cast<std::uint64_t>(seed)), "graph " + std::to_string(seed));
    // More colours than entries of any unit: two cliques of 160 units, and five that overlap.
    check_colourings(pcm_where(320, 2, [](int row, int bit) { return row / 160 == bit; }), "two cliques");
    check_colourings(random_graph(300, 5, 1, 2, 2345), "overlapping cliques");
    check_lane_classes();
    check_edges();
    return finish();
}
