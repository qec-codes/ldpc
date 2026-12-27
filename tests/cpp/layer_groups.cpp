// Host-only invariants for shared colour balancing and CPU/CUDA path orders.
#include "support/check.hpp"

#include "ldpc/utils/axis_layering.hpp"
#include "ldpc/utils/axis_layer_plan.hpp"
#include "ldpc/utils/axis_orders.hpp"
#include "ldpc/decoders/ensemble/layered_member_generation.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
void require(bool value) { ldpc_test::require(value, "a layer group invariant does not hold"); }
using Groups = std::vector<std::vector<int>>;
std::int64_t potential(const Groups& groups, const std::vector<int>& weights) {
    std::int64_t result = 0;
    for (const auto& group : groups) {
        std::int64_t load = 0;
        for (int unit : group) load += weights[static_cast<std::size_t>(unit)];
        result += load * load;
    }
    return result;
}
void check(const ldpc::PCM& pcm) {
    const auto original_ptr = pcm.csr_ptr, original_ind = pcm.csr_ind;
    for (bool horizontal : {false, true}) {
        const int count = horizontal ? pcm.check_count : pcm.bit_count;
        const int opposite_count = horizontal ? pcm.bit_count : pcm.check_count;
        // Independently construct the conflict sets directly from H.
        std::vector<std::vector<int>> touches(static_cast<std::size_t>(count));
        for (int row = 0; row < pcm.check_count; ++row)
            for (int e = pcm.csr_ptr[static_cast<std::size_t>(row)];
                 e < pcm.csr_ptr[static_cast<std::size_t>(row) + 1]; ++e) {
                const int col = pcm.csr_ind[static_cast<std::size_t>(e)];
                touches[static_cast<std::size_t>(horizontal ? row : col)].push_back(horizontal ? col : row);
            }
        std::vector<int> ptr, ind;
        const auto axis = ldpc::axis_layering::axis_incidence(pcm, horizontal, ptr, ind);
        for (auto strategy : {ldpc::SerialEnsembleColouring::Dsatur}) {
        const ldpc::SerialEnsembleColouringSpec spec{strategy};
        const auto base = ldpc::axis_layering::build_colouring(axis, ldpc::axis_layering::LayerBalance::None, spec).layers;
        require(base == ldpc::axis_layering::AxisLayerPlan::build(pcm, horizontal, nullptr, spec)->colouring().layers);
        for (auto mode : {ldpc::axis_layering::LayerBalance::None, ldpc::axis_layering::LayerBalance::Nodes,
                          ldpc::axis_layering::LayerBalance::Degree}) {
            const auto colouring = ldpc::axis_layering::build_colouring(axis, mode, spec);
            const auto& groups = colouring.layers;
            require(groups == ldpc::axis_layering::build_colouring(axis, mode, spec).layers);
            require(groups.size() == base.size());
            const auto paths = ldpc::axis_layering::build_path_orders(
                axis, 8, 709, 1, horizontal, true, mode, spec);
            const auto prefix = ldpc::axis_layering::build_path_orders(
                axis, 3, 709, 1, horizontal, true, mode, spec);
            require(std::equal(prefix.begin(), prefix.end(), paths.begin()));
            for (const auto& path : paths) {
                require(path.size() == static_cast<std::size_t>(count));
                std::vector<bool> admitted(groups.size());
                std::size_t position = 0;
                while (position < path.size()) {
                    const auto colour = static_cast<std::size_t>(
                        colouring.layer_of[static_cast<std::size_t>(path[position])]);
                    require(!admitted[colour]);
                    admitted[colour] = true;
                    const auto& block = groups[colour];
                    require(position + block.size() <= path.size());
                    require(std::equal(block.begin(), block.end(), path.begin() +
                                       static_cast<std::ptrdiff_t>(position)));
                    position += block.size();
                }
                require(std::all_of(admitted.begin(), admitted.end(), [](bool present) { return present; }));
            }
            std::vector<int> seen(static_cast<std::size_t>(count));
            std::vector<int> weights(static_cast<std::size_t>(count), 1);
            for (int unit = 0; unit < count; ++unit)
                if (mode == ldpc::axis_layering::LayerBalance::Degree)
                    weights[static_cast<std::size_t>(unit)] = std::max(1, static_cast<int>(touches[static_cast<std::size_t>(unit)].size()));
            for (const auto& group : groups) {
                require(!group.empty());
                std::vector<bool> occupied(static_cast<std::size_t>(opposite_count));
                for (int unit : group) {
                    require(unit >= 0 && unit < count);
                    require(++seen[static_cast<std::size_t>(unit)] == 1);
                    for (int opposite : touches[static_cast<std::size_t>(unit)]) {
                        require(!occupied[static_cast<std::size_t>(opposite)]);
                        occupied[static_cast<std::size_t>(opposite)] = true;
                    }
                }
            }
            require(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
            require(potential(groups, weights) <= potential(base, weights));
        }
    }
    }
    require(pcm.csr_ptr == original_ptr && pcm.csr_ind == original_ind);
}

template <typename T>
void check_layered_members() {
    using Axis = ldpc::SerialEnsembleAxis;
    using Ensemble = ldpc::SerialScheduleEnsemble<T>;
    const auto h = Axis::HorizontalChecks, v = Axis::VerticalBits;
    // Rectangular cliques have three horizontal layers and four vertical ones.
    const ldpc::PCM pcm(3, 4, {0, 4, 8, 12},
                        {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3});
    const auto original_ptr = pcm.csr_ptr, original_ind = pcm.csr_ind;
    const auto same = [](const auto& a, const auto& b) {
        require(a.size() == b.size());
        for (std::size_t i = 0; i < a.size(); ++i)
            require(a[i].axis == b[i].axis && a[i].order == b[i].order);
    };
    // A cycle gives colour classes of several members, so member zero of the
    // layered cohort differs from the identity order that the off switch gives,
    // and an ignored switch fails here.
    const ldpc::PCM cycle(4, 4, {0, 2, 4, 6, 8}, {0, 1, 1, 2, 2, 3, 0, 3});
    for (auto axis : {h, v}) {
        std::vector<int> ptr, ind;
        const auto groups = ldpc::axis_layering::build_colouring(
            cycle, axis == h, ptr, ind).layers;
        for (int count : {1, 2}) {
            const auto from_groups = Ensemble::generate_layered_members(cycle, count, 69, axis, {}, nullptr, &groups);
            const auto off = Ensemble::generate_members(cycle, count, 69, {axis});
            same(from_groups, Ensemble::generate_layered_members(cycle, count, 69, axis));
            require(off[0].order == std::vector<int>({0, 1, 2, 3}));
            require(from_groups[0].order != off[0].order);
        }
    }
    for (auto strategy : {ldpc::SerialEnsembleColouring::Dsatur}) {
        const ldpc::SerialEnsembleColouringSpec colouring{strategy};
        for (uint64_t seed : {uint64_t(0), uint64_t(69)}) {
            for (auto axis : {h, v}) {
                for (int count : {1, 3}) {
                    const auto expected = Ensemble::generate_layered_members(
                        pcm, count, seed, axis, colouring);
                    for (const auto& axes : {std::vector<Axis>{axis},
                                             std::vector<Axis>(count, axis)})
                        same(expected, ldpc::layered_detail::generate_members_for_axes<T>(
                            pcm, count, seed, axes, colouring));
                    if (axis == h)
                        same(expected, ldpc::layered_detail::generate_members_for_axes<T>(
                            pcm, count, seed, {}, colouring));
                }
            }
            // Three members per axis: RNG ordinals ignore interleaving, the
            // first on each axis is canonical, and all within-axis orders differ.
            const auto horizontal = Ensemble::generate_layered_members(pcm, 3, seed, h, colouring);
            const auto vertical = Ensemble::generate_layered_members(pcm, 3, seed, v, colouring);
            for (const auto& axes : {std::vector<Axis>{h, v, v, h, v, h},
                                     std::vector<Axis>{v, h, h, v, h, v}}) {
                const auto actual = ldpc::layered_detail::generate_members_for_axes<T>(
                    pcm, 6, seed, axes, colouring);
                same(actual, ldpc::layered_detail::generate_members_for_axes<T>(
                    pcm, 6, seed, axes, colouring));
                std::size_t hi = 0, vi = 0;
                std::vector<std::vector<int>> used_h, used_v;
                for (std::size_t i = 0; i < axes.size(); ++i) {
                    const auto& expected = axes[i] == h ? horizontal[hi++] : vertical[vi++];
                    require(actual[i].axis == axes[i] && actual[i].order == expected.order);
                    auto& used = axes[i] == h ? used_h : used_v;
                    require(std::find(used.begin(), used.end(), actual[i].order) == used.end());
                    used.push_back(actual[i].order);
                }
            }
        }
    }
    // One vertical member is a path, a lone member of a mixed cohort is not.
    const ldpc::PCM weights(6, 7, {0, 3, 5, 7, 9, 11, 11}, {4, 0, 2, 1, 3, 2, 3, 4, 5, 5, 0});
    const ldpc::SerialEnsembleColouringSpec dsatur{ldpc::SerialEnsembleColouring::Dsatur},
        by_weight{ldpc::SerialEnsembleColouring::WeightAscending};
    const auto lone = [&](Axis axis, ldpc::SerialEnsembleColouringSpec spec) {
        return Ensemble::generate_layered_members(weights, 1, 69, axis, spec);
    };
    require(lone(v, by_weight)[0].order != lone(v, dsatur)[0].order);
    same(ldpc::layered_detail::generate_members_for_axes<T>(weights, 1, 69, {v}), lone(v, by_weight));
    const auto mixed = ldpc::layered_detail::generate_members_for_axes<T>(weights, 2, 69, {h, v});
    require(mixed[0].order == lone(h, dsatur)[0].order && mixed[1].order == lone(v, dsatur)[0].order);
    // A supplied homogeneous partition keeps the caller's order.
    for (auto axis : {h, v}) {
        const Groups groups = axis == h ? Groups{{2}, {0}, {1}}
                                       : Groups{{3}, {1}, {0}, {2}};
        same(Ensemble::generate_layered_members(pcm, 3, 69, axis, {}, nullptr, &groups),
             ldpc::layered_detail::generate_members_for_axes<T>(pcm, 3, 69, {axis}, {}, &groups));
    }
    for (int count : {0, 129})
        ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(pcm, count, 0, {}); },
                "ensemble_size must be in [1, 128]");
    for (const auto& axes : {std::vector<Axis>{h, v}, std::vector<Axis>{h, h}})
        ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(pcm, 3, 0, axes); },
                "axes must contain one entry or one entry per member");
    ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(
        pcm, 3, 0, {h, v, static_cast<Axis>(99)}); }, "invalid serial ensemble axis");
    for (const Groups& groups : {Groups{}, Groups{{0}, {1}, {2}}})
        ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(
            pcm, 3, 0, {h, v, h}, {}, &groups); }, "cannot use one layers partition");
    const Groups empty;
    ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(
        pcm, 1, 0, {h}, {}, &empty); }, "layers");
    // Capacity is per axis: H has 1! orders, V has 2!.
    const ldpc::PCM asymmetric(2, 3, {0, 2, 3}, {0, 1, 2});
    const auto admitted = ldpc::layered_detail::generate_members_for_axes<T>(asymmetric, 3, 69, {h, v, v});
    require(admitted.size() == 3 && admitted[1].order != admitted[2].order);
    ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(
        asymmetric, 3, 0, {h, h, v}); }, "exceeds the 1 distinct layer orders");
    ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_members_for_axes<T>(
        asymmetric, 4, 0, {h, v, v, v}); }, "exceeds the 2 distinct layer orders");
    // The capacity rule: an inferred layered family short of L! orders on an
    // axis draws the random family (same count, seed, axes); an explicit one
    // refuses in the caller's voice, naming L, L! and layered=False.
    struct Voice {
        [[noreturn]] static void refuse(const std::string& message) {
            throw std::invalid_argument(message);
        }
    };
    auto family = ldpc::SerialEnsembleMemberFamily::Layered;
    same(ldpc::layered_detail::generate_cohort<Voice, T>(
             asymmetric, 3, 11, {h, h, v}, true, true, {}, nullptr, 64, family),
         Ensemble::generate_members(asymmetric, 3, 11, {h, h, v}));
    require(family == ldpc::SerialEnsembleMemberFamily::Random);
    same(ldpc::layered_detail::generate_cohort<Voice, T>(
             asymmetric, 3, 69, {h, v, v}, true, true, {}, nullptr, 64, family),
         admitted);
    require(family == ldpc::SerialEnsembleMemberFamily::Layered);
    same(ldpc::layered_detail::generate_cohort<Voice, T>(
             asymmetric, 3, 69, {h, v, v}, false, false, {}, nullptr, 64, family),
         Ensemble::generate_members(asymmetric, 3, 69, {h, v, v}));
    require(family == ldpc::SerialEnsembleMemberFamily::Random);
    for (const bool inferred : {false, true}) {
        const Groups one{{0, 1}};
        bool refused = false;
        try {
            (void)ldpc::layered_detail::generate_cohort<Voice, T>(
                asymmetric, 2, 0, {h}, true, inferred, {}, inferred ? &one : nullptr, 64, family);
        } catch (const std::invalid_argument& error) {
            const std::string text = error.what();
            refused = text.find("exceeds the 1 distinct layer orders available from L = 1 layers (L! = 1)") !=
                          std::string::npos && text.find("layered=False") != std::string::npos;
        }
        require(refused);
    }
    // Malformed requests keep the generator's own refusals and their order.
    ldpc_test::expect_refusal([&] { (void)ldpc::layered_detail::generate_cohort<Voice, T>(
        asymmetric, 3, 0, {h, v}, true, false, {}, nullptr, 64, family); },
        "axes must contain one entry or one entry per member");
    const ldpc::PCM no_units(0, 0, {0}, {});
    const auto no_orders = ldpc::layered_detail::generate_members_for_axes<T>(no_units, 2, 0, {h, v});
    require(no_orders.size() == 2 && no_orders[0].order.empty() && no_orders[1].order.empty());
    require(pcm.csr_ptr == original_ptr && pcm.csr_ind == original_ind);
}
}

int main() {
    check_layered_members<float>();
    check_layered_members<double>();
    std::mt19937 rng(6907);
    for (int fixture = 0; fixture < 200; ++fixture) {
        const int rows = fixture % 29, cols = (fixture * 7) % 43;
        std::vector<int> ptr(static_cast<std::size_t>(rows) + 1), ind;
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col)
                if (rng() % 100U < static_cast<unsigned>((fixture + row * 13) % 80)) ind.push_back(col);
            ptr[static_cast<std::size_t>(row) + 1] = static_cast<int>(ind.size());
        }
        check(ldpc::PCM(rows, cols, ptr, ind));
    }
    check(ldpc::PCM(4, 7, {0, 0, 0, 0, 0}, {}));
    // A triangle proves K >= 3; six isolated rows give enough freedom for
    // exact 3/3/3 balance. Pin the canonical DSATUR partition too.
    const ldpc::PCM ragged(9, 3, {0, 2, 4, 6, 6, 6, 6, 6, 6, 6}, {0, 1, 0, 2, 1, 2});
    std::vector<int> ragged_ptr, ragged_ind;
    require(ldpc::axis_layering::build_colouring(ragged, true, ragged_ptr, ragged_ind).layers ==
            Groups{{0, 3, 4, 5, 6, 7, 8}, {1}, {2}});
    const auto balanced = ldpc::axis_layering::build_colouring(
        ragged, true, ragged_ptr, ragged_ind, ldpc::axis_layering::LayerBalance::Nodes).layers;
    require(balanced.size() == 3);
    require(std::all_of(balanced.begin(), balanced.end(), [](const auto& group) { return group.size() == 3; }));
    check(ragged);
    bool unlayered_rejected = false;
    try {
        std::vector<int> ptr, ind;
        const auto axis = ldpc::axis_layering::axis_incidence(ragged, true, ptr, ind);
        (void)ldpc::axis_layering::build_path_orders(
            axis, 2, 17, 0, true, false, ldpc::axis_layering::LayerBalance::Nodes);
    } catch (const std::exception&) { unlayered_rejected = true; }
    require(unlayered_rejected);
    bool rejected = false;
    try { (void)ldpc::PCM(1, 2, {0, 2}, {1, 1}); }
    catch (const std::exception&) { rejected = true; }
    require(rejected);
    rejected = false;
    try { (void)ldpc::axis_layering::build_colouring(ldpc::PCM(0, 0, {0}, {}), true, ragged_ptr, ragged_ind,
                                                      static_cast<ldpc::axis_layering::LayerBalance>(999)); }
    catch (const std::exception&) { rejected = true; }
    require(rejected);
    return ldpc_test::finish();
}
