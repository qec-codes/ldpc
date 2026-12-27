// lane_colouring.hpp
//
// Colour classes that fill the row lanes: a setup-only step between the colouring of axis_layering.hpp and the path
// orders of axis_orders.hpp. Classes stay sets of pairwise compatible units, and one rule serves every machine: no lane
// width is read from the host. Only the sector schedule applies it (decoders/sector/shared/sector_schedule.hpp).
#ifndef LDPC_UTILS_LANE_COLOURING_HPP
#define LDPC_UTILS_LANE_COLOURING_HPP

#include "axis_layering.hpp"
#include "seed.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

namespace ldpc::axis_layering {

// The lane classes: no more than the colouring's own, in at most three quarters of its tiles of kLaneUnits units. A
// tabu search moves one conflicting or surplus unit at a time to the class where it meets the fewest others; its seed is
// fixed and its work bounded by a count, so the result is a function of the axis alone, on every machine. Without such
// a cover the colouring stays.
inline constexpr int kLaneUnits = 16;
// The units and classes all trials of one axis may look at: some tens of milliseconds.
inline constexpr long kLaneSearchWork = 40'000'000;

// Whether a search ends in `colours` classes of at most `capacity` pairwise compatible units before `work` is used up.
inline bool capped_colouring(const std::vector<std::vector<int>>& conflicts, int colours, int capacity, long& work,
                             std::vector<int>& layer_of) {
    const auto units = conflicts.size(), k = static_cast<std::size_t>(colours);
    std::uint64_t state = 1;
    const auto draw = [&](long bound) {
        return static_cast<long>(utils::splitmix64(state) % static_cast<std::uint64_t>(bound));
    };
    std::vector<int> size(k, 0), met(units * k, 0);
    std::vector<long> until(units * k, 0);
    layer_of.resize(units);
    for (std::size_t u = 0; u < units; ++u) ++size[static_cast<std::size_t>(layer_of[u] = static_cast<int>(u % k))];
    long cost = 0;
    for (std::size_t u = 0; u < units; ++u)
        for (const int other : conflicts[u]) {
            ++met[u * k + static_cast<std::size_t>(layer_of[static_cast<std::size_t>(other)])];
            cost += static_cast<std::size_t>(other) < u && layer_of[static_cast<std::size_t>(other)] == layer_of[u];
        }
    for (const int n : size) cost += std::max(0, n - capacity);
    for (long move = 1; cost > 0 && work > 0; ++move) {
        work -= static_cast<long>(units);
        long best = std::numeric_limits<long>::max(), ties = 0;
        std::size_t unit = 0, target = 0;
        for (std::size_t u = 0; u < units; ++u) {
            const auto own = static_cast<std::size_t>(layer_of[u]);
            if (!met[u * k + own] && size[own] <= capacity) continue;
            work -= colours;
            for (std::size_t c = 0; c < k; ++c) {
                const long change = met[u * k + c] - met[u * k + own] + (size[c] >= capacity) - (size[own] > capacity);
                if (c == own || change > best || (until[u * k + c] > move && cost + change > 0)) continue;
                ties = change < best ? 1 : ties + 1;
                best = change;
                if (draw(ties) == 0) { unit = u; target = c; }
            }
        }
        if (!ties) continue;
        const auto own = static_cast<std::size_t>(layer_of[unit]);
        for (const int other : conflicts[unit]) {
            --met[static_cast<std::size_t>(other) * k + own];
            ++met[static_cast<std::size_t>(other) * k + target];
        }
        --size[own];
        ++size[target];
        layer_of[unit] = static_cast<int>(target);
        cost += best;
        until[unit * k + own] = move + 1 + draw(10) + 3 * cost / 5;
    }
    return cost == 0;
}

inline void fill_lanes(const AxisIncidence& axis, Colouring& colouring) {
    const auto units = static_cast<std::size_t>(axis.unit_count);
    const auto tiles_of = [](std::size_t members) { return static_cast<int>((members + kLaneUnits - 1U) / kLaneUnits); };
    int tiles = 0;
    for (const auto& layer : colouring.layers) tiles += tiles_of(layer.size());
    std::vector<std::vector<int>> conflicts(units);
    for (std::size_t u = 0; u < units; ++u) {
        auto& list = conflicts[u];
        for (int e = axis.unit_ptr[u]; e < axis.unit_ptr[u + 1]; ++e)
            for (int f = axis.opposite_ptr[axis.unit_ind[e]]; f < axis.opposite_ptr[axis.unit_ind[e] + 1]; ++f)
                if (axis.opposite_ind[f] != static_cast<int>(u)) list.push_back(axis.opposite_ind[f]);
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    // No cover has fewer classes than a set of pairwise conflicting units has members: the largest of the sets grown
    // from each unit in index order.
    int least = 1;
    std::vector<int> common, kept;
    for (const auto& list : conflicts) {
        int members = 1;
        for (common = list; !common.empty(); common.swap(kept), ++members) {
            const auto& next = conflicts[static_cast<std::size_t>(common.front())];
            kept.clear();
            std::set_intersection(common.begin(), common.end(), next.begin(), next.end(), std::back_inserter(kept));
        }
        least = std::max(least, members);
    }
    std::vector<std::pair<int, int>> trials;  // tiles, then the classes, most first
    for (int k = static_cast<int>(colouring.layers.size()); k >= least; --k) {
        const auto classes = static_cast<std::size_t>(k);
        const int trial = k * tiles_of((units + classes - 1U) / classes);
        if (4 * trial <= 3 * tiles) trials.emplace_back(trial, -k);
    }
    std::sort(trials.begin(), trials.end());
    std::vector<int> layer_of;
    long work = kLaneSearchWork;
    for (const auto& [trial, classes] : trials) {
        const int k = -classes;
        if (!capped_colouring(conflicts, k, trial / k * kLaneUnits, work, layer_of)) continue;
        colouring.layers.assign(static_cast<std::size_t>(k), {});
        for (std::size_t u = 0; u < units; ++u)
            colouring.layers[static_cast<std::size_t>(layer_of[u])].push_back(static_cast<int>(u));
        canonicalise_layers(colouring);
        return;
    }
}

}  // namespace ldpc::axis_layering
#endif
