// axis_orders.hpp
//
// Builds the order in which each path of an ensemble or a sector decoder visits one axis. An ordinary path shuffles the
// units. A layered path orders the conflict-free blocks of the colouring, in pairs that run one block order forwards
// and backwards.
//
// - The first k orders do not depend on how many paths follow.
// - Runs at setup, for CPU and CUDA owners alike, never in an iteration.
#ifndef LDPC_UTILS_AXIS_ORDERS_HPP
#define LDPC_UTILS_AXIS_ORDERS_HPP

#include "axis_layering.hpp"
#include "seed.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ldpc::axis_layering {

// The block order of the first layered path, a pure function of the colouring.
// The class with the most edges leads and the class sharing the fewest opposite
// nodes with it closes the iteration, so those two meet only across the wrap into
// the next iteration. The other classes chain inward from both ends, each placed
// next to the class it shares most with. Ties take the lowest class index.
inline std::vector<int> lead_layer_order(const AxisIncidence& axis, const Colouring& colouring) {
    const int count = static_cast<int>(colouring.layers.size());
    if (count == 0) return {};
    std::vector<std::int64_t> edges(static_cast<std::size_t>(count), 0), shared;
    for (int unit = 0; unit < axis.unit_count; ++unit)
        edges[static_cast<std::size_t>(colouring.layer_of[static_cast<std::size_t>(unit)])] +=
            axis.unit_ptr[unit + 1] - axis.unit_ptr[unit];
    const auto share_with = [&](int layer) {
        shared.assign(static_cast<std::size_t>(count), 0);
        for (const int unit : colouring.layers[static_cast<std::size_t>(layer)])
            for (int edge = axis.unit_ptr[unit]; edge < axis.unit_ptr[unit + 1]; ++edge) {
                const int node = axis.unit_ind[edge];
                for (int other = axis.opposite_ptr[node]; other < axis.opposite_ptr[node + 1]; ++other)
                    if (axis.opposite_ind[other] != unit)
                        ++shared[static_cast<std::size_t>(
                            colouring.layer_of[static_cast<std::size_t>(axis.opposite_ind[other])])];
            }
    };
    std::vector<char> placed(static_cast<std::size_t>(count), 0);
    const auto take = [&](bool most) {
        int pick = -1;
        for (int layer = 0; layer < count; ++layer) {
            if (placed[static_cast<std::size_t>(layer)]) continue;
            const auto value = shared[static_cast<std::size_t>(layer)];
            if (pick < 0 || (most ? value > shared[static_cast<std::size_t>(pick)]
                                  : value < shared[static_cast<std::size_t>(pick)])) pick = layer;
        }
        placed[static_cast<std::size_t>(pick)] = 1;
        return pick;
    };
    std::vector<int> head{static_cast<int>(std::max_element(edges.begin(), edges.end()) - edges.begin())}, tail;
    placed[static_cast<std::size_t>(head.front())] = 1;
    if (count > 1) {
        share_with(head.front());
        tail.push_back(take(false));
    }
    for (int left = count - 2, front = 1; left > 0; --left, front ^= 1) {
        auto& end = front ? head : tail;
        share_with(end.back());
        end.push_back(take(true));
    }
    head.insert(head.end(), tail.rbegin(), tail.rend());
    return head;
}

// The seed depends on path, stream (the sector index) and axis, never on the
// requested cohort size. Ordinary path zero is identity. Layered paths come in
// pairs: an even path takes a block order (path zero the one above, later even
// paths a seeded permutation) and the odd path after it runs that order
// backwards.
// Each block keeps the colouring's unit order. Permuting commuting units
// within a block leaves the dependency trace unchanged. `refine`, where given,
// replaces the classes of checks before the blocks are ordered.
// Small colour spaces can repeat orders; the caller preserves path identities
// and reports actual diversity instead of silently resampling or dropping paths.
inline std::vector<std::vector<int>> build_path_orders(
    const AxisIncidence& axis, int paths, std::uint64_t seed, int stream,
    bool horizontal, bool layered, LayerBalance balance = LayerBalance::None,
    SerialEnsembleColouringSpec spec = {}, void (*refine)(const AxisIncidence&, Colouring&) = nullptr) {
    validate_colouring_spec(spec);
    if (!layered && !is_default_colouring(spec)) {
        LDPC_THROW("a colouring strategy requires layered paths");
    }
    if (axis.unit_count < 0 || paths < 1 || stream < 0) {
        LDPC_THROW("path orders require a valid axis, positive path count and non-negative stream");
    }
    if (!layered && balance != LayerBalance::None) {
        LDPC_THROW("layer balance requires layered paths");
    }
    Colouring colouring = layered ? build_colouring(axis, balance, spec) : Colouring{};
    if (layered && horizontal && refine) refine(axis, colouring);
    const int units = layered ? static_cast<int>(colouring.layers.size()) : axis.unit_count;
    const std::vector<int> lead = layered ? lead_layer_order(axis, colouring) : std::vector<int>{};
    std::vector<std::vector<int>> result(static_cast<std::size_t>(paths));
    std::vector<int> order(static_cast<std::size_t>(units));
    for (int path = 0; path < paths; ++path) {
        const int drawn = layered ? path & ~1 : path;
        std::iota(order.begin(), order.end(), 0);
        if (layered && drawn == 0) {
            order = lead;
        } else if (drawn != 0) {
            std::uint64_t state = seed ^
                (static_cast<std::uint64_t>(drawn) * UINT64_C(0x9E3779B97F4A7C15)) ^
                ((static_cast<std::uint64_t>(stream) + 1U) * UINT64_C(0xC2B2AE3D27D4EB4F)) ^
                (horizontal ? UINT64_C(0) : UINT64_C(0x165667B19E3779F9));
            for (int index = units - 1; index > 0; --index) {
                const auto other = static_cast<std::size_t>(
                    utils::splitmix64(state) % static_cast<std::uint64_t>(index + 1));
                std::swap(order[static_cast<std::size_t>(index)], order[other]);
            }
        }
        auto& destination = result[static_cast<std::size_t>(path)];
        if (!layered) {
            destination = order;
            continue;
        }
        if (path & 1) std::reverse(order.begin(), order.end());
        destination.reserve(static_cast<std::size_t>(axis.unit_count));
        for (const int layer : order) {
            const auto& members = colouring.layers[static_cast<std::size_t>(layer)];
            destination.insert(destination.end(), members.begin(), members.end());
        }
    }
    return result;
}

}  // namespace ldpc::axis_layering
#endif
