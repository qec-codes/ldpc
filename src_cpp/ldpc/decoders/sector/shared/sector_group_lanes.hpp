// shared/sector_group_lanes.hpp
//
// GroupLanes, a layout of one sector's groups for kernels that decode a single
// shot: the vector lanes hold groups in place of shots. A decoder builds it
// once.
//
// The groups are sorted by degree (then by index) and cut into chunks of
// kGroupBucketLanes groups of one degree d. A chunk records d, its live lanes
// and the offset of its member block. Member k of lane l is at offset + k *
// kGroupBucketLanes + l: the member's parent and its prior, in the order in
// which the caller's group_parent lists the group.
//
// A padding lane repeats the first group of its chunk, so every index it reads
// is valid. A kernel must never store it.
//
// The layout knows no interface rule. A rule that needs another value for each
// member or row builds it with member_order or member_row_bits. The width of a
// chunk must equal Kernels::group_bucket_lanes, which the decoder checks.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_GROUP_LANES_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_GROUP_LANES_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ldpc::sector_detail {

inline constexpr int kGroupBucketLanes = 16;

template <typename T>
struct GroupLanes {
    std::vector<int> chunk;   // [chunks][3]: degree, live lanes, member offset
    std::vector<int> group;   // [chunks][lanes]
    std::vector<int> parent;  // member blocks
    std::vector<T> lambda;    // member blocks
    int chunks() const noexcept { return static_cast<int>(chunk.size() / 3U); }
    std::size_t bytes() const noexcept {
        return (chunk.capacity() + group.capacity() + parent.capacity()) * sizeof(int) + lambda.capacity() * sizeof(T);
    }
    // A per-parent table in the layout's member order (padding lanes read their chunk's first group).
    template <typename X>
    std::vector<X> member_order(const X* per_parent) const {
        std::vector<X> out;
        out.reserve(parent.size());
        for (const int p : parent) out.push_back(per_parent[p]);
        return out;
    }
    // A per-parent flag as lane bits, one word per member row (padding lanes 0).
    std::vector<std::uint16_t> member_row_bits(const std::uint8_t* per_parent) const {
        std::vector<std::uint16_t> rows;
        for (std::size_t c = 0; c < chunk.size(); c += 3U) {
            const int d = chunk[c], live = chunk[c + 1U], offset = chunk[c + 2U];
            for (int k = 0; k < d; ++k) {
                std::uint16_t bits = 0;
                for (int l = 0; l < live; ++l)
                    if (per_parent[parent[static_cast<std::size_t>(offset + k * kGroupBucketLanes + l)]])
                        bits = static_cast<std::uint16_t>(bits | (1U << l));
                rows.push_back(bits);
            }
        }
        return rows;
    }
};

template <typename T>
inline GroupLanes<T> prepare_group_lanes(int columns, const int* group_ptr, const int* group_parent,
                                         const double* lambda) {
    constexpr int L = kGroupBucketLanes;
    const auto degree = [&](int g) { return group_ptr[g + 1] - group_ptr[g]; };
    std::vector<int> order(static_cast<std::size_t>(columns));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return degree(x) < degree(y); });
    GroupLanes<T> b;
    for (std::size_t i = 0; i < order.size();) {
        const int d = degree(order[i]);
        std::size_t end = i;
        while (end < order.size() && end - i < static_cast<std::size_t>(L) && degree(order[end]) == d) ++end;
        const int live = static_cast<int>(end - i);
        b.chunk.insert(b.chunk.end(), {d, live, static_cast<int>(b.parent.size())});
        for (int l = 0; l < L; ++l) b.group.push_back(order[i + static_cast<std::size_t>(l < live ? l : 0)]);
        for (int k = 0; k < d; ++k)
            for (int l = 0; l < L; ++l) {
                const int p = group_parent[group_ptr[order[i + static_cast<std::size_t>(l < live ? l : 0)]] + k];
                b.parent.push_back(p);
                b.lambda.push_back(static_cast<T>(lambda[p]));
            }
        i = end;
    }
    return b;
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_GROUP_LANES_HPP
