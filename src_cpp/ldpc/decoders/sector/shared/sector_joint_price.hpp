// sector/shared/sector_joint_price.hpp
//
// The faults that a solution of each sector stands for together, and their price (SectorOptions::joint_repair).
//
// A solution of a sector is a set of its groups. A fault sets one group of a sector or one of each. So two solutions
// stand for one correction of the whole problem: some pairs of groups, one of each sector, by a fault that sets both,
// and every other group by a fault that sets it alone. join_sectors takes the pairs in the order of what they save
// against two single faults, among equal ones the lower group of sector 0 and then of sector 1 first, each group once.
// That is a greedy matching: no search for the cheapest.
//
// Prices are whole numbers (whole_price), so that a sum does not depend on the order of its terms and every machine
// finds the same ties. They are read from the model where they are needed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "sector_joint_loops.hpp"
#include "sector_model.hpp"

namespace ldpc::sector_detail {

// The price of a group that no single fault sets, above every correction's: a pairing takes the group first, and a
// correction that costs as much is none.
inline constexpr std::int64_t kJointImpossible = std::int64_t{1} << 48;

struct JointJoin {
    struct Pair {
        std::int64_t saved;
        int first, second, fault;  // places in the two solutions
    };
    struct Single {
        std::int64_t price;
        int fault;
    };
    std::vector<int> place;  // [groups of sector 1] one more than the group's place in its solution, else 0
    std::vector<Pair> pairs;
    std::vector<Single> single[2];
};

// `groups[s]` lists the set groups of sector s, ascending. `faults` receives the correction, ascending. The result is
// its price, at least kJointImpossible where there is none.
inline std::int64_t join_sectors(const SectorModel& model, const std::span<const int> (&groups)[2], JointJoin& work, std::vector<int>& faults) {
    const std::vector<double>& llr = model.llr();
    std::int64_t price = 0;
    // Calls f(fault, its group in the other sector or -1) for the faults of a group.
    const auto each = [&](int s, int group, auto&& f) {
        const SectorGraph& g = model.sector(s);
        const std::vector<int>& other = model.group_of(1 - s);
        for (int k = g.group_parent_ptr[static_cast<std::size_t>(group)]; k < g.group_parent_ptr[static_cast<std::size_t>(group) + 1]; ++k) {
            const int j = g.group_parent_ind[static_cast<std::size_t>(k)];
            f(j, other[static_cast<std::size_t>(j)]);
        }
    };
    for (const int s : {0, 1}) {
        work.single[s].clear();
        for (const int group : groups[s]) {
            JointJoin::Single best{kJointImpossible, -1};
            each(s, group, [&](int j, int with) {
                if (with >= 0) return;
                const std::int64_t own = whole_price(llr[static_cast<std::size_t>(j)]);
                if (own < best.price) best = {own, j};
            });
            work.single[s].push_back(best);
            price += best.price;
        }
    }
    work.place.resize(static_cast<std::size_t>(model.sector(1).columns));  // zeros between calls
    for (std::size_t i = 0; i < groups[1].size(); ++i) work.place[static_cast<std::size_t>(groups[1][i])] = static_cast<int>(i) + 1;
    work.pairs.clear();
    for (std::size_t i = 0; i < groups[0].size(); ++i)
        each(0, groups[0][i], [&](int j, int with) {
            const int at = with < 0 ? 0 : work.place[static_cast<std::size_t>(with)];
            if (at == 0) return;
            const std::int64_t saved = work.single[0][i].price + work.single[1][static_cast<std::size_t>(at - 1)].price -
                                       whole_price(llr[static_cast<std::size_t>(j)]);
            if (saved > 0) work.pairs.push_back({saved, static_cast<int>(i), at - 1, j});
        });
    for (const int group : groups[1]) work.place[static_cast<std::size_t>(group)] = 0;
    std::sort(work.pairs.begin(), work.pairs.end(), [](const JointJoin::Pair& a, const JointJoin::Pair& b) {
        if (a.saved != b.saved) return a.saved > b.saved;
        if (a.first != b.first) return a.first < b.first;
        return a.second != b.second ? a.second < b.second : a.fault < b.fault;
    });
    faults.clear();
    for (const JointJoin::Pair& pair : work.pairs) {
        JointJoin::Single& first = work.single[0][static_cast<std::size_t>(pair.first)];
        JointJoin::Single& second = work.single[1][static_cast<std::size_t>(pair.second)];
        if (first.price < 0 || second.price < 0) continue;  // taken
        first.price = second.price = -1;
        price -= pair.saved;
        faults.push_back(pair.fault);
    }
    for (const auto& singles : work.single)
        for (const JointJoin::Single& own : singles)
            if (own.price >= 0) faults.push_back(own.fault);
    std::sort(faults.begin(), faults.end());
    return price;
}

}  // namespace ldpc::sector_detail
