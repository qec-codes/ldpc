// sector_code_lanes.hpp
//
// CodeGroupLanes and CodeClassLanes, the exact rule on integer codes
// (shared/sector_phi_table.hpp) for a single shot on the CPU, whose vector lanes
// hold groups in place of shots (shared/sector_group_lanes.hpp). The first is
// the layout that every pass between the sectors reads, the second the first
// cycle's messages, one for each class of equal members.
//
// Both follow from the priors: SectorDecoder builds them at construction and
// again when it takes other priors.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_CODE_LANES_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_CODE_LANES_HPP

#include "shared/sector_group_lanes.hpp"
#include "shared/sector_phi_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {

// The exact rule's all-groups lanes of one sector of one code interface (the
// width-1 integer tables of the gather objects): the sector's layout
// (sector_group_lanes.hpp) with lambda_q as its member-order prior, and the
// cycle-0 exclusions in member order, excl_phi, and bits 0 and 1 of
// `negative` as lane bits per member row (`parity`, `zero`). The layout is
// ordered for the cycle-0 publication, which evaluates one inverse per
// member row unless every live lane repeats the row before: a group's
// members are listed class by class (one exclusion, so one table input, a
// run of rows), the classes by falling size, so a row repeats where the
// classes of a chunk's lanes line up. The groups keep the layout's order.
// The group quantities the bodies form over a group's members (an int32
// sum, a minimum, a sign parity, zero masks) are order-free, and every code
// is stored by parent.
template <typename Q>
struct CodeGroupLanes {
    GroupLanes<Q> lanes;
    std::vector<std::int32_t> excl_phi;
    std::vector<std::uint16_t> parity, zero;
    // The aggregate's constant rows. A parent with no group in the other
    // sector receives no message from it (its slot of that sector's message
    // row is never written), so its cavity is lambda_q and its Phi a
    // constant. Such members lead their group, and the first constant[c + 1] -
    // constant[c] member rows of chunk c hold one on every lane (the least
    // count among its live lanes); constant_phi holds those rows'
    // Phi[|lambda_q|], [rows][kGroupBucketLanes] from row constant[c].
    std::vector<int> constant;
    std::vector<std::int32_t> constant_phi;
    // Whether every lambda_q is positive: no cavity of an initial visit is then
    // negative or zero, so its messages take the evidence's sign.
    bool positive = false;
    // [columns]: each group's live lane, chunk * kGroupBucketLanes + lane, and the zero limit row with which
    // Kernels::code_threshold_groups lists the groups of negative evidence.
    std::vector<int> lane_of;
    std::vector<Q> zero_limit;
};

// The codes q.quantize gives `count` finite numbers, within +-cap: adding and subtracting 1.5 * 2^52 rounds a number of
// this size to the nearest integer, halves to even, and a number that is not zero takes a code that is not zero.
template <typename Q, typename Real>
inline void quantize_priors(const Quantization<Q>& q, const Real* value, std::size_t count, int cap, Q* out) {
    const double scale = std::ldexp(1.0, q.frac_bits), top = cap;
    for (std::size_t j = 0; j < count; ++j) {
        const double scaled = std::min(std::max(static_cast<double>(value[j]) * scale, -top), top);
        const double code = (scaled + 0x1.8p52) - 0x1.8p52;
        const int sign = (value[j] > Real(0)) - (value[j] < Real(0));
        out[j] = static_cast<Q>(static_cast<int>(code) + (code == 0.0 ? sign : 0));
    }
}

// One group's members (parents) for the lanes: the members `lone` flags (null: none) first; the members with one
// exclusion consecutive, the classes by falling size, ties by exclusion; a class's members in the order given, which is
// quick where equal exclusions stand together in ascending order.
struct GroupClassOrder {
    std::vector<std::uint64_t> member, run;  // (exclusion, position) of each member; (count - size, first member) of each class
    // The order goes to `out`, and to `lead` the one with the class of the last flagged member ahead of the others.
    // Returns whether the two differ.
    bool write(const int* group, int count, const std::int32_t* excl_phi, const std::uint8_t* lone, int* lead, int* out) {
        member.resize(static_cast<std::size_t>(count));
        for (int k = 0; k < count; ++k)
            member[static_cast<std::size_t>(k)] =
                std::uint64_t{static_cast<std::uint32_t>(excl_phi[group[k]])} << 32 | static_cast<std::uint32_t>(k);
        if (!std::is_sorted(member.begin(), member.end())) std::sort(member.begin(), member.end());
        run.clear();
        for (std::size_t k = 0, end = 0; k < member.size(); k = end) {
            while (end < member.size() && member[end] >> 32 == member[k] >> 32) ++end;
            run.push_back(std::uint64_t{static_cast<std::uint32_t>(member.size() - (end - k))} << 32 | k);
        }
        if (!std::is_sorted(run.begin(), run.end())) std::sort(run.begin(), run.end());
        int flagged = 0;
        for (int k = 0; k < count && lone != nullptr; ++k) flagged += lone[group[k]] != 0;
        int *first = out, *rest = out + flagged, *from = rest, *to = rest;
        for (const std::uint64_t entry : run) {
            const std::size_t begin = entry & 0xffffffffU, size = member.size() - static_cast<std::size_t>(entry >> 32);
            int* const here = rest;
            const int* const before = first;
            for (std::size_t k = begin; k < begin + size; ++k) {
                const int j = group[member[k] & 0xffffffffU];
                *(flagged != 0 && lone[j] ? first++ : rest++) = j;
            }
            if (first != before) from = here, to = rest;  // the class of the last flagged member so far
        }
        std::copy(out, out + count, lead);
        if (from == to || from == out + flagged) return false;
        std::rotate(lead + flagged, lead + (from - out), lead + (to - out));
        return true;
    }
};

// The inverse evaluations of one full cycle-0 publication over a layout whose exclusions stand in member order in
// `excl_phi`: one per member row of a chunk of degree above one, unless every live lane repeats the exclusion of the
// row before (counted over a whole chunk; an object that runs a chunk as two halves evaluates per half).
inline int publication_inverses(const std::vector<int>& chunk, const std::vector<std::int32_t>& excl_phi) {
    constexpr int L = kGroupBucketLanes;
    int rows = 0;
    for (std::size_t c = 0; c < chunk.size(); c += 3U) {
        const int degree = chunk[c], live = chunk[c + 1U];
        const std::int32_t* row = excl_phi.data() + chunk[c + 2U];
        rows += degree > 1;
        for (int k = 1; k < degree; ++k, row += L) {
            std::int32_t differs = 0;
            for (int l = 0; l < live; ++l) differs |= row[l] ^ row[L + l];
            rows += differs != 0;
        }
    }
    return rows;
}

// The numbers of `out` that follow from the priors, written in place: the
// members' priors, exclusions and flags, and the constant rows. The members
// keep the order of prepare_code_group_lanes, which made `out` and explains
// the arguments; no row depends on that order.
template <typename Q>
void set_code_group_lanes(int parents, const Q* lambda, const std::int32_t* excl_phi, const std::uint8_t* negative,
                          const SectorCodeTable<Q>& table, CodeGroupLanes<Q>& out) {
    constexpr int L = kGroupBucketLanes;
    const std::size_t slots = out.lanes.parent.size();
    out.lanes.lambda.resize(slots);
    out.excl_phi.resize(slots);
    for (std::size_t o = 0; o < slots; ++o) {
        const int j = out.lanes.parent[o];
        out.lanes.lambda[o] = lambda[j];
        out.excl_phi[o] = excl_phi[j];
    }
    out.positive = std::all_of(lambda, lambda + parents, [](Q value) { return value > 0; });
    out.parity.assign(slots / L, 0);
    out.zero.assign(slots / L, 0);
    for (int c = 0; c < out.lanes.chunks(); ++c) {
        const int* const chunk = out.lanes.chunk.data() + 3 * static_cast<std::size_t>(c);
        for (int k = 0; k < chunk[0] && !out.positive; ++k) {  // positive priors set no flag
            const auto row = static_cast<std::size_t>(chunk[2] / L + k);
            const int* const parent = out.lanes.parent.data() + row * L;
            unsigned parity = 0, zero = 0;
            for (int l = 0; l < chunk[1]; ++l) {
                parity |= (negative[parent[l]] & 1U) << l;
                zero |= (negative[parent[l]] >> 1 & 1U) << l;
            }
            out.parity[row] = static_cast<std::uint16_t>(parity);
            out.zero[row] = static_cast<std::uint16_t>(zero);
        }
        const auto constant = static_cast<std::size_t>(out.constant[static_cast<std::size_t>(c)]) * L;
        const auto end = static_cast<std::size_t>(out.constant[static_cast<std::size_t>(c) + 1U]) * L;
        for (std::size_t o = constant; o < end; ++o) {
            const int code = out.lanes.lambda[static_cast<std::size_t>(chunk[2]) + o - constant];
            out.constant_phi[o] = static_cast<std::int32_t>(table.phi[static_cast<std::size_t>(code < 0 ? -code : code)]);
        }
    }
}

// The lanes of `columns` groups (group_ptr / group_parent) over `parents`
// parents' lambda_q and one sector's cycle-0 exclusions of an interface with
// its table; `lone` ([parents], or null) flags the parents with no group in
// the other sector. The caller's group_parent keeps its order: the lanes hold
// their own, of the two orders with the flagged members first
// (GroupClassOrder) the one whose publication evaluates fewer inverses.
template <typename Q>
CodeGroupLanes<Q> prepare_code_group_lanes(int columns, const int* group_ptr, const int* group_parent, int parents,
                                           const Q* lambda, const std::int32_t* excl_phi, const std::uint8_t* negative,
                                           const SectorCodeTable<Q>& table, const std::uint8_t* lone) {
    constexpr int L = kGroupBucketLanes;
    CodeGroupLanes<Q> out;
    {
        const std::vector<double> prior(lambda, lambda + parents);
        out.lanes = prepare_group_lanes<Q>(columns, group_ptr, group_parent, prior.data());
    }
    // The flagged members of a group lead it, so the least count among a chunk's groups gives its constant rows.
    out.constant.push_back(0);
    out.lane_of.resize(static_cast<std::size_t>(columns));
    for (int c = 0; c < out.lanes.chunks(); ++c) {
        int rows = out.lanes.chunk[3U * static_cast<std::size_t>(c)];
        for (int l = 0; l < out.lanes.chunk[3U * static_cast<std::size_t>(c) + 1U]; ++l) {
            const int a = out.lanes.group[static_cast<std::size_t>(L * c + l)];
            out.lane_of[static_cast<std::size_t>(a)] = L * c + l;
            rows = lone == nullptr ? 0 : std::min(rows, static_cast<int>(std::count_if(
                group_parent + group_ptr[a], group_parent + group_ptr[a + 1], [&](int j) { return lone[j] != 0; })));
        }
        out.constant.push_back(out.constant.back() + rows);
    }
    out.constant_phi.resize(static_cast<std::size_t>(out.constant.back()) * L);
    out.zero_limit.assign(static_cast<std::size_t>(columns), Q(0));
    const auto members = static_cast<std::size_t>(group_ptr[columns]);
    GroupClassOrder order;
    std::vector<int> member(2 * members);
    bool differ = false;
    for (int a = 0; a < columns; ++a)
        differ |= order.write(group_parent + group_ptr[a], group_ptr[a + 1] - group_ptr[a], excl_phi, lone,
                              member.data() + group_ptr[a], member.data() + members + group_ptr[a]);
    // The member blocks of one order: the parents and their exclusions.
    const auto fill = [&](const int* from, std::vector<int>& parent, std::vector<std::int32_t>& exclusion) {
        parent.resize(out.lanes.parent.size());
        exclusion.resize(out.lanes.parent.size());
        for (int c = 0; c < out.lanes.chunks(); ++c) {
            const int degree = out.lanes.chunk[3U * static_cast<std::size_t>(c)];
            const auto offset = static_cast<std::size_t>(out.lanes.chunk[3U * static_cast<std::size_t>(c) + 2U]);
            for (int l = 0; l < L; ++l) {
                const int* const group = from + group_ptr[out.lanes.group[static_cast<std::size_t>(L * c + l)]];
                for (int k = 0; k < degree; ++k) {
                    parent[offset + static_cast<std::size_t>(k * L + l)] = group[k];
                    exclusion[offset + static_cast<std::size_t>(k * L + l)] = excl_phi[group[k]];
                }
            }
        }
    };
    fill(member.data(), out.lanes.parent, out.excl_phi);
    if (differ) {
        std::vector<int> parent;
        std::vector<std::int32_t> exclusion;
        fill(member.data() + members, parent, exclusion);
        if (publication_inverses(out.lanes.chunk, exclusion) < publication_inverses(out.lanes.chunk, out.excl_phi))
            out.lanes.parent.swap(parent);
    }
    set_code_group_lanes(parents, lambda, excl_phi, negative, table, out);
    return out;
}

// The class form of one sector's cycle-0 publication (the width-1 integer
// tables of the gather objects, on the deferred route). A member's cycle-0
// message is a function of its group's evidence and of its own exclusion and
// two flags, so the members of a group that share those (a class) share the
// message, and a singleton group's member receives the evidence. The class
// pass writes one message per class slot into a
// contiguous row. The groups of two or more
// members run with groups in the lanes, as the all-groups layout does:
// sorted by falling class count and cut into chunks of kGroupBucketLanes,
// a chunk holds `rows` class rows (its largest class count) of one slot a
// lane, k-major from its first slot, so the evidence and its Phi are read
// once a chunk and each class row takes one table inverse; a lane with fewer
// classes, and a padding lane (which repeats the chunk's first group), leave
// slots no reader names. Those `inverses` slots come first, then one slot a
// singleton group (padded to the lanes); the slot after the last (`slots`)
// reads zero. Readers: the other sector's aggregate
// through `pull` (per member slot of its all-groups layout, the class slot of
// that member's parent, or the zero slot for a parent with no group here),
// the other sector's member-order thresholds and the price stash through
// the per-parent lists below, and the expansion into parent order (`parent`,
// `slot`: this sector's members, each parent with its class slot), which
// writes the row the full publication writes.
template <typename Q>
struct CodeClassLanes {
    int slots = 0, inverses = 0;
    std::vector<int> chunk;                   // [chunks][2]: class rows, first slot
    std::vector<int> group;                   // [chunks][lanes]: the chunk's groups
    std::vector<std::int32_t> excl_phi;       // [inverses]
    std::vector<std::uint16_t> parity, zero;  // [inverses / lanes]: the classes' flags as lane bits
    std::vector<int> members;                 // [inverses / lanes]: the members a class row publishes for
    std::vector<int> single;                  // [slots - inverses]: the singleton groups (a padding slot repeats one)
    int chunks() const noexcept { return static_cast<int>(chunk.size() / 2U); }
    int member_count = 0;
    std::vector<int> parent, slot;            // [member_count, padded to lanes]
    std::vector<int> pull;                    // [the other sector's layout member slots]
    // This sector's members whose parent has no group in the other sector, by class slot: the parents whose belief
    // the other sector's member-order thresholds do not cover. Each row of lanes of class slots that holds one
    // keeps its first slot, the least prior of every lane (the largest value where a lane holds none, which no
    // message brings below zero) and the lanes' ranges of parents.
    std::vector<int> outside_row;             // [rows]
    std::vector<std::int32_t> outside_least;  // [rows][lanes]
    std::vector<int> outside_ptr{0};          // [rows * lanes + 1]
    std::vector<int> outside_parent;
    // [parents]: each parent's class slot, the zero slot for a parent with no group in this sector (a reader of
    // the publication by parent).
    std::vector<int> parent_slot;
};

// The classes of `columns` groups (group_ptr / group_parent) over `parents`
// parents' lambda_q with one sector's cycle-0 exclusions, and the pull index
// of the other sector's lanes `consumer`, written into `out`, which keeps its
// memory.
template <typename Q>
void set_code_class_lanes(int columns, const int* group_ptr, const int* group_parent, int parents,
                          const Q* lambda, const std::int32_t* excl_phi, const std::uint8_t* negative,
                          const GroupLanes<Q>& consumer, CodeClassLanes<Q>& out) {
    constexpr int L = kGroupBucketLanes;
    const int members = group_ptr[columns];
    const auto size = [](auto count) { return static_cast<std::size_t>(count); };
    // each group's classes in order of first appearance, from place group_ptr[a] on: (exclusion, flags, members), and
    // each member's class
    std::vector<int> class_of(size(members)), class_members(size(members)), classes(size(columns));
    std::vector<std::int32_t> class_excl(size(members));
    std::vector<std::uint8_t> class_flags(size(members));
    int most = 0, single = 0;
    for (int a = 0; a < columns; ++a) {
        const int first = group_ptr[a];
        int end = first;
        for (int k = first; k < group_ptr[a + 1]; ++k) {
            const int j = group_parent[k];
            const std::int32_t excl = excl_phi[j];
            const std::uint8_t flag = negative[j] & 3U;
            int at = end;  // one behind the class of the member, from the last class back
            while (at > first && (class_excl[size(at - 1)] != excl || class_flags[size(at - 1)] != flag)) --at;
            if (at == first) {
                class_excl[size(end)] = excl;
                class_flags[size(end)] = flag;
                class_members[size(end)] = 0;
                at = ++end;
            }
            class_of[size(k)] = at - 1 - first;
            ++class_members[size(at - 1)];
        }
        classes[size(a)] = end - first;
        most = std::max(most, end - first);
        single += group_ptr[a + 1] - first == 1;
    }
    // the groups of two or more members by falling class count (ties by index), sixteen a chunk
    std::vector<int> begin(size(most) + 2U, 0);
    for (int a = 0; a < columns; ++a)
        if (group_ptr[a + 1] - group_ptr[a] >= 2) ++begin[size(most - classes[size(a)]) + 1U];
    for (std::size_t c = 1; c < begin.size(); ++c) begin[c] += begin[c - 1U];
    std::vector<int> order(size(begin.back()));
    for (int a = 0; a < columns; ++a)
        if (group_ptr[a + 1] - group_ptr[a] >= 2) order[size(begin[size(most - classes[size(a)])]++)] = a;
    const int many = static_cast<int>(order.size()), chunks = (many + L - 1) / L;
    out.chunk.resize(2U * size(chunks));
    out.group.resize(size(L * chunks));
    out.inverses = 0;
    for (int c = 0; c < chunks; ++c) {
        const int rows = classes[size(order[size(L * c)])];
        out.chunk[2U * size(c)] = rows;
        out.chunk[2U * size(c) + 1U] = out.inverses;
        out.inverses += L * rows;
    }
    out.excl_phi.assign(size(out.inverses), 0);
    for (auto* flags : {&out.parity, &out.zero}) flags->assign(size(out.inverses / L), 0);
    out.members.assign(size(out.inverses / L), 0);
    std::vector<int>& slot_of = out.parent_slot;  // [parents]: -1 for a parent without a group here, below the zero slot
    slot_of.assign(size(parents), -1);
    for (int i = 0; i < L * chunks; ++i) {
        const int a = order[size(i < many ? i : i / L * L)], first = out.chunk[2U * size(i / L) + 1U] + i % L;
        out.group[size(i)] = a;
        if (i >= many) continue;
        for (int k = 0; k < classes[size(a)]; ++k) {
            const std::size_t at = size(group_ptr[a] + k), row = size(first / L + k);
            out.excl_phi[size(first + L * k)] = class_excl[at];
            out.parity[row] = static_cast<std::uint16_t>(out.parity[row] | (class_flags[at] & 1U) << i % L);
            out.zero[row] = static_cast<std::uint16_t>(out.zero[row] | (class_flags[at] >> 1 & 1U) << i % L);
            out.members[row] += class_members[at];
        }
        for (int k = group_ptr[a]; k < group_ptr[a + 1]; ++k) slot_of[size(group_parent[k])] = first + L * class_of[size(k)];
    }
    out.single.clear();
    for (int a = 0; a < columns && single != 0; ++a) {
        if (group_ptr[a + 1] - group_ptr[a] != 1) continue;
        slot_of[size(group_parent[group_ptr[a]])] = out.inverses + static_cast<int>(out.single.size());
        out.single.push_back(a);
    }
    while (out.single.size() % size(L) != 0U) out.single.push_back(out.single.back());
    out.slots = out.inverses + static_cast<int>(out.single.size());
    for (int& slot : slot_of) slot = slot < 0 ? out.slots : slot;
    out.member_count = members;
    out.parent.resize(size((members + L - 1) / L * L));
    out.slot.resize(out.parent.size());
    for (std::size_t k = 0; k < out.parent.size(); ++k) {
        out.parent[k] = group_parent[std::min(static_cast<int>(k), members - 1)];
        out.slot[k] = slot_of[size(out.parent[k])];
    }
    std::vector<std::uint8_t> consumed(size(parents), 0U);
    out.pull.resize(consumer.parent.size());
    for (std::size_t o = 0; o < consumer.parent.size(); ++o) {
        out.pull[o] = slot_of[size(consumer.parent[o])];
        consumed[size(consumer.parent[o])] = 1U;
    }
    // the parents that the other sector does not consume, by slot
    std::vector<int> behind(size(out.slots) + 1U, 0);
    int outside = 0;
    for (int k = 0; k < members; ++k)
        if (!consumed[size(group_parent[k])]) ++behind[size(slot_of[size(group_parent[k])]) + 1U], ++outside;
    for (std::size_t c = 1; c < behind.size(); ++c) behind[c] += behind[c - 1U];
    out.outside_row.clear();
    out.outside_least.clear();
    out.outside_ptr.assign(1, 0);
    for (int first = 0; first < out.slots; first += L) {
        if (behind[size(first)] == behind[size(first + L)]) continue;
        out.outside_row.push_back(first);
        for (int l = 0; l < L; ++l) out.outside_ptr.push_back(behind[size(first + l + 1)]);
        out.outside_least.insert(out.outside_least.end(), size(L), std::numeric_limits<std::int32_t>::max() / 2);
    }
    out.outside_parent.resize(size(outside));
    for (int k = 0; k < members; ++k)
        if (const int j = group_parent[k]; !consumed[size(j)]) out.outside_parent[size(behind[size(slot_of[size(j)])]++)] = j;
    for (std::size_t l = 0; l < out.outside_least.size(); ++l)
        for (int i = out.outside_ptr[l]; i < out.outside_ptr[l + 1U]; ++i)
            out.outside_least[l] = std::min<std::int32_t>(out.outside_least[l], lambda[out.outside_parent[size(i)]]);
}
template <typename Q>
CodeClassLanes<Q> prepare_code_class_lanes(int columns, const int* group_ptr, const int* group_parent, int parents,
                                           const Q* lambda, const std::int32_t* excl_phi, const std::uint8_t* negative,
                                           const GroupLanes<Q>& consumer) {
    CodeClassLanes<Q> out;
    set_code_class_lanes(columns, group_ptr, group_parent, parents, lambda, excl_phi, negative, consumer, out);
    return out;
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SECTOR_CODE_LANES_HPP
