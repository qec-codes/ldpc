// shared/sector_initial_priors.hpp
//
// What each sector knows before any message: the initial prior of every group
// and the messages of the first cycle, by the MinSum rule and by the exact
// rule. The CPU decoder computes them at construction, and the CUDA decoder
// uploads them. For the CPU float lanes the exact rule also sorts its
// first-cycle coefficients into classes, by group and over the lanes of
// sector_group_lanes.hpp.
//
// The caller supplies checked group pointers and sets auxiliary columns to
// neutral; only original groups are touched here.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_INITIAL_PRIORS_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_INITIAL_PRIORS_HPP
#include "sector_group_lanes.hpp"
#include "sector_numerics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {
// Both rules' walks give the marginals `alpha` alone where `exclusion_negative` is null.
template <typename T>
inline void prepare_minsum_initial_priors(int columns, const int* group_ptr,
    const int* group_parent, const double* lambda, T cap, T* alpha,
    T* exclusion_magnitude, std::uint8_t* exclusion_negative) noexcept {
    for (int group = 0; group < columns; ++group) {
        const int begin = group_ptr[group], end = group_ptr[group + 1];
        T min1 = std::numeric_limits<T>::max(), min2 = std::numeric_limits<T>::max();
        std::uint8_t parity = 0;
        for (int k = begin; k < end; ++k) {
            const T value = static_cast<T>(lambda[group_parent[k]]);
            const T magnitude = std::fabs(value);
            min2 = std::min(std::max(magnitude, min1), min2);
            min1 = std::min(magnitude, min1);
            parity ^= (value <= T(0)) ? 1U : 0U;
        }
        const T magnitude = std::min(min1, cap);
        alpha[group] = parity ? -magnitude : magnitude;
        if (exclusion_negative == nullptr) continue;
        for (int k = begin; k < end; ++k) {
            const int parent = group_parent[k];
            const T value = static_cast<T>(lambda[parent]);
            const T magnitude_without = end - begin == 1 ? std::numeric_limits<T>::infinity()
                : (std::fabs(value) == min1 ? min2 : min1);
            exclusion_magnitude[parent] = magnitude_without;
            exclusion_negative[parent] = static_cast<std::uint8_t>(parity ^ ((value <= T(0)) ? 1U : 0U));
        }
    }
}
// Which form of the exact rule's cavity a caller wants published. The phi
// transform is what both backends' lane kernels consume; the uncapped double
// LLR is the wide-cap route, which must not round through T.
enum class ExactExclusion : std::uint8_t { Phi, WideLlr };

// Construction-time exact (soft-XOR) projection-factor marginals and cavities.
// Every exclusion is formed from disjoint prefix and suffix sums, never a
// subtraction from a total, so a zero's cavity stays finite, and the walk is
// in the order both backends use: forward for the prefixes and the marginal,
// then backward for the cavities, folding lambda into the suffix on the way.
// Exactly one of `exclusion` (T) and `wide_exclusion` (double) is read, chosen
// by `form`. `scratch` is caller-owned so one walk allocates once per path.
template <typename T>
inline void prepare_exact_initial_priors(int columns, const int* group_ptr,
    const int* group_parent, const double* lambda, T cap, ExactExclusion form,
    T* alpha, T* exclusion, double* wide_exclusion,
    std::uint8_t* exclusion_negative, std::vector<double>& scratch) {
    const double infinity = std::numeric_limits<double>::infinity();
    for (int group = 0; group < columns; ++group) {
        const int begin = group_ptr[group], end = group_ptr[group + 1];
        scratch.assign(static_cast<std::size_t>(end - begin) + 1U, infinity);
        for (int k = begin; k < end; ++k)
            scratch[static_cast<std::size_t>(k - begin) + 1U] = soft_xor(
                scratch[static_cast<std::size_t>(k - begin)],
                lambda[group_parent[k]]);
        alpha[group] = static_cast<T>(std::clamp(
            scratch[static_cast<std::size_t>(end - begin)],
            -static_cast<double>(cap), static_cast<double>(cap)));
        if (exclusion_negative == nullptr) continue;
        double suffix = infinity;
        for (int k = end; k-- > begin;) {
            const int parent = group_parent[k];
            const double excluded =
                soft_xor(scratch[static_cast<std::size_t>(k - begin)], suffix);
            if (form == ExactExclusion::WideLlr)
                wide_exclusion[parent] = excluded;
            else
                exclusion[parent] = std::isinf(excluded) ? T(0)
                    : static_cast<T>(phi_of<double>(std::fabs(excluded)));
            exclusion_negative[parent] = excluded < 0.0 ? 1U : 0U;
            suffix = soft_xor(lambda[parent], suffix);
        }
    }
}

// Construction-time coefficient classes of the exact rule's cycle-0
// publication (the phi form). Within one group, the members whose prepared
// exclusion phi has the same bit pattern form a class: the publication
// evaluates their outer phi(phi(|E|) + coefficient) once, since one expression
// on equal operands gives equal bits, and each member keeps its own sign, zero
// handling and destination. Compared bit for bit: merely close
// coefficients stay in separate classes. A group is classed only when its
// duplicates are at least a quarter of its members (classes <= 3/4 of
// members): a class costs its outer phi plus a boundary test while every
// member costs its sign, blend and store in either body, so classes pay while
// enough outer phis are saved. Every other group
// keeps the per-member body at the price of one compare.
// Layout: every array but `count` is indexed by the positions of the groups'
// own member ranges [group_ptr[a], group_ptr[a + 1]), so one group's classes
// occupy only its own range and can be rebuilt in place
// (classify_exclusion_group) when its members' coefficients change. A classed
// group's `member` range lists its parents class by class (classes in order
// of their first member's position in the group, members in group order);
// its first count[a] positions hold each class's end in `member` and its
// coefficient. Built and read on the CPU.
template <typename T>
struct ExclusionClasses {
    std::vector<int> count;   // [columns] each group's class count; 0: the per-member body
    std::vector<int> member;  // [incidences] a classed group's parents, class by class
    std::vector<int> end;     // [incidences] class c of group a: end[group_ptr[a] + c], an end in `member`
    std::vector<T> phi;       // [incidences] class c of group a: phi[group_ptr[a] + c], its coefficient
};

// (Re)classify group `group` (members [begin, end)) in place, from its
// members' current excl_phi. `out` is sized by prepare_exclusion_classes.
template <typename T>
inline void classify_exclusion_group(int group, int begin, int end, const int* group_parent,
                                     const T* excl_phi, ExclusionClasses<T>& out) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    static_assert(sizeof(Bits) == sizeof(T));
    out.count[static_cast<std::size_t>(group)] = 0;
    if (end - begin < 2) return;
    std::vector<std::pair<Bits, int>> keyed;  // (bits, position in the group)
    keyed.reserve(static_cast<std::size_t>(end - begin));
    for (int k = begin; k < end; ++k) {
        Bits bits;
        std::memcpy(&bits, &excl_phi[group_parent[k]], sizeof(bits));
        keyed.emplace_back(bits, k - begin);
    }
    std::sort(keyed.begin(), keyed.end());  // equal bits adjacent, each run in group order
    std::vector<std::array<int, 3>> runs;   // (first position, start, stop in keyed)
    for (std::size_t i = 0; i < keyed.size(); ++i) {
        if (i == 0 || keyed[i].first != keyed[i - 1].first)
            runs.push_back({keyed[i].second, static_cast<int>(i), static_cast<int>(i)});
        ++runs.back()[2];
    }
    if (4 * (keyed.size() - runs.size()) < keyed.size()) return;
    std::sort(runs.begin(), runs.end());  // by first position
    std::size_t next = static_cast<std::size_t>(begin), slot = static_cast<std::size_t>(begin);
    for (const auto& [first, start, stop] : runs) {
        for (int i = start; i < stop; ++i)
            out.member[next++] = group_parent[begin + keyed[static_cast<std::size_t>(i)].second];
        out.end[slot] = static_cast<int>(next);
        out.phi[slot++] = excl_phi[group_parent[begin + first]];
    }
    out.count[static_cast<std::size_t>(group)] = static_cast<int>(runs.size());
}

template <typename T>
inline void prepare_exclusion_classes(int columns, const int* group_ptr, const int* group_parent,
                                      const T* excl_phi, ExclusionClasses<T>& out) {
    const std::size_t incidences = static_cast<std::size_t>(group_ptr[columns]);
    out.count.assign(static_cast<std::size_t>(columns), 0);
    out.member.assign(incidences, 0);
    out.end.assign(incidences, 0);
    out.phi.assign(incidences, T(0));
    for (int group = 0; group < columns; ++group)
        classify_exclusion_group(group, group_ptr[group], group_ptr[group + 1], group_parent, excl_phi, out);
}

// The exact rule's all-groups lanes: the sector's rule-neutral lane layout
// (shared/sector_group_lanes.hpp: chunks of 16 groups of one degree, member k
// of every lane k-major at the chunk's member offset, a padding lane
// repeating the chunk's first group) with the cycle-0 classes over it, for
// the width-1 all-groups route (simd/sector_kernels.inc). Per chunk: the
// largest class count of its live lanes and the offset of its class block,
// which holds class c of every lane c-major (offset + c * 16 + lane) as that
// class's exclusion phi (the group's ExclusionClasses, or one class per
// member when it is not classed) a lane with fewer classes repeating its
// last. Per member, in the layout's member order, the slot (c * 16 + lane) of
// its class; per member row the exclusion signs as lane bits.
template <typename T>
struct ExactGroupLanes {
    GroupLanes<T> lanes;
    std::vector<int> chunk;               // [chunks][2]: classes, class offset
    std::vector<int> slot;                // member blocks
    std::vector<std::uint16_t> negative;  // [member rows]
    std::vector<T> phi;                   // class blocks
    std::size_t bytes() const noexcept {
        return lanes.bytes() + (chunk.capacity() + slot.capacity()) * sizeof(int) +
               negative.capacity() * sizeof(std::uint16_t) + phi.capacity() * sizeof(T);
    }
};

template <typename T>
inline ExactGroupLanes<T> prepare_exact_group_lanes(int columns, const int* group_ptr, const int* group_parent,
                                                    const double* lambda, const T* excl_phi,
                                                    const std::uint8_t* excl_neg, const ExclusionClasses<T>& classes) {
    constexpr int L = kGroupBucketLanes;
    ExactGroupLanes<T> out;
    out.lanes = prepare_group_lanes<T>(columns, group_ptr, group_parent, lambda);
    out.negative = out.lanes.member_row_bits(excl_neg);
    out.slot.assign(out.lanes.parent.size(), 0);
    std::vector<int> count(L), cls;                  // per lane: classes, class of member k (lane-major)
    std::vector<T> coefficient;                      // per lane: class c's phi (lane-major, d per lane)
    std::vector<std::pair<int, int>> position;       // (parent, member position) of one group
    for (int c = 0; c < out.lanes.chunks(); ++c) {
        const int d = out.lanes.chunk[3U * static_cast<std::size_t>(c)];
        const int live = out.lanes.chunk[3U * static_cast<std::size_t>(c) + 1U];
        const int offset = out.lanes.chunk[3U * static_cast<std::size_t>(c) + 2U];
        cls.assign(static_cast<std::size_t>(L * d), 0);
        coefficient.assign(static_cast<std::size_t>(L * d), T(0));
        int classes_max = 1;
        for (int l = 0; l < L; ++l) {
            const int a = out.lanes.group[static_cast<std::size_t>(L * c + l)], begin = group_ptr[a];
            int* to = cls.data() + static_cast<std::size_t>(l * d);
            T* phi = coefficient.data() + static_cast<std::size_t>(l * d);
            const int u = classes.count.empty() ? 0 : classes.count[static_cast<std::size_t>(a)];
            if (u == 0) {
                for (int k = 0; k < d; ++k) { to[k] = k; phi[k] = excl_phi[group_parent[begin + k]]; }
                count[static_cast<std::size_t>(l)] = d;
            } else {
                position.clear();
                for (int k = 0; k < d; ++k) position.emplace_back(group_parent[begin + k], k);
                std::sort(position.begin(), position.end());
                int m = begin;
                for (int k = 0; k < u; ++k) {
                    phi[k] = classes.phi[static_cast<std::size_t>(begin + k)];
                    for (; m < classes.end[static_cast<std::size_t>(begin + k)]; ++m)
                        to[std::lower_bound(position.begin(), position.end(),
                                            std::make_pair(classes.member[static_cast<std::size_t>(m)], 0))->second] = k;
                }
                count[static_cast<std::size_t>(l)] = u;
            }
            if (l < live) classes_max = std::max(classes_max, count[static_cast<std::size_t>(l)]);
        }
        out.chunk.insert(out.chunk.end(), {classes_max, static_cast<int>(out.phi.size())});
        for (int k = 0; k < classes_max; ++k)
            for (int l = 0; l < L; ++l)
                out.phi.push_back(coefficient[static_cast<std::size_t>(l * d + std::min(k, count[static_cast<std::size_t>(l)] - 1))]);
        for (int k = 0; k < d; ++k)
            for (int l = 0; l < L; ++l)
                out.slot[static_cast<std::size_t>(offset + k * L + l)] = cls[static_cast<std::size_t>(l * d + k)] * L + l;
    }
    return out;
}
} // namespace ldpc::sector_detail
#endif
