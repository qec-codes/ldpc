// ensemble_member_sets.cpp: sets of up to 128 members in one or two words, and the round that a shot stops at.
//
// References: std::set for the set, and a count round by round for the cutoff. tests/ensembles/test_serial_ensemble_m128.py
// decodes with 128 members; here the entry that returns one word must refuse a set that needs two.

#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace ldpc;
using ensemble_detail::MemberMask, ensemble_detail::MemberMask128, ensemble_detail::select_cutoff_round;
using ldpc_test::expect, ldpc_test::SplitMix64, ldpc_test::refusal, ldpc_test::expect_refusal;
using Set = std::set<std::size_t>;

template <std::size_t Words>
void compare(MemberMask<Words> mask, const Set& members, const std::string& what) {
    constexpr std::size_t kCapacity = MemberMask<Words>::kCapacity;
    bool same = mask.empty() == members.empty() && mask.count() == static_cast<int>(members.size()) &&
                mask.first() == (members.empty() ? kCapacity : *members.begin());
    for (std::size_t id = 0; id < kCapacity; ++id) same = same && mask.test(id) == members.contains(id);
    for (const std::size_t id : members) same = same && mask.pop_first() == id;
    expect(same && mask.empty() && mask.pop_first() == kCapacity, what + " of " + std::to_string(kCapacity));
}

template <std::size_t Words>
void check_sets() {
    using Mask = MemberMask<Words>;
    constexpr std::size_t kCapacity = Mask::kCapacity;
    Set first;
    for (std::size_t id = 0; id <= kCapacity; ++id) {
        compare(Mask::all(id), first, "the first members");
        if (id == kCapacity) break;
        compare(Mask::single(id), {id}, "one member");
        first.insert(id);
    }
    SplitMix64 rng(Words);
    for (int trial = 0; trial < 500; ++trial) {
        Mask left = Mask::all(kCapacity), right;
        Set a = first, b, both, either, one, none;
        for (std::size_t id = 0; id < kCapacity; ++id) {
            if (rng.bounded(4) < static_cast<std::size_t>(trial % 5)) {
                left.reset(id);
                a.erase(id);
            }
            if (rng.bounded(2) == 0) {
                right.set(id);
                b.insert(id);
            }
        }
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::inserter(both, both.end()));
        std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::inserter(either, either.end()));
        std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::inserter(one, one.end()));
        std::set_difference(first.begin(), first.end(), a.begin(), a.end(), std::inserter(none, none.end()));
        compare(left, a, "a set");
        compare(left & right, both, "an intersection");
        compare(left | right, either, "a union");
        compare(left ^ right, one, "a symmetric difference");
        compare(~left, none, "a complement");
        left.clear();
        compare(left, {}, "a cleared set");
    }
    for (const std::size_t id : {kCapacity, std::numeric_limits<std::size_t>::max()}) {
        Mask mask = Mask::all(kCapacity);
        expect(!refusal([&] { mask.set(id); }).empty() && !refusal([&] { mask.reset(id); }).empty() &&
                   !refusal([&] { (void)mask.test(id); }).empty() && !refusal([&] { (void)Mask::single(id); }).empty() &&
                   mask == Mask::all(kCapacity),
               "a member beyond the capacity");
    }
    expect(!refusal([] { (void)Mask::all(kCapacity + 1); }).empty(), "more members than the capacity");
}

// The first round by which `limit` of the members below `count` had their proof, or the budget. A member that never had
// one has a round outside of 0 to the budget.
int cutoff(const Set& proven, const std::vector<int>& rounds, std::size_t count, int limit, int budget) {
    int members = 0;
    for (int round = 0; round <= budget; ++round) {
        for (const std::size_t id : proven) members += id < count && rounds[id] == round;
        if (members >= limit) return round;
    }
    return budget;
}

void check_cutoff() {
    constexpr int kBudget = 24;
    SplitMix64 rng(7);
    for (const std::size_t count : {0U, 1U, 2U, 63U, 64U, 65U, 127U, 128U}) {
        for (int trial = 0; trial < 1000; ++trial) {
            MemberMask128 mask;
            Set proven;
            std::vector<int> rounds;
            // Few members at times, so that one of the second word decides.
            const std::size_t density = trial % 3 == 0 ? 64 : 2;
            for (std::size_t id = 0; id < 128; ++id) {
                rounds.push_back(static_cast<int>(rng.bounded(kBudget + 8)) - 3);
                if (rng.bounded(density) != 0) continue;
                mask.set(id);
                proven.insert(id);
            }
            for (const int limit : {0, 1, 2, static_cast<int>(count), static_cast<int>(count) + 1}) {
                const int expected = cutoff(proven, rounds, count, limit, kBudget);
                const std::string where = std::to_string(count) + " members, limit " + std::to_string(limit);
                expect(select_cutoff_round(mask, rounds.data(), count, limit, kBudget) == expected, where);
                expect(count > 64 || select_cutoff_round(mask.low_word(), rounds.data(), count, limit, kBudget) ==
                                         expected, where + ", one word");
            }
        }
    }
    const std::vector<int> rounds(129, 1);
    expect(!refusal([&] { (void)select_cutoff_round(MemberMask128{}, rounds.data(), 129, 1, kBudget); }).empty(),
           "129 members");
}

// Members that visit the checks in order 2, 0, 1 have no proof in two rounds; those in order 0, 1, 2 have.
void check_second_word() {
    const PCM pcm(3, 7, {0, 4, 8, 12}, {0, 1, 3, 4, 0, 2, 3, 5, 1, 2, 3, 6});
    const auto axis = SerialEnsembleAxis::HorizontalChecks;
    std::vector<SerialEnsembleMember> members(128, SerialEnsembleMember{axis, {2, 0, 1}});
    members[127].order = {0, 1, 2};
    SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 2;
    SerialScheduleEnsemble<float> decoder(pcm, std::vector<float>(7, 0.1F), members, options);
    const std::vector<std::uint8_t> row = decoder.decode({0, 0, 1});
    expect(row == std::vector<std::uint8_t>{0, 0, 0, 0, 0, 0, 1} && decoder.last_selected_member() == 127, "a row");
    compare(MemberMask128(decoder.last_converged_member_mask_words()), {127}, "the proven members");
    expect_refusal([&] { (void)decoder.last_converged_member_mask(); }, "exceeds one word");
}

}  // namespace

int main() {
    check_sets<1>();
    check_sets<2>();
    check_cutoff();
    check_second_word();
    return ldpc_test::finish();
}
