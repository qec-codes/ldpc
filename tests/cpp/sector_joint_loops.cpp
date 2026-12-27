// The loops of the joint repair (JointLoops) on small random models, with faults that flip the same, class words and
// faults without a check.
//
// Reference: a plain program that tries every set of two or three faults of a correction against every fault and every
// two faults outside it. The search must give its lists and savings, on the baseline and with AVX2, for one correction
// after another of a shot, also where the numbers of the checks run out at every loop, where the list of the loops
// holds two and where the shot has more faults than there are slots.
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/shared/sector_joint_loops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace ldpc;
using namespace ldpc_test;
using sector_detail::JointLoops;
using sector_detail::JointLoopScratch;
using List = std::vector<int>;

struct Small {
    int checks = 0;
    std::vector<Fault> faults;
    std::vector<std::uint64_t> word;
    SectorModel model() const {
        return SectorModel(make_input(faults, std::vector<std::uint8_t>(static_cast<std::size_t>(checks), 0U), 1), {});
    }
};

struct Answer {
    std::int64_t saved = 0;
    List faults;
    bool operator==(const Answer&) const = default;
};

class Plain {
public:
    // `any`: the fault this test plants, a loop that is not the one that saves most.
    Plain(const Small& small, const SectorModel& model, bool any = false) : any_(any) {
        for (std::size_t f = 0; f < small.faults.size(); ++f) {
            flips_.push_back({small.faults[f].dets, small.word[f]});
            price_.push_back(static_cast<std::int64_t>(std::floor(std::min(model.llr()[f], 1048576.0) * 1048576.0 + 0.5)));
        }
        const std::size_t many = flips_.size();
        for (std::size_t f = 0; f < many; ++f) {
            std::size_t best = f;
            std::vector<bool> near(many);
            for (std::size_t g = 0; g < many; ++g) {
                if (flips_[g] == flips_[f] && std::pair(price_[g], g) < std::pair(price_[best], best)) best = g;
                for (std::size_t h = 0; h < many; ++h) near[g] = near[g] || (meet(h, f) && meet(h, g));
            }
            cheapest_.push_back(static_cast<int>(best));
            near_.push_back(near);
        }
    }

    Answer loops(List faults) const {
        Answer out;
        const auto in = [&](int f) { return std::find(faults.begin(), faults.end(), f) != faults.end(); };
        for (int& f : faults)
            if (const int g = at(cheapest_, f); !at(flips_, f).first.empty() && !in(g)) out.saved += at(price_, f) - at(price_, g), f = g;
        for (;;) {
            std::sort(faults.begin(), faults.end());
            List free;
            for (int f = 0; f < static_cast<int>(flips_.size()); ++f)
                if (!in(f) && at(cheapest_, f) == f && !at(flips_, f).first.empty()) free.push_back(f);
            // the negated saving, the entering faults, the leaving ones
            using Loop = std::tuple<std::int64_t, List, List>;
            Loop best{0, {}, {}};
            const auto leave = [&](const List& set) {
                Flips open;
                std::int64_t price = 0;
                for (const int f : set) open = sum(open, at(flips_, f)), price += at(price_, f);
                if (open.first.empty()) return;
                const auto take = [&](const List& enter, std::int64_t cost) {
                    if (cost >= price) return;
                    const Loop loop{cost - price, enter, set};
                    if (std::get<0>(best) == 0 || (!any_ && loop < best)) best = loop;
                };
                for (auto f = free.begin(); f != free.end(); ++f) {
                    const Flips rest = sum(open, at(flips_, *f));
                    if (rest == Flips{}) take({*f}, at(price_, *f));
                    for (auto g = std::next(f); g != free.end(); ++g)
                        if (rest == at(flips_, *g)) take({*f, *g}, at(price_, *f) + at(price_, *g));
                }
            };
            const auto near = [&](int f, int g) { return static_cast<int>(at(near_, f)[static_cast<std::size_t>(g)]); };
            for (auto a = faults.begin(); a != faults.end(); ++a)
                for (auto b = std::next(a); b != faults.end(); ++b) {
                    if (near(*a, *b)) leave({*a, *b});
                    for (auto c = std::next(b); c != faults.end(); ++c)
                        if (near(*a, *b) + near(*a, *c) + near(*b, *c) >= 2) leave({*a, *b, *c});
                }
            if (std::get<0>(best) == 0) break;
            out.saved -= std::get<0>(best);
            std::erase_if(faults, [&](int f) { return std::binary_search(std::get<2>(best).begin(), std::get<2>(best).end(), f); });
            faults.insert(faults.end(), std::get<1>(best).begin(), std::get<1>(best).end());
        }
        out.faults = faults;
        return out;
    }

private:
    using Flips = std::pair<List, std::uint64_t>;
    static Flips sum(const Flips& a, const Flips& b) {
        Flips out{{}, a.second ^ b.second};
        std::set_symmetric_difference(a.first.begin(), a.first.end(), b.first.begin(), b.first.end(), std::back_inserter(out.first));
        return out;
    }
    bool meet(std::size_t f, std::size_t g) const {
        return std::any_of(flips_[f].first.begin(), flips_[f].first.end(),
                           [&](int c) { return std::binary_search(flips_[g].first.begin(), flips_[g].first.end(), c); });
    }

    bool any_;
    std::vector<Flips> flips_;
    std::vector<std::int64_t> price_;
    List cheapest_;
    std::vector<std::vector<bool>> near_;
};

Answer improved(const JointLoops& loops, const SectorModel& model, JointLoopScratch& scratch, List faults, bool same_shot = false) {
    int count = static_cast<int>(faults.size());
    Answer out;
    out.saved = loops.improve(model, scratch, faults.data(), count, same_shot);
    faults.resize(static_cast<std::size_t>(count));
    out.faults = faults;
    return out;
}

Small random_small(std::mt19937_64& rng) {
    const auto below = [&](int n) { return static_cast<int>(rng() % static_cast<std::uint64_t>(n)); };
    constexpr int kChecks[] = {4, 9, 20, 70, 300};
    Small out;
    out.checks = kChecks[below(5)];
    const int faults = 4 + below(26), wide = 1 + below(5), span = 1 + below(std::min(out.checks, 12)), home = below(out.checks);
    const bool one_price = below(3) == 0;
    for (int f = 0; f < faults; ++f) {
        std::set<int> checks;
        std::uint64_t word = below(3) ? 0U : static_cast<std::uint64_t>(below(4)) << 40;
        if (f && below(8) == 0) {
            // flips what an earlier one flips, or that with another class word
            const auto twin = static_cast<std::size_t>(below(f));
            checks.insert(out.faults[twin].dets.begin(), out.faults[twin].dets.end());
            if (below(3)) word = out.word[twin];
        } else {
            const int base = below(3) ? home : below(out.checks);
            for (int k = below(12) ? 1 + below(wide) : 0; k > 0; --k) checks.insert((base + below(span)) % out.checks);
        }
        const double p = one_price ? 0.01 : below(2) ? 0.01 * (1 + below(3)) : 0.001 * (1 + below(700));
        out.faults.push_back({p, {checks.begin(), checks.end()}, {}});
        out.word.push_back(word);
    }
    ++out.checks;  // one that no fault sets
    return out;
}

void check_random_models() {
    constexpr runtime::CpuSimdBackend kCaps[] = {runtime::CpuSimdBackend::Scalar, runtime::CpuSimdBackend::Avx2};
    std::mt19937_64 rng(20);
    int saving = 0, planted = 0;
    for (int trial = 0; trial < 300; ++trial) {
        Small small = random_small(rng);
        // All three faults leave: 2 and 4 are both set by the fault that does not set 0, and no fault sets the two.
        if (trial == 0)
            small = {6,
                     {{0.01, {0, 1}, {}}, {0.01, {2, 3}, {}}, {0.01, {4}, {}}, {0.1, {0, 2}, {}}, {0.1, {0, 4}, {}}, {0.1, {3, 4}, {}}},
                     {0, 0, 0, 0, 0, 0}};
        const SectorModel first = small.model();
        // The tables of one model serve another with its matrix and other prices.
        std::vector<double> p;
        std::set<int> met;
        for (const Fault& f : small.faults) met.insert(f.dets.begin(), f.dets.end());
        for (const Fault& f : small.faults) p.push_back(trial % 3 ? f.p : 0.001 * (1 + static_cast<double>(rng() % 300U)));
        const SectorModel model(first, p);
        const Plain plain(small, model), wrong(small, model, true);
        std::vector<List> corrections(4);
        for (List& c : corrections)
            for (int f = 0; f < static_cast<int>(small.faults.size()); ++f)
                if (rng() % 5U < 2U || trial == 0) c.push_back(f);
        if (trial == 0) corrections = {{0, 1, 2}};
        std::vector<Answer> expected;
        for (const List& c : corrections) {
            expected.push_back(plain.loops(c));
            saving += expected.back().saved > 0;
            planted += wrong.loops(c) != expected.back();
        }
        for (const auto cap : kCaps) {
            const JointLoops loops(first, small.word, cap);
            JointLoopScratch wide, narrow;
            loops.prepare(wide);
            loops.prepare(narrow);
            narrow.loops.resize(2);
            narrow.check.resize(met.size());
            improved(loops, first, wide, corrections[0]);  // a shot before, at other prices
            for (std::size_t c = 0; c < corrections.size(); ++c) {
                const std::string what = "model " + std::to_string(trial) + ", correction " + std::to_string(c) + ", cap " +
                                         std::to_string(static_cast<int>(cap));
                expect(improved(loops, model, wide, corrections[c], c > 0) == expected[c], what);
                expect(improved(loops, model, narrow, corrections[c], c > 0) == expected[c], what + ", little room");
            }
        }
    }
    expect(saving > 300, "corrections with a loop that saves");
    expect(planted > 20, "the planted fault shows");
}

// Faults {0, i} that pairs {i, i + 1} make cheaper, two at a time.
void check_limits() {
    constexpr int kFaults = 140;
    Small small;
    small.checks = kFaults + 1;
    for (int i = 0; i < kFaults; ++i) small.faults.push_back({0.001, {0, i + 1}, {}});
    for (int i = 0; i < kFaults; i += 2) small.faults.push_back({0.01, {i + 1, i + 2}, {}});
    small.word.assign(small.faults.size(), 0U);
    const SectorModel model = small.model();
    const JointLoops loops(model, small.word);
    JointLoopScratch wide, narrow;
    loops.prepare(wide);
    loops.prepare(narrow);
    narrow.loops.resize(2);
    const auto after = [&](int count, JointLoopScratch& scratch) {
        List given(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) at(given, i) = i;
        return improved(loops, model, scratch, given).faults.size();
    };
    expect_equal(after(40, wide), 20U, "forty faults in twenty loops");
    expect_equal(after(100, wide), 100U, "161,700 sets of three end the loops before the first");
    expect_equal(after(129, wide), 129U, "more than 128 faults come back as they are");
    // The sets that a full list makes the search see again do not count.
    int cut = 0;
    for (int count = 50; count <= 74; count += 4) {
        const std::size_t left = after(count, wide);
        cut += 2U * left > static_cast<std::size_t>(count);
        expect_equal(after(count, narrow), left, "a list of two loops, " + std::to_string(count) + " faults");
    }
    expect(cut > 0, "the limit ends the loops on the way");
}

// One shot with more faults than slots: faults {0, i} and others that make three of them cheaper. Its first correction
// fills the slots, the second one holds two of its faults and a new one, and about sixty faults are in each of the
// others. Every correction gets the answer that it gets alone.
void check_long_shot() {
    constexpr int kFaults = 140;
    Small small;
    small.checks = kFaults + 1;
    for (int i = 1; i <= kFaults; ++i) small.faults.push_back({0.001 * (1 + i % 3), {0, i}, {}});
    for (int i = 1; i <= kFaults - 42; ++i) small.faults.push_back({0.01, {0, i, i + 1 + i % 5, i + 30 + i % 13}, {}});
    small.faults.push_back({0.01, {0, 1, 2, kFaults}, {}});
    small.word.assign(small.faults.size(), 0U);
    const SectorModel model = small.model();
    const JointLoops loops(model, small.word);
    JointLoopScratch wide, narrow, alone;
    for (JointLoopScratch* const scratch : {&wide, &narrow, &alone}) loops.prepare(*scratch);
    narrow.loops.resize(2);
    std::mt19937_64 rng(21);
    int saving = 0;
    for (int c = 0; c < 32; ++c) {
        List given;
        for (int f = 0; f < kFaults; ++f)
            if (c == 0 ? f < 128 : c == 1 ? f < 2 || f == kFaults - 1 : rng() % 7U < 3U) given.push_back(f);
        const Answer expected = improved(loops, model, alone, given);
        const std::string what = "correction " + std::to_string(c) + " of a long shot";
        saving += expected.saved > 0;
        expect(improved(loops, model, wide, given, c > 0) == expected, what);
        expect(improved(loops, model, narrow, given, c > 0) == expected, what + ", a list of two loops");
    }
    expect(saving > 20, "corrections of a long shot with a loop that saves");
}

}  // namespace

int main() {
    check_random_models();
    check_limits();
    check_long_shot();
    return finish();
}
