// The scale of an integer score (ensemble/serial_ensemble_options.hpp). The one that a lane derives from its largest |LLR|
// alone, or from its row where that rule gives no answer, is the one that the tables of the whole row are built with, and the
// cheapest member by the bits that differ is the cheapest one by the tables, the first of equals.
#include "ldpc/decoders/ensemble/serial_ensemble_options.hpp"
#include "support/check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace ldpc;
using namespace ldpc_test;
constexpr long long kCeiling = (1LL << 62) - 1;
std::mt19937_64 rng(20260929);
Tally met;
std::set<int> scales;

double worst_of(double llr) {
    const auto costs = serial_ensemble_softplus_costs(llr);
    return std::max(costs.hard0, costs.hard1);
}
// Below the first cost that `bits` bits cannot sum in 62 bits at `scale`.
double step(int bits, int scale) { return std::ldexp(static_cast<double>(kCeiling / bits) + 0.5, -scale); }
// The |LLR| of a cost: x + log1p(exp(-x)) = cost.
double llr_of(double cost) {
    double x = cost;
    for (int i = 0; i < 80; ++i) x -= (x + std::log1p(std::exp(-x)) - cost) * (1.0 + std::exp(-x));
    return x;
}
template <typename L>
L ulps(L x, int steps) {
    for (; steps != 0; steps += steps > 0 ? -1 : 1) x = std::nextafter(x, steps > 0 ? static_cast<L>(HUGE_VAL) : L{0});
    return x;
}

// The scale of a cost is the largest one up to the cap at which that many costs sum below 2^62; the costs are -log P(bit) and
// share one term.
void costs_and_steps() {
    std::vector<double> random{0.0, 0.6931471805599453, 1.0, 31.0, 4096.0, 1e10, 1e300, 4.9e-324, 1e-310};
    for (int i = 0; i < 4000; ++i) random.push_back(std::exp2(std::uniform_real_distribution<double>(-30.0, 60.0)(rng)));
    for (const int bits : {0, 1, 2, 201, 2232, 16164, 100000, 1 << 24, 2147483647}) {
        const long long limit = kCeiling / std::max(bits, 1);
        std::vector<double> costs = random;
        for (int scale = kSerialEnsembleScoreScale; scale >= 30; --scale)
            for (int k = -5; k <= 5; ++k) costs.push_back(ulps(step(std::max(bits, 1), scale), k));
        const auto fits = [&](double cost, int scale) { return std::ldexp(cost, scale) < std::ldexp(1.0, 63) && std::llround(std::ldexp(cost, scale)) <= limit; };
        for (const double cost : costs) {
            const int scale = serial_ensemble_score_scale_for_worst(cost, bits);
            expect(scale <= kSerialEnsembleScoreScale && fits(cost, scale) && (scale == kSerialEnsembleScoreScale || !fits(cost, scale + 1)), "the scale of a cost");
        }
    }
    std::vector<double> llrs{0.0, 4.9e-324, 1e-310, 1e-20, 0.5, 30.0, 709.0, 745.0, 1e300};
    for (int i = 0; i < 20000; ++i) llrs.push_back(std::uniform_real_distribution<double>(0.0, 40.0)(rng));
    for (const double llr : llrs) {
        const auto up = serial_ensemble_softplus_costs(llr), down = serial_ensemble_softplus_costs(-llr);
        const double shared = std::log1p(std::exp(-llr));
        expect(same_bits(up.hard1, llr + shared) && same_bits(up.hard0, 0.0 + shared) && same_bits(down.hard0, up.hard1) && same_bits(down.hard1, up.hard0), "the costs of an LLR");
    }
    const double plain[]{0.5, 0.5}, infinite[]{0.5, HUGE_VAL};
    expect_refusal([&] { (void)build_serial_ensemble_score_fixed_point(plain, infinite, 2); }, "needs finite prior", "an infinite cost");
    expect_refusal([&] { (void)serial_ensemble_lane_score_scale(HUGE_VAL, 2); }, "needs finite prior", "the scale of an infinite LLR");
}

template <typename L>
void check_row(const std::vector<L>& row) {
    const int bits = static_cast<int>(row.size());
    std::vector<double> zero, one;
    double largest = 0.0;
    for (const L llr : row) {
        const auto costs = serial_ensemble_softplus_costs(static_cast<double>(llr));
        zero.push_back(costs.hard0), one.push_back(costs.hard1);
        largest = std::max(largest, std::abs(static_cast<double>(llr)));
    }
    const auto table = build_serial_ensemble_score_fixed_point(zero.data(), one.data(), bits);
    const int row_scale = serial_ensemble_row_score_scale(row.data(), bits), lane_scale = serial_ensemble_lane_score_scale(largest, bits);
    expect_equal(row_scale, table.scale, "the scale of a row");
    expect(lane_scale == table.scale || (lane_scale == -1 && largest < kSerialEnsembleLaneMonotoneFloor), "the scale of a lane");
    scales.insert(table.scale);
    met("a lane without an answer", lane_scale == -1);
    met("a scale that |LLR| alone would miss", serial_ensemble_score_scale_for_worst(largest, bits) != table.scale);

    // Four members that differ in up to eleven bits. In the third trial two of them are equal.
    for (int trial = 0; trial < 3; ++trial) {
        std::array<std::vector<std::uint8_t>, 4> members;
        for (std::size_t bit = 0; bit < row.size(); ++bit) members[0].push_back(rng() % 50 == 0);
        members[1] = members[2] = members[3] = members[0];
        std::set<std::size_t> differing;
        for (auto count = 1 + rng() % 11; count > 0; --count) differing.insert(rng() % row.size());
        for (const std::size_t bit : differing)
            for (int m = 1; m < 4; ++m) at(members, m)[bit] ^= rng() & 1U;
        if (trial == 2) members[2] = members[1];
        std::array<long long, 4> whole{}, sparse{};
        for (std::size_t m = 0; m < 4; ++m) {
            whole[m] = table.base;
            for (std::size_t bit = 0; bit < row.size(); ++bit) whole[m] += members[m][bit] ? table.delta[bit] : 0;
            for (const std::size_t bit : differing)
                if (members[m][bit]) sparse[m] += std::llround(std::ldexp(one[bit], row_scale)) - std::llround(std::ldexp(zero[bit], row_scale));
        }
        expect(std::min_element(whole.begin(), whole.end()) - whole.begin() == std::min_element(sparse.begin(), sparse.end()) - sparse.begin(), "the cheapest member");
    }
}

// Random rows, and rows with the largest |LLR| at a step of the scale, once or twice, of zeros and subnormals, and of tiny
// values.
template <typename L>
void rows(int bits, int trials) {
    std::vector<double> steps;
    for (int scale = kSerialEnsembleScoreScale; scale >= 36; --scale)
        if (const double cost = step(bits, scale); cost > 0.6931471805599453 && cost < 1e6) steps.push_back(llr_of(cost));
    std::vector<L> row(static_cast<std::size_t>(bits));
    const auto fill = [&](double most) {
        for (auto& llr : row) llr = static_cast<L>(std::uniform_real_distribution<double>(-most, most)(rng));
    };
    for (int trial = 0; trial < trials; ++trial) {
        const int kind = trial % 6;
        fill(kind == 0 ? 9.0 : kind == 5 ? std::ldexp(1.0, -20 - static_cast<int>(rng() % 40)) : 20.0);
        if (kind >= 1 && kind <= 3 && !steps.empty()) {
            const L largest = ulps(static_cast<L>(steps[rng() % steps.size()]), static_cast<int>(rng() % 9) - 4);
            for (int k = 0; k < (kind == 3 ? 2 : 1); ++k) row[rng() % row.size()] = rng() & 1U ? largest : -largest;
        } else if (kind == 4) {
            const L tiny = trial % 12 == 4 ? L{0} : std::numeric_limits<L>::denorm_min();
            for (auto& llr : row) llr = std::array<L, 4>{L{0}, -L{0}, tiny, -tiny}[rng() % 4];
        }
        check_row(row);
    }
}

// Costs a few units below a step, at |LLR| below the floor: the rule of a lane has no answer there.
void below_a_step() {
    for (const int bits : {20000, 35000, 50000, 70000, 90000}) {
        for (const int scale : {kSerialEnsembleScoreScale, kSerialEnsembleScoreScale - 1}) {
            const double cost = step(bits, scale);
            double llr = llr_of(cost);
            while (worst_of(llr) >= cost) llr = std::nextafter(llr, 0.0);
            if (llr >= kSerialEnsembleLaneMonotoneFloor || ulps(worst_of(llr), kSerialEnsembleLaneWorstMarginUlps) < cost) continue;
            met("a cost just below a step");
            expect_equal(serial_ensemble_lane_score_scale(llr, bits), -1, "the scale of a lane just below a step");
            std::vector<double> row(static_cast<std::size_t>(bits), 0.0);
            row[rng() % row.size()] = -llr;
            check_row(row);
        }
    }
}

}  // namespace

int main() {
    costs_and_steps();
    for (const int bits : {201, 301, 1800, 2232}) rows<float>(bits, 1200), rows<double>(bits, 600);
    rows<float>(16164, 240), rows<double>(16164, 120);
    rows<float>(100000, 24), rows<double>(100000, 24);  // whose steps come to |LLR| below one
    below_a_step();
    met.expect_met({"a lane without an answer", "a scale that |LLR| alone would miss", "a cost just below a step"});
    expect(scales.size() >= 6, "the rows reach few scales");
    return finish();
}
