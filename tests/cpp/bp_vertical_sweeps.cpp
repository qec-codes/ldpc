// bp_vertical_sweeps.cpp
//
// The serial-vertical iteration (bp/cpu/simd/vertical_sweeps.hpp) against a
// reference that keeps every bit-to-check message by its edge and reads the
// whole row for each check-to-bit message.
//
// The cases are small random graphs with empty and one-edge rows and empty
// columns, channels full of ties and zeros, syndromes with and without ones,
// the natural and a random visit, and the min-sum rule with and without
// offset, scale and clamp, in float, double, int16 and int8 with and without
// the posterior freeze. Posteriors and messages are compared after every
// iteration, as numbers: the sign of a zero reaches no decision.
//
// Exit codes: 0 = pass, 1 = a mismatch (printed).

#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace {

using ldpc::bpsimd::ColumnVisit;
using ldpc::bpsimd::ColumnVisitPlan;
using ldpc::bpsimd::OneLane;
using ldpc::bpsimd::VerticalRule;
using ldpc::bpsimd::VerticalState;
using Random = std::mt19937_64;

int below(Random& random, int bound) { return static_cast<int>(random() % static_cast<std::uint64_t>(bound)); }

struct Graph {
    int rows = 0;
    int columns = 0;
    std::vector<int> row_ptr{0};
    std::vector<int> column_ptr{0};
    std::vector<int> row;  // of each edge, columns in order, rows ascending
};

Graph random_graph(Random& random) {
    Graph g;
    g.rows = 1 + below(random, 12);
    g.columns = 1 + below(random, 20);
    std::vector<int> degree(static_cast<std::size_t>(g.rows), 0);
    const int density = 2 + below(random, 6);
    for (int c = 0; c < g.columns; ++c) {
        for (int r = 0; r < g.rows; ++r) {
            if (below(random, density) == 0) {
                g.row.push_back(r);
                ++degree[static_cast<std::size_t>(r)];
            }
        }
        g.column_ptr.push_back(static_cast<int>(g.row.size()));
    }
    for (int d : degree) g.row_ptr.push_back(g.row_ptr.back() + d);
    return g;
}

template <typename T>
struct Rule {
    T top;
    T lone;
    T offset;
    T clamp;
    std::int32_t q15;
    double normalization;
    bool freeze;
};

// Messages by edge, in the order of Graph::row.
template <typename T>
struct Reference {
    using Wide = std::conditional_t<std::is_integral_v<T>, int, T>;
    const Graph& g;
    const Rule<T>& rule;
    const std::vector<T>& prior;
    const std::vector<std::uint8_t>& syndrome;
    std::vector<T> message;
    std::vector<T> posterior;

    Wide add(Wide a, Wide b) const {
        if constexpr (std::is_integral_v<T>) return std::clamp<int>(a + b, -rule.top, rule.top);
        return a + b;
    }
    Wide check_to_bit(int own) const {
        const int r = g.row[static_cast<std::size_t>(own)];
        const int degree = g.row_ptr[static_cast<std::size_t>(r) + 1] - g.row_ptr[static_cast<std::size_t>(r)];
        Wide magnitude = degree == 1 ? std::min(rule.lone, rule.top) : rule.top;
        bool negative = syndrome[static_cast<std::size_t>(r)] != 0;
        for (std::size_t edge = 0; edge < g.row.size(); ++edge) {
            if (g.row[edge] != r || static_cast<int>(edge) == own) continue;
            const Wide value = message[edge];
            magnitude = std::min<Wide>(magnitude, value < 0 ? -value : value);
            negative ^= value < 0;
        }
        magnitude = std::max<Wide>(magnitude - rule.offset, 0);
        if constexpr (std::is_integral_v<T>) {
            if (rule.q15 != 0) magnitude = (magnitude * rule.q15 + (1 << 14)) >> 15;
        } else {
            magnitude *= static_cast<T>(rule.normalization);
            if (rule.clamp > T(0)) magnitude = std::min(magnitude, rule.clamp);
        }
        return negative ? -magnitude : magnitude;
    }
    void round(const std::vector<int>& order) {
        for (int c : order) {
            const int begin = g.column_ptr[static_cast<std::size_t>(c)];
            const int end = g.column_ptr[static_cast<std::size_t>(c) + 1];
            std::vector<Wide> sent, partial;
            Wide sum = prior[static_cast<std::size_t>(c)];
            for (int edge = begin; edge < end; ++edge) {
                sent.push_back(check_to_bit(edge));
                partial.push_back(sum);
                if (!rule.freeze || std::abs(static_cast<double>(sum)) < static_cast<double>(rule.top)) {
                    sum = add(sum, sent.back());
                }
            }
            posterior[static_cast<std::size_t>(c)] = static_cast<T>(sum);
            Wide suffix = 0;
            for (int edge = end; edge-- > begin;) {
                message[static_cast<std::size_t>(edge)] =
                    static_cast<T>(add(partial[static_cast<std::size_t>(edge - begin)], suffix));
                suffix = add(suffix, sent[static_cast<std::size_t>(edge - begin)]);
            }
        }
    }
};

struct Totals {
    long cases = 0;
    long values = 0;
    long zeros = 0;
    long failures = 0;
} totals;

template <typename T>
bool same(const char* what, int round, int index, T actual, T expected) {
    ++totals.values;
    totals.zeros += expected == T(0);
    if (actual == expected) return true;
    ++totals.failures;
    std::printf("MISMATCH case=%ld %s%zu round=%d %s %d: %.9g, reference %.9g\n", totals.cases,
                std::is_integral_v<T> ? "i" : "f", 8 * sizeof(T), round, what, index,
                static_cast<double>(actual), static_cast<double>(expected));
    return false;
}

template <typename T>
void run_case(Random& random, const Rule<T>& rule) {
    ++totals.cases;
    const Graph g = random_graph(random);
    static constexpr int kChannel[] = {0, 1, 1, 2, 2, 3, -1, -2, 5, 100};
    std::vector<T> prior(static_cast<std::size_t>(g.columns));
    for (T& value : prior) {
        const int unit = kChannel[below(random, 10)];
        value = std::is_integral_v<T> ? static_cast<T>(std::clamp<int>(unit * 9, -rule.top, rule.top))
                                      : static_cast<T>(unit * 0.37);
    }
    std::vector<std::uint8_t> syndrome(static_cast<std::size_t>(g.rows));
    const bool zero_syndrome = below(random, 6) == 0;
    for (auto& bit : syndrome) bit = zero_syndrome ? 0 : static_cast<std::uint8_t>(below(random, 2));
    std::vector<int> order(static_cast<std::size_t>(g.columns));
    std::iota(order.begin(), order.end(), 0);
    const bool custom = below(random, 2) == 0;
    if (custom) std::shuffle(order.begin(), order.end(), random);

    Reference<T> reference{g, rule, prior, syndrome, {}, std::vector<T>(prior.size())};
    for (int c = 0; c < g.columns; ++c) {
        reference.message.resize(static_cast<std::size_t>(g.column_ptr[static_cast<std::size_t>(c) + 1]),
                                 prior[static_cast<std::size_t>(c)]);
    }
    const ColumnVisitPlan plan(order, g.column_ptr.data(), g.row.data());
    const ColumnVisit visit =
        custom ? plan.view(g.rows)
               : ColumnVisit{nullptr, g.column_ptr.data(), g.row.data(), g.columns, g.rows};
    std::vector<T> slots(g.row.size()), posterior(prior.size()), running(static_cast<std::size_t>(g.rows)),
        partial(running.size()), sent(running.size());
    ldpc::bpsimd::vertical_seed(visit, prior.data(), slots.data());
    const VerticalState<T, OneLane<T>> state{visit,        g.row_ptr.data(),  prior.data(),
                                             syndrome.data(), slots.data(),   posterior.data(),
                                             running.data(),  partial.data(), sent.data()};
    const VerticalRule<T> tested(rule.top, rule.lone, rule.offset, rule.clamp, rule.q15, rule.normalization);
    for (int round = 0; round < 6; ++round) {
        reference.round(order);
        ldpc::bpsimd::vertical_iteration(state, tested, rule.freeze);
        for (int c = 0; c < g.columns; ++c) {
            const auto at = static_cast<std::size_t>(c);
            if (!same("posterior", round, c, posterior[at], reference.posterior[at])) return;
        }
        int slot = 0;
        for (int c : order) {
            for (int edge = g.column_ptr[static_cast<std::size_t>(c)];
                 edge < g.column_ptr[static_cast<std::size_t>(c) + 1]; ++edge, ++slot) {
                if (!same("message", round, edge, slots[static_cast<std::size_t>(slot)],
                          reference.message[static_cast<std::size_t>(edge)])) {
                    return;
                }
            }
        }
    }
}

template <typename T>
void run_floats(Random& random, int cases) {
    const T bound = static_cast<T>(ldpc::bp::message_bound<T>(12));
    const T lone = ldpc::bp::degree_one_min_sum_magnitude<T>();
    const Rule<T> rules[] = {{bound, lone, T(0), T(0), 0, 1.0, false},
                             {bound, lone, T(0), T(2), 0, 1.0, false},
                             {bound, lone, T(0), T(0), 0, 0.8, false},
                             {bound, lone, T(0.25), T(1.5), 0, 0.75, false}};
    for (int i = 0; i < cases; ++i) run_case(random, rules[i % 4]);
}

template <typename T>
void run_integers(Random& random, int cases, bool freeze) {
    const T top = std::numeric_limits<T>::max();
    const T lone = static_cast<T>(std::min<int>(top, 6400));
    const Rule<T> rules[] = {{top, lone, T(0), T(0), 0, 1.0, freeze},
                             {T(100), T(100), T(0), T(0), 0, 1.0, freeze},
                             {top, lone, T(0), T(0), 26214, 0.8, freeze},
                             {top, lone, T(3), T(0), 24576, 0.75, freeze}};
    for (int i = 0; i < cases; ++i) run_case(random, rules[i % 4]);
}

}  // namespace

int main() {
    Random random(20260117);
    constexpr int kCases = 4000;
    run_floats<float>(random, kCases);
    run_floats<double>(random, kCases);
    run_integers<std::int16_t>(random, kCases, false);
    run_integers<std::int8_t>(random, kCases, false);
    run_integers<std::int8_t>(random, kCases, true);
    const bool pass = totals.failures == 0 && totals.zeros != 0;
    std::printf("bp_vertical_sweeps: %s cases=%ld values=%ld zeros=%ld failures=%ld\n", pass ? "PASS" : "FAIL",
                totals.cases, totals.values, totals.zeros, totals.failures);
    return pass ? 0 : 1;
}
