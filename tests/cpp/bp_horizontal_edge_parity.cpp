// bp_horizontal_edge_parity.cpp: the row objects whose lanes are a row's edges (AVX2 or NEON), at every message
// format.
//
// The rows and the flooding round run against a row written here from the definition of the check rule. The engine's
// single shot, BpDecoder and PathParallelLatency ensembles run against themselves without the object. BpDecoder's node
// lane (bp/cpu/simd/horizontal_wave.hpp), whose lanes are rows, stands beside them.
//
// Exit 77 without the object or the CPU.

#include "support/bp_vector_streams.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/core/pcm.hpp"
#include "ldpc/decoders/bp/cpu/bp_decoder.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"
#include "ldpc/decoders/bp/cpu/simd/horizontal_edge.hpp"
#include "ldpc/decoders/bp/cpu/simd/horizontal_edge_internal.hpp"
#include "ldpc/decoders/bp/cpu/simd/horizontal_wave.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend_internal.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace bps = ldpc::bpsimd;
namespace simd = ldpc::bp_simd;
using ldpc::BpSchedule;
using ldpc_test::at, ldpc_test::expect, ldpc_test::lane_name, ldpc_test::same_bits;
using Bytes = std::vector<std::uint8_t>;

// The sizes of the longest row, whose sums must not leave an int.
constexpr int kLongest = std::numeric_limits<int>::max();
static_assert(simd::row_scratch_elements(kLongest, 16) == (1U << 31));
static_assert(simd::row_scratch_elements(kLongest, 8) == (1U << 31));
static_assert(simd::row_scratch_elements(kLongest, 4) == (1U << 31));
static_assert(simd::row_scratch_elements(0, 16) == 0 && simd::row_scratch_elements(16, 16) == 16);
static_assert(simd::full_row_block(kLongest - 16, kLongest, 16) && !simd::full_row_block(kLongest - 15, kLongest, 16));
static_assert(!simd::full_row_block(kLongest - 7, kLongest, 8) && !simd::full_row_block(kLongest - 3, kLongest, 4));

// ---------------------------------------------------------------------------
// The check rule
// ---------------------------------------------------------------------------

struct Rule {
    const char* name;
    double offset, normalization, clamp;
    bool identity() const { return offset == 0 && normalization == 1 && clamp == 0; }
};

constexpr Rule kRules[] = {
    {"identity", 0, 1, 0},
    {"offset", 0.25, 1, 0},
    {"factor", 0, 0.8125, 0},
    {"offset and factor", 0.125, 0.875, 0},
    {"low clamp", 0, 1, 0.75},
    {"clamp at a prior", 0, 1, 1.5},
    {"high clamp", 0, 1, 30},
    {"all", 0.125, 0.9375, 1.5},
    {"all, factor above one", 0.5, 1.125, 7.5},
};
// BpDecoder refuses a factor above one.
constexpr std::span kDecoderRules(kRules, std::size(kRules) - 1U);

// The rule in the units of a format. An integer row has a ceiling in place of a clamp.
template <typename T>
struct RuleIn {
    static constexpr bool kInteger = std::is_integral_v<T>;
    T offset, clamp, ceiling;
    T lone_edge;  // the magnitude that the only edge of a row sends
    double normalization;
    std::int32_t normalization_q15;

    explicit RuleIn(const Rule& rule, T top = std::numeric_limits<T>::max())
        : offset(kInteger ? static_cast<T>(rule.offset > 0 ? 1 : 0) : static_cast<T>(rule.offset)),
          clamp(static_cast<T>(kInteger ? 0 : rule.clamp)), ceiling(top),
          lone_edge(static_cast<T>(std::min(100.0, static_cast<double>(top)))), normalization(rule.normalization),
          normalization_q15(kInteger ? bps::normalization_q15(rule.normalization) : 0) {}

    T magnitude(T value) const {
        if (offset > 0) value = std::max(static_cast<T>(value - offset), T(0));
        if constexpr (kInteger) return bps::scale_mag<T>(value, normalization_q15, 1.0);
        value *= static_cast<T>(normalization);
        return clamp > 0 ? std::min(value, clamp) : value;
    }
    T within(int value) const { return static_cast<T>(std::clamp(value, -int{ceiling}, int{ceiling})); }
};

// Oracle: a row by the definition of the check rule. The magnitude of a message is the smallest of the other
// magnitudes, where a NaN is none, and its sign the parity of the other words that are not positive, with the
// syndrome. A lone edge sends the rule's own value. A serial round moves the posterior it reads by the change of the
// message. A flooding round adds the message to the next posterior, and its floating words count as not positive up to
// sixteen epsilons.
template <typename T>
void reference_row(std::span<const int> columns, std::uint8_t syndrome, const RuleIn<T>& rule,
                   const std::vector<T>& read, std::vector<T>& written, std::span<T> messages) {
    const bool serial = &read == &written;
    const T zero = serial || rule.kInteger ? T(0) : T(16) * std::numeric_limits<T>::epsilon();
    std::vector<T> incoming;
    for (std::size_t edge = 0; edge < columns.size(); ++edge) {
        const auto value = at(read, columns[edge]) - messages[edge];
        if constexpr (RuleIn<T>::kInteger) incoming.push_back(rule.within(value));
        else incoming.push_back(value);
    }
    for (std::size_t edge = 0; edge < columns.size(); ++edge) {
        T smallest = rule.ceiling;
        bool negative = syndrome != 0;
        for (std::size_t other = 0; other < columns.size(); ++other) {
            if (other == edge) continue;
            const T magnitude = static_cast<T>(std::abs(incoming[other]));
            if (magnitude <= smallest) smallest = magnitude;
            negative ^= incoming[other] <= zero;
        }
        T message = columns.size() > 1U ? rule.magnitude(smallest)
                    : rule.kInteger     ? rule.lone_edge
                                        : rule.magnitude(rule.lone_edge);
        if (negative) message = static_cast<T>(-message);
        T& posterior = at(written, columns[edge]);
        if constexpr (RuleIn<T>::kInteger) posterior = rule.within(posterior + message);
        else posterior += serial ? message - messages[edge] : message;
        messages[edge] = message;
    }
}

// ---------------------------------------------------------------------------
// One row
// ---------------------------------------------------------------------------

// `Mixed` words are zeros of both signs, the least denormals, halves of both signs and a ramp. `Ties` are zeros and
// quarters alone, so most rows have several least magnitudes, and zero ones.
enum class Words { Mixed, Ties };

template <typename T>
struct RowState {
    std::vector<T> posterior, messages;

    RowState(Words words, std::size_t bits, std::size_t degree, int salt) {
        constexpr T kLeast = std::numeric_limits<T>::denorm_min();
        constexpr T kEdges[] = {T(0), -T(0), kLeast, -kLeast, T(0.5), T(-0.5)};
        constexpr T kTies[] = {T(0), -T(0), T(0.25), T(-0.25)};
        const bool ties = words == Words::Ties;
        for (std::size_t bit = 0; bit < bits; ++bit) {
            const std::size_t key = bit + static_cast<std::size_t>(salt);
            const T ramp = static_cast<T>(static_cast<int>(bit % 17U) - 8) * T(0.1875);
            posterior.push_back(ties ? kTies[key % 4U] : key % 11U < 6U ? kEdges[key % 11U] : ramp);
        }
        for (std::size_t edge = 0; edge < degree; ++edge) {
            const T ramp = static_cast<T>(static_cast<int>(edge % 9U) - 4) * T(0.0625);
            messages.push_back(ties ? (edge % 2U == 0U ? -T(0) : T(0)) : edge % 7U == 0U ? -T(0) : ramp);
        }
    }
    bool operator==(const RowState& other) const {
        return same_bits(posterior, other.posterior) && same_bits(messages, other.messages);
    }
};

struct RowCall {
    std::vector<int> columns;
    std::uint8_t syndrome = 0;
    bool initial = false;  // the messages are written unread
};

// The messages of `rows` at the edges of a matrix: from its order to theirs, and back.
template <typename Word, typename T>
std::vector<Word> to_edge_rows(const simd::EdgeRows& rows, const std::vector<int>& ptr, const std::vector<int>& ind,
                               const std::vector<T>& messages) {
    std::vector<Word> padded(rows.columns.size());
    for (std::size_t row = 0; row < rows.rows.size(); ++row) {
        const auto first = ind.begin() + ptr[row], last = ind.begin() + ptr[row + 1];
        const std::size_t begin = rows.rows[row].first, end = begin + static_cast<std::size_t>(rows.rows[row].fours);
        for (std::size_t edge = begin; edge < end; ++edge) {
            padded[edge] = messages[static_cast<std::size_t>(std::find(first, last, rows.columns[edge]) - ind.begin())];
        }
    }
    return padded;
}

// Every edge of a row must come back, and a repeated edge with one message.
template <typename Word, typename T>
void from_edge_rows(const simd::EdgeRows& rows, const std::vector<int>& ptr, const std::vector<int>& ind,
                    const std::vector<Word>& padded, std::vector<T>& messages) {
    for (std::size_t row = 0; row < rows.rows.size(); ++row) {
        const auto first = ind.begin() + ptr[row], last = ind.begin() + ptr[row + 1];
        std::vector<bool> seen(static_cast<std::size_t>(last - first));
        const std::size_t begin = rows.rows[row].first, end = begin + static_cast<std::size_t>(rows.rows[row].fours);
        for (std::size_t edge = begin; edge < end; ++edge) {
            const auto found = std::find(first, last, rows.columns[edge]);
            const T value = static_cast<T>(padded[edge]);
            T& message = messages[static_cast<std::size_t>(found - ind.begin())];
            if (seen[static_cast<std::size_t>(found - first)]) {
                expect(std::memcmp(&message, &value, sizeof(T)) == 0, "a repeated edge has one message");
            }
            seen[static_cast<std::size_t>(found - first)] = true;
            message = value;
        }
        expect(std::all_of(seen.begin(), seen.end(), [](bool edge) { return edge; }), "every edge of a row runs");
    }
}

// The floating-point flags that the batch runners read. The others depend on how a compiler orders a row's arithmetic.
constexpr int kFlags = FE_INVALID | FE_OVERFLOW;

// Runs the row and returns which of `kFlags` it raises.
template <typename T>
int run_row(const RowCall& call, const Rule& rule, RowState<T>& state) {
    const RuleIn<T> in(rule);
    const std::vector<int> ptr{0, static_cast<int>(call.columns.size())};
    const simd::EdgeRows rows =
        simd::make_edge_rows(ptr.data(), call.columns.data(), 1, simd::horizontal_edge_vector_width_for<T>());
    std::vector<T> messages = to_edge_rows<T>(rows, ptr, call.columns, state.messages);
    std::vector<T> scratch(static_cast<std::size_t>(rows.widest));
    simd::EdgeRound<T> round;
    round.rows = &rows;
    round.count = 1;
    round.syndrome = &call.syndrome;
    round.initial_round = call.initial;
    round.posterior = state.posterior.data();
    round.messages = messages.data();
    round.scratch = scratch.data();
    round.default_transform = rule.identity();
    round.offset = in.offset;
    round.normalization = static_cast<T>(in.normalization);
    round.clamp = in.clamp;
    std::feclearexcept(FE_ALL_EXCEPT);
    simd::horizontal_edge_round(round);
    const int flags = std::fetestexcept(kFlags);
    from_edge_rows(rows, ptr, call.columns, messages, state.messages);
    return flags;
}

// The object against the oracle, in the words and in the floating-point flags.
template <typename T>
void check_row(const std::string& name, const RowCall& call, const Rule& rule, RowState<T> state) {
    const std::string label = std::string(lane_name<T>()) + " row, " + name + ", " + rule.name + ", syndrome " +
                              std::to_string(call.syndrome) + (call.initial ? ", first round" : "");
    RowState<T> expected = state;
    [[maybe_unused]] RowState<T> engine = state;
    if (call.initial) std::fill(expected.messages.begin(), expected.messages.end(), T(0));
    std::feclearexcept(FE_ALL_EXCEPT);
    reference_row<T>(call.columns, call.syndrome, RuleIn<T>(rule), expected.posterior, expected.posterior,
                     expected.messages);
    const int flags = std::fetestexcept(kFlags);
    expect(run_row(call, rule, state) == flags, label + ": floating-point flags");
    expect(state == expected, label + ": posterior or messages");
    if constexpr (std::is_same_v<T, float>) {
        if (rule.clamp != 0 || call.initial) return;
        // The engine's scalar round of a graph of this row, which has no clamp here.
        const int csr_ptr[] = {0, static_cast<int>(call.columns.size())};
        const auto round = [&]<bool kTransformed>(std::bool_constant<kTransformed>) {
            bps::layered_iteration_dense<float, kTransformed>(
                csr_ptr, call.columns.data(), 1, &call.syndrome, engine.posterior.data(), engine.messages.data(),
                static_cast<float>(rule.offset), 0, rule.normalization, std::numeric_limits<float>::max(), 0);
        };
        if (rule.identity()) round(std::false_type{});
        else round(std::true_type{});
        expect(engine == expected, label + ": the engine's scalar round");
    }
}

template <typename T>
void check_rows() {
    constexpr int kBits = 257;
    std::vector<int> degrees(static_cast<std::size_t>(3 * simd::horizontal_edge_vector_width_for<T>() - 1));
    std::iota(degrees.begin(), degrees.end(), 1);
    degrees.insert(degrees.end(), {31, 32, 33, 40, 47, 63, 64, 65, 100});
    for (const int degree : degrees) {
        RowCall call;
        for (int edge = 0; edge < degree; ++edge) call.columns.push_back((degree * 13 + edge * 29) % kBits);
        const std::string name = "degree " + std::to_string(degree);
        for (int variant = 0; variant < 8; ++variant) {
            const Words words = (variant & 1) != 0 ? Words::Ties : Words::Mixed;
            call.syndrome = (variant & 2) != 0 ? 1U : 0U;
            call.initial = (variant & 4) != 0;
            const RowState<T> state(words, kBits, call.columns.size(), degree);
            for (const Rule& rule : kRules) check_row<T>(name, call, rule, state);
        }
    }
    // Words that compare with nothing, in the last vector, one of them in the lane of the only least magnitude.
    RowCall call;
    for (int edge = 0; edge < 24; ++edge) call.columns.push_back((24 * 13 + edge * 29) % kBits);
    RowState<T> state(Words::Mixed, kBits, 24, 0);
    std::fill(state.posterior.begin(), state.posterior.end(), T(2));
    std::fill(state.messages.begin(), state.messages.end(), T(0));
    at(state.posterior, call.columns[5]) = T(0.25);
    at(state.posterior, call.columns[20]) = std::numeric_limits<T>::quiet_NaN();
    at(state.posterior, call.columns[21]) = std::numeric_limits<T>::signaling_NaN();
    at(state.posterior, call.columns[22]) = std::numeric_limits<T>::infinity();
    for (const Rule& rule : kRules) {
        for (const bool odd : {false, true}) {
            call.syndrome = odd ? 1U : 0U;
            call.initial = !odd;
            check_row<T>("NaN and infinity", call, rule, state);
        }
    }
}

// ---------------------------------------------------------------------------
// Graphs, priors and syndromes
// ---------------------------------------------------------------------------

// Rows of each degree from 0 to three vectors, at least to 20, and two long ones.
ldpc::PCM ragged_pcm(int width, int bits) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(std::max(3 * width, 21) + 2));
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const std::size_t degree = row + 2U == rows.size() ? 31U : row + 1U == rows.size() ? 33U : row;
        for (std::size_t edge = 0; edge < degree; ++edge) {
            rows[row].push_back(static_cast<int>(row * 13U + edge * 29U) % bits);
        }
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

// Rows of 1 to `checks` edges on runs of one to nine consecutive columns, as in a detector error model. Every third row
// starts in its middle.
ldpc::PCM pcm_with_runs(int checks, int bits) {
    std::mt19937 rng(20261224U);
    std::vector<std::vector<int>> rows;
    for (int row = 0; row < checks; ++row) {
        std::vector<int>& columns = rows.emplace_back();
        int column = static_cast<int>(rng() % 5U);
        for (int run = 1 + static_cast<int>(rng() % 9U); std::ssize(columns) <= row && column < bits;) {
            columns.push_back(column++);
            if (--run == 0) {
                column += 1 + static_cast<int>(rng() % 5U);
                run = 1 + static_cast<int>(rng() % 9U);
            }
        }
        if (row % 3 == 2) std::rotate(columns.begin(), columns.begin() + std::ssize(columns) / 2, columns.end());
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

// How a kernel reads a row: single columns, then pairs, then fours of consecutive columns, each kind in whole
// registers and the last register of single columns filled with its last one.
void check_edge_rows() {
    const std::vector<int> ptr{0, 11, 19, 19, 26};
    const std::vector<int> ind{0,  1,  2,  3,  4,  7,  9,  10, 12, 13, 14, 5,  6,
                               20, 21, 22, 23, 24, 25, 5,  6,  8,  10, 11, 13, 14};
    const auto check = [&](int lanes, const std::vector<int>& columns, const std::vector<std::array<int, 4>>& ends) {
        const simd::EdgeRows rows = simd::make_edge_rows(ptr.data(), ind.data(), 4, lanes);
        const std::string label = "rows for " + std::to_string(lanes) + " lanes";
        expect(rows.lanes == lanes && rows.columns == columns, label + ": columns");
        std::size_t first = 0;
        for (std::size_t row = 0; row < ends.size(); ++row) {
            const simd::EdgeRow& got = rows.rows[row];
            expect(std::array{got.degree, got.singles, got.pairs, got.fours} == ends[row] && got.first == first,
                   label + ": the kinds of row " + std::to_string(row));
            first += static_cast<std::size_t>(got.fours);
        }
        expect(rows.widest == std::ranges::max(rows.rows, {}, &simd::EdgeRow::fours).fours, label + ": the widest row");
    };
    check(4,
          {4, 7, 14, 14, 9, 10, 12, 13, 0, 1, 2, 3, 5, 6, 24, 25, 20, 21, 22, 23, 8, 13, 14, 14, 5, 6, 10, 11},
          {{11, 4, 8, 12}, {8, 0, 4, 8}, {0, 0, 0, 0}, {7, 4, 8, 8}});
    // A lone four is two pairs, and pairs that fill no register are single columns.
    check(8, {4, 7, 14, 14, 14, 14, 14, 14, 9, 10, 12, 13, 0,  1, 2, 3,
              5, 6, 24, 25, 20, 21, 22, 23, 8, 5,  6,  10, 11, 13, 14, 14},
          {{11, 8, 16, 16}, {8, 0, 8, 8}, {0, 0, 0, 0}, {7, 8, 8, 8}});
}

// Column zero is in every row, so all rows conflict and no node lane takes the graph.
ldpc::PCM conflicting_pcm(int checks, int bits, int degree) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(checks), std::vector<int>{0});
    for (int row = 0; row < checks; ++row) {
        for (int edge = 0; edge + 1 < degree; ++edge) at(rows, row).push_back(1 + (row * 7 + edge * 29) % (bits - 1));
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

// `Mixed` priors are zeros of both signs, ties and a ramp, `Zeros` zeros of both signs alone, `Limits` also the
// greatest values of the format, and `Saturated` those and zeros alone.
enum class Priors { Mixed, Zeros, Limits, Saturated, Equal };

template <typename T>
std::vector<T> priors_of(Priors kind, int bits, int frac_bits = 0) {
    const double most = static_cast<double>(std::numeric_limits<T>::max());
    std::vector<T> priors;
    for (int bit = 0; bit < bits; ++bit) {
        const double table[] = {0.0, -0.0, 1.5, 1.5, -1.5, most, -most};
        const int key = bit % 10;
        double value = key < (kind == Priors::Limits ? 7 : 5) ? table[key] : 0.25 * (bit % 13 - 6);
        if (kind == Priors::Equal) value = 3.0;
        if (kind == Priors::Zeros) value = table[bit % 3 == 0 ? 1 : 0];
        if (kind == Priors::Saturated) value = table[bit % 7 == 0 ? 1 : bit % 3 == 0 ? 6 : 5];
        priors.push_back(bps::quantize_llr<T>(value, frac_bits, bps::LaneTraits<T>::type_mag_max()));
    }
    return priors;
}

Bytes alternating_syndrome(int checks) {
    Bytes syndrome;
    for (int row = 0; row < checks; ++row) syndrome.push_back(row % 2 == 0 ? 1U : 0U);
    return syndrome;
}

// ---------------------------------------------------------------------------
// The flooding round
// ---------------------------------------------------------------------------

template <typename T>
T flooding_word(int alphabet, std::size_t i, T ceiling) {
    const int ramp = static_cast<int>(i * 7U % 17U) - 8;
    if constexpr (std::is_integral_v<T>) {
        const int most = ceiling;
        const int table[] = {0, most, -most, std::min(most, 5), std::min(most, 5), -std::min(most, 3)};
        const std::size_t key = (i + static_cast<std::size_t>(alphabet) * 3U) % 9U;
        return static_cast<T>(key < 6U ? table[key] : ramp % (most + 1));
    } else {
        using Limits = std::numeric_limits<T>;
        const T plain[] = {T(0), -T(0), Limits::denorm_min(), T(1.5), T(1.5), T(-1.5), T(0.25), T(-0.25), T(2.5)};
        const T special[] = {Limits::max(), -Limits::infinity(), i % 2U == 0U ? Limits::quiet_NaN() : T(2.5)};
        const std::size_t key = (i + static_cast<std::size_t>(alphabet)) % 13U;
        if (key >= 9U) return static_cast<T>(ramp) * T(0.1875);
        return alphabet == 2 && key >= 6U ? special[key - 6U] : plain[key];
    }
}

// One round against the oracle's rows, with lower ceilings at the integer formats. int8 values run in int16 words.
template <typename T>
void check_flooding_round() {
    constexpr bool kInteger = std::is_integral_v<T>;
    using Word = std::conditional_t<std::is_same_v<T, std::int8_t>, std::int16_t, T>;
    const int width = simd::horizontal_edge_vector_width_for<T>();
    const ldpc::PCM pcm = ragged_pcm(width, 211);
    const simd::EdgeRows rows =
        simd::make_edge_rows(pcm.csr_ptr.data(), pcm.csr_ind.data(), pcm.check_count, width);
    std::vector<T> ceilings{std::numeric_limits<T>::max()};
    if constexpr (kInteger) ceilings.push_back(sizeof(T) == 2U ? T(1023) : T(7));
    for (const T ceiling : ceilings) {
        for (const Rule& rule : kRules) {
            if (kInteger && rule.clamp != 0) continue;
            for (int variant = 0; variant < 12; ++variant) {
                const int alphabet = variant / 4;
                const bool odd = (variant & 1) != 0, initial = (variant & 2) != 0;
                if (kInteger && alphabet == 2) continue;
                const auto words = [&](std::size_t size, int kind, std::size_t step, std::size_t first) {
                    std::vector<T> values;
                    for (std::size_t i = 0; i < size; ++i) {
                        values.push_back(flooding_word<T>(kind, i * step + first, ceiling));
                    }
                    return values;
                };
                const std::size_t bits = 211, edges = pcm.csr_ind.size();
                const std::vector<T> read = words(bits, alphabet, 1, odd ? 1 : 0);
                std::vector<T> written = words(read.size(), 0, 5, 1);
                std::vector<T> messages = words(edges, alphabet, 3, 2);
                std::vector<T> expected_written = written, expected_messages = messages;
                Bytes syndrome = alternating_syndrome(pcm.check_count);
                if (odd) {
                    for (std::uint8_t& value : syndrome) value = value != 0 ? 0U : 3U;
                }
                const RuleIn<T> in(rule, ceiling);
                if (initial) std::fill_n(expected_messages.begin(), edges, T(0));
                for (int row = 0; row < pcm.check_count; ++row) {
                    const auto first = static_cast<std::size_t>(at(pcm.csr_ptr, row));
                    const std::size_t degree = static_cast<std::size_t>(at(pcm.csr_ptr, row + 1)) - first;
                    reference_row<T>(std::span(pcm.csr_ind).subspan(first, degree), at(syndrome, row), in, read,
                                     expected_written, std::span(expected_messages).subspan(first, degree));
                }
                const std::vector<Word> words_in(read.begin(), read.end());
                std::vector<Word> words_out(written.begin(), written.end());
                std::vector<Word> sent = to_edge_rows<Word>(rows, pcm.csr_ptr, pcm.csr_ind, messages);
                std::vector<Word> scratch(static_cast<std::size_t>(rows.widest));
                simd::EdgeRound<Word> round;
                round.rows = &rows;
                round.count = pcm.check_count;
                round.syndrome = syndrome.data();
                round.posterior_in = words_in.data();
                round.posterior = words_out.data();
                round.messages = sent.data();
                round.scratch = scratch.data();
                round.initial_round = initial;
                round.default_transform = rule.identity();
                round.offset = in.offset;
                round.clamp = in.clamp;
                round.normalization = static_cast<Word>(kInteger ? 1 : in.normalization);
                round.norm_q15 = in.normalization_q15;
                round.mag_max = kInteger ? ceiling : T(0);
                round.post_max = round.mag_max;
                round.degree_one = kInteger ? in.lone_edge : T(0);
                const std::string label = std::string(lane_name<T>()) + " flooding round, " + rule.name + ", ceiling " +
                                          std::to_string(ceiling) + ", variant " + std::to_string(variant);
                simd::flooding_edge_round(round);
                written.assign(words_out.begin(), words_out.end());
                from_edge_rows(rows, pcm.csr_ptr, pcm.csr_ind, sent, messages);
                expect(same_bits(written, expected_written), label + ": posterior");
                expect(same_bits(messages, expected_messages), label + ": messages");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The engine's single shot
// ---------------------------------------------------------------------------

template <typename T>
struct Shot {
    Bytes hard;
    std::vector<T> posterior;
    int iterations = -1;
    std::uint8_t converged = 0xee, exceptional = 0xee;
    bool operator==(const Shot& other) const {
        return hard == other.hard && same_bits(posterior, other.posterior) && iterations == other.iterations &&
               converged == other.converged && exceptional == other.exceptional;
    }
};

// The ceilings of an integer lane, whose posterior has that of the messages where it is zero, and the sticky ceiling of
// int8. Two messages and a posterior fill an int16 word up to the fourth ceiling.
struct Ceilings {
    int messages = 0, posterior = 0;
    bool sticky = false;
};
template <typename T>
std::vector<Ceilings> ceilings_of(bool flooding) {
    if (!std::is_integral_v<T>) return {{}};
    const int most = sizeof(T) == 1U ? 127 : 32767;
    if (flooding) return {{most}};
    if (sizeof(T) == 1U) return {{most, 0, true}, {most}, {5, 40, true}, {5, 40}, {40, 0, true}};
    return {{most}, {200, most}, {200}, {most / 3}, {most / 3 + 1}, {most / 4, most / 2}, {most / 4, most / 2 + 9}};
}

// Whole decodes of one shot by the serial check order or by flooding, against the scalar body: rounds and check
// intervals, plain and packed syndromes, ceilings, an order of the rows, a workspace used before, and for flooding a
// claim of one shot on the dispatcher.
template <typename T>
void check_single_shot(bool flooding) {
    constexpr bool kInteger = std::is_integral_v<T>;
    ldpc::PCM pcm = ragged_pcm(simd::horizontal_edge_vector_width_for<T>(), 97);
    std::vector<int> order(static_cast<std::size_t>(pcm.check_count));
    std::iota(order.rbegin(), order.rend(), 0);
    pcm.ensure_csc();
    const int frac_bits = !kInteger ? 0 : sizeof(T) == 2U ? 6 : 1;
    std::mt19937 rng(20261001U);
    std::vector<Bytes> syndromes{Bytes(static_cast<std::size_t>(pcm.check_count), 0U)};
    for (int shot = 0; shot < 9; ++shot) {
        Bytes error(97, 0U);
        for (int flips = shot < 5 ? 1 + shot % 3 : 48; flips > 0; --flips) error[rng() % 97U] ^= 1U;
        syndromes.push_back(ldpc_test::syndrome_of(pcm, error));
    }
    syndromes.back()[0] = 1U;  // The first row has no edge, so no error has this syndrome.
    bool negative_zero = false;
    const std::vector<Ceilings> ceilings = ceilings_of<T>(flooding);
    const auto schedule =
        flooding ? ldpc::runtime::KernelSchedule::SingleScan : ldpc::runtime::KernelSchedule::Horizontal;
    for (std::size_t each = 0; each < 3U * ceilings.size(); ++each) {
        const Priors kind = std::array{Priors::Mixed, Priors::Zeros, Priors::Limits}[each % 3U];
        const Ceilings& ceiling = ceilings[each / 3U];
        std::vector<T> priors = priors_of<T>(kind, 97, frac_bits);
        if constexpr (kInteger) {
            const int most = std::max(ceiling.messages, ceiling.posterior);
            for (T& prior : priors) prior = static_cast<T>(std::clamp(int{prior}, -most, most));
        }
        for (const Rule& rule : kRules) {
            if (rule.clamp != 0 && kInteger) continue;
            const RuleIn<T> in(rule, kInteger ? static_cast<T>(ceiling.messages) : std::numeric_limits<T>::max());
            for (int variant = 0; variant < 30; ++variant) {
                const int rounds = std::array{0, 1, 2, 3, 6, 20}[static_cast<std::size_t>(variant / 5)];
                const int interval = variant % 5 < 2 ? 3 : 1;
                const bool check = variant % 2 != 0, packed = variant % 5 == 4;
                for (std::size_t shot = 0; shot < syndromes.size(); ++shot) {
                    const Bytes& syndrome = syndromes[shot];
                    Bytes bits((syndrome.size() + 7U) / 8U, 0U);
                    for (std::size_t row = 0; row < syndrome.size(); ++row) {
                        bits[row / 8U] |= static_cast<std::uint8_t>(syndrome[row] << (row % 8U));
                    }
                    const auto run = [&](const auto& entry) {
                        Shot<T> out{Bytes(97, 0xee), std::vector<T>(97, T(77))};
                        const int id = 0;
                        bps::EngineArgs<T> args;
                        args.csr_ptr = pcm.csr_ptr.data();
                        args.csr_ind = pcm.csr_ind.data();
                        args.csc_ptr = pcm.csc_ptr.data();
                        args.csc_ind = pcm.csc_ind.data();
                        args.check_count = pcm.check_count;
                        args.bit_count = pcm.bit_count;
                        args.edge_count = pcm.edge_count;
                        args.llr_q = priors.data();
                        args.syndromes_packed = packed;
                        args.syndromes = packed ? bits.data() : syndrome.data();
                        args.syndrome_stride = packed ? bits.size() : syndrome.size();
                        args.shot_ids = &id;
                        args.shot_count = 1;
                        args.max_iterations = rounds;
                        args.check_interval = interval;
                        args.check_syndrome = check;
                        args.mag_max = in.ceiling;
                        args.posterior_mag_max = static_cast<T>(ceiling.posterior);
                        args.sticky_posterior = ceiling.sticky;
                        if (!flooding && variant % 3 == 2) args.row_order = order.data();
                        args.frac_bits = frac_bits;
                        args.offset_q = in.offset;
                        args.norm_q15 = in.normalization_q15;
                        args.norm_f = in.normalization;
                        args.min_sum_clamp = in.clamp;
                        args.out = out.hard.data();
                        args.out_stride = out.hard.size();
                        args.iters_out = &out.iterations;
                        args.converged_out = &out.converged;
                        args.posteriors_out = out.posterior.data();
                        args.posterior_stride = out.posterior.size();
                        if (!kInteger && flooding) args.exceptional_out = &out.exceptional;
                        entry(args);
                        return out;
                    };
                    const std::string label = std::string(lane_name<T>()) + (flooding ? " flooding" : " serial") +
                                              " shot " + std::to_string(shot) + ", " + rule.name + ", variant " +
                                              std::to_string(variant) + ", ceilings and priors " +
                                              std::to_string(each);
                    bps::ScalarWorkspace<T> scalar_workspace, workspace;
                    const Shot<T> expected = run([&](const auto& args) {
                        if (flooding) bps::single_scan_flooding_scalar(args, &scalar_workspace);
                        else bps::layered_minsum_scalar(args, &scalar_workspace);
                    });
                    for (const T value : expected.posterior) negative_zero |= value == 0 && std::signbit(double(value));
                    expect(expected.exceptional == (kInteger || !flooding ? 0xee : 0),
                           label + ": the message bound keeps the posterior finite");
                    for (const char* arm : {"", ", workspace used before"}) {
                        expect(run([&](const auto& args) {
                                   expect(bps::select_single_shot_backend(args, schedule) !=
                                              bps::LayeredSingleShotBackend::Scalar,
                                          label + ": the object declines");
                                   if (flooding) bps::single_scan_flooding_single_shot(args, &workspace);
                                   else bps::layered_minsum_single_shot(args, &workspace);
                               }) == expected,
                               label + arm);
                    }
                    if (flooding) {
                        expect(run([](const auto& args) { bps::single_scan_flooding(args); }) == expected,
                               label + ", dispatcher");
                    }
                }
            }
        }
    }
    expect(negative_zero || kInteger, std::string(lane_name<T>()) + ": a posterior is a negative zero");
}

// ---------------------------------------------------------------------------
// BpDecoder
// ---------------------------------------------------------------------------

// `Decoder` is ldpc::BpDecoder or a class of a test over it.
template <typename Decoder, typename T>
Decoder make_decoder(const ldpc::PCM& pcm, const std::vector<T>& priors, int rounds, const Rule& rule,
                     const std::vector<int>* order = nullptr,
                     BpSchedule schedule = BpSchedule::SerialHorizontalCheckwise, bool check = false,
                     int interval = 1, bool layered = false) {
    const RuleIn<T> in(rule);
    return Decoder(pcm, Decoder::ChannelInput::from_llrs(priors), rounds, check, interval, in.offset,
                   static_cast<T>(in.normalization), in.clamp, T(0), T(1), T(0), nullptr, order, schedule,
                   ldpc::BpCheckUpdate::MinSum, layered);
}

// One decode by both.
template <typename T>
void expect_same_decode(ldpc::BpDecoder<T>& oracle, ldpc::BpDecoder<T>& decoder, const Bytes& syndrome,
                        const std::string& label) {
    const Bytes expected = oracle.decode(syndrome);
    expect(decoder.decode(syndrome) == expected, label + ": correction");
    expect(same_bits(decoder.decoding_llrs, oracle.decoding_llrs), label + ": posterior");
    expect(same_bits(decoder.check_to_bit_messages(), oracle.check_to_bit_messages()), label + ": messages");
    expect(decoder.last_iters() == oracle.last_iters() && decoder.last_converged() == oracle.last_converged(),
           label + ": rounds and convergence");
    const std::vector<T>& posterior = decoder.decoding_llrs;
    expect(std::all_of(posterior.begin(), posterior.end(), [](T value) { return std::isfinite(value); }),
           label + ": the message bound keeps the posterior finite");
}

// The serial check order, in three orders and in the layered schedule's own. Equal priors tie every edge of a row in
// the first round, so the edge found first follows from the order of the reads.
template <typename T>
void check_serial_rounds() {
    const int width = simd::horizontal_edge_vector_width_for<T>();
    std::mt19937 rng(20260826U);
    for (const ldpc::PCM& pcm : {conflicting_pcm(48, 257, 16), ragged_pcm(width, 131), pcm_with_runs(48, 257)}) {
        std::vector<int> natural(static_cast<std::size_t>(pcm.check_count));
        std::iota(natural.begin(), natural.end(), 0);
        std::vector<std::vector<int>> orders{natural, {natural.rbegin(), natural.rend()}, natural};
        std::shuffle(orders.back().begin(), orders.back().end(), rng);
        const Bytes syndrome = alternating_syndrome(pcm.check_count);
        for (const Priors kind : {Priors::Mixed, Priors::Limits, Priors::Equal}) {
            const std::vector<T> priors = priors_of<T>(kind, pcm.bit_count);
            for (const Rule& rule : kDecoderRules) {
                for (std::size_t order = 0; order <= orders.size(); ++order) {
                    const bool layered = order == orders.size();
                    for (const int rounds : {1, 2, 4, 7}) {
                        for (const bool check : {false, true}) {
                            const auto decoder = [&] {
                                auto built = make_decoder<ldpc::BpDecoder<T>>(
                                    pcm, priors, rounds, rule, layered ? nullptr : &orders[order],
                                    BpSchedule::SerialHorizontalCheckwise, check, 1, layered);
                                built.set_serial_layer_checkpoints(check);
                                return built;
                            };
                            auto scalar = decoder(), vector = decoder();
                            scalar.set_backend_request("scalar");
                            const std::string label =
                                std::string(lane_name<T>()) + " serial rounds, " + std::to_string(pcm.check_count) +
                                " checks, order " + std::to_string(order) + ", " + rule.name + ", " +
                                std::to_string(rounds) + " rounds";
                            expect(vector.serial_horizontal_edge_simd_active() &&
                                       vector.serial_horizontal_edge_simd_width() == width &&
                                       vector.serial_horizontal_edge_simd_backend() ==
                                           simd::horizontal_edge_backend(),
                                   label + ": the object declines");
                            expect(!scalar.serial_horizontal_edge_simd_active() &&
                                       scalar.serial_horizontal_edge_simd_width() == 0,
                                   label + ": the oracle runs the object");
                            expect_same_decode(scalar, vector, syndrome, label);
                        }
                    }
                }
            }
        }
    }
}

// Both flooding schedules.
template <typename T>
void check_flooding_rounds() {
    const int width = simd::horizontal_edge_vector_width_for<T>();
    const ldpc::PCM pcm = ragged_pcm(width, 131);
    std::vector<Bytes> syndromes(3, Bytes(static_cast<std::size_t>(pcm.check_count), 0U));
    syndromes[0] = alternating_syndrome(pcm.check_count);
    syndromes[2][3] = syndromes[2][7] = 1U;
    for (const Priors kind : {Priors::Mixed, Priors::Limits, Priors::Saturated}) {
        const std::vector<T> priors = priors_of<T>(kind, pcm.bit_count);
        for (const Rule& rule : kDecoderRules) {
            for (int variant = 0; variant < 24; ++variant) {
                const int rounds = std::array{0, 1, 2, 4, 7, 20}[static_cast<std::size_t>(variant / 4)];
                const auto decoder = [&](BpSchedule schedule) {
                    return make_decoder<ldpc::BpDecoder<T>>(pcm, priors, rounds, rule, nullptr, schedule,
                                                            (variant & 1) == 0, (variant & 2) == 0 ? 1 : 3);
                };
                for (const BpSchedule schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding}) {
                    auto scalar = decoder(schedule), vector = decoder(schedule);
                    scalar.set_backend_request("scalar");
                    const std::string label = std::string(lane_name<T>()) +
                                              (schedule == BpSchedule::Flooding ? " flooding, " : " single scan, ") +
                                              rule.name + ", variant " + std::to_string(variant) + ", priors " +
                                              std::to_string(static_cast<int>(kind));
                    expect(vector.flooding_edge_simd_active() && vector.flooding_edge_simd_width() == width &&
                               vector.flooding_edge_simd_backend() == simd::horizontal_edge_backend(),
                           label + ": the object declines");
                    expect(!scalar.flooding_edge_simd_active() && scalar.flooding_edge_simd_width() == 0,
                           label + ": the oracle runs the object");
                    for (const Bytes& syndrome : syndromes) expect_same_decode(scalar, vector, syndrome, label);
                }
            }
        }
    }
}

// A worker follows its owner through changes of the backend cap and through a rebuild of the row caches, in the check
// order of the matrix and in others. The graph has long rows and a bit that no row holds.
void check_workers() {
    struct Probe : ldpc::BpDecoder<float> {
        using BpDecoder::BpDecoder;
        using BpDecoder::make_thread_local_clone_fast;
        using BpDecoder::sync_thread_local_decoder;
    };
    const ldpc::PCM wide = conflicting_pcm(48, 257, 97);
    const ldpc::PCM pcm(48, 258, wide.csr_ptr, wide.csr_ind);
    const std::vector<float> priors = priors_of<float>(Priors::Mixed, pcm.bit_count);
    Bytes syndrome = alternating_syndrome(pcm.check_count);
    std::vector<int> order(48);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(72841);
    for (std::size_t pass = 0; pass < 3U; ++pass) {
        if (pass != 0U) std::shuffle(order.begin(), order.end(), rng);
        for (const int rounds : {1, 2, 5}) {
            Probe oracle = make_decoder<Probe>(pcm, priors, rounds, kRules[3], &order);
            Probe decoder = make_decoder<Probe>(pcm, priors, rounds, kRules[3], &order);
            oracle.set_backend_request("scalar");
            auto worker = decoder.make_thread_local_clone_fast();
            for (const char* backend : {"auto", "scalar", "auto"}) {
                decoder.set_backend_request(backend);
                expect(decoder.serial_horizontal_edge_simd_active() == (std::string(backend) == "auto"),
                       "the backend cap decides on the edge object");
                decoder.sync_thread_local_decoder(worker);
                syndrome[pass] ^= 1U;
                expect_same_decode<float>(oracle, decoder, syndrome, "the owner of a worker");
                syndrome[3] ^= 1U;
                expect_same_decode<float>(oracle, worker, syndrome, "a worker");
                decoder.rebuild_caches();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PathParallelLatency at one shot
// ---------------------------------------------------------------------------

template <typename T>
void check_path_parallel() {
    using Ensemble = ldpc::SerialScheduleEnsemble<T>;
    for (const ldpc::PCM& pcm : {conflicting_pcm(48, 257, 16), ragged_pcm(2, 131)}) {
        const std::vector<Bytes> shots{alternating_syndrome(pcm.check_count)};
        std::vector<T> probabilities;
        for (int bit = 0; bit < pcm.bit_count; ++bit) probabilities.push_back(static_cast<T>(0.03 + bit % 13 * 0.011));
        for (const int count : {2, 4, 16, 20}) {
            std::vector<ldpc::SerialEnsembleMember> members(static_cast<std::size_t>(count));
            for (int member = 0; member < count; ++member) {
                auto& [axis, order] = at(members, member);
                axis = ldpc::SerialEnsembleAxis::HorizontalChecks;
                order.resize(static_cast<std::size_t>(pcm.check_count));
                std::iota(order.begin(), order.end(), 0);
                std::rotate(order.begin(), order.begin() + member, order.end());
            }
            ldpc::SerialEnsembleOptions<T> options;
            options.bp.max_iterations = 6;
            options.bp.check_syndrome = true;
            options.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
            options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Auto;
            ldpc::PCM scalar_pcm = pcm, vector_pcm = pcm;
            Ensemble scalar(scalar_pcm, probabilities, members, options);
            Ensemble vector(vector_pcm, probabilities, members, options);
            scalar.set_backend_request("scalar");
            const auto decode = [&](Ensemble& ensemble) {
                std::tuple<std::vector<Bytes>, std::vector<int>, Bytes, std::vector<int>> out;
                auto& [corrections, iterations, converged, selected] = out;
                ensemble.batch_decode(shots, corrections, &iterations, &converged, &selected, count);
                return out;
            };
            const std::string label = std::string(lane_name<T>()) + " ensemble of " + std::to_string(count) + " on " +
                                      std::to_string(pcm.check_count) + " checks";
            expect(decode(scalar) == decode(vector), label + ": corrections, rounds, flags and choice");
            using Backend = ldpc::SerialEnsembleBackend;
            const bool neon = simd::horizontal_edge_backend() == ldpc::runtime::CpuSimdBackend::Neon;
            expect(scalar.counters().selected_backend == Backend::Scalar, label + ": the oracle runs an object");
            expect(vector.counters().selected_backend == (neon ? Backend::Neon : Backend::Avx2) &&
                       vector.counters().selected_vector_width == simd::horizontal_edge_vector_width_for<T>(),
                   label + ": the members do not run the edge object");
        }
    }
}

// ---------------------------------------------------------------------------
// The node lane of BpDecoder
// ---------------------------------------------------------------------------

// A layout built from prepared waves equals the one built from the order, at every width. At width 16 the rounds equal
// the serial order's, after each of five rounds and in two shots on one state.
void check_prepared_waves() {
    using ldpc::ensemble_simd::detail::NodeLaneLayout, ldpc::ensemble_simd::detail::build_node_lane_layout;
    const auto prepare = [](const ldpc::PCM& pcm, const std::vector<int>& order) {
        std::vector<int> levels;
        const int count = simd::horizontal_wave_count(pcm, order.data(), levels);
        ldpc::axis_layering::WaveDecomposition waves;
        ldpc::axis_layering::build_wave_decomposition_from_levels(order, levels, count, waves);
        return waves;
    };
    const auto fields = [](const NodeLaneLayout& layout) {
        return std::tie(layout.width, layout.wave_count, layout.tile_count, layout.slot_count, layout.max_tile_slots,
                        layout.slot_col, layout.slot_active, layout.tile_slot_begin, layout.tile_row,
                        layout.tile_degree, layout.wave_units);
    };
    std::mt19937 rng(6904);
    for (const int checks : {4, 15, 16, 17, 31, 32, 33, 65}) {
        const int bits = checks * 3;
        std::vector<std::vector<int>> rows(static_cast<std::size_t>(checks));
        for (int row = 0; row < checks; ++row) {
            for (int edge = 0; edge < row % 7; ++edge) at(rows, row).push_back((row * 3 + edge) % bits);
        }
        const ldpc::PCM pcm = ldpc_test::pcm_from_rows(bits, rows);
        std::vector<int> order(static_cast<std::size_t>(checks));
        std::iota(order.begin(), order.end(), 0);
        for (const bool shuffled : {false, true}) {
            if (shuffled) std::shuffle(order.begin(), order.end(), rng);
            const std::string label = "prepared waves of " + std::to_string(checks) + (shuffled ? " shuffled" : "");
            const auto waves = prepare(pcm, order);
            for (const int width : {1, 4, 8, 16, 32}) {
                NodeLaneLayout raw, prepared;
                build_node_lane_layout(checks, bits, pcm.csr_ptr.data(), pcm.csr_ind.data(), order.data(), width, raw);
                build_node_lane_layout(checks, bits, pcm.csr_ptr.data(), pcm.csr_ind.data(), waves, width, prepared);
                expect(fields(raw) == fields(prepared), label + ", width " + std::to_string(width));
            }
            if (!simd::horizontal_wave_runtime_available(16)) continue;
            const auto layout = simd::build_horizontal_wave_layout(pcm, waves, 16);
            const std::vector<float> priors = priors_of<float>(Priors::Mixed, bits);
            for (const Rule& rule : kDecoderRules) {
                auto oracle = make_decoder<ldpc::BpDecoder<float>>(pcm, priors, 5, rule, &order);
                oracle.set_serial_horizontal_wave_enabled(false);
                simd::HorizontalWaveGraphF32 graph;
                graph.check_count = checks;
                graph.bit_count = bits;
                graph.edge_count = pcm.edge_count;
                graph.csr_ptr = pcm.csr_ptr.data();
                graph.csr_ind = pcm.csr_ind.data();
                graph.channel_llrs = priors.data();
                graph.min_sum_offset = static_cast<float>(rule.offset);
                graph.min_sum_normalization = static_cast<float>(rule.normalization);
                graph.min_sum_clamp = static_cast<float>(rule.clamp);
                simd::HorizontalWaveStateF32 state;
                simd::horizontal_wave_prepare_state_f32(*layout, state);
                std::vector<float> posterior(priors.size()), messages(pcm.csr_ind.size());
                Bytes syndrome = alternating_syndrome(checks);
                syndrome[1] = 1U;  // The row of degree one.
                for (int shot = 0; shot < 2; ++shot) {
                    syndrome[2] ^= static_cast<std::uint8_t>(shot);
                    simd::horizontal_wave_begin_shot_f32(graph, *layout, syndrome.data(), state, posterior.data());
                    for (int round = 1; round <= 5; ++round) {
                        simd::horizontal_wave_round_f32(graph, *layout, state, posterior.data(),
                                                        ldpc::ensemble_simd::horizontal_node_lane_uses_avx2(true));
                        simd::horizontal_wave_export_messages_f32(graph, *layout, state, messages.data());
                        oracle.set_max_iterations(round);
                        oracle.decode(syndrome);
                        expect(same_bits(posterior, oracle.decoding_llrs) &&
                                   same_bits(messages, oracle.check_to_bit_messages()),
                               label + ", " + rule.name + ", shot " + std::to_string(shot) + ", round " +
                                   std::to_string(round));
                    }
                }
            }
        }
    }
    // Row 3 meets row 0, which is done when it starts, so it fits beside row 2 in the last tile of the wave before.
    const ldpc::PCM pcm = ldpc_test::pcm_from_rows(6, {{0, 1}, {2, 3}, {4, 5}, {0}});
    NodeLaneLayout layout;
    build_node_lane_layout(4, 6, pcm.csr_ptr.data(), pcm.csr_ind.data(), prepare(pcm, {0, 1, 2, 3}), 2, layout);
    expect(layout.wave_units == std::vector<int>({3, 1}) && layout.tile_row == std::vector<int>({0, 1, 2, 3}),
           "a row in the free lane of the wave before");
}

// On a graph with broad layers BpDecoder takes the node lane, NEON only by name. It keeps its messages in tiles, so
// `check_to_bit_messages` exports them.
void check_node_lane_messages() {
    const int width = simd::horizontal_wave_object_width();
    if (!simd::horizontal_wave_compiled(width) || !simd::horizontal_wave_runtime_available(width)) {
        std::printf("SKIP: no node-lane object of BpDecoder in this build or on this CPU\n");
        return;
    }
    const ldpc::PCM pcm = ldpc_test::pcm_where(256, 4096, [](int row, int bit) {
        const int first = (row - bit % 256 + 256) % 256;
        return first == 0 || first == 3 || first == 7;
    });
    const std::vector<float> priors = priors_of<float>(Priors::Mixed, pcm.bit_count);
    const bool neon = ldpc::ensemble_simd::horizontal_node_lane_backend() == ldpc::runtime::CpuSimdBackend::Neon;
    for (const Rule& rule : kDecoderRules) {
        for (const int rounds : {1, 2, 5}) {
            const auto decoder = [&] {
                const RuleIn<float> in(rule);
                return ldpc::BpDecoder<float>(pcm, ldpc::BpDecoder<float>::ChannelInput::from_llrs(priors), rounds,
                                              false, 1, in.offset, static_cast<float>(in.normalization), in.clamp, 0.0F,
                                              1.0F, 0.0F, nullptr, nullptr, BpSchedule::SerialHorizontalCheckwise,
                                              ldpc::BpCheckUpdate::MinSum, true, nullptr);
            };
            auto oracle = decoder(), candidate = decoder();
            oracle.set_serial_horizontal_wave_enabled(false);
            candidate.set_backend_request(neon ? "neon" : "auto");
            const std::string label = std::string("node lane, ") + rule.name + ", rounds " + std::to_string(rounds);
            expect(candidate.serial_horizontal_wave_active() && candidate.serial_horizontal_wave_width() == width,
                   label + ": declined, " + candidate.serial_horizontal_wave_decision().decline_reason);
            expect(!oracle.serial_horizontal_wave_active(), label + ": the oracle runs the node lane");
            expect(oracle.check_order() == candidate.check_order() && oracle.layer_count() == candidate.layer_count(),
                   label + ": both take one order");
            expect_same_decode(oracle, candidate, alternating_syndrome(pcm.check_count), label);
            std::vector<float> exported;
            candidate.export_serial_horizontal_wave_messages(exported);
            expect(same_bits(exported, oracle.check_to_bit_messages()), label + ": exported messages");
        }
    }
}

}  // namespace

int main() {
    check_prepared_waves();
    check_edge_rows();
    if (!simd::horizontal_edge_runtime_available()) {
        const int failed = ldpc_test::finish();
        std::printf("SKIP: no edge object in this build or on this CPU\n");
        return failed != 0 ? failed : 77;
    }
    std::printf("edge object %s, %d bytes\n", ldpc::runtime::backend_name(simd::horizontal_edge_backend()),
                simd::horizontal_edge_vector_bytes());
    check_workers();
    check_node_lane_messages();
    const auto check = [&]<typename T>(T) {
        check_flooding_round<T>();
        check_single_shot<T>(false);
        check_single_shot<T>(true);
        if constexpr (!std::is_integral_v<T>) {
            check_rows<T>();
            check_serial_rounds<T>();
            check_path_parallel<T>();
            check_flooding_rounds<T>();
        }
    };
    check(float{});
    check(double{});
    check(std::int16_t{});
    check(std::int8_t{});
    return ldpc_test::finish();
}
