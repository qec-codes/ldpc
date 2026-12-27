// bp_row_summary.cpp: the summaries of a check row, kept by one update per message, against the row itself.
//
// RowSummary (bp/shared/bp_row_cache.hpp) keeps the three smallest magnitudes with their edges, and the parity of the
// signs. VerticalRowSummary (sector/shared/sector_vertical_cache.hpp) keeps the two smallest magnitudes and the parity.
//
// Reference: the magnitudes of the row in order, the later edge first among equal ones. An infinity and a NaN are no
// minimum. The message to an edge takes the first magnitude that comes from another edge.
//
// The rows are all rows of degree 1 to 4 over 1, -1 and 2, with every update and every pair of updates, and random rows
// of degree 1 to 64 with ties, zeros of both signs, infinities and NaN. The packed records of VerticalRowSummary are
// read back.

#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/decoders/bp/shared/bp_row_cache.hpp"
#include "ldpc/decoders/sector/shared/sector_vertical_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ldpc_test::at, ldpc_test::expect, ldpc_test::same_bits, ldpc_test::SplitMix64;

ldpc_test::Tally tally;

template <typename T>
constexpr T kNone = std::numeric_limits<T>::max();

// The magnitudes that can be a minimum, with their edges. -0.0 stays -0.0.
template <typename T>
std::vector<std::pair<T, int>> ordered(const std::vector<T>& row, int first_edge) {
    std::vector<std::pair<T, int>> order;
    for (int local = static_cast<int>(row.size()) - 1; local >= 0; --local) {
        const T magnitude = at(row, local) < T(0) ? -at(row, local) : at(row, local);
        if (magnitude <= kNone<T>) order.emplace_back(magnitude, first_edge + local);
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return order;
}

template <typename T>
bool parity(const std::vector<T>& row, bool syndrome) {
    for (const T value : row) syndrome ^= value <= T(0);
    return syndrome;
}

struct Rule {
    double offset, factor, clamp;
};
constexpr Rule kRules[] = {{0, 1, 0}, {0, 0.5, 2}, {0.25, 0.75, 0}, {0.5, 1, 8}};

// ---------------------------------------------------------------------------
// RowSummary
// ---------------------------------------------------------------------------

template <typename T>
class Kept {
  public:
    Kept(std::vector<T> row, int first_edge, bool syndrome)
        : row_(std::move(row)), first_edge_(first_edge), syndrome_(syndrome) {
        std::vector<int> edges;
        for (std::size_t local = 0; local < row_.size(); ++local) edges.push_back(first_edge + static_cast<int>(local));
        summary_ = ldpc::bp::build_row_summary_min3<T>(row_.data(), first_edge == 0 ? nullptr : edges.data(), degree(),
                                                       syndrome);
        check("a new summary");
    }

    // An equal value, a zero of the other sign too, is no update.
    void set(int local, T value) {
        const T old = at(row_, local);
        if (value == old) return;
        at(row_, local) = value;
        const int edge = first_edge_ + local, known = summary_.known;
        const bool held = edge == summary_.min1_edge || edge == summary_.min2_edge || edge == summary_.min3_edge;
        const bool rebuild = ldpc::bp::update_row_summary_min3<T>(summary_, edge, old, value);
        expect(held || known < 2 || !rebuild, "an edge that holds no minimum asks for no rebuild");
        if (rebuild) ldpc::bp::refresh_row_summary_minima_min3<T>(summary_, row_.data(), degree(), first_edge_);
        tally(rebuild ? "rebuilt" : "updated in place");
        check(rebuild ? "a rebuilt summary" : "an updated summary");
    }

  private:
    int degree() const { return static_cast<int>(row_.size()); }

    void check(const char* what) const {
        const std::string where = std::string(what) + " of " + std::to_string(row_.size()) + " edges: ";
        const auto order = ordered(row_, first_edge_);
        const int count = static_cast<int>(order.size());
        expect(summary_.known >= std::min(2, count) && summary_.known <= std::min(3, count), where + "known minima");
        expect(summary_.sign_parity == parity(row_, syndrome_) && summary_.degree == degree(), where + "parity");
        const std::pair<T, int> slots[] = {{summary_.min1_abs, summary_.min1_edge},
                                           {summary_.min2_abs, summary_.min2_edge},
                                           {summary_.min3_abs, summary_.min3_edge}};
        const auto nth = [&](int place) { return place < count ? at(order, place) : std::pair(kNone<T>, -1); };
        for (int place = 0; place < 3; ++place) {
            const auto expected = place < summary_.known ? nth(place) : std::pair(kNone<T>, -1);
            expect(same_bits(slots[place].first, expected.first) && slots[place].second == expected.second,
                   where + "minimum " + std::to_string(place + 1));
        }

        const Rule& rule = kRules[static_cast<std::size_t>(first_edge_) % std::size(kRules)];
        const auto offset = static_cast<T>(rule.offset), factor = static_cast<T>(rule.factor);
        const auto clamp = static_cast<T>(rule.clamp);
        const T bound = ldpc::bp::message_bound<T>(degree());
        for (int local = 0; local < degree(); ++local) {
            const int edge = first_edge_ + local;
            const bool own = nth(0).second == edge;
            T magnitude = own && degree() == 1 ? ldpc::bp::degree_one_min_sum_magnitude<T>() : nth(own ? 1 : 0).first;
            magnitude = std::min(magnitude, bound);
            if (offset > T(0)) magnitude = std::max(magnitude - offset, T(0));
            magnitude *= factor;
            if (clamp > T(0)) magnitude = std::min(magnitude, clamp);
            const T value = at(row_, local);
            const T expected = parity(row_, syndrome_) != (value <= T(0)) ? -magnitude : magnitude;
            expect(same_bits(ldpc::bp::message_from_summary<T>(summary_, edge, value, offset, factor, clamp, bound),
                             expected),
                   where + "the message to edge " + std::to_string(local));
        }
        if (count > 1 && nth(0).first == nth(1).first) tally("tie of the two smallest");
        if (count > 0 && nth(0).first == T(0) && std::signbit(nth(0).first)) tally("smallest is -0.0");
    }

    std::vector<T> row_;
    int first_edge_;
    bool syndrome_;
    ldpc::bp::RowSummary<T> summary_;
};

template <typename T>
void every_small_row() {
    constexpr T kValues[] = {1, -1, 2};
    int rows = 1;
    for (int degree = 1; degree <= 4; ++degree) {
        rows *= 3;
        for (int code = 0; code < rows; ++code) {
            std::vector<T> row;
            for (int rest = code; static_cast<int>(row.size()) < degree; rest /= 3) row.push_back(kValues[rest % 3]);
            const Kept<T> start(row, degree - 1, code % 2 == 1);
            for (int first = 0; first < 3 * degree; ++first) {
                Kept<T> once = start;
                once.set(first / 3, kValues[first % 3]);
                for (int second = 0; second < 3 * degree; ++second) {
                    Kept<T> twice = once;
                    twice.set(second / 3, kValues[second % 3]);
                }
            }
        }
    }
}

template <typename T>
T draw(SplitMix64& random) {
    constexpr double kMagnitudes[] = {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 8};
    const std::uint64_t kind = random.bounded(100);
    const T magnitude = kind == 0   ? std::numeric_limits<T>::quiet_NaN()
                        : kind == 1 ? std::numeric_limits<T>::infinity()
                                    : static_cast<T>(kMagnitudes[random.bounded(std::size(kMagnitudes))]);
    return random.bounded(2) == 0 ? magnitude : -magnitude;
}

template <typename T>
void random_rows(SplitMix64& random) {
    for (const int degree : {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 42, 64}) {
        for (int trial = 0; trial < 60; ++trial) {
            std::vector<T> row;
            for (int edge = 0; edge < degree; ++edge) row.push_back(draw<T>(random));
            Kept<T> kept(row, static_cast<int>(random.bounded(4096)), trial % 2 == 0);
            for (int step = 0; step < 60; ++step) {
                kept.set(static_cast<int>(random.bounded(static_cast<std::size_t>(degree))), draw<T>(random));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VerticalRowSummary
// ---------------------------------------------------------------------------

template <typename Code>
void check_record(const auto& summary, const std::string& where) {
    using Codec = ldpc::sector_detail::VerticalCacheCodec<Code>;
    const auto back = Codec::unpack(Codec::pack(summary));
    expect(back.low == summary.low && back.second == summary.second && back.parity == summary.parity,
           where + ": the packed record");
}

// Codes of `Code` up to 127, or its floating-point values. The magnitudes of equal edges count apart.
template <typename Code>
void sector_rows(SplitMix64& random, const std::string& where) {
    constexpr bool kInteger = std::is_integral_v<Code>;
    using Wide = std::conditional_t<kInteger, int, Code>;
    using Summary = ldpc::sector_detail::VerticalRowSummary<Wide>;
    const auto value = [&] {
        if constexpr (kInteger) return static_cast<int>(random.bounded(9)) - 4;
        else return draw<Code>(random);
    };
    const auto summed = [](const std::vector<Wide>& row) {
        std::vector<Wide> magnitudes{kNone<Wide>, kNone<Wide>};
        for (const Wide entry : row) {
            if (std::abs(entry) <= kNone<Wide>) magnitudes.push_back(std::abs(entry));
        }
        std::sort(magnitudes.begin(), magnitudes.end());
        return Summary{magnitudes[0], magnitudes[1], parity(row, false) ? 1U : 0U};
    };
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<Wide> row(1U + random.bounded(8));
        for (Wide& entry : row) entry = value();
        Summary kept = summed(row);
        for (int step = 0; step < 20; ++step) {
            const std::size_t edge = random.bounded(row.size());
            const Wide old = row[edge];
            row[edge] = value();
            const Summary before = kept;
            const bool updated = ldpc::sector_detail::replace_vertical_incoming<Wide>(
                kept, std::abs(old), old <= Wide(0), std::abs(row[edge]), row[edge] <= Wide(0));
            const bool moved = std::abs(old) != std::abs(row[edge]);
            expect(updated == !(moved && (std::abs(old) == before.low || std::abs(old) == before.second)),
                   where + ": a minimum that moves asks for the row");
            const Summary expected = summed(row);
            if (!updated) kept = expected;
            expect(kept.low == expected.low && kept.second == expected.second && kept.parity == expected.parity,
                   where + ": the kept summary");
            check_record<Code>(kept, where);
            tally(where + (updated ? ", updated" : ", asked for the row"));
        }
    }
}

template <typename Code>
void every_record(const std::string& where) {
    std::vector<int> codes{kNone<int>};
    for (int code = 0; code <= std::numeric_limits<Code>::max(); code += code < 130 ? 1 : 4079) codes.push_back(code);
    codes.push_back(std::numeric_limits<Code>::max());
    for (const int low : codes) {
        for (const int second : codes) {
            for (const unsigned sign : {0U, 1U}) {
                check_record<Code>(ldpc::sector_detail::VerticalRowSummary<int>{low, second, sign}, where);
            }
        }
    }
}

}  // namespace

int main() {
    SplitMix64 random(0x5DEECE66D1D6B5ULL);
    every_small_row<float>();
    random_rows<float>(random);
    random_rows<double>(random);
    sector_rows<std::int8_t>(random, "int8");
    sector_rows<std::int16_t>(random, "int16");
    sector_rows<float>(random, "float");
    sector_rows<double>(random, "double");
    every_record<std::int8_t>("int8");
    every_record<std::int16_t>("int16");

    tally.expect_met({"rebuilt", "updated in place", "tie of the two smallest", "smallest is -0.0", "int8, updated",
                      "int8, asked for the row", "double, updated", "double, asked for the row"});
    return ldpc_test::finish();
}
