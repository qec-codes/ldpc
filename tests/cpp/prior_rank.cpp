// prior_rank.cpp: the integer codes of the channel priors within a group of equal columns (bp_prior_rank.hpp).
//
// Unequal priors keep their order, equal priors share a code, and a prior of zero has code 0. Among all such codes the
// chosen ones have the least squared error. Reference: every increasing tuple of codes in a format of seven steps.

#include "support/check.hpp"

#include "ldpc/decoders/bp/shared/bp_prior_rank.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using ldpc_test::expect;

namespace {

// The codes of `llrs` on as many equal columns, in a format without fractional bits.
template <typename Code>
auto quantise(const std::vector<double>& llrs, int ceiling, std::vector<Code>& codes) {
    const int bits = static_cast<int>(llrs.size());
    std::vector<int> columns(llrs.size());
    std::iota(columns.begin(), columns.end(), 0);
    return ldpc::ensemble_simd::rank_preserving_quantize_priors<Code>(1, bits, {0, bits}, columns, llrs, 0,
                                                                      static_cast<Code>(ceiling), codes);
}

template <typename Code>
void check_least_error() {
    constexpr int kCeiling = 3;
    const std::vector<double> grid{-5.0, -1.1, -0.01, 0.0, 0.01, 1.1, 5.0};
    const auto clamped = [](double value) { return std::clamp(value, -double(kCeiling), double(kCeiling)); };
    // Every subset with zero, each value once or up to three times, and zero with either sign.
    for (unsigned subset = 0; subset < 256; ++subset) {
        if ((subset & 8U) == 0) continue;
        const bool repeat = subset >= 128;
        std::vector<double> values, llrs;
        std::vector<int> counts;
        for (std::size_t index = 0; index < grid.size(); ++index) {
            if ((subset >> index & 1U) == 0) continue;
            values.push_back(index == 3 && repeat ? -0.0 : grid[index]);
            counts.push_back(repeat ? 1 + static_cast<int>(index % 3) : 1);
            llrs.insert(llrs.begin(), static_cast<std::size_t>(counts.back()), values.back());
        }
        std::vector<Code> codes;
        const auto report = quantise(llrs, kCeiling, codes);

        double error = 0.0;
        std::uint64_t adjusted = 0;
        bool ordered = true;
        for (std::size_t bit = 0; bit < llrs.size(); ++bit) {
            const double target = clamped(llrs[bit]);
            error += (codes[bit] - target) * (codes[bit] - target);
            // The nearest code of a prior other than zero keeps its sign.
            int nearest = static_cast<int>(std::nearbyint(target));
            if (nearest == 0 && llrs[bit] != 0.0) nearest = llrs[bit] > 0.0 ? 1 : -1;
            adjusted += codes[bit] != nearest;
            ordered = ordered && (llrs[bit] != 0.0 || codes[bit] == 0);
            for (std::size_t other = 0; other < bit; ++other) {
                ordered = ordered && (llrs[bit] < llrs[other]) == (codes[bit] < codes[other]) &&
                          (llrs[bit] == llrs[other]) == (codes[bit] == codes[other]);
            }
        }
        double least = std::numeric_limits<double>::infinity();
        const std::function<void(std::size_t, int, double)> search = [&](std::size_t index, int previous, double sum) {
            if (index == values.size()) {
                least = std::min(least, sum);
                return;
            }
            for (int code = previous + 1; code <= kCeiling; ++code) {
                const double off = code - clamped(values[index]);
                if (values[index] != 0.0 || code == 0) search(index + 1, code, sum + counts[index] * off * off);
            }
        };
        search(0, -kCeiling - 1, 0.0);
        const std::string where = "subset " + std::to_string(subset);
        expect(ordered, where + ": the codes keep the order and zero");
        expect(std::abs(error - least) <= 1e-10, where + ": the least squared error");
        expect(report.adjusted_bits == adjusted, where + ": the count of the codes that moved");
    }
}

template <typename Code>
void check_refusal(const std::vector<double>& llrs, int ceiling, const std::string& text) {
    std::vector<Code> codes;
    const std::string message = ldpc_test::refusal([&] { quantise(llrs, ceiling, codes); });
    expect(text.empty() ? message.empty() : message.find(text) != std::string::npos, "the message is: " + message);
}

template <typename Code>
void check_format() {
    check_least_error<Code>();
    check_refusal<Code>({0.1, 0.2, 0.3}, 3, "");
    check_refusal<Code>({0.1, 0.2, 0.3}, 2, "cannot preserve an exact zero");
    check_refusal<Code>({0.1, 0.2, 0.3, 0.4}, 1, "cannot give every distinct channel prior");
    for (const int sign : {-1, 1}) {
        check_refusal<Code>({0.0, sign * 0.01, sign * 0.02, sign * 0.03}, 3, "");
        check_refusal<Code>({0.0, sign * 0.01, sign * 0.02, sign * 0.03, sign * 0.04}, 3,
                            "cannot preserve an exact zero");
    }
}

}  // namespace

int main() {
    check_format<std::int8_t>();
    check_format<std::int16_t>();
    check_format<std::int32_t>();
    return ldpc_test::finish();
}
