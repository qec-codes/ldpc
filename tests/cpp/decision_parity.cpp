// decision_parity.cpp: the test H x = s that ends a belief propagation decode, in every form that the decoders use.
//
// Reference: the parity of each row, bit by bit, of the scalar decision on each posterior. The strict rule decides one
// at zero and below; flooding's rule also does so just above zero. A NaN decides zero under the strict rule.
//
//   1. The decisions of sixteen posteriors at once, for every message type.
//   2. The test over decided bits, over posteriors by rows and by columns, with the rows in another order, without the
//      columns, and on more rows than the test by columns takes; the first, a middle or the last row may be the only
//      one that fails.
//   3. Flooding tests while it runs the next round. It publishes what a scalar decoder without tests has after as many
//      rounds, at the first tested round that solves the syndrome or else at the last.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/bp_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using ldpc_test::at, ldpc_test::expect;
using namespace ldpc::bp_detail;
using Bytes = std::vector<std::uint8_t>;

namespace {

// Sizes near the limit of int.
constexpr int kMost = std::numeric_limits<int>::max();
static_assert(probe_edge_budget(0) == 1 && probe_edge_budget(9) == 2 && probe_edge_budget(kMost) == kMost / 8 + 1);
static_assert(fold_block_end(kMost) == kMost - 15 && fold_block_end(kMost - 15) == kMost - 15);

template <DecisionRule kRule, typename P>
std::uint8_t decision(P value) {
    if constexpr (kRule == DecisionRule::Tolerance) return ldpc::bp::hard_decision_from_llr(value);
    return value <= P{0} ? 1U : 0U;
}

// The values where a rule turns, and `extra` random ones.
template <typename P>
std::vector<P> posterior_values(std::mt19937_64& rng, int extra) {
    using Limits = std::numeric_limits<P>;
    std::vector<P> values{P{0}, P{1}, static_cast<P>(-1), Limits::max(), Limits::lowest()};
    if constexpr (std::is_floating_point_v<P>) {
        const P edge = ldpc::bp::llr_zero_tolerance<P>();
        for (const P value : {-P{0}, Limits::denorm_min(), edge / 2, edge, std::nextafter(edge, P{1}), -edge,
                              Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN(),
                              std::copysign(Limits::quiet_NaN(), P{-1})}) {
            values.push_back(value);
        }
    }
    for (int each = 0; each < extra; ++each) values.push_back(static_cast<P>(static_cast<int>(rng() % 200U) - 100));
    return values;
}

template <DecisionRule kRule, typename P>
void check_masks(std::mt19937_64& rng) {
    const auto values = posterior_values<P>(rng, 8);
    for (int trial = 0; trial < 2000; ++trial) {
        P sixteen[16];
        unsigned want = 0;
        for (unsigned lane = 0; lane < 16U; ++lane) {
            sixteen[lane] = values[rng() % values.size()];
            want |= static_cast<unsigned>(decision<kRule>(sixteen[lane])) << lane;
        }
        expect(decision_mask16<kRule>(sixteen) == want, "the decisions of sixteen posteriors");
    }
}

struct Matrix {
    ldpc::PCM natural, permuted;
    std::vector<int> order;

    Matrix(ldpc::PCM pcm, std::mt19937_64& rng) : natural(std::move(pcm)) {
        std::vector<std::vector<int>> rows;
        order.resize(static_cast<std::size_t>(natural.check_count));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (const int row : order) {
            rows.emplace_back(natural.csr_ind.begin() + at(natural.csr_ptr, row),
                              natural.csr_ind.begin() + at(natural.csr_ptr, row + 1));
        }
        permuted = ldpc_test::pcm_from_rows(natural.bit_count, rows);
        natural.ensure_csc();
    }
};

struct Counts {
    int solved = 0, unsolved = 0;
};

// `which`: the row whose syndrome is wrong, by its place: none, the first, any or the last.
template <DecisionRule kRule, typename P>
void check_forms(const Matrix& matrix, std::mt19937_64& rng, double ones, unsigned which, Counts& counts) {
    const ldpc::PCM& pcm = matrix.natural;
    const int checks = pcm.check_count, bits = pcm.bit_count;
    static const auto values = posterior_values<P>(rng, 20);
    std::bernoulli_distribution one(ones);
    std::vector<P> posterior(static_cast<std::size_t>(bits));
    Bytes decided(posterior.size());
    for (std::size_t bit = 0; bit < decided.size(); ++bit) {
        const bool want = one(rng);
        do posterior[bit] = values[rng() % values.size()];
        while (decision<kRule>(posterior[bit]) != want);
        decided[bit] = want;
    }
    Bytes syndrome = ldpc_test::syndrome_of(pcm, decided);
    if (which != 0U) syndrome[which == 1U ? 0 : which == 2U ? rng() % syndrome.size() : syndrome.size() - 1] ^= 1U;
    const bool solved = which == 0U;
    ++(solved ? counts.solved : counts.unsolved);

    Bytes permuted_syndrome, parity(syndrome.size(), 0xa5U);
    for (const int row : matrix.order) permuted_syndrome.push_back(at(syndrome, row));
    const auto by_columns = [&](const ldpc::PCM& rows, const Bytes& target, const int* order, bool columns) {
        return probe_fold_rows_match<kRule>(rows.csr_ptr.data(), rows.csr_ind.data(), checks, bits, target.data(),
                                            posterior.data(), columns ? pcm.csc_ptr.data() : nullptr,
                                            pcm.csc_ind.data(), order);
    };
    expect(sparse_decision_rows_match(pcm.csc_ptr.data(), pcm.csc_ind.data(), decided.data(), decided.size(),
                                      syndrome.data(), syndrome.size(), parity.data()) == solved,
           "decided bits");
    expect(gathered_rows_match<kRule>(pcm.csr_ptr.data(), pcm.csr_ind.data(), checks, syndrome.data(),
                                      posterior.data()) == solved,
           "posteriors by rows");
    expect(by_columns(pcm, syndrome, nullptr, true) == solved, "posteriors by columns");
    expect(by_columns(matrix.permuted, permuted_syndrome, matrix.order.data(), true) == solved, "rows in another order");
    expect(by_columns(pcm, syndrome, nullptr, false) == solved, "a matrix without columns");
}

void check_tests() {
    std::mt19937_64 rng(0x5EED2026);
    Counts counts;
    const auto every_type = [&](const Matrix& matrix, double ones, unsigned which) {
        using enum DecisionRule;
        check_forms<Strict, float>(matrix, rng, ones, which, counts);
        check_forms<Strict, double>(matrix, rng, ones, which, counts);
        check_forms<Strict, std::int32_t>(matrix, rng, ones, which, counts);
        check_forms<Strict, std::int16_t>(matrix, rng, ones, which, counts);
        check_forms<Strict, std::int8_t>(matrix, rng, ones, which, counts);
        check_forms<Tolerance, float>(matrix, rng, ones, which, counts);
        check_forms<Tolerance, double>(matrix, rng, ones, which, counts);
    };
    for (unsigned trial = 0; trial < 3000U; ++trial) {
        const Matrix matrix(ldpc_test::random_pcm(rng, 1 + static_cast<int>(rng() % 300U),
                                                  1 + static_cast<int>(rng() % 700U), static_cast<int>(rng() % 24U)),
                            rng);
        every_type(matrix, std::vector{0.0, 0.01, 0.1, 0.5, 1.0}[trial % 5U], trial / 5U % 4U);
    }
    const int rows = kProbeFoldRowsMax + 9;
    const Matrix chain(ldpc_test::layered_pcm(1, rows, 2), rng);
    for (const unsigned which : {0U, 1U, 2U, 3U}) every_type(chain, 0.1, which);
    expect(counts.solved > 1000 && counts.unsolved > 1000, "both answers");
}

template <typename T>
std::unique_ptr<ldpc::BpDecoder<T>> flooding(const ldpc::PCM& pcm, const std::vector<T>& priors, int rounds, bool test,
                                             int interval, T offset, T factor, ldpc::BpSchedule schedule) {
    return std::make_unique<ldpc::BpDecoder<T>>(pcm, ldpc::BpDecoder<T>::ChannelInput::from_llrs(priors), rounds, test,
                                                interval, offset, factor, T(0), T(0), T(1), T(0), nullptr, nullptr,
                                                schedule, ldpc::BpCheckUpdate::MinSum);
}

template <typename T>
Counts check_flooding(const ldpc::PCM& pcm, const std::vector<T>& priors, const std::vector<Bytes>& syndromes,
                      int rounds, T offset, T factor) {
    Counts counts;
    for (const auto schedule : {ldpc::BpSchedule::SingleScanFlooding, ldpc::BpSchedule::Flooding}) {
        for (const auto& [test, interval] : {std::pair{true, 1}, {true, 3}, {false, 1}}) {
            const auto decoder = flooding<T>(pcm, priors, rounds, test, interval, offset, factor, schedule);
            const auto untested = flooding<T>(pcm, priors, rounds, false, 1, offset, factor, schedule);
            untested->set_backend_request("scalar");
            for (const Bytes& syndrome : syndromes) {
                int round = 0;
                bool solved = false;
                while (!solved && round < rounds) {
                    untested->set_max_iterations(++round);
                    untested->decode(syndrome);
                    solved = test && (round == rounds || round % interval == 0) &&
                             ldpc_test::syndrome_of(pcm, untested->decoding) == syndrome;
                }
                decoder->decode(syndrome);
                ++(solved ? counts.solved : counts.unsolved);
                expect(decoder->iterations_run == round && decoder->last_syndrome_satisfied == solved &&
                           decoder->decoding == untested->decoding &&
                           decoder->decoding_llrs == untested->decoding_llrs,
                       "flooding stops at the first tested round that solves the syndrome");
            }
        }
    }
    return counts;
}

// Every four neighbouring columns share twelve rows, so that long rows hold runs of columns. BP solves no shot of such a
// code here.
ldpc::PCM blocks_of_four(int checks, int bits, std::mt19937_64& rng) {
    std::vector<int> chosen(static_cast<std::size_t>(checks));
    std::iota(chosen.begin(), chosen.end(), 0);
    std::vector<std::vector<int>> rows(chosen.size());
    for (int bit = 0; bit < bits; ++bit) {
        if (bit % 4 == 0) std::shuffle(chosen.begin(), chosen.end(), rng);
        for (std::size_t k = 0; k < 12U; ++k) rows[static_cast<std::size_t>(chosen[k])].push_back(bit);
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

template <typename T>
void check_rounds() {
    std::mt19937_64 rng(41U);
    for (unsigned trial = 0; trial < 8U; ++trial) {
        const int checks = 20 + 15 * static_cast<int>(trial), bits = checks + 40;
        const bool blocks = trial % 3U == 2U;
        const auto pcm = blocks ? blocks_of_four(checks, bits, rng) : ldpc_test::weight_three_pcm(checks, bits, trial);
        std::uniform_real_distribution<double> prior(0.01, 0.1);
        std::vector<T> priors(static_cast<std::size_t>(bits));
        for (T& llr : priors) {
            const double p = prior(rng);
            llr = static_cast<T>(std::log((1.0 - p) / p));
        }
        const auto syndromes = ldpc_test::nonzero_syndromes(pcm, 12, 0.08, trial);
        const auto counts = check_flooding<T>(pcm, priors, syndromes, 12, T(0), trial % 2U == 0U ? T(1) : T(0.75));
        expect((blocks || counts.solved > 0) && counts.unsolved > 0, "both answers of a code");

        // An offset above every message leaves the priors: the first round's decision is theirs.
        const auto values = posterior_values<T>(rng, 0);
        Bytes decided;
        for (T& llr : priors) {
            do llr = values[rng() % values.size()];
            while (!std::isfinite(llr) || std::abs(llr) > T(1));
            decided.push_back(decision<DecisionRule::Tolerance>(llr));
        }
        const Bytes solved = ldpc_test::syndrome_of(pcm, decided);
        Bytes unsolved = solved;
        unsolved[rng() % unsolved.size()] ^= 1U;
        const auto edges = check_flooding<T>(pcm, priors, {solved, unsolved}, 4, T(1000), T(1));
        expect(edges.solved == 4 && edges.unsolved == 8, "the decisions at the edge of the rule");
    }
}

}  // namespace

int main() {
    std::mt19937_64 rng(1U);
    using enum DecisionRule;
    check_masks<Strict, float>(rng);
    check_masks<Strict, double>(rng);
    check_masks<Strict, std::int32_t>(rng);
    check_masks<Strict, std::int16_t>(rng);
    check_masks<Strict, std::int8_t>(rng);
    check_masks<Tolerance, float>(rng);
    check_masks<Tolerance, double>(rng);
    check_tests();
    check_rounds<float>();
    check_rounds<double>();
    return ldpc_test::finish();
}
