// osd_solver_parity.cpp: OSD-0 and its refinement against a plain elimination of the whole matrix.
//
//   1. OSD-0, decision for decision: every pivot with its rows and its column, the rank, the back-substitution, the
//      flag, the correction and its logical bits. The matrices are every one from 1x1 to 3x4 and 4x3 with every
//      syndrome; random ones with empty rows and columns, of low rank, longer than a word and a block of words; and
//      those without rows, columns or entries. The LLRs fall, rise, tie, hold both zeros or are random. One decoder
//      takes a long stream of shots, through each of its entries.
//   2. The refinement: the columns that it closes, the witness of each and the correction after its moves, for every
//      way in which it selects the columns; in a batch on a team, and after a change of the channel.
//   3. The least LLR of a block of columns, in its vector form.
//
// LDPC_OSD_TRACE compiles the trace and the counters of the paths into this program only.

#define LDPC_OSD_TRACE 1
#include "ldpc/decoders/osd/osd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_osd_decoder.hpp"

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/lsd_refine_reference.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using ldpc_test::at, ldpc_test::expect;
using Bytes = std::vector<std::uint8_t>;
using Witnesses = ldpc_reference::Witnesses;
namespace trace = ldpc::gf2_row_trace;

// A friend of the decoder: how it selects and what it closes.
struct ldpc::OsdRefineTestAccess {
    // The columns whose LLRs give the first threshold of the selection.
    template <typename T>
    static std::vector<std::size_t> sample_columns(std::size_t bits) {
        const auto samples = OsdDecoder<T>::kRefineSampleRoots * static_cast<std::size_t>(std::sqrt(double(bits)));
        const std::uint64_t step = (static_cast<std::uint64_t>(bits) << 32) / samples;
        std::vector<std::size_t> columns;
        for (std::size_t each = 0; each < samples; ++each) columns.push_back(each * step >> 32);
        return columns;
    }
    // The witnesses of the last solve, each with its closed column first.
    template <typename T>
    static Witnesses witnesses(const OsdDecoder<T>& decoder) {
        Witnesses out;
        std::size_t begin = 0;
        for (const std::size_t end : decoder.refine_->end) {
            out.emplace_back(decoder.refine_->bits.data() + begin, decoder.refine_->bits.data() + end);
            begin = end;
        }
        return out;
    }
};

namespace {

// Oracle: the elimination on bytes. The pivot row is the first one left whose target is one and that has an entry, or
// else the first one with an entry; its column has the least LLR, and the lowest index of equal ones.
template <typename T>
struct PlainElimination {
    std::vector<long long> events;
    std::vector<int> pivots;
    Bytes solution;
    bool satisfied = true;

    PlainElimination(const ldpc::PCM& pcm, Bytes target, const std::vector<T>& llrs)
        : solution(static_cast<std::size_t>(pcm.bit_count)) {
        const std::size_t checks = target.size(), bits = solution.size();
        std::vector<Bytes> rows(checks, Bytes(bits));
        for (std::size_t row = 0; row < checks; ++row) {
            for (int edge = pcm.csr_ptr[row]; edge < pcm.csr_ptr[row + 1]; ++edge) {
                at(rows[row], at(pcm.csr_ind, edge)) = 1;
            }
        }
        const auto open = [&](std::size_t front) {
            return std::find(target.begin() + static_cast<std::ptrdiff_t>(front), target.end(), 1) != target.end();
        };
        for (std::size_t front = 0; front < checks && open(front); ++front) {
            std::size_t found = checks, column = bits;
            for (const bool ones : {true, false}) {
                for (std::size_t row = front; row < checks && column == bits; ++row) {
                    if (ones && target[row] == 0U) continue;
                    for (std::size_t bit = 0; bit < bits; ++bit) {
                        if (rows[row][bit] != 0U && (column == bits || llrs[bit] < llrs[column])) column = bit;
                    }
                    found = row;
                }
            }
            if (column == bits) break;
            event(trace::kPivot, front, found, column);
            std::swap(rows[front], rows[found]);
            std::swap(target[front], target[found]);
            for (std::size_t row = front + 1; row < checks; ++row) {
                if (rows[row][column] == 0U) continue;
                for (std::size_t bit = 0; bit < bits; ++bit) rows[row][bit] ^= rows[front][bit];
                target[row] ^= target[front];
            }
            pivots.push_back(static_cast<int>(column));
        }
        satisfied = !open(pivots.size());
        event(trace::kRank, pivots.size());
        for (std::size_t row = pivots.size(); row-- > 0;) {
            std::uint8_t value = target[row];
            for (std::size_t bit = 0; bit < bits; ++bit) {
                if (rows[row][bit] != 0U) value ^= solution[bit];
            }
            at(solution, pivots[row]) = value;
            event(trace::kBackSub, row, pivots[row], value);
        }
    }

private:
    template <typename... Values>
    void event(Values... values) {
        (events.push_back(static_cast<long long>(values)), ...);
    }
};

// Oracle: of the 4 x `count` columns that are no pivot and have the least LLRs, in that order, each one that is a sum
// of the pivots and of the columns taken before it is closed, and is its own witness with that sum; any other is taken
// as a pivot. It ends after `count` closed columns.
template <typename T>
Witnesses plain_witnesses(const ldpc::PCM& pcm, std::vector<int> pivots, const std::vector<T>& llrs, int count) {
    std::vector<std::pair<T, int>> open;
    for (int bit = 0; bit < pcm.bit_count; ++bit) {
        if (std::find(pivots.begin(), pivots.end(), bit) == pivots.end()) open.emplace_back(at(llrs, bit), bit);
    }
    std::sort(open.begin(), open.end());
    open.resize(std::min(open.size(), static_cast<std::size_t>(4 * count)));

    // A sum of columns with the check of its first one, which every later sum has at zero.
    struct Sum {
        Bytes checks, columns;
        std::size_t lead = 0;
    };
    std::vector<Sum> basis;
    const auto reduce = [&](int column) {
        Sum sum{Bytes(static_cast<std::size_t>(pcm.check_count)), Bytes(llrs.size())};
        at(sum.columns, column) = 1;
        for (int edge = at(pcm.csc_ptr, column); edge < at(pcm.csc_ptr, column + 1); ++edge) {
            at(sum.checks, at(pcm.csc_ind, edge)) = 1;
        }
        for (const Sum& other : basis) {
            if (sum.checks[other.lead] == 0U) continue;
            for (std::size_t check = 0; check < sum.checks.size(); ++check) sum.checks[check] ^= other.checks[check];
            for (std::size_t bit = 0; bit < llrs.size(); ++bit) sum.columns[bit] ^= other.columns[bit];
        }
        sum.lead = static_cast<std::size_t>(std::find(sum.checks.begin(), sum.checks.end(), 1) - sum.checks.begin());
        return sum;
    };
    for (const int pivot : pivots) basis.push_back(reduce(pivot));
    Witnesses out;
    for (const auto& [llr, column] : open) {
        if (out.size() == static_cast<std::size_t>(count)) break;
        Sum sum = reduce(column);
        if (sum.lead < sum.checks.size()) {
            basis.push_back(std::move(sum));
            continue;
        }
        out.push_back({column});
        for (int bit = 0; bit < pcm.bit_count; ++bit) {
            if (bit != column && at(sum.columns, bit) != 0U) out.back().push_back(bit);
        }
    }
    return out;
}

// LLRs of a kind: falling, rising, equal, both zeros, near the least number, three levels; then random ones.
template <typename T>
std::vector<T> make_llrs(int bits, unsigned kind, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> value(-4.0, 4.0);
    constexpr T kTiny = std::numeric_limits<T>::denorm_min();
    std::vector<T> llrs;
    for (int bit = 0; bit < bits; ++bit) {
        const T choice[] = {static_cast<T>(bits - bit), static_cast<T>(bit + 1), T(1.5), bit % 2 == 0 ? T(0) : -T(0),
                            bit % 3 == 0 ? kTiny : -kTiny, static_cast<T>(bit % 3 - 1)};
        llrs.push_back(kind < 6U ? choice[kind] : static_cast<T>(value(rng)));
    }
    return llrs;
}

template <typename T>
class Stream {
public:
    Stream(const ldpc::PCM& pcm, std::string name)
        : pcm_(pcm), name_(std::move(name)), decoder_(pcm),
          logicals_(ldpc_test::pcm_where(2, pcm.bit_count, [](int row, int bit) { return bit % 3 == row; })) {
        if (pcm.bit_count == 0) return;
        decoder_.set_logical_observables(logicals_, true);
        std::vector<T> probabilities;
        for (int bit = 0; bit < pcm.bit_count; ++bit) {
            probabilities.push_back(static_cast<T>(0.01 + 0.02 * (bit * 7 % 11)));
            channel_.push_back(ldpc::channel_detail::bsc_prob_to_llr_prevalidated<T>(probabilities.back()));
        }
        decoder_.set_channel_probs(probabilities);
    }

    void shot(const Bytes& syndrome, const std::vector<T>& llrs) {
        // Each entry in turn: the LLRs of the call or of the channel, corrections or logical bits.
        const bool stored = !channel_.empty() && calls_ % 5U == 2U, logical = !channel_.empty() && calls_ % 3U == 1U;
        ++calls_;
        const PlainElimination<T> plain(pcm_, syndrome, stored ? channel_ : llrs);
        std::vector<long long> events;
        decoder_.set_trace_sink(&events);
        const Bytes out = logical && stored ? decoder_.decode_logical(syndrome)
                          : logical         ? decoder_.solve_logical(syndrome, llrs)
                          : stored          ? decoder_.decode(syndrome)
                                            : decoder_.solve(syndrome, llrs);
        decoder_.set_trace_sink(nullptr);
        expect(events == plain.events && decoder_.last_satisfied() == plain.satisfied, name_ + ": the decisions");
        const Bytes row = logical ? ldpc_test::syndrome_of(logicals_, plain.solution) : plain.solution;
        expect(out == row, name_ + ": the row");
        expect((ldpc_test::syndrome_of(pcm_, plain.solution) == syndrome) == plain.satisfied, name_ + ": H x = s");
    }

    void random_shots(std::mt19937_64& rng, unsigned shots) {
        for (unsigned each = 0; each < shots; ++each) {
            shot(ldpc_test::random_syndrome(rng, pcm_.check_count, 1 + static_cast<int>(rng() % 20U)),
                 make_llrs<T>(pcm_.bit_count, each % 12U, rng));
        }
    }

private:
    const ldpc::PCM pcm_;
    const std::string name_;
    ldpc::OsdDecoder<T> decoder_;
    const ldpc::PCM logicals_;
    std::vector<T> channel_;
    unsigned calls_ = 0;
};

template <typename T>
void check_small(int checks, int bits) {
    std::mt19937_64 rng(1U);
    for (std::uint32_t pattern = 0; pattern < 1U << (checks * bits); ++pattern) {
        Stream<T> stream(ldpc_test::dense_pattern(checks, bits, pattern),
                         std::to_string(checks) + " x " + std::to_string(bits) + ", number " + std::to_string(pattern));
        for (std::uint32_t target = 0; target < 1U << checks; ++target) {
            Bytes syndrome;
            for (int check = 0; check < checks; ++check) syndrome.push_back(target >> check & 1U);
            for (unsigned kind = 0; kind < 4U; ++kind) stream.shot(syndrome, make_llrs<T>(bits, kind, rng));
        }
    }
}

template <typename T>
void check_random() {
    std::mt19937_64 rng(0x05D012E5U);
    struct Shape {
        int checks, bits, most, matrices;
        unsigned shots;
    };
    for (const auto& [checks, bits, most, matrices, shots] :
         {Shape{0, 5, 1, 1, 8}, {4, 0, 1, 1, 40}, {0, 0, 1, 1, 8}, {6, 70, 0, 1, 40}, {9, 7, 3, 40, 24},
          {17, 65, 4, 40, 24}, {65, 63, 5, 40, 24}, {129, 96, 6, 40, 24}, {40, 200, 5, 40, 24}, {130, 300, 6, 40, 24},
          {120, 400, 90, 8, 24}, {48, 9000, 7, 1, 36}, {90, 8300, 40, 1, 36}}) {
        for (int matrix = 0; matrix < matrices; ++matrix) {
            Stream<T>(ldpc_test::random_pcm(rng, checks, bits, most),
                      std::to_string(checks) + " x " + std::to_string(bits))
                .random_shots(rng, shots);
        }
    }
}

// ---------------------------------------------------------------------------
// The refinement
// ---------------------------------------------------------------------------

struct Refined {
    int moved = 0, unsatisfied = 0;
};

template <typename T>
class Refinement {
public:
    Refinement(ldpc::PCM pcm, int count, std::mt19937_64& rng) : pcm_(std::move(pcm)), count_(count), decoder_(make()) {
        pcm_.ensure_csc();
        set_channel(rng);
    }

    void set_channel(std::mt19937_64& rng) {
        std::vector<T> probabilities;
        channel_.clear();
        for (int bit = 0; bit < pcm_.bit_count; ++bit) {
            probabilities.push_back(static_cast<T>(0.001 * static_cast<double>(1U + rng() % 150U)));
            channel_.push_back(ldpc::channel_detail::bsc_prob_to_llr_prevalidated<T>(probabilities.back()));
        }
        weights_ = ldpc::channel_detail::fixed_prior_weights_from_probs<T>(probabilities);
        decoder_.set_channel_probs(probabilities);
    }

    Bytes reference(const Bytes& syndrome, const std::vector<T>& llrs, Witnesses* witnesses, Refined& counts) const {
        const PlainElimination<T> plain(pcm_, syndrome, llrs);
        if (!plain.satisfied) {
            ++counts.unsatisfied;
            return plain.solution;
        }
        const Witnesses closed = plain_witnesses<T>(pcm_, plain.pivots, llrs, count_);
        if (witnesses != nullptr) *witnesses = closed;
        const Bytes out = ldpc_reference::refine_reference(plain.solution, {closed}, weights_);
        counts.moved += out != plain.solution;
        return out;
    }

    void shot(const Bytes& syndrome, const std::vector<T>& llrs, Refined& counts) {
        Witnesses want;
        const int unsatisfied = counts.unsatisfied;
        const Bytes row = reference(syndrome, llrs, &want, counts);
        expect(decoder_.solve(syndrome, llrs) == row, "the refined correction");
        if (counts.unsatisfied != unsatisfied) return;
        Witnesses got = ldpc::OsdRefineTestAccess::witnesses(decoder_);
        for (auto& witness : got) std::sort(witness.begin() + 1, witness.end());
        expect(got == want, "the closed columns and their witnesses");
    }

    void batch(const std::vector<Bytes>& syndromes, Refined& counts) {
        std::vector<Bytes> rows;
        decoder_.batch_decode(syndromes, rows, 3);
        for (std::size_t each = 0; each < rows.size(); ++each) {
            const Bytes want = reference(syndromes[each], channel_, nullptr, counts);
            expect(rows[each] == want && decoder_.decode(syndromes[each]) == want, "a batch, and its shots alone");
        }
    }

    const ldpc::PCM& pcm() const { return pcm_; }

private:
    ldpc::OsdDecoder<T> make() const {
        ldpc::OsdOptions<T> options;
        options.osd_refine = count_;
        return ldpc::OsdDecoder<T>(pcm_, options);
    }

    ldpc::PCM pcm_;
    int count_;
    ldpc::OsdDecoder<T> decoder_;
    std::vector<T> channel_;
    std::vector<std::int64_t> weights_;
};

// The syndrome of an error, or in one of five no such syndrome.
Bytes some_syndrome(const ldpc::PCM& pcm, std::mt19937_64& rng) {
    Bytes out = ldpc_test::syndrome_of(pcm, ldpc_test::random_syndrome(rng, pcm.bit_count, 7));
    if (rng() % 5U == 0U) out[rng() % out.size()] ^= 1U;
    return out;
}

template <typename T>
void check_refinement() {
    std::mt19937_64 rng(1164U);
    Refined counts;
    const auto value = [&](unsigned kind, unsigned shape) {
        if (kind == 0U) return static_cast<T>(static_cast<int>(rng() % 9U) - 3);
        if (kind == 1U) return std::ldexp(static_cast<T>(static_cast<std::int64_t>(rng())), -58);
        // One byte of the bits differs.
        const int byte = static_cast<int>(shape % (sizeof(T) == 4 ? 2U : 6U));
        return T(1) + static_cast<T>(rng() % 256U) * std::ldexp(std::numeric_limits<T>::epsilon(), 8 * byte);
    };
    for (unsigned shape = 0; shape < 44U; ++shape) {
        // 320 columns: a short list of candidates, all of them cut once, or all in order. 2,000 columns: a heap, or a
        // list that is too long where all LLRs are equal and too short where the sampled columns are the least.
        const bool wide = shape >= 40U, heap = shape >= 42U;
        const int checks = wide ? 40 : 3 + static_cast<int>(rng() % 70U);
        const int bits = heap ? 2000 : wide ? 320 : checks + static_cast<int>(rng() % 90U);
        for (const int count : {1, 3, 8, 64}) {
            Refinement<T> refinement(ldpc_test::random_pcm(rng, checks, bits, wide ? bits / 12 : 12), count, rng);
            for (unsigned shot = 0; shot < (heap ? 3U : 12U); ++shot) {
                std::vector<T> llrs(static_cast<std::size_t>(bits));
                for (T& llr : llrs) llr = value(shot % 3U, shape + shot);
                for (std::size_t bit = 1; bit < llrs.size(); bit += 2) {
                    if (llrs[bit] == T(0)) llrs[bit] = -T(0);
                }
                if (shape == 42U) std::fill(llrs.begin(), llrs.end(), T(2));
                if (shape == 43U) {
                    for (T& llr : llrs) llr = static_cast<T>(4U + rng() % 5U);
                    const auto sampled = ldpc::OsdRefineTestAccess::sample_columns<T>(llrs.size());
                    for (std::size_t each = 0; each < 40U; ++each) llrs[sampled[each]] = -T(100) - static_cast<T>(each);
                }
                refinement.shot(some_syndrome(refinement.pcm(), rng), llrs, counts);
            }
        }
    }
    expect(counts.moved > 0 && counts.unsatisfied > 0, "corrections that move, and shots without a solution");

    Refinement<T> refinement(ldpc_test::random_pcm(rng, 40, 96, 12), 16, rng);
    std::vector<Bytes> syndromes;
    for (int shot = 0; shot < 24; ++shot) syndromes.push_back(some_syndrome(refinement.pcm(), rng));
    for (int channel = 0; channel < 3; ++channel) {
        refinement.batch(syndromes, counts);
        refinement.set_channel(rng);
    }
}

// The refinement weighs a correction by the channel of the call.
void check_channels() {
    const ldpc::PCM pcm(1, 2, {0, 2}, {0, 1});
    ldpc::OsdOptions<double> options;
    options.osd_refine = 1;
    ldpc::OsdDecoder<double> bare(pcm, options);
    std::string text;
    try {
        bare.solve({1}, {1.0, 2.0});
    } catch (const std::exception& error) {
        text = error.what();
    }
    expect(text.find("prior weights") != std::string::npos, "a refinement without a channel is refused");

    ldpc::DecodeRequest<double> request;
    request.syndrome = {1};
    request.channel = ldpc::BinarySymmetricChannel<double>{{0.1, 0.2}};
    expect(bare.decode(request).output == Bytes{0, 1}, "the channel of a request");
    request.channel = ldpc::LlrChannel<double>{{1.0, 2.0}};
    expect(bare.decode(request).output == Bytes{1, 0}, "the LLRs of a request");
    ldpc::OsdDecoder<double> owner(pcm, options);
    owner.set_channel_probs({0.05, 0.3});
    owner.decode(request);
    expect(owner.decode({1}) == Bytes{0, 1}, "the decoder's own channel after a request");

    // The new channel is the decoder's own row of LLRs, which the update overwrites.
    ldpc::BpOptions<double> bp;
    bp.max_iterations = 0;
    ldpc::BpOsdDecoder<double> pipeline(pcm, {0.1, 0.1}, bp, options);
    pipeline.update_llrs(std::vector<double>{0.4, 0.45});
    pipeline.update_channel_probs(pipeline.channel_llrs());
    expect(pipeline.decode({1}) == Bytes{0, 1}, "a channel that names the decoder's own row");
}

// ---------------------------------------------------------------------------

// The least LLR of each block of columns: the vector form against the scalar one, bit for bit.
template <typename T>
void check_block_minima() {
    using Limits = std::numeric_limits<T>;
    const T values[] = {Limits::quiet_NaN(), T(0), -T(0), Limits::infinity(), -Limits::infinity(), T(1.5), T(-2), T(3)};
    const int bits = 64 * 5 + 23;
    const auto packed = std::make_shared<std::vector<std::uint64_t>>(6U, 1U);
    ldpc::Gf2RowEchelonSolver solver;
    solver.configure(ldpc::gf2_build_row_matrix_index(packed, 1, bits));
    std::mt19937_64 rng(7U);
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<T> llrs(static_cast<std::size_t>(bits));
        for (T& llr : llrs) llr = values[rng() % 8U];
        if (trial % 5 == 0) std::fill_n(llrs.begin() + 64, 64, values[0]);
        if (trial % 5 == 1) {
            for (std::size_t bit = 64; bit < 128; ++bit) llrs[bit] = bit % 2U == 0U ? T(0) : -T(0);
        }
        const auto vector = solver.trace_block_min(llrs.data(), false);
        const auto scalar = solver.trace_block_min(llrs.data(), true);
        expect(std::equal(vector.begin(), vector.end(), scalar.begin(), scalar.end(),
                          [](double a, double b) {
                              return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
                          }),
               "the least LLR of a block");
    }
}

template <typename T>
void check() {
    check_random<T>();
    check_refinement<T>();
    check_block_minima<T>();
}

}  // namespace

int main() {
    check_small<double>(1, 1);
    check_small<double>(2, 3);
    check_small<double>(3, 2);
    check_small<float>(3, 4);
    check_small<float>(4, 3);
    check<float>();
    check<double>();
    check_channels();
    ldpc_test::expect_ran({{"rows copied late", trace::materializations()},
                           {"copy and XOR in one pass", trace::fused_copy_xors()},
                           {"sparse sweeps", trace::sparse_sweeps()},
                           {"dense sweeps", trace::dense_sweeps()},
                           {"tables of block minima", trace::block_min_builds()},
                           {"skipped blocks", trace::block_min_skips()},
                           {"rows that an XOR widened", trace::first_touch_window_widenings()}});
    return ldpc_test::finish();
}
