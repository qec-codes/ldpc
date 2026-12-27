// lsd_solver_parity.cpp: LsdDecoder<T> makes the decisions of a plain LSD-0 decoder, alone and with a team on one shot.
//
// The library keeps a frontier of candidates, reduced columns and buffers from round to round and from shot to shot,
// and a team picks for many clusters at once. The reference in support/lsd_reference_order0.hpp keeps nothing. After
// every shot both agree on the correction, the flag, the logical row and the whole trace: selections, admissions,
// merges with their pivots, validity, solutions and the solve over all columns. The shots are every syndrome of every
// matrix of 2x2 and 3x3, of matrices with empty rows and columns, of chains whose clusters all merge, and random ones
// across the 64-bit words, with equal, signed-zero, tiny, large and non-finite values.
//
// Also held: the order of candidates and its integer image; that the enumeration finds a small cluster's cheapest
// correction; what a refused request leaves; when a solve proves its correction again; who may open a team, how
// wide it is, and what its counters say after a clean syndrome and after an exception in a worker.
//
// The gates are at zero, because these matrices are far below the library's. Without two threads on two physical cores
// the parts with a team do not run.

#define LDPC_LSD_TRACE 1

#include "ldpc/runtime/cpu_topology.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/lsd_access.hpp"
#include "support/lsd_reference_order0.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using ldpc::LsdOptions, ldpc::PCM;
using ldpc_reference::LsdAnswer, ldpc_reference::LsdReference;
using ldpc_test::expect, ldpc_test::random_pcm, ldpc_test::random_syndrome, ldpc_test::same_values;
using Access = ldpc::lsd_detail::ClusterParallelAccess;
using Bytes = std::vector<std::uint8_t>;
using Rng = std::mt19937_64;
namespace lsd = ldpc::lsd_detail;

template <typename T>
constexpr const char* kType = sizeof(T) == 4 ? "f32" : "f64";

ldpc_test::Tally tally;
bool teams = false;           // whether this machine opens a team
std::size_t promote_rows = 0;  // the boundary at which a cluster takes a heap, or 0 for the library's

// ---------------------------------------------------------------------------
// Shots and decoders
// ---------------------------------------------------------------------------

enum class Keys { Random, Equal, SignedZero, Tiny, Large, NonFinite };

template <typename T>
std::vector<T> keys_of(Rng& rng, int count, Keys kind) {
    constexpr double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    std::uniform_real_distribution<double> spread(-4.0, 4.0);
    std::vector<T> out;
    for (int bit = 0; bit < count; ++bit) {
        const double sign = bit % 2 == 0 ? 1.0 : -1.0;
        double value = spread(rng);
        if (kind == Keys::Equal) value = 1.25;
        if (kind == Keys::SignedZero && bit % 3 != 2) value = bit % 3 == 0 ? 0.0 : -0.0;
        if (kind == Keys::Tiny) value = sign * 1e-30 * (bit % 7 + 1);
        if (kind == Keys::Large) value = sign * std::ldexp(1.0, bit % 11 - 5);
        if (kind == Keys::NonFinite && bit % 7 < 4) value = std::array{inf, -inf, nan, -nan}[out.size() % 7U];
        out.push_back(static_cast<T>(value));
    }
    return out;
}

template <typename T>
struct Shots {
    std::vector<Bytes> syndromes;
    std::vector<std::vector<T>> keys;

    void add(Bytes syndrome, std::vector<T> values) {
        syndromes.push_back(std::move(syndrome));
        keys.push_back(std::move(values));
    }
    std::size_t size() const { return syndromes.size(); }
};

Bytes syndrome_of_errors(Rng& rng, const PCM& pcm, int errors) {
    Bytes error(static_cast<std::size_t>(pcm.bit_count), 0U);
    for (int left = errors; left > 0; --left) error[rng() % error.size()] ^= 1U;
    return ldpc_test::syndrome_of(pcm, error);
}

template <typename T>
Shots<T> random_shots(Rng& rng, const PCM& pcm, int count, int one_in, Keys kind) {
    Shots<T> out;
    for (int shot = 0; shot < count; ++shot) {
        out.add(random_syndrome(rng, pcm.check_count, one_in), keys_of<T>(rng, pcm.bit_count, kind));
    }
    return out;
}

template <typename T>
LsdOptions<T> options_for(int bits_per_step, int tie_shift, int refine = 0) {
    LsdOptions<T> options;
    options.bits_per_step = bits_per_step;
    options.candidate_tie_shift = tie_shift;
    options.lsd_refine = static_cast<decltype(options.lsd_refine)>(refine);
    return options;
}

// What a team reports of a solve with `budget` workers.
template <typename T>
void check_team_counters(const std::string& where, const ldpc::LsdDecoder<T>& decoder, int budget) {
    const auto& stats = Access::stats(decoder);
    expect(stats.team_opened == Access::team_opened(decoder), where + ": two readings of the team");
#ifdef NDEBUG
    expect(stats.rounds == 0 && stats.max_frozen == 0, where + ": a release build counts rounds");
#else
    expect(stats.team_opened ? stats.rounds > 0 && stats.max_frozen > 0 : budget == 1 || stats.max_frozen <= 1,
           where + ": the rounds and the team");
#endif
    if (!stats.team_opened) return;
    expect(stats.max_nesting_level == 1, where + ": a nested team");
    expect(stats.team_size <= budget, where + ": a team over its budget");
    tally("teams");
    tally("teams of several workers", stats.team_size > 1);
    tally("rounds of a team", static_cast<std::uint64_t>(stats.parallel_rounds));
    tally("rounds with a split heap", static_cast<std::uint64_t>(stats.sharded_rounds));
}

// The decoder agrees with the reference on every shot, alone and with at most `team_budget` workers. One decoder takes
// all shots, so that each one finds what the last one left, and gives physical and logical rows in turn.
template <typename T>
void check_decisions(const std::string& where, const PCM& pcm, const LsdOptions<T>& options, const Shots<T>& shots,
                     int team_budget = Access::kAlone) {
    if (ldpc_test::failures != 0) return;
    const auto observed = [](int row, int bit) { return bit % (3 + 2 * row) == row; };
    const PCM logical = ldpc_test::pcm_where(2, pcm.bit_count, observed);
    LsdReference<T> reference(pcm, options);
    std::vector<LsdAnswer> expected;
    for (std::size_t shot = 0; shot < shots.size(); ++shot) {
        expected.push_back(reference.solve(shots.syndromes[shot], shots.keys[shot]));
    }
    const auto run = [&](int budget) {
        ldpc::LsdDecoder<T> decoder(pcm, options);
        const bool alone = budget == Access::kAlone;
        if (!alone) Access::open_team_gates(decoder);
        if (alone && promote_rows > 0) Access::set_heap_promote_rows(decoder, promote_rows);
        if (pcm.bit_count > 0) decoder.set_logical_observables(logical, false);
        std::vector<long long> trace;
        decoder.set_trace_sink(&trace);
        for (std::size_t shot = 0; shot < shots.size(); ++shot) {
            const std::string at = where + ", " + std::to_string(options.bits_per_step) + " a step, shift " +
                                   std::to_string(options.candidate_tie_shift) +
                                   (alone ? "" : ", budget " + std::to_string(budget)) + ", shot " +
                                   std::to_string(shot);
            const auto& syndrome = shots.syndromes[shot];
            const auto& keys = shots.keys[shot];
            trace.clear();
            const bool projects = pcm.bit_count > 0 && shot % 2 == 1;
            const Bytes row = projects ? Access::solve_logical(decoder, syndrome, keys, budget)
                                       : Access::solve(decoder, syndrome, keys, budget);
            const Bytes& correction = Access::correction(decoder);
            if (!same_values(correction, expected[shot].correction, at) ||
                !same_values(trace, expected[shot].trace, at + ", trace")) {
                return;
            }
            expect(row == (projects ? ldpc_test::syndrome_of(logical, correction) : correction), at + ": the output");
            expect(decoder.last_satisfied() == expected[shot].satisfied &&
                       decoder.last_satisfied() == (ldpc_test::syndrome_of(pcm, correction) == syndrome),
                   at + ": the flag");
            if (!alone) check_team_counters(at, decoder, budget);
        }
    };
    run(Access::kAlone);
    if (teams && team_budget != Access::kAlone) run(team_budget);
}

// ---------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------

template <typename T>
void check_every_syndrome(const std::string& where, const PCM& pcm, int tie_shift, int team_budget) {
    Rng rng(0xC0FFEEU);
    for (const Keys kind : {Keys::Random, Keys::Equal, Keys::SignedZero}) {
        Shots<T> shots;
        for (unsigned value = 0; value < 1U << pcm.check_count; ++value) {
            Bytes syndrome;
            for (int check = 0; check < pcm.check_count; ++check) syndrome.push_back((value >> check) & 1U);
            shots.add(syndrome, keys_of<T>(rng, pcm.bit_count, kind));
        }
        for (const int step : {1, 2, 5}) {
            check_decisions(where, pcm, options_for<T>(step, tie_shift), shots, step == 5 ? Access::kAlone : team_budget);
        }
    }
}

template <typename T>
void check_small_matrices() {
    const std::string type = kType<T>;
    for (const int size : {2, 3}) {
        for (unsigned pattern = 0; pattern < 1U << (size * size); ++pattern) {
            const int team_budget = pattern % 16U == 15U ? 2 + 2 * static_cast<int>(pattern / 16U % 4U) : Access::kAlone;
            check_every_syndrome<T>(type + " pattern " + std::to_string(pattern),
                                    ldpc_test::dense_pattern(size, size, pattern), static_cast<int>(pattern % 5U),
                                    team_budget);
        }
    }
    check_every_syndrome<T>(type + " no check", PCM(0, 5, {0}, {}), 0, 2);
    check_every_syndrome<T>(type + " no column", PCM(4, 0, {0, 0, 0, 0, 0}, {}), 0, 2);
    check_every_syndrome<T>(type + " an empty row", ldpc_test::pcm_from_rows(5, {{0, 1}, {}, {2, 3}, {}}), 1, 2);
    check_every_syndrome<T>(type + " empty columns", ldpc_test::pcm_from_rows(6, {{}, {}, {}}), 1, 2);
    const PCM star = ldpc_test::pcm_where(4, 3, [](int, int bit) { return bit == 0; });
    check_every_syndrome<T>(type + " one column on every check", star, 1, 4);
}

// Neighbouring checks share columns, so the clusters of a full syndrome all meet; with `rungs` several meet on one.
template <typename T>
void check_merging_chains() {
    Rng rng(0xC0FFEEU);
    constexpr int budgets[] = {2, 8, 4, 1};
    std::size_t next = 0;
    for (const int checks : {6, 11, 24}) {
        for (const int overlap : {1, 2, 3}) {
            for (const bool rungs : {false, true}) {
                const int bits = checks + overlap;
                const PCM pcm = ldpc_test::pcm_where(checks, bits, [&](int check, int bit) {
                    return (bit - check + bits) % bits <= overlap ||
                           (rungs && check + 2 < checks && bit == (check + checks / 2) % bits);
                });
                Shots<T> shots = random_shots<T>(rng, pcm, 6, 2, Keys::Random);
                const Bytes full(static_cast<std::size_t>(checks), 1U);
                shots.add(full, keys_of<T>(rng, bits, Keys::Equal));
                shots.add(full, keys_of<T>(rng, bits, Keys::Random));
                const std::string where = std::string(kType<T>) + " chain of " + std::to_string(checks) + " by " +
                                          std::to_string(overlap) + (rungs ? " with rungs" : "");
                for (const int step : {1, 2, 5}) {
                    for (const int shift : {0, -3}) {
                        check_decisions(where, pcm, options_for<T>(step, shift), shots, budgets[next++ % 4U]);
                    }
                }
            }
        }
    }
}

// Shapes on both sides of a 64-bit word. The wide ones with heavy rows make a cluster take a heap; up to eight columns
// a step are chosen by a scan until then, and nine take the heap at once.
template <typename T>
void check_random_matrices() {
    Rng rng(0xBEEF1234U);
    constexpr int kShapes[][2] = {{9, 7}, {33, 40}, {64, 64}, {65, 63}, {96, 120}, {129, 96}, {180, 260}};
    constexpr Keys kKinds[] = {Keys::Random, Keys::Equal, Keys::SignedZero, Keys::Tiny, Keys::Large, Keys::NonFinite};
    for (std::size_t trial = 0; trial < 42; ++trial) {
        const auto& shape = kShapes[trial % 7];
        const PCM pcm = random_pcm(rng, shape[0], shape[1], trial % 2 == 0 ? 6 : 8);
        const Keys kind = kKinds[trial % 6];
        Shots<T> shots = random_shots<T>(rng, pcm, 2, 2 + static_cast<int>(trial % 5), kind);
        shots.add(syndrome_of_errors(rng, pcm, 6), keys_of<T>(rng, pcm.bit_count, kind));
        const std::string where = std::string(kType<T>) + " random matrix " + std::to_string(trial);
        for (const int step : {1, 2, 4, 8, 9}) {
            const long long before = lsd::trace_heap_buckets();
            for (const int shift : {0, -3, 1000003}) {
                check_decisions(where, pcm, options_for<T>(step, shift), shots,
                                shift == 0 ? 2 + 6 * (step % 2) : Access::kAlone);
            }
            if (step <= 8) tally("heaps after a scan", static_cast<std::uint64_t>(lsd::trace_heap_buckets() - before));
        }
    }
}

// Most values equal the threshold of the low-key index, and clusters take their heap early. A value at the threshold is
// not marked and ties by rank, a threshold of zero marks neither zero, and one below every value marks nothing.
template <typename T>
void check_values_at_the_threshold() {
    constexpr int kChecks = 24, kBits = 60;
    std::vector<std::vector<int>> rows;
    for (int check = 0; check < kChecks; ++check) {
        std::set<int> row;
        for (int k = 0; k < 8; ++k) row.insert((check * 5 + k * 7 + k * k % 3) % kBits);
        rows.emplace_back(row.begin(), row.end());
    }
    const PCM pcm = ldpc_test::pcm_from_rows(kBits, rows);
    Rng rng(0x10E1D5U);
    promote_rows = 2;
    constexpr double kValues[][3] = {{-1.0, 2.0, 5.0}, {-3.0, 0.0, 4.0}, {2.0, 2.0, 2.0}};
    for (const auto& [low, most, high] : kValues) {
        Shots<T> shots;
        for (int shot = 0; shot < 48; ++shot) {
            std::vector<T> keys;
            for (int bit = 0; bit < kBits; ++bit) {
                const auto draw = rng() % 10U;
                const double zero_sign = most == 0.0 && rng() % 2U == 0U ? -1.0 : 1.0;
                keys.push_back(static_cast<T>(draw == 0U ? low : draw < 8U ? zero_sign * most : high));
            }
            shots.add(random_syndrome(rng, kChecks, 4), keys);
        }
        for (const int shift : {0, 17}) {
            const std::string where = std::string(kType<T>) + " threshold " + std::to_string(most);
            check_decisions(where, pcm, options_for<T>(1, shift), shots);
        }
    }
    promote_rows = 0;
}

// The solve over all columns alone, where the shift orders equal columns.
template <typename T>
void check_solve_over_all_columns() {
    const PCM pcm = ldpc_test::pcm_from_rows(5, {{0, 2, 3}, {1, 2, 4}});
    const std::vector<T> equal(5, T{1});
    std::set<Bytes> answers;
    for (const int shift : {0, 1, 2, 3, 4, -1, 1000003}) {
        ldpc::LsdDecoder<T> decoder(pcm, options_for<T>(1, shift));
        LsdReference<T> reference(pcm, options_for<T>(1, shift));
        for (const Bytes& syndrome : {Bytes{1, 0}, Bytes{0, 1}, Bytes{1, 1}}) {
            const LsdAnswer expected = reference.solve_whole(syndrome, equal);
            expect(Access::certify(decoder, syndrome, equal, Bytes(5, 0U), true) && expected.satisfied &&
                       Access::correction(decoder) == expected.correction,
                   "the solve over all columns, shift " + std::to_string(shift));
            if (syndrome == Bytes{1, 1}) answers.insert(expected.correction);
        }
    }
    expect(answers.size() > 1U, "the shift moves no tie of the solve over all columns");
}

// The order of two candidates is that of (is it a NaN, value, rank, column), and the integer image keeps it.
template <typename T>
void check_order_of_candidates() {
    using Limits = std::numeric_limits<T>;
    const T keys[] = {Limits::quiet_NaN(), -Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity(), Limits::max(),
                      Limits::denorm_min(), -Limits::denorm_min(), T(0), -T(0), T(1), -T(1)};
    const auto place = [](T key, int rank, int bit) {
        return std::tuple(std::isnan(key), std::isnan(key) ? T(0) : key, rank, bit);
    };
    bool entries = true, images = true, free = true;
    for (const T a : keys) {
        free = free && lsd::growth_key(a) == std::min(lsd::key_bits(a), lsd::kOwnedKey<T> - 1);
        for (const T b : keys) {
            for (int order = 0; order < 16; ++order) {
                const int rank_a = order & 1, rank_b = order >> 1 & 1, bit_a = order >> 2 & 1, bit_b = order >> 3;
                entries = entries && lsd::candidate_cheaper({lsd::entry_key(lsd::key_bits(a), rank_a), rank_a, bit_a},
                                                            {lsd::entry_key(lsd::key_bits(b), rank_b), rank_b, bit_b}) ==
                                         (place(a, rank_a, bit_a) < place(b, rank_b, bit_b));
                const lsd::CandidateImage<T> image_a{lsd::key_bits(a), rank_a}, image_b{lsd::key_bits(b), rank_b};
                const bool before = place(a, rank_a, 0) < place(b, rank_b, 0);
                images = images && lsd::image_cheaper(image_a, image_b) == before &&
                         lsd::image_cheaper(image_a, lsd::CandidateImage<T>{});
            }
        }
    }
    expect(entries, std::string(kType<T>) + ": the order of two candidates");
    expect(images, std::string(kType<T>) + ": the order of two images");
    expect(free, std::string(kType<T>) + ": the growth key of a free column");
}

// With small_cluster_enum_max_bits a cluster within the window takes the cheapest sum of its columns that has its
// syndrome. The flag stays, and so do the clusters. The shapes let clusters stay in the window and outgrow it.
template <typename T>
void check_enumeration() {
    Rng rng(0x51E7U);
    constexpr int kShapes[][3] = {{6, 9, 3}, {12, 20, 3}, {24, 40, 4}, {40, 90, 5}};
    for (const auto& shape : kShapes) {
        const PCM pcm = random_pcm(rng, shape[0], shape[1], shape[2]);
        std::vector<std::uint64_t> columns(static_cast<std::size_t>(shape[1]), 0U);  // one bit a check
        for (std::size_t check = 0; check < static_cast<std::size_t>(shape[0]); ++check) {
            for (int edge = pcm.csr_ptr[check]; edge < pcm.csr_ptr[check + 1]; ++edge) {
                columns[static_cast<std::size_t>(ldpc_test::at(pcm.csr_ind, edge))] |= std::uint64_t{1} << check;
            }
        }
        const Shots<T> shots = random_shots<T>(rng, pcm, 96, 3, Keys::Random);
        for (const int window : {2, 6, 14, 30}) {
            for (const int step : {1, 3}) {
                LsdOptions<T> options = options_for<T>(step, 0);
                ldpc::LsdDecoder<T> plain(pcm, options);
                options.small_cluster_enum_max_bits = window;
                ldpc::LsdDecoder<T> enumerating(pcm, options);
                for (std::size_t shot = 0; shot < shots.size(); ++shot) {
                    const auto& keys = shots.keys[shot];
                    const Bytes first = plain.solve(shots.syndromes[shot], keys);
                    const Bytes second = enumerating.solve(shots.syndromes[shot], keys);
                    const bool proves = ldpc_test::syndrome_of(pcm, second) == shots.syndromes[shot];
                    expect(enumerating.last_satisfied() == plain.last_satisfied() && proves == plain.last_satisfied(),
                           "enumeration: the flag");
                    tally("enumerations that change a correction", first != second);
                    if (!proves) continue;
                    for (int id = 0; id < Access::live_clusters(enumerating); ++id) {
                        const auto& cluster = Access::clusters(enumerating)[static_cast<std::size_t>(id)];
                        const std::size_t count = cluster.bits.size();
                        if (!cluster.active || !cluster.enum_mode || count > 12U) continue;
                        // Every sum of the cluster's columns, and the one that the decoder took.
                        const auto sum_of = [&](const auto& takes) {
                            std::pair<std::uint64_t, double> sum{0U, 0.0};
                            for (std::size_t index = 0; index < count; ++index) {
                                const auto bit = static_cast<std::size_t>(cluster.bits[index]);
                                if (!takes(index, bit)) continue;
                                sum.first ^= columns[bit];
                                sum.second += static_cast<double>(keys[bit]);
                            }
                            return sum;
                        };
                        const auto taken = sum_of([&](std::size_t, std::size_t bit) { return second[bit] != 0U; });
                        double cheapest = taken.second;
                        for (unsigned mask = 0; mask < 1U << count; ++mask) {
                            const auto sum = sum_of([&](std::size_t index, std::size_t) { return mask >> index & 1U; });
                            if (sum.first == taken.first) cheapest = std::min(cheapest, sum.second);
                        }
                        expect(taken.second <= cheapest + 1e-9, "enumeration: a cheaper sum of a cluster");
                        tally("clusters within the window");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Requests and proofs
// ---------------------------------------------------------------------------

// A refused request stays as it was, and the decoder answers the next one.
template <typename T>
void check_requests() {
    ldpc::LsdDecoder<T> decoder(PCM(2, 2, {0, 1, 2}, {0, 1}));
    decoder.set_logical_observables(PCM(1, 2, {0, 2}, {0, 1}), false);
    for (const bool probabilities : {false, true}) {
        for (const bool logical_only : {false, true}) {
            ldpc::DecodeRequest<T> request;
            request.logical_only = logical_only;
            if (probabilities) request.channel = ldpc::BinarySymmetricChannel<T>{{T(0.1), T(0.2)}};
            if (!probabilities) request.channel = ldpc::LlrChannel<T>{{T(2), T(1)}};
            for (const int invalid : {2, 3, 255}) {
                const Bytes refused{0, static_cast<std::uint8_t>(invalid)};
                request.syndrome = refused;
                std::string message;
                try {
                    (void)decoder.decode(request);
                } catch (const std::exception& error) {
                    message = error.what();
                }
                expect(message == "syndrome entries must be binary" && request.syndrome == refused,
                       "a request with an entry above one: " + message);
                request.syndrome = {1, 0};
                const auto result = decoder.decode(request);
                expect(result.converged && result.has_logicals && result.logicals == Bytes{1} &&
                           (logical_only || result.output == Bytes{1, 0}),
                       "the request after a refused one");
            }
        }
    }
}

// This build, which keeps a trace, proves a correction at the end of its solve and throws where a bit is wrong.
template <typename T>
void check_proofs() {
    const std::vector<T> llrs{T{1}, T{2}};
    const Bytes syndrome{1, 0};
    ldpc::LsdDecoder<T> decoder(PCM(2, 2, {0, 1, 2}, {0, 1}));
    expect(decoder.solve(syndrome, llrs) == syndrome && decoder.last_satisfied(), "the identity");
    bool refused = false;
    try {
        (void)Access::finish_mutated(decoder, syndrome, 1);
    } catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "the proof of a correction with a wrong bit");
    expect(decoder.solve(syndrome, llrs) == syndrome && decoder.last_satisfied(), "the solve after a wrong correction");

    // One column on two checks and a third check without any: a syndrome on the third has no solution.
    ldpc::LsdDecoder<T> deficient(PCM(3, 2, {0, 1, 3, 3}, {0, 0, 1}));
    const auto published = [&](std::uint64_t packed) {
        return Access::packed_correction(deficient) == std::vector<std::uint64_t>{packed};
    };
    for (const bool all_columns : {false, true}) {
        const Bytes given{all_columns ? std::uint8_t{0} : std::uint8_t{1}, 0};
        expect(Access::certify(deficient, {1, 1, 0}, llrs, given, all_columns) &&
                   Access::correction(deficient) == Bytes{1, 0} && published(1),
               "a correction with a proof");
        expect(!Access::certify(deficient, {0, 0, 1}, llrs, {1, 0}, all_columns) && !deficient.last_satisfied() &&
                   published(0),
               "a syndrome without a solution");
    }
    expect(!Access::certify(deficient, {1, 1, 0}, llrs, {0, 0}, false), "a correction that misses the syndrome");
    expect(Access::certify(deficient, {3, 3, 2}, llrs, {1, 0}, false), "the lowest bit of each byte of a syndrome");
    expect(deficient.solve({0, 0, 0}, llrs) == Bytes{0, 0} && deficient.last_satisfied() && published(0),
           "a clean syndrome after them");
}

// ---------------------------------------------------------------------------
// The team
// ---------------------------------------------------------------------------

// Whether a round of the frozen clusters goes to the team. A heap counts only where it can be split.
void check_admission() {
    struct Case {
        bool admitted;
        lsd::ParallelRoundWork work;  // clusters, all work, scans, the largest heap, whether there is a heap
        bool splits;
        double gate = 6000.0;
    };
    const Case cases[] = {
        {false, {3, 6008.0, 0.0, 2313.0, true}, true},     {true, {3, 6328.0, 6328.0, 0.0, false}, true},
        {false, {2, 6159.0, 2953.0, 3206.0, true}, true},  {false, {3, 5999.0, 5999.0, 0.0, false}, true},
        {true, {3, 6000.0, 6000.0, 0.0, false}, true},     {false, {3, 8191.0, 0.0, 8191.0, true}, true},
        {true, {3, 8192.0, 0.0, 8192.0, true}, true},      {false, {3, 8192.0, 0.0, 8192.0, true}, false},
        {false, {3, 8192.0, 0.0, 8192.0, false}, true},    {false, {1, 12000.0, 12000.0, 0.0, false}, true},
        {true, {2, 0.0, 0.0, 0.0, false}, false, 0.0},     {false, {1, 0.0, 0.0, 0.0, false}, false, 0.0},
    };
    int number = 0;
    for (const Case& c : cases) {
        expect(lsd::parallel_round_admissible(c.work, 2, c.gate, 8192.0, c.splits) == c.admitted,
               "round " + std::to_string(number++) + " of the admission table");
    }
}

#ifdef _OPENMP

template <typename T>
std::unique_ptr<ldpc::LsdDecoder<T>> team_decoder(const PCM& pcm) {
    auto decoder = std::make_unique<ldpc::LsdDecoder<T>>(pcm);
    Access::open_team_gates(*decoder);
    return decoder;
}

// Outside a parallel region a budget of eight opens a team. Inside one, also of a single thread, nobody does, and the
// answers stay.
template <typename T>
void check_team_in_a_region() {
    Rng rng(0x1234ABCDU);
    const PCM pcm = random_pcm(rng, 40, 64, 4);
    const Shots<T> shots = random_shots<T>(rng, pcm, 8, 3, Keys::Random);
    LsdReference<T> reference(pcm, LsdOptions<T>{});
    struct Seen {
        Bytes correction;
        bool granted = false, opened = false;
        int level = -1;
    };
    for (const int region : {0, 1, 4}) {
        std::vector<Seen> seen(shots.size());
        const auto solve = [&](std::size_t shot) {
            const auto decoder = team_decoder<T>(pcm);
            seen[shot].correction = Access::solve(*decoder, shots.syndromes[shot], shots.keys[shot], 8);
            seen[shot].granted = Access::budget_granted(*decoder);
            seen[shot].opened = Access::team_opened(*decoder);
            seen[shot].level = omp_get_level();
        };
        if (region == 0) {
            for (std::size_t shot = 0; shot < shots.size(); ++shot) solve(shot);
        } else {
#pragma omp parallel for schedule(static) num_threads(region)
            for (int shot = 0; shot < static_cast<int>(shots.size()); ++shot) solve(static_cast<std::size_t>(shot));
        }
        for (std::size_t shot = 0; shot < shots.size(); ++shot) {
            const std::string where = "a region of " + std::to_string(region) + ", shot " + std::to_string(shot);
            expect(seen[shot].level == (region == 0 ? 0 : 1), where + ": the level of the region");
            expect(seen[shot].granted == (region == 0) && seen[shot].opened == (region == 0), where + ": the team");
            expect(seen[shot].correction == reference.solve(shots.syndromes[shot], shots.keys[shot]).correction,
                   where + ": the correction");
        }
    }
}

// The width that a budget gives, and the counters after a clean syndrome, after an exception in a worker and after the
// closing proof.
template <typename T>
void check_team_width() {
    Rng rng(0xFA17FA17U);
    const PCM pcm = random_pcm(rng, 64, 96, 4);
    const std::vector<T> keys = keys_of<T>(rng, pcm.bit_count, Keys::Random);
    const auto decoder = team_decoder<T>(pcm);
    const int cores = ldpc::runtime::physical_core_budget(), processors = ldpc::runtime::hardware_worker_budget();
    const int machine = cores > 0 ? std::min(cores, processors) : processors;
    const int eight = Access::resolve_workers(*decoder, 8);
    expect(eight == std::min(8, machine), "a budget of eight gives " + std::to_string(eight));
    const int open = Access::resolve_workers(*decoder, Access::unspecified_budget(*decoder));
    expect(open > 1 && open <= std::min(machine, omp_get_max_threads()),
           "an open budget gives " + std::to_string(open));
    {
        auto one = ldpc::runtime::cpu_budget();
        one.recommended_workers = 1;
        const ldpc::runtime::CallBudgetScope scope(one);
        expect(Access::resolve_workers(*decoder, 8) == 1 &&
                   Access::resolve_workers(*decoder, Access::unspecified_budget(*decoder)) == 1,
               "a CPU budget of one worker");
    }
    const auto& stats = Access::stats(*decoder);
    const auto reports = [&](int width, bool opened, const std::string& where) {
        expect(Access::budget_granted(*decoder) && Access::worker_width(*decoder) == width, where + ": the budget");
        expect(Access::team_opened(*decoder) == opened, where + ": the team");
    };

    const Bytes clean(static_cast<std::size_t>(pcm.check_count), 0U);
    expect(Access::solve(*decoder, clean, keys, 8) == Bytes(static_cast<std::size_t>(pcm.bit_count), 0U) &&
               decoder->last_satisfied() && stats.rounds == 0 && stats.team_size == 0,
           "a clean syndrome");
    reports(eight, false, "a clean syndrome");

    // The countdown throws in the fifth selection, which belongs to a worker.
    const Bytes dense = random_syndrome(rng, pcm.check_count, 8);
    bool threw = false;
    lsd::trace_fault_countdown() = 4;
    try {
        (void)Access::solve(*decoder, dense, keys, 8);
    } catch (const std::exception&) {
        threw = true;
    }
    lsd::trace_fault_countdown() = -1;
    expect(threw && stats.max_nesting_level <= 1, "the exception of a worker");
    reports(eight, true, "the exception of a worker");
    const Bytes expected = LsdReference<T>(pcm, LsdOptions<T>{}).solve(dense, keys).correction;
    expect(Access::solve(*decoder, dense, keys, 8) == expected, "the shot after an exception");
    reports(eight, true, "the shot after an exception");

    for (int shot = 0; shot < 6; ++shot) {
        const Bytes syndrome = syndrome_of_errors(rng, pcm, 6);
        const Bytes answer = LsdReference<T>(pcm, LsdOptions<T>{}).solve(syndrome, keys).correction;
        for (const int budget : {8, Access::unspecified_budget(*decoder)}) {
            expect(Access::solve(*decoder, syndrome, keys, budget) == answer, "a solvable shot on a team");
            expect(Access::worker_width(*decoder) == (budget == 8 ? eight : open),
                   "the width of a solvable shot: " + std::to_string(Access::worker_width(*decoder)));
        }
    }
}

// The refinement runs on one thread over what the team left, split heaps included: the solve without a team gives the
// same correction, trace and counts.
template <typename T>
void check_refinement_after_a_team() {
    Rng rng(0x5EF1E7U);
    const auto all = std::numeric_limits<std::int64_t>::min();  // the gate that every cluster passes
    for (int trial = 0; trial < 12; ++trial) {
        const PCM pcm = random_pcm(rng, 40 + static_cast<int>(rng() % 40), 80 + static_cast<int>(rng() % 60), 4);
        for (const int step : {1, 4}) {
            const LsdOptions<T> options = options_for<T>(step, 0, 8);
            std::vector<double> priors;
            for (const T key : keys_of<T>(rng, pcm.bit_count, Keys::Random)) {
                priors.push_back(std::fabs(static_cast<double>(key)));
            }
            const auto weights = std::make_shared<const std::vector<std::int64_t>>(
                ldpc::channel_detail::fixed_prior_weights(priors));
            ldpc::LsdDecoder<T> alone(pcm, options), team(pcm, options);
            Access::open_team_gates(team);
            std::vector<long long> alone_trace, team_trace;
            alone.set_trace_sink(&alone_trace);
            team.set_trace_sink(&team_trace);
            for (auto* decoder : {&alone, &team}) decoder->set_refine_priors(weights, {all, 8, 8, 16, 1});
            for (int shot = 0; shot < 8; ++shot) {
                const Bytes syndrome = syndrome_of_errors(rng, pcm, 4 + shot);
                const std::vector<T> keys = keys_of<T>(rng, pcm.bit_count, Keys::Random);
                alone_trace.clear();
                team_trace.clear();
                const Bytes expected = Access::solve(alone, syndrome, keys);
                expect(Access::solve(team, syndrome, keys, 2 << shot % 3) == expected && team_trace == alone_trace &&
                           team.last_satisfied() == alone.last_satisfied(),
                       "the refinement after a team");
                const auto &a = *alone.refine_state(), &b = *team.refine_state();
                expect(a.collecting == b.collecting && a.admissions == b.admissions && a.moves == b.moves &&
                           a.captures == b.captures && a.full == b.full,
                       "the counts of the refinement after a team");
                const auto& stats = Access::stats(team);
                tally("refinements after a team", stats.team_size > 1 && b.admissions > 0);
                tally("refinements after a split heap", stats.sharded_rounds > 0 && b.admissions > 0);
            }
        }
    }
}

#endif

template <typename T>
void check_type() {
    check_order_of_candidates<T>();
    check_requests<T>();
    check_proofs<T>();
    check_solve_over_all_columns<T>();
    // At the library's gate, where small matrices use the low-key index only with a heap, and with an index in every
    // shot.
    for (const double gate : {std::numeric_limits<double>::quiet_NaN(), -1.0}) {
        lsd::trace_low_index_gate() = gate;
        check_small_matrices<T>();
        check_merging_chains<T>();
        check_random_matrices<T>();
        check_enumeration<T>();
        if (gate == -1.0) check_values_at_the_threshold<T>();
#ifdef _OPENMP
        if (!teams) continue;
        check_team_in_a_region<T>();
        check_team_width<T>();
        check_refinement_after_a_team<T>();
#endif
    }
    lsd::trace_low_index_gate() = std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

int main() {
#ifdef _OPENMP
    teams = omp_get_max_threads() > 1 && ldpc::runtime::hardware_worker_budget() > 1 &&
            ldpc::runtime::physical_core_budget() != 1;
#endif
    check_admission();
    check_type<double>();
    check_type<float>();
    ldpc_test::expect_ran({{"the low-key index", lsd::trace_low_marks()}, {"its rows", lsd::trace_low_row_hits()},
                           {"its late rows", lsd::trace_low_spills()}, {"a heap", lsd::trace_promotions()},
                           {"a choice from a heap", lsd::trace_heap_selections()}});
    tally.expect_met({"heaps after a scan", "enumerations that change a correction", "clusters within the window"});
    if (teams) {
        tally.expect_met({"teams of several workers", "rounds of a team", "rounds with a split heap",
                          "refinements after a team", "refinements after a split heap"});
    } else {
        std::cout << "without a team: this machine has no two threads on two cores\n";
    }
    tally.print();
    return ldpc_test::finish();
}
