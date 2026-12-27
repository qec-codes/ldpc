// node_lane_rounds.cpp: the parts below the node lane's entries, whose decodes serial_ensemble_kernels.cpp holds.
//
// At int16: one row of the edge object against the definition of the check rule; one round of every node-lane object
// with a cutoff, by its second method on NEON, and through the words of the last updates, read by whole registers; and
// rows of the greatest degree. Then the gate's rules at their limits, and the refusal of a member team inside an outer
// OpenMP region.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/simd/node_lane_backend_internal.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_edge_i16.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// ThreadSanitizer reports a region of GCC's OpenMP runtime as a race, so the refusal is left out there.
// tests/cpp/ensemble_pipeline_race_probe.cpp covers the team under Clang.
#if defined(__SANITIZE_THREAD__)
#define LDPC_PARITY_UNINSTRUMENTED_OPENMP 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define LDPC_PARITY_UNINSTRUMENTED_OPENMP 1
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ldpc::ensemble_simd;
using ldpc_test::SplitMix64, ldpc_test::at, ldpc_test::shuffled, ldpc_test::expect;
using ldpc::runtime::CpuSimdBackend;
using Input = HorizontalBatchInputI16;
using Words = std::vector<std::int16_t>;

constexpr int kMax = kFixedPointMagnitudeMax;

// The lanes of a tile.
const std::size_t kLanes = horizontal_node_lane_i16_vector_width();
const int kWidth = static_cast<int>(kLanes);

ldpc_test::Tally tally;

int draw(SplitMix64& rng, int count) { return static_cast<int>(rng.bounded(static_cast<std::size_t>(count))); }

// ---------------------------------------------------------------------------
// One row of the edge object
// ---------------------------------------------------------------------------

// A word of either sign with a magnitude from `least` to `most`.
std::int16_t signed_word(SplitMix64& rng, int least, int most) {
    const int value = least + draw(rng, most - least + 1);
    return static_cast<std::int16_t>(draw(rng, 2) != 0 ? -value : value);
}

// Oracle: a row of at least two edges by the definition of the check rule. The magnitude of a message is the smallest
// of the other magnitudes that come in, its sign their parity with the syndrome.
void reference_row(const EdgeRowI16& row, Words& posterior, Words& c2b) {
    const Words old = row.initial ? Words(c2b.size(), 0) : c2b;
    Words incoming;
    for (int edge = 0; edge < row.degree; ++edge) {
        incoming.push_back(message_difference<std::int16_t>(at(posterior, row.columns[edge]), at(old, edge)));
    }
    FixedPointPlan plan{};
    plan.normalization_q15 = row.normalization_q15;
    for (int edge = 0; edge < row.degree; ++edge) {
        int smallest = kMax;
        bool negative = row.syndrome;
        for (int other = 0; other < row.degree; ++other) {
            if (other == edge) continue;
            smallest = std::min(smallest, std::abs(int{at(incoming, other)}));
            negative ^= at(incoming, other) <= 0;
        }
        int value = smallest;
        if (!row.default_transform) {
            value = message_offset_and_normalization<std::int16_t>(static_cast<std::int16_t>(smallest), row.offset,
                                                                   std::int16_t{1}, plan);
        }
        if (row.clamp > 0) value = std::min(value, int{row.clamp});
        const auto message = static_cast<std::int16_t>(negative ? -value : value);
        tally("edge row, message change beyond a word", std::abs(message - at(old, edge)) > kMax);
        std::int16_t& word = at(posterior, row.columns[edge]);
        word = message_advance<std::int16_t>(word, at(incoming, edge), at(old, edge), message);
        at(c2b, edge) = message;
    }
}

// Rows of one register, of several and with a ragged tail, in the first round and in a later one, with two settings of
// the check rule, on ordinary words and on words at the limit.
void check_edge_rows() {
    SplitMix64 rng(0x16edd0e5ULL);
    constexpr int kBits = 400;
    for (const CpuSimdBackend object : {CpuSimdBackend::Avx512, CpuSimdBackend::Avx2, CpuSimdBackend::Neon}) {
        if (edge_row_i16_tier(object) != object) continue;
        for (const int degree : {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 250}) {
            if (degree < (object == CpuSimdBackend::Neon ? kEdgeRowI16NeonWidth : kEdgeRowI16Width)) continue;
            for (int variant = 0; variant < 8; ++variant) {
                const bool initial = (variant & 1) != 0, limit = (variant & 2) != 0, transformed = (variant & 4) != 0;
                std::vector<int> columns = shuffled(rng, kBits);
                columns.resize(static_cast<std::size_t>(degree));
                // The gathers read two words at a column, so one word follows the last.
                Words posterior, c2b;
                for (int bit = 0; bit <= kBits; ++bit) {
                    posterior.push_back(limit ? signed_word(rng, kMax - 2, kMax) : signed_word(rng, 0, 4000));
                }
                for (int edge = 0; edge < degree; ++edge) {
                    c2b.push_back(limit ? signed_word(rng, kMax, kMax) : signed_word(rng, 0, 2000));
                    // Opposite signs saturate every incoming message, and a message that turns moves by 65,534.
                    std::int16_t& word = at(posterior, at(columns, edge));
                    if (limit && !initial && (word > 0) == (c2b.back() > 0)) word = static_cast<std::int16_t>(-word);
                }
                Words expected_posterior = posterior, expected_c2b = c2b;
                Words cache(static_cast<std::size_t>((degree + 31) / 32 * 32), 0);
                EdgeRowI16 row;
                row.columns = columns.data();
                row.degree = degree;
                row.syndrome = draw(rng, 2) != 0;
                row.default_transform = !transformed;
                row.offset = transformed ? 37 : 0;
                row.normalization_q15 = transformed ? 24576 : 0;
                row.clamp = transformed ? 30000 : 0;
                row.initial = initial;
                reference_row(row, expected_posterior, expected_c2b);
                row.posterior = posterior.data();
                row.c2b = c2b.data();
                row.row_cache = cache.data();
                edge_row_i16(row, object);
                expect(posterior == expected_posterior && c2b == expected_c2b,
                       "edge row on object " + std::to_string(static_cast<int>(object)) + ", degree " +
                           std::to_string(degree) + ", variant " + std::to_string(variant));
                tally("edge row");
            }
        }
    }
    if (edge_row_i16_tier(CpuSimdBackend::Avx512) != CpuSimdBackend::Scalar) {
        tally.expect_met({"edge row", "edge row, message change beyond a word"});
    }
}

// ---------------------------------------------------------------------------
// One round of a node-lane object
// ---------------------------------------------------------------------------

// The degrees of random rows, one in seven of them none or one.
std::vector<int> row_degrees(SplitMix64& rng, int rows, int most) {
    std::vector<int> degrees;
    for (int row = 0; row < rows; ++row) degrees.push_back(row % 7 == 3 ? draw(rng, 2) : 2 + draw(rng, most - 1));
    return degrees;
}

// Random rows in the kernel's layout for a random order, with a random syndrome.
struct Tiles {
    detail::NodeLaneLayout layout;
    std::vector<std::uint32_t> syndrome;  // [tile], a bit for each lane
    std::vector<int> csr_ptr{0}, csr_ind, column_degree, order;
    std::vector<std::uint32_t> fired;  // [row]
    std::size_t lanes = 0;             // of all slots

    Tiles(SplitMix64& rng, int bits, const std::vector<int>& degrees)
        : column_degree(static_cast<std::size_t>(bits), 0) {
        for (const int degree : degrees) {
            std::vector<int> columns = shuffled(rng, bits);
            columns.resize(static_cast<std::size_t>(degree));
            for (const int column : columns) ++at(column_degree, column);
            csr_ind.insert(csr_ind.end(), columns.begin(), columns.end());
            csr_ptr.push_back(static_cast<int>(csr_ind.size()));
        }
        order = shuffled(rng, static_cast<int>(degrees.size()));
        for (std::size_t row = 0; row < degrees.size(); ++row) fired.push_back(draw(rng, 2) != 0 ? 1U : 0U);
        tile(kLanes);
    }
    // The rows in tiles of `width`.
    void tile(std::size_t width) {
        layout = {};
        detail::build_node_lane_layout(static_cast<int>(order.size()), static_cast<int>(column_degree.size()),
                                       csr_ptr.data(), csr_ind.data(), order.data(), static_cast<int>(width), layout);
        lanes = layout.slot_col.size();
        syndrome.assign(static_cast<std::size_t>(layout.tile_count), 0U);
        for (std::size_t lane = 0; lane < layout.tile_row.size(); ++lane) {
            const int row = layout.tile_row[lane];
            if (row >= 0) syndrome[lane / width] |= at(fired, row) << (lane % width);
        }
        for (const std::uint32_t active : layout.slot_active) {
            tally("slot with an idle lane", active != ~0U >> (32U - width));
        }
        for (const auto degree : layout.tile_degree) tally("lane of degree one", degree == 1);
    }
    bool live(std::size_t lane) const {
        return ((layout.slot_active[lane / kLanes] >> (lane % kLanes)) & 1U) != 0U;
    }
    detail::AlignedVector<std::int16_t> cache() const {
        const auto words = static_cast<std::size_t>(std::max(layout.max_tile_slots, 1) * layout.width);
        return detail::AlignedVector<std::int16_t>(words, 12345);
    }
};

// The posteriors, in int32 or as int16 words, and the messages of a round.
template <typename Posterior>
struct State {
    std::vector<Posterior> posterior;
    detail::AlignedVector<std::int16_t> c2b;
    bool operator==(const State&) const = default;
};

// HorizontalBatchInput::cutoff: a round whose path the cutoff keeps is the round without one, and a round whose path
// lies behind it returns before its first tile.
template <typename Posterior, typename Round>
void check_cutoff(Input input, const State<Posterior>& start, const Round& round) {
    const std::atomic<int> cutoff{3};
    State<Posterior> whole = start, kept = start, behind = start;
    round(input, whole);
    input.cutoff = &cutoff;
    input.cutoff_path = 3;
    round(input, kept);
    input.cutoff_path = 4;
    round(input, behind);
    expect(kept == whole, "a round whose path the cutoff keeps differs from the one without a cutoff");
    expect(behind == start, "a round whose path lies behind the cutoff wrote a word");
    tally("round with a cutoff", whole != start);
}

#if defined(__aarch64__)
// The NEON row method against the round that keeps the edge index: every word, idle lanes included, for three rounds.
void check_neon_row_rounds() {
    SplitMix64 rng(0x4e30a0b1c2d3e4f5ULL);
    for (int graph = 0; graph < 48; ++graph) {
        const Tiles tiles(rng, 300, row_degrees(rng, 1 + draw(rng, 60), 40));
        auto cache = tiles.cache();
        for (int variant = 0; variant < 8; ++variant) {
            const bool limit = (variant & 1) != 0, transformed = (variant & 2) != 0;
            Input input;
            input.min_sum_offset = transformed ? 37 : 0;
            input.fixed_point.normalization_q15 = transformed ? 24576 : 0;
            input.min_sum_clamp = (variant & 4) != 0 ? 30000 : transformed ? 0 : kMax;
            input.fixed_point.degree_one_magnitude = static_cast<std::int16_t>(draw(rng, kMax + 1));
            State<std::int32_t> expected;
            for (int bit = 0; bit < 300; ++bit) {
                expected.posterior.push_back(limit ? signed_word(rng, kMax - 2, kMax) : signed_word(rng, 0, 4000));
            }
            for (std::size_t lane = 0; lane < tiles.lanes; ++lane) {
                expected.c2b.push_back(limit ? signed_word(rng, kMax, kMax) : signed_word(rng, 0, 2000));
            }
            bool initial = false;
            const auto by_index = [&](const Input& in, State<std::int32_t>& state) {
                run_horizontal_node_lane_round_i16(in, tiles.layout, tiles.syndrome.data(), state.posterior.data(),
                                                   state.c2b.data(), cache.data(), initial, false);
            };
            const auto by_row = [&](const Input& in, State<std::int32_t>& state) {
                expect(run_horizontal_node_lane_round_i16_neon_row(in, tiles.layout, tiles.syndrome.data(),
                                                                   state.posterior.data(), state.c2b.data(),
                                                                   cache.data(), initial),
                       "the row method declines a layout of eight lanes");
            };
            check_cutoff(input, expected, by_index);
            check_cutoff(input, expected, by_row);
            State<std::int32_t> actual = expected;
            for (int round = 0; round < 3; ++round) {
                initial = round == 0;
                const auto before = expected.c2b;
                by_index(input, expected);
                by_row(input, actual);
                expect(actual == expected, "NEON row method: graph " + std::to_string(graph) + ", variant " +
                                               std::to_string(variant) + ", round " + std::to_string(round));
                for (std::size_t lane = 0; lane < tiles.lanes; ++lane) {
                    tally("NEON row method, message change beyond a word",
                          tiles.live(lane) && std::abs(expected.c2b[lane] - (initial ? 0 : before[lane])) > kMax);
                }
                tally("NEON row method, round");
            }
        }
    }
    tally.expect_met({"NEON row method, round", "NEON row method, message change beyond a word"});
}
#endif

// The rounds on int16 posteriors need the running sums within a word: priors of at most kPeak, and a clamp that leaves
// room for the messages of the fullest column. A row of one edge sends the clamp.
constexpr int kPeak = 4000;

Input word_input(const Tiles& tiles, bool transformed) {
    const int fullest = *std::max_element(tiles.column_degree.begin(), tiles.column_degree.end());
    Input input;
    input.min_sum_offset = transformed ? 9 : 0;
    input.fixed_point.normalization_q15 = transformed ? 24576 : 0;
    input.min_sum_clamp = static_cast<std::int16_t>(std::min(600, (kMax - kPeak) / std::max(1, fullest)));
    input.fixed_point.degree_one_magnitude = kMax;
    return input;
}

// Random priors, and messages that no first round may read.
State<std::int32_t> word_start(SplitMix64& rng, const Tiles& tiles) {
    State<std::int32_t> start;
    for (std::size_t bit = 0; bit < tiles.column_degree.size(); ++bit) {
        start.posterior.push_back(signed_word(rng, 0, kPeak));
    }
    start.c2b.assign(tiles.lanes, std::int16_t{-32768});
    return start;
}

using Reads = detail::NodeLaneReads;

// The word's place in its sources by an index, which but for AVX-512 holds the places of the word's two bytes.
std::size_t place_of(std::uint16_t index, Reads::Registers registers) {
    if (registers >= Reads::kAvx512) return index;
    expect((index & 0xffU) + 1U == index >> 8U, "the two bytes of a word are neighbours");
    if (registers == Reads::kNeon) return (index & 0xffU) / 2U;
    return (index & 15U) / 2U + (index & 0x80U) / 16U + (index & 0x40U) / 4U;
}

// The word that each lane of every register of `reads` takes: of the slots, then of the last loop, and then each column's.
std::vector<std::size_t> words_read(const Reads& reads, std::size_t width, Reads::Registers registers) {
    std::vector<std::size_t> words, source(reads.source.begin(), reads.source.end());
    source.insert(source.end(), reads.wide_source.begin(), reads.wide_source.end());
    std::size_t from = 0, index = 0;
    for (std::size_t k = 0; k < reads.kinds.size(); ++k) {
        const std::size_t kind = k % Reads::kinds_of(width), named = std::size_t{1} << kind;
        for (auto left = reads.kinds[k]; left != 0; --left, from += named) {
            tally("read of kind " + std::to_string(kind));
            for (std::size_t lane = 0; lane < width; ++lane) {
                std::size_t place = named == 1U ? lane : lane * width;
                if (named != 1U && named != width) place = place_of(reads.index[index++], registers);
                words.push_back(source[from + place / width] + place % width);
            }
        }
    }
    expect(index == reads.index.size(), "the reads name every place once");
    words.insert(words.end(), source.begin() + static_cast<std::ptrdiff_t>(from), source.end());
    return words;
}

// NodeLaneLayout::reads, by which every object takes whole registers in place of words: a slot reads the last update of
// each of its columns, an idle lane the largest word, and the last loop each column's end. Every edge has one place, in
// its own row. Tiles of up to 64 slots order the edges of a row by register, deeper ones do not. Without numbers the
// columns keep their order and every round returns them.
//
// Then the rounds on them against the rounds on int32 posteriors, the last one with the posteriors in the columns' own
// order. A wrong lane of a permutation and a wrong source register must change the words, and nearly always the answer.
// The last graph has more words than 16 bits number, the one before it more than 15.
void check_reads(Reads::Registers registers, bool numbered) {
    const std::size_t kWide = registers == Reads::kAvx512Wide ? 32U : Reads::kLanes;
    const bool avx2 = registers == Reads::kAvx2;
    const bool runs = registers == Reads::kNeon ? horizontal_node_lane_i16_neon_usable()
                      : avx2                    ? horizontal_node_lane_i16_avx2_usable()
                                                : horizontal_node_lane_i16_avx512_usable();
    SplitMix64 rng(0x7265616473ULL);
    std::uint64_t faults = 0, seen = 0;
    for (int graph = 0; graph <= 64; ++graph) {
        const bool deep = graph % 8 >= 6;
        const int bits = graph >= 63 ? 3000 : (deep ? 100 : 33) + draw(rng, graph % 4 == 0 ? 3000 : 300);
        const int many = kWide > 16U ? 1000 : 2200;
        auto degrees = row_degrees(rng, graph == 64 ? 4800 : graph == 63 ? many : 1 + draw(rng, 120), 21);
        if (deep) degrees.back() = graph % 8 == 6 ? 64 : 65 + draw(rng, 30);
        Tiles tiles(rng, bits, degrees);
        const Tiles plain = tiles;  // the tiles of the rounds without reads
        if (kWide != kLanes) tiles.tile(kWide);
        tally("reads of a tile of 64 slots", tiles.layout.max_tile_slots == 64);
        tally("reads of a deeper tile", tiles.layout.max_tile_slots > 64);
        const std::string where = "graph " + std::to_string(graph);
        const auto columns = static_cast<std::size_t>(bits);
        auto layout = tiles.layout;
        std::vector<int> edges;
        detail::build_node_lane_reads(bits, tiles.csr_ptr.data(), tiles.csr_ind.data(), numbered, registers, layout,
                                      edges);
        const Reads& reads = layout.reads;
        expect(reads.wide_source.empty() == (graph < 64), "the numbers of the words fit their type: " + where);

        expect(reads.number.size() == (numbered ? columns : 0U), "a number for each column: " + where);
        std::vector<std::size_t> number(columns), want, place(tiles.csr_ind.size());
        std::iota(number.begin(), number.end(), std::size_t{0});
        if (numbered) number.assign(reads.number.begin(), reads.number.end());
        std::vector<std::size_t> last = number;
        std::vector<int> times(tiles.csr_ind.size(), 0);
        const auto tile_of = [&](std::size_t lane) {
            const auto next = std::upper_bound(layout.tile_slot_begin.begin(), layout.tile_slot_begin.end(),
                                               static_cast<int>(lane / kWide));
            return static_cast<std::size_t>(next - layout.tile_slot_begin.begin()) - 1U;
        };
        for (std::size_t lane = 0; lane < tiles.lanes; ++lane) {
            const bool live = ((layout.slot_active[lane / kWide] >> (lane % kWide)) & 1U) != 0U;
            expect(live == (edges[lane] >= 0), "an edge for every live lane: " + where);
            want.push_back(live ? at(last, layout.slot_col[lane]) : reads.base - kWide + lane % kWide);
            tally("idle lane of the reads", !live);
            if (!live) continue;
            const int row = layout.tile_row[tile_of(lane) * kWide + lane % kWide];
            expect(at(tiles.csr_ind, edges[lane]) == layout.slot_col[lane] && edges[lane] >= at(tiles.csr_ptr, row) &&
                       edges[lane] < at(tiles.csr_ptr, row + 1),
                   "an edge of the lane's row: " + where);
            ++at(times, edges[lane]);
            at(place, edges[lane]) = lane;
            at(last, layout.slot_col[lane]) = reads.base + lane;
        }
        expect(times == std::vector<int>(times.size(), 1), "every edge has one place: " + where);
        for (const std::size_t first : reads.final_at) {
            for (std::size_t at = first; at < first + kWide; ++at)
                want.push_back(at < columns ? last[reads.column[at]] : reads.base - kWide + at % kWide);
        }
        expect(!numbered || reads.final_at.size() * kWide >= columns, "the last loop holds every column: " + where);
        want.insert(want.end(), last.begin(), last.end());
        expect(words_read(reads, kWide, registers) == want, "the words of the last updates: " + where);
        if (reads.index.empty()) continue;
        auto wrong_place = layout, wrong_source = layout;
        // The source of the first word that a permutation takes.
        std::size_t first = place_of(reads.index[0], registers) / kWide;
        for (std::size_t k = 0;; ++k) {
            const std::size_t kind = k % Reads::kinds_of(kWide);
            if (reads.kinds[k] != 0 && kind != 0 && std::size_t{1} << kind != kWide) break;
            first += static_cast<std::size_t>(reads.kinds[k]) << kind;
        }
        wrong_place.reads.index[0] ^= registers >= Reads::kAvx512 ? 1U : 0x0202U;
        if (graph < 64) wrong_source.reads.source[first] ^= 1U;
        else wrong_source.reads.wide_source[first] ^= std::uint32_t{1} << 16;
        expect(words_read(wrong_place.reads, kWide, registers) != want &&
                   words_read(wrong_source.reads, kWide, registers) != want,
               "a wrong read changes the words: " + where);
        if (!runs) continue;

        // The lane of each edge in the layout without reads.
        std::vector<std::size_t> direct_place(times.size());
        for (std::size_t lane = 0; lane < plain.layout.tile_row.size(); ++lane) {
            for (int j = 0; j < plain.layout.tile_degree[lane]; ++j) {
                const auto slot = static_cast<std::size_t>(plain.layout.tile_slot_begin[lane / kLanes] + j);
                at(direct_place, at(plain.csr_ptr, plain.layout.tile_row[lane]) + j) = slot * kLanes + lane % kLanes;
            }
        }
        for (const bool transformed : {false, true}) {
            const Input input = word_input(tiles, transformed);
            const State<std::int32_t> start = word_start(rng, plain);
            State<std::int16_t> start_words{Words(reads.base + tiles.lanes, std::int16_t{32767}),
                                            detail::AlignedVector<std::int16_t>(tiles.lanes, std::int16_t{-32768})};
            for (std::size_t c = 0; c < columns; ++c) {
                start_words.posterior[number[c]] = static_cast<std::int16_t>(start.posterior[c]);
            }
            auto cache = tiles.cache(), plain_cache = plain.cache();
            bool initial = true;
            Words own(numbered ? 0U : columns);  // the posteriors in the columns' order, if a round returns them
            const auto direct = [&](const Input& in, State<std::int32_t>& state) {
                run_horizontal_node_lane_round_i16(in, plain.layout, plain.syndrome.data(), state.posterior.data(),
                                                   state.c2b.data(), plain_cache.data(), initial, avx2);
            };
            const auto through = [&](const detail::NodeLaneLayout& on) {
                return [&](const Input& in, State<std::int16_t>& state) {
                    if (!numbered) std::copy_n(state.posterior.begin(), columns, own.begin());
                    run_horizontal_node_lane_round_i16_linked(in, on, tiles.syndrome.data(), state.posterior.data(),
                                                              state.c2b.data(), cache.data(), initial, avx2,
                                                              own.empty() ? nullptr : own.data());
                    if (!numbered) std::copy(own.begin(), own.end(), state.posterior.begin());
                };
            };
            check_cutoff(input, start, direct);
            check_cutoff(input, start_words, through(layout));
            State<std::int32_t> expected = start;
            State<std::int16_t> actual = start_words, faulty[] = {start_words, start_words};
            const auto equal = [&](const State<std::int16_t>& state) {
                bool same = true;
                for (std::size_t c = 0; c < columns; ++c) {
                    const auto got = numbered && !own.empty() ? own[c] : state.posterior[number[c]];
                    same = same && expected.posterior[c] == got;
                }
                for (std::size_t e = 0; e < times.size(); ++e) {
                    same = same && expected.c2b[direct_place[e]] == state.c2b[place[e]];
                }
                return same;
            };
            for (int round = 0; round < 4; ++round) {
                initial = round == 0;
                own.resize(round == 3 || !numbered ? columns : 0);
                direct(input, expected);
                through(layout)(input, actual);
                expect(equal(actual), "round on reads: " + where + ", round " + std::to_string(round));
                tally("round on reads");
                if (!initial || transformed) continue;
                through(wrong_place)(input, faulty[0]);
                through(wrong_source)(input, faulty[1]);
                faults += 2;
                seen += (equal(faulty[0]) ? 0U : 1U) + (equal(faulty[1]) ? 0U : 1U);
            }
        }
    }
    tally("wrong read that changes the answer", seen);
    expect(seen * 10 >= faults * 9, "too few wrong reads change the answer");
    tally.expect_met({"read of kind 0", "read of kind 1", "read of kind 2", "read of kind 3", "lane of degree one",
                      kWide > 8U ? "read of kind 4" : "read of kind 0", kWide > 16U ? "read of kind 5" : "read of kind 0",
                      runs ? "round on reads" : "read of kind 0",
                      runs ? "round with a cutoff" : "read of kind 0",
                      "idle lane of the reads", "reads of a tile of 64 slots", "reads of a deeper tile"});
}

// Rows of 32,767 edges, the largest number that a message holds. The magnitudes fall along the row, so its last slot
// holds the minimum.
void check_longest_row() {
    const int width = kWidth, degree = 32767;
    std::vector<int> csr_ptr{0}, columns(static_cast<std::size_t>(width * degree)), order;
    Words priors;
    std::vector<std::uint8_t> syndrome;
    std::iota(columns.begin(), columns.end(), 0);
    for (int row = 0; row < width; ++row) {
        csr_ptr.push_back((row + 1) * degree);
        order.push_back(row);
        syndrome.push_back(row % 2 == 0 ? 1U : 0U);
    }
    for (const int bit : columns) {
        const double llr = 4.0 - 3.0 * (bit % degree) / (degree - 1);
        priors.push_back(fixed_point_quantize(bit % degree % 2 == 0 ? llr : -llr, 6));
    }
    Input input;
    input.check_count = width;
    input.bit_count = input.edge_count = width * degree;
    input.csr_ptr = csr_ptr.data();
    input.csr_ind = columns.data();
    input.channel_llrs = priors.data();
    input.syndromes = syndrome.data();
    input.member_orders = order.data();
    input.shot_count = 1;
    input.syndrome_stride = input.member_order_stride = static_cast<std::size_t>(width);
    input.member_count = input.correction_limit = 1;
    input.max_iterations = 3;
    input.fixed_point.degree_one_magnitude = fixed_point_degree_one_magnitude(6);
    HorizontalNodeLaneScratchI16 scratch;
    horizontal_node_lane_prepare_i16(input, kLanes, scratch);
    HorizontalBatchOutputI16 lanes, scalar;
    run_horizontal_batch_node_lane_i16(input, lanes, scratch);
    run_horizontal_batch_scalar_i16(input, scalar);
    expect(lanes.posterior_llrs == scalar.posterior_llrs && lanes.iterations == scalar.iterations, "the longest rows");
}

// ---------------------------------------------------------------------------
// The gate
// ---------------------------------------------------------------------------

void check_policy() {
    // Four members of a layered surface code of distance 7: 336 checks in 6 waves a member and 19,116 edges, with a
    // padding of 1.240 at sixteen lanes.
    HorizontalNodeLanePolicyInput surface;
    surface.enabled = surface.compiled = surface.runtime_available = true;
    surface.shot_count = 1;
    surface.member_count = 4;
    surface.check_count = 336;
    surface.vector_width = 16;
    surface.shape.total_units = 336 * 4;
    surface.shape.total_waves = 6 * 4;
    surface.shape.total_edges = 19116 * 4;
    surface.shape.total_padded_lanes = 94815;
    const HorizontalNodeLanePolicyDecision decision = horizontal_node_lane_policy(surface);
    expect(decision.mean_wave_size == 56.0, "mean wave of the surface code");
    expect(decision.lane_padding > 1.2399 && decision.lane_padding < 1.2401, "padding of the surface code");

    // An empty reason stands for a shape that the gate adopts.
    const auto check = [&](const std::string& what, const char* reason, const auto& change) {
        HorizontalNodeLanePolicyInput policy = surface;
        change(policy, policy.shape);
        const HorizontalNodeLanePolicyDecision answer = horizontal_node_lane_policy(policy);
        expect(answer.adopt == (*reason == '\0') && std::string(answer.decline_reason) == reason,
               what + ": " + (answer.adopt ? "adopted" : answer.decline_reason));
    };
    const char* const adopted = "";
    using Policy = HorizontalNodeLanePolicyInput&;
    using Shape = HorizontalNodeLaneShape&;
    check("surface code", adopted, [](Policy, Shape) {});
    check("switched off", kNodeLaneDisabledReason, [](Policy p, Shape) { p.enabled = false; });
    check("not compiled", kNodeLaneNotCompiledReason, [](Policy p, Shape) { p.compiled = false; });
    check("no CPU support", kNodeLaneNoRuntimeReason, [](Policy p, Shape) { p.runtime_available = false; });
    for (const std::size_t shots : {0U, 2U, 4096U}) {
        check("batch of " + std::to_string(shots), kNodeLaneNotBatchOneReason,
              [&](Policy p, Shape) { p.shot_count = shots; });
    }
    check("no member", kNodeLaneShapeReason, [](Policy p, Shape) { p.member_count = 0; });
    check("no check", kNodeLaneShapeReason, [](Policy p, Shape) { p.check_count = 0; });
    check("no edge", kNodeLaneShapeReason, [](Policy, Shape s) { s.total_edges = 0; });

    // Each rule at its limit: a mean wave of two widths, 13 padded lanes for 10 edges, and for the AVX2 object a mean
    // row of 96 edges, a rule that a ceiling of zero waives.
    for (const unsigned past : {0U, 1U}) {
        check("mean wave", past ? kNodeLaneMeanWaveReason : adopted, [&](Policy p, Shape s) {
            s.total_waves = 4;
            s.total_units = 2U * p.vector_width * 4U - past;
        });
        check("padding", past ? kNodeLanePaddingReason : adopted, [&](Policy, Shape s) {
            s.total_edges = 1000;
            s.total_padded_lanes = 1300 + past;
        });
        for (const std::size_t ceiling : {std::size_t{kNodeLaneAvx2MeanRowDegreeCeiling}, std::size_t{0}}) {
            check("row length", past && ceiling ? kNodeLaneRowDegreeReason : adopted, [&](Policy p, Shape s) {
                p.mean_row_degree_ceiling = ceiling;
                s.total_padded_lanes = 96U * s.total_units;
                s.total_edges = s.total_padded_lanes + past;
            });
        }
    }
    // At sixteen lanes the layered surface code of distance 5 (mean wave 20) and BB72 (13.1) are declined.
    for (const auto& [units, waves] : {std::pair{480U, 24U}, std::pair{1728U, 132U}}) {
        check(std::to_string(units) + " rows", kNodeLaneMeanWaveReason, [&](Policy p, Shape s) {
            p.vector_width = 16;
            s.total_units = units;
            s.total_waves = waves;
        });
    }
}

// The int16 gate adopts up to 37 padded lanes for 20 edges and has no rule on the mean wave, here a quarter of what
// float32 asks for. Under the float32 rules the same shape is declined for its waves, and with broad ones for its
// padding.
void check_int16_policy() {
    HorizontalNodeLanePolicyInput policy;
    policy.compiled = policy.runtime_available = policy.enabled = true;
    policy.shot_count = 1;
    policy.member_count = 4;
    policy.check_count = 512;
    policy.vector_width = kLanes;
    policy.shape.total_waves = 64;
    policy.shape.total_units = 64U * 4U;
    policy.shape.total_edges = 20000;
    policy.mean_wave_denominator = 0;
    policy.padding_ceiling_numerator = kNodeLaneI16PaddingCeilingNumerator;
    policy.padding_ceiling_denominator = kNodeLaneI16PaddingCeilingDenominator;
    const auto check = [&](const char* reason) {
        const HorizontalNodeLanePolicyDecision answer = horizontal_node_lane_policy(policy);
        expect(answer.adopt == (*reason == '\0') && std::string(answer.decline_reason) == reason,
               std::to_string(policy.shape.total_padded_lanes) + " padded lanes: " +
                   (answer.adopt ? "adopted" : answer.decline_reason));
        return answer.lane_padding;
    };
    for (const std::size_t padded : {36999U, 37000U}) {
        policy.shape.total_padded_lanes = padded;
        const double padding = check("");
        expect(padding > 1.8498 && padding < 1.8501, "the padding is not 1.85");
    }
    policy.shape.total_padded_lanes = 37001;
    check(kNodeLanePaddingReason);
    policy.shape.total_padded_lanes = 37000;
    policy.mean_wave_denominator = 1;
    policy.mean_wave_width_multiple = kNodeLaneMeanWaveWidthMultiple;
    policy.padding_ceiling_numerator = kNodeLanePaddingCeilingNumerator;
    policy.padding_ceiling_denominator = kNodeLanePaddingCeilingDenominator;
    check(kNodeLaneMeanWaveReason);
    policy.shape.total_units = 64U * 2U * kLanes;
    check(kNodeLanePaddingReason);
}

// ---------------------------------------------------------------------------
// An outer OpenMP region
// ---------------------------------------------------------------------------

// PathParallelLatency is refused at any nesting level above zero, a region of one thread included, and the node lane
// inside its team refuses it too: at float32 and at int16, whose node lane and member team are other code.
#if defined(_OPENMP) && !defined(LDPC_PARITY_UNINSTRUMENTED_OPENMP)

using Ensemble = ldpc::SerialScheduleEnsemble<float>;

void check_outer_region_refusal() {
    constexpr int kMembers = 4;
    const ldpc::PCM pcm = ldpc_test::layered_pcm(4, 48, 4);
    const std::vector<float> probs(static_cast<std::size_t>(pcm.bit_count), 0.05F);
    const auto members = Ensemble::generate_layered_members(pcm, kMembers, 24301ULL);
    std::vector<std::uint8_t> error(probs.size(), 0U);
    for (const int bit : {3, 17, 40}) at(error, bit) = 1U;
    const std::vector<std::uint8_t> syndrome = ldpc_test::syndrome_of(pcm, error);

    ldpc::SerialEnsembleOptions<float> float32;
    float32.bp.max_iterations = 4;
    float32.correction_limit = 1;
    float32.collect_statistics = true;
    float32.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
    float32.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Auto;
    // The NEON node lane runs only under a forced backend.
    const bool neon = horizontal_node_lane_backend() == CpuSimdBackend::Neon;
    float32.backend_forced = neon;
    if (neon) float32.backend_cap = CpuSimdBackend::Neon;
    auto int16 = float32;
    int16.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
    int16.message_precision = ldpc::SerialEnsembleMessagePrecision::Int16;
    int16.message_frac_bits = 6;

    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(2);  // Otherwise the runtime itself would run the inner region on one thread.
    for (const auto* options : {&float32, &int16}) {
        const std::string name = options == &float32 ? "float32" : "int16";
        if (options == &int16 && !horizontal_i16_available()) continue;
        // Outside a region the same call decodes, at float32 on the node lane where the object exists.
        Ensemble control(pcm, probs, members, *options);
        control.decode(syndrome);
        if (options == &float32 && horizontal_node_lane_compiled() && horizontal_node_lane_runtime_available()) {
            expect(control.counters().selected_backend != ldpc::SerialEnsembleBackend::Scalar,
                   "outside a region the node lane was declined: " + control.counters().node_lane_decline_reason);
            expect(control.counters().effective_workers ==
                       std::max(1, std::min({omp_get_max_threads(), omp_get_thread_limit(),
                                             ldpc::runtime::hardware_worker_budget(), kMembers})),
                   "outside a region the team has another size");
        }
        for (const int threads : {1, 2}) {
            std::vector<std::string> refusals(static_cast<std::size_t>(threads), "not run");
            int granted = 1;
#pragma omp parallel num_threads(threads)
            {
#pragma omp single
                granted = omp_get_num_threads();
                std::string& refusal = at(refusals, omp_get_thread_num());
                try {
                    Ensemble decoder(pcm, probs, members, *options);
                    decoder.decode(syndrome);
                    refusal = "none";
                } catch (const std::exception& caught) {
                    refusal = caught.what();
                }
            }
            for (int worker = 0; worker < granted; ++worker) {
                expect(at(refusals, worker) == "PathParallelLatency cannot start at a non-zero OpenMP nesting level",
                       name + ", worker " + std::to_string(worker) + " of " + std::to_string(threads) +
                           ", the refusal is: " + at(refusals, worker));
            }
        }
    }
    omp_set_max_active_levels(levels);
}

#endif

}  // namespace

int main() {
#if defined(_OPENMP) && !defined(LDPC_PARITY_UNINSTRUMENTED_OPENMP)
    check_outer_region_refusal();
#endif
    check_policy();
    check_int16_policy();
    check_edge_rows();
    for (const bool numbered : {true, false}) {
        check_reads(Reads::kLanes == 8U ? Reads::kNeon : Reads::kAvx512, numbered);
        if (Reads::kLanes != 8U) check_reads(Reads::kAvx2, numbered);
        if (Reads::kLanes != 8U) check_reads(Reads::kAvx512Wide, numbered);
    }
    if (horizontal_node_lane_i16_compiled() && horizontal_node_lane_i16_runtime_available()) {
#if defined(__aarch64__)
        if (horizontal_node_lane_i16_neon_usable()) check_neon_row_rounds();
#endif
        check_longest_row();
    }
    tally.print();
    return ldpc_test::finish();
}
