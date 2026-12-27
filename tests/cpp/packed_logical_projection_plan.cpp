// packed_logical_projection_plan.cpp
//
// Exact oracle for the immutable adaptive logical-projection plan.  Every
// executable representation is forced over word- and byte-packed sources at
// the 64-bit boundaries, including unsorted canonical CSR rows and dirty tail
// padding. Separate fixture-shaped controls pin Auto's tiny-CSR,
// sparse-word and grouped-four dense selections without timing policy in a
// correctness test. The sparse column form is held to the same oracle on both
// sides of its limit, at the boundaries, with dirty padding, above one
// column word, and refused above four.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/core/logical_projection_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using ldpc_test::require, ldpc_test::finish;

namespace {

using ldpc::detail::PackedLogicalProjectionMode;
using ldpc::detail::PackedLogicalProjectionPlan;

std::vector<std::uint8_t> hard_bits(int bits) {
    std::vector<std::uint8_t> hard(static_cast<std::size_t>(bits), 0U);
    for (int bit = 0; bit < bits; ++bit) {
        hard[static_cast<std::size_t>(bit)] =
            static_cast<std::uint8_t>(
                ((bit * 29 + bits * 7 + 3) % 19) < 9 ? 1U : 0U);
    }
    return hard;
}

std::vector<std::uint64_t> pack_words(
    const std::vector<std::uint8_t>& hard) {
    const int bits = static_cast<int>(hard.size());
    std::vector<std::uint64_t> packed(
        static_cast<std::size_t>(ldpc::gf2_words(bits)), 0U);
    for (int bit = 0; bit < bits; ++bit) {
        if (hard[static_cast<std::size_t>(bit)] != 0U) {
            packed[static_cast<std::size_t>(bit >> 6)] |=
                std::uint64_t{1} << (bit & 63);
        }
    }
    const int tail = bits & 63;
    if (tail != 0) {
        // All high padding bits are dirty; no plan may observe them.
        packed.back() |= ~((std::uint64_t{1} << tail) - 1U);
    }
    return packed;
}

std::vector<std::uint8_t> pack_bytes(
    const std::vector<std::uint8_t>& hard) {
    const int bits = static_cast<int>(hard.size());
    const std::size_t bytes =
        bits <= 0
            ? std::size_t{0}
            : std::size_t{1} +
                  (static_cast<std::size_t>(bits) - 1U) / 8U;
    std::vector<std::uint8_t> packed(bytes, 0U);
    for (int bit = 0; bit < bits; ++bit) {
        if (hard[static_cast<std::size_t>(bit)] != 0U) {
            packed[static_cast<std::size_t>(bit >> 3)] =
                static_cast<std::uint8_t>(
                    packed[static_cast<std::size_t>(bit >> 3)] |
                    static_cast<std::uint8_t>(1U << (bit & 7)));
        }
    }
    const int tail = bits & 7;
    if (tail != 0) {
        packed.back() = static_cast<std::uint8_t>(
            packed.back() |
            static_cast<std::uint8_t>(
                ~((static_cast<unsigned>(1U) << tail) - 1U)));
    }
    return packed;
}

const char* mode_name(PackedLogicalProjectionMode mode) {
    switch (mode) {
    case PackedLogicalProjectionMode::Csr:
        return "csr";
    case PackedLogicalProjectionMode::SparseWords:
        return "sparse";
    case PackedLogicalProjectionMode::Dense:
        return "dense";
    case PackedLogicalProjectionMode::Auto:
        return "auto";
    }
    return "unknown";
}

std::vector<std::vector<int>> boundary_rows(int bits) {
    if (bits == 0) {
        return {{}, {}, {}, {}};
    }
    if (bits == 1) {
        return {{}, {0}, {0}, {}};
    }
    const int last = bits - 1;
    const int middle = bits / 2;
    const auto unique = [](std::initializer_list<int> candidates) {
        std::vector<int> row;
        for (const int column : candidates) {
            if (std::find(row.begin(), row.end(), column) == row.end()) {
                row.push_back(column);
            }
        }
        return row;
    };
    // Empty, degree one, and unsorted canonical rows.
    return {{}, {last}, unique({middle, 1, last, 0}),
            unique({last, 0, middle}), unique({1, 0, last, middle})};
}

void check_forced_modes_at_boundaries() {
    for (const int bits : {0, 1, 63, 64, 65}) {
        const ldpc::PCM logicals = ldpc_test::pcm_from_rows(bits, boundary_rows(bits));
        const std::vector<std::uint8_t> hard = hard_bits(bits);
        const std::vector<std::uint64_t> words = pack_words(hard);
        const std::vector<std::uint8_t> bytes = pack_bytes(hard);
        const std::vector<std::uint8_t> expected = ldpc_test::syndrome_of(logicals, hard);

        for (const PackedLogicalProjectionMode mode : {
                 PackedLogicalProjectionMode::Csr,
                 PackedLogicalProjectionMode::SparseWords,
                 PackedLogicalProjectionMode::Dense}) {
            const PackedLogicalProjectionPlan plan =
                PackedLogicalProjectionPlan::build(logicals, mode);
            const std::string label =
                "N=" + std::to_string(bits) + "/" + mode_name(mode);
            require(plan.mode() == mode, label + ": forced mode changed");

            std::vector<std::uint8_t> from_words(expected.size(), 0xA5U);
            plan.project_words(words.empty() ? nullptr : words.data(),
                               from_words);
            require(from_words == expected, label + ": word source/oracle");

            std::vector<std::uint8_t> from_bytes(expected.size(), 0x5AU);
            plan.project_bytes(bytes.empty() ? nullptr : bytes.data(),
                               from_bytes);
            require(from_bytes == expected, label + ": byte source/oracle");
        }
    }
}

void check_word_combination() {
    const ldpc::PCM logicals = ldpc_test::pcm_from_rows(
        65, {{64, 1}, {64, 0, 5}, {3, 2, 1}});
    const PackedLogicalProjectionPlan plan =
        PackedLogicalProjectionPlan::build(
            logicals, PackedLogicalProjectionMode::SparseWords);
    // Distinct bits in one packed word combine into one mask. Rows 0 and 1
    // each span two words and row 2 occupies one: five entries total.
    require(plan.sparse_entry_count() == 5U,
           "word combination: non-zero word count");
    const std::vector<std::uint8_t> hard = hard_bits(logicals.bit_count);
    const std::vector<std::uint8_t> expected = ldpc_test::syndrome_of(logicals, hard);
    const std::vector<std::uint64_t> words = pack_words(hard);
    std::vector<std::uint8_t> actual(expected.size(), 0xD7U);
    plan.project_words(words.data(), actual);
    require(actual == expected, "word combination: GF(2) oracle");
}

void check_mutated_duplicate_rejection() {
    ldpc::PCM logicals = ldpc_test::pcm_from_rows(8, {{0, 3}, {1, 7}});
    logicals.csr_ind[1] = logicals.csr_ind[0];
    for (const PackedLogicalProjectionMode mode : {
             PackedLogicalProjectionMode::Csr,
             PackedLogicalProjectionMode::SparseWords,
             PackedLogicalProjectionMode::Dense}) {
        bool threw = false;
        try {
            (void)PackedLogicalProjectionPlan::build(logicals, mode);
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, std::string("mutated duplicate accepted by ") +
                          mode_name(mode));
    }
}

ldpc::PCM sparse_surface_style_pcm() {
    constexpr int bits = 6287;
    constexpr int live_words = 43;
    constexpr int edges = 374;
    std::vector<int> row;
    row.reserve(edges);
    for (int edge = 0; edge < edges; ++edge) {
        const int word = edge % live_words;
        const int offset = edge / live_words;
        row.push_back(word * 64 + offset * 7);
    }
    return ldpc_test::pcm_from_rows(bits, {row});
}

ldpc::PCM dense_bb72_style_pcm() {
    constexpr int bits = 2592;
    constexpr int logicals = 12;
    constexpr int words = 41;
    std::vector<std::vector<int>> rows(
        static_cast<std::size_t>(logicals));
    for (int row = 0; row < logicals; ++row) {
        std::vector<int>& columns = rows[static_cast<std::size_t>(row)];
        columns.reserve(369);
        for (int word = 0; word < words; ++word) {
            const int width = word + 1 == words ? 32 : 64;
            for (int entry = 0; entry < 9; ++entry) {
                const int offset = (row * 11 + entry * 7) % width;
                columns.push_back(word * 64 + offset);
            }
        }
    }
    return ldpc_test::pcm_from_rows(bits, rows);
}

void check_auto_fixture_controls() {
    const ldpc::PCM tiny =
        ldpc_test::pcm_from_rows(6287, {{6286}, {}, {17}, {}, {4096}});
    const PackedLogicalProjectionPlan tiny_plan =
        PackedLogicalProjectionPlan::build(tiny);
    require(tiny_plan.mode() == PackedLogicalProjectionMode::Csr,
           "fixture/tiny: Auto did not retain CSR");

    const ldpc::PCM sparse = sparse_surface_style_pcm();
    const PackedLogicalProjectionPlan sparse_plan =
        PackedLogicalProjectionPlan::build(sparse);
    require(sparse_plan.mode() == PackedLogicalProjectionMode::SparseWords,
           "fixture/surface-d7: Auto did not select sparse words");
    require(sparse_plan.sparse_entry_count() == 43U,
           "fixture/surface-d7: sparse word count");

    const ldpc::PCM dense = dense_bb72_style_pcm();
    const PackedLogicalProjectionPlan dense_plan =
        PackedLogicalProjectionPlan::build(dense);
    require(dense_plan.mode() == PackedLogicalProjectionMode::Dense,
           "fixture/bb72: Auto did not select dense grouped-four");
    require(dense_plan.dense_word_count() ==
               static_cast<std::size_t>(dense.check_count) *
                   static_cast<std::size_t>(ldpc::gf2_words(dense.bit_count)),
           "fixture/bb72: dense word count");

    // Auto modes are still output choices only: each must match the raw CSR
    // oracle on both packed source formats.
    for (const ldpc::PCM* logicals : {&tiny, &sparse, &dense}) {
        const std::vector<std::uint8_t> hard = hard_bits(logicals->bit_count);
        const std::vector<std::uint8_t> expected = ldpc_test::syndrome_of(*logicals, hard);
        const std::vector<std::uint64_t> words = pack_words(hard);
        const std::vector<std::uint8_t> bytes = pack_bytes(hard);
        const PackedLogicalProjectionPlan plan =
            PackedLogicalProjectionPlan::build(*logicals);
        std::vector<std::uint8_t> actual(expected.size(), 0xC3U);
        plan.project_words(words.data(), actual);
        require(actual == expected, "fixture/auto: word source/oracle");
        std::fill(actual.begin(), actual.end(), 0x3CU);
        plan.project_bytes(bytes.data(), actual);
        require(actual == expected, "fixture/auto: byte source/oracle");
    }
}

// Rows `rows` x `bits`, row r holding every bit with (5 bit + 3 r) % 7 != 0.
ldpc::PCM dense_rows_pcm(int bits, int rows) {
    std::vector<std::vector<int>> out(static_cast<std::size_t>(rows));
    for (int row = 0; row < rows; ++row) {
        for (int bit = 0; bit < bits; ++bit) {
            if ((bit * 5 + row * 3) % 7 != 0) {
                out[static_cast<std::size_t>(row)].push_back(bit);
            }
        }
    }
    return ldpc_test::pcm_from_rows(bits, out);
}

// `weight` distinct set bits, the last bit among them.
std::vector<std::uint8_t> light_bits(int bits, std::size_t weight) {
    std::vector<std::uint8_t> hard(static_cast<std::size_t>(bits), 0U);
    std::size_t set = 0;
    for (int step = 0; set < weight && step < 4 * bits; ++step) {
        const int bit = step == 0 ? bits - 1 : (step * 37 + 5) % bits;
        if (hard[static_cast<std::size_t>(bit)] == 0U) {
            hard[static_cast<std::size_t>(bit)] = 1U;
            ++set;
        }
    }
    return hard;
}

void check_sparse_columns() {
    struct Case {
        ldpc::PCM logicals;
        bool columns;
    };
    const std::vector<Case> cases = {
        {dense_rows_pcm(63, 12), true},   {dense_rows_pcm(64, 12), true},
        {dense_rows_pcm(65, 12), true},   {dense_bb72_style_pcm(), true},
        {dense_rows_pcm(130, 65), true},  {dense_rows_pcm(130, 300), false},
        {sparse_surface_style_pcm(), false}};
    for (const Case& item : cases) {
        const ldpc::PCM& logicals = item.logicals;
        const PackedLogicalProjectionPlan plan =
            PackedLogicalProjectionPlan::build(
                logicals, PackedLogicalProjectionMode::Auto,
                /*sparse_columns=*/true);
        const std::string label = "columns/N=" +
                                  std::to_string(logicals.bit_count) + "/O=" +
                                  std::to_string(logicals.check_count);
        require((plan.sparse_limit() != 0) == item.columns,
               label + ": the column form is kept where it pays");
        const std::size_t limit = plan.sparse_limit();
        const int bits = logicals.bit_count;
        std::vector<std::vector<std::uint8_t>> sources = {
            light_bits(bits, 0), light_bits(bits, 1), light_bits(bits, 2),
            hard_bits(bits)};
        if (limit != 0) {
            sources.push_back(light_bits(bits, limit));
            sources.push_back(light_bits(bits, limit + 1U));
        }
        std::vector<std::uint8_t> scratch(
            static_cast<std::size_t>(plan.words()) * 8U, 0U);
        for (const std::vector<std::uint8_t>& hard : sources) {
            const std::vector<std::uint8_t> expected = ldpc_test::syndrome_of(logicals, hard);
            const std::vector<std::uint64_t> words = pack_words(hard);
            const std::vector<std::uint8_t> bytes = pack_bytes(hard);
            std::vector<std::uint8_t> actual(expected.size(), 0xA5U);
            plan.project_words(words.data(), actual);
            require(actual == expected, label + ": word source/oracle");
            std::fill(actual.begin(), actual.end(), 0x5AU);
            plan.project_bytes(bytes.data(), actual);
            require(actual == expected, label + ": byte source/oracle");
            std::fill(actual.begin(), actual.end(), 0x3CU);
            plan.project_unpacked(hard, scratch, actual);
            require(actual == expected, label + ": unpacked source/oracle");
        }
    }
}

}  // namespace

int main() {
    // Sparse-word construction reserves by CSR entries but combines many
    // of them into one word; capacity accounting must retain that excess.
    const auto reserved = PackedLogicalProjectionPlan::build(
        ldpc_test::pcm_from_rows(128, {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}}),
        PackedLogicalProjectionMode::SparseWords);
    require(reserved.sparse_entry_count() == 1 &&
               reserved.retained_bytes() > reserved.payload_bytes(),
           "retained bytes include unused sparse-word reservation");
    // The projection counts input and observable words, including the last
    // partial word of the largest supported dimension.
    for (int tail = 0; tail <= 128; ++tail) {
        const int bits = std::numeric_limits<int>::max() - tail;
        const auto expected = (static_cast<std::size_t>(bits) + 63U) / 64U;
        require(static_cast<std::size_t>(ldpc::gf2_words(bits)) == expected,
               "word count at the signed dimension limit");
    }
    check_forced_modes_at_boundaries();
    check_word_combination();
    check_mutated_duplicate_rejection();
    check_auto_fixture_controls();
    check_sparse_columns();
    return finish();
}
