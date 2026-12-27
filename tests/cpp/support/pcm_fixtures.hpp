// pcm_fixtures.hpp
//
// The check matrices and syndromes that several native probes draw. A fixture's
// draws depend on the order the generator is called in, so a change here changes
// every fixture that uses it. Test support only: nothing in src_cpp includes it.

#ifndef LDPC_TESTS_CPP_SUPPORT_PCM_FIXTURES_HPP
#define LDPC_TESTS_CPP_SUPPORT_PCM_FIXTURES_HPP

#include "ldpc/core/pcm.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace ldpc_test {

// The matrix whose row i holds the columns rows[i], in their order.
inline ldpc::PCM pcm_from_rows(int bit_count, const std::vector<std::vector<int>>& rows) {
    std::vector<int> csr_ptr{0};
    std::vector<int> csr_ind;
    for (const auto& row : rows) {
        csr_ind.insert(csr_ind.end(), row.begin(), row.end());
        csr_ptr.push_back(static_cast<int>(csr_ind.size()));
    }
    return ldpc::PCM(static_cast<int>(rows.size()), bit_count, csr_ptr, csr_ind);
}

// The matrix whose column j holds the rows columns[j].
inline ldpc::PCM pcm_from_columns(int check_count, const std::vector<std::vector<int>>& columns) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(check_count));
    for (std::size_t bit = 0; bit < columns.size(); ++bit) {
        for (const int check : columns[bit]) rows[static_cast<std::size_t>(check)].push_back(static_cast<int>(bit));
    }
    return pcm_from_rows(static_cast<int>(columns.size()), rows);
}

// The matrix whose entry (check, bit) is `entry(check, bit)`.
template <typename Entry>
ldpc::PCM pcm_where(int check_count, int bit_count, Entry&& entry) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(check_count));
    for (int check = 0; check < check_count; ++check) {
        for (int bit = 0; bit < bit_count; ++bit) {
            if (entry(check, bit)) rows[static_cast<std::size_t>(check)].push_back(bit);
        }
    }
    return pcm_from_rows(bit_count, rows);
}

inline ldpc::PCM hamming_pcm() { return pcm_from_rows(7, {{0, 2, 4, 6}, {1, 2, 5, 6}, {3, 4, 5, 6}}); }

// A code of column weight three: `draw(bit)` picks a row, again when the row holds the bit already.
template <std::invocable<int> Draw>
ldpc::PCM weight_three_pcm(int check_count, int bit_count, Draw&& draw) {
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(check_count));
    for (int bit = 0; bit < bit_count; ++bit) {
        for (int placed = 0; placed < 3;) {
            auto& row = rows[static_cast<std::size_t>(draw(bit))];
            if (!row.empty() && row.back() == bit) continue;
            row.push_back(bit);
            ++placed;
        }
    }
    return pcm_from_rows(bit_count, rows);
}

inline ldpc::PCM weight_three_pcm(int check_count, int bit_count, std::uint32_t seed) {
    return weight_three_pcm(check_count, bit_count, [&, rng = std::mt19937(seed)](int) mutable {
        return rng() % static_cast<std::uint32_t>(check_count);
    });
}

// Layers of `rows_per_layer` rows of one degree, which the node-lane gate adopts. Consecutive layers are shifted by one
// column, so they conflict.
inline ldpc::PCM layered_pcm(int layers, int rows_per_layer, int degree) {
    const int bit_count = rows_per_layer * degree;
    std::vector<std::vector<int>> rows;
    for (int layer = 0; layer < layers; ++layer) {
        for (int local = 0; local < rows_per_layer; ++local) {
            auto& row = rows.emplace_back();
            for (int slot = 0; slot < degree; ++slot) row.push_back((local * degree + slot + layer) % bit_count);
            std::sort(row.begin(), row.end());
        }
    }
    return pcm_from_rows(bit_count, rows);
}

// Dense bit i * bit_count + j of `pattern` is entry (check i, bit j).
inline ldpc::PCM dense_pattern(int check_count, int bit_count, uint32_t pattern) {
    std::vector<int> csr_ptr(static_cast<size_t>(check_count) + 1, 0);
    std::vector<int> csr_ind;
    for (int check = 0; check < check_count; ++check) {
        for (int bit = 0; bit < bit_count; ++bit) {
            const int index = check * bit_count + bit;
            if (((pattern >> index) & 1U) != 0U) {
                csr_ind.push_back(bit);
            }
        }
        csr_ptr[static_cast<size_t>(check) + 1] = static_cast<int>(csr_ind.size());
    }
    return ldpc::PCM(check_count, bit_count, csr_ptr, csr_ind);
}

// Sparse random matrix with the structural hazards the wavefront has to
// survive: rows of weight zero and columns no row touches. This random fixture
// canonicalises each row before constructing the strict PCM.
inline ldpc::PCM random_pcm(std::mt19937_64& rng, int check_count, int bit_count,
                            int max_row_weight) {
    std::vector<int> csr_ptr(static_cast<size_t>(check_count) + 1, 0);
    std::vector<int> csr_ind;
    std::uniform_int_distribution<int> weight_dist(0, max_row_weight);
    std::uniform_int_distribution<int> bit_dist(0, std::max(0, bit_count - 1));
    for (int check = 0; check < check_count; ++check) {
        const int weight = bit_count == 0 ? 0 : weight_dist(rng);
        std::vector<int> row;
        for (int entry = 0; entry < weight; ++entry) {
            const int bit = bit_dist(rng);
            if (std::find(row.begin(), row.end(), bit) == row.end()) {
                row.push_back(bit);
            }
        }
        std::sort(row.begin(), row.end());
        for (int bit : row) {
            csr_ind.push_back(bit);
        }
        csr_ptr[static_cast<size_t>(check) + 1] = static_cast<int>(csr_ind.size());
    }
    return ldpc::PCM(check_count, bit_count, csr_ptr, csr_ind);
}

inline std::vector<uint8_t> random_syndrome(std::mt19937_64& rng, int check_count,
                                            int one_in) {
    std::vector<uint8_t> syndrome(static_cast<size_t>(check_count), 0U);
    std::uniform_int_distribution<int> dist(0, std::max(1, one_in) - 1);
    for (int check = 0; check < check_count; ++check) {
        syndrome[static_cast<size_t>(check)] =
            dist(rng) == 0 ? uint8_t{1} : uint8_t{0};
    }
    return syndrome;
}

// The syndromes of `shots` random errors that flip each bit with probability `rate`.
inline std::vector<std::vector<std::uint8_t>> make_syndromes(const ldpc::PCM& pcm, std::size_t shots,
                                                             double rate, unsigned seed) {
    std::mt19937 rng(seed);
    std::bernoulli_distribution flip(rate);
    std::vector<std::vector<std::uint8_t>> out(
        shots, std::vector<std::uint8_t>(static_cast<std::size_t>(pcm.check_count)));
    for (auto& syndrome : out) {
        for (int bit = 0; bit < pcm.bit_count; ++bit) {
            if (!flip(rng)) {
                continue;
            }
            for (int row = 0; row < pcm.check_count; ++row) {
                for (int edge = pcm.csr_ptr[static_cast<std::size_t>(row)];
                     edge < pcm.csr_ptr[static_cast<std::size_t>(row) + 1];
                     ++edge) {
                    if (pcm.csr_ind[static_cast<std::size_t>(edge)] == bit) {
                        syndrome[static_cast<std::size_t>(row)] ^= 1U;
                    }
                }
            }
        }
    }
    return out;
}

// The first `count` syndromes of `make_syndromes` that hold a one.
inline std::vector<std::vector<std::uint8_t>> nonzero_syndromes(const ldpc::PCM& pcm, std::size_t count, double rate,
                                                                unsigned seed) {
    auto out = make_syndromes(pcm, 2 * count, rate, seed);
    std::erase_if(out, [](const auto& syndrome) { return std::find(syndrome.begin(), syndrome.end(), 1) == syndrome.end(); });
    out.resize(std::min(count, out.size()));
    return out;
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_PCM_FIXTURES_HPP
