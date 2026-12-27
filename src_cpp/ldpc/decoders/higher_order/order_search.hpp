// order_search.hpp
//
// The search of a higher-order repair (higher_order_decoder.hpp): given a correction that satisfies the syndrome, it
// tries others that satisfy it too and keeps the cheapest. OSD-E and OSD-CS search over all columns, LSD-E and LSD-CS
// over the columns of each cluster.
//
// 1. The columns are taken by ascending key, ties by column. The pivots are the greedy basis in that order. Every other
//    column is free: toggling it together with its image, the pivots that sum to it, leaves H x unchanged.
// 2. e0 is the solution on the pivots alone, for the syndrome that the given correction has on these columns.
// 3. The candidates are e0 with free columns toggled: every subset of the first `order` (Exhaustive), or every free
//    column alone and every pair of the first `order` (CombinationSweep).
// 4. The cheapest candidate replaces the given correction only if it is strictly cheaper. Costs are sums of int64
//    weights, so every comparison is exact. Of equal candidates Exhaustive keeps the first in Gray code order;
//    CombinationSweep prefers one column to a pair, and of the single columns the lowest.
//
// The weights must not be negative, `rank` is the rank of the columns given, and the matrix must have its column lists
// and outlive the search. Buffers are sized at construction; a run allocates nothing.

#ifndef LDPC_DECODERS_HIGHER_ORDER_ORDER_SEARCH_HPP
#define LDPC_DECODERS_HIGHER_ORDER_ORDER_SEARCH_HPP

#include "../../core/pcm.hpp"
#include "../core/gf2_dense.hpp"
#include "../core/gf2_solver.hpp"
#include "../lsd/shared/lsd_key_order.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ldpc {

enum class OrderMethod : std::uint8_t { Exhaustive, CombinationSweep };

namespace detail {

template <typename T>
class OrderSearch {
public:
    struct Column {
        T key;
        int bit;
    };

    OrderSearch(const PCM& pcm, OrderMethod method, int order)
        : pcm_(&pcm), method_(method), order_(std::min(order, pcm.bit_count)),
          check_words_(gf2_words(pcm.check_count)) {
        if (!pcm.has_csc()) LDPC_THROW("the higher orders read the matrix's column lists: call ensure_csc() first");
        if (order < 1) LDPC_THROW("the higher orders start at 1");
        if (method == OrderMethod::Exhaustive && order > 20)
            LDPC_THROW("an exhaustive search takes an order of at most 20");
        const auto rows = static_cast<std::size_t>(std::min(pcm.check_count, pcm.bit_count));
        const auto words = static_cast<std::size_t>(gf2_words(static_cast<int>(rows)));
        basis_.resize((rows + 1U) * (static_cast<std::size_t>(check_words_) + words));
        images_.resize((static_cast<std::size_t>(order_) + 1U) * words);
        e0_.resize(words);
        pivot_of_check_.resize(static_cast<std::size_t>(pcm.check_count));
        pivots_.reserve(rows);
        pivot_weight_.reserve(rows);
        columns_.reserve(static_cast<std::size_t>(pcm.bit_count));
        free_.reserve(static_cast<std::size_t>(pcm.bit_count));
        single_cost_.resize(static_cast<std::size_t>(order_));
        chosen_.reserve(static_cast<std::size_t>(order_));
    }

    std::size_t retained_bytes() const noexcept {
        return gf2_retained_bytes(basis_) + gf2_retained_bytes(images_) + gf2_retained_bytes(e0_) +
               gf2_retained_bytes(pivot_of_check_) + gf2_retained_bytes(pivots_) + gf2_retained_bytes(pivot_weight_) +
               gf2_retained_bytes(columns_) + gf2_retained_bytes(free_) + gf2_retained_bytes(single_cost_) +
               gf2_retained_bytes(chosen_);
    }

    // The columns of the next run, for the caller to fill in any order.
    std::vector<Column>& columns() noexcept { return columns_; }

    // The rank of the whole matrix.
    int matrix_rank() {
        columns_.clear();
        for (int bit = 0; bit < pcm_->bit_count; ++bit) columns_.push_back({T{0}, bit});
        eliminate(std::min(pcm_->check_count, pcm_->bit_count), 0);
        return static_cast<int>(pivots_.size());
    }

    // Lower the weight of `correction`, one byte a bit, over the columns; whether it changed.
    bool run(int rank, const std::int64_t* weight, std::uint8_t* correction) {
        eliminate(rank, order_);
        pivot_weight_.clear();
        for (const int bit : pivots_) pivot_weight_.push_back(weight[bit]);
        const int words = coef_words_;
        std::uint64_t* const e0 = e0_.data();
        std::fill_n(e0, words, 0ULL);
        std::int64_t given = 0;
        for (const Column& column : columns_) {
            if ((correction[column.bit] & 1U) == 0U) continue;
            given += weight[column.bit];
            add_image(column.bit, e0);
        }
        // Every cost is a change from e0's, and `best` is {cost, column}.
        given += flip_cost([=](int word) { return e0[word]; }, e0);
        std::pair<std::int64_t, int> best{0, -1};
        chosen_.clear();
        const int width = std::min(order_, static_cast<int>(free_.size()));
        for (int at = 0; at < width; ++at) {
            const int bit = free_[static_cast<std::size_t>(at)];
            std::uint64_t* const own = image(at);
            std::fill_n(own, words, 0ULL);
            add_image(bit, own);
            single_cost_[static_cast<std::size_t>(at)] =
                weight[bit] + flip_cost([=](int word) { return own[word]; }, e0);
        }
        if (method_ == OrderMethod::Exhaustive) {
            // Gray code: a step toggles one free column of the candidate held in e0, and the walk ends on the last
            // column alone.
            std::int64_t cost = 0;
            std::uint64_t on = 0, winner = 0;
            for (std::uint64_t step = 1; step < std::uint64_t{1} << width; ++step) {
                const int at = std::countr_zero(step);
                const std::uint64_t* const own = image(at);
                const std::int64_t bit_weight = weight[free_[static_cast<std::size_t>(at)]];
                cost += flip_cost([=](int word) { return own[word]; }, e0);
                cost += (on >> at) & 1U ? -bit_weight : bit_weight;
                on ^= std::uint64_t{1} << at;
                gf2_xor_row(e0, own, words);
                if (cost < best.first) {
                    best.first = cost;
                    winner = on;
                }
            }
            if (width > 0) gf2_xor_row(e0, image(width - 1), words);
            for (; winner != 0U; winner &= winner - 1U)
                chosen_.push_back(free_[static_cast<std::size_t>(std::countr_zero(winner))]);
        } else {
            // One free column. A pivot is its own image and never lowers the cost, so the walk takes every column.
            // What a column removes from e0 is priced first: most columns end there.
            std::uint64_t* const own = image(order_);
            for (const Column& column : columns_) {
                std::fill_n(own, words, 0ULL);
                add_image(column.bit, own);
                std::int64_t cost = weight[column.bit] + flip_cost([=](int word) { return own[word] & e0[word]; }, e0);
                if (cost > best.first) continue;
                cost += flip_cost([=](int word) { return own[word] & ~e0[word]; }, e0);
                best = std::min(best, {cost, column.bit});
            }
            if (best.second >= 0) chosen_.push_back(best.second);
            // Two of the first `order`: the pivots in both images flip twice.
            for (int first = 0; first < width; ++first) {
                for (int second = first + 1; second < width; ++second) {
                    const std::uint64_t *const a = image(first), *const b = image(second);
                    const std::int64_t cost =
                        single_cost_[static_cast<std::size_t>(first)] + single_cost_[static_cast<std::size_t>(second)] -
                        2 * flip_cost([=](int word) { return a[word] & b[word]; }, e0);
                    if (cost >= best.first) continue;
                    best.first = cost;
                    chosen_.assign({free_[static_cast<std::size_t>(first)], free_[static_cast<std::size_t>(second)]});
                }
            }
        }
        if (best.first >= given) return false;
        for (const Column& column : columns_) correction[column.bit] = 0U;
        for (const int bit : chosen_) {
            add_image(bit, e0);
            correction[bit] = 1U;
        }
        for (std::size_t at = 0; at < pivots_.size(); ++at)
            correction[pivots_[at]] = static_cast<std::uint8_t>(gf2_get_bit(e0, static_cast<int>(at)));
        return true;
    }

private:
    std::uint64_t* basis_row(std::size_t at) noexcept {
        return basis_.data() + at * static_cast<std::size_t>(check_words_ + coef_words_);
    }
    std::uint64_t* image(int at) noexcept { return images_.data() + static_cast<std::ptrdiff_t>(at) * coef_words_; }

    // The greedy basis in key order, until `rank` pivots and `free` free columns are found. A basis row is a sum of
    // pivot columns: its check words hold its own pivot check and no other row's, its coefficient words the pivots.
    void eliminate(int rank, int free) {
        coef_words_ = gf2_words(rank);
        const int words = check_words_ + coef_words_;
        std::fill(pivot_of_check_.begin(), pivot_of_check_.end(), -1);
        pivots_.clear();
        free_.clear();
        std::size_t sorted = 0;
        for (std::size_t at = 0; at < columns_.size() && (static_cast<int>(pivots_.size()) < rank ||
                                                          static_cast<int>(free_.size()) < free); ++at) {
            if (at == sorted) sorted = sort_more(sorted, static_cast<std::size_t>(rank + free));
            const int bit = columns_[at].bit;
            std::uint64_t* const row = basis_row(pivots_.size());
            std::fill_n(row, words, 0ULL);
            const auto checks = checks_of(bit);
            for (const int* check = checks.first; check != checks.second; ++check) gf2_toggle_bit(row, *check);
            for (const int* check = checks.first; check != checks.second; ++check) {
                const int pivot = pivot_of_check_[static_cast<std::size_t>(*check)];
                if (pivot >= 0) gf2_xor_row(row, basis_row(static_cast<std::size_t>(pivot)), words);
            }
            int word = 0;
            while (word < check_words_ && row[word] == 0U) ++word;
            if (word == check_words_) {
                free_.push_back(bit);
                continue;
            }
            const int lead = word * 64 + std::countr_zero(row[word]);
            const int index = static_cast<int>(pivots_.size());
            assert(index < rank);
            gf2_set_bit(row + check_words_, index);
            for (int other = 0; other < index; ++other) {
                std::uint64_t* const above = basis_row(static_cast<std::size_t>(other));
                if (gf2_get_bit(above, lead)) gf2_xor_row(above, row, words);
            }
            pivot_of_check_[static_cast<std::size_t>(lead)] = index;
            pivots_.push_back(bit);
        }
    }

    // Extend the sorted prefix of the columns: the elimination reads a part of them.
    std::size_t sort_more(std::size_t sorted, std::size_t step) {
        const auto before = [](const Column& a, const Column& b) {
            return lsd_detail::key_cheaper(a.key, b.key) || (!lsd_detail::key_cheaper(b.key, a.key) && a.bit < b.bit);
        };
        const std::size_t next = std::min(columns_.size(), 2U * sorted + step);
        const auto begin = columns_.begin();
        std::nth_element(begin + static_cast<std::ptrdiff_t>(sorted), begin + static_cast<std::ptrdiff_t>(next),
                         columns_.end(), before);
        std::sort(begin + static_cast<std::ptrdiff_t>(sorted), begin + static_cast<std::ptrdiff_t>(next), before);
        return next;
    }

    std::pair<const int*, const int*> checks_of(int bit) const noexcept {
        const int* const checks = pcm_->csc_ind.data();
        return {checks + pcm_->csc_ptr[static_cast<std::size_t>(bit)],
                checks + pcm_->csc_ptr[static_cast<std::size_t>(bit) + 1U]};
    }

    // XOR the pivots that sum to column `bit` onto `coef`.
    void add_image(int bit, std::uint64_t* coef) noexcept {
        const auto checks = checks_of(bit);
        for (const int* check = checks.first; check != checks.second; ++check) {
            const int pivot = pivot_of_check_[static_cast<std::size_t>(*check)];
            if (pivot >= 0) gf2_xor_row(coef, basis_row(static_cast<std::size_t>(pivot)) + check_words_, coef_words_);
        }
    }

    // The change in weight when the pivots in `toggled(word)` flip from the state `on`.
    template <class Word>
    std::int64_t flip_cost(Word toggled, const std::uint64_t* on) const noexcept {
        std::int64_t sum = 0;
        for (int word = 0; word < coef_words_; ++word) {
            const std::int64_t* const weight = pivot_weight_.data() + static_cast<std::ptrdiff_t>(word) * 64;
            for (std::uint64_t left = toggled(word); left != 0U; left &= left - 1U) {
                const int at = std::countr_zero(left);
                sum += (on[word] >> at) & 1U ? -weight[at] : weight[at];
            }
        }
        return sum;
    }

    const PCM* pcm_;
    OrderMethod method_;
    int order_;
    int check_words_;
    int coef_words_ = 0;
    std::vector<std::uint64_t> basis_;
    std::vector<std::uint64_t> images_;  // the first `order` free columns' images, then one scratch row
    std::vector<std::uint64_t> e0_;
    std::vector<int> pivot_of_check_;
    std::vector<int> pivots_;
    std::vector<std::int64_t> pivot_weight_;
    std::vector<Column> columns_;
    std::vector<int> free_;
    std::vector<std::int64_t> single_cost_;
    std::vector<int> chosen_;
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_HIGHER_ORDER_ORDER_SEARCH_HPP
