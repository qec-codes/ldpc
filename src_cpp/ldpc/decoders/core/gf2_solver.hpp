// gf2_solver.hpp
//
// The two elimination solvers over GF(2). They share only this file and the
// packed-row helpers of gf2_dense.hpp.
//
// - Gf2ColumnEchelonSolver, for LSD: the columns of a cluster arrive one at a
//   time and each is reduced against the basis so far. It carries the residual
//   s XOR H x of the columns and checks admitted, which is exact only right
//   after reduce().
// - Gf2RowEchelonSolver, for OSD: eliminates the whole matrix row by row and
//   picks each pivot column by reliability. It carries a copy of the syndrome
//   through every row operation, so that copy is exact at every step.
//
// Rules a change must keep:
//
// - Word windows: a vector spans the whole matrix, but [lo, hi) bounds its
//   non-zero words. Every word outside a window is zero, and every change
//   widens the window of its target. This is what lets the XORs, the pivot
//   searches and the copies skip words.
// - A reduced column is recorded at the width it uses (Gf2BasisPool), so what
//   a cluster's elimination reads lies together whatever the matrix's width.
// - configure() clears the live windows under the old split before it changes
//   the widths, and rebinds a borrowed pool.
// - After an allocation failure a solver needs a successful reset() or
//   configure().

#ifndef LDPC_DECODERS_CORE_GF2_SOLVER_HPP
#define LDPC_DECODERS_CORE_GF2_SOLVER_HPP

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "../../core/error.hpp"
#include "detail/scope_exit.hpp"
#include "gf2_dense.hpp"

namespace ldpc {

// One reduced column of a basis: its pivot check, and the word its record
// starts at in the owner's pool.
struct Gf2BasisVector {
    int pivot = -1;
    uint32_t record = 0;
};

// The reduced columns of one owner's solvers (a decoder clone), recorded one
// after another as they are admitted. A record is two words with the windows
// of its halves (first word, end), then the words inside them: those of the
// checks, then those of the coefficients. A column keeps its record when its
// cluster is absorbed. The owner clears the pool where a solve starts, and no
// solver reads a record of an earlier solve: each is configured again first.
struct Gf2BasisPool {
    std::vector<uint64_t> words;
    size_t used = 0;
    // The full-width row a column is reduced in: the check half, then the
    // coefficient half. Zero between calls.
    std::vector<uint64_t> row;
};

// Grow-only spares. An owner (a decoder clone) keeps the cleared buffers its
// slots give up as spares, so a buffer that must grow takes a fitting spare
// instead of allocating: the first that holds twice its capacity (the growth a
// vector would make) and at most twice that, else the smallest above it, else
// the largest that holds `need`. Its elements move over in order, as a
// reallocation moves them, so contents and order are unchanged; its old buffer,
// if it has storage, becomes the spare.
// Without a fitting spare the buffer grows as a vector does. A spare only ever
// comes from a buffer, and a buffer that takes one returns its own, so the
// spares never outnumber the buffers that share them.
template <typename Element>
inline void grow_from_spares(std::vector<Element>& values, size_t need,
                             std::vector<std::vector<Element>>& spares) {
    if (need <= values.capacity()) {
        return;
    }
    const size_t target = std::max(need, 2U * values.capacity());
    const size_t none = spares.size();
    size_t pick = none;
    for (size_t index = 0; index < spares.size(); ++index) {
        const size_t capacity = spares[index].capacity();
        if (capacity < need) {
            continue;
        }
        const size_t best = pick == none ? 0U : spares[pick].capacity();
        if (pick == none || (best >= target ? capacity >= target && capacity < best : capacity > best)) {
            pick = index;
            if (capacity >= target && capacity <= 2U * target) break;
        }
    }
    if (pick == none) {
        values.reserve(target);
        return;
    }
    std::vector<Element>& spare = spares[pick];
    spare.assign(std::make_move_iterator(values.begin()),
                 std::make_move_iterator(values.end()));
    values.swap(spare);
    spare.clear();
    if (spare.capacity() == 0U) {
        spare.swap(spares.back());
        spares.pop_back();
    }
}

// Park `values`' storage, cleared, as a spare when it holds more than `keep`
// elements and the spares have room for it without an allocation (their owner
// reserves one per buffer that shares them); otherwise only clear it.
template <typename Element>
inline void park_as_spare(std::vector<Element>& values, size_t keep,
                          std::vector<std::vector<Element>>& spares) noexcept {
    values.clear();
    if (values.capacity() > keep && spares.size() < spares.capacity()) {
        spares.push_back(std::move(values));
        values = std::vector<Element>();
    }
}

// Cleared basis descriptor buffers, the spares of an owner's solvers.
using Gf2BasisSpares = std::vector<std::vector<Gf2BasisVector>>;

// Retained heap of one grow-only vector, in bytes. The
// capacity: a smaller call on a grow-only pool keeps the
// larger allocation, so a retention diagnostic must
// report what is still held.
template <typename Element>
inline size_t gf2_retained_bytes(const std::vector<Element>& values) noexcept {
    return values.capacity() * sizeof(Element);
}

inline size_t gf2_retained_bytes(const Gf2BasisPool& pool) noexcept {
    return gf2_retained_bytes(pool.words) + gf2_retained_bytes(pool.row);
}

// Highest set bit across a packed word array within the half-open word range
// [lo, hi), in absolute bit-index terms (word_index * 64 + bit_in_word), or -1
// if every word in that range is zero. Descending word scan so the "top" pivot
// of a GF(2) row is found directly. Callers that track a live
// zeroed-outside-window range for `words` should treat a non-negative return
// `p` as licence to shrink their tracked `hi` to p / 64 + 1 (every word above
// that was just proven zero) and treat -1 as licence to empty the window
// entirely: both are safe because words outside the *old* [lo, hi) were
// already known to be zero.
inline int gf2_highest_set_bit(const uint64_t* words, int lo, int hi) noexcept {
    for (int word_index = hi - 1; word_index >= lo; --word_index) {
        const uint64_t word = words[static_cast<size_t>(word_index)];
        if (word != 0ULL) {
            return word_index * 64 + (63 - std::countl_zero(word));
        }
    }
    return -1;
}

// XOR the words of a window, stored from `src` on, into dst[src_lo, src_hi),
// then widen dst's tracked window to the union of its old window and src's
// window. Words of dst outside the union are untouched, which is correct
// precisely because the source is zero there. If src's window is empty this is
// a no-op (including for dst's window).
inline void gf2_windowed_xor_half(uint64_t* dst, int& dst_lo, int& dst_hi,
                                  const uint64_t* src, int src_lo,
                                  int src_hi) noexcept {
    for (int word = src_lo; word < src_hi; ++word) {
        dst[static_cast<size_t>(word)] ^= src[static_cast<size_t>(word - src_lo)];
    }
    if (src_hi > src_lo) {
        if (dst_hi > dst_lo) {
            dst_lo = std::min(dst_lo, src_lo);
            dst_hi = std::max(dst_hi, src_hi);
        } else {
            dst_lo = src_lo;
            dst_hi = src_hi;
        }
    }
}

// Exactness of the incremental form. Every basis generator is stored with its
// own distinct top pivot, so the generators are linearly independent in check
// space; the subset whose XOR equals a given residual is therefore unique, and
// so is the coefficient row that comes with it. Reducing the residual in stages
// as the basis grows (as this class does) and reducing a from-scratch residual
// against the final basis select that same unique subset, so validity and the
// emitted solution coefficients are identical, as long as every generator the
// residual has already been reduced against is still in the basis.
//
// absorb() is the one operation that can retire a generator: an incoming
// generator that reduces to zero against the receiving basis is dependent and
// is dropped, and its coefficient row (which differs from the combination of
// receiving generators that reproduces it by a nullspace vector) goes with it.
// A residual carrying that dropped generator in its history would therefore
// emit a different (still valid) solution than the from-scratch reduction.
// So absorb() folds the other solver's unreduced defect rows, kept for exactly
// this purpose in defect_rows_, and never its accumulated coefficients: the
// receiving solver's own history references only its own generators, which
// absorb() never modifies, so the "already applied is still in the basis"
// premise survives every merge and the emitted solution stays the one a
// from-scratch reduction produces.
//
// Whether a caller can retire a generator depends on its merges. LSD-0 merges
// clusters that own disjoint check sets, so its incoming generators are
// supported on coordinates the receiving basis does not touch and none of them
// can reduce to zero: the fold is behaviourally neutral there, and no
// LSD-level test discriminates the two variants.
// tests/cpp/lsd_retention.cpp carries the counterexample (merges of two
// solvers with overlapping support, where folding the reduced residual
// emits a different, still valid, solution) and is the only gate that does. A
// caller whose merges can overlap relies on the argument above and needs a test
// of its own.
class Gf2ColumnEchelonSolver {
public:
    // Bind this solver to a column map and a coefficient bit-width, then
    // reset() to a clean empty state.
    //
    // `col_ptr`/`col_ind` are a CSC column map over `check_count` checks:
    // column `bit` occupies col_ind[col_ptr[bit], col_ptr[bit + 1]). The
    // caller owns the arrays and guarantees they outlive this solver. They
    // are taken as raw pointers because this low-level solver
    // does not own matrix storage. LsdDecoder passes the one canonical PCM CSC.
    // `pool` is borrowed (not owned) and must outlive this solver, as must
    // `spares` (optional): the owner's descriptor spares, which a merge loser
    // parks its basis buffer above kSpareKeep generators into (absorb) and a
    // growing basis takes a fitting one from. A reset keeps the buffer.
    void configure(int check_count, int coeff_bit_count, const int* col_ptr,
                   const int* col_ind, Gf2BasisPool* pool,
                   Gf2BasisSpares* spares = nullptr) {
        col_ptr_ = col_ptr;
        col_ind_ = col_ind;
        pool_ = pool;
        spares_ = spares;
        const int row_words = std::max(1, gf2_words(check_count));
        const int coeff_words = std::max(1, gf2_words(coeff_bit_count));
        if ((row_words_ != row_words || coeff_words_ != coeff_words) && !resid_.empty()) {
            // Zero the old windows at their old word split: equal combined
            // widths can still have different split points.
            clear_windows();
        }
        row_words_ = row_words;
        coeff_words_ = coeff_words;
        const size_t combined = static_cast<size_t>(row_words + coeff_words);
        if (pool_->row.size() < combined) {
            pool_->row.assign(combined, 0ULL);
        }
        // pivot_slot_ persists across reset cycles (pooled solvers keep it
        // warm); only resize+zero it when the check-index space changes, and
        // start (or restart) the epoch at 1 so freshly-zeroed entries can never
        // spuriously match.
        const size_t pivot_slot_count = static_cast<size_t>(std::max(0, check_count));
        if (pivot_slot_.size() != pivot_slot_count) {
            pivot_slot_.assign(pivot_slot_count, 0ULL);
            epoch_ = 1;
        }
        reset();
    }

    // Return this solver to an empty state. Its columns' records stay in the
    // pool until the owner clears it.
    void reset() {
        basis_.clear();
        next_epoch();
        clear_windows();
        // Every buffer is all-zero now, so only a change of width writes one whole.
        const auto fit = [](std::vector<uint64_t>& row, int words) {
            if (row.size() != static_cast<size_t>(words)) row.assign(static_cast<size_t>(words), 0ULL);
        };
        fit(resid_, row_words_ + coeff_words_);
        fit(defect_rows_, row_words_);
        fit(solution_coeff_, coeff_words_);
    }

    // Insert column `bit` as a new basis generator, with its coefficient row
    // carrying a single set bit at `coeff_id`. Returns true if the column
    // contributed a fresh pivot (and is now part of the basis), false if it
    // reduced to zero against the existing basis. With `witness` given, a
    // column that reduces to zero first appends its coefficient ids there, in
    // ascending order: a set of admitted columns, this one included, whose XOR
    // is zero over every check (a nullspace witness, the LSD refinement's
    // capture).
    bool add_column(int bit, int coeff_id, std::vector<int>* witness = nullptr) {
        uint64_t* const row = pool_->row.data();
        Windows live;
        live.coeff_lo = coeff_id >> 6;
        live.coeff_hi = live.coeff_lo + 1;
        gf2_set_bit(row + row_words_, coeff_id);
        const int begin = col_ptr_[static_cast<size_t>(bit)];
        const int end = col_ptr_[static_cast<size_t>(bit + 1)];
        if (begin < end) live.rows_lo = row_words_;
        for (int edge = begin; edge < end; ++edge) {
            const int check = col_ind_[static_cast<size_t>(edge)];
            gf2_set_bit(row, check);
            live.rows_lo = std::min(live.rows_lo, check >> 6);
            live.rows_hi = std::max(live.rows_hi, (check >> 6) + 1);
        }
        return insert(live, witness);
    }

    // Fold check `check` into the residual syndrome, and record it in the
    // unreduced defect rows absorb() folds (see above the class). No reduction
    // happens here: the sweep happens at the next reduce() call.
    // Folding the same check twice is a no-op: a check
    // belongs to exactly one cluster, so a caller never needs the toggle.
    void add_defect(int check) {
        gf2_set_bit(resid_.data(), check);
        gf2_set_bit(defect_rows_.data(), check);
        const int word = check >> 6;
        if (resid_live_.rows_hi > resid_live_.rows_lo) {
            resid_live_.rows_lo = std::min(resid_live_.rows_lo, word);
            resid_live_.rows_hi = std::max(resid_live_.rows_hi, word + 1);
        } else {
            resid_live_.rows_lo = word;
            resid_live_.rows_hi = word + 1;
        }
        if (defect_hi_ > defect_lo_) {
            defect_lo_ = std::min(defect_lo_, word);
            defect_hi_ = std::max(defect_hi_, word + 1);
        } else {
            defect_lo_ = word;
            defect_hi_ = word + 1;
        }
    }

    // Reduce the residual against the current basis (descending word scan,
    // XOR-ing in generator pairs), then report whether it reduced to exactly
    // zero. If so, the corresponding coefficient row is the exact solution and
    // is copied into solution_coeff().
    bool reduce() {
        uint64_t stuck = 0ULL;
        for (int word = resid_live_.rows_hi - 1; word >= resid_live_.rows_lo; --word) {
            uint64_t current = resid_[static_cast<size_t>(word)] & ~stuck;
            while (current != 0ULL) {
                const int bit_in_word = 63 - std::countl_zero(current);
                const int pivot = word * 64 + bit_in_word;
                const uint64_t slot = pivot_slot_[static_cast<size_t>(pivot)];
                if (static_cast<uint32_t>(slot >> 32) != epoch_) {
                    stuck |= (1ULL << bit_in_word);
                } else {
                    add_record(static_cast<uint32_t>(slot), resid_.data(), resid_live_);
                }
                current = resid_[static_cast<size_t>(word)] & ~stuck;
            }
            stuck = 0ULL;
        }
        const int highest =
            gf2_highest_set_bit(resid_.data(), resid_live_.rows_lo, resid_live_.rows_hi);
        valid_ = (highest < 0);
        if (valid_) {
            resid_live_.rows_lo = resid_live_.rows_hi = 0;
            // Zero solution_coeff_'s previous window (it may hold a stale
            // solution from an earlier valid solve at a different window), then
            // copy the current residual's coeff window: everything
            // else in both buffers is already zero, so this is equivalent to a
            // full-width copy.
            for (int word = solution_lo_; word < solution_hi_; ++word) {
                solution_coeff_[static_cast<size_t>(word)] = 0ULL;
            }
            for (int word = resid_live_.coeff_lo; word < resid_live_.coeff_hi; ++word) {
                solution_coeff_[static_cast<size_t>(word)] =
                    resid_[static_cast<size_t>(row_words_ + word)];
            }
            solution_lo_ = resid_live_.coeff_lo;
            solution_hi_ = resid_live_.coeff_hi;
        } else {
            // Every word above the highest set bit's word was just proven zero.
            resid_live_.rows_hi = highest / 64 + 1;
        }
        return valid_;
    }

    // Absorb `other`'s basis and defects into this solver: admit every basis
    // generator of `other` (in order), with its record where it is unless its
    // pivot is taken here, which reduces it like a new column, then XOR-fold
    // `other`'s unreduced defect rows into this residual and into this
    // solver's own defect rows (so a chain of merges keeps working). `other`'s
    // accumulated coefficients are not folded: see above the class for why
    // that is what keeps the emitted solution exact. `other`'s basis and pivot
    // map are left empty; its defect rows and windows are untouched (its own
    // reset() reclaims them later).
    //
    // Both solvers must share a pool and be configured to the same widths.
    // Every caller configures the solvers it merges from one problem, so this
    // is an internal invariant.
    void absorb(Gf2ColumnEchelonSolver& other) {
        assert(pool_ == other.pool_ && row_words_ == other.row_words_ &&
               coeff_words_ == other.coeff_words_ &&
               "absorb() requires both solvers on one pool at the same widths");
        if (spares_ != nullptr) {
            grow_from_spares(basis_, basis_.size() + other.basis_.size(), *spares_);
        }
        for (const Gf2BasisVector& column : other.basis_) {
            if (static_cast<uint32_t>(pivot_slot_[static_cast<size_t>(column.pivot)] >> 32) != epoch_) {
                admit(column);
            } else {
                Windows live;
                add_record(column.record, pool_->row.data(), live);
                insert(live, nullptr);
            }
        }
        gf2_windowed_xor_half(resid_.data(), resid_live_.rows_lo, resid_live_.rows_hi,
                              other.defect_rows_.data() + other.defect_lo_, other.defect_lo_,
                              other.defect_hi_);
        gf2_windowed_xor_half(defect_rows_.data(), defect_lo_, defect_hi_,
                              other.defect_rows_.data() + other.defect_lo_, other.defect_lo_,
                              other.defect_hi_);
        other.basis_.clear();
        if (other.spares_ != nullptr) {
            park_as_spare(other.basis_, kSpareKeep, *other.spares_);
        }
        other.next_epoch();
    }

    bool valid() const noexcept { return valid_; }
    const std::vector<uint64_t>& solution_coeff() const noexcept {
        return solution_coeff_;
    }
    int basis_size() const noexcept { return static_cast<int>(basis_.size()); }
    // The descriptor buffer's capacity in generators and in bytes, for an
    // owner's retention census.
    size_t basis_capacity() const noexcept { return basis_.capacity(); }
    size_t basis_retained_bytes() const noexcept {
        return gf2_retained_bytes(basis_);
    }
    // Release the descriptor buffer and leave the solver empty, as reset()
    // does, without allocating: an owner's solve-exit retention trim calls it
    // on a solver whose state no later read needs. The next configure()
    // rebinds as usual.
    void discard_basis() noexcept {
        std::vector<Gf2BasisVector>().swap(basis_);
        next_epoch();
        clear_windows();
    }
    // Read-only view of the elimination state, in insertion order. Used by the
    // verification suites to compare the pivot sequence against the
    // full-width reference; the decoders themselves never read it.
    int pivot_at(int index) const noexcept {
        return basis_[static_cast<size_t>(index)].pivot;
    }
    // Grow-only heap this solver still holds, for the pool-retention
    // diagnostic. The borrowed `pool_` is not counted here: it belongs to the
    // decoder, is shared by every cluster of that clone, and is reported once
    // by its owner.
    size_t retained_bytes() const noexcept {
        return gf2_retained_bytes(pivot_slot_) + gf2_retained_bytes(resid_) +
               gf2_retained_bytes(defect_rows_) + gf2_retained_bytes(solution_coeff_) + gf2_retained_bytes(basis_);
    }

private:
    // The half-open word windows of a row's two halves; the coefficient window
    // counts from the start of its half. An empty one is lo == hi == 0.
    struct Windows {
        int rows_lo = 0, rows_hi = 0, coeff_lo = 0, coeff_hi = 0;
    };

    // Empty the pivot map by a new epoch: every slot then reads as a miss
    // until an admitted generator writes it. The uint32_t wraps back to 0
    // after 2^32 resets, where the map is zeroed so that no slot can match.
    void next_epoch() noexcept {
        if (++epoch_ == 0) {
            std::fill(pivot_slot_.begin(), pivot_slot_.end(), 0ULL);
            epoch_ = 1;
        }
    }

    // Zero the residual, the defect rows and the solution inside their
    // windows, outside of which they are zero, and leave the windows empty.
    // Every window bounds its own buffer, so this is in range at any width.
    void clear_windows() noexcept {
        const auto clear = [](std::vector<uint64_t>& row, int lo, int hi) {
            for (int word = lo; word < hi; ++word) row[static_cast<size_t>(word)] = 0ULL;
        };
        clear(resid_, resid_live_.rows_lo, resid_live_.rows_hi);
        clear(resid_, row_words_ + resid_live_.coeff_lo, row_words_ + resid_live_.coeff_hi);
        resid_live_ = Windows{};
        clear(defect_rows_, defect_lo_, defect_hi_);
        defect_lo_ = defect_hi_ = 0;
        clear(solution_coeff_, solution_lo_, solution_hi_);
        solution_lo_ = solution_hi_ = 0;
        valid_ = false;
    }

    // XOR the column recorded at `at` into `row`, a row of the full width, and
    // widen its windows.
    void add_record(uint32_t at, uint64_t* row, Windows& live) const noexcept {
        const uint64_t* const record = pool_->words.data() + at;
        const int rows_lo = static_cast<int>(record[0] >> 32), rows_hi = static_cast<int>(static_cast<uint32_t>(record[0]));
        const int coeff_lo = static_cast<int>(record[1] >> 32), coeff_hi = static_cast<int>(static_cast<uint32_t>(record[1]));
        gf2_windowed_xor_half(row, live.rows_lo, live.rows_hi, record + 2, rows_lo, rows_hi);
        gf2_windowed_xor_half(row + row_words_, live.coeff_lo, live.coeff_hi, record + 2 + (rows_hi - rows_lo), coeff_lo,
                              coeff_hi);
    }

    // Record the pool's row at its windows. Returns where the record starts.
    uint32_t record_row(const Windows& live) {
        const size_t at = pool_->used;
        const size_t size = 2U + static_cast<size_t>(live.rows_hi - live.rows_lo + live.coeff_hi - live.coeff_lo);
        if (at + size > pool_->words.size()) {
            if (at + size > std::numeric_limits<uint32_t>::max()) LDPC_THROW("an elimination over 32 GiB");
            pool_->words.resize(std::max(at + size, 2U * pool_->words.size()));
        }
        uint64_t* const record = pool_->words.data() + at;
        const uint64_t* const row = pool_->row.data();
        record[0] = static_cast<uint64_t>(live.rows_lo) << 32 | static_cast<uint64_t>(live.rows_hi);
        record[1] = static_cast<uint64_t>(live.coeff_lo) << 32 | static_cast<uint64_t>(live.coeff_hi);
        std::copy(row + row_words_ + live.coeff_lo, row + row_words_ + live.coeff_hi,
                  std::copy(row + live.rows_lo, row + live.rows_hi, record + 2));
        pool_->used = at + size;
        return static_cast<uint32_t>(at);
    }

    void admit(const Gf2BasisVector& column) {
        if (spares_ != nullptr && basis_.size() == basis_.capacity()) {
            grow_from_spares(basis_, basis_.size() + 1U, *spares_);
        }
        basis_.push_back(column);
        pivot_slot_[static_cast<size_t>(column.pivot)] = (static_cast<uint64_t>(epoch_) << 32) | column.record;
    }

    // Reduce the pool's row against the basis until either a fresh top pivot
    // is found (record and admit it, return true) or its check half is zero
    // (return false; `witness`, when given, first receives its coefficient ids
    // in ascending order). The row is zero again after it, also where an
    // allocation fails.
    bool insert(Windows live, std::vector<int>* witness) {
        uint64_t* const row = pool_->row.data();
        const detail::ScopeExit clear([&]() noexcept {
            std::fill(row + live.rows_lo, row + live.rows_hi, 0ULL);
            std::fill(row + row_words_ + live.coeff_lo, row + row_words_ + live.coeff_hi, 0ULL);
        });
        while (true) {
            const int pivot = gf2_highest_set_bit(row, live.rows_lo, live.rows_hi);
            if (pivot < 0) {
                if (witness != nullptr) {
                    for (int word = live.coeff_lo; word < live.coeff_hi; ++word) {
                        for (uint64_t bits = row[row_words_ + word]; bits != 0ULL; bits &= bits - 1ULL) {
                            witness->push_back(word * 64 + std::countr_zero(bits));
                        }
                    }
                }
                return false;
            }
            // Every word above the pivot's word was just proven zero.
            live.rows_hi = pivot / 64 + 1;
            const uint64_t slot = pivot_slot_[static_cast<size_t>(pivot)];
            if (static_cast<uint32_t>(slot >> 32) != epoch_) {
                admit({pivot, record_row(live)});
                return true;
            }
            add_record(static_cast<uint32_t>(slot), row, live);
        }
    }

    const int* col_ptr_ = nullptr;
    const int* col_ind_ = nullptr;
    Gf2BasisPool* pool_ = nullptr;
    // A basis buffer of at most this many generators stays with its solver.
    static constexpr size_t kSpareKeep = 16;
    Gf2BasisSpares* spares_ = nullptr;
    int row_words_ = 1;
    int coeff_words_ = 1;
    // Epoch-stamped flat array from a pivot check to its generator's record.
    // Each entry packs (epoch << 32) | record; a slot is live only when
    // its stamped epoch matches epoch_, so reset()/absorb() can invalidate
    // every pivot in O(1) via `++epoch_` instead of clearing the map.
    std::vector<uint64_t> pivot_slot_;
    uint32_t epoch_ = 0;
    std::vector<Gf2BasisVector> basis_;
    // Combined residual buffer, a row of the full width: rows half at
    // [0, row_words_), coeff half at [row_words_, row_words_ + coeff_words_),
    // all-zero outside its windows.
    std::vector<uint64_t> resid_;
    Windows resid_live_;
    // Every defect this solver was given, in check space and never reduced:
    // the operand absorb() folds into the receiving residual. Same half-open
    // word window discipline as everything else here.
    std::vector<uint64_t> defect_rows_;
    int defect_lo_ = 0;
    int defect_hi_ = 0;
    std::vector<uint64_t> solution_coeff_;
    // Word window (relative to solution_coeff_ itself, no offset) outside of
    // which solution_coeff_ is guaranteed all-zero.
    int solution_lo_ = 0;
    int solution_hi_ = 0;
    bool valid_ = false;
};

// ---------------------------------------------------------------------------
// Row echelon
// ---------------------------------------------------------------------------

// Verification-only decision trace for Gf2RowEchelonSolver. LDPC_OSD_TRACE is
// never defined by the library build, by any CMake option or by any public
// setting: only the C++ program
// tests/cpp/osd_solver_parity.cpp defines it, for its own
// translation unit, so that it can compare this solver's decisions against
// the plain elimination that the program keeps as its reference, event
// for event. With the macro undefined every hook
// below compiles away and the solver carries no sink pointer, no branch and no
// state.
#ifdef LDPC_OSD_TRACE
namespace gf2_row_trace {
enum : long long {
    kPivot = 1,    // pivot row position, source row position, pivot column
    kRank = 2,     // pivot rows fixed by the forward pass
    kBackSub = 3,  // row, its pivot column, the bit back-substitution emitted
};

// Verification-only path counters, so the parity gate can assert it actually
// drove the lazy rows and both
// enumeration strategies.
inline long long& materializations() {
    static thread_local long long value = 0;
    return value;
}
inline long long& fused_copy_xors() {
    static thread_local long long value = 0;
    return value;
}
inline long long& sparse_sweeps() {
    static thread_local long long value = 0;
    return value;
}
inline long long& dense_sweeps() {
    static thread_local long long value = 0;
    return value;
}
inline long long& block_min_builds() {
    static thread_local long long value = 0;
    return value;
}
inline long long& block_min_skips() {
    static thread_local long long value = 0;
    return value;
}
// A first-touch copy whose window the XOR widens.
inline long long& first_touch_window_widenings() {
    static thread_local long long value = 0;
    return value;
}
}  // namespace gf2_row_trace
#define LDPC_OSD_TRACE_PUSH(...) trace_push(__VA_ARGS__)
#else
#define LDPC_OSD_TRACE_PUSH(...)  \
    do {                          \
    } while (false)
#endif

// One packed parity-check matrix plus the immutable index the row-echelon
// solver reads: the column -> row incidence list (CSC) of the pristine matrix
// and each pristine row's support word window. Both are functions of the
// matrix alone, so they are built once per decoder and shared by every clone
// through the same shared_ptr the packed matrix itself travels on: a worker
// pool of T clones pays for one index. The matrix is owned here (not
// merely pointed at) so a clone cannot outlive the words its index describes.
struct Gf2RowMatrixIndex {
    // Owning handle; `rows` is matrix->data(), or nullptr for a matrix with no
    // words at all (zero checks or zero bits), which is the ordinary
    // representation of those degenerate shapes.
    std::shared_ptr<const std::vector<uint64_t>> matrix;
    const uint64_t* rows = nullptr;
    int check_count = 0;
    int bit_count = 0;
    int words = 0;
    // csc_ptr[c] .. csc_ptr[c + 1] index csc_ind, which lists (ascending) the
    // rows of the pristine matrix whose column c is set. Padding bits above
    // bit_count are excluded, exactly as the elimination's own scans exclude
    // them.
    std::vector<int32_t> csc_ptr;
    std::vector<int32_t> csc_ind;
    // Half-open word window [row_lo[r], row_hi[r]) outside of which pristine
    // row r is all-zero; empty rows carry lo == hi == 0.
    std::vector<int32_t> row_lo;
    std::vector<int32_t> row_hi;
};

// Build the index for `packed_rows` (check_count x gf2_words(bit_count) packed
// rows, last-word padding zero as gf2_pack_csr guarantees).
inline std::shared_ptr<const Gf2RowMatrixIndex> gf2_build_row_matrix_index(
    std::shared_ptr<const std::vector<uint64_t>> packed_rows, int check_count,
    int bit_count) {
    auto index = std::make_shared<Gf2RowMatrixIndex>();
    index->matrix = std::move(packed_rows);
    index->check_count = check_count;
    index->bit_count = bit_count;
    index->words = gf2_words(bit_count);
    index->row_lo.assign(static_cast<size_t>(check_count), 0);
    index->row_hi.assign(static_cast<size_t>(check_count), 0);
    index->csc_ptr.assign(static_cast<size_t>(bit_count) + 1, 0);
    if (!index->matrix || index->matrix->empty()) {
        // Zero checks or zero bits: no words, no incidence, and the all-zero
        // windows above are already the right answer.
        return index;
    }
    index->rows = index->matrix->data();
    const uint64_t* const rows = index->rows;
    const int words = index->words;
    int nnz = 0;
    for (int r = 0; r < check_count; ++r) {
        const uint64_t* row = rows + static_cast<size_t>(r) * static_cast<size_t>(words);
        int lo = words;
        int hi = 0;
        for (int w = 0; w < words; ++w) {
            uint64_t bits = row[static_cast<size_t>(w)];
            if (bits == 0ULL) {
                continue;
            }
            if (w < lo) {
                lo = w;
            }
            hi = w + 1;
            while (bits != 0ULL) {
                const int col = w * 64 + std::countr_zero(bits);
                bits &= bits - 1ULL;
                if (col >= bit_count) {
                    continue;
                }
                ++index->csc_ptr[static_cast<size_t>(col) + 1];
                ++nnz;
            }
        }
        if (lo > hi) {  // an all-zero row keeps the empty window
            lo = 0;
            hi = 0;
        }
        index->row_lo[static_cast<size_t>(r)] = lo;
        index->row_hi[static_cast<size_t>(r)] = hi;
    }
    for (int c = 0; c < bit_count; ++c) {
        index->csc_ptr[static_cast<size_t>(c) + 1] += index->csc_ptr[static_cast<size_t>(c)];
    }
    index->csc_ind.assign(static_cast<size_t>(nnz), 0);
    std::vector<int32_t> fill(index->csc_ptr.begin(), index->csc_ptr.end() - 1);
    for (int r = 0; r < check_count; ++r) {
        const uint64_t* row = rows + static_cast<size_t>(r) * static_cast<size_t>(words);
        for (int w = index->row_lo[static_cast<size_t>(r)];
             w < index->row_hi[static_cast<size_t>(r)]; ++w) {
            uint64_t bits = row[static_cast<size_t>(w)];
            while (bits != 0ULL) {
                const int col = w * 64 + std::countr_zero(bits);
                bits &= bits - 1ULL;
                if (col >= bit_count) {
                    continue;
                }
                index->csc_ind[static_cast<size_t>(fill[static_cast<size_t>(col)]++)] =
                    static_cast<int32_t>(r);
            }
        }
    }
    return index;
}

// Gf2RowEchelonSolver: row echelon: the OSD-0 pivot rule, the two search
// passes, the swap, the XOR set and the back-substitution, in that order.
//
// Geometry: the matrix is addressed row by row and eliminated toward row
// echelon form; a pivot is a (row position, column) pair fixed by the forward
// pass, and rank is the number of positions that found one. Per candidate row
// the pivot column is the lowest signed-LLR column of that row's still-set
// support, ascending index order breaking ties: OSD-0's
// information-set choice, which is why the one comparison it
// needs makes solve() (and only solve()) a template.
//
// The right-hand side is a working syndrome: a copy of the caller's syndrome,
// XOR-updated in lockstep with every row operation, so at every point of the
// forward pass it already equals the syndrome of the partially eliminated
// matrix. A zero working syndrome once elimination stops is therefore a direct
// proof that H*x = s (row operations preserve the solution set, and every
// dependent row's bit already reflects its reduction to a combination of pivot
// rows), so solve() only asserts the full verification.
//
// Two things make it cheaper than a full-width rebuild, and
// neither can change a decision:
//
//   * Lazy rows. A row starts as a read-only view into the pristine matrix and
//     is copied into a private working slot only when it is first mutated, so
//     a shot that fast-exits after a handful of pivots pays for the
//     rows it touched alone. A slot is kept all-zero
//     outside the window of the row it holds, so the copy takes that window
//     only. A swap exchanges views. Contents are identical to the
//     eager copy either way; only the moment of copying differs. Per-shot
//     restore is O(rows actually changed), plus each private row's window,
//     which it zeroes, because every mutated position is recorded in
//     changed_rows_ and every written solution column in sol_cols_, so the
//     next shot undoes exactly what
//     the last one did.
//
//   * Candidate enumeration. A row below the pivot can hold the pivot bit only
//     if its pristine image holds it (its label is in the pivot column's CSC
//     list) or its content has changed since (its label is in touched_); any
//     other row's bit is provably zero, so skipping its test is exact. Deep
//     eliminations make that union nearly dense, where a direct probe of every
//     row below the pivot is cheaper per test, so each pivot picks the cheaper
//     of the two by estimated size. Both strategies XOR exactly the same set of
//     rows (XOR commutes and the syndrome bookkeeping is per row), so the
//     choice is invisible in the output.
//
// Word windows [row_lo_, row_hi_) bound pivot-column selection, the XOR and the
// back-substitution parity to the span in which a row can be nonzero; they
// widen on XOR by the pivot's window and are only ever a superset of the
// support, so every skipped word is provably zero.
//
// Not templated on the LLR type at class level: T is needed only to compare
// reliabilities while choosing a pivot column, so only solve() is a template
// and every buffer is sized once by configure() and reused shot after shot.
class Gf2RowEchelonSolver {
public:
    // Bind to a matrix index (see gf2_build_row_matrix_index) and size every
    // scratch buffer. Call once per owner (construction / clone construction);
    // solve() reinitialises the buffers' contents in place, so no allocation
    // happens on the per-shot path.
    // `byte_row` sizes the one-byte-per-bit correction. A caller that
    // publishes logical observables only never reads it: the projection runs
    // off the packed solution words (logical_projection_plan.hpp), which is
    // the whole point of the packed plan. So sizing it away is the
    // difference between staging a full physical row per worker clone and
    // staging none. `solve(want_bytes = true)` on a solver
    // configured without it is
    // refused.
    void configure(std::shared_ptr<const Gf2RowMatrixIndex> index,
                   bool byte_row = true) {
        index_ = std::move(index);
        const int cc = index_->check_count;
        const int bc = index_->bit_count;
        // The byte row is sized before its flag commits, so a failed
        // allocation leaves the flag describing the row that exists.
        if (byte_row) {
            decoding_.assign(static_cast<size_t>(bc), 0U);
        }
        byte_row_ = byte_row;
        words_ = index_->words;
        synd_word_count_ = gf2_words(cc);
        work_rows_.assign(static_cast<size_t>(cc) * static_cast<size_t>(words_), 0ULL);
        row_dirty_.assign(static_cast<size_t>(cc), 0U);
        solution_.assign(static_cast<size_t>(words_), 0ULL);
        working_syndrome_.assign(static_cast<size_t>(cc), 0U);
        working_syndrome_bits_.assign(static_cast<size_t>(synd_word_count_), 0ULL);
        pivots_.assign(static_cast<size_t>(cc), 0);
        if (!byte_row_) {
            // Release the storage: retained_bytes()
            // prices capacity, and `assign(0)` would keep exactly the
            // allocation this mode exists to give back.
            std::vector<uint8_t>().swap(decoding_);
        }
        is_touched_.assign(static_cast<size_t>(cc), 0U);
        tested_.assign(static_cast<size_t>(cc), 0U);
        block_min_.assign(static_cast<size_t>(words_), 0.0);
        block_ready_ = false;
        test_epoch_ = 0;
        work_used_ = 0;
        rank_ = 0;
        satisfied_ = false;
        // The identity state the O(changed) per-shot restore in solve() undoes
        // back to: views onto the pristine rows, clean dirty flags, pristine
        // windows, identity permutation.
        row_view_.assign(static_cast<size_t>(cc), nullptr);
        row_lo_ = index_->row_lo;
        row_hi_ = index_->row_hi;
        pos_of_.assign(static_cast<size_t>(cc), 0);
        orig_of_.assign(static_cast<size_t>(cc), 0);
        for (int r = 0; r < cc; ++r) {
            row_view_[static_cast<size_t>(r)] = pristine_row(r);
            pos_of_[static_cast<size_t>(r)] = static_cast<int32_t>(r);
            orig_of_[static_cast<size_t>(r)] = static_cast<int32_t>(r);
        }
        // Reserved to their per-shot maxima so the hot path never reallocates:
        // touched_ and sol_cols_ hold at most one entry per row, while
        // changed_rows_ takes two per row swap (at most one swap per pivot) and
        // one per first materialisation, so three per row bounds it. Duplicates
        // are allowed there: the restore is idempotent.
        touched_.clear();
        touched_.reserve(static_cast<size_t>(cc));
        changed_rows_.clear();
        changed_rows_.reserve(static_cast<size_t>(cc) * 3U);
        sol_cols_.clear();
        sol_cols_.reserve(static_cast<size_t>(cc));
    }

    // Forward-eliminate the configured matrix against `syndrome`
    // (check_count bits), then back-substitute. `llrs` (bit_count entries)
    // drives pivot-column selection. Fills solution() always; fills decoding()
    // (one byte per bit) only when want_bytes. Returns whether the syndrome
    // lay in the matrix's row space.
    // `syndrome` arrives as a `detail::SyndromeView` (a
    // `std::span<const uint8_t>`) because a
    // flat batch caller lends a row of one packed block and has no vector to
    // lend. A `std::vector<uint8_t>` converts implicitly, so a vector caller
    // reads the same bytes through the same indices.
    // Aligned so that the speed of its loops does not depend on the code linked before it.
    template <typename T>
    LDPC_ALIGN_FUNCTION(64)
    bool solve(detail::SyndromeView syndrome, const T* llrs, bool want_bytes) {
        // Refused: a solver
        // configured for logical-only publication has no full-N correction to
        // fill, and a caller asking for one is asking for the staging that
        // configuration exists to retire.
        if (want_bytes && !byte_row_) {
            LDPC_THROW(
                "this solver was configured for logical-only publication and "
                "stages no full-length correction row");
        }
        const int words = words_;
        const int cc = index_->check_count;

        // Every buffer below is sized once by configure() and never resized, so
        // its storage cannot move during a solve. Binding the pointers once at
        // the top is not a micro-preference: without it every access inside the
        // elimination reloads the vector's data pointer, because the compiler
        // must assume any of the nested steps could have reallocated it. That
        // reload is invisible when the whole routine happens to be inlined into
        // one caller and expensive when it is not, so this decoder's speed
        // would depend on which translation unit it lands in. The append-only
        // lists (touched_, changed_rows_, sol_cols_) keep going through the
        // vector API: they are reserved to their per-shot maxima, so they never
        // reallocate either, but nothing here depends on that.
        const int32_t* const pristine_lo = index_->row_lo.data();
        const int32_t* const pristine_hi = index_->row_hi.data();
        const int32_t* const csc_ptr = index_->csc_ptr.data();
        const int32_t* const csc_ind = index_->csc_ind.data();
        const uint64_t** const view = row_view_.data();
        uint8_t* const dirty = row_dirty_.data();
        int32_t* const row_lo = row_lo_.data();
        int32_t* const row_hi = row_hi_.data();
        int32_t* const pos_of = pos_of_.data();
        int32_t* const orig_of = orig_of_.data();
        uint8_t* const is_touched = is_touched_.data();
        uint32_t* const tested = tested_.data();
        uint8_t* const work_synd = working_syndrome_.data();
        uint64_t* const work_synd_bits = working_syndrome_bits_.data();
        uint64_t* const work_rows = work_rows_.data();
        uint64_t* const solution = solution_.data();
        uint8_t* const decoding = decoding_.data();
        int* const pivots = pivots_.data();

        const auto set_working_syndrome_bit = [&](int r, uint8_t value) {
            uint64_t& word = work_synd_bits[static_cast<size_t>(r >> 6)];
            const uint64_t mask = 1ULL << (r & 63);
            if (value & 1U) {
                word |= mask;
            } else {
                word &= ~mask;
            }
        };

        // O(changed) undo: every
        // position whose view, dirty flag, window or permutation entry was
        // mutated last shot is in changed_rows_, and every column written into
        // solution_/decoding_ is in sol_cols_; everything else still holds the
        // identity state configure() established, so both buffers are all-zero
        // here by induction.
        for (const int32_t label : touched_) {
            is_touched[static_cast<size_t>(label)] = 0U;
        }
        touched_.clear();
        for (const int32_t p : changed_rows_) {
            const size_t slot = static_cast<size_t>(p);
            if (dirty[slot]) {
                // The private slot goes back all-zero: it is zero outside the
                // window of the row it holds, so zeroing that window is enough.
                uint64_t* const used = const_cast<uint64_t*>(view[slot]);
                assert_slot_zero_outside(used, row_lo[slot], row_hi[slot]);
                for (int w = row_lo[slot]; w < row_hi[slot]; ++w) {
                    used[static_cast<size_t>(w)] = 0ULL;
                }
            }
            view[slot] = pristine_row(static_cast<int>(p));
            dirty[slot] = 0U;
            row_lo[slot] = pristine_lo[slot];
            row_hi[slot] = pristine_hi[slot];
            pos_of[slot] = p;
            orig_of[slot] = p;
        }
        changed_rows_.clear();
        // Split so the byte-publishing arm
        // keeps a loop without the test; the logical-only arm has no byte row
        // to undo and must not index one.
        if (!byte_row_) {
            for (const int32_t col : sol_cols_) {
                solution[static_cast<size_t>(col >> 6)] = 0ULL;
            }
        } else
        for (const int32_t col : sol_cols_) {
            solution[static_cast<size_t>(col >> 6)] = 0ULL;
            decoding[static_cast<size_t>(col)] = 0U;
        }
        sol_cols_.clear();
        work_used_ = 0;

        // Copy the pristine window of position r into a private working slot on
        // its first mutation (the slot is already zero outside it); a no-op
        // once the row is dirty.
        const auto materialize_row = [&](int r) -> uint64_t* {
            const size_t slot = static_cast<size_t>(r);
            if (!dirty[slot]) {
                uint64_t* fresh = work_rows + static_cast<size_t>(work_used_++) *
                                                  static_cast<size_t>(words);
                assert_slot_zero_outside(fresh, 0, 0);
                const int lo = row_lo[slot];
                if (row_hi[slot] > lo) {
                    std::memcpy(fresh + static_cast<size_t>(lo), view[slot] + static_cast<size_t>(lo),
                                sizeof(uint64_t) * static_cast<size_t>(row_hi[slot] - lo));
                }
                view[slot] = fresh;
                dirty[slot] = 1U;
                changed_rows_.push_back(static_cast<int32_t>(r));
#ifdef LDPC_OSD_TRACE
                ++gf2_row_trace::materializations();
#endif
            }
            // A dirty row always points into work_rows_, which this solver owns.
            return const_cast<uint64_t*>(view[slot]);
        };

        std::fill(working_syndrome_bits_.begin(), working_syndrome_bits_.end(), 0ULL);
        int syndrome_ones = 0;
        for (int r = 0; r < cc; ++r) {
            const uint8_t s = syndrome[static_cast<size_t>(r)] & 1U;
            work_synd[static_cast<size_t>(r)] = s;
            if (s) {
                work_synd_bits[static_cast<size_t>(r >> 6)] |= (1ULL << (r & 63));
                ++syndrome_ones;
            }
        }

        // OSD-0 chooses the supporting column with the lowest signed LLR of row
        // r (lowest_llr_column); this shot's block-minimum table starts unbuilt.
        block_ready_ = false;
        scan_loads_ = 0;
        const auto select_pivot_column = [&](int r) -> int {
            return lowest_llr_column(view[static_cast<size_t>(r)], row_lo[static_cast<size_t>(r)],
                                     row_hi[static_cast<size_t>(r)], llrs);
        };

        int forward_pivot_row = 0;
        while (forward_pivot_row < cc && syndrome_ones > 0) {
            int found = -1;
            int col = -1;
            // pass 0: first working-syndrome row >= forward_pivot_row
            for (int w = forward_pivot_row >> 6; w < synd_word_count_ && found < 0; ++w) {
                uint64_t bits = work_synd_bits[static_cast<size_t>(w)];
                if (w == (forward_pivot_row >> 6)) {
                    bits &= ~0ULL << (forward_pivot_row & 63);
                }
                while (bits != 0ULL) {
                    const int r = w * 64 + std::countr_zero(bits);
                    if (r >= cc) {
                        break;
                    }
                    bits &= bits - 1ULL;
                    const int cand = select_pivot_column(r);
                    if (cand >= 0) {
                        found = r;
                        col = cand;
                        break;
                    }
                }
            }
            // pass 1: any remaining tail row with support (rank deficiency)
            if (found < 0) {
                for (int r = forward_pivot_row; r < cc; ++r) {
                    const int cand = select_pivot_column(r);
                    if (cand >= 0) {
                        found = r;
                        col = cand;
                        break;
                    }
                }
            }
            if (found < 0) {
                break;
            }
            LDPC_OSD_TRACE_PUSH(gf2_row_trace::kPivot, forward_pivot_row, found, col);

            const size_t pivot_slot = static_cast<size_t>(forward_pivot_row);
            if (found != forward_pivot_row) {
                // Lazy rows make the swap O(1): exchange the views (and
                // their dirty flags). The support windows and
                // the position <-> pristine-label permutation travel with the
                // content.
                const size_t found_slot = static_cast<size_t>(found);
                std::swap(view[pivot_slot], view[found_slot]);
                std::swap(dirty[pivot_slot], dirty[found_slot]);
                std::swap(row_lo[pivot_slot], row_lo[found_slot]);
                std::swap(row_hi[pivot_slot], row_hi[found_slot]);
                changed_rows_.push_back(static_cast<int32_t>(forward_pivot_row));
                changed_rows_.push_back(static_cast<int32_t>(found));
                // Every position a swap touches is recorded, and swaps only
                // permute within that recorded set, so restoring the identity
                // at those positions restores the whole permutation.
                const int32_t label_pivot = orig_of[pivot_slot];
                const int32_t label_found = orig_of[found_slot];
                orig_of[pivot_slot] = label_found;
                orig_of[found_slot] = label_pivot;
                pos_of[static_cast<size_t>(label_found)] =
                    static_cast<int32_t>(forward_pivot_row);
                pos_of[static_cast<size_t>(label_pivot)] = static_cast<int32_t>(found);
                std::swap(work_synd[pivot_slot], work_synd[found_slot]);
                set_working_syndrome_bit(forward_pivot_row, work_synd[pivot_slot]);
                set_working_syndrome_bit(found, work_synd[found_slot]);
            }

            // The pivot row is only read below (it is the XOR source), so its
            // view is enough; only XOR targets are materialised.
            const uint64_t* const pivot_ptr = view[pivot_slot];
            const uint8_t pivot_syndrome_bit = work_synd[pivot_slot] & 1U;
            const int p_lo = row_lo[pivot_slot];
            const int p_hi = row_hi[pivot_slot];

            // Shared application body: r is a position strictly below the pivot
            // whose row has the pivot bit set.
            const auto apply_pivot_to_row = [&](int r) {
                const size_t slot = static_cast<size_t>(r);
#ifdef LDPC_OSD_TRACE
                if (!dirty[slot] && (p_lo < row_lo[slot] || p_hi > row_hi[slot])) {
                    ++gf2_row_trace::first_touch_window_widenings();
                }
#endif
                // First touch of a wide row fuses the copy-on-write with the
                // XOR (one pass instead of memcpy then XOR); for short rows the
                // memcpy intrinsic wins, so narrow rows take the plain path.
                // The fused pass covers the row's widened window, the union of
                // its own and the pivot's: outside its own window the clean row
                // is zero, and outside the pivot's the pivot is zero (a pristine
                // row, or a private slot under the slot invariant).
                constexpr int kFuseCopyXorMinWords = 128;
                if (!dirty[slot] && words >= kFuseCopyXorMinWords) {
                    uint64_t* fresh = work_rows + static_cast<size_t>(work_used_++) *
                                                      static_cast<size_t>(words);
                    assert_slot_zero_outside(fresh, 0, 0);
                    const uint64_t* src = view[slot];
                    const int u_lo = std::min(row_lo[slot], p_lo);
                    const int u_hi = std::max(row_hi[slot], p_hi);
                    for (int w = u_lo; w < u_hi; ++w) {
                        fresh[static_cast<size_t>(w)] =
                            src[static_cast<size_t>(w)] ^ pivot_ptr[static_cast<size_t>(w)];
                    }
                    view[slot] = fresh;
                    dirty[slot] = 1U;
                    changed_rows_.push_back(static_cast<int32_t>(r));
#ifdef LDPC_OSD_TRACE
                    ++gf2_row_trace::fused_copy_xors();
#endif
                } else {
                    // Already dirty, or a narrow row: materialize_row is a
                    // no-op on dirty rows and a memcpy on first touch.
                    uint64_t* dst = materialize_row(r);
                    for (int w = p_lo; w < p_hi; ++w) {
                        dst[static_cast<size_t>(w)] ^= pivot_ptr[static_cast<size_t>(w)];
                    }
                }
                if (p_lo < row_lo[slot]) {
                    row_lo[slot] = p_lo;
                }
                if (p_hi > row_hi[slot]) {
                    row_hi[slot] = p_hi;
                }
                const int32_t label = orig_of[slot];
                if (!is_touched[static_cast<size_t>(label)]) {
                    is_touched[static_cast<size_t>(label)] = 1U;
                    touched_.push_back(label);
                }
                if (pivot_syndrome_bit) {
                    const uint8_t old_s = work_synd[slot] & 1U;
                    const uint8_t new_s = static_cast<uint8_t>(old_s ^ 1U);
                    work_synd[slot] = new_s;
                    set_working_syndrome_bit(r, new_s);
                    syndrome_ones += new_s ? 1 : -1;
                }
            };

            // The pivot bit's word and mask are fixed for this whole sweep.
            const size_t col_word = static_cast<size_t>(col) >> 6;
            const uint64_t col_mask = 1ULL << (col & 63);

            // Rows reachable through both the pristine incidence list and
            // touched_ are deduplicated by an epoch stamp on the label: a
            // double XOR would be wrong, while the XOR order across candidates
            // is irrelevant (XOR commutes; the syndrome bookkeeping is per row).
            const auto eliminate_candidate = [&](int32_t label) {
                if (tested[static_cast<size_t>(label)] == test_epoch_) {
                    return;
                }
                tested[static_cast<size_t>(label)] = test_epoch_;
                const int r = pos_of[static_cast<size_t>(label)];
                if (r <= forward_pivot_row) {
                    return;
                }
                if ((view[static_cast<size_t>(r)][col_word] & col_mask) == 0ULL) {
                    return;
                }
                apply_pivot_to_row(r);
            };

            // Sparse enumeration costs one indirect, stamped test per candidate
            // and dense enumeration one sequential test per remaining row, the
            // latter roughly twice as cheap each; deep eliminations drive
            // touched_ toward every row, at which point the sparse set is no
            // smaller than the dense one and only pays more per test. Choosing
            // per pivot by estimated cost keeps the sparse win on shallow
            // eliminations and the dense floor on deep ones.
            const size_t csc_len = static_cast<size_t>(
                csc_ptr[static_cast<size_t>(col) + 1] - csc_ptr[static_cast<size_t>(col)]);
            const size_t remaining = static_cast<size_t>(cc - forward_pivot_row - 1);
            if (remaining <= 2 * (csc_len + touched_.size())) {
#ifdef LDPC_OSD_TRACE
                ++gf2_row_trace::dense_sweeps();
#endif
                for (int r = forward_pivot_row + 1; r < cc; ++r) {
                    if ((view[static_cast<size_t>(r)][col_word] & col_mask) != 0ULL) {
                        apply_pivot_to_row(r);
                    }
                }
            } else {
#ifdef LDPC_OSD_TRACE
                ++gf2_row_trace::sparse_sweeps();
#endif
                ++test_epoch_;
                if (test_epoch_ == 0U) {  // epoch wrap: invalidate every stamp
                    std::fill(tested_.begin(), tested_.end(), 0U);
                    test_epoch_ = 1U;
                }
                for (int k = csc_ptr[static_cast<size_t>(col)];
                     k < csc_ptr[static_cast<size_t>(col) + 1]; ++k) {
                    eliminate_candidate(csc_ind[static_cast<size_t>(k)]);
                }
                // touched_ grows during the sweep (newly touched rows are
                // appended); the pre-sweep length is enough, because a row
                // first touched by this pivot was just XORed with it and
                // cannot need a second pass.
                const size_t touched_before = touched_.size();
                for (size_t ti = 0; ti < touched_before; ++ti) {
                    eliminate_candidate(touched_[ti]);
                }
            }
            pivots[pivot_slot] = col;
            if (pivot_syndrome_bit) {
                syndrome_ones -= 1;
            }
            set_working_syndrome_bit(forward_pivot_row, 0U);
            ++forward_pivot_row;
        }
        rank_ = forward_pivot_row;
        LDPC_OSD_TRACE_PUSH(gf2_row_trace::kRank, rank_);

        // Bit-packed back-substitution (row-echelon form), free (non-pivot)
        // bits = 0. solution_ and decoding_ are all-zero on entry (cleared via
        // sol_cols_ above); every column written here is recorded so the next
        // call can clear in O(support) instead of O(bit_count).
        for (int r = forward_pivot_row - 1; r >= 0; --r) {
            const uint64_t* row = view[static_cast<size_t>(r)];
            // Window-bounded parity: the row is zero outside [lo, hi), so the
            // words this skips contribute nothing to the full-width parity.
            uint64_t acc_word = 0ULL;
            const int w_hi = row_hi[static_cast<size_t>(r)];
            for (int w = row_lo[static_cast<size_t>(r)]; w < w_hi; ++w) {
                acc_word ^= row[static_cast<size_t>(w)] & solution[static_cast<size_t>(w)];
            }
            const uint8_t acc = static_cast<uint8_t>(std::popcount(acc_word) & 1);
            const uint8_t v =
                static_cast<uint8_t>((work_synd[static_cast<size_t>(r)] & 1U) ^ acc);
            const int col = pivots[static_cast<size_t>(r)];
            LDPC_OSD_TRACE_PUSH(gf2_row_trace::kBackSub, r, col, v);
            if (v) {
                solution[static_cast<size_t>(col >> 6)] |= (1ULL << (col & 63));
                sol_cols_.push_back(static_cast<int32_t>(col));
                if (want_bytes) {
                    decoding[static_cast<size_t>(col)] = 1U;
                }
            }
        }

        // A zero working syndrome is a direct proof that H*x = s (see the class
        // banner): no separate verification pass is needed, only an assertion
        // of it.
        satisfied_ = (syndrome_ones == 0);
        assert(satisfied_
                   ? gf2_verify_syndrome(index_->rows, solution, syndrome, cc,
                                         words)
                   : !gf2_verify_syndrome(index_->rows, solution, syndrome,
                                          cc, words));
        return satisfied_;
    }

    // Packed solution over the matrix's columns, valid until the next solve().
    const std::vector<uint64_t>& solution() const noexcept { return solution_; }
    // One byte per column, valid until the next solve(). Every solve() clears
    // it and only a want_bytes solve() refills it, so it reads all-zero after a
    // solve that asked for the packed solution alone.
    const std::vector<uint8_t>& decoding() const noexcept { return decoding_; }
    // Number of pivot rows the last forward pass fixed.
    int rank() const noexcept { return rank_; }

    int pivot_at_position(int pos) const noexcept { return pivots_[static_cast<size_t>(pos)]; }
    int check_count() const noexcept { return index_->check_count; }
    const std::vector<int32_t>& solution_columns() const noexcept { return sol_cols_; }
    // Flip one column of the published solution (and its byte when the solve
    // asked for bytes). `listed` says the column is already on the written-
    // column restore list; otherwise it joins it, so the next solve clears it.
    void toggle_solution_column(int col, bool bytes, bool listed) {
        solution_[static_cast<size_t>(col) >> 6] ^= 1ULL << (col & 63);
        if (bytes && byte_row_) decoding_[static_cast<size_t>(col)] ^= 1U;
        if (!listed) sol_cols_.push_back(static_cast<int32_t>(col));
    }
    // The refinement adds at most `extra` columns to the written-column list
    // (each closed column and pivot at most once): reserved at configuration.
    void reserve_refinement(size_t extra) {
        sol_cols_.reserve(static_cast<size_t>(index_->check_count) + extra);
    }
    // Grow-only heap this solver still holds, for the pool-retention
    // diagnostic. The shared column index is not counted here: it is built
    // once per decoder and shared by every clone, so its owner reports it.
    size_t retained_bytes() const noexcept {
        return gf2_retained_bytes(work_rows_) + gf2_retained_bytes(row_view_) +
               gf2_retained_bytes(row_dirty_) + gf2_retained_bytes(row_lo_) +
               gf2_retained_bytes(row_hi_) + gf2_retained_bytes(pos_of_) +
               gf2_retained_bytes(orig_of_) + gf2_retained_bytes(touched_) +
               gf2_retained_bytes(is_touched_) + gf2_retained_bytes(tested_) +
               gf2_retained_bytes(changed_rows_) +
               gf2_retained_bytes(sol_cols_) +
               gf2_retained_bytes(working_syndrome_) +
               gf2_retained_bytes(working_syndrome_bits_) +
               gf2_retained_bytes(pivots_) + gf2_retained_bytes(solution_) +
               gf2_retained_bytes(decoding_) + gf2_retained_bytes(block_min_);
    }

#ifdef LDPC_OSD_TRACE
    // Install (or clear, with nullptr) the verification trace sink.
    void set_trace_sink(std::vector<long long>* sink) { trace_sink_ = sink; }
    // The block-minimum table for `llrs`, filled by the vector fill or, with
    // `scalar`, by the scalar fill alone (the oracle the vector fill must
    // equal bit for bit). Leaves no table for the next solve to trust.
    template <typename T>
    std::vector<double> trace_block_min(const T* llrs, bool scalar) {
        trace_scalar_fill_ = scalar;
        build_block_min(llrs);
        trace_scalar_fill_ = false;
        block_ready_ = false;
        return block_min_;
    }
#endif

private:
    // Debug check of the slot invariant (work_rows_): every word of `slot`
    // outside [lo, hi) is zero. Compiles to nothing under NDEBUG.
    void assert_slot_zero_outside(const uint64_t* slot, int lo, int hi) const noexcept {
#ifndef NDEBUG
        for (int w = 0; w < words_; ++w) {
            assert(slot[static_cast<size_t>(w)] == 0ULL || (w >= lo && w < hi));
        }
#else
        (void)slot;
        (void)lo;
        (void)hi;
#endif
    }

    // The pivot rule: the column of `row`'s support (inside its window [lo,
    // hi), outside of which the row is zero) with the lowest signed LLR, i.e.
    // the column most biased toward value 1 under the current soft input.
    // Columns are scanned in ascending index order and only a strictly lower
    // LLR replaces the best, so the first minimum is the lowest-index
    // tie-break (local `tie_break_shift = 0`); -1 when the row has no
    // support. Once this shot's scans have loaded more LLRs than there are
    // columns, one pass over the columns has been paid for in loads, so the
    // block-minimum table is built then (and not earlier: a shot that
    // fast-exits sooner would pay for a table it barely reads). The column
    // count is the natural bound of that trade.
    // With the table, a word whose minimum is not below the running best holds
    // no column that could replace it and is skipped: the chosen column is
    // unchanged, NaN keys and signed zeros included (neither compares below
    // the best, and the table ignores NaN).
    template <typename T>
    int lowest_llr_column(const uint64_t* row, int lo, int hi, const T* llrs) {
        const int bc = index_->bit_count;
        if (!block_ready_ && scan_loads_ > static_cast<size_t>(bc)) {
            build_block_min(llrs);
        }
        const bool skip = block_ready_;
        const double* const block_min = block_min_.data();
        int best_col = -1;
        T best_llr = static_cast<T>(0);
        size_t loads = 0;
        for (int w = lo; w < hi; ++w) {
            uint64_t bits = row[static_cast<size_t>(w)];
            if (skip && best_col >= 0 && block_min[static_cast<size_t>(w)] >= static_cast<double>(best_llr)) {
#ifdef LDPC_OSD_TRACE
                gf2_row_trace::block_min_skips() += bits != 0ULL ? 1 : 0;
#endif
                continue;
            }
            while (bits != 0ULL) {
                ++loads;
                const int col = w * 64 + std::countr_zero(bits);
                bits &= bits - 1ULL;
                if (col >= bc) {
                    continue;  // skip last-word padding
                }
                const T v = llrs[static_cast<size_t>(col)];
                if (best_col < 0 || v < best_llr) {
                    best_col = col;
                    best_llr = v;
                }
            }
        }
        scan_loads_ += loads;
        return best_col;
    }

    // block_min_[w] = the minimum LLR over word w's columns, NaN ignored
    // (+infinity when the word holds none), for this shot's `llrs`. A zero
    // minimum is stored as +0 (`+ 0.0`), so the vector fill, whose lane order
    // can pick either signed zero, equals the scalar fill bit for bit; signed
    // zeros compare equal, so the skip rule cannot tell them apart anyway. The
    // scalar fill is the oracle and the only fill under LDPC_NO_ISA_DISPATCH.
    template <typename T>
    void build_block_min(const T* llrs) {
        const int bc = index_->bit_count;
        double* const out = block_min_.data();
        int w = 0;
#if defined(__SSE2__) && !defined(LDPC_NO_ISA_DISPATCH)
        if constexpr (std::is_same_v<T, float>) {
            // _mm_min_ps(x, m) returns m when x is NaN, so NaN never enters m.
            const __m128 inf = _mm_set1_ps(std::numeric_limits<float>::infinity());
#ifdef LDPC_OSD_TRACE
            if (!trace_scalar_fill_)
#endif
            for (; (w + 1) * 64 <= bc; ++w) {
                const float* base = llrs + static_cast<size_t>(w) * 64U;
                __m128 m0 = inf, m1 = inf, m2 = inf, m3 = inf;
                for (size_t k = 0; k < 64U; k += 16U) {
                    m0 = _mm_min_ps(_mm_loadu_ps(base + k), m0);
                    m1 = _mm_min_ps(_mm_loadu_ps(base + k + 4U), m1);
                    m2 = _mm_min_ps(_mm_loadu_ps(base + k + 8U), m2);
                    m3 = _mm_min_ps(_mm_loadu_ps(base + k + 12U), m3);
                }
                __m128 m = _mm_min_ps(_mm_min_ps(m0, m1), _mm_min_ps(m2, m3));
                m = _mm_min_ps(m, _mm_movehl_ps(m, m));
                m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
                out[static_cast<size_t>(w)] = static_cast<double>(_mm_cvtss_f32(m)) + 0.0;
            }
        }
#endif
        for (; w < words_; ++w) {
            const int c1 = std::min(w * 64 + 64, bc);
            T m = std::numeric_limits<T>::infinity();
            for (int c = w * 64; c < c1; ++c) {
                const T v = llrs[static_cast<size_t>(c)];
                if (v < m) m = v;
            }
            out[static_cast<size_t>(w)] = static_cast<double>(m) + 0.0;
        }
        block_ready_ = true;
#ifdef LDPC_OSD_TRACE
        ++gf2_row_trace::block_min_builds();
#endif
    }

    const uint64_t* pristine_row(int r) const noexcept {
        if (words_ == 0) {
            return nullptr;
        }
        return index_->rows + static_cast<size_t>(r) * static_cast<size_t>(words_);
    }

#ifdef LDPC_OSD_TRACE
    template <typename... Values>
    void trace_push(Values... values) {
        if (trace_sink_ == nullptr) {
            return;
        }
        (trace_sink_->push_back(static_cast<long long>(values)), ...);
    }
    std::vector<long long>* trace_sink_ = nullptr;
    bool trace_scalar_fill_ = false;
#endif

    // The matrix and its immutable index, shared with every sibling clone.
    std::shared_ptr<const Gf2RowMatrixIndex> index_;
    // Private working slots, handed out in order as rows are first mutated;
    // at most one per row, so the eager full-matrix size still bounds it.
    // Slot invariant: a slot is all-zero outside the window of the row it
    // holds, and all-zero while unassigned. A first-touch copy therefore takes
    // the row's window only, every reader stays inside the window or reads a
    // zero word, and the next solve returns a slot by zeroing that window.
    // assert_slot_zero_outside() checks it in a debug build.
    std::vector<uint64_t> work_rows_;
    int work_used_ = 0;
    // Lazy-row machinery: row_view_[r] is position r's current row; a pointer
    // into the pristine matrix until the row is first mutated, then into
    // work_rows_ (row_dirty_[r] records which). Views are position-indexed, so
    // a row swap is a pointer swap.
    std::vector<const uint64_t*> row_view_;
    std::vector<uint8_t> row_dirty_;
    // Live per-row support windows (widened on XOR by the pivot's window), the
    // position <-> pristine-label permutation maintained across swaps, the
    // changed-content label set (touched_, with is_touched_ membership bytes)
    // and the per-pivot dedup stamps.
    std::vector<int32_t> row_lo_;
    std::vector<int32_t> row_hi_;
    std::vector<int32_t> pos_of_;
    std::vector<int32_t> orig_of_;
    std::vector<int32_t> touched_;
    std::vector<uint8_t> is_touched_;
    std::vector<uint32_t> tested_;
    uint32_t test_epoch_ = 0;
    // O(changed) per-shot restore lists: positions whose view, dirty flag,
    // window or permutation entry was mutated this shot (duplicates allowed),
    // and columns whose solution_/decoding_ entries were written.
    std::vector<int32_t> changed_rows_;
    std::vector<int32_t> sol_cols_;
    // The right-hand side: byte-per-row form (direct random access and swap)
    // and a bit-packed mirror for pass 0's ctz-based row search. Both track the
    // same values; see set_working_syndrome_bit().
    std::vector<uint8_t> working_syndrome_;
    std::vector<uint64_t> working_syndrome_bits_;
    std::vector<int> pivots_;
    std::vector<uint64_t> solution_;
    std::vector<uint8_t> decoding_;
    bool byte_row_ = true;
    int words_ = 0;
    int synd_word_count_ = 0;
    int rank_ = 0;
    bool satisfied_ = false;
    // The pivot scan's block-minimum table (lowest_llr_column): one double a
    // word, built at most once a shot, when the shot's scans have loaded
    // scan_loads_ > bit_count LLRs.
    std::vector<double> block_min_;
    bool block_ready_ = false;
    size_t scan_loads_ = 0;
};

#undef LDPC_OSD_TRACE_PUSH

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_GF2_SOLVER_HPP
