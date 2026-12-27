// logical_projection_plan.hpp
//
// PackedLogicalProjectionPlan: maps a bit-packed correction to its logical
// observables over GF(2). It is built once from the observable matrix L, never
// changes, and is shared by OSD, LSD, the ensembles and their worker clones.
//
// - One of three representations is chosen at construction: the CSR indices of
//   L (tiny or very sparse rows), one (word, mask) entry for each non-zero
//   packed word, or dense rows. Each projection branches on it once, outside
//   the loops over edges and words.
// - Building may allocate and sort. Projecting never allocates.
// - XOR is exact, so every representation gives the same rows.
// - payload_bytes() counts the active payload; the readback of the retained
//   bytes also counts reserved capacity.

#ifndef LDPC_DECODERS_CORE_LOGICAL_PROJECTION_PLAN_HPP
#define LDPC_DECODERS_CORE_LOGICAL_PROJECTION_PLAN_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "../../runtime/memory/retained_bytes.hpp"
#include "gf2_dense.hpp"

namespace ldpc::detail {

// Auto is accepted only at construction.  A built plan always reports one of
// the three executable modes; the explicit values
// are an internal verification seam.
enum class PackedLogicalProjectionMode : std::uint8_t {
    Auto,
    Csr,
    SparseWords,
    Dense,
};

class PackedLogicalProjectionPlan {
public:
    struct SparseWordEntry {
        std::uint64_t mask = 0;
        int word = 0;
    };

    static PackedLogicalProjectionPlan build(
        const PCM& logical_pcm,
        PackedLogicalProjectionMode requested =
            PackedLogicalProjectionMode::Auto,
        bool sparse_columns = false) {
        // Re-enter PCM's strict raw-CSR boundary so a caller cannot introduce
        // duplicate coordinates or malformed pointers by mutating the PCM's
        // public vectors after construction.
        const PCM canonical(logical_pcm.check_count, logical_pcm.bit_count,
                            logical_pcm.csr_ptr, logical_pcm.csr_ind);
        PackedLogicalProjectionPlan plan(canonical.bit_count,
                                         canonical.check_count);
        plan.build_sparse_words(canonical);

        PackedLogicalProjectionMode selected = requested;
        if (selected == PackedLogicalProjectionMode::Auto) {
            selected = plan.select_auto_mode(canonical.csr_ind.size());
        }
        plan.mode_ = selected;

        switch (selected) {
        case PackedLogicalProjectionMode::Csr:
            plan.csr_ptr_ = canonical.csr_ptr;
            plan.csr_ind_ = canonical.csr_ind;
            plan.release_sparse_words();
            break;
        case PackedLogicalProjectionMode::SparseWords:
            break;
        case PackedLogicalProjectionMode::Dense:
            plan.materialise_dense_rows();
            plan.release_sparse_words();
            break;
        case PackedLogicalProjectionMode::Auto:
            // Auto was resolved above.  Keep a fail-closed guard in case this
            // switch grows without the resolver growing with it.
            LDPC_THROW("logical projection plan did not resolve Auto mode");
        }
        if (sparse_columns && selected != PackedLogicalProjectionMode::Csr) {
            plan.build_columns(canonical);
        }
        return plan;
    }

    PackedLogicalProjectionMode mode() const noexcept { return mode_; }
    int bit_count() const noexcept { return bit_count_; }
    int logical_count() const noexcept { return logical_count_; }
    int words() const noexcept { return words_; }

    std::size_t sparse_entry_count() const noexcept {
        return sparse_words_.size();
    }
    std::size_t dense_word_count() const noexcept {
        return dense_rows_.size();
    }
    // The heaviest packed input the sparse column form projects; 0 when the
    // plan keeps no columns.
    std::size_t sparse_limit() const noexcept { return sparse_limit_; }

    // Native lane-mask executors project one logical row across several shots
    // at once, so CSR is their natural representation.  They build this plan
    // with an explicit Csr request and borrow these
    // immutable arrays. Other modes have released that
    // storage and return an empty view.
    const std::vector<int>& csr_ptr_storage() const noexcept {
        return csr_ptr_;
    }
    const std::vector<int>& csr_ind_storage() const noexcept {
        return csr_ind_;
    }

    // The immutable configuration payload, excluding vector bookkeeping.
    std::size_t payload_bytes() const noexcept {
        return csr_ptr_.size() * sizeof(int) +
               csr_ind_.size() * sizeof(int) +
               sparse_row_ptr_.size() * sizeof(std::size_t) +
               sparse_words_.size() * sizeof(SparseWordEntry) +
               dense_rows_.size() * sizeof(std::uint64_t) +
               columns_.size() * sizeof(std::uint64_t);
    }

    // Owned heap payload, excluding this object and any shared_ptr control.
    std::size_t retained_bytes() const noexcept {
        runtime::memory::RetainedBytes bytes;
        bytes.vector(csr_ptr_);
        bytes.vector(csr_ind_);
        bytes.vector(sparse_row_ptr_);
        bytes.vector(sparse_words_);
        bytes.vector(dense_rows_);
        bytes.vector(columns_);
        return bytes.bytes();
    }

    // Project a native gf2_dense packed row.  Dirty high bits in its final
    // word are harmless: every representation names only columns < bit_count.
    void project_words(const std::uint64_t* packed,
                       std::span<std::uint8_t> out) const {
        validate_projection(packed, out);
        project(
            [&](int bit) noexcept {
                return static_cast<std::uint8_t>(
                    (packed[static_cast<std::size_t>(bit >> 6)] >>
                     (bit & 63)) &
                    std::uint64_t{1});
            },
            [&](int word) noexcept {
                return packed[static_cast<std::size_t>(word)];
            },
            out);
    }

    // Project the compact ensemble format: LSB-first bits within bytes and no
    // alignment promise.  Full words become one memcpy on little-endian
    // targets; the bounded tail load never reads beyond ceil(bit_count/8).
    void project_bytes(const std::uint8_t* packed,
                       std::span<std::uint8_t> out) const {
        validate_projection(packed, out);
        project(
            [&](int bit) noexcept {
                return static_cast<std::uint8_t>(
                    (packed[static_cast<std::size_t>(bit >> 3)] >>
                     (bit & 7)) &
                    std::uint8_t{1});
            },
            [&](int word) noexcept { return load_byte_word(packed, word); },
            out);
    }

    // Project the maintained decoder's one-byte-per-bit hard decision through
    // the same immutable plan used by packed solvers and native lane masks.
    // BP's CSR plan takes this entry; its word reader keeps the entry correct
    // for any other mode.
    void project_unpacked(std::span<const std::uint8_t> unpacked,
                          std::span<std::uint8_t> out) const {
        if (unpacked.size() != static_cast<std::size_t>(bit_count_)) {
            LDPC_THROW(
                "decoding size does not match logical observables bit_count");
        }
        validate_projection(unpacked.data(), out);
        project(
            [&](int bit) noexcept {
                return static_cast<std::uint8_t>(
                    unpacked[static_cast<std::size_t>(bit)] &
                    std::uint8_t{1});
            },
            [&](int word) noexcept {
                const int begin = word * 64;
                const int end = begin + std::min(64, bit_count_ - begin);
                std::uint64_t value = 0;
                for (int bit = begin; bit < end; ++bit) {
                    value |= static_cast<std::uint64_t>(
                                 unpacked[static_cast<std::size_t>(bit)] &
                                 std::uint8_t{1})
                             << (bit - begin);
                }
                return value;
            },
            out);
    }

    // The same projection for a word plan: bit 0 of every byte is packed,
    // eight bytes per step, into `scratch` (at least ceil(bit_count / 8)
    // caller-owned bytes, LSB first), which is then projected as bytes. GF(2)
    // linearity makes the result equal to the per-bit read above.
    void project_unpacked(std::span<const std::uint8_t> unpacked,
                          std::span<std::uint8_t> scratch,
                          std::span<std::uint8_t> out) const {
        if (unpacked.size() != static_cast<std::size_t>(bit_count_)) {
            LDPC_THROW(
                "decoding size does not match logical observables bit_count");
        }
        if (scratch.size() < packed_bytes_) {
            LDPC_THROW("logical projection pack scratch is too small");
        }
        validate_projection(unpacked.data(), out);
        const std::uint8_t* const source = unpacked.data();
        const std::size_t full = static_cast<std::size_t>(bit_count_) / 8U;
        for (std::size_t byte = 0; byte < full; ++byte) {
            std::uint8_t value = 0;
            if constexpr (std::endian::native == std::endian::little) {
                std::uint64_t eight = 0;
                std::memcpy(&eight, source + byte * 8U, sizeof(eight));
                value = static_cast<std::uint8_t>(
                    ((eight & UINT64_C(0x0101010101010101)) *
                     UINT64_C(0x0102040810204080)) >>
                    56U);
            } else {
                for (std::size_t bit = 0; bit < 8U; ++bit) {
                    value |= static_cast<std::uint8_t>(
                        (source[byte * 8U + bit] & 1U) << bit);
                }
            }
            scratch[byte] = value;
        }
        if (full < packed_bytes_) {
            std::uint8_t value = 0;
            for (std::size_t bit = full * 8U;
                 bit < static_cast<std::size_t>(bit_count_); ++bit) {
                value |= static_cast<std::uint8_t>((source[bit] & 1U)
                                                   << (bit - full * 8U));
            }
            scratch[full] = value;
        }
        project_bytes(scratch.data(), out);
    }

private:
    template <typename BitReader, typename WordReader>
    void project(BitReader&& read_bit, WordReader&& read_word,
                 std::span<std::uint8_t> out) const {
        if (words_ == 0) {
            std::fill(out.begin(), out.end(), std::uint8_t{0});
            return;
        }
        if (sparse_limit_ != 0 && project_columns(read_word, out)) {
            return;
        }
        switch (mode_) {
        case PackedLogicalProjectionMode::Csr:
            project_csr(std::forward<BitReader>(read_bit), out);
            return;
        case PackedLogicalProjectionMode::SparseWords:
            project_sparse(std::forward<WordReader>(read_word), out);
            return;
        case PackedLogicalProjectionMode::Dense:
            project_dense(std::forward<WordReader>(read_word), out);
            return;
        case PackedLogicalProjectionMode::Auto:
            break;
        }
        LDPC_THROW("logical projection plan contains unresolved Auto mode");
    }
    explicit PackedLogicalProjectionPlan(int bit_count, int logical_count)
        : bit_count_(bit_count),
          logical_count_(logical_count),
          words_(gf2_words(bit_count)),
          packed_bytes_(bit_count <= 0
                            ? std::size_t{0}
                            : std::size_t{1} +
                                  (static_cast<std::size_t>(bit_count) - 1U) /
                                      8U),
          full_words_(bit_count / 64) {}

    void build_sparse_words(const PCM& logical_pcm) {
        sparse_row_ptr_.assign(
            static_cast<std::size_t>(logical_count_) + 1U, std::size_t{0});
        sparse_words_.reserve(logical_pcm.csr_ind.size());
        std::vector<SparseWordEntry> row_entries;

        for (int logical = 0; logical < logical_count_; ++logical) {
            row_entries.clear();
            const int begin =
                logical_pcm.csr_ptr[static_cast<std::size_t>(logical)];
            const int end =
                logical_pcm.csr_ptr[static_cast<std::size_t>(logical + 1)];
            row_entries.reserve(static_cast<std::size_t>(end - begin));
            for (int edge = begin; edge < end; ++edge) {
                const int bit =
                    logical_pcm.csr_ind[static_cast<std::size_t>(edge)];
                row_entries.push_back(SparseWordEntry{
                    std::uint64_t{1} << (bit & 63), bit >> 6});
            }
            std::sort(row_entries.begin(), row_entries.end(),
                      [](const SparseWordEntry& lhs,
                         const SparseWordEntry& rhs) noexcept {
                          return lhs.word < rhs.word;
                      });

            std::size_t entry = 0;
            while (entry < row_entries.size()) {
                const int word = row_entries[entry].word;
                std::uint64_t mask = 0;
                do {
                    mask ^= row_entries[entry].mask;
                    ++entry;
                } while (entry < row_entries.size() &&
                         row_entries[entry].word == word);
                // Distinct canonical columns in one 64-bit word combine into
                // one mask entry.
                if (mask != 0) {
                    sparse_words_.push_back(SparseWordEntry{mask, word});
                }
            }
            sparse_row_ptr_[static_cast<std::size_t>(logical + 1)] =
                sparse_words_.size();
        }
    }

    PackedLogicalProjectionMode select_auto_mode(
        std::size_t edge_count) const noexcept {
        const std::size_t logicals =
            static_cast<std::size_t>(logical_count_);
        const std::size_t word_count = static_cast<std::size_t>(words_);
        const bool product_fits =
            logicals == 0 ||
            word_count <=
                std::numeric_limits<std::size_t>::max() / logicals;
        const std::size_t dense_words =
            product_fits ? logicals * word_count : std::size_t{0};

        // CSR remains the tiny-row oracle: at no more than two edges per
        // logical (with an eight-edge floor), loading an indexed bit is less
        // work than building a word fold and taking a popcount.
        const std::size_t twice_logicals =
            logicals > std::numeric_limits<std::size_t>::max() / 2U
                ? std::numeric_limits<std::size_t>::max()
                : logicals * 2U;
        const bool tiny =
            edge_count <= std::max(std::size_t{8}, twice_logicals);
        if (tiny || words_ == 0) {
            return PackedLogicalProjectionMode::Csr;
        }

        // Dense masks win only when at least two thirds of the row-word grid
        // is live.  This keeps the grouped-four sequential arm for bb72-like
        // overlap and dense controls without scanning a mostly-zero grid.
        const std::size_t dense_occupancy_floor =
            dense_words - dense_words / 3U;
        if (product_fits && dense_words != 0 &&
            sparse_words_.size() >= dense_occupancy_floor) {
            return PackedLogicalProjectionMode::Dense;
        }

        // A sparse word carries an index and mask, so require it to replace at
        // least two CSR bit gathers.  Otherwise CSR is both smaller and the
        // conservative execution choice.
        if (sparse_words_.size() <= edge_count / 2U) {
            return PackedLogicalProjectionMode::SparseWords;
        }
        return PackedLogicalProjectionMode::Csr;
    }

    void materialise_dense_rows() {
        const std::size_t logicals =
            static_cast<std::size_t>(logical_count_);
        const std::size_t word_count = static_cast<std::size_t>(words_);
        if (logicals != 0 &&
            word_count >
                std::numeric_limits<std::size_t>::max() / logicals) {
            LDPC_THROW("logical projection dense plan size overflows");
        }
        dense_rows_.assign(logicals * word_count, std::uint64_t{0});
        if (word_count == 0) {
            return;
        }
        for (int logical = 0; logical < logical_count_; ++logical) {
            std::uint64_t* const row =
                dense_rows_.data() +
                static_cast<std::size_t>(logical) * word_count;
            const std::size_t begin =
                sparse_row_ptr_[static_cast<std::size_t>(logical)];
            const std::size_t end =
                sparse_row_ptr_[static_cast<std::size_t>(logical + 1)];
            for (std::size_t entry = begin; entry < end; ++entry) {
                const SparseWordEntry item = sparse_words_[entry];
                row[static_cast<std::size_t>(item.word)] = item.mask;
            }
        }
    }

    void release_sparse_words() {
        std::vector<std::size_t>().swap(sparse_row_ptr_);
        std::vector<SparseWordEntry>().swap(sparse_words_);
    }

    // The sparse column form, on request (`sparse_columns`, word-shaped plans
    // with at most 256 observables): L's column j packed as ceil(O/64) words. A
    // packed input with at most sparse_limit() set bits is projected as the XOR
    // of the columns of its set bits, found with a count-trailing-zeros walk
    // that counts them as it goes; a heavier one takes the plan's own
    // representation. The limit is set at construction from that
    // representation's word count and ceil(O/64), and a plan whose
    // representation is already no dearer than one walk keeps no columns. XOR
    // is exact, so the two forms publish the same row.
    //
    // The column table and the limit. The walk reads every input word and
    // folds ceil(O/64) words per set bit (plus the bit search); the
    // representation folds its own word count, so the walk wins up to
    // (representation words - input words) / (ceil(O/64) + 2) set bits.
    // A heavier input pays a partial walk before the representation, which
    // the light inputs a low-weight correction produces repay.
    void build_columns(const PCM& logical_pcm) {
        const int column_words = gf2_words(logical_count_);
        const std::size_t representation =
            mode_ == PackedLogicalProjectionMode::Dense ? dense_rows_.size()
                                                        : sparse_words_.size();
        const std::size_t walk = static_cast<std::size_t>(words_);
        if (column_words > kMaxColumnWords || representation <= walk) {
            return;
        }
        sparse_limit_ = (representation - walk) /
                        static_cast<std::size_t>(column_words + 2);
        if (sparse_limit_ == 0) {
            return;
        }
        column_words_ = column_words;
        columns_.assign(static_cast<std::size_t>(bit_count_) *
                            static_cast<std::size_t>(column_words),
                        std::uint64_t{0});
        for (int logical = 0; logical < logical_count_; ++logical) {
            const int begin =
                logical_pcm.csr_ptr[static_cast<std::size_t>(logical)];
            const int end =
                logical_pcm.csr_ptr[static_cast<std::size_t>(logical + 1)];
            for (int edge = begin; edge < end; ++edge) {
                const std::size_t bit = static_cast<std::size_t>(
                    logical_pcm.csr_ind[static_cast<std::size_t>(edge)]);
                columns_[bit * static_cast<std::size_t>(column_words) +
                         static_cast<std::size_t>(logical / 64)] ^=
                    std::uint64_t{1} << (logical % 64);
            }
        }
    }

    // The input bits of `word` that name a column: the final word's padding
    // is masked off, as every other representation ignores it.
    std::uint64_t word_mask(int word) const noexcept {
        const int tail = bit_count_ % 64;
        return word == words_ - 1 && tail != 0
                   ? (std::uint64_t{1} << tail) - 1U
                   : ~std::uint64_t{0};
    }

    // The column walk. The input's weight is counted as the walk finds its
    // bits, so an input over sparse_limit_ is abandoned (false, `out`
    // untouched) for the representation; the choice is the popcount's.
    template <typename WordReader>
    bool project_columns(WordReader&& read_word,
                         std::span<std::uint8_t> out) const noexcept {
        std::array<std::uint64_t, kMaxColumnWords> folded{};
        const std::size_t stride = static_cast<std::size_t>(column_words_);
        std::size_t weight = 0;
        for (int word = 0; word < words_; ++word) {
            std::uint64_t bits = read_word(word) & word_mask(word);
            if (bits == 0) {
                continue;
            }
            weight += static_cast<std::size_t>(std::popcount(bits));
            if (weight > sparse_limit_) {
                return false;
            }
            while (bits != 0) {
                const std::size_t bit =
                    static_cast<std::size_t>(word) * 64U +
                    static_cast<std::size_t>(std::countr_zero(bits));
                bits &= bits - 1U;
                const std::uint64_t* const column =
                    columns_.data() + bit * stride;
                for (std::size_t index = 0; index < stride; ++index) {
                    folded[index] ^= column[index];
                }
            }
        }
        for (int logical = 0; logical < logical_count_; ++logical) {
            out[static_cast<std::size_t>(logical)] =
                static_cast<std::uint8_t>(
                    (folded[static_cast<std::size_t>(logical / 64)] >>
                     (logical % 64)) &
                    std::uint64_t{1});
        }
        return true;
    }

    void validate_projection(const void* packed,
                             std::span<std::uint8_t> out) const {
        if (out.size() != static_cast<std::size_t>(logical_count_)) {
            LDPC_THROW("logical projection output row has the wrong size");
        }
        if (words_ != 0 && packed == nullptr) {
            LDPC_THROW("logical projection packed source is null");
        }
    }

    std::uint64_t load_byte_word(const std::uint8_t* packed,
                                 int word) const noexcept {
        const std::size_t byte_offset =
            static_cast<std::size_t>(word) * 8U;
        std::uint64_t value = 0;
        if constexpr (std::endian::native == std::endian::little) {
            if (word < full_words_) {
                std::memcpy(&value, packed + byte_offset, sizeof(value));
            } else {
                std::memcpy(&value, packed + byte_offset,
                            packed_bytes_ - byte_offset);
            }
        } else {
            const std::size_t byte_count =
                std::min(std::size_t{8}, packed_bytes_ - byte_offset);
            for (std::size_t byte = 0; byte < byte_count; ++byte) {
                value |= static_cast<std::uint64_t>(
                             packed[byte_offset + byte])
                         << (byte * 8U);
            }
        }
        return value;
    }

    template <typename BitReader>
    void project_csr(BitReader&& read_bit,
                     std::span<std::uint8_t> out) const noexcept {
        for (int logical = 0; logical < logical_count_; ++logical) {
            std::uint8_t parity = 0;
            const int begin = csr_ptr_[static_cast<std::size_t>(logical)];
            const int end =
                csr_ptr_[static_cast<std::size_t>(logical + 1)];
            for (int edge = begin; edge < end; ++edge) {
                parity ^= read_bit(
                    csr_ind_[static_cast<std::size_t>(edge)]);
            }
            out[static_cast<std::size_t>(logical)] = parity;
        }
    }

    template <typename WordReader>
    void project_sparse(WordReader&& read_word,
                        std::span<std::uint8_t> out) const noexcept {
        for (int logical = 0; logical < logical_count_; ++logical) {
            std::uint64_t folded = 0;
            const std::size_t begin =
                sparse_row_ptr_[static_cast<std::size_t>(logical)];
            const std::size_t end =
                sparse_row_ptr_[static_cast<std::size_t>(logical + 1)];
            for (std::size_t entry = begin; entry < end; ++entry) {
                const SparseWordEntry item = sparse_words_[entry];
                folded ^= item.mask & read_word(item.word);
            }
            out[static_cast<std::size_t>(logical)] =
                static_cast<std::uint8_t>(std::popcount(folded) & 1);
        }
    }

    template <typename WordReader>
    void project_dense(WordReader&& read_word,
                       std::span<std::uint8_t> out) const noexcept {
        const std::size_t word_count = static_cast<std::size_t>(words_);
        int logical = 0;
        for (; logical_count_ - logical >= 4; logical += 4) {
            const std::uint64_t* const row0 =
                dense_rows_.data() +
                static_cast<std::size_t>(logical + 0) * word_count;
            const std::uint64_t* const row1 =
                dense_rows_.data() +
                static_cast<std::size_t>(logical + 1) * word_count;
            const std::uint64_t* const row2 =
                dense_rows_.data() +
                static_cast<std::size_t>(logical + 2) * word_count;
            const std::uint64_t* const row3 =
                dense_rows_.data() +
                static_cast<std::size_t>(logical + 3) * word_count;
            std::uint64_t folded0 = 0;
            std::uint64_t folded1 = 0;
            std::uint64_t folded2 = 0;
            std::uint64_t folded3 = 0;
            for (int word = 0; word < words_; ++word) {
                const std::uint64_t hard = read_word(word);
                const std::size_t index = static_cast<std::size_t>(word);
                folded0 ^= row0[index] & hard;
                folded1 ^= row1[index] & hard;
                folded2 ^= row2[index] & hard;
                folded3 ^= row3[index] & hard;
            }
            out[static_cast<std::size_t>(logical + 0)] =
                static_cast<std::uint8_t>(std::popcount(folded0) & 1);
            out[static_cast<std::size_t>(logical + 1)] =
                static_cast<std::uint8_t>(std::popcount(folded1) & 1);
            out[static_cast<std::size_t>(logical + 2)] =
                static_cast<std::uint8_t>(std::popcount(folded2) & 1);
            out[static_cast<std::size_t>(logical + 3)] =
                static_cast<std::uint8_t>(std::popcount(folded3) & 1);
        }
        for (; logical < logical_count_; ++logical) {
            const std::uint64_t* const row =
                dense_rows_.data() +
                static_cast<std::size_t>(logical) * word_count;
            std::uint64_t folded = 0;
            for (int word = 0; word < words_; ++word) {
                folded ^= row[static_cast<std::size_t>(word)] &
                          read_word(word);
            }
            out[static_cast<std::size_t>(logical)] =
                static_cast<std::uint8_t>(std::popcount(folded) & 1);
        }
    }

    static constexpr int kMaxColumnWords = 4;

    int bit_count_ = 0;
    int logical_count_ = 0;
    int words_ = 0;
    std::size_t packed_bytes_ = 0;
    int full_words_ = 0;
    PackedLogicalProjectionMode mode_ =
        PackedLogicalProjectionMode::Csr;
    // The sparse column form: [bit][column_words_], empty unless requested
    // and cheaper than the representation for some input weight.
    int column_words_ = 0;
    std::size_t sparse_limit_ = 0;
    std::vector<std::uint64_t> columns_;

    std::vector<int> csr_ptr_;
    std::vector<int> csr_ind_;
    std::vector<std::size_t> sparse_row_ptr_;
    std::vector<SparseWordEntry> sparse_words_;
    std::vector<std::uint64_t> dense_rows_;
};

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_LOGICAL_PROJECTION_PLAN_HPP
