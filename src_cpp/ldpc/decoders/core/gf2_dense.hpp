// gf2_dense.hpp
//
// Shared dense GF(2) bit-packed linear-algebra primitives used by the OSD and
// LSD families. A "row" is a packed
// array of uint64_t words, one bit per column, LSB-first within each word;
// the stride for an n-column matrix is gf2_words(n) = ceil(n / 64). The unused
// high bits of the final word of every row must stay zero (gf2_pack_csr
// guarantees this) so popcount-based parity over all words is exact.

#ifndef LDPC_DECODERS_CORE_GF2_DENSE_HPP
#define LDPC_DECODERS_CORE_GF2_DENSE_HPP

#include <algorithm>
#include <bit>
#include <cstdint>

#include "../../core/pcm.hpp"
#include "../../core/platform.hpp"
#include "detail/flat_rows.hpp"

namespace ldpc {

// Number of 64-bit words needed to store one row of `bit_count` columns.
LDPC_HOST_DEVICE inline int gf2_words(int bit_count) {
    // The caller-facing dimensions are signed ints. Subtract before adding
    // the quotient so INT_MAX stays well defined; the usual
    // `(bit_count + 63) / 64` overflows there.
    return bit_count <= 0 ? 0 : 1 + (bit_count - 1) / 64;
}

// Read/set/toggle a single column bit within a packed row.
LDPC_HOST_DEVICE inline bool gf2_get_bit(const uint64_t* row, int col) {
    return ((row[col >> 6] >> (col & 63)) & 1ULL) != 0ULL;
}
LDPC_HOST_DEVICE inline void gf2_set_bit(uint64_t* row, int col) {
    row[col >> 6] |= (1ULL << (col & 63));
}
LDPC_HOST_DEVICE inline void gf2_toggle_bit(uint64_t* row, int col) {
    row[col >> 6] ^= (1ULL << (col & 63));
}

// dst ^= src over `words` 64-bit words (one GF(2) row addition).
LDPC_HOST_DEVICE inline void gf2_xor_row(uint64_t* dst, const uint64_t* src, int words) {
    for (int w = 0; w < words; ++w) {
        dst[w] ^= src[w];
    }
}

// Parity of (row & x): the single H-row * x bit over GF(2).
inline uint8_t gf2_row_parity(const uint64_t* row, const uint64_t* x, int words) {
    uint8_t acc = 0;
    for (int w = 0; w < words; ++w) {
        acc ^= static_cast<uint8_t>(std::popcount(row[w] & x[w]) & 1);
    }
    return acc;
}

// Pack a canonical CSR parity-check matrix into row-major 64-bit words. Each
// unique coordinate is toggled once. Zero-fill first so last-word padding
// stays 0.
inline void gf2_pack_csr(const PCM& pcm, uint64_t* rows_out, int words) {
    const int check_count = pcm.check_count;
    // Avoid even zero-offset arithmetic on a null vector::data() pointer.
    // This is the ordinary representation for a zero-row or zero-bit PCM.
    if (check_count <= 0 || words <= 0) {
        return;
    }
    std::fill(rows_out,
              rows_out + static_cast<size_t>(check_count) * static_cast<size_t>(words),
              0ULL);
    for (int r = 0; r < check_count; ++r) {
        uint64_t* row = rows_out + static_cast<size_t>(r) * static_cast<size_t>(words);
        const int start = pcm.csr_ptr[static_cast<size_t>(r)];
        const int end = pcm.csr_ptr[static_cast<size_t>(r + 1)];
        for (int k = start; k < end; ++k) {
            gf2_toggle_bit(row, pcm.csr_ind[static_cast<size_t>(k)]);
        }
    }
}

// Verify H * x == syndrome (mod 2) against packed PCM rows.
inline bool gf2_verify_syndrome(const uint64_t* pcm_rows, const uint64_t* x,
                                detail::SyndromeView syndrome,
                                int check_count, int words) {
    if (words <= 0) {
        for (int r = 0; r < check_count; ++r) {
            if ((syndrome[static_cast<size_t>(r)] & 1U) != 0) {
                return false;
            }
        }
        return true;
    }
    for (int r = 0; r < check_count; ++r) {
        const uint64_t* row = pcm_rows + static_cast<size_t>(r) * static_cast<size_t>(words);
        if (gf2_row_parity(row, x, words) != (syndrome[static_cast<size_t>(r)] & 1U)) {
            return false;
        }
    }
    return true;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_GF2_DENSE_HPP
