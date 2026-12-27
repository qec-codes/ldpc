// serial_ensemble_edge_i16_avx2.cpp
//
// The AVX2 kernel of serial_ensemble_edge_i16.hpp, sixteen edges at once. The
// body is serial_ensemble_edge_i16_kernel.inc. Compile it with AVX2 alone;
// edge_row_i16() calls it after a run-time check.
//
// AVX2 has no masked load or store of 16-bit words, so the last, partial block
// goes through a small buffer. No store may write past the row.

#include "serial_ensemble_edge_i16_kernel.inc"

namespace ldpc::ensemble_simd::detail {

void edge_row_i16_avx2(const EdgeRowI16& row) noexcept {
    if (row.initial) {
        edge_row_words<true>(row);
    } else {
        edge_row_words<false>(row);
    }
}

}  // namespace ldpc::ensemble_simd::detail
