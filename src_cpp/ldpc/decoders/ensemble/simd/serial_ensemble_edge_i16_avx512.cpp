// serial_ensemble_edge_i16_avx512.cpp
//
// The AVX-512BW kernel of serial_ensemble_edge_i16.hpp, thirty-two edges at
// once. The body is serial_ensemble_edge_i16_kernel.inc. Compile it with
// AVX512F, DQ, BW and VL; edge_row_i16() calls it after a run-time check.

#define LDPC_ENSEMBLE_I16_AVX512_W32 1
#include "serial_ensemble_edge_i16_kernel.inc"

namespace ldpc::ensemble_simd::detail {

void edge_row_i16_avx512(const EdgeRowI16& row) noexcept {
    if (row.initial) {
        edge_row_words<true>(row);
    } else {
        edge_row_words<false>(row);
    }
}

}  // namespace ldpc::ensemble_simd::detail
