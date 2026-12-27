// serial_ensemble_edge_i16_neon.cpp
//
// The NEON kernel of serial_ensemble_edge_i16.hpp, eight edges at once. The
// body is serial_ensemble_edge_i16_kernel.inc. edge_row_i16() calls it under
// every backend cap that admits NEON (edge_row_i16_tier).
//
// NEON has no gather, so the posterior is read with one load a column and
// nothing is read past the array.

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)

#define LDPC_ENSEMBLE_I16_NEON_W8 1
#include "serial_ensemble_edge_i16_kernel.inc"

namespace ldpc::ensemble_simd::detail {

void edge_row_i16_neon(const EdgeRowI16& row) noexcept {
    if (row.initial) {
        edge_row_words<true>(row);
    } else {
        edge_row_words<false>(row);
    }
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON
