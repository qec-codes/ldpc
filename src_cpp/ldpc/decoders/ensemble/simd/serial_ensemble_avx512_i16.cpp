// serial_ensemble_avx512_i16.cpp
//
// Horizontal serial min-sum for ensembles over thirty-two shots at once, int16,
// AVX-512BW. The body is serial_ensemble_horizontal_i16_kernel.inc; this file
// chooses the vector type and the exported entry, and it alone is compiled with
// the wide flags.

#define LDPC_ENSEMBLE_I16_AVX512_W32 1
#include "serial_ensemble_horizontal_i16_kernel.inc"
