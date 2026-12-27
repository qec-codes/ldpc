// serial_ensemble_neon_i16.cpp
//
// Horizontal serial min-sum for ensembles over eight shots at once, int16,
// NEON. The body is serial_ensemble_horizontal_i16_kernel.inc; this file
// chooses the vector type and the exported entry.

#define LDPC_ENSEMBLE_I16_NEON_W8 1
#include "serial_ensemble_horizontal_i16_kernel.inc"
