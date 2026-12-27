// serial_ensemble_avx2_i16.cpp
//
// Horizontal serial min-sum for ensembles over sixteen shots at once, int16,
// AVX2. The body is serial_ensemble_horizontal_i16_kernel.inc; this file
// chooses the vector type and the exported entry.

#include "serial_ensemble_horizontal_i16_kernel.inc"
