// serial_ensemble_vertical_crossshot_i16.cpp
//
// Vertical serial min-sum for ensembles over sixteen shots at once, int16, AVX2. The body is
// serial_ensemble_vertical_i16_kernel.inc; this file chooses the vector type and the exported entry.

#include "serial_ensemble_vertical_i16_kernel.inc"
