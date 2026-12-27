// serial_ensemble_vertical_neon.cpp
//
// Vertical serial min-sum for ensembles over four float32 or two float64 shots
// at once, NEON. The body is serial_ensemble_vertical_avx2.cpp; this file
// chooses the lane operations and the exported entries.

#define LDPC_ENSEMBLE_VERTICAL_NEON 1
#include "serial_ensemble_vertical_avx2.cpp"
