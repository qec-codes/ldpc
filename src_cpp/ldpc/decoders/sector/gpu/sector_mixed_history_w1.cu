// gpu/sector_mixed_history_w1.cu
//
// Compiles the 32-thread trajectory kernels (one warp) with a round-minimum
// history for paths of different message types. The list is
// kernels/sector_mixed_history_instantiations.inc; the arithmetic is in the
// shared bodies.

#define LDPC_SECTOR_THREADS 32
#define LDPC_SECTOR_HISTORY_BODY
#define LDPC_SECTOR_MIXED_HISTORY_BODY
#include "sector_kernels.cuh"
