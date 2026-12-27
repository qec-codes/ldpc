// gpu/sector_mixed_history_t64.cu
//
// Compiles the 64-thread trajectory kernels with a round-minimum history for
// paths of different message types. The list is
// kernels/sector_mixed_history_instantiations.inc; the arithmetic is in the
// shared bodies.

#define LDPC_SECTOR_THREADS 64
#define LDPC_SECTOR_HISTORY_BODY
#define LDPC_SECTOR_MIXED_HISTORY_BODY
#include "sector_kernels.cuh"
