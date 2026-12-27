// gpu/sector_history_repair.cu
//
// Compiles the repair kernels that read the round-minimum history (one message
// type). They are apart from the trajectory kernels, whose shared scratch has
// another layout. The arithmetic is in the shared bodies under kernels/.

#define LDPC_SECTOR_HISTORY_BODY
#define LDPC_SECTOR_HISTORY_REPAIR
#include "sector_kernels.cuh"
