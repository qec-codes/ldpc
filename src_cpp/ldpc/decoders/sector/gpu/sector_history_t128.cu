// gpu/sector_history_t128.cu
//
// Compiles the 128-thread trajectory kernels that keep a round-minimum history.
// They are apart from the plain trajectories, whose machine code must stay as
// it is when an entry is added here. To add a kernel, extend
// kernels/sector_history_instantiations.inc.

#define LDPC_SECTOR_THREADS 128
#define LDPC_SECTOR_HISTORY_BODY
#include "sector_kernels.cuh"
