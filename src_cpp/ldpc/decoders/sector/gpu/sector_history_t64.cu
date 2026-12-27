// gpu/sector_history_t64.cu
//
// Compiles the 64-thread trajectory kernels that keep a round-minimum history.
// They are apart from the plain trajectories, whose machine code must stay as
// it is when an entry is added here. To add a kernel, extend
// kernels/sector_history_instantiations.inc.

#define LDPC_SECTOR_THREADS 64
#define LDPC_SECTOR_HISTORY_BODY
#include "sector_kernels.cuh"
