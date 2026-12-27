// gpu/sector_mixed_history_repair.cu
//
// Compiles the repair kernels that read the round-minimum history of paths with different
// message types, and the row repairs of every integer cohort that keeps one. Proofs, the
// admission of a solve and the sums over paths are in the shared bodies under kernels/.

#define LDPC_SECTOR_HISTORY_BODY
#define LDPC_SECTOR_MIXED_HISTORY_BODY
#include "sector_kernels.cuh"
