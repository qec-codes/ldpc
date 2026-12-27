// gpu/sector_trajectories_w1.cu
//
// Compiles the 32-thread trajectory kernels (one warp). The list of kernels is
// in kernels/sector_instantiations.inc, and the choice of a launch in
// sector_decoder.cu.

#define LDPC_SECTOR_THREADS 32
#include "sector_kernels.cuh"
