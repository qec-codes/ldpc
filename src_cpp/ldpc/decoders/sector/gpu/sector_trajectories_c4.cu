// gpu/sector_trajectories_c4.cu
//
// Compiles the trajectory kernels of a cluster of four 512-thread blocks, for
// small calls of the float32 decoder. The decoder takes them for a call whose
// (shot, path) clusters all fit on the device at once.
//
// The list of kernels is in kernels/sector_instantiations.inc, and the choice
// of a launch in sector_decoder.cu.

#define LDPC_SECTOR_THREADS 2048
#include "sector_kernels.cuh"
