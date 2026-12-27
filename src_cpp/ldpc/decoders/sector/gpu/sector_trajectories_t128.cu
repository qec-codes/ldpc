// gpu/sector_trajectories_t128.cu
//
// Compiles the 128-thread trajectory kernels. The list of kernels is in
// kernels/sector_instantiations.inc, and the choice of a launch in
// sector_decoder.cu.

#include "sector_task_group.cuh"
// Broadcast scratch precedes the lazily instantiated sum scratch in this shape.
namespace ldpc::gpu {
template __device__ double SectorTaskGroup<128>::broadcast<double>(double, int);
template __device__ int SectorTaskGroup<128>::broadcast<int>(int, int);
}
#define LDPC_SECTOR_THREADS 128
#include "sector_kernels.cuh"
