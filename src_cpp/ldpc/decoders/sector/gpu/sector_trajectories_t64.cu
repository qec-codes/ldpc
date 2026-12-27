// gpu/sector_trajectories_t64.cu
//
// Compiles the 64-thread trajectory kernels. The list of kernels is in
// kernels/sector_instantiations.inc, and the choice of a launch in
// sector_decoder.cu.

#include "sector_task_group.cuh"
// Instantiated ahead of the kernels, which fixes where the collectives' shared scratch lies.
namespace ldpc::gpu {
template __device__ std::uint64_t SectorTaskGroup<64>::sum(std::uint64_t);
template __device__ double SectorTaskGroup<64>::broadcast<double>(double, int);
template __device__ int SectorTaskGroup<64>::broadcast<int>(int, int);
}
#define LDPC_SECTOR_THREADS 64
#include "sector_kernels.cuh"
