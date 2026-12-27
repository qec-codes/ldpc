// gpu/sector_trajectories_t512.cu
//
// Compiles the 512-thread trajectory kernels, for small calls of the float32 decoder
// whose paths share one message type. The decoder launches them where b1_launch admits
// the call (sector_decoder_kernel_policy.inc) and no cluster launch takes it first.
//
// The list of kernels is in kernels/sector_instantiations.inc.

#include "sector_task_group.cuh"
// Instantiated ahead of the kernels, which fixes where the collectives' shared scratch lies.
namespace ldpc::gpu {
template __device__ std::uint64_t SectorTaskGroup<512>::sum(std::uint64_t);
template __device__ double SectorTaskGroup<512>::broadcast<double>(double, int);
template __device__ int SectorTaskGroup<512>::broadcast<int>(int, int);
}
#define LDPC_SECTOR_THREADS 512
#include "sector_kernels.cuh"
