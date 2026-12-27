// gpu/sector_history_t512.cu
//
// Compiles the 512-thread trajectory kernels of integer paths that keep a round-minimum history. The
// decoder launches them for the small calls that b1_launch admits (sector_decoder_kernel_policy.inc).
// To add a kernel, extend kernels/sector_history_instantiations.inc.

#include "sector_task_group.cuh"
// Instantiated ahead of the kernels, so that the collectives' shared scratch lies as in the 512-thread trajectory unit.
namespace ldpc::gpu {
template __device__ std::uint64_t SectorTaskGroup<512>::sum(std::uint64_t);
template __device__ double SectorTaskGroup<512>::broadcast<double>(double, int);
template __device__ int SectorTaskGroup<512>::broadcast<int>(int, int);
}
#define LDPC_SECTOR_THREADS 512
#define LDPC_SECTOR_HISTORY_BODY
#include "sector_kernels.cuh"
