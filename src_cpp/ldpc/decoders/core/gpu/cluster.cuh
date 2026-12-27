// cluster.cuh
//
// Thread-block clusters, for every decoder that launches them: a shot or a member spread over several blocks that join
// and read each other's shared memory. They need compute capability 9.0, the only feature of this library that does.
//
// - On the device, shot_cluster() is cooperative_groups::this_cluster() in an image compiled for 9.0 or later. An 8.x
//   image compiles the cluster routes but never takes one, so its stand-in traps: a route that reached it by mistake
//   stops with a launch error and never returns wrong bits.
// - On the host, cluster_image(kernel, device) says whether that kernel may launch clusters: the device supports them
//   and the image it runs was compiled for 9.0 or later. The device alone is not enough, because 8.x PTX compiled at
//   run time on a 9.0 GPU still reports the device's support. Owners ask at configuration, for the exact instance that
//   each cluster route launches.

#pragma once
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace ldpc::gpu {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
struct NoCluster {
    __device__ void sync() const { __trap(); }
    __device__ unsigned num_blocks() const { __trap(); return 1; }
    __device__ unsigned block_rank() const { __trap(); return 0; }
    template <class T> __device__ T* map_shared_rank(T* shared, unsigned) const { __trap(); return shared; }
};
__device__ __forceinline__ NoCluster shot_cluster() { return {}; }
#else
__device__ __forceinline__ auto shot_cluster() { return cooperative_groups::this_cluster(); }
#endif
inline bool cluster_image(const void* kernel, int device) {
    int launch = 0;
    cudaFuncAttributes attributes{};
    if (cudaDeviceGetAttribute(&launch, cudaDevAttrClusterLaunch, device) == cudaSuccess && launch &&
        cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= 90)
        return true;
    (void)cudaGetLastError();
    return false;
}
}  // namespace ldpc::gpu
