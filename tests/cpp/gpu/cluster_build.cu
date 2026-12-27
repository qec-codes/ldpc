// Whether this build's kernels take thread-block clusters on device 0: the
// device supports them and the image it runs is 9.0+ (gpu::cluster_image).
// This unit is compiled for the build's own architectures, so its probe kernel
// runs the image the library's kernels run. Where this is false (a pre-9.0
// image), a test that requires a cluster route prints "SKIP(cluster) <case>"
// and asserts that the owner took none. The launch shapes a device's register
// budget, multiprocessor count or memory may change are asserted against the
// owner's own readback (path_capacity, execution_info, workspace_plan).
#include "ldpc/decoders/core/gpu/cluster.cuh"

namespace {
__global__ void cluster_build_probe() {}
}  // namespace

bool cluster_build() { return ldpc::gpu::cluster_image((const void*)cluster_build_probe, 0); }
