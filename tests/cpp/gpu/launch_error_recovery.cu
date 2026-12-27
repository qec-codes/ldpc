// A launch the runtime refuses for its shape (a block wider than the device
// allows, a non-portable cluster size the kernel never opted into) raises
// through gpu::check and leaves the thread's last-error slot clear, so the next
// unrelated decode on the same thread runs (core/gpu/runtime.hpp, check).
#include <cuda_runtime.h>
#include "ldpc/decoders/bp/gpu/bp_decoder.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {
__global__ void idle() {}

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    }
}

// One refused launch through gpu::check, then a BP decode on the same thread.
void refused_then_decode(const char* name, cudaLaunchConfig_t config) {
    bool raised = false;
    try {
        ldpc::gpu::check(cudaLaunchKernelEx(&config, idle), name);
    } catch (const ldpc::gpu::CudaError&) {
        raised = true;
    }
    expect(raised, std::string(name) + " raises");
    expect(cudaPeekAtLastError() == cudaSuccess, std::string(name) + " leaves the last-error slot clear");
    ldpc::PCM h(2, 3, {0, 2, 4}, {0, 1, 1, 2});
    ldpc::BpOptions<float> options;
    options.max_iterations = 4;
    ldpc::BpDecoderGpu<float> bp(h, std::vector<float>(3, 2.0F), options);
    std::vector<std::uint8_t> out(3);
    try {
        bp.batch_decode_flat(std::vector<std::uint8_t>{0, 0}, 1, out);
        expect(out == std::vector<std::uint8_t>{0, 0, 0}, std::string(name) + " then a decode publishes its shot");
    } catch (const std::exception& error) {
        expect(false, std::string(name) + " then a decode raised: " + error.what());
    }
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    cudaLaunchConfig_t wide{};
    wide.gridDim = dim3(1);
    wide.blockDim = dim3(2048);
    refused_then_decode("a 2,048-thread block", wide);
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = 16;
    cluster.val.clusterDim.y = 1;
    cluster.val.clusterDim.z = 1;
    cudaLaunchConfig_t clustered{};
    clustered.gridDim = dim3(16);
    clustered.blockDim = dim3(512);
    clustered.attrs = &cluster;
    clustered.numAttrs = 1;
    refused_then_decode("a 16-block cluster without the non-portable opt-in", clustered);
    std::printf("launch error recovery: failures=%d\n", failures);
    return failures ? 1 : 0;
}
