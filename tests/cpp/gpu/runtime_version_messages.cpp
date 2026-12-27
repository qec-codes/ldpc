// The named version handshake: each disagreement between a build and a machine
// names its remedy (runtime.hpp, explain_version_error). Host only, no GPU.
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include <cstdlib>
#include <iostream>
#include <string>
static void require(bool ok, const char* what) { if (!ok) { std::cerr << what << '\n'; std::exit(1); } }
int main() {
    using ldpc::gpu::explain_version_error;
    const auto driver = explain_version_error(cudaErrorInsufficientDriver, 12080, 13040, 12, 0);
    require(driver.find("CUDA 12.8") != std::string::npos && driver.find("CUDA 13.0 or newer") != std::string::npos,
            "an old driver names both versions and the driver to install");
    const auto ptx = explain_version_error(cudaErrorUnsupportedPtxVersion, 13000, 13040, 12, 0);
    require(ptx.find("compute capability 120") != std::string::npos &&
                ptx.find("-DCMAKE_CUDA_ARCHITECTURES=120-real)") != std::string::npos &&
                ptx.find("CUDA 13.0") != std::string::npos,
            "unusable PTX names the GPU, the driver and both remedies");
    const auto image = explain_version_error(cudaErrorNoKernelImageForDevice, 13040, 13040, 10, 3);
    require(image.find("-DCMAKE_CUDA_ARCHITECTURES=103-real)") != std::string::npos, "no image names the rebuild");
    require(explain_version_error(cudaErrorNoDevice, 0, 13040, 0, 0).find("needs an NVIDIA GPU") != std::string::npos, "no GPU names what is missing");
    require(explain_version_error(cudaErrorInvalidValue, 13040, 13040, 12, 0).empty(), "other errors are unchanged");
    require(explain_version_error(cudaErrorNoKernelImageForDevice, 13040, 13040, 0, 0).find("<this GPU's NN>") !=
                std::string::npos, "an unread capability is named as unknown");
    std::cout << driver << '\n' << ptx << '\n' << image << '\n';
}
