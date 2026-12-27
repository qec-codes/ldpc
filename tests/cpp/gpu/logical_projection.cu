// Exact byte projection boundaries shared by pipelines, sectors and windows.
// The scalar oracle consumes raw CSR, including repeated edges and row offsets.
#include <cuda_runtime.h>
#include "ldpc/decoders/core/gpu/logical_projection.cuh"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include <cstdio>
#include <vector>

namespace {
using ldpc::gpu::Buffer;
using ldpc::gpu::check;

__global__ void project(const uint8_t* hard, uint8_t* output, const int* ptr,
                        const int* ind, int rows, const uint8_t* shift, bool from_top) {
    ldpc::gpu::project_hard_logicals(hard, output, ptr, ind, rows, shift, from_top);
}

template<class T> void upload(Buffer<T>& device, const std::vector<T>& host) {
    device.reserve(host.size());
    if (!host.empty())
        check(cudaMemcpy(device.data(), host.data(), host.size() * sizeof(T),
                         cudaMemcpyHostToDevice), "upload projection fixture");
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        const std::vector<std::vector<int>> shapes = {
            {}, {0, 0, 0, 0, 0}, {31}, {32}, {33}, {257},
            {0, 1, 32, 33, 2, 257}, std::vector<int>(70, 3), std::vector<int>(9, 65),
            std::vector<int>(5, 65)};
        Buffer<uint8_t> hard_device, shift_device, output_device;
        Buffer<int> ptr_device, ind_device;
        std::vector<uint8_t> hard(263);
        for (std::size_t i = 0; i < hard.size(); ++i) hard[i] = (i * 17 + i / 7) % 2;
        upload(hard_device, hard);
        std::size_t cases = 0, checked_bytes = 0;
        for (const auto& degrees : shapes) {
            const int rows = int(degrees.size());
            // Nonzero ptr[0] tests the CSR extent decision and offset traversal.
            std::vector<int> ptr{3}, ind(3, -1);
            std::vector<uint8_t> shift(rows);
            for (int r = 0; r < rows; ++r) {
                shift[r] = uint8_t((r + 1) % 2);
                for (int k = 0; k < degrees[r]; ++k) {
                    // The last shape isolates lanes 1/2/4/8/16: omitting any
                    // shuffle stage must fail, even if duplicate pairs cancel.
                    const int bit = degrees.size() == 5 && degrees[0] == 65
                        ? int(k == (1 << r))
                        : (k / 2 * 19 + r * 11) % int(hard.size());
                    ind.push_back(bit);
                }
                ptr.push_back(int(ind.size()));
            }
            upload(ptr_device, ptr);
            upload(ind_device, ind);
            upload(shift_device, shift);
            for (bool shifted : {false, true}) {
                std::vector<uint8_t> expected(rows + 2, 0xa5);
                for (int r = 0; r < rows; ++r) {
                    uint8_t value = shifted ? shift[r] : 0;
                    for (int k = ptr[r]; k < ptr[r + 1]; ++k) value ^= hard[ind[k]];
                    expected[r + 1] = value;
                }
                for (int width : {32, 64, 128, 256}) for (bool from_top : {false, true}) {
                    std::vector<uint8_t> actual(rows + 2, 0xa5);
                    upload(output_device, actual);
                    // Empty projections must accept all-null borrowed views.
                    project<<<1, width>>>(rows ? hard_device.data() : nullptr,
                        rows ? output_device.data() + 1 : nullptr,
                        rows ? ptr_device.data() : nullptr,
                        rows ? ind_device.data() : nullptr, rows,
                        rows && shifted ? shift_device.data() : nullptr, from_top);
                    check(cudaGetLastError(), "launch projection");
                    check(cudaMemcpy(actual.data(), output_device.data(), actual.size(),
                                     cudaMemcpyDeviceToHost), "read projection");
                    if (actual != expected)
                        throw std::runtime_error("logical projection or output guard mismatch");
                    ++cases;
                    checked_bytes += actual.size();
                }
            }
        }
        std::printf("logical projection: %zu cases, %zu checked bytes\n", cases, checked_bytes);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
