// The CUDA LSD comparator on every ordered pair of hostile keys (NaN, signed
// zeros, infinities, ties) against an independent spelling of the documented
// order: NaN keys last, signed zeros tied, then the cyclic global-bit rank.
// The CPU growth-key order is checked against the same oracle on the host.
#include <cuda_runtime.h>
#include "ldpc/decoders/lsd/gpu/key_order.cuh"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using ldpc::gpu::Buffer;
using ldpc::gpu::check;

template <class T>
__global__ void rank_pairs(const T* keys, int n, int shift, unsigned char* out) {
    const int a = blockIdx.x, b = threadIdx.x;
    out[a * n + b] = ldpc::gpu::lsd_detail::cheaper(a, b, keys, n, shift);
}

__global__ void rank_wide_tie(unsigned char* out) {
    constexpr int n = (1 << 30) + 1;
    // A shift of -1 puts column zero last and the highest column next to last.
    out[0] = ldpc::gpu::lsd_detail::cheaper(n - 1, 0, 1.f, 1.f, n, n - 1);
    out[1] = ldpc::gpu::lsd_detail::cheaper(1, n - 1, 1.f, 1.f, n, n - 1);
}

bool key_first(double x, double y) {
    const bool xn = x != x, yn = y != y;
    return xn || yn ? !xn && yn : x < y;
}

template <class T> std::size_t run() {
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    const std::vector<T> keys{T(1), nan, T(-0.0), -inf, T(1), T(0.0), inf, -nan, T(-2), nan, T(0.5), T(1)};
    const int n = int(keys.size());
    Buffer<T> device_keys;
    Buffer<unsigned char> device_out;
    device_keys.reserve(keys.size());
    device_out.reserve(keys.size() * keys.size());
    rank_wide_tie<<<1, 1>>>(device_out.data());
    check(cudaGetLastError(), "launch wide tie");
    unsigned char wide[2]{};
    check(cudaMemcpy(wide, device_out.data(), sizeof(wide), cudaMemcpyDeviceToHost), "read wide tie");
    if (!wide[0] || !wide[1]) throw std::runtime_error("device LSD cyclic rank wraps at signed width");
    check(cudaMemcpy(device_keys.data(), keys.data(), keys.size() * sizeof(T), cudaMemcpyHostToDevice),
          "upload keys");
    std::size_t pairs = 0;
    for (int shift = 0; shift < n; ++shift) {
        rank_pairs<<<n, n>>>(device_keys.data(), n, shift, device_out.data());
        check(cudaGetLastError(), "launch comparator");
        std::vector<unsigned char> actual(keys.size() * keys.size());
        check(cudaMemcpy(actual.data(), device_out.data(), actual.size(), cudaMemcpyDeviceToHost),
              "read comparator");
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
                const double x = double(keys[a]), y = double(keys[b]);
                const bool tied = !key_first(x, y) && !key_first(y, x);
                const bool expected = key_first(x, y) || (tied && (a + shift) % n < (b + shift) % n);
                if (bool(actual[a * n + b]) != expected)
                    throw std::runtime_error("device LSD comparator differs from the documented order");
                if (ldpc::lsd_detail::key_cheaper(x, y) != key_first(x, y) ||
                    ldpc::lsd_detail::key_cheaper(keys[a], keys[b]) != key_first(x, y))
                    throw std::runtime_error("shared growth-key order differs from the documented order");
                ++pairs;
            }
    }
    return pairs;
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        const std::size_t pairs = run<float>() + run<double>();
        std::printf("LSD key order: %zu device pairs match the host order\n", pairs);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
