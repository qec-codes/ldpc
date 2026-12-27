// The repair hand-off sanitise on the device (bp/shared/bp_numerics.hpp, the
// function every CUDA hand-off kernel calls) against an independent spelling
// of the rule: NaN to +0, +-inf to +-bound, every finite value bit for bit,
// float and double, under the floating bound and an integer store's
// dequantised saturation. A hostile posterior row sanitised on the device then
// feeds the CUDA LSD-0 and OSD-0 solvers, whose corrections satisfy the target.
#include <cuda_runtime.h>
#include "ldpc/decoders/bp/shared/bp_numerics.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/lsd/gpu/lsd_decoder.hpp"
#include "ldpc/decoders/osd/gpu/osd_decoder.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using ldpc::gpu::Buffer;
using ldpc::gpu::check;

template <class T>
__global__ void sanitize(const T* in, T* out, int n, T bound) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = ldpc::bp::sanitize_handoff_llr(in[i], bound);
}

template <class T> T rule(T value, T bound) {
    if (value != value) return T(0);
    if (value == std::numeric_limits<T>::infinity()) return bound;
    if (value == -std::numeric_limits<T>::infinity()) return -bound;
    return value;
}

template <class T> std::vector<T> on_device(const std::vector<T>& values, T bound) {
    Buffer<T> in, out;
    in.reserve(values.size());
    out.reserve(values.size());
    check(cudaMemcpy(in.data(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    sanitize<<<4, 128>>>(in.data(), out.data(), int(values.size()), bound);
    check(cudaGetLastError(), "launch sanitise");
    std::vector<T> result(values.size());
    check(cudaMemcpy(result.data(), out.data(), result.size() * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return result;
}

template <class T> std::size_t run_rule() {
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    std::vector<T> values{nan, -nan, inf, -inf, T(0), T(-0.0), std::numeric_limits<T>::denorm_min(),
                          std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest(), T(1), T(-3.5)};
    std::mt19937_64 rng(0xdec0de);
    std::uniform_real_distribution<double> draw(-1e5, 1e5);
    for (int i = 0; i < 4000; ++i) values.push_back(T(draw(rng)));
    std::size_t compared = 0;
    for (const T bound : {ldpc::bp::handoff_llr_bound<T>(), ldpc::bp::handoff_llr_bound<T>(T(1) / T(32), 32767)}) {
        const auto device = on_device(values, bound);
        for (std::size_t i = 0; i < values.size(); ++i) {
            const T want = rule(values[i], bound), host = ldpc::bp::sanitize_handoff_llr(values[i], bound);
            if (std::memcmp(&device[i], &want, sizeof(T)) || std::memcmp(&host, &want, sizeof(T)))
                throw std::runtime_error("the device or host sanitise differs from the documented rule");
            ++compared;
        }
    }
    return compared;
}

template <class T> std::size_t run_solvers() {
    std::mt19937 rng(434);
    const int m = 16, n = 32;
    std::vector<int> ptr(1, 0), ind;
    for (int r = 0; r < m; ++r) {
        for (int b = 0; b < n; ++b)
            if (b % m == r || (b * 7 + 3) % m == r || rng() % 100 < 8) ind.push_back(b);
        ptr.push_back(int(ind.size()));
    }
    const ldpc::PCM h(m, n, ptr, ind);
    ldpc::LsdDecoderGpu<T> gpu_lsd(h);
    ldpc::OsdDecoderGpu<T> gpu_osd(h);
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    std::size_t solves = 0;
    for (int trial = 0; trial < 24; ++trial) {
        std::vector<uint8_t> error(n), syndrome(m, 0);
        for (auto& v : error) v = uint8_t(rng() % 6 == 0);
        for (int r = 0; r < m; ++r)
            for (int k = ptr[r]; k < ptr[r + 1]; ++k) syndrome[r] ^= error[ind[k]];
        std::vector<T> hostile(n);
        const T specials[] = {nan, inf, -inf, -nan};
        for (int b = 0; b < n; ++b)
            hostile[b] = b % 3 == 0 ? specials[(b / 3 + trial) % 4] : T(int(rng() % 9) - 3);
        const std::vector<T> clean = on_device(hostile, ldpc::bp::handoff_llr_bound<T>());
        ldpc::gpu::Stream stream;
        Buffer<uint8_t> s, out, ok;
        Buffer<T> soft;
        s.upload(syndrome.data(), syndrome.size(), stream);
        soft.upload(clean.data(), clean.size(), stream);
        out.reserve(n);
        ok.reserve(1);
        for (int family = 0; family < 2; ++family) {
            if (family) gpu_osd.solve_device(s.data(), soft.data(), out.data(), ok.data(), 1, n,
                                             static_cast<cudaStream_t>(stream));
            else gpu_lsd.solve_device(s.data(), soft.data(), out.data(), ok.data(), 1, n,
                                      static_cast<cudaStream_t>(stream));
            std::vector<uint8_t> correction(n);
            uint8_t satisfied = 0;
            out.download(correction.data(), correction.size(), stream);
            ok.download(&satisfied, 1, stream);
            stream.synchronize();
            std::vector<uint8_t> parity(m, 0);
            for (int r = 0; r < m; ++r)
                for (int k = ptr[r]; k < ptr[r + 1]; ++k) parity[r] ^= correction[ind[k]];
            if (!satisfied || parity != syndrome)
                throw std::runtime_error("a solve of the device-sanitised row does not satisfy its target");
            ++solves;
        }
    }
    return solves;
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        const std::size_t values = run_rule<float>() + run_rule<double>();
        const std::size_t solves = run_solvers<float>() + run_solvers<double>();
        std::printf("handoff sanitize: %zu device values match the rule; %zu solves satisfied\n", values, solves);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
