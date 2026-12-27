// The vector objects of the direct belief propagation streams, and the name of a message format.

#ifndef LDPC_TESTS_CPP_SUPPORT_BP_VECTOR_STREAMS_HPP
#define LDPC_TESTS_CPP_SUPPORT_BP_VECTOR_STREAMS_HPP

#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"

#include <cstdint>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ldpc_test {

template <typename T>
const char* lane_name() {
    if constexpr (std::is_same_v<T, float>) return "f32";
    else if constexpr (std::is_same_v<T, double>) return "f64";
    else if constexpr (std::is_same_v<T, std::int16_t>) return "i16";
    else return "i8";
}

template <typename T>
struct VectorStreams {
    using Kernel = void (*)(const ldpc::bpsimd::EngineArgs<T>&);
    const char* name;
    int width;
    Kernel layered;
    Kernel flooding;
    Kernel vertical;
};

// Every object that this build holds and this processor runs, up to the cap of LDPC_SIMD_BACKEND.
template <typename T>
std::vector<VectorStreams<T>> vector_streams() {
    namespace bps = ldpc::bpsimd;
    std::vector<VectorStreams<T>> objects;
    [[maybe_unused]] const std::string_view widest = bps::active_simd_backend();
#if defined(LDPC_BP_SIMD_AVX512)
    if (bps::avx512_runtime_available() && widest == "avx512") {
        objects.push_back({"avx512", static_cast<int>(64U / sizeof(T)), bps::layered_minsum_avx512,
                           bps::single_scan_flooding_avx512, bps::serial_vertical_minsum_avx512});
    }
#endif
#if defined(LDPC_BP_SIMD_AVX2)
    if (bps::avx2_runtime_available() && (widest == "avx2" || widest == "avx512")) {
        objects.push_back({"avx2", static_cast<int>(32U / sizeof(T)), bps::layered_minsum_avx2,
                           bps::single_scan_flooding_avx2, bps::serial_vertical_minsum_avx2});
    }
#endif
#if defined(LDPC_BP_SIMD_NEON)
    if (widest == "neon") {
        objects.push_back({"neon", static_cast<int>(16U / sizeof(T)), bps::layered_minsum_neon,
                           bps::single_scan_flooding_neon, bps::serial_vertical_minsum_neon});
    }
#endif
    return objects;
}

}  // namespace ldpc_test

#endif  // LDPC_TESTS_CPP_SUPPORT_BP_VECTOR_STREAMS_HPP
