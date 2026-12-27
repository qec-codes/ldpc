// simd_lanes.hpp
//
// Gives the vector unit that includes it its lane type, VLanes<T>, and the
// suffix of its exported symbols, LDPC_SIMD_SYM(name). The kernels name only
// these two, so one kernel body is compiled once for each instruction set. A
// unit is a few lines:
//
//     simd_executor_avx512.cpp   #define LDPC_SIMD_ISA_AVX512 1
//                                #include "bp_simd_kernels.inc"
//     simd_executor_avx2.cpp     #define LDPC_SIMD_ISA_AVX2 1
//                                #include "bp_simd_kernels.inc"
//
// - CMake compiles each unit with its own flags, where the compiler has them.
//   Which one runs is decided at run time, within the configured cap.
// - `mask` is an unsigned integer with one bit a
//   lane, so that AVX2 and NEON fit as well.
// - `pred` is what a comparison gives: the mask itself with AVX-512, a whole
//   vector with AVX2 and NEON, which form bits only of what a kernel stores.
//   The types that the sector kernels use say the latter by kVectorPredicates
//   (sector/simd/sector_lanes.hpp).
//
// A new instruction set needs a header like simd_lanes_avx2.hpp and three lines
// here. The kernels do not change.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_HPP

#if defined(LDPC_SIMD_ISA_AVX512)

#include "simd_lanes_avx512.hpp"
namespace ldpc {
namespace bpsimd {
template <typename T>
using VLanes = V512<T>;
}  // namespace bpsimd
}  // namespace ldpc
#define LDPC_SIMD_SYM(base) base##_avx512

#elif defined(LDPC_SIMD_ISA_AVX2)

#include "simd_lanes_avx2.hpp"
namespace ldpc {
namespace bpsimd {
template <typename T>
using VLanes = V256<T>;
}  // namespace bpsimd
}  // namespace ldpc
#define LDPC_SIMD_SYM(base) base##_avx2

#elif defined(LDPC_SIMD_ISA_NEON)

#include "simd_lanes_neon.hpp"
namespace ldpc {
namespace bpsimd {
template <typename T>
using VLanes = V128<T>;
}  // namespace bpsimd
}  // namespace ldpc
#define LDPC_SIMD_SYM(base) base##_neon

#else
#error "simd_lanes.hpp requires LDPC_SIMD_ISA_AVX512, LDPC_SIMD_ISA_AVX2 or LDPC_SIMD_ISA_NEON"
#endif

#endif  // LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_HPP
