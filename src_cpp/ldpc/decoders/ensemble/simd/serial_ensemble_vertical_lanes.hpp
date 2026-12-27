// serial_ensemble_vertical_lanes.hpp
//
// The vector types and operations of the vertical kernels over many shots, for
// float32 and float64 on each instruction set, so that one kernel source serves
// both precisions. The definitions are in the _avx2, _avx512 and _neon files,
// which this header includes.
//
// The AVX2 and the AVX-512 kernels stay two sources: the first needs a special
// value in unused lanes, the second masks its stores. Only the scalar type is a
// parameter.
//
// - With AVX-512, the integers that go with float64 lanes (edge ids, `known`,
//   parity) stay in a 512-bit register and use its low eight lanes, `kActiveInt
//   = 0xFF`. The 256-bit masked forms would need AVX512VL, which this unit's
//   flags and the run-time check do not ask for.
// - Load those integers masked and unaligned: eight int32 are 32 bytes, and a
//   full load would read past the item, perhaps across a page.
// - AND every comparison of them with `kActiveInt`, because lanes 8 to 15 hold
//   zeros. With float32 `kActiveInt` is 0xFFFF and neither rule has an effect.

#ifndef LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_HPP
#define LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_HPP

#if defined(LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

#include <cstdint>

namespace ldpc::ensemble_simd::detail {

#if defined(LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512)
#include "serial_ensemble_vertical_lanes_avx512.hpp"
#endif  // LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512

#if defined(LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2)
#include "serial_ensemble_vertical_lanes_avx2.hpp"
#endif  // LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2

#if defined(LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON)
#include "serial_ensemble_vertical_lanes_neon.hpp"
#endif  // LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_VERTICAL_LANES_HPP
