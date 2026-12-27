// vertical_wave_i16_ops.hpp
//
// The register operations of vertical_wave_i16_kernel.inc: sixteen 32-bit
// lanes, one register with AVX-512 and two with AVX2. AVX2 has no scatter and
// stores the active lanes one by one, which cannot conflict. The helpers need
// internal linkage, because both units define the same names.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_HPP
#include <immintrin.h>
#include <cstdint>
#include <bit>
namespace ldpc::bp_simd {
namespace {
using LaneMask = std::uint16_t;
#if defined(LDPC_VERTICAL_I16_AVX2)
#include "vertical_wave_i16_ops_avx2.hpp"
#else
#include "vertical_wave_i16_ops_avx512.hpp"
#endif
}  // namespace
}  // namespace ldpc::bp_simd
#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_HPP
