// simd/sector_simd_internal.hpp
//
// The table constructors that each instruction set's unit exports, for sector_simd.cpp alone: one for each element type
// and one for each single-shot table. A build without a unit leaves its symbols undefined, so every use must stay
// behind that unit's preprocessor guard.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_INTERNAL_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_INTERNAL_HPP

#include "sector_simd.hpp"

#include <bit>
#include <cassert>
#include <cstring>

namespace ldpc {
namespace sector_simd {
namespace detail {

Kernels<float> sector_kernels_f32_scalar() noexcept;
Kernels<double> sector_kernels_f64_scalar() noexcept;
Kernels<float> sector_kernels_f32_avx2() noexcept;
// The float64 tables: four lanes in the AVX2 object, two in the NEON one
// (the float64 decoder otherwise runs the scalar body).
Kernels<double> sector_kernels_f64_avx2() noexcept;
Kernels<double> sector_kernels_f64_neon() noexcept;
Kernels<float> sector_kernels_f32_avx512() noexcept;
Kernels<float> sector_kernels_f32_neon() noexcept;
// The width-1 float tables of the vector objects (the scalar definition
// under that object's flags; see sector_lanes.hpp ScalarLanesFma).
Kernels<float> sector_kernels_f32_w1_avx2() noexcept;
Kernels<float> sector_kernels_f32_w1_avx512() noexcept;
Kernels<float> sector_kernels_f32_w1_neon() noexcept;

Kernels<std::int16_t> sector_kernels_i16_scalar() noexcept;
Kernels<std::int16_t> sector_kernels_i16_avx2() noexcept;
// Horizontal int16 visits over two edges per register (sector_kernels.inc, horizontal_iteration_pairs).
LocalVisitBody<std::int16_t> sector_pair_visit_i16_avx2() noexcept;
// The AVX2 width-1 int16 table's horizontal visit with the row iteration in 16-bit lanes (sector_row_lanes.inc,
// iteration_words), under the same admission.
LocalVisitBody<std::int16_t> sector_row_visit_i16_words_avx2() noexcept;
Kernels<std::int16_t> sector_kernels_i16_avx512() noexcept;
// The AVX-512 int16 table's horizontal visit with the pair iteration at sixteen shots (AVX-512BW lanes).
LocalVisitBody<std::int16_t> sector_pair_visit_i16_avx512() noexcept;
Kernels<std::int16_t> sector_kernels_i16_neon() noexcept;
Kernels<std::int8_t> sector_kernels_i8_scalar() noexcept;
Kernels<std::int8_t> sector_kernels_i8_avx2() noexcept;
Kernels<std::int8_t> sector_kernels_i8_avx512() noexcept;
Kernels<std::int8_t> sector_kernels_i8_neon() noexcept;
// The width-1 integer tables of the vector objects (the integer bodies under
// that object's flags; see sector_quantized_lanes.hpp QuantizedScalarWideW1).
Kernels<std::int16_t> sector_kernels_i16_w1_avx2() noexcept;
Kernels<std::int16_t> sector_kernels_i16_w1_avx512() noexcept;
Kernels<std::int16_t> sector_kernels_i16_w1_neon() noexcept;
#if defined(__aarch64__)
Kernels<std::int16_t> sector_kernels_i16_w1_edge_neon() noexcept;
#endif
Kernels<std::int8_t> sector_kernels_i8_w1_avx2() noexcept;
Kernels<std::int8_t> sector_kernels_i8_w1_avx512() noexcept;
Kernels<std::int8_t> sector_kernels_i8_w1_neon() noexcept;

// The loops of the joint repair (sector_joint_search.inc).
::ldpc::sector_detail::JointSearch joint_search_avx2() noexcept;

}  // namespace detail
}  // namespace sector_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_SIMD_INTERNAL_HPP
