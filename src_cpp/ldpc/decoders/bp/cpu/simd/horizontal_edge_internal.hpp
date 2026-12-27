// horizontal_edge_internal.hpp
//
// The private link between horizontal_edge.cpp and the kernels for AVX2 and
// NEON. No intrinsic type may appear here.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_INTERNAL_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_INTERNAL_HPP

#include "horizontal_edge.hpp"

namespace ldpc {
namespace bp_simd {
namespace detail {

// How the lanes of a register stand in a posterior: each at its own column, in
// pairs of consecutive columns, or in fours (EdgeRow).
enum class Columns { Singles, Pairs, Fours };

void horizontal_edge_round_avx2(const EdgeRound<float>& round) noexcept;
void horizontal_edge_round_avx2(const EdgeRound<double>& round) noexcept;
void horizontal_edge_round_avx2(const EdgeRound<std::int16_t>& round) noexcept;
void flooding_edge_round_avx2(const EdgeRound<float>& round) noexcept;
void flooding_edge_round_avx2(const EdgeRound<double>& round) noexcept;
void flooding_edge_round_avx2(const EdgeRound<std::int16_t>& round) noexcept;

void horizontal_edge_round_neon(const EdgeRound<float>& round) noexcept;
void horizontal_edge_round_neon(const EdgeRound<double>& round) noexcept;
void horizontal_edge_round_neon(const EdgeRound<std::int16_t>& round) noexcept;
void flooding_edge_round_neon(const EdgeRound<float>& round) noexcept;
void flooding_edge_round_neon(const EdgeRound<double>& round) noexcept;
void flooding_edge_round_neon(const EdgeRound<std::int16_t>& round) noexcept;

}  // namespace detail
}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_EDGE_INTERNAL_HPP
