// serial_ensemble_edge_i16.hpp
//
// Runs one check row of one int16 member with the edges of the row in the
// vector lanes: thirty-two with AVX-512BW, sixteen with AVX2, eight with NEON.
// A team that decodes one shot uses it where the node lane declines. It is the
// int16 form of bp/cpu/simd/horizontal_edge.hpp.
//
// - One call is one row. The order of the rows, the convergence test and the
//   team stay with the caller.
// - The result must equal ScalarHorizontalMember<int16_t>::run_row byte for
//   byte. serial_ensemble_edge_i16_kernel.inc, the one body of the three
//   kernels, says why it does.
// - The posterior is read by gathers of a dword at byte offset 2 * column, so
//   its array must be readable two bytes past its last element. The caller's
//   scratch has that padding.

#ifndef LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_EDGE_I16_HPP
#define LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_EDGE_I16_HPP

#include "../../../runtime/backend_registry.hpp"

#include <cstdint>

namespace ldpc::ensemble_simd {

// The licence of every object: a row of at least sixteen edges (one AVX2
// register, half an AVX-512 one, two NEON ones); shorter rows stay scalar.
inline constexpr int kEdgeRowI16Width = 16;
// The NEON object's own licence: one register.
inline constexpr int kEdgeRowI16NeonWidth = 8;

struct EdgeRowI16 {
    const int* columns = nullptr;   // the row's CSR columns, `degree` of them
    std::int16_t* c2b = nullptr;    // the row's messages, contiguous
    std::int16_t* posterior = nullptr;  // the member's posterior (padded)
    std::int16_t* row_cache = nullptr;  // >= degree rounded up to whole registers
    int degree = 0;
    bool syndrome = false;
    bool default_transform = true;
    std::int16_t offset = 0;             // steps
    std::int16_t normalization_q15 = 0;  // 0 is the identity
    std::int16_t clamp = 0;              // steps; 0 is off
    bool initial = false;  // the member's first round: `c2b` is written unread
};

// The widest object compiled, supported by this CPU (AVX512F/BW/VL, else AVX2;
// NEON on AArch64) and admitted by the process cap and by `cap`; Scalar when
// none is. The probes are read once.
runtime::CpuSimdBackend edge_row_i16_tier(runtime::CpuSimdBackend cap) noexcept;
// One row on the object `tier` names (a tier edge_row_i16_tier returned). The
// caller has checked degree >= kEdgeRowI16Width, the licence of every object, or,
// for the NEON object alone, degree >= kEdgeRowI16NeonWidth.
void edge_row_i16(const EdgeRowI16& row, runtime::CpuSimdBackend tier) noexcept;
// The lane count of the object `tier` names (int16 words per register); 0 for
// Scalar.
inline int edge_row_i16_width(runtime::CpuSimdBackend tier) noexcept {
    switch (tier) {
        case runtime::CpuSimdBackend::Avx512:
            return 32;
        case runtime::CpuSimdBackend::Avx2:
            return 16;
        case runtime::CpuSimdBackend::Neon:
            return 8;
        default:
            return 0;
    }
}

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_ENSEMBLE_SIMD_SERIAL_ENSEMBLE_EDGE_I16_HPP
