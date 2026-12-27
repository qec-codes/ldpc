// simd/sector_simd_avx512.cpp
//
// The AVX-512 kernel tables of the sector decoder: sector_kernels.inc compiled over sixteen float or int32 lanes, and
// the single-shot tables, whose names carry "w1".
//
// - float;
// - int16 and int8, over int32 arithmetic (sector_quantized_lanes.hpp), with an int16 horizontal visit in 32 narrow
//   lanes;
// - "avx512-w1-fma", float for single shots: the scalar vocabulary under this unit's flags, so that phi uses hardware
//   multiply-adds, with its horizontal visit in sector_row_lanes.inc;
// - "avx512-w1", int16 and int8 for single shots, with prior deltas and the horizontal visit in vector lanes
//   (sector_row_lanes.inc), and the readers of the first cycle's evidence (sector_first_cycle.inc).
//
// CMake sets the flags and switches contraction off. Enter this unit only through sector_simd.cpp. The tag type of the
// single-shot tables lives in the anonymous namespace, so no function is shared with the baseline copy.

#define LDPC_SIMD_ISA_AVX512 1
#include "../../bp/cpu/simd/simd_lanes.hpp"
#include "sector_simd_internal.hpp"
#include "../../../core/platform.hpp"

#include "sector_quantized_lanes.hpp"
namespace {
struct W1FmaTag {};
template <typename T>
using SectorLocalLanes = std::conditional_t<std::is_integral_v<T>,
    ::ldpc::sector_simd::QuantizedLanes<T, ::ldpc::bpsimd::VLanes<std::int32_t>, ::ldpc::bpsimd::VLanes<float>>,
    ::ldpc::bpsimd::VLanes<T>>;
// The int16 table's vocabulary with the pair iteration's (horizontal_iteration_pairs, sector_kernels.inc): two edges of a
// row a zmm of 16-bit lanes (AVX-512BW), as the AVX2 object's at its width.
struct SectorPairLanesI16 : SectorLocalLanes<std::int16_t> {
    using Pair = ::ldpc::sector_simd::PairLanesI16Avx512;
};
}
#define LDPC_SECTOR_KERNELS_INC_LANES(T) SectorLocalLanes<T>
#include "sector_kernels.inc"
namespace ldpc::sector_simd { namespace {
#include "sector_row_lanes.inc"
#include "sector_first_cycle.inc"
} }
#undef LDPC_SECTOR_KERNELS_INC_LANES

namespace ldpc {
namespace sector_simd {
namespace detail {

Kernels<float> sector_kernels_f32_avx512() noexcept {
    return SectorBody<float>::table("avx512", runtime::CpuSimdBackend::Avx512);
}

Kernels<float> sector_kernels_f32_w1_avx512() noexcept {
    Kernels<float> k = SectorBody<float, ScalarLanesFma<float, W1FmaTag>>::table(
        "avx512-w1-fma", runtime::CpuSimdBackend::Avx512);
    k.local_visit_h_minsum = &SectorRowLanesF32<ScalarLanesFma<float, W1FmaTag>>::visit;
    return k;
}

Kernels<std::int16_t> sector_kernels_i16_avx512() noexcept {
    return SectorBody<std::int16_t>::table("avx512", runtime::CpuSimdBackend::Avx512);
}
// The int16 table's horizontal visit with the pair iteration, which the decoder binds in place of
// local_visit_h_minsum under its admission (SectorDecoder::pair_iteration_admitted).
LocalVisitBody<std::int16_t> sector_pair_visit_i16_avx512() noexcept {
    return &SectorBody<std::int16_t, SectorPairLanesI16>::local_visit<false>;
}
Kernels<std::int8_t> sector_kernels_i8_avx512() noexcept {
    return SectorBody<std::int8_t>::table("avx512", runtime::CpuSimdBackend::Avx512);
}

// The width-1 integer tables: the integer bodies over this object's width-1
// int32 vocabulary (QuantizedScalarWideW1, sector_quantized_lanes.hpp) and
// its width-1 float vocabulary, for the single-shot routes; the horizontal
// min-sum visit runs a row's edges in this object's lanes and the int8
// min-sum interface runs over dense parents (sector_row_lanes.inc).
template <typename Q>
using SectorW1IntLanes = QuantizedLanes<Q, QuantizedScalarWideW1<W1FmaTag>, ScalarLanesFma<float, W1FmaTag>>;
Kernels<std::int16_t> sector_kernels_i16_w1_avx512() noexcept {
    Kernels<std::int16_t> k = SectorBody<std::int16_t, SectorW1IntLanes<std::int16_t>>::table("avx512-w1", runtime::CpuSimdBackend::Avx512);
    k.local_visit_h_minsum = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::visit;
    k.install_quantized_f32 = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::install_quantized<float>;
    k.install_quantized_f64 = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::install_quantized<double>;
    set_first_cycle(k);
    return k;
}
Kernels<std::int8_t> sector_kernels_i8_w1_avx512() noexcept {
    Kernels<std::int8_t> k = SectorBody<std::int8_t, SectorW1IntLanes<std::int8_t>>::table("avx512-w1", runtime::CpuSimdBackend::Avx512);
    k.local_visit_h_minsum = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::visit;
    k.install_quantized_f32 = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::install_quantized<float>;
    k.install_quantized_f64 = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::install_quantized<double>;
    set_first_cycle(k);
    k.minsum_extrinsic_initial = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::extrinsic_initial;
    k.minsum_extrinsic = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::extrinsic;
    k.minsum_aggregate = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::aggregate;
    return k;
}

}  // namespace detail
}  // namespace sector_simd
}  // namespace ldpc
