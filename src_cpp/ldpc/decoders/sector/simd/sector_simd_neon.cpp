// simd/sector_simd_neon.cpp
//
// The NEON kernel tables of the sector decoder: sector_kernels.inc compiled over four float or int32 lanes and two
// double lanes, and the single-shot tables, whose names carry "w1".
//
// - float, and double (the bytes of the scalar table);
// - int16 and int8, over int32 arithmetic (sector_quantized_lanes.hpp);
// - "neon-w1-fma", float for single shots, with its horizontal visit in sector_row_lanes.inc and groups in four lanes;
// - "neon-w1-edge", int16 for single shots: a row of eight edges or more takes eight 16-bit lanes, and the fallback for
//   a single group reuses the exact first-cycle messages. sector_first_cycle.inc reads the first cycle's evidence.
//
// CMake sets the flags and switches contraction off. Enter this unit only through sector_simd.cpp.

#define LDPC_SIMD_ISA_NEON 1
#include "../../bp/cpu/simd/simd_lanes.hpp"
#include "sector_simd_internal.hpp"
#include "../../../core/platform.hpp"

#include "sector_quantized_lanes.hpp"
#include "../../ensemble/simd/serial_ensemble_edge_i16.hpp"
namespace {
struct W1FmaTag {};
template <typename T>
using SectorLocalLanes = std::conditional_t<std::is_integral_v<T>,
    ::ldpc::sector_simd::QuantizedLanes<T, ::ldpc::bpsimd::VLanes<std::int32_t>, ::ldpc::bpsimd::VLanes<float>>,
    ::ldpc::bpsimd::VLanes<T>>;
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

Kernels<float> sector_kernels_f32_neon() noexcept {
    return SectorBody<float>::table("neon", runtime::CpuSimdBackend::Neon);
}

Kernels<double> sector_kernels_f64_neon() noexcept {
    return SectorBody<double>::table("neon", runtime::CpuSimdBackend::Neon);
}

Kernels<float> sector_kernels_f32_w1_neon() noexcept {
    Kernels<float> k = SectorBody<float, ScalarLanesFma<float, W1FmaTag>>::table(
        "neon-w1-fma", runtime::CpuSimdBackend::Neon);
    k.local_visit_h_minsum = &SectorRowLanesF32<ScalarLanesFma<float, W1FmaTag>>::visit;
    return k;
}

Kernels<std::int16_t> sector_kernels_i16_neon() noexcept {
    return SectorBody<std::int16_t>::table("neon", runtime::CpuSimdBackend::Neon);
}
Kernels<std::int8_t> sector_kernels_i8_neon() noexcept {
    return SectorBody<std::int8_t>::table("neon", runtime::CpuSimdBackend::Neon);
}

// The width-1 integer tables: the integer bodies over this object's width-1
// int32 vocabulary (QuantizedScalarWideW1, sector_quantized_lanes.hpp) and
// its width-1 float vocabulary, for the single-shot routes; the horizontal
// min-sum visit runs a row's edges in four int32 lanes, the quantised install
// four columns at a time, and the int8 min-sum interface runs over dense
// parents (sector_row_lanes.inc). The int16 visit's layouts run the eight-lane
// node lane where they are admitted (SectorDecoder::build_node_lane_bank).
template <typename Q>
using SectorW1IntLanes = QuantizedLanes<Q, QuantizedScalarWideW1<W1FmaTag>, ScalarLanesFma<float, W1FmaTag>>;
struct SectorW1I16 : SectorW1IntLanes<std::int16_t> {
    static constexpr bool reuse_initial_exclusions = true;
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && !defined(LDPC_DISABLE_SIMD)
    // The edge kernel gathers single words on ARM. A sector row contains distinct columns.
    // Above one edge the sector transform is the word transform with the tighter message cap.
    static bool edge_row(std::int16_t* posterior, std::int16_t* messages, const int* columns,
                         int degree, bool syndrome, const Transform<std::int16_t>& tf) noexcept {
        constexpr int cache_words = 256;
        if (degree < ensemble_simd::kEdgeRowI16NeonWidth || degree > cache_words ||
            tf.storage_cap != std::numeric_limits<std::int16_t>::max() || tf.cap <= 0)
            return false;
        alignas(16) std::int16_t cache[cache_words];
        ensemble_simd::EdgeRowI16 row;
        row.columns = columns;
        row.c2b = messages;
        row.posterior = posterior;
        row.row_cache = cache;
        row.degree = degree;
        row.syndrome = syndrome;
        row.default_transform = tf.default_transform;
        row.offset = tf.offset;
        row.normalization_q15 = tf.normalization_q15;
        row.clamp = tf.clamp > 0 ? std::min(tf.clamp, tf.cap) : tf.cap;
        ensemble_simd::edge_row_i16(row, runtime::CpuSimdBackend::Neon);
        return true;
    }
#endif
};
Kernels<std::int16_t> sector_kernels_i16_w1_neon() noexcept {
    Kernels<std::int16_t> k = SectorBody<std::int16_t, SectorW1IntLanes<std::int16_t>>::table("neon-w1", runtime::CpuSimdBackend::Neon);
    set_first_cycle(k);
    k.local_visit_h_minsum = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::visit;
    k.install_quantized_f32 = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::install_quantized<float>;
    k.install_quantized_f64 = &SectorRowLanesInt<std::int16_t, SectorW1IntLanes<std::int16_t>>::install_quantized<double>;
    return k;
}
Kernels<std::int16_t> sector_kernels_i16_w1_edge_neon() noexcept {
    // Share the other entries with the ordinary width-one table.
    auto table = sector_kernels_i16_w1_neon();
    using Body = SectorBody<std::int16_t, SectorW1I16>;
    table.name = "neon-w1-edge";
    table.local_visit_h_minsum = &Body::local_visit<false>;
    // The all-groups lanes, whose per-group fallback (a group list) reuses equal exclusions.
    table.code_extrinsic_initial = &Body::bucket_code_extrinsic_initial;
    return table;
}
Kernels<std::int8_t> sector_kernels_i8_w1_neon() noexcept {
    Kernels<std::int8_t> k = SectorBody<std::int8_t, SectorW1IntLanes<std::int8_t>>::table("neon-w1", runtime::CpuSimdBackend::Neon);
    set_first_cycle(k);
    k.local_visit_h_minsum = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::visit;
    k.install_quantized_f32 = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::install_quantized<float>;
    k.install_quantized_f64 = &SectorRowLanesInt<std::int8_t, SectorW1IntLanes<std::int8_t>>::install_quantized<double>;
    k.minsum_extrinsic_initial = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::extrinsic_initial;
    k.minsum_extrinsic = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::extrinsic;
    k.minsum_aggregate = &SectorCodeLanesI8<SectorW1IntLanes<std::int8_t>>::aggregate;
    return k;
}

}  // namespace detail
}  // namespace sector_simd
}  // namespace ldpc
