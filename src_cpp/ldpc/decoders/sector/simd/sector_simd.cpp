// simd/sector_simd.cpp
//
// Chooses the kernel table of the sector decoder (select_sector_kernels) and builds the scalar one, which is the
// reference for every vector table.
//
// Compile it for the baseline instruction set. The check of the CPU, the operating system and the process cap must stay
// here and never move into an ISA object: no vector instruction may run before the check has passed.

#include "sector_simd_internal.hpp"
#include "sector_lanes.hpp"
#include "../../../core/error.hpp"
#include "../../../core/platform.hpp"

#include "sector_quantized_lanes.hpp"
namespace {
template <typename T>
using SectorLocalLanes = std::conditional_t<std::is_integral_v<T>,
    ::ldpc::sector_simd::QuantizedLanes<T, ::ldpc::sector_simd::QuantizedScalarWide, ::ldpc::sector_simd::ScalarLanes<float>>,
    ::ldpc::sector_simd::ScalarLanes<T>>;
}
#define LDPC_SECTOR_KERNELS_INC_LANES(T) SectorLocalLanes<T>
#include "sector_kernels.inc"
#undef LDPC_SECTOR_KERNELS_INC_LANES
namespace ldpc::sector_simd { namespace {
#include "sector_joint_search.inc"
} }

namespace ldpc {
namespace sector_simd {

#if defined(LDPC_HAVE_SECTOR_AVX2) && !defined(LDPC_DISABLE_SIMD)
#define LDPC_SECTOR_AVX2_OBJECT 1
#else
#define LDPC_SECTOR_AVX2_OBJECT 0
#endif
#if defined(LDPC_HAVE_SECTOR_AVX512) && !defined(LDPC_DISABLE_SIMD)
#define LDPC_SECTOR_AVX512_OBJECT 1
#else
#define LDPC_SECTOR_AVX512_OBJECT 0
#endif
#if defined(LDPC_HAVE_SECTOR_NEON) && !defined(LDPC_DISABLE_SIMD)
#define LDPC_SECTOR_NEON_OBJECT 1
#else
#define LDPC_SECTOR_NEON_OBJECT 0
#endif

namespace detail {

Kernels<float> sector_kernels_f32_scalar() noexcept {
    return SectorBody<float>::table("scalar", runtime::CpuSimdBackend::Scalar);
}
Kernels<double> sector_kernels_f64_scalar() noexcept {
    return SectorBody<double>::table("scalar", runtime::CpuSimdBackend::Scalar);
}

Kernels<std::int16_t> sector_kernels_i16_scalar() noexcept {
    return SectorBody<std::int16_t>::table("scalar", runtime::CpuSimdBackend::Scalar);
}
Kernels<std::int8_t> sector_kernels_i8_scalar() noexcept {
    return SectorBody<std::int8_t>::table("scalar", runtime::CpuSimdBackend::Scalar);
}

}  // namespace detail

bool sector_avx2_compiled() noexcept { return LDPC_SECTOR_AVX2_OBJECT != 0; }
bool sector_avx512_compiled() noexcept { return LDPC_SECTOR_AVX512_OBJECT != 0; }
bool sector_neon_compiled() noexcept { return LDPC_SECTOR_NEON_OBJECT != 0; }

namespace {

const runtime::SimdKernelAvailability& selection() {
    static const runtime::SimdKernelAvailability resolved = [] {
        runtime::validate_process_simd_backend_cap();
        return runtime::resolve_kernel_availability({
            LDPC_SECTOR_AVX2_OBJECT != 0, false,
            LDPC_SECTOR_AVX512_OBJECT != 0, LDPC_SECTOR_NEON_OBJECT != 0});
    }();
    return resolved;
}

// Which vector objects this build carries and this CPU, OS and `cap` admit.
struct Admitted {
    bool avx512, avx2, neon;
};
Admitted admitted(runtime::CpuSimdBackend cap) {
    const runtime::SimdKernelAvailability& s = selection();
    // The object also runs AVX512CD (vplzcntd in the code tables) and the
    // VEX-encoded scalar FMA that __builtin_fmaf compiles to.
    return {s.avx512_512 && runtime::cpu_simd_capabilities().avx512cd && runtime::cpu_simd_capabilities().fma &&
                runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx512),
            s.avx2_256 && runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx2),
            s.neon_128 && runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon)};
}

}  // namespace

Kernels<float> select_sector_kernels_f32(runtime::CpuSimdBackend cap,
                                         int force_lane_width) {
    [[maybe_unused]] const auto [avx512, avx2, neon] = admitted(cap);
    if (force_lane_width == 16) {
#if LDPC_SECTOR_AVX512_OBJECT
        if (avx512) return detail::sector_kernels_f32_avx512();
#endif
        LDPC_THROW("sector: lane width 16 needs a runnable AVX-512 object under the cap");
    }
    if (force_lane_width == 8) {
#if LDPC_SECTOR_AVX2_OBJECT
        if (avx2) return detail::sector_kernels_f32_avx2();
#endif
        LDPC_THROW("sector: lane width 8 needs a runnable AVX2 object under the cap");
    }
    if (force_lane_width == 4) {
#if LDPC_SECTOR_NEON_OBJECT
        if (neon) return detail::sector_kernels_f32_neon();
#endif
        LDPC_THROW("sector: lane width 4 needs a runnable NEON object under the cap");
    }
    if (force_lane_width == 1) {
        return detail::sector_kernels_f32_scalar();
    }
#if LDPC_SECTOR_AVX512_OBJECT
    if (avx512) return detail::sector_kernels_f32_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (avx2) return detail::sector_kernels_f32_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (neon) return detail::sector_kernels_f32_neon();
#endif
    return detail::sector_kernels_f32_scalar();
}

Kernels<float> select_sector_single_kernels_f32(runtime::CpuSimdBackend cap) {
    [[maybe_unused]] const auto [avx512, avx2, neon] = admitted(cap);
#if LDPC_SECTOR_AVX512_OBJECT
    if (avx512) return detail::sector_kernels_f32_w1_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (avx2) return detail::sector_kernels_f32_w1_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (neon) return detail::sector_kernels_f32_w1_neon();
#endif
    return detail::sector_kernels_f32_scalar();
}

Kernels<double> select_sector_kernels_f64(runtime::CpuSimdBackend cap,
                                          int force_lane_width) {
    [[maybe_unused]] const auto [avx512, avx2, neon] = admitted(cap);
    if (force_lane_width == 4) {
#if LDPC_SECTOR_AVX2_OBJECT
        if (avx2) return detail::sector_kernels_f64_avx2();
#endif
        LDPC_THROW("sector: float64 lane width 4 needs a runnable AVX2 object under the cap");
    }
    if (force_lane_width > 1) {
        LDPC_THROW("sector: the float64 decoder has forced lane widths 1 and 4 (AVX2) only");
    }
    if (force_lane_width == 1) return detail::sector_kernels_f64_scalar();
#if LDPC_SECTOR_AVX2_OBJECT
    if (avx2) return detail::sector_kernels_f64_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (neon) return detail::sector_kernels_f64_neon();
#endif
    return detail::sector_kernels_f64_scalar();
}

Kernels<std::int16_t> select_sector_kernels_i16(runtime::CpuSimdBackend isa) {
#if LDPC_SECTOR_AVX512_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx512) return detail::sector_kernels_i16_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx2) return detail::sector_kernels_i16_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (isa == runtime::CpuSimdBackend::Neon) return detail::sector_kernels_i16_neon();
#endif
    (void)isa;
    return detail::sector_kernels_i16_scalar();
}
LocalVisitBody<std::int16_t> select_sector_pair_visit_i16(const Kernels<std::int16_t>& table) {
#if LDPC_SECTOR_AVX512_OBJECT
    if (table.isa == runtime::CpuSimdBackend::Avx512 && table.width == 16) return detail::sector_pair_visit_i16_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (table.isa == runtime::CpuSimdBackend::Avx2 && table.width == 8) return detail::sector_pair_visit_i16_avx2();
    if (table.isa == runtime::CpuSimdBackend::Avx2 && table.width == 1) return detail::sector_row_visit_i16_words_avx2();
#endif
    (void)table;
    return nullptr;
}
Kernels<std::int8_t> select_sector_kernels_i8(runtime::CpuSimdBackend isa) {
#if LDPC_SECTOR_AVX512_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx512) return detail::sector_kernels_i8_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx2) return detail::sector_kernels_i8_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (isa == runtime::CpuSimdBackend::Neon) return detail::sector_kernels_i8_neon();
#endif
    (void)isa;
    return detail::sector_kernels_i8_scalar();
}

Kernels<std::int16_t> select_sector_single_kernels_i16(runtime::CpuSimdBackend isa) {
#if LDPC_SECTOR_AVX512_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx512) return detail::sector_kernels_i16_w1_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx2) return detail::sector_kernels_i16_w1_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (isa == runtime::CpuSimdBackend::Neon) return detail::sector_kernels_i16_w1_edge_neon();
#endif
    (void)isa;
    return detail::sector_kernels_i16_scalar();
}
Kernels<std::int8_t> select_sector_single_kernels_i8(runtime::CpuSimdBackend isa) {
#if LDPC_SECTOR_AVX512_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx512) return detail::sector_kernels_i8_w1_avx512();
#endif
#if LDPC_SECTOR_AVX2_OBJECT
    if (isa == runtime::CpuSimdBackend::Avx2) return detail::sector_kernels_i8_w1_avx2();
#endif
#if LDPC_SECTOR_NEON_OBJECT
    if (isa == runtime::CpuSimdBackend::Neon) return detail::sector_kernels_i8_w1_neon();
#endif
    (void)isa;
    return detail::sector_kernels_i8_scalar();
}

sector_detail::JointSearch select_joint_search([[maybe_unused]] runtime::CpuSimdBackend cap) {
#if LDPC_SECTOR_AVX2_OBJECT
    if (admitted(cap).avx2) return detail::joint_search_avx2();
#endif
    return &JointLoopSearch::improve;
}

}  // namespace sector_simd
}  // namespace ldpc
