// simd/sector_phi.inc
//
// phi(x) = -log tanh(x/2) in the float lanes of each instruction set, for the
// exact rule between the sectors. The polynomial is written once
// (../shared/sector_phi.hpp) over PhiOps<V>, a small set of operations that
// each instruction set supplies here.
//
// Every instantiation must give the same bits. The operations run in the same
// order, each multiply-add rounds once (std::fma in the scalar form), and the
// compiler may not contract others. The scalar result is the reference.
//
// A fragment of sector_kernels.inc, inside its anonymous namespace.

#ifndef LDPC_SECTOR_KERNELS_INC_LANES
#error "sector_phi.inc is included by sector_kernels.inc only"
#endif

// The method. Every argument of the outer phi is a sum of positive terms, so
// nothing cancels and float precision is that of the stored message.
//
//     x >= 1:  e = exp(-x) by range reduction (n = nearest(x log2 e), r = x - n ln2 in two parts, a degree-7
//              series for e^-r, 2^-n by exponent bits); phi = 2 atanh(e) = 2e sum_{k<7} e^2k / (2k+1).
//              e <= 0.368, so the truncation is below 6e-8 relative.
//     x <  1:  u = x/2; phi = -log(u tanh(u)/u) with tanh(u)/u a degree-6 series in u^2 (u <= 0.5: below 1e-7
//              relative), the log by exponent extraction and 2 atanh((m-1)/(m+1)) on the mantissa in
//              [sqrt(1/2), sqrt(2)).
//
// An argument above 87 is clamped: exp(-87) is near the smallest normal float,
// and phi there is below 1e-37.
template <typename V>
struct PhiOps;

// ---- scalar float ---------------------------------------------------------
template <>
struct PhiOps<::ldpc::sector_simd::ScalarLanes<float>> {
    using v = float;
    using mask = std::uint32_t;
    static v set(float x) noexcept { return x; }
    static v mul(v a, v b) noexcept { return a * b; }
    static v add(v a, v b) noexcept { return a + b; }
    static v sub(v a, v b) noexcept { return a - b; }
    static v div(v a, v b) noexcept { return a / b; }
    static v fma(v a, v b, v c) noexcept { return std::fma(a, b, c); }  // a b + c, one rounding
    static v vmin(v a, v b) noexcept { return a < b ? a : b; }
    static v vmax(v a, v b) noexcept { return a < b ? b : a; }
    static v nearest(v a) noexcept { return std::nearbyint(a); }
    // 2^n for an integer-valued n in [-126, 127]
    static v pow2(v n) noexcept {
        const std::int32_t i = static_cast<std::int32_t>(n);
        return std::bit_cast<float>(static_cast<std::uint32_t>(i + 127) << 23);
    }
    // frexp: y = m 2^k with m in [0.5, 1)
    static v exponent(v y) noexcept {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(y);
        return static_cast<float>(static_cast<std::int32_t>((b >> 23) & 0xFFU) - 126);
    }
    static v mantissa(v y) noexcept {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(y);
        return std::bit_cast<float>((b & 0x807FFFFFU) | 0x3F000000U);
    }
    static mask lt(v a, v b) noexcept { return a < b ? 1U : 0U; }
    static v blend(mask m, v a, v b) noexcept { return m ? b : a; }
};

#if defined(__GNUC__)
// ---- scalar float in a flagged object (the width-1 FMA table) -------------
// The scalar definition above, with its fused multiply-add and its nearest
// integer as GNU builtins, which a flagged object's -mfma / AVX-512 codegen
// emits as one vfmadd / vround(scale) instruction each (one rounding, the
// current rounding mode, no exception: the libm fmaf / nearbyintf results),
// and the bit casts as __builtin_bit_cast, so no std:: inline template is
// instantiated under the flagged object's codegen. The other members are the
// inherited scalar ones (this whole file sits in the including TU's anonymous
// namespace, so the base specialisation has internal linkage there).
template <typename IsaTag>
struct PhiOps<::ldpc::sector_simd::ScalarLanesFma<float, IsaTag>>
    : PhiOps<::ldpc::sector_simd::ScalarLanes<float>> {
    using v = float;
    static v fma(v a, v b, v c) noexcept { return __builtin_fmaf(a, b, c); }
    static v nearest(v a) noexcept { return __builtin_nearbyintf(a); }
    static v pow2(v n) noexcept {
        const std::int32_t i = static_cast<std::int32_t>(n);
        return __builtin_bit_cast(float, static_cast<std::uint32_t>(i + 127) << 23);
    }
    static v exponent(v y) noexcept {
        const std::uint32_t b = __builtin_bit_cast(std::uint32_t, y);
        return static_cast<float>(static_cast<std::int32_t>((b >> 23) & 0xFFU) - 126);
    }
    static v mantissa(v y) noexcept {
        const std::uint32_t b = __builtin_bit_cast(std::uint32_t, y);
        return __builtin_bit_cast(float, (b & 0x807FFFFFU) | 0x3F000000U);
    }
};
#endif  // __GNUC__

#if defined(LDPC_SIMD_ISA_NEON)
#include "sector_phi_neon.inc"
#elif defined(LDPC_SIMD_ISA_AVX512)
#include "sector_phi_avx512.inc"
#elif defined(LDPC_SIMD_ISA_AVX2)
#include "sector_phi_avx2.inc"
#endif

// The algorithm, over any PhiOps.
template <typename V>
using PhiLanes = ::ldpc::sector_detail::Phi<PhiOps<V>>;
