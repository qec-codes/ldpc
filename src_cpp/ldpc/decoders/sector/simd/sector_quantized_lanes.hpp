// simd/sector_quantized_lanes.hpp
//
// The vector vocabulary of the sector decoder's integer messages: int16 or int8 in memory, int32 in the registers, one
// lane a shot. SectorBody (sector_kernels.inc) runs its float algorithms over it.
//
// - NarrowIo<Q, WideLanes, FloatLanes>: narrow loads and stores, and the conversions between LLRs and codes.
// - CodeTables: the reads of the Phi and Inv tables (../shared/sector_phi_table.hpp).
// - QuantizedPredicates: the AVX2 form of the predicates.
// - QuantizedLanes: all of these over an int32 vocabulary.
//
// The primary templates here are the scalar definition, and the parity tests hold every vector form to it. Include
// bp/cpu/simd/simd_lanes.hpp first. A new instruction set adds its NarrowIo specialisations, and CodeTables if it has a
// faster lookup, in sector_quantized_lanes_<isa>.hpp; the kernels do not change.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_HPP
#include "../../../core/platform.hpp"
#include "sector_lanes.hpp"
#include "../shared/sector_phi_table.hpp"
#include "../shared/sector_quantization.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_AVX512)
#include <immintrin.h>
#elif defined(LDPC_SIMD_ISA_NEON)
#include <arm_neon.h>
#endif

namespace ldpc::sector_simd {

// The scalar definition of the narrow members.
//
// Why narrowing is exact. Every stored code lies in [-storage_cap, storage_cap] or is the start value of a row in a
// vertical iteration, +-numeric_limits<Q>::max(), so a saturating or truncating conversion agrees with static_cast on
// every value that can reach a store.
//
//     AVX2      vpmovsxwd or vpmovsxbd loads; vextracti128 of the upper half, then 128-bit vpackssdw (and vpacksswb
//               for int8) stores
//     AVX-512   vpmovsxwd or vpmovsxbd loads; vpmovdw or vpmovdb stores
//     NEON      vmovl loads; vqmovn stores
//
// Quantisation reads float; a double source always takes the scalar definition, through the single-shot table. y = x *
// 2^f is exact in float for the admitted fraction bits (0 to 8). The clamp to +-storage_cap comes before the
// conversion, which equals saturating after it, because rounding is monotone and the bounds are integers. A NaN clamps
// to -storage_cap, as in fixed_point_quantize. The conversion rounds in the current mode (nearest-even by default) like
// std::nearbyint; NEON's vcvtnq always rounds to nearest-even, which is the same under the default mode. Dequantisation
// is int32 to float, exact below 2^24, and one multiply by 2^-f.
template <typename Q, typename WideLanes, typename FloatLanes>
struct NarrowIo {
    using v = typename WideLanes::v;
    using fv = typename FloatLanes::v;
    static constexpr int W = WideLanes::W;
    static_assert(FloatLanes::W == W, "the float and int32 lane vocabularies must share a width");
    static v load(const Q* p) {
        alignas(64) std::int32_t values[std::size_t{W}];
        for (int i = 0; i < W; ++i) values[i] = p[i];
        return WideLanes::load(values);
    }
    static void store(Q* p, v value) {
        alignas(64) std::int32_t values[std::size_t{W}];
        WideLanes::store(values, value);
        for (int i = 0; i < W; ++i) p[i] = static_cast<Q>(values[i]);
    }
    static v quantize(const float* p, const sector_detail::Quantization<Q>& q) {
        alignas(64) std::int32_t values[std::size_t{W}];
        for (int i = 0; i < W; ++i) values[i] = q.quantize(static_cast<double>(p[i]));
        return WideLanes::load(values);
    }
    static fv dequantize(v value, float scale) {
        alignas(64) std::int32_t codes[std::size_t{W}];
        alignas(64) float values[std::size_t{W}];
        WideLanes::store(codes, value);
        for (int i = 0; i < W; ++i) values[i] = static_cast<float>(codes[i]) * scale;
        return FloatLanes::load(values);
    }
};

// The scalar definition of the table reads.
//
// Reads Phi by magnitude and Inv by sum. An int16 lookup reads one word a lane (SectorPhiTable16 defines the inverse
// word). NEON and AVX-512 find the bucket's exponent by counting leading zeros, AVX2 from the exponent of a float
// (floor_log2). For int8, AVX2 reads Phi through the scalar template, NEON looks up its low and high byte planes, and
// AVX-512 uses two word permutes; Inv reads the packed base and step where they fit and the separate tables otherwise.
template <typename WideLanes>
struct CodeTables {
    using v = typename WideLanes::v;
    static constexpr int W = WideLanes::W;
    static v phi(v magnitude, const sector_detail::SectorPhiTable& t) {
        alignas(64) std::int32_t values[std::size_t{W}];
        WideLanes::store(values, magnitude);
        for (std::size_t i = 0; i < std::size_t{W}; ++i) values[i] = t.phi[static_cast<std::size_t>(values[i])];
        return WideLanes::load(values);
    }
    static v inv(v sum, const sector_detail::SectorPhiTable& t, bool) {
        alignas(64) std::int32_t values[std::size_t{W}];
        WideLanes::store(values, sum);
        for (std::size_t i = 0; i < std::size_t{W}; ++i) values[i] = t.inv(values[i]);
        return WideLanes::load(values);
    }
    // the same reads of the int16 interface's table
    static v phi(v magnitude, const sector_detail::SectorPhiTable16& t) {
        alignas(64) std::int32_t values[std::size_t{W}];
        WideLanes::store(values, magnitude);
        for (std::size_t i = 0; i < std::size_t{W}; ++i)
            values[i] = static_cast<std::int32_t>(t.phi[static_cast<std::size_t>(values[i])]);
        return WideLanes::load(values);
    }
    static v inv(v sum, const sector_detail::SectorPhiTable16& t, bool) {
        alignas(64) std::int32_t values[std::size_t{W}];
        WideLanes::store(values, sum);
        for (std::size_t i = 0; i < std::size_t{W}; ++i) values[i] = t.inv(values[i]);
        return WideLanes::load(values);
    }
};

// Whole group bodies of the code interface in an ISA's narrow lanes (QuantizedLanes::CodeBodies): empty here,
// so the bodies of sector_kernels.inc run their vocabulary form; an ISA header may specialise it for a code type
// with members those bodies call where they exist, each byte-identical to the vocabulary form. Its larger members
// are pinned inline, so an object emits no shared body of them (decoders/isa_neutral_std.hpp).
template <typename Q, typename WideLanes>
struct NarrowCodeBodies {};

}  // namespace ldpc::sector_simd
#if defined(LDPC_SIMD_ISA_AVX2)
#include "sector_quantized_lanes_avx2.hpp"
#endif
#if defined(LDPC_SIMD_ISA_AVX512)
#include "sector_quantized_lanes_avx512.hpp"
#endif
#if defined(LDPC_SIMD_ISA_NEON)
#include "sector_quantized_lanes_neon.hpp"
#endif
namespace ldpc::sector_simd {

// The int32 vocabulary the integer bodies compile against: WideLanes itself,
// except on AVX2, where it also keeps the iteration and group predicates
// as compare vectors (kVectorPredicates, see sector_lanes.hpp PredicateOps and
// bp/cpu/simd/simd_lanes.hpp): the same compares, selects and parity bits,
// without a movemask and an expand per predicate. The mask members stay
// those of V256<int32_t>, so every other body is unchanged.
template <typename WideLanes>
struct QuantizedPredicates : WideLanes {};

}  // namespace ldpc::sector_simd
#if defined(LDPC_SIMD_ISA_AVX2)
#include "sector_quantized_predicates_avx2.hpp"
#endif
namespace ldpc::sector_simd {

template <typename Q, typename WideLanes, typename FloatLanes>
struct QuantizedLanes : QuantizedPredicates<WideLanes> {
    using B = WideLanes;
    using F = FloatLanes;
    using v = typename B::v;
    using mask = typename B::mask;
    using Io = NarrowIo<Q, WideLanes, FloatLanes>;
    using CodeBodies = NarrowCodeBodies<Q, WideLanes>;
    static v load(const Q* p) { return Io::load(p); }
    static void store(Q* p, v value) { Io::store(p, value); }
    // W float physical LLRs -> codes: Quantization::quantize per lane.
    static v quantize(const float* p, const sector_detail::Quantization<Q>& q) {
        return Io::quantize(p, q);
    }
    // codes -> float lanes, code * scale (scale = 2^-f as a float).
    static typename F::v dequantize(v value, float scale) { return Io::dequantize(value, scale); }
    // the code interface's Phi[|m|] and Inv(s) (the i8 or the int16 table)
    template <typename Table>
    static v phi(v magnitude, const Table& t) { return CodeTables<WideLanes>::phi(magnitude, t); }
    template <typename Table>
    static v inv(v sum, const Table& t, bool packed) { return CodeTables<WideLanes>::inv(sum, t, packed); }
};

// The scalar definition of the int32 lane arithmetic used by the ISA
// vocabularies. Values never exceed 32767, so all ternary sums fit int32.
struct QuantizedScalarWide : ScalarLanes<std::int32_t> {
    static v sub(v a, v b, v cap) { return bp::clamp_value(a - b, -cap, cap); }
    static v adddelta(v a, v g, v o, v cap) { return bp::clamp_value(a + g - o, -cap, cap); }
    static v abs(v a) { return a < 0 ? -a : a; }
    static v scale(v a, std::int32_t q15, double) {
        return ensemble_simd::fp_mulhrs(static_cast<std::int16_t>(a), static_cast<std::int16_t>(q15));
    }
};

// The width-1 integer table of a flagged object: QuantizedScalarWide's
// definition, member for member, under the object's flags and a tag of the
// object's anonymous namespace (internal linkage, for the reason
// ScalarLanesFma gives), with the float source quantised as the vector forms
// quantise it: x * 2^f in float (exact for the validated counts), the clamp
// to +-storage_cap first (a NaN clamps to -storage_cap), the conversion in the
// current rounding mode (NEON: nearest-even, as its vector form), a nonzero x
// that rounds to 0 taking +-1. That is one conversion instead of the scalar
// definition's ldexp and nearbyint calls. Byte-identical to the baseline
// width-1 body (the exactness argument of NarrowIo holds at one lane).
#if defined(__GNUC__) && (defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_NEON))
// Every member is defined here, in the tag's template: an
// inherited member has external linkage and
// would be emitted under the object's flags as a weak copy of the baseline
// one (the COMDAT rule of ScalarLanesFma).
template <typename IsaTag>
struct QuantizedScalarWideW1 {
    using v = std::int32_t;
    using mask = std::uint8_t;
    static constexpr int W = 1;
    static constexpr mask kAll = 1U;
    static v load(const v* p) { return *p; }
    static void store(v* p, v x) { *p = x; }
    static v bcast(v x) { return x; }
    static v zero() { return 0; }
    static v clamp(v x, v cap) { return x < -cap ? -cap : (x > cap ? cap : x); }
    static v sub(v a, v b, v cap) { return clamp(a - b, cap); }
    static v adddelta(v a, v g, v o, v cap) { return clamp(a + g - o, cap); }
    static v add(v a, v b) { return a + b; }
    static v abs(v a) { return a < 0 ? -a : a; }
    static v vmin(v a, v b) { return (a < b) ? a : b; }
    static v vmax(v a, v b) { return (a < b) ? b : a; }
    static mask eq(v a, v b) { return a == b ? 1U : 0U; }
    static mask nonpos(v a) { return a <= 0 ? 1U : 0U; }
    static mask lt(v a, v b) { return a < b ? 1U : 0U; }
    static mask le(v a, v b) { return a <= b ? 1U : 0U; }
    static v blend(mask m, v a, v b) { return m ? b : a; }
    static v negate_where(mask m, v a) { return m ? -a : a; }
    // ensemble_simd::fp_mulhrs, spelled here for the linkage reason above
    static v scale(v a, std::int32_t q15, double) {
        return static_cast<std::int16_t>(
            (static_cast<std::int32_t>(static_cast<std::int16_t>(a)) *
                 static_cast<std::int32_t>(static_cast<std::int16_t>(q15)) + 0x4000) >> 15);
    }
};

template <typename Q, typename IsaTag, typename FloatLanes>
struct NarrowIo<Q, QuantizedScalarWideW1<IsaTag>, FloatLanes> {
    using v = std::int32_t;
    static v load(const Q* p) { return *p; }
    static void store(Q* p, v value) { *p = static_cast<Q>(value); }
    static v quantize(const float* p, const sector_detail::Quantization<Q>& q) {
        const float cap = static_cast<float>(q.storage_cap);
        float y = p[0] * static_cast<float>(1U << q.frac_bits);
        y = y > -cap ? y : -cap;
        y = y < cap ? y : cap;
#if defined(LDPC_SIMD_ISA_NEON)
        const v code = vcvtns_s32_f32(y);
#else
        const v code = _mm_cvtss_si32(_mm_set_ss(y));
#endif
        return code == 0 && y != 0.0f ? (y > 0.0f ? 1 : -1) : code;
    }
    static float dequantize(v value, float scale) { return static_cast<float>(value) * scale; }
};
#endif
} // namespace ldpc::sector_simd
#endif
