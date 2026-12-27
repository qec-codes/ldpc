// simd/sector_quantized_lanes_neon.hpp
//
// The NEON loads, stores, conversions and table reads of the sector decoder's integer lanes. sector_quantized_lanes.hpp
// includes this file and holds the scalar definition that each member must match.

#ifndef LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_NEON_HPP
#define LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_NEON_HPP
#include "../shared/sector_group_lanes.hpp"
#include "sector_quantized_lanes.hpp"

namespace ldpc::sector_simd {
#if defined(LDPC_SIMD_ISA_NEON)
namespace quantized_detail {
// Internal linkage: every ISA header names these helpers with the same
// parameters (only the vector return type differs, and a return type is not
// mangled), so external inline copies would be one COMDAT group across the
// ISA objects and an out-of-line call could reach another ISA's body.
namespace {
// NEON fmax propagates a NaN, so the NaN lanes are replaced by -cap first; a
// nonzero x that rounds to 0 takes +-1 by its sign
inline int32x4_t quantize_ps(const float* p, float scale, std::int32_t cap) {
    const float32x4_t c = vdupq_n_f32(static_cast<float>(cap));
    const float32x4_t nc = vdupq_n_f32(-static_cast<float>(cap));
    float32x4_t y = vmulq_f32(vld1q_f32(p), vdupq_n_f32(scale));
    y = vbslq_f32(vceqq_f32(y, y), y, nc);
    y = vminq_f32(vmaxq_f32(y, nc), c);
    const int32x4_t code = vcvtnq_s32_f32(y);
    const int32x4_t sign = vorrq_s32(vshrq_n_s32(vreinterpretq_s32_f32(y), 31), vdupq_n_s32(1));
    const uint32x4_t lost = vandq_u32(vceqq_s32(code, vdupq_n_s32(0)),
                                      vmvnq_u32(vceqq_f32(y, vdupq_n_f32(0.0F))));
    return vbslq_s32(lost, sign, code);
}
inline float32x4_t dequantize_ps(int32x4_t x, float scale) {
    return vmulq_f32(vcvtq_f32_s32(x), vdupq_n_f32(scale));
}
// Every index is a non-negative code magnitude or inverse bucket. Two of them leave the vector at a time.
inline uint32x4_t table_words(const std::uint32_t* p, int32x4_t index) {
    const uint64x2_t pairs = vreinterpretq_u64_s32(index);
    const std::uint64_t a = vgetq_lane_u64(pairs, 0), b = vgetq_lane_u64(pairs, 1);
    uint32x4_t words = vld1q_dup_u32(p + static_cast<std::uint32_t>(a));
    words = vld1q_lane_u32(p + (a >> 32), words, 1);
    words = vld1q_lane_u32(p + static_cast<std::uint32_t>(b), words, 2);
    return vld1q_lane_u32(p + (b >> 32), words, 3);
}
}  // namespace
}  // namespace quantized_detail

template <typename FloatLanes>
struct NarrowIo<std::int16_t, bpsimd::V128<std::int32_t>, FloatLanes> {
    using v = int32x4_t;
    static v load(const std::int16_t* p) { return vmovl_s16(vld1_s16(p)); }
    static void store(std::int16_t* p, v x) { vst1_s16(p, vqmovn_s32(x)); }
    static v quantize(const float* p, const sector_detail::Quantization<std::int16_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static float32x4_t dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }
};

template <typename FloatLanes>
struct NarrowIo<std::int8_t, bpsimd::V128<std::int32_t>, FloatLanes> {
    using v = int32x4_t;
    // exactly four bytes are read and written (a d-register access would
    // touch eight)
    static v load(const std::int8_t* p) {
        std::int32_t word;
        std::memcpy(&word, p, sizeof(word));
        const int8x8_t bytes = vreinterpret_s8_s32(vdup_n_s32(word));
        return vmovl_s16(vget_low_s16(vmovl_s8(bytes)));
    }
    static void store(std::int8_t* p, v x) {
        const int16x4_t words = vqmovn_s32(x);
        const int8x8_t bytes = vqmovn_s16(vcombine_s16(words, words));
        const std::int32_t word = vget_lane_s32(vreinterpret_s32_s8(bytes), 0);
        std::memcpy(p, &word, sizeof(word));
    }
    static v quantize(const float* p, const sector_detail::Quantization<std::int8_t>& q) {
        return quantized_detail::quantize_ps(p, static_cast<float>(1U << q.frac_bits), q.storage_cap);
    }
    static float32x4_t dequantize(v x, float scale) { return quantized_detail::dequantize_ps(x, scale); }
};

// The i8 interface's Inv in four lanes: the bucket from the exponent e of s
// (vclz) and the three bits below its leading one (a per-lane shift), s
// itself below 8; the bucket's base and step are read per lane, as one
// step << 8 | base word when the table is packed and from inv_base and
// inv_step otherwise, and the step compared once.
template <>
inline int32x4_t CodeTables<bpsimd::V128<std::int32_t>>::inv(int32x4_t s, const sector_detail::SectorPhiTable& t, bool packed) {
    const uint32x4_t u = vreinterpretq_u32_s32(s);
    const int32x4_t e = vsubq_s32(vdupq_n_s32(31), vreinterpretq_s32_u32(vclzq_u32(u)));
    const int32x4_t top = vandq_s32(vreinterpretq_s32_u32(vshlq_u32(u, vsubq_s32(vdupq_n_s32(3), e))), vdupq_n_s32(7));
    const int32x4_t b = vbslq_s32(vcltq_s32(s, vdupq_n_s32(8)), s, vaddq_s32(vshlq_n_s32(vsubq_s32(e, vdupq_n_s32(2)), 3), top));
    alignas(16) std::int32_t at[4], base[4], step[4];
    vst1q_s32(at, b);
    for (std::size_t i = 0; i < 4; ++i) {
        const auto k = static_cast<std::size_t>(at[i]);
        base[i] = packed ? static_cast<std::int32_t>(t.inv_packed[k] & 0xFFU) : t.inv_base[k];
        step[i] = packed ? static_cast<std::int32_t>(t.inv_packed[k] >> 8) : t.inv_step[k];
    }
    return vsubq_s32(vsubq_s32(vld1q_s32(base), vdupq_n_s32(1)), vreinterpretq_s32_u32(vcgtq_s32(vld1q_s32(step), s)));
}

// The i8 interface's Phi in four lanes: each lane's index (k < 128, byte 0
// of its word) looks up the low and the high byte planes of phi (vqtbl4 on
// the first 64 entries, vqtbx4 on the next 64), and the two bytes are joined.
template <>
inline int32x4_t CodeTables<bpsimd::V128<std::int32_t>>::phi(int32x4_t k, const sector_detail::SectorPhiTable& t) {
    const uint8x16_t idx = vreinterpretq_u8_s32(k);
    const auto plane = [&](const std::uint8_t* p) {
        const uint8x16x4_t first = vld1q_u8_x4(p), second = vld1q_u8_x4(p + 64);
        return vreinterpretq_u32_u8(vqtbx4q_u8(vqtbl4q_u8(first, idx), second, vsubq_u8(idx, vdupq_n_u8(64))));
    };
    const uint32x4_t low = vandq_u32(plane(t.phi_planes[0]), vdupq_n_u32(0xFFU));
    const uint32x4_t high = vandq_u32(plane(t.phi_planes[1]), vdupq_n_u32(0xFFU));
    return vreinterpretq_s32_u32(vorrq_u32(low, vshlq_n_u32(high, 8)));
}

// Each int16 magnitude indexes the scalar Phi table directly.
template <>
inline int32x4_t CodeTables<bpsimd::V128<std::int32_t>>::phi(int32x4_t k, const sector_detail::SectorPhiTable16& t) {
    return vreinterpretq_s32_u32(quantized_detail::table_words(t.phi.data(), k));
}

// The int16 interface's Inv in four lanes: the bucket from the exponent e of
// s (vclz) and the B bits below its leading one (a per-lane shift), s itself
// below 2^B. The inverse word gives the result after one subtraction
// and a shift by the exponent of the bucket width.
template <>
inline int32x4_t CodeTables<bpsimd::V128<std::int32_t>>::inv(int32x4_t s, const sector_detail::SectorPhiTable16& t, bool) {
    const int B = t.B;
    // A negative NEON shift divides by the bucket width.
    const uint32x4_t u = vreinterpretq_u32_s32(s);
    const int32x4_t zeros = vreinterpretq_s32_u32(vclzq_u32(u));
    const int32x4_t shift = vminq_s32(vsubq_s32(zeros, vdupq_n_s32(31 - B)), vdupq_n_s32(0));
    const int32x4_t b = vsubq_s32(vshlq_s32(s, shift), vshlq_s32(shift, vdupq_n_s32(B)));
    const uint32x4_t word = quantized_detail::table_words(t.inv_word.data(), b);
    return vreinterpretq_s32_u32(vshlq_u32(vsubq_u32(word, u), shift));
}

// The int16 interface's class messages (bucket_code_class_initial). Pinned inline, as the scalar definition says.
template <>
struct NarrowCodeBodies<std::int16_t, bpsimd::V128<std::int32_t>> {
    // One class row of a chunk (bucket_code_class_initial): Inv of the evidence's Phi and the row's exclusion, under
    // one sign bit and one zero bit a lane.
    LDPC_ALWAYS_INLINE
    static void class_messages(const int32x4_t* phi, const std::int32_t* exclusion, unsigned negative, unsigned zero,
                               const sector_detail::SectorPhiTable16& t, std::int32_t* out) {
        const int32x4_t signs = vdupq_n_s32(static_cast<int>(negative)), zeros = vdupq_n_s32(static_cast<int>(zero));
        int32x4_t bit = {1, 2, 4, 8};
        for (int h = 0; h < 4; ++h, bit = vshlq_n_s32(bit, 4)) {
            const int32x4_t sum = vaddq_s32(phi[h], vld1q_s32(exclusion + 4 * h));
            const int32x4_t value = CodeTables<bpsimd::V128<std::int32_t>>::inv(sum, t, false);
            const int32x4_t s = vreinterpretq_s32_u32(vtstq_s32(signs, bit));
            vst1q_s32(out + 4 * h, vbicq_s32(vsubq_s32(veorq_s32(value, s), s),
                                             vreinterpretq_s32_u32(vtstq_s32(zeros, bit))));
        }
    }
};

#endif  // LDPC_SIMD_ISA_NEON
}  // namespace ldpc::sector_simd

#endif  // LDPC_DECODERS_SECTOR_SIMD_SECTOR_QUANTIZED_LANES_NEON_HPP
