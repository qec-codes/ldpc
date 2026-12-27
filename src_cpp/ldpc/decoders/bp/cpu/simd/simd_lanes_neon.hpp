// simd_lanes_neon.hpp
//
// V128<T>, the NEON lane type of simd_lanes.hpp, with the same members as
// V256<T> in simd_lanes_avx2.hpp, so that the shared kernels compile against
// either. A register holds 128 bits: four float or int32 lanes, two double,
// eight int16 or sixteen int8. Only the NEON units may include it. Every
// AArch64 CPU has NEON, so no flag and no check of the CPU is needed.
//
// NEON has no mask registers: a comparison gives a whole vector. `mask` is
// still an integer with one bit a lane, the form in which the engine stores two
// masks an edge. The kernels therefore keep each comparison as a vector
// (kVectorPredicates) and make bits only of what they store.
//
// Every operation must give the result of its x86 counterpart on each input
// that a kernel can produce. Where the instructions differ on other inputs, the
// reason that those never arrive is above the type or beside the operation.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_NEON_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_NEON_HPP

#if defined(LDPC_BP_SIMD_NEON)

#include <arm_neon.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace ldpc {
namespace bpsimd {

// Why each operation agrees with x86 on every input that a kernel can produce:
//
// - Predicate to bits: shift the top bit of each lane down to bit 0, shift it
//   left by the lane's number and add the lanes. NEON has no movemask.
// - vmin and vmax on float and double are FMIN and FMAX. They differ from minps
//   only on a tie of zeros with different signs and on NaN. Neither arrives:
//   the operands are magnitudes from V::abs, minima that start from a positive
//   value, or max(m - offset, 0) with m >= +0 and offset >= 0. A NaN could come
//   only from an overflow, and then the engine runs the shot again in scalar
//   code (run_native_detecting_exceptional).
// - abs on float and double clears the sign bit, as the x86 AND does.
// - The int32 scale takes the same steps as x86: 64-bit products, add 2^14,
//   shift right by 15, keep the low 32 bits.
// - The int16 and int8 scale is vqrdmulh, (a * q + 2^14) >> 15 like pmulhrsw.
//   They differ only on (-32768) x (-32768), which cannot occur, because the
//   multiplier norm_q15 is in [1, 32767] and 0 returns early.
// - Saturating sums, the widened adddelta forms and their narrowing (vqmovn) do
//   what packs_epi32 and packs_epi16 do.
// - negate_where on integers is a wrapping negation, so INT_MIN stays INT_MIN.
template <typename T>
struct V128;

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------
namespace neon_detail {

// Lane-index shift vectors: `vshlq` by these places lane i's bit 0 at bit i,
// so a horizontal add of the result is the bitmask.
inline int32x4_t lane_shifts4() {
    alignas(16) static const int32_t k[4] = {0, 1, 2, 3};
    return vld1q_s32(k);
}
inline int64x2_t lane_shifts2() {
    alignas(16) static const int64_t k[2] = {0, 1};
    return vld1q_s64(k);
}
inline int16x8_t lane_shifts8() {
    alignas(16) static const int16_t k[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    return vld1q_s16(k);
}
inline int8x16_t lane_shifts16() {
    alignas(16) static const int8_t k[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                             0, 1, 2, 3, 4, 5, 6, 7};
    return vld1q_s8(k);
}

// Lane-bit selectors for the expand direction.
inline uint32x4_t lane_bits4() {
    alignas(16) static const uint32_t k[4] = {1U, 2U, 4U, 8U};
    return vld1q_u32(k);
}
inline uint64x2_t lane_bits2() {
    alignas(16) static const uint64_t k[2] = {1ULL, 2ULL};
    return vld1q_u64(k);
}
inline uint16x8_t lane_bits8() {
    alignas(16) static const uint16_t k[8] = {1U, 2U, 4U, 8U,
                                              16U, 32U, 64U, 128U};
    return vld1q_u16(k);
}
inline uint8x16_t lane_bits16() {
    alignas(16) static const uint8_t k[16] = {1U, 2U, 4U, 8U, 16U, 32U, 64U,
                                              128U, 1U, 2U, 4U, 8U, 16U,
                                              32U, 64U, 128U};
    return vld1q_u8(k);
}
// Byte j of a 16-bit word broadcast to lanes 8j..8j+7 (the int8 expand).
inline uint8x16_t byte_spread_index() {
    alignas(16) static const uint8_t k[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                                              1, 1, 1, 1, 1, 1, 1, 1};
    return vld1q_u8(k);
}

// Top bit of every lane, as a bitmask: bit i of the result is the sign bit of
// lane i. Serves both a compare result (all-ones/all-zeros lanes) and a raw
// float sign-bit read, exactly as movemask does on x86.
inline uint8_t movemask4(uint32x4_t c) {
    return static_cast<uint8_t>(
        vaddvq_u32(vshlq_u32(vshrq_n_u32(c, 31), lane_shifts4())));
}
inline uint8_t movemask2(uint64x2_t c) {
    return static_cast<uint8_t>(
        vaddvq_u64(vshlq_u64(vshrq_n_u64(c, 63), lane_shifts2())));
}
inline uint8_t movemask8(uint16x8_t c) {
    return static_cast<uint8_t>(
        vaddvq_u16(vshlq_u16(vshrq_n_u16(c, 15), lane_shifts8())));
}
inline uint16_t movemask16(uint8x16_t c) {
    const uint8x16_t placed = vshlq_u8(vshrq_n_u8(c, 7), lane_shifts16());
    const unsigned lo = vaddv_u8(vget_low_u8(placed));
    const unsigned hi = vaddv_u8(vget_high_u8(placed));
    return static_cast<uint16_t>(lo | (hi << 8));
}

// Bits -> all-ones/all-zeros lanes.
inline uint32x4_t expand4(uint8_t m) {
    const uint32x4_t sel = lane_bits4();
    return vceqq_u32(vandq_u32(vdupq_n_u32(m), sel), sel);
}
inline uint64x2_t expand2(uint8_t m) {
    const uint64x2_t sel = lane_bits2();
    return vceqq_u64(vandq_u64(vdupq_n_u64(m), sel), sel);
}
inline uint16x8_t expand8(uint8_t m) {
    const uint16x8_t sel = lane_bits8();
    return vceqq_u16(vandq_u16(vdupq_n_u16(m), sel), sel);
}
inline uint8x16_t expand16(uint16_t m) {
    const uint8x16_t spread = vqtbl1q_u8(
        vreinterpretq_u8_u16(vdupq_n_u16(m)), byte_spread_index());
    const uint8x16_t sel = lane_bits16();
    return vceqq_u8(vandq_u8(spread, sel), sel);
}

// Compare result (lanes all ones or all zeros) -> bits.
inline uint8_t pred_bits4(uint32x4_t c) {
    return static_cast<uint8_t>(vaddvq_u32(vandq_u32(c, lane_bits4())));
}

}  // namespace neon_detail

// ---------------------------------------------------------------------------
// float: 4 lanes
// ---------------------------------------------------------------------------
template <>
struct V128<float> {
    using v = float32x4_t;
    using mask = uint8_t;
    static constexpr int W = 4;
    static constexpr mask kAll = static_cast<mask>(0x0Fu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, v x) { vst1q_f32(p, x); }
    static v bcast(float x) { return vdupq_n_f32(x); }
    static v zero() { return vdupq_n_f32(0.0F); }
    static v sub(v a, v b, float) { return vsubq_f32(a, b); }
    static v adddelta(v a, v g, v o, float) {
        return vaddq_f32(a, vsubq_f32(g, o));
    }
    static v abs(v a) { return vabsq_f32(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        return vbslq_f32(vdupq_n_u32(0x80000000u),
                         vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))), mag);
    }
    // FMIN / FMAX: exact on every reachable input (see above V128).
    static v vmin(v a, v b) { return vminq_f32(a, b); }
    static v vmax(v a, v b) { return vmaxq_f32(a, b); }
    static mask eq(v a, v b) { return neon_detail::pred_bits4(vceqq_f32(a, b)); }
    static mask nonpos(v a) {
        return neon_detail::pred_bits4(vcleq_f32(a, zero()));
    }
    static mask le(v a, v b) { return neon_detail::pred_bits4(vcleq_f32(a, b)); }
    static mask lt(v a, v b) { return neon_detail::pred_bits4(vcltq_f32(a, b)); }
    static mask gt(v a, v b) { return neon_detail::pred_bits4(vcgtq_f32(a, b)); }
    static v add(v a, v b) { return vaddq_f32(a, b); }
    static v addsat(v a, v b, float) { return vaddq_f32(a, b); }
    // blend(m, a, b) is `m ? b : a`; vbsl selects its second argument where
    // the mask is set.
    static v blend(mask m, v a, v b) {
        return vbslq_f32(neon_detail::expand4(m), b, a);
    }
    static void blendstore(float* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t, double f) {
        return vmulq_n_f32(a, static_cast<float>(f));
    }
    static v mul(v a, v b) { return vmulq_f32(a, b); }
    static v negate_where(mask m, v a) {
        const uint32x4_t sgn = vdupq_n_u32(0x80000000u);
        return vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(a),
            vandq_u32(neon_detail::expand4(m), sgn)));
    }
    // The record's two bits an edge. A stream of this width keeps messages in its place (row_message_limit).
    struct bitpair {
        mask sel;
        mask sgn;
    };
    // Predicate-vector forms: the native compare kept as a lane vector, for
    // consumers that only ever blend on it (the rationale is V256<float>'s:
    // no bitmask round trip). Exact for the same reason: a compare result
    // is canonical all-ones/all-zeros per lane, and vbsl with such a mask is
    // the per-lane select.
    using pred = uint32x4_t;
    static pred le_p(v a, v b) { return vcleq_f32(a, b); }
    static pred lt_p(v a, v b) { return vcltq_f32(a, b); }
    // Ordered, so not the complement of le_p on NaN (see V256<float>::gt_p).
    static pred gt_p(v a, v b) { return vcgtq_f32(a, b); }
    static v blend_p(pred p, v a, v b) { return vbslq_f32(p, b, a); }
    static v negate_where_p(pred p, v a) {
        const uint32x4_t sgn = vdupq_n_u32(0x80000000u);
        return vreinterpretq_f32_u32(
            veorq_u32(vreinterpretq_u32_f32(a), vandq_u32(p, sgn)));
    }
    // Comparisons kept as vectors (simd_lanes.hpp): the kernels fold parity
    // with an xor of all-ones lanes and form the stored (sel, sgn) bits at
    // the store with one horizontal add (sel bit i at bit i and sgn bit i
    // at bit 8 + i of the same 16-bit word, exactly the bitpair layout).
    static constexpr bool kVectorPredicates = true;
    static pred nonpos_p(v a) { return vcleq_f32(a, zero()); }
    static pred eq_p(v a, v b) { return vceqq_f32(a, b); }
    static pred bits_to_pred(mask m) { return neon_detail::expand4(m); }
    static mask pred_bits(pred p) { return neon_detail::movemask4(p); }
    // Four predicates to four bytes, lane i of each at bit i.
    static uint32_t pred_bits_of_four(pred a, pred b, pred c, pred d) {
        const uint16x8_t ab = vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
        const uint16x8_t cd = vuzp1q_u16(vreinterpretq_u16_u32(c), vreinterpretq_u16_u32(d));
        const uint8x16_t bytes = vuzp1q_u8(vreinterpretq_u8_u16(ab), vreinterpretq_u8_u16(cd));
        const uint8x16_t bits = vandq_u8(bytes, vreinterpretq_u8_u32(vdupq_n_u32(0x08040201u)));
        const uint8x16_t pairs = vpaddq_u8(bits, bits);
        return vgetq_lane_u32(vreinterpretq_u32_u8(vpaddq_u8(pairs, pairs)), 0);
    }
    static pred pred_xor(pred a, pred b) { return veorq_u32(a, b); }
    static pred pred_or(pred a, pred b) { return vorrq_u32(a, b); }
    // `mag` with the sign bit of `sgn`; the sign bit of `mag` is clear.
    static v with_sign_p(pred sgn, v mag) {
        return vbslq_f32(vdupq_n_u32(0x80000000u), vreinterpretq_f32_u32(sgn), mag);
    }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return vsubq_f32(a, b); }
    static v distance(v a, v b) { return vabdq_f32(a, b); }
    static v sum(v a, v b) { return vaddq_f32(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static v pick_p(pred p, v lo, v hi) { return vbslq_f32(p, hi, lo); }
    static v zero_where_p(pred p, v x) { return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x), p)); }
};

// ---------------------------------------------------------------------------
// double: 2 lanes
// ---------------------------------------------------------------------------
template <>
struct V128<double> {
    using v = float64x2_t;
    using mask = uint8_t;
    static constexpr int W = 2;
    static constexpr mask kAll = static_cast<mask>(0x03u);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, v x) { vst1q_f64(p, x); }
    static v bcast(double x) { return vdupq_n_f64(x); }
    static v zero() { return vdupq_n_f64(0.0); }
    static v sub(v a, v b, double) { return vsubq_f64(a, b); }
    static v adddelta(v a, v g, v o, double) {
        return vaddq_f64(a, vsubq_f64(g, o));
    }
    static v abs(v a) { return vabsq_f64(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        return vbslq_f64(vdupq_n_u64(0x8000000000000000ull),
                         vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b))), mag);
    }
    static v vmin(v a, v b) { return vminq_f64(a, b); }
    static v vmax(v a, v b) { return vmaxq_f64(a, b); }
    static mask eq(v a, v b) { return neon_detail::movemask2(vceqq_f64(a, b)); }
    static mask nonpos(v a) {
        return neon_detail::movemask2(vcleq_f64(a, zero()));
    }
    static mask le(v a, v b) { return neon_detail::movemask2(vcleq_f64(a, b)); }
    static mask lt(v a, v b) { return neon_detail::movemask2(vcltq_f64(a, b)); }
    static mask gt(v a, v b) { return neon_detail::movemask2(vcgtq_f64(a, b)); }
    static v add(v a, v b) { return vaddq_f64(a, b); }
    static v addsat(v a, v b, double) { return vaddq_f64(a, b); }
    static v blend(mask m, v a, v b) {
        return vbslq_f64(neon_detail::expand2(m), b, a);
    }
    static void blendstore(double* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t, double f) { return vmulq_n_f64(a, f); }
    static v mul(v a, v b) { return vmulq_f64(a, b); }
    static v negate_where(mask m, v a) {
        const uint64x2_t sgn = vdupq_n_u64(0x8000000000000000ULL);
        return vreinterpretq_f64_u64(veorq_u64(
            vreinterpretq_u64_f64(a),
            vandq_u64(neon_detail::expand2(m), sgn)));
    }
    struct bitpair {
        mask sel;
        mask sgn;
    };
    using pred = uint64x2_t;
    static pred le_p(v a, v b) { return vcleq_f64(a, b); }
    static pred lt_p(v a, v b) { return vcltq_f64(a, b); }
    static pred gt_p(v a, v b) { return vcgtq_f64(a, b); }
    static v blend_p(pred p, v a, v b) { return vbslq_f64(p, b, a); }
    static v negate_where_p(pred p, v a) {
        const uint64x2_t sgn = vdupq_n_u64(0x8000000000000000ULL);
        return vreinterpretq_f64_u64(
            veorq_u64(vreinterpretq_u64_f64(a), vandq_u64(p, sgn)));
    }
    static constexpr bool kVectorPredicates = true;
    static pred nonpos_p(v a) { return vcleq_f64(a, zero()); }
    static pred eq_p(v a, v b) { return vceqq_f64(a, b); }
    static pred bits_to_pred(mask m) { return neon_detail::expand2(m); }
    static mask pred_bits(pred p) { return neon_detail::movemask2(p); }
    static pred pred_xor(pred a, pred b) { return veorq_u64(a, b); }
    static pred pred_or(pred a, pred b) { return vorrq_u64(a, b); }
    // `mag` with the sign bit of `sgn`; the sign bit of `mag` is clear.
    static v with_sign_p(pred sgn, v mag) {
        return vbslq_f64(vdupq_n_u64(0x8000000000000000ull), vreinterpretq_f64_u64(sgn), mag);
    }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return vsubq_f64(a, b); }
    static v distance(v a, v b) { return vabdq_f64(a, b); }
    static v sum(v a, v b) { return vaddq_f64(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static v pick_p(pred p, v lo, v hi) { return vbslq_f64(p, hi, lo); }
    static v zero_where_p(pred p, v x) { return vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(x), p)); }
};

// ---------------------------------------------------------------------------
// int32: 4 lanes
// ---------------------------------------------------------------------------
template <>
struct V128<int32_t> {
    using v = int32x4_t;
    using mask = uint8_t;
    static constexpr int W = 4;
    static constexpr mask kAll = static_cast<mask>(0x0Fu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int32_t* p) { return vld1q_s32(p); }
    static void store(int32_t* p, v x) { vst1q_s32(p, x); }
    static v bcast(int32_t x) { return vdupq_n_s32(x); }
    static v zero() { return vdupq_n_s32(0); }
    static v clampr(v a, int32_t hi) {
        return vmaxq_s32(vminq_s32(a, bcast(hi)), bcast(-hi));
    }
    static v sub(v a, v b, int32_t hi) { return clampr(vsubq_s32(a, b), hi); }
    static v adddelta(v a, v g, v o, int32_t hi) {
        return clampr(vaddq_s32(a, vsubq_s32(g, o)), hi);
    }
    static v abs(v a) { return vabsq_s32(a); }
    static v vmin(v a, v b) { return vminq_s32(a, b); }
    static v vmax(v a, v b) { return vmaxq_s32(a, b); }
    static mask eq(v a, v b) { return neon_detail::movemask4(vceqq_s32(a, b)); }
    static mask nonpos(v a) {
        return neon_detail::movemask4(vcleq_s32(a, zero()));
    }
    static v blend(mask m, v a, v b) {
        return vbslq_s32(neon_detail::expand4(m), b, a);
    }
    static mask gt(v a, v b) { return neon_detail::movemask4(vcgtq_s32(a, b)); }
    static mask lt(v a, v b) { return neon_detail::movemask4(vcltq_s32(a, b)); }
    static mask le(v a, v b) { return neon_detail::movemask4(vcleq_s32(a, b)); }
    // Plain wrapping add, no magnitude clamp: see the AVX-512 twin.
    static v add(v a, v b) { return vaddq_s32(a, b); }
    static v addsat(v a, v b, int32_t hi) { return clampr(vaddq_s32(a, b), hi); }
    static void blendstore(int32_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t q15, double) {
        // (a * q15 + 2^14) >> 15 in 64-bit lanes, truncated to 32 bits: the
        // x86 even/odd-half arithmetic, lane for lane.
        const int64x2_t rnd = vdupq_n_s64(int64_t{1} << 14);
        int64x2_t lo = vmull_s32(vget_low_s32(a), vdup_n_s32(q15));
        int64x2_t hi = vmull_high_s32(a, vdupq_n_s32(q15));
        lo = vshrq_n_s64(vaddq_s64(lo, rnd), 15);
        hi = vshrq_n_s64(vaddq_s64(hi, rnd), 15);
        return vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
    }
    static v negate_where(mask m, v a) {
        return vbslq_s32(neon_detail::expand4(m), vnegq_s32(a), a);
    }
    // Predicate-vector forms. NEON has a native signed `le`, so le_p costs
    // one compare here.
    using pred = uint32x4_t;
    static pred le_p(v a, v b) { return vcleq_s32(a, b); }
    static pred lt_p(v a, v b) { return vcltq_s32(a, b); }
    static pred gt_p(v a, v b) { return vcgtq_s32(a, b); }
    static v blend_p(pred p, v a, v b) { return vbslq_s32(p, b, a); }
    static v negate_where_p(pred p, v a) {
        return vbslq_s32(p, vnegq_s32(a), a);
    }
    static constexpr bool kVectorPredicates = true;
    static pred nonpos_p(v a) { return vcleq_s32(a, zero()); }
    static pred eq_p(v a, v b) { return vceqq_s32(a, b); }
    static pred bits_to_pred(mask m) { return neon_detail::expand4(m); }
    static mask pred_bits(pred p) { return neon_detail::movemask4(p); }
    static pred pred_xor(pred a, pred b) { return veorq_u32(a, b); }
    static pred pred_or(pred a, pred b) { return vorrq_u32(a, b); }
};

// ---------------------------------------------------------------------------
// int16: 8 lanes
// ---------------------------------------------------------------------------
template <>
struct V128<int16_t> {
    using v = int16x8_t;
    using mask = uint8_t;
    static constexpr int W = 8;
    static constexpr mask kAll = static_cast<mask>(0xFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int16_t* p) { return vld1q_s16(p); }
    static void store(int16_t* p, v x) { vst1q_s16(p, x); }
    static v bcast(int16_t x) { return vdupq_n_s16(x); }
    static v zero() { return vdupq_n_s16(0); }
    static v clampr(v a, int16_t hi) {
        return vmaxq_s16(vminq_s16(a, bcast(hi)),
                         bcast(static_cast<int16_t>(-hi)));
    }
    static v sub(v a, v b, int16_t hi) { return clampr(vqsubq_s16(a, b), hi); }
    static v abs(v a) { return vabsq_s16(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const v flip = vshrq_n_s16(veorq_s16(a, b), 15);
        return vsubq_s16(veorq_s16(mag, flip), flip);
    }
    static v vmin(v a, v b) { return vminq_s16(a, b); }
    static v vmax(v a, v b) { return vmaxq_s16(a, b); }
    static mask eq(v a, v b) { return neon_detail::movemask8(vceqq_s16(a, b)); }
    static mask nonpos(v a) {
        return neon_detail::movemask8(vcleq_s16(a, zero()));
    }
    static v blend(mask m, v a, v b) {
        return vbslq_s16(neon_detail::expand8(m), b, a);
    }
    static mask gt(v a, v b) { return neon_detail::movemask8(vcgtq_s16(a, b)); }
    static mask lt(v a, v b) { return neon_detail::movemask8(vcltq_s16(a, b)); }
    static mask le(v a, v b) { return neon_detail::movemask8(vcleq_s16(a, b)); }
    static v addsat(v a, v b, int16_t hi) { return clampr(vqaddq_s16(a, b), hi); }
    static void blendstore(int16_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t q15, double) {
        // q15 == 0 is the identity sentinel (EngineArgs::norm_q15), exactly
        // as in the x86 vocabularies. vqrdmulh is pmulhrsw's rounding on
        // every reachable input (see above V128).
        if (q15 == 0) return a;
        return vqrdmulhq_s16(a, bcast(static_cast<int16_t>(q15)));
    }
    static v negate_where(mask m, v a) {
        return vbslq_s16(neon_detail::expand8(m), vnegq_s16(a), a);
    }
    struct bitpair {
        mask sel;
        mask sgn;
    };
    using pred = uint16x8_t;
    static pred le_p(v a, v b) { return vcleq_s16(a, b); }
    static pred lt_p(v a, v b) { return vcltq_s16(a, b); }
    static pred gt_p(v a, v b) { return vcgtq_s16(a, b); }
    static v blend_p(pred p, v a, v b) { return vbslq_s16(p, b, a); }
    static v negate_where_p(pred p, v a) {
        return vbslq_s16(p, vnegq_s16(a), a);
    }
    static pred nonpos_p(v a) { return vcleq_s16(a, zero()); }
    static pred eq_p(v a, v b) { return vceqq_s16(a, b); }
    static pred bits_to_pred(mask m) { return neon_detail::expand8(m); }
    static mask pred_bits(pred p) { return neon_detail::movemask8(p); }
    static pred pred_xor(pred a, pred b) { return veorq_u16(a, b); }
    static pred pred_or(pred a, pred b) { return vorrq_u16(a, b); }
    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return vqsubq_s16(a, b); }
    static v sum(v a, v b) { return vqaddq_s16(a, b); }
    static v wrapping_sub(v a, v b) {
        return vreinterpretq_s16_u16(vsubq_u16(vreinterpretq_u16_s16(a), vreinterpretq_u16_s16(b)));
    }
    static v least_magnitude(v a, v b) {
        return vreinterpretq_s16_u16(vminq_u16(vreinterpretq_u16_s16(a), vreinterpretq_u16_s16(b)));
    }
    static v greatest_magnitude(v a, v b) {
        return vreinterpretq_s16_u16(vmaxq_u16(vreinterpretq_u16_s16(a), vreinterpretq_u16_s16(b)));
    }
    static v pick_p(pred p, v lo, v hi) { return vbslq_s16(p, hi, lo); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return vreinterpretq_s16_u16(vbicq_u16(vreinterpretq_u16_s16(x), p)); }
};

// ---------------------------------------------------------------------------
// int8: 16 lanes
// ---------------------------------------------------------------------------
template <>
struct V128<int8_t> {
    using v = int8x16_t;
    using mask = uint16_t;
    static constexpr int W = 16;
    static constexpr mask kAll = static_cast<mask>(0xFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int8_t* p) { return vld1q_s8(p); }
    static void store(int8_t* p, v x) { vst1q_s8(p, x); }
    static v bcast(int8_t x) { return vdupq_n_s8(x); }
    static v zero() { return vdupq_n_s8(0); }
    static v clampr(v a, int8_t hi) {
        return vmaxq_s8(vminq_s8(a, bcast(hi)), bcast(static_cast<int8_t>(-hi)));
    }
    static v sub(v a, v b, int8_t hi) { return clampr(vqsubq_s8(a, b), hi); }
    static v abs(v a) { return vabsq_s8(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const v flip = vshrq_n_s8(veorq_s8(a, b), 7);
        return vsubq_s8(veorq_s8(mag, flip), flip);
    }
    static v vmin(v a, v b) { return vminq_s8(a, b); }
    static v vmax(v a, v b) { return vmaxq_s8(a, b); }
    static mask eq(v a, v b) { return neon_detail::movemask16(vceqq_s8(a, b)); }
    static mask nonpos(v a) {
        return neon_detail::movemask16(vcleq_s8(a, zero()));
    }
    static v blend(mask m, v a, v b) {
        return vbslq_s8(neon_detail::expand16(m), b, a);
    }
    static mask gt(v a, v b) { return neon_detail::movemask16(vcgtq_s8(a, b)); }
    static mask lt(v a, v b) { return neon_detail::movemask16(vcltq_s8(a, b)); }
    static mask le(v a, v b) { return neon_detail::movemask16(vcleq_s8(a, b)); }
    static v addsat(v a, v b, int8_t hi) { return clampr(vqaddq_s8(a, b), hi); }
    static void blendstore(int8_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t q15, double) {
        // q15 == 0 is the identity sentinel (see the int16 form). Widen to
        // int16 halves, rounding Q0.15 multiply, saturating repack.
        if (q15 == 0) return a;
        const int16x8_t mq = vdupq_n_s16(static_cast<int16_t>(q15));
        const int16x8_t ra = vqrdmulhq_s16(vmovl_s8(vget_low_s8(a)), mq);
        const int16x8_t rb = vqrdmulhq_s16(vmovl_high_s8(a), mq);
        return repack(ra, rb);
    }
    static v negate_where(mask m, v a) {
        return vbslq_s8(neon_detail::expand16(m), vnegq_s8(a), a);
    }
    struct bitpair {
        mask sel;
        mask sgn;
    };
    using pred = uint8x16_t;
    static pred le_p(v a, v b) { return vcleq_s8(a, b); }
    static pred lt_p(v a, v b) { return vcltq_s8(a, b); }
    static pred gt_p(v a, v b) { return vcgtq_s8(a, b); }
    static v blend_p(pred p, v a, v b) { return vbslq_s8(p, b, a); }
    static v negate_where_p(pred p, v a) {
        return vbslq_s8(p, vnegq_s8(a), a);
    }
    static pred nonpos_p(v a) { return vcleq_s8(a, zero()); }
    static pred eq_p(v a, v b) { return vceqq_s8(a, b); }
    static pred bits_to_pred(mask m) { return neon_detail::expand16(m); }
    static mask pred_bits(pred p) { return neon_detail::movemask16(p); }
    static pred pred_xor(pred a, pred b) { return veorq_u8(a, b); }
    static pred pred_or(pred a, pred b) { return vorrq_u8(a, b); }

    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return vqsubq_s8(a, b); }
    static v sum(v a, v b) { return vqaddq_s8(a, b); }
    static v wrapping_sub(v a, v b) {
        return vreinterpretq_s8_u8(vsubq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)));
    }
    static v least_magnitude(v a, v b) {
        return vreinterpretq_s8_u8(vminq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)));
    }
    static v greatest_magnitude(v a, v b) {
        return vreinterpretq_s8_u8(vmaxq_u8(vreinterpretq_u8_s8(a), vreinterpretq_u8_s8(b)));
    }
    static v pick_p(pred p, v lo, v hi) { return vbslq_s8(p, hi, lo); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return vreinterpretq_s8_u8(vbicq_u8(vreinterpretq_u8_s8(x), p)); }
 private:
    // Saturating repack of two int16 vectors (low half, high half) into one
    // int8 vector in lane order: what packs_epi16 plus the lane-restoring
    // permute do on x86, without the permute (vqmovn keeps lane order).
    static v repack(int16x8_t lo, int16x8_t hi) {
        return vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi));
    }
};

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_BP_SIMD_NEON
#endif  // LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_NEON_HPP
