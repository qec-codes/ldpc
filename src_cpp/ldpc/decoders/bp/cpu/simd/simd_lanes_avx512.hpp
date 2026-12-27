// simd_lanes_avx512.hpp
//
// V512<T>, the AVX-512 lane type of simd_lanes.hpp: load, store, blend,
// minimum, maximum, magnitude, saturating arithmetic, the rounding Q0.15
// multiply and masks, for each message type. Only the AVX-512 units, compiled
// with the AVX-512 flags, may include it.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX512_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX512_HPP

#if defined(LDPC_BP_SIMD_AVX512)

#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace ldpc {
namespace bpsimd {

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------
namespace avx512_detail {

// One mask load for an edge's interleaved (sel, sgn) pair.
//
// The obvious `p->sel` / `p->sgn` routes the narrow mask widths through a GPR
// (two loads, 3-4 uops). Loading the two planes as one wider mask and
// splitting with kshiftr gives 2 uops and 1 load at every width.
// `_load_mask16/32/64` alone do not achieve this: GCC folds the kmov back
// into the same GPR round trip; the wider load is what does it.
//
// memcpy, not a reinterpret_cast: reading a __mmask32 through a pointer to a
// struct of two __mmask16 is a strict-aliasing violation. The memcpy is free
// (it compiles to the one mask load) and is what the AVX2 float bitpair
// does for the same reason.
//
// Little-endian, sel in the low half: the same layout contract the AVX2
// vocabulary documents, so the two ISAs' bitpair arrays are byte-compatible.
inline void load_pair(const void* p, __mmask8& sel, __mmask8& sgn) {
    __mmask16 w;
    std::memcpy(&w, p, sizeof w);
    sel = static_cast<__mmask8>(w);
    sgn = static_cast<__mmask8>(_kshiftri_mask16(w, 8));
}
inline void load_pair(const void* p, __mmask16& sel, __mmask16& sgn) {
    __mmask32 w;
    std::memcpy(&w, p, sizeof w);
    sel = static_cast<__mmask16>(w);
    sgn = static_cast<__mmask16>(_kshiftri_mask32(w, 16));
}
inline void load_pair(const void* p, __mmask32& sel, __mmask32& sgn) {
    __mmask64 w;
    std::memcpy(&w, p, sizeof w);
    sel = static_cast<__mmask32>(w);
    sgn = static_cast<__mmask32>(_kshiftri_mask64(w, 32));
}

}  // namespace avx512_detail

template <typename T>
struct V512;

template <>
struct V512<float> {
    using v = __m512;
    using mask = __mmask16;
    static constexpr int W = 16;
    // Every lane set. `mask` may be wider than W (AVX2's uint8_t for the
    // 4-lane double vocabulary), so complementing a mask must go through
    // mnot(): after a bare ~ the spare high bits come back set.
    static constexpr mask kAll = static_cast<mask>(0xFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, v x) { _mm512_storeu_ps(p, x); }
    static v bcast(float x) { return _mm512_set1_ps(x); }
    static v zero() { return _mm512_setzero_ps(); }
    static v sub(v a, v b, float) { return _mm512_sub_ps(a, b); }
    static v adddelta(v a, v g, v o, float) {
        return _mm512_add_ps(a, _mm512_sub_ps(g, o));
    }
    static v abs(v a) {
        return _mm512_castsi512_ps(_mm512_and_epi32(
            _mm512_castps_si512(a), _mm512_set1_epi32(0x7fffffff)));
    }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const __m512i product = _mm512_xor_si512(_mm512_castps_si512(a), _mm512_castps_si512(b));
        return _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(mag), product,
                                                             _mm512_set1_epi32(INT32_MIN), 0xF8));
    }
    static v vmin(v a, v b) { return _mm512_min_ps(a, b); }
    static v vmax(v a, v b) { return _mm512_max_ps(a, b); }
    static mask eq(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ); }
    static mask nonpos(v a) { return _mm512_cmp_ps_mask(a, zero(), _CMP_LE_OQ); }
    static mask le(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
    // Ordered strict compares (false whenever either operand is NaN, exactly
    // like C++ `<` / `>`).
    static mask lt(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static mask gt(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static v add(v a, v b) { return _mm512_add_ps(a, b); }
    // Lane-generic accumulate: plain IEEE add for float lanes, the
    // clamped/saturating add for the integer ones.
    static v addsat(v a, v b, float) { return _mm512_add_ps(a, b); }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_ps(m, a, b); }
    // Store x into the lanes selected by m, leaving others untouched
    // (memory-identical to store(p, blend(m, load(p), x))).
    static void blendstore(float* p, mask m, v x) { _mm512_mask_storeu_ps(p, m, x); }
        static v scale(v a, int32_t, double f) { return _mm512_mul_ps(a, _mm512_set1_ps((float)f)); }
    static v mul(v a, v b) { return _mm512_mul_ps(a, b); }
    static v negate_where(mask m, v a) {
        return _mm512_castsi512_ps(_mm512_mask_xor_epi32(
            _mm512_castps_si512(a), m, _mm512_castps_si512(a),
            _mm512_set1_epi32(std::numeric_limits<int32_t>::min())));
    }
    // Interleaved per-edge (sel, sgn) planes: same memory-layout contract
    // as the AVX2 vocabulary (simd_lanes_avx2.hpp): adjacent mask words per
    // edge, sel first, little-endian.
    //
    // The pair is fetched with one wider mask load and a kshiftr rather than
    // two member reads: below 64-bit mask width the member form routes each
    // plane through a GPR, costing 3-4 uops and 2 loads where 2 uops and 1
    // load suffice. See avx512_detail::load_pair.
    // Bit-for-bit the same masks, so the reconstructed message is identical.
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        mask sel;
        mask sgn;
        avx512_detail::load_pair(p, sel, sgn);
        return negate_where(sgn, blend(sel, pc2, pc1));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector forms (see simd_lanes_avx2.hpp for why they exist).
    // On AVX-512 the native predicate is the mask register, so `pred` is
    // `mask` and every _p form aliases its mask twin.
    using pred = mask;
    static pred le_p(v a, v b) { return le(a, b); }
    static pred lt_p(v a, v b) { return lt(a, b); }
    // On AVX-512 every compare is one instruction into a mask register, so
    // gt_p costs exactly what le_p costs. (Float/double gt_p is ordered and
    // so is not the complement of le_p on NaN; see simd_lanes_avx2.hpp.)
    static pred gt_p(v a, v b) { return gt(a, b); }
    static v blend_p(pred m, v a, v b) { return blend(m, a, b); }
    static v negate_where_p(pred m, v a) { return negate_where(m, a); }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return _mm512_sub_ps(a, b); }
    static v distance(v a, v b) { return abs(incoming(a, b)); }
    static v sum(v a, v b) { return _mm512_add_ps(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static pred nonpos_p(v a) { return nonpos(a); }
    static pred eq_p(v a, v b) { return eq(a, b); }
    static pred bits_to_pred(mask m) { return m; }
    static pred pred_xor(pred a, pred b) { return static_cast<pred>(a ^ b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) { store_pair(p, sel, sgn); }
    static v pick_p(pred p, v lo, v hi) { return blend(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm512_maskz_mov_ps(mnot(p), x); }
};

template <>
struct V512<double> {
    using v = __m512d;
    using mask = __mmask8;
    static constexpr int W = 8;
    static constexpr mask kAll = static_cast<mask>(0xFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const double* p) { return _mm512_loadu_pd(p); }
    static void store(double* p, v x) { _mm512_storeu_pd(p, x); }
    static v bcast(double x) { return _mm512_set1_pd(x); }
    static v zero() { return _mm512_setzero_pd(); }
    static v sub(v a, v b, double) { return _mm512_sub_pd(a, b); }
    static v adddelta(v a, v g, v o, double) {
        return _mm512_add_pd(a, _mm512_sub_pd(g, o));
    }
    static v abs(v a) {
        return _mm512_castsi512_pd(_mm512_and_epi64(
            _mm512_castpd_si512(a), _mm512_set1_epi64(0x7fffffffffffffffLL)));
    }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const __m512i product = _mm512_xor_si512(_mm512_castpd_si512(a), _mm512_castpd_si512(b));
        return _mm512_castsi512_pd(_mm512_ternarylogic_epi64(_mm512_castpd_si512(mag), product,
                                                             _mm512_set1_epi64(INT64_MIN), 0xF8));
    }
    static v vmin(v a, v b) { return _mm512_min_pd(a, b); }
    static v vmax(v a, v b) { return _mm512_max_pd(a, b); }
    static mask eq(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
    static mask nonpos(v a) { return _mm512_cmp_pd_mask(a, zero(), _CMP_LE_OQ); }
    static mask le(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_LE_OQ); }
    static mask lt(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static mask gt(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
    static v add(v a, v b) { return _mm512_add_pd(a, b); }
    static v addsat(v a, v b, double) { return _mm512_add_pd(a, b); }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_pd(m, a, b); }
    static void blendstore(double* p, mask m, v x) { _mm512_mask_storeu_pd(p, m, x); }
        static v scale(v a, int32_t, double f) { return _mm512_mul_pd(a, _mm512_set1_pd(f)); }
    static v mul(v a, v b) { return _mm512_mul_pd(a, b); }
    static v negate_where(mask m, v a) {
        return _mm512_castsi512_pd(_mm512_mask_xor_epi64(
            _mm512_castpd_si512(a), m, _mm512_castpd_si512(a),
            _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL))));
    }
    // Interleaved per-edge (sel, sgn) planes, fetched as for V512<float>
    // above (avx512_detail::load_pair).
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        mask sel;
        mask sgn;
        avx512_detail::load_pair(p, sel, sgn);
        return negate_where(sgn, blend(sel, pc2, pc1));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector aliases; see V512<float>.
    using pred = mask;
    static pred le_p(v a, v b) { return le(a, b); }
    static pred lt_p(v a, v b) { return lt(a, b); }
    // gt_p: see V512<float>::gt_p.
    static pred gt_p(v a, v b) { return gt(a, b); }
    static v blend_p(pred m, v a, v b) { return blend(m, a, b); }
    static v negate_where_p(pred m, v a) { return negate_where(m, a); }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return _mm512_sub_pd(a, b); }
    static v distance(v a, v b) { return abs(incoming(a, b)); }
    static v sum(v a, v b) { return _mm512_add_pd(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static pred nonpos_p(v a) { return nonpos(a); }
    static pred eq_p(v a, v b) { return eq(a, b); }
    static pred bits_to_pred(mask m) { return m; }
    static pred pred_xor(pred a, pred b) { return static_cast<pred>(a ^ b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) { store_pair(p, sel, sgn); }
    static v pick_p(pred p, v lo, v hi) { return blend(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm512_maskz_mov_pd(mnot(p), x); }
};

template <>
struct V512<int32_t> {
    using v = __m512i;
    using mask = __mmask16;
    static constexpr int W = 16;
    static constexpr mask kAll = static_cast<mask>(0xFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int32_t* p) { return _mm512_loadu_si512(p); }
    static void store(int32_t* p, v x) { _mm512_storeu_si512(p, x); }
    static v bcast(int32_t x) { return _mm512_set1_epi32(x); }
    static v zero() { return _mm512_setzero_si512(); }
    static v clampr(v a, int32_t hi) {
        return _mm512_max_epi32(_mm512_min_epi32(a, bcast(hi)), bcast(-hi));
    }
    static v sub(v a, v b, int32_t hi) { return clampr(_mm512_sub_epi32(a, b), hi); }
    static v adddelta(v a, v g, v o, int32_t hi) {
        return clampr(_mm512_add_epi32(a, _mm512_sub_epi32(g, o)), hi);
    }
    static v abs(v a) { return _mm512_abs_epi32(a); }
    static v vmin(v a, v b) { return _mm512_min_epi32(a, b); }
    static v vmax(v a, v b) { return _mm512_max_epi32(a, b); }
    static mask eq(v a, v b) { return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_EQ); }
    static mask nonpos(v a) { return _mm512_cmp_epi32_mask(a, zero(), _MM_CMPINT_LE); }
    static mask le(v a, v b) { return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_LE); }
    static mask lt(v a, v b) { return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_LT); }
    static mask gt(v a, v b) { return _mm512_cmp_epi32_mask(a, b, _MM_CMPINT_NLE); }
    // Plain wrapping add, no magnitude clamp: the sector's int32 evidence sum
    // adds stored codes whose column sum stays below 2^24 (checked at
    // construction).
    static v add(v a, v b) { return _mm512_add_epi32(a, b); }
    static v addsat(v a, v b, int32_t hi) { return clampr(_mm512_add_epi32(a, b), hi); }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_epi32(m, a, b); }
    static void blendstore(int32_t* p, mask m, v x) { _mm512_mask_storeu_epi32(p, m, x); }
        static v scale(v a, int32_t q15, double) {
        // (a * q15 + 2^14) >> 15 in 32-bit lanes (|a| <= 2^24, q15 <= 2^15:
        // the product fits int64 per lane; use 64-bit halves).
        const __m512i lo = _mm512_mul_epi32(a, _mm512_set1_epi64(q15));
        const __m512i hi = _mm512_mul_epi32(_mm512_srli_epi64(a, 32), _mm512_set1_epi64(q15));
        const __m512i rnd = _mm512_set1_epi64(int64_t{1} << 14);
        const __m512i lo_s = _mm512_srai_epi64(_mm512_add_epi64(lo, rnd), 15);
        const __m512i hi_s = _mm512_srai_epi64(_mm512_add_epi64(hi, rnd), 15);
        // Reassemble even/odd 32-bit lanes.
        const __m512i even = _mm512_and_epi64(lo_s, _mm512_set1_epi64(0xffffffffLL));
        const __m512i odd = _mm512_slli_epi64(_mm512_and_epi64(hi_s, _mm512_set1_epi64(0xffffffffLL)), 32);
        return _mm512_or_epi64(even, odd);
    }
    static v negate_where(mask m, v a) {
        return _mm512_mask_sub_epi32(a, m, zero(), a);
    }
    // Predicate-vector aliases; see V512<float>.
    using pred = mask;
    static pred le_p(v a, v b) { return le(a, b); }
    static pred lt_p(v a, v b) { return lt(a, b); }
    // gt_p: see V512<float>::gt_p.
    static pred gt_p(v a, v b) { return gt(a, b); }
    static v blend_p(pred m, v a, v b) { return blend(m, a, b); }
    static v negate_where_p(pred m, v a) { return negate_where(m, a); }
};

template <>
struct V512<int16_t> {
    using v = __m512i;
    using mask = __mmask32;
    static constexpr int W = 32;
    static constexpr mask kAll = static_cast<mask>(0xFFFFFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int16_t* p) { return _mm512_loadu_si512(p); }
    static void store(int16_t* p, v x) { _mm512_storeu_si512(p, x); }
    static v bcast(int16_t x) { return _mm512_set1_epi16(x); }
    static v zero() { return _mm512_setzero_si512(); }
    // Saturating ops keep values in [-mag_max, mag_max]; the vmax guard
    // repairs subs saturation to -32768 (which would break abs()) and
    // implements narrowed emulation bounds in one step.
    static v clampr(v a, int16_t hi) {
        return _mm512_max_epi16(_mm512_min_epi16(a, bcast(hi)), bcast((int16_t)-hi));
    }
    static v sub(v a, v b, int16_t hi) { return clampr(_mm512_subs_epi16(a, b), hi); }
    static v abs(v a) { return _mm512_abs_epi16(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const v flip = _mm512_srai_epi16(_mm512_xor_si512(a, b), 15);
        return _mm512_sub_epi16(_mm512_xor_si512(mag, flip), flip);
    }
    static v vmin(v a, v b) { return _mm512_min_epi16(a, b); }
    static v vmax(v a, v b) { return _mm512_max_epi16(a, b); }
    static mask eq(v a, v b) { return _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_EQ); }
    static mask nonpos(v a) { return _mm512_cmp_epi16_mask(a, zero(), _MM_CMPINT_LE); }
    static mask le(v a, v b) { return _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_LE); }
    static mask lt(v a, v b) { return _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_LT); }
    static mask gt(v a, v b) { return _mm512_cmp_epi16_mask(a, b, _MM_CMPINT_NLE); }
    static v addsat(v a, v b, int16_t hi) { return clampr(_mm512_adds_epi16(a, b), hi); }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_epi16(m, a, b); }
    static void blendstore(int16_t* p, mask m, v x) { _mm512_mask_storeu_epi16(p, m, x); }
        static v scale(v a, int32_t q15, double) {
        // q15 == 0 is the identity sentinel (see EngineArgs::norm_q15), not a
        // factor of zero: without this guard mulhrs would multiply every
        // magnitude by zero and erase the row's evidence. The engine reaches
        // it with the identity whenever an offset is configured and the
        // normalisation is not (engine_has_transform fires on either), so the
        // guard is a loop-invariant, perfectly predicted branch and not
        // per-lane work. Without it the vector backends disagree with
        // scale_mag<T>() (the scalar contract) on exactly that setting.
        if (q15 == 0) return a;
        return _mm512_mulhrs_epi16(a, bcast((int16_t)q15));
    }
    static v negate_where(mask m, v a) {
        return _mm512_mask_sub_epi16(a, m, zero(), a);
    }
    // Interleaved per-edge (sel, sgn) planes, fetched as for V512<float>
    // above (avx512_detail::load_pair).
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        mask sel;
        mask sgn;
        avx512_detail::load_pair(p, sel, sgn);
        return negate_where(sgn, blend(sel, pc2, pc1));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector aliases; see V512<float>.
    using pred = mask;
    static pred le_p(v a, v b) { return le(a, b); }
    static pred lt_p(v a, v b) { return lt(a, b); }
    // gt_p: see V512<float>::gt_p.
    static pred gt_p(v a, v b) { return gt(a, b); }
    static v blend_p(pred m, v a, v b) { return blend(m, a, b); }
    static v negate_where_p(pred m, v a) { return negate_where(m, a); }
    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return _mm512_subs_epi16(a, b); }
    static v sum(v a, v b) { return _mm512_adds_epi16(a, b); }
    static v wrapping_sub(v a, v b) { return _mm512_sub_epi16(a, b); }
    static v least_magnitude(v a, v b) { return _mm512_min_epu16(a, b); }
    static v greatest_magnitude(v a, v b) { return _mm512_max_epu16(a, b); }
    static pred nonpos_p(v a) { return nonpos(a); }
    static pred eq_p(v a, v b) { return eq(a, b); }
    static pred bits_to_pred(mask m) { return m; }
    static pred pred_xor(pred a, pred b) { return static_cast<pred>(a ^ b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) { store_pair(p, sel, sgn); }
    static v pick_p(pred p, v lo, v hi) { return blend(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm512_maskz_mov_epi16(mnot(p), x); }
};

template <>
struct V512<int8_t> {
    using v = __m512i;
    using mask = __mmask64;
    static constexpr int W = 64;
    static constexpr mask kAll = static_cast<mask>(0xFFFFFFFFFFFFFFFFull);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int8_t* p) { return _mm512_loadu_si512(p); }
    static void store(int8_t* p, v x) { _mm512_storeu_si512(p, x); }
    static v bcast(int8_t x) { return _mm512_set1_epi8(x); }
    static v zero() { return _mm512_setzero_si512(); }
    static v clampr(v a, int8_t hi) {
        return _mm512_max_epi8(_mm512_min_epi8(a, bcast(hi)), bcast((int8_t)-hi));
    }
    static v sub(v a, v b, int8_t hi) { return clampr(_mm512_subs_epi8(a, b), hi); }
    static v abs(v a) { return _mm512_abs_epi8(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        const __mmask64 flip = _mm512_movepi8_mask(_mm512_xor_si512(a, b));
        return _mm512_mask_sub_epi8(mag, flip, _mm512_setzero_si512(), mag);
    }
    static v vmin(v a, v b) { return _mm512_min_epi8(a, b); }
    static v vmax(v a, v b) { return _mm512_max_epi8(a, b); }
    static mask eq(v a, v b) { return _mm512_cmp_epi8_mask(a, b, _MM_CMPINT_EQ); }
    static mask nonpos(v a) { return _mm512_cmp_epi8_mask(a, zero(), _MM_CMPINT_LE); }
    static mask le(v a, v b) { return _mm512_cmp_epi8_mask(a, b, _MM_CMPINT_LE); }
    static mask lt(v a, v b) { return _mm512_cmp_epi8_mask(a, b, _MM_CMPINT_LT); }
    static mask gt(v a, v b) { return _mm512_cmp_epi8_mask(a, b, _MM_CMPINT_NLE); }
    static v addsat(v a, v b, int8_t hi) { return clampr(_mm512_adds_epi8(a, b), hi); }
    static v blend(mask m, v a, v b) { return _mm512_mask_blend_epi8(m, a, b); }
    static void blendstore(int8_t* p, mask m, v x) { _mm512_mask_storeu_epi8(p, m, x); }
        static v scale(v a, int32_t q15, double) {
        // q15 == 0 is the identity sentinel; see the int16 scale() above.
        if (q15 == 0) return a;
        // Widen to int16 halves, rounding Q0.15 multiply, saturating repack.
        const __m512i za = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(a));
        const __m512i zb = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(a, 1));
        const __m512i m = _mm512_set1_epi16((int16_t)q15);
        const __m512i ra = _mm512_mulhrs_epi16(za, m);
        const __m512i rb = _mm512_mulhrs_epi16(zb, m);
        const __m256i pa = _mm256_packs_epi16(_mm512_castsi512_si256(ra), _mm512_extracti64x4_epi64(ra, 1));
        const __m256i pb = _mm256_packs_epi16(_mm512_castsi512_si256(rb), _mm512_extracti64x4_epi64(rb, 1));
        // packs interleaves 128-bit halves; restore order.
        const __m256i fa = _mm256_permute4x64_epi64(pa, 0xD8);
        const __m256i fb = _mm256_permute4x64_epi64(pb, 0xD8);
        return _mm512_inserti64x4(_mm512_castsi256_si512(fa), fb, 1);
    }
    static v negate_where(mask m, v a) {
        return _mm512_mask_sub_epi8(a, m, zero(), a);
    }
    // Interleaved per-edge (sel, sgn) planes: same memory-layout contract
    // as the AVX2 vocabulary (simd_lanes_avx2.hpp): adjacent mask words per
    // edge, sel first, little-endian.
    //
    // Not the wider-load form the narrower vocabularies use: two __mmask64
    // planes are 128 bits and there is no 128-bit mask register; the two
    // kmovq loads already cost what the wider-load form costs elsewhere.
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        return negate_where(p->sgn, blend(p->sel, pc2, pc1));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector aliases; see V512<float>.
    using pred = mask;
    static pred le_p(v a, v b) { return le(a, b); }
    static pred lt_p(v a, v b) { return lt(a, b); }
    // gt_p: see V512<float>::gt_p.
    static pred gt_p(v a, v b) { return gt(a, b); }
    static v blend_p(pred m, v a, v b) { return blend(m, a, b); }
    static v negate_where_p(pred m, v a) { return negate_where(m, a); }
    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return _mm512_subs_epi8(a, b); }
    static v sum(v a, v b) { return _mm512_adds_epi8(a, b); }
    static v wrapping_sub(v a, v b) { return _mm512_sub_epi8(a, b); }
    static v least_magnitude(v a, v b) { return _mm512_min_epu8(a, b); }
    static v greatest_magnitude(v a, v b) { return _mm512_max_epu8(a, b); }
    static pred nonpos_p(v a) { return nonpos(a); }
    static pred eq_p(v a, v b) { return eq(a, b); }
    static pred bits_to_pred(mask m) { return m; }
    static pred pred_xor(pred a, pred b) { return static_cast<pred>(a ^ b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) { store_pair(p, sel, sgn); }
    static v pick_p(pred p, v lo, v hi) { return blend(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm512_maskz_mov_epi8(mnot(p), x); }
};

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_BP_SIMD_AVX512
#endif  // LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX512_HPP
