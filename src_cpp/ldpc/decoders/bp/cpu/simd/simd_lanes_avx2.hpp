// simd_lanes_avx2.hpp
//
// V256<T>, the AVX2 lane type of simd_lanes.hpp, with the same members as
// V512<T> in simd_lanes_avx512.hpp. Only the AVX2 units, compiled with -mavx2
// -mfma -mbmi2, may include it.
//
// AVX2 has no mask registers: a comparison gives a whole vector. `mask` is
// still an integer with one bit a lane, because the engine stores two masks an
// edge and a vector in their place would take sixteen times the memory.
// to_bits(pred) and from_bits(m) convert between the two.
//
// - The kernels keep a comparison as a vector and make bits only of what they
//   store. int32, which the sector kernels alone use, keeps the bits.
// - pick_p and reconstruct_pair of the integer types choose between the two
//   magnitudes of a row. They hold only where the one on the least edge is not
//   below the other and neither is negative, which every transform guarantees.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX2_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX2_HPP

#if defined(LDPC_BP_SIMD_AVX2)

#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace ldpc {
namespace bpsimd {

template <typename T>
struct V256;

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------
namespace avx2_detail {

// Arithmetic >>15 on 64-bit lanes. AVX2 has _mm256_srli_epi64 (logical) and
// _mm256_cmpgt_epi64, but no _mm256_srai_epi64 (AVX-512 only), so the sign
// bits are reinstated explicitly.
inline __m256i srai_epi64_15(__m256i x) {
    const __m256i logical = _mm256_srli_epi64(x, 15);
    const __m256i sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
    return _mm256_or_si256(logical, _mm256_slli_epi64(sign, 49));
}

// 8 lanes <-> 8 bits (float / int32 shaped).
inline __m256i expand8(uint8_t m) {
    const __m256i sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i bits = _mm256_set1_epi32(static_cast<int>(m));
    return _mm256_cmpeq_epi32(_mm256_and_si256(bits, sel), sel);
}

// 4 lanes <-> 4 bits (double shaped).
inline __m256i expand4(uint8_t m) {
    const __m256i sel = _mm256_setr_epi64x(1, 2, 4, 8);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(m));
    return _mm256_cmpeq_epi64(_mm256_and_si256(bits, sel), sel);
}

// 16 lanes <-> 16 bits (int16 shaped).
inline __m256i expand16(uint16_t m) {
    const __m256i sel = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        256, 512, 1024, 2048, 4096, 8192, 16384, (short)32768);
    const __m256i bits = _mm256_set1_epi16(static_cast<short>(m));
    return _mm256_cmpeq_epi16(_mm256_and_si256(bits, sel), sel);
}

// 32 lanes <-> 32 bits (int8 shaped).
inline __m256i expand32(uint32_t m) {
    // set1_epi32 puts all four bytes of m in every 32-bit group, so the
    // per-128-bit-lane shuffle can broadcast byte j to lanes 8j..8j+7.
    const __m256i bb = _mm256_set1_epi32(static_cast<int>(m));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i spread = _mm256_shuffle_epi8(bb, shuf);
    const __m256i sel = _mm256_set1_epi64x(
        static_cast<long long>(0x8040201008040201ULL));
    return _mm256_cmpeq_epi8(_mm256_and_si256(spread, sel), sel);
}

// int16 movemask: _mm256_movemask_epi8 yields 2 bits per int16 lane; keep the
// even ones. BMI2 _pext_u32 is available on every AVX2 part (Haswell onward).
inline uint16_t movemask_epi16(__m256i m) {
    return static_cast<uint16_t>(
        _pext_u32(static_cast<uint32_t>(_mm256_movemask_epi8(m)), 0x55555555u));
}

}  // namespace avx2_detail

// ---------------------------------------------------------------------------
// float: 8 lanes
// ---------------------------------------------------------------------------
template <>
struct V256<float> {
    using v = __m256;
    using mask = uint8_t;
    static constexpr int W = 8;
    // Every lane set. `mask` is wider than W for the 4-lane double
    // vocabulary, so complementing a mask must go through mnot():
    // after a bare ~ the spare high bits come back set.
    static constexpr mask kAll = static_cast<mask>(0xFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, v x) { _mm256_storeu_ps(p, x); }
    static v bcast(float x) { return _mm256_set1_ps(x); }
    static v zero() { return _mm256_setzero_ps(); }
    static v sub(v a, v b, float) { return _mm256_sub_ps(a, b); }
    static v adddelta(v a, v g, v o, float) {
        return _mm256_add_ps(a, _mm256_sub_ps(g, o));
    }
    static v abs(v a) {
        return _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        return _mm256_or_ps(mag, _mm256_and_ps(_mm256_xor_ps(a, b), _mm256_set1_ps(-0.0f)));
    }
    static v vmin(v a, v b) { return _mm256_min_ps(a, b); }
    static v vmax(v a, v b) { return _mm256_max_ps(a, b); }
    static mask eq(v a, v b) {
        return static_cast<mask>(_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_EQ_OQ)));
    }
    static mask nonpos(v a) {
        return static_cast<mask>(
            _mm256_movemask_ps(_mm256_cmp_ps(a, zero(), _CMP_LE_OQ)));
    }
    static mask le(v a, v b) {
        return static_cast<mask>(_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LE_OQ)));
    }
    static mask lt(v a, v b) {
        return static_cast<mask>(_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LT_OQ)));
    }
    static mask gt(v a, v b) {
        return static_cast<mask>(_mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_GT_OQ)));
    }
    static v add(v a, v b) { return _mm256_add_ps(a, b); }
    // Lane-generic accumulate: plain IEEE add for float lanes, the
    // clamped/saturating add for the integer ones.
    static v addsat(v a, v b, float) { return _mm256_add_ps(a, b); }
    static v blend(mask m, v a, v b) {
        return _mm256_blendv_ps(a, b, _mm256_castsi256_ps(avx2_detail::expand8(m)));
    }
    static void blendstore(float* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t, double f) {
        return _mm256_mul_ps(a, _mm256_set1_ps(static_cast<float>(f)));
    }
    static v mul(v a, v b) { return _mm256_mul_ps(a, b); }
    static v negate_where(mask m, v a) {
        const __m256 sgn = _mm256_castsi256_ps(_mm256_set1_epi32(
            static_cast<int>(0x80000000u)));
        const __m256 sel = _mm256_castsi256_ps(avx2_detail::expand8(m));
        return _mm256_xor_ps(a, _mm256_and_ps(sel, sgn));
    }
    // Per-edge (sel, sgn) planes, interleaved: adjacent mask words per edge
    // (little-endian: sel in bits 0..7 of the combined 16-bit word, sgn in
    // bits 8..15), so the layered iteration materialises both vector masks from
    // one scalar load and one GPR->vector broadcast.
    // Reconstruction avoids the expand (and+cmpeq) chain entirely: a
    // variable left shift places sel bit i at bit 31 of lane i (blendv_ps
    // reads only bit 31 of each control lane, so lane selection is identical
    // to blend(sel, pc2, pc1)) and places sgn bit i at bit 31, isolated by
    // the sign-bit mask, so the xor is identical to negate_where(sgn, .).
    // Bits shifted past 31 drop out; lower garbage bits are ignored (blendv)
    // or masked off (sign). Lane-for-lane bit-identical to
    // negate_where(p->sgn, blend(p->sel, pc2, pc1)).
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        uint16_t w;
        std::memcpy(&w, p, sizeof w);
        const __m256i bw = _mm256_set1_epi32(static_cast<int>(w));
        const __m256i selc = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        const __m256i sgnc = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
        const v mag = _mm256_blendv_ps(
            pc2, pc1, _mm256_castsi256_ps(_mm256_sllv_epi32(bw, selc)));
        const __m256i sgnv = _mm256_and_si256(
            _mm256_sllv_epi32(bw, sgnc),
            _mm256_set1_epi32(static_cast<int>(0x80000000u)));
        return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgnv));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        const uint16_t w = static_cast<uint16_t>(
            static_cast<unsigned>(sel) | (static_cast<unsigned>(sgn) << 8));
        std::memcpy(p, &w, sizeof w);
    }
    // ------------------------------------------------------------------
    // Predicate-vector forms: the native compare result kept as a vector,
    // for consumers that only ever blend on it. The bitmask forms above
    // pay movemask on production and expand8 (set1+and+cmpeq) on every
    // consumption, a round trip that dominates a loop which only blends on
    // its compares. Exactness: a compare
    // result is canonical per-lane all-ones/all-zeros, expand8(movemask(c))
    // == c bit for bit, and vblendvps reads only the selector's per-lane sign
    // bit, so blend_p(cmp, a, b) == blend(movemask(cmp), a, b) on
    // every input, including NaN and signed zeros. Consumers that do mask
    // arithmetic on bit words (parity words, whole-vector questions on
    // stored masks) use the bitmask forms or the predicate algebra below.
    // ------------------------------------------------------------------
    using pred = v;
    static pred le_p(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
    static pred lt_p(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    // gt_p is not the complement of le_p on float: both are ordered, so both
    // are false when either operand is NaN. A consumer that replaces
    // le_p(x,y) by gt_p(x,y) with its blend arms swapped is therefore
    // equivalent only on lanes that cannot hold NaN, i.e. the integer
    // vocabularies. On float lanes it is the quiet `a > b` itself (the
    // vertical value iteration's clamp test).
    static pred gt_p(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static v blend_p(pred p, v a, v b) { return _mm256_blendv_ps(a, b, p); }
    static v negate_where_p(pred p, v a) {
        const __m256 sgn = _mm256_castsi256_ps(_mm256_set1_epi32(
            static_cast<int>(0x80000000u)));
        return _mm256_xor_ps(a, _mm256_and_ps(p, sgn));
    }
    // Comparisons kept as vectors (simd_lanes.hpp). nonpos_p and eq_p are
    // the bitmask members' own ordered compares, kept as vectors; the pair
    // store is their two movemasks in the bitpair word. Exact on every input,
    // NaN and signed zeros included, by the argument above.
    static constexpr bool kVectorPredicates = true;
    static pred nonpos_p(v a) { return _mm256_cmp_ps(a, zero(), _CMP_LE_OQ); }
    static pred eq_p(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
    static pred bits_to_pred(mask m) {
        return _mm256_castsi256_ps(avx2_detail::expand8(m));
    }
    static mask pred_bits(pred p) { return static_cast<mask>(_mm256_movemask_ps(p)); }
    static pred pred_xor(pred a, pred b) { return _mm256_xor_ps(a, b); }
    static pred pred_or(pred a, pred b) { return _mm256_or_ps(a, b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) {
        store_pair(p, pred_bits(sel), pred_bits(sgn));
    }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return _mm256_sub_ps(a, b); }
    static v distance(v a, v b) { return abs(incoming(a, b)); }
    static v sum(v a, v b) { return _mm256_add_ps(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static v pick_p(pred p, v lo, v hi) { return blend_p(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm256_andnot_ps(p, x); }
};

// ---------------------------------------------------------------------------
// double: 4 lanes
// ---------------------------------------------------------------------------
template <>
struct V256<double> {
    using v = __m256d;
    using mask = uint8_t;
    static constexpr int W = 4;
    static constexpr mask kAll = static_cast<mask>(0x0Fu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, v x) { _mm256_storeu_pd(p, x); }
    static v bcast(double x) { return _mm256_set1_pd(x); }
    static v zero() { return _mm256_setzero_pd(); }
    static v sub(v a, v b, double) { return _mm256_sub_pd(a, b); }
    static v adddelta(v a, v g, v o, double) {
        return _mm256_add_pd(a, _mm256_sub_pd(g, o));
    }
    static v abs(v a) {
        return _mm256_and_pd(a, _mm256_castsi256_pd(
            _mm256_set1_epi64x(0x7fffffffffffffffLL)));
    }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        return _mm256_or_pd(mag, _mm256_and_pd(_mm256_xor_pd(a, b), _mm256_set1_pd(-0.0)));
    }
    static v vmin(v a, v b) { return _mm256_min_pd(a, b); }
    static v vmax(v a, v b) { return _mm256_max_pd(a, b); }
    static mask eq(v a, v b) {
        return static_cast<mask>(_mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_EQ_OQ)));
    }
    static mask nonpos(v a) {
        return static_cast<mask>(
            _mm256_movemask_pd(_mm256_cmp_pd(a, zero(), _CMP_LE_OQ)));
    }
    static mask le(v a, v b) {
        return static_cast<mask>(_mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_LE_OQ)));
    }
    static mask lt(v a, v b) {
        return static_cast<mask>(_mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_LT_OQ)));
    }
    static mask gt(v a, v b) {
        return static_cast<mask>(_mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_GT_OQ)));
    }
    static v add(v a, v b) { return _mm256_add_pd(a, b); }
    static v addsat(v a, v b, double) { return _mm256_add_pd(a, b); }
    static v blend(mask m, v a, v b) {
        return _mm256_blendv_pd(a, b, _mm256_castsi256_pd(avx2_detail::expand4(m)));
    }
    static void blendstore(double* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t, double f) {
        return _mm256_mul_pd(a, _mm256_set1_pd(f));
    }
    static v mul(v a, v b) { return _mm256_mul_pd(a, b); }
    static v negate_where(mask m, v a) {
        const __m256d sgn = _mm256_castsi256_pd(_mm256_set1_epi64x(
            static_cast<long long>(0x8000000000000000ULL)));
        const __m256d sel = _mm256_castsi256_pd(avx2_detail::expand4(m));
        return _mm256_xor_pd(a, _mm256_and_pd(sel, sgn));
    }
    // Interleaved (sel, sgn) planes: the 64-bit-lane variant of the float
    // vocabulary's scheme (see V256<float>::bitpair). sel occupies bits 0..3
    // of the combined word, sgn bits 8..11; variable shifts place the lane's
    // bit at bit 63, which is all blendv_pd reads and all the sign xor keeps.
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        uint16_t w;
        std::memcpy(&w, p, sizeof w);
        const __m256i bw = _mm256_set1_epi64x(static_cast<long long>(w));
        const __m256i selc = _mm256_setr_epi64x(63, 62, 61, 60);
        const __m256i sgnc = _mm256_setr_epi64x(55, 54, 53, 52);
        const v mag = _mm256_blendv_pd(
            pc2, pc1, _mm256_castsi256_pd(_mm256_sllv_epi64(bw, selc)));
        const __m256i sgnv = _mm256_and_si256(
            _mm256_sllv_epi64(bw, sgnc),
            _mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ULL)));
        return _mm256_xor_pd(mag, _mm256_castsi256_pd(sgnv));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        const uint16_t w = static_cast<uint16_t>(
            static_cast<unsigned>(sel) | (static_cast<unsigned>(sgn) << 8));
        std::memcpy(p, &w, sizeof w);
    }
    // Predicate-vector forms; see V256<float> for the rationale and the
    // exactness argument (vblendvpd reads only per-lane sign bits, compare
    // results are canonical all-ones/all-zeros).
    using pred = v;
    static pred le_p(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
    static pred lt_p(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    // See V256<float>::gt_p: ordered, so not the complement of le_p on NaN.
    static pred gt_p(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static v blend_p(pred p, v a, v b) { return _mm256_blendv_pd(a, b, p); }
    static v negate_where_p(pred p, v a) {
        const __m256d sgn = _mm256_castsi256_pd(_mm256_set1_epi64x(
            static_cast<long long>(0x8000000000000000ULL)));
        return _mm256_xor_pd(a, _mm256_and_pd(p, sgn));
    }
    // Comparisons kept as vectors; see V256<float> (vcmppd, vmovmskpd).
    static constexpr bool kVectorPredicates = true;
    static pred nonpos_p(v a) { return _mm256_cmp_pd(a, zero(), _CMP_LE_OQ); }
    static pred eq_p(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static pred bits_to_pred(mask m) {
        return _mm256_castsi256_pd(avx2_detail::expand4(m));
    }
    static mask pred_bits(pred p) { return static_cast<mask>(_mm256_movemask_pd(p)); }
    static pred pred_xor(pred a, pred b) { return _mm256_xor_pd(a, b); }
    static pred pred_or(pred a, pred b) { return _mm256_or_pd(a, b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) {
        store_pair(p, pred_bits(sel), pred_bits(sgn));
    }
    // The row iteration's operations (row_iteration.hpp).
    static v incoming(v a, v b) { return _mm256_sub_pd(a, b); }
    static v distance(v a, v b) { return abs(incoming(a, b)); }
    static v sum(v a, v b) { return _mm256_add_pd(a, b); }
    static v least_magnitude(v a, v b) { return vmin(a, b); }
    static v greatest_magnitude(v a, v b) { return vmax(a, b); }
    static v pick_p(pred p, v lo, v hi) { return blend_p(p, lo, hi); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm256_andnot_pd(p, x); }
};

// ---------------------------------------------------------------------------
// int32: 8 lanes
// ---------------------------------------------------------------------------
template <>
struct V256<int32_t> {
    using v = __m256i;
    using mask = uint8_t;
    static constexpr int W = 8;
    static constexpr mask kAll = static_cast<mask>(0xFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int32_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static void store(int32_t* p, v x) { _mm256_storeu_si256((__m256i*)p, x); }
    static v bcast(int32_t x) { return _mm256_set1_epi32(x); }
    static v zero() { return _mm256_setzero_si256(); }
    static v clampr(v a, int32_t hi) {
        return _mm256_max_epi32(_mm256_min_epi32(a, bcast(hi)), bcast(-hi));
    }
    static v sub(v a, v b, int32_t hi) { return clampr(_mm256_sub_epi32(a, b), hi); }
    static v adddelta(v a, v g, v o, int32_t hi) {
        return clampr(_mm256_add_epi32(a, _mm256_sub_epi32(g, o)), hi);
    }
    static v abs(v a) { return _mm256_abs_epi32(a); }
    static v vmin(v a, v b) { return _mm256_min_epi32(a, b); }
    static v vmax(v a, v b) { return _mm256_max_epi32(a, b); }
    static mask eq(v a, v b) {
        return static_cast<mask>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))));
    }
    static mask nonpos(v a) {
        // a <= 0  <=>  !(a > 0)
        const int gt = _mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(a, zero())));
        return static_cast<mask>(~gt);
    }
    static v blend(mask m, v a, v b) {
        return _mm256_blendv_epi8(a, b, avx2_detail::expand8(m));
    }
    static mask gt(v a, v b) {
        return static_cast<mask>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, b))));
    }
    static mask lt(v a, v b) { return gt(b, a); }
    static mask le(v a, v b) { return mnot(gt(a, b)); }
    // Plain wrapping add, no magnitude clamp: see the AVX-512 twin.
    static v add(v a, v b) { return _mm256_add_epi32(a, b); }
    static v addsat(v a, v b, int32_t hi) { return clampr(_mm256_add_epi32(a, b), hi); }
    static void blendstore(int32_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t q15, double) {
        // (a * q15 + 2^14) >> 15 in 32-bit lanes, via 64-bit even/odd halves.
        const __m256i mul = _mm256_set1_epi64x(q15);
        const __m256i rnd = _mm256_set1_epi64x(int64_t{1} << 14);
        const __m256i lo = _mm256_mul_epi32(a, mul);
        const __m256i hi = _mm256_mul_epi32(_mm256_srli_epi64(a, 32), mul);
        const __m256i lo_s = avx2_detail::srai_epi64_15(_mm256_add_epi64(lo, rnd));
        const __m256i hi_s = avx2_detail::srai_epi64_15(_mm256_add_epi64(hi, rnd));
        const __m256i maskv = _mm256_set1_epi64x(0xffffffffLL);
        const __m256i even = _mm256_and_si256(lo_s, maskv);
        const __m256i odd = _mm256_slli_epi64(_mm256_and_si256(hi_s, maskv), 32);
        return _mm256_or_si256(even, odd);
    }
    static v negate_where(mask m, v a) {
        return _mm256_blendv_epi8(a, _mm256_sub_epi32(zero(), a),
                                  avx2_detail::expand8(m));
    }
    // Predicate-vector forms; see V256<float>. Integer compares have no
    // native le, so le_p complements the gt compare vector (identical
    // lanes to expand8(le(a, b)) on all W lanes: mnot only clears bits
    // above W, which expand8 never reads).
    using pred = v;
    static pred le_p(v a, v b) {
        return _mm256_xor_si256(_mm256_cmpgt_epi32(a, b), _mm256_set1_epi32(-1));
    }
    static pred lt_p(v a, v b) { return _mm256_cmpgt_epi32(b, a); }
    // The native compare le_p has to complement. Integer SIMD has no `le`, so
    // le_p costs a compare and an xor; gt_p is the bare compare. A consumer
    // that only blends can swap its arms and use this instead, which is exact
    // here because an integer lane has no NaN (see V256<float>::gt_p).
    static pred gt_p(v a, v b) { return _mm256_cmpgt_epi32(a, b); }
    static v blend_p(pred p, v a, v b) { return _mm256_blendv_epi8(a, b, p); }
    static v negate_where_p(pred p, v a) {
        return _mm256_blendv_epi8(a, _mm256_sub_epi32(zero(), a), p);
    }
};

// ---------------------------------------------------------------------------
// int16: 16 lanes
// ---------------------------------------------------------------------------
template <>
struct V256<int16_t> {
    using v = __m256i;
    using mask = uint16_t;
    static constexpr int W = 16;
    static constexpr mask kAll = static_cast<mask>(0xFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static void store(int16_t* p, v x) { _mm256_storeu_si256((__m256i*)p, x); }
    static v bcast(int16_t x) { return _mm256_set1_epi16(x); }
    static v zero() { return _mm256_setzero_si256(); }
    static v clampr(v a, int16_t hi) {
        return _mm256_max_epi16(_mm256_min_epi16(a, bcast(hi)),
                                bcast(static_cast<int16_t>(-hi)));
    }
    static v sub(v a, v b, int16_t hi) { return clampr(_mm256_subs_epi16(a, b), hi); }
    static v abs(v a) { return _mm256_abs_epi16(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`; zero where `a` or `b` is zero.
    static v signed_by(v mag, v a, v b) { return _mm256_sign_epi16(_mm256_sign_epi16(mag, a), b); }
    static v vmin(v a, v b) { return _mm256_min_epi16(a, b); }
    static v vmax(v a, v b) { return _mm256_max_epi16(a, b); }
    static mask eq(v a, v b) {
        return avx2_detail::movemask_epi16(_mm256_cmpeq_epi16(a, b));
    }
    static mask nonpos(v a) {
        return static_cast<mask>(
            ~avx2_detail::movemask_epi16(_mm256_cmpgt_epi16(a, zero())));
    }
    static v blend(mask m, v a, v b) {
        return _mm256_blendv_epi8(a, b, avx2_detail::expand16(m));
    }
    static mask gt(v a, v b) {
        return avx2_detail::movemask_epi16(_mm256_cmpgt_epi16(a, b));
    }
    static mask lt(v a, v b) { return gt(b, a); }
    static mask le(v a, v b) { return mnot(gt(a, b)); }
    static v addsat(v a, v b, int16_t hi) { return clampr(_mm256_adds_epi16(a, b), hi); }
    static void blendstore(int16_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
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
        return _mm256_mulhrs_epi16(a, bcast(static_cast<int16_t>(q15)));
    }
    static v negate_where(mask m, v a) {
        return _mm256_blendv_epi8(a, _mm256_sub_epi16(zero(), a),
                                  avx2_detail::expand16(m));
    }
    // Interleaved (sel, sgn) planes. The row pair is ordered, pc1 >= pc2 >= 0
    // in every transform mode (row_iteration.hpp stores the magnitude sent on
    // the least edge first and the one sent elsewhere second; degree-one rows
    // store two equal values), so sel ? pc1 : pc2 is max(pc2, pc1 & sel)
    // and the sign is one vpsign by (sgn | 1), which never reads zero: lane
    // for lane the negate_where(sgn, blend(sel, pc2, pc1)) of the general
    // pattern.
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        const v mag = _mm256_max_epi16(
            pc2, _mm256_and_si256(avx2_detail::expand16(p->sel), pc1));
        return _mm256_sign_epi16(
            mag, _mm256_or_si256(avx2_detail::expand16(p->sgn), bcast(1)));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector forms; see V256<float> and V256<int32_t>.
    using pred = v;
    static pred le_p(v a, v b) {
        return _mm256_xor_si256(_mm256_cmpgt_epi16(a, b), _mm256_set1_epi32(-1));
    }
    static pred lt_p(v a, v b) { return _mm256_cmpgt_epi16(b, a); }
    // The native compare le_p has to complement. Integer SIMD has no `le`, so
    // le_p costs a compare and an xor; gt_p is the bare compare. A consumer
    // that only blends can swap its arms and use this instead, which is exact
    // here because an integer lane has no NaN (see V256<float>::gt_p).
    static pred gt_p(v a, v b) { return _mm256_cmpgt_epi16(a, b); }
    static v blend_p(pred p, v a, v b) { return _mm256_blendv_epi8(a, b, p); }
    // vpsign by (p | 1) negates exactly the all-ones lanes and passes the
    // others (p | 1 is never zero), wrapping -32768 to itself as 0 - a does:
    // lane for lane the blendv(a, 0 - a, p) of the general pattern.
    static v negate_where_p(pred p, v a) {
        return _mm256_sign_epi16(a, _mm256_or_si256(p, bcast(1)));
    }
    static pred nonpos_p(v a) { return _mm256_cmpgt_epi16(bcast(1), a); }
    static pred eq_p(v a, v b) { return _mm256_cmpeq_epi16(a, b); }
    static pred bits_to_pred(mask m) { return avx2_detail::expand16(m); }
    static mask pred_bits(pred p) { return avx2_detail::movemask_epi16(p); }
    static pred pred_xor(pred a, pred b) { return _mm256_xor_si256(a, b); }
    static pred pred_or(pred a, pred b) { return _mm256_or_si256(a, b); }
    // Both planes in one movemask: packs gives the bytes [sel 0-7, sgn 0-7 |
    // sel 8-15, sgn 8-15] (0 and -1 survive the saturation), permute4x64 0xD8
    // reorders them to [sel 0-15 | sgn 0-15], so bits 0-15 are sel and 16-31
    // sgn: the little-endian image of bitpair{sel, sgn}.
    static void store_pair_p(bitpair* p, pred sel, pred sgn) {
        const uint32_t w = static_cast<uint32_t>(_mm256_movemask_epi8(
            _mm256_permute4x64_epi64(_mm256_packs_epi16(sel, sgn), 0xD8)));
        std::memcpy(p, &w, sizeof w);
    }
    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return _mm256_subs_epi16(a, b); }
    static v sum(v a, v b) { return _mm256_adds_epi16(a, b); }
    static v wrapping_sub(v a, v b) { return _mm256_sub_epi16(a, b); }
    static v least_magnitude(v a, v b) { return _mm256_min_epu16(a, b); }
    static v greatest_magnitude(v a, v b) { return _mm256_max_epu16(a, b); }
    // 0 <= lo <= hi, so the greater of lo and the masked hi is the choice.
    static v pick_p(pred p, v lo, v hi) { return _mm256_max_epi16(lo, _mm256_and_si256(p, hi)); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm256_andnot_si256(p, x); }
};

// ---------------------------------------------------------------------------
// int8: 32 lanes
// ---------------------------------------------------------------------------
template <>
struct V256<int8_t> {
    using v = __m256i;
    using mask = uint32_t;
    static constexpr int W = 32;
    static constexpr mask kAll = static_cast<mask>(0xFFFFFFFFu);
    static mask mnot(mask m) { return static_cast<mask>(kAll & static_cast<mask>(~m)); }
    static v load(const int8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
    static void store(int8_t* p, v x) { _mm256_storeu_si256((__m256i*)p, x); }
    static v bcast(int8_t x) { return _mm256_set1_epi8(x); }
    static v zero() { return _mm256_setzero_si256(); }
    static v clampr(v a, int8_t hi) {
        return _mm256_max_epi8(_mm256_min_epi8(a, bcast(hi)),
                               bcast(static_cast<int8_t>(-hi)));
    }
    static v sub(v a, v b, int8_t hi) { return clampr(_mm256_subs_epi8(a, b), hi); }
    static v abs(v a) { return _mm256_abs_epi8(a); }
    // `mag` >= 0 with the product of the signs of `a` and `b`; zero where `a` or `b` is zero.
    static v signed_by(v mag, v a, v b) { return _mm256_sign_epi8(_mm256_sign_epi8(mag, a), b); }
    static v vmin(v a, v b) { return _mm256_min_epi8(a, b); }
    static v vmax(v a, v b) { return _mm256_max_epi8(a, b); }
    static mask eq(v a, v b) {
        return static_cast<mask>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)));
    }
    static mask nonpos(v a) {
        return static_cast<mask>(
            ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(a, zero()))));
    }
    static v blend(mask m, v a, v b) {
        return _mm256_blendv_epi8(a, b, avx2_detail::expand32(m));
    }
    static mask gt(v a, v b) {
        return static_cast<mask>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(a, b)));
    }
    static mask lt(v a, v b) { return gt(b, a); }
    static mask le(v a, v b) { return mnot(gt(a, b)); }
    static v addsat(v a, v b, int8_t hi) { return clampr(_mm256_adds_epi8(a, b), hi); }
    static void blendstore(int8_t* p, mask m, v x) { store(p, blend(m, load(p), x)); }
    static v scale(v a, int32_t q15, double) {
        // q15 == 0 is the identity sentinel; see the int16 scale() above.
        if (q15 == 0) return a;
        // Widen to int16 halves, rounding Q0.15 multiply, saturating repack.
        const __m256i za = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
        const __m256i zb = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));
        const __m256i mq = _mm256_set1_epi16(static_cast<int16_t>(q15));
        const __m256i ra = _mm256_mulhrs_epi16(za, mq);
        const __m256i rb = _mm256_mulhrs_epi16(zb, mq);
        return repack(ra, rb);
    }
    static v negate_where(mask m, v a) {
        return _mm256_blendv_epi8(a, _mm256_sub_epi8(zero(), a),
                                  avx2_detail::expand32(m));
    }
    // Interleaved (sel, sgn) planes; ordered-pair reconstruction as for
    // V256<int16_t> (vpmaxsb / vpsignb).
    struct bitpair {
        mask sel;
        mask sgn;
    };
    static v reconstruct_pair(const bitpair* p, v pc1, v pc2) {
        const v mag = _mm256_max_epi8(
            pc2, _mm256_and_si256(avx2_detail::expand32(p->sel), pc1));
        return _mm256_sign_epi8(
            mag, _mm256_or_si256(avx2_detail::expand32(p->sgn), bcast(1)));
    }
    static void store_pair(bitpair* p, mask sel, mask sgn) {
        p->sel = sel;
        p->sgn = sgn;
    }
    // Predicate-vector forms; see V256<float> and V256<int32_t>.
    using pred = v;
    static pred le_p(v a, v b) {
        return _mm256_xor_si256(_mm256_cmpgt_epi8(a, b), _mm256_set1_epi32(-1));
    }
    static pred lt_p(v a, v b) { return _mm256_cmpgt_epi8(b, a); }
    // The native compare le_p has to complement. Integer SIMD has no `le`, so
    // le_p costs a compare and an xor; gt_p is the bare compare. A consumer
    // that only blends can swap its arms and use this instead, which is exact
    // here because an integer lane has no NaN (see V256<float>::gt_p).
    static pred gt_p(v a, v b) { return _mm256_cmpgt_epi8(a, b); }
    static v blend_p(pred p, v a, v b) { return _mm256_blendv_epi8(a, b, p); }
    // vpsignb by (p | 1); -128 wraps to itself as 0 - a does (see
    // V256<int16_t>::negate_where_p).
    static v negate_where_p(pred p, v a) {
        return _mm256_sign_epi8(a, _mm256_or_si256(p, bcast(1)));
    }
    static pred nonpos_p(v a) { return _mm256_cmpgt_epi8(bcast(1), a); }
    static pred eq_p(v a, v b) { return _mm256_cmpeq_epi8(a, b); }
    static pred bits_to_pred(mask m) { return avx2_detail::expand32(m); }
    static mask pred_bits(pred p) { return static_cast<mask>(_mm256_movemask_epi8(p)); }
    static pred pred_xor(pred a, pred b) { return _mm256_xor_si256(a, b); }
    static pred pred_or(pred a, pred b) { return _mm256_or_si256(a, b); }
    static void store_pair_p(bitpair* p, pred sel, pred sgn) {
        const uint64_t w =
            static_cast<uint64_t>(pred_bits(sel)) |
            (static_cast<uint64_t>(pred_bits(sgn)) << 32);
        std::memcpy(p, &w, sizeof w);
    }

    // The row iteration's operations (row_iteration.hpp). Magnitudes compare as unsigned numbers.
    static v incoming(v a, v b) { return _mm256_subs_epi8(a, b); }
    static v sum(v a, v b) { return _mm256_adds_epi8(a, b); }
    static v wrapping_sub(v a, v b) { return _mm256_sub_epi8(a, b); }
    static v least_magnitude(v a, v b) { return _mm256_min_epu8(a, b); }
    static v greatest_magnitude(v a, v b) { return _mm256_max_epu8(a, b); }
    // 0 <= lo <= hi, so the greater of lo and the masked hi is the choice.
    static v pick_p(pred p, v lo, v hi) { return _mm256_max_epi8(lo, _mm256_and_si256(p, hi)); }
    static v with_sign_p(pred p, v magnitude) { return negate_where_p(p, magnitude); }
    static v zero_where_p(pred p, v x) { return _mm256_andnot_si256(p, x); }
 private:
    // Saturating repack of two int16 vectors (low half, high half) into one
    // int8 vector in lane order. Each half is packed on its own by a 128-bit
    // pack, which keeps the order that the 256-bit one would interleave, and
    // the two results are joined.
    static v repack(__m256i ra, __m256i rb) {
        const __m128i pa = _mm_packs_epi16(_mm256_castsi256_si128(ra),
                                           _mm256_extracti128_si256(ra, 1));
        const __m128i pb = _mm_packs_epi16(_mm256_castsi256_si128(rb),
                                           _mm256_extracti128_si256(rb, 1));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(pa), pb, 1);
    }
};

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_BP_SIMD_AVX2
#endif  // LDPC_DECODERS_BP_CPU_SIMD_SIMD_LANES_AVX2_HPP
