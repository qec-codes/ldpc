// layered_single_i8_avx512.hpp
//
// One serial-horizontal min-sum round of an int8 member of the ensemble,
// AVX-512, with sixteen edges of a check row in the lanes.
//
// - The result must equal layered_iteration_dense<int8_t, TRANSFORM, STICKY>
//   byte for byte; the reasons are above the round.
// - The posterior is held as int32, because AVX-512 cannot gather bytes. Every
//   intermediate then fits, and a saturating step is an exact min/max pair. The
//   messages stay int8 and are widened on load.
// - Rows of one edge, and rows shorter than kVectorRowFloor, run the scalar
//   body. The round returns the number of rows that ran in vectors, so that a
//   test can see whether the vector body ran.
//
// Only simd_executor_avx512.cpp may include it. simd_executor_dispatch.cpp
// checks the flags that the unit is compiled with (-mavx512f -mavx512bw
// -mavx512dq -mavx512vl) and the backend cap.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX512_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX512_HPP

#include "bp_simd_engine.hpp"

#if defined(LDPC_BP_SIMD_AVX512)

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

namespace ldpc {
namespace bpsimd {

namespace {

// Below this degree the scalar row body wins: one masked block cannot amortise
// the per-row merge. Sixteen is one full vector.
constexpr int kVectorRowFloor = 16;
// From this degree a row copies its posteriors with scalar loads.
//
// Copying is faster than vpgatherdd there. A shorter row gathers, because a
// vector load right after scalar stores has to wait for them. The floor is set
// on Zen 5.
constexpr int kRowCopyFloor = 40;

// The messages are int8 in memory and dwords in the registers.
inline __m512i widen_cb_avx512(__mmask16 lanes, const int8_t* cb) {
    return _mm512_cvtepi8_epi32(_mm_maskz_loadu_epi8(lanes, cb));
}
inline __m512i widen_cb_avx512(const int8_t* cb) {
    return _mm512_cvtepi8_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(cb)));
}
// Narrows the signed message to T once, so that the value stored into `cb` and
// the value added to the posterior are the same. Every emitted magnitude is
// bounded by mag_max, so nothing is lost.
inline __m512i narrow_store_cb_avx512(int8_t* cb, __mmask16 lanes, __m512i g) {
    const __m128i packed = _mm512_cvtepi32_epi8(g);
    _mm_mask_storeu_epi8(cb, lanes, packed);
    return _mm512_cvtepi8_epi32(packed);
}
inline __m512i narrow_store_cb_avx512(int8_t* cb, __m512i g) {
    const __m128i packed = _mm512_cvtepi32_epi8(g);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(cb), packed);
    return _mm512_cvtepi8_epi32(packed);
}

// `scale_mag` of the offset magnitude, in dwords, with `vq` the Q0.15 factor
// (32768 for the identity sentinel, which this form then leaves unchanged).
// A factor below 65536 keeps the product of an int16 magnitude inside a dword.
inline __m512i transform_mag_avx512(__m512i c, __m512i voff, __m512i vq) {
    c = _mm512_max_epi32(_mm512_sub_epi32(c, voff), _mm512_setzero_si512());
    return _mm512_srai_epi32(
        _mm512_add_epi32(_mm512_mullo_epi32(c, vq),
                         _mm512_set1_epi32(1 << 14)),
        15);
}

// The two-minima merge of the sixteen lane pairs, as a butterfly: after the
// four steps every lane holds the merge of all sixteen.
inline void i8_hmerge_two_minima(__m512i& m1v, __m512i& m2v) {
    const auto step = [&](__m512i b1, __m512i b2) {
        const __m512i n2 = _mm512_min_epi32(_mm512_max_epi32(m1v, b1),
                                            _mm512_min_epi32(m2v, b2));
        m1v = _mm512_min_epi32(m1v, b1);
        m2v = n2;
    };
    step(_mm512_shuffle_i64x2(m1v, m1v, 0x4E), _mm512_shuffle_i64x2(m2v, m2v, 0x4E));
    step(_mm512_shuffle_i64x2(m1v, m1v, 0xB1), _mm512_shuffle_i64x2(m2v, m2v, 0xB1));
    step(_mm512_shuffle_epi32(m1v, _MM_PERM_BADC), _mm512_shuffle_epi32(m2v, _MM_PERM_BADC));
    step(_mm512_shuffle_epi32(m1v, _MM_PERM_CDAB), _mm512_shuffle_epi32(m2v, _MM_PERM_CDAB));
}

// One layered iteration over the edges of each row, with the posterior staged
// as int32 in `dl32`.
//
// Why the result is that of the scalar code. All values are integers in
// [-mag_max, mag_max], so an int32 lane holds every intermediate, and only the
// reordering needs an argument:
//
// - The two minima. Each lane keeps the two smallest magnitudes that it saw,
//   seeded at mag_max, and the lanes merge pairwise by M1 = min(a1, b1), M2 =
//   min(max(a1, b1), min(a2, b2)): the two smallest of both with multiplicity,
//   in any order.
// - An unused lane is given the message +mag_max. The minima start at mag_max
//   and only fall, so it changes neither, and `m <= 0` is false, so it adds
//   nothing to the parity.
// - The parity is an XOR of one bit an edge.
// - A row names each column once. The second pass may therefore reuse `row_dl`,
//   and the posterior stores do not conflict. They are sixteen scalar stores,
//   because vpscatterdd costs more.
// - The clamp of `m` is left out in both passes. A magnitude above mag_max
//   moves neither minimum; in the second pass it differs from m1 unless m1 is
//   mag_max, and then both constants are the same value. The clamp would not
//   change the sign or a zero.
// - c1 and c2 stay in vectors. transform_mag_avx512 is scale_mag in dwords, and
//   the narrowing to int8 happens with the sign, in narrow_store_cb_avx512; it is
//   exact, since |c1| and |c2| are at most mag_max.
// - An edge takes c1 where its magnitude equals m1, so all tied edges send the
//   same.
// - STICKY tests the current posterior before the update, and a frozen lane
//   writes its own value back. The message is written either way, as in the
//   scalar code.
// - INITIAL is a shot's first round: every old message is 0 and is not loaded,
//   and the round writes every slot.
// - A row of one edge sends the quantised bound of 100 LLR.
template <bool TRANSFORM, bool STICKY, bool INITIAL>
uint64_t layered_iteration_int_avx512(const int* csr_ptr, const int* csr_ind,
                                 int check_count, const uint8_t* synd,
                                 int32_t* dl32, int8_t* cb, int8_t offset_q,
                                 int32_t norm_q15, double norm_f, int8_t mag_max,
                                 int frac_bits, int8_t post_max,
                                 int32_t* row_dl) {
    const int hi = static_cast<int>(mag_max);
    const int pmax =
        post_max == int8_t{0} ? hi : static_cast<int>(post_max);
    const __m512i vhi = _mm512_set1_epi32(hi);
    const __m512i vphi = _mm512_set1_epi32(pmax);
    const __m512i vplo = _mm512_set1_epi32(-pmax);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i voff = _mm512_set1_epi32(static_cast<int>(offset_q));
    const __m512i vq = _mm512_set1_epi32(norm_q15 == 0 ? 32768 : norm_q15);
    // The gather's all-lanes mask comes from a general register. Left a
    // constant it becomes `kxnorw`, which reads its mask register: on a short
    // row that ties the gather to the last compare of the row before and
    // serialises rows that would otherwise overlap.
    unsigned int all_lanes = 0xFFFFU;
    __asm__("" : "+r"(all_lanes));
    uint64_t vectorized = 0;

    for (int r = 0; r < check_count; ++r) {
        const int start = csr_ptr[r];
        const int end = csr_ptr[r + 1];
        const int degree = end - start;
        if (degree == 1) {
            const int k = start;
            const size_t col = static_cast<size_t>(csr_ind[k]);
            const int old =
                INITIAL ? 0 : static_cast<int>(cb[static_cast<size_t>(k)]);
            int8_t g = LaneTraits<int8_t>::degree_one_mag(mag_max, frac_bits);
            if constexpr (TRANSFORM) {
                g = static_cast<int8_t>(
                    std::max(static_cast<int8_t>(g - offset_q), int8_t{0}));
                g = scale_mag<int8_t>(g, norm_q15, norm_f);
            }
            if (synd[r] != 0) g = static_cast<int8_t>(-g);
            cb[static_cast<size_t>(k)] = g;
            const int current = dl32[col];
            const bool frozen =
                STICKY && (current >= pmax || current <= -pmax);
            if (!frozen) {
                const int updated = current + static_cast<int>(g) - old;
                dl32[col] = updated > pmax ? pmax
                                           : (updated < -pmax ? -pmax
                                                              : updated);
            }
            continue;
        }
        if (degree < kVectorRowFloor) {
            // The scalar body, byte for byte what layered_iteration_dense runs.
            int m1 = hi;
            int m2 = hi;
            bool parity = synd[r] != 0;
            for (int k = start; k < end; ++k) {
                int m = dl32[static_cast<size_t>(csr_ind[k])] -
                        (INITIAL ? 0
                                 : static_cast<int>(cb[static_cast<size_t>(k)]));
                m = m > hi ? hi : (m < -hi ? -hi : m);
                const int av = m < 0 ? -m : m;
                const int upper = av > m1 ? av : m1;
                m2 = m2 < upper ? m2 : upper;
                m1 = m1 < av ? m1 : av;
                parity ^= (m <= 0);
            }
            int8_t c1 = static_cast<int8_t>(m2);
            int8_t c2 = static_cast<int8_t>(m1);
            if constexpr (TRANSFORM) {
                c1 = std::max(static_cast<int8_t>(c1 - offset_q), int8_t{0});
                c2 = std::max(static_cast<int8_t>(c2 - offset_q), int8_t{0});
                c1 = scale_mag<int8_t>(c1, norm_q15, norm_f);
                c2 = scale_mag<int8_t>(c2, norm_q15, norm_f);
            }
            for (int k = start; k < end; ++k) {
                const size_t col = static_cast<size_t>(csr_ind[k]);
                const int old =
                    INITIAL ? 0 : static_cast<int>(cb[static_cast<size_t>(k)]);
                int inc = dl32[col] - old;
                inc = inc > hi ? hi : (inc < -hi ? -hi : inc);
                const int av = inc < 0 ? -inc : inc;
                int8_t g = (av == m1) ? c1 : c2;
                if (parity != (inc <= 0)) g = static_cast<int8_t>(-g);
                cb[static_cast<size_t>(k)] = g;
                const int current = dl32[col];
                const bool frozen =
                    STICKY && (current >= pmax || current <= -pmax);
                if (!frozen) {
                    const int updated = current + static_cast<int>(g) - old;
                    dl32[col] = updated > pmax
                                    ? pmax
                                    : (updated < -pmax ? -pmax : updated);
                }
            }
            continue;
        }

        ++vectorized;
        const int* const columns = csr_ind + start;
        int8_t* const row_cb = cb + start;
        const int full = degree & ~15;
        const int tail = degree - full;
        const __mmask16 lanes = static_cast<__mmask16>((1U << tail) - 1U);
        const bool copied = degree >= kRowCopyFloor;
        if (copied) {
            for (int k = 0; k < degree; ++k) {
                row_dl[k] = dl32[static_cast<size_t>(columns[k])];
            }
        }

        // ---- pass one: the two minima and the row parity -------------------
        __m512i m1v = vhi;
        __m512i m2v = vhi;
        unsigned int negatives = 0;
        const auto fold = [&](__m512i x) {
            const __m512i av = _mm512_abs_epi32(x);
            m2v = _mm512_min_epi32(m2v, _mm512_max_epi32(av, m1v));
            m1v = _mm512_min_epi32(m1v, av);
            negatives ^= static_cast<unsigned int>(
                _mm512_cmple_epi32_mask(x, vzero));
        };
        // Inactive lanes carry +mag_max: neutral for both accumulators and
        // for the parity, as stated above the function.
        const auto fold_masked = [&](__mmask16 block, __m512i dlv, int j) {
            const __m512i x =
                INITIAL ? dlv
                        : _mm512_sub_epi32(
                              dlv, widen_cb_avx512(block, row_cb + j));
            fold(_mm512_mask_blend_epi32(block, vhi, x));
        };
        if (copied) {
            for (int j = 0; j < full; j += 16) {
                const __m512i dlv = _mm512_loadu_si512(row_dl + j);
                fold(INITIAL
                         ? dlv
                         : _mm512_sub_epi32(dlv, widen_cb_avx512(row_cb + j)));
            }
            if (tail != 0) {
                fold_masked(lanes,
                            _mm512_maskz_loadu_epi32(lanes, row_dl + full),
                            full);
            }
        } else {
            for (int j = 0; j < degree;) {
                const int remaining = degree - j;
                const __mmask16 block =
                    remaining >= 16
                        ? static_cast<__mmask16>(all_lanes)
                        : static_cast<__mmask16>((1U << remaining) - 1U);
                const __m512i idx =
                    _mm512_maskz_loadu_epi32(block, columns + j);
                // GCC's -O0 intrinsic boundary converts the unsigned lane mask
                // to signed short; both carry the same 16 mask bits.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
                const __m512i dlv = _mm512_mask_i32gather_epi32(
                    vzero, block, idx, dl32, 4);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
                _mm512_storeu_si512(row_dl + j, dlv);
                fold_masked(block, dlv, j);
                j += std::min(remaining, 16);
            }
        }
        i8_hmerge_two_minima(m1v, m2v);
        const bool parity =
            (synd[r] != 0) ^ ((__builtin_popcount(negatives) & 1) != 0);

        __m512i vc1 = m2v;
        __m512i vc2 = m1v;
        if constexpr (TRANSFORM) {
            vc1 = transform_mag_avx512(vc1, voff, vq);
            vc2 = transform_mag_avx512(vc2, voff, vq);
        }

        // ---- pass two: emit, and the guarded posterior update --------------
        const __mmask16 flip_all =
            parity ? static_cast<__mmask16>(0xFFFFU) : static_cast<__mmask16>(0U);
        // The signed emitted message of one block, before its narrowing.
        const auto emit = [&](__m512i x) {
            // Value-select, exactly as the reference: under a tie m2 == m1 so
            // every tied edge emits the same magnitude.
            const __m512i g = _mm512_mask_blend_epi32(
                _mm512_cmpeq_epi32_mask(_mm512_abs_epi32(x), m1v), vc2, vc1);
            // `parity != (x <= 0)` per lane.
            const __mmask16 flip = static_cast<__mmask16>(
                _mm512_cmple_epi32_mask(x, vzero) ^ flip_all);
            return _mm512_mask_sub_epi32(g, flip, vzero, g);
        };
        const auto update = [&](__m512i dlv, __m512i x, __m512i g) {
            const __m512i updated = _mm512_min_epi32(
                _mm512_max_epi32(_mm512_add_epi32(x, g), vplo), vphi);
            if constexpr (STICKY) {
                // Frozen on the current posterior, tested before the update:
                // a frozen lane stores its own value back.
                const __mmask16 frozen = _mm512_cmpge_epi32_mask(
                    _mm512_abs_epi32(dlv), vphi);
                return _mm512_mask_blend_epi32(frozen, updated, dlv);
            } else {
                return updated;
            }
        };
        alignas(64) int32_t staged[16];
        for (int j = 0; j < full; j += 16) {
            const __m512i dlv = _mm512_loadu_si512(row_dl + j);
            const __m512i x =
                INITIAL ? dlv
                        : _mm512_sub_epi32(dlv, widen_cb_avx512(row_cb + j));
            // Narrowed once; see narrow_store_cb_avx512.
            const __m512i g = narrow_store_cb_avx512(row_cb + j, emit(x));
            _mm512_store_si512(reinterpret_cast<__m512i*>(staged),
                               update(dlv, x, g));
            for (int lane = 0; lane < 16; ++lane) {
                dl32[static_cast<size_t>(columns[j + lane])] = staged[lane];
            }
        }
        if (tail != 0) {
            const __m512i dlv = _mm512_maskz_loadu_epi32(lanes, row_dl + full);
            const __m512i x =
                INITIAL ? dlv
                        : _mm512_sub_epi32(
                              dlv, widen_cb_avx512(lanes, row_cb + full));
            const __m512i g =
                narrow_store_cb_avx512(row_cb + full, lanes, emit(x));
            _mm512_store_si512(reinterpret_cast<__m512i*>(staged),
                               update(dlv, x, g));
            for (int lane = 0; lane < tail; ++lane) {
                dl32[static_cast<size_t>(columns[full + lane])] = staged[lane];
            }
        }
    }
    return vectorized;
}

// The four compile-time arms, each at the member's first round
// (RoundArgsI8::initial) or a later one.
template <bool INITIAL>
uint64_t layered_iteration_i8_avx512_arm(const RoundArgsI8& a) {
    if (a.transform) {
        if (a.sticky) {
            return layered_iteration_int_avx512<true, true, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, a.row_dl);
        } else {
            return layered_iteration_int_avx512<true, false, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, a.row_dl);
        }
    } else if (a.sticky) {
        return layered_iteration_int_avx512<false, true, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, a.row_dl);
    } else {
        return layered_iteration_int_avx512<false, false, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, a.row_dl);
    }
}

}  // namespace

uint64_t layered_iteration_i8_avx512(const RoundArgsI8& a) {
    return a.initial ? layered_iteration_i8_avx512_arm<true>(a)
                     : layered_iteration_i8_avx512_arm<false>(a);
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_BP_SIMD_AVX512

#endif  // LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX512_HPP
