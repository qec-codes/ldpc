// layered_single_i8_avx2.hpp
//
// One serial-horizontal min-sum round of an int8 member of the ensemble, AVX2,
// with eight edges of a check row in the lanes. It is
// layered_single_i8_avx512.hpp for processes limited to 256-bit registers, and
// the reasons given there why the result equals the scalar code hold here too.
//
// - The posterior is held as int32, because AVX2 cannot gather bytes. Every
//   intermediate then fits, and a saturating step is an exact min/max pair.
// - AVX2 has no masked byte load, so only full blocks of eight run in vectors
//   and the rest of a row runs the scalar body. The minima and the parity do
//   not depend on how a row is cut.
// - AVX2 has no scatter, so a posterior block is written with eight scalar
//   stores. A row names each column once, so they do not conflict.
//
// Only simd_executor_avx2.cpp may include it. simd_executor_dispatch.cpp checks
// the flags that the unit is compiled with (-mavx2 -mfma -mbmi2) and the backend
// cap.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX2_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX2_HPP

#if !defined(LDPC_SIMD_ISA_AVX2)
#error "layered_single_i8_avx2.hpp must only be compiled into the AVX2 TU"
#endif

#include "bp_simd_engine.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

namespace ldpc {
namespace bpsimd {

namespace {

// Below this degree the scalar row body wins: one block cannot amortise the
// gather's address setup. Eight is one full vector.
constexpr int kI8Avx2VectorRowFloor = 8;
// From this degree a row copies its posteriors with scalar loads.
//
// Copying is faster than vpgatherdd there. A shorter row gathers, because a
// vector load right after scalar stores has to wait for them. The floor is set
// on Zen 5.
constexpr int kI8Avx2RowCopyFloor = 32;

// The two-minima merge of the eight lane pairs: the wide sibling's butterfly
// at eight lanes (lane i with i^4, i^2, i^1); every lane ends holding the
// merge of all eight.
inline void i8_hmerge_two_minima_avx2(__m256i m1v, __m256i m2v, int& m1,
                                      int& m2) {
    const auto step = [&](__m256i b1, __m256i b2) {
        const __m256i n2 = _mm256_min_epi32(_mm256_max_epi32(m1v, b1),
                                            _mm256_min_epi32(m2v, b2));
        m1v = _mm256_min_epi32(m1v, b1);
        m2v = n2;
    };
    step(_mm256_permute2x128_si256(m1v, m1v, 0x01),
         _mm256_permute2x128_si256(m2v, m2v, 0x01));
    step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(1, 0, 3, 2)),
         _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(1, 0, 3, 2)));
    step(_mm256_shuffle_epi32(m1v, _MM_SHUFFLE(2, 3, 0, 1)),
         _mm256_shuffle_epi32(m2v, _MM_SHUFFLE(2, 3, 0, 1)));
    m1 = _mm256_cvtsi256_si32(m1v);
    m2 = _mm256_cvtsi256_si32(m2v);
}

// Dword lanes to bytes: pick byte 0 of each dword within each 128-bit half,
// then bring the two half-results together. The truncation is the narrowing
// the reference performs (`static_cast<int8_t>`) and it loses nothing
// here, because every emitted magnitude is bounded by mag_max <= 127. Callers
// must still use the packed value wherever the
// reference uses `g`, so the two never diverge.
inline __m128i i8_pack_low_bytes(__m256i g) {
    const __m256i pick = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i bytes = _mm256_shuffle_epi8(g, pick);
    const __m256i merged = _mm256_permutevar8x32_epi32(
        bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    return _mm256_castsi256_si128(merged);
}

// The messages are int8 in memory and dwords in the registers. The narrowing is
// done once, so that the value stored into `cb` and the value folded into the
// posterior are the same, and a vector block agrees with the scalar tail after
// it, which negates in int8 already.
inline __m256i widen_cb_avx2(const int8_t* cb) {
    return _mm256_cvtepi8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(cb)));
}
inline __m256i narrow_store_cb_avx2(int8_t* cb, __m256i g) {
    const __m128i packed = i8_pack_low_bytes(g);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(cb), packed);
    return _mm256_cvtepi8_epi32(packed);
}

// One layered iteration over the edges of each row, with the posterior staged as
// int32 in `dl32`. The scalar branches are byte for byte the wide sibling's,
// which are byte for byte layered_iteration_dense's.
template <bool TRANSFORM, bool STICKY, bool INITIAL>
uint64_t layered_iteration_int_avx2(const int* csr_ptr, const int* csr_ind,
                               int check_count, const uint8_t* synd,
                               int32_t* dl32, int8_t* cb, int8_t offset_q,
                               int32_t norm_q15, double norm_f, int8_t mag_max,
                               int frac_bits, int8_t post_max, int32_t* row_dl) {
    const int hi = static_cast<int>(mag_max);
    const int pmax =
        post_max == int8_t{0} ? hi : static_cast<int>(post_max);
    const __m256i vhi = _mm256_set1_epi32(hi);
    const __m256i vlo = _mm256_set1_epi32(-hi);
    const __m256i vphi = _mm256_set1_epi32(pmax);
    const __m256i vplo = _mm256_set1_epi32(-pmax);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vones = _mm256_set1_epi32(-1);
    alignas(32) int32_t stage[8];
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
        if (degree < kI8Avx2VectorRowFloor) {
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
        // ---- pass one: the two minima and the row parity -------------------
        // Full blocks only; the remainder joins through the scalar tail after
        // the merge. Same multiset, same pair, same parity (banner).
        __m256i m1v = vhi;
        __m256i m2v = vhi;
        unsigned int pmask = 0;
        // Copied for both passes; nothing writes it in between because a row
        // names each column once.
        const bool copied = degree >= kI8Avx2RowCopyFloor;
        if (copied) {
            const int full = degree & ~7;
            for (int k = 0; k < full; ++k) {
                row_dl[k] = dl32[static_cast<size_t>(csr_ind[start + k])];
            }
        }
        int j = 0;
        const auto fold = [&](__m256i dlv, int at) {
            const __m256i cbv =
                INITIAL ? vzero : widen_cb_avx2(cb + start + at);
            __m256i m = _mm256_sub_epi32(dlv, cbv);
            m = _mm256_min_epi32(_mm256_max_epi32(m, vlo), vhi);
            const __m256i av = _mm256_abs_epi32(m);
            m2v = _mm256_min_epi32(m2v, _mm256_max_epi32(av, m1v));
            m1v = _mm256_min_epi32(m1v, av);
            // `m <= 0` == not `m > 0`; XOR-accumulated, one popcount at the
            // merge (parity is linear over GF(2)).
            const unsigned int positive =
                static_cast<unsigned int>(_mm256_movemask_ps(
                    _mm256_castsi256_ps(_mm256_cmpgt_epi32(m, vzero))));
            pmask ^= (~positive) & 0xFFU;
        };
        if (copied) {
            for (; ::ldpc::bp_simd::full_row_block(j, degree, 8); j += 8) {
                fold(_mm256_loadu_si256(
                         reinterpret_cast<const __m256i*>(row_dl + j)),
                     j);
            }
        } else {
            for (; ::ldpc::bp_simd::full_row_block(j, degree, 8); j += 8) {
                const __m256i idx = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(csr_ind + start + j));
                // A zero source: the gather merges into its destination, and
                // a stale one would tie a short row to the row before.
                const __m256i dlv = _mm256_mask_i32gather_epi32(
                    vzero, dl32, idx, _mm256_set1_epi32(-1), 4);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row_dl + j),
                                    dlv);
                fold(dlv, j);
            }
        }
        int m1 = 0;
        int m2 = 0;
        i8_hmerge_two_minima_avx2(m1v, m2v, m1, m2);
        bool parity = (synd[r] != 0) ^
                      ((__builtin_popcount(pmask) & 1) != 0);
        for (int k = start + j; k < end; ++k) {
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

        // ---- pass two: emit, and the guarded posterior update --------------
        const __m256i vm1 = _mm256_set1_epi32(m1);
        const __m256i vc1 = _mm256_set1_epi32(static_cast<int>(c1));
        const __m256i vc2 = _mm256_set1_epi32(static_cast<int>(c2));
        int e = 0;
        for (; ::ldpc::bp_simd::full_row_block(e, degree, 8); e += 8) {
            const int* const ip = csr_ind + start + e;
            const __m256i dlv = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(row_dl + e));
            const __m256i cbv =
                INITIAL ? vzero : widen_cb_avx2(cb + start + e);
            __m256i inc = _mm256_sub_epi32(dlv, cbv);
            inc = _mm256_min_epi32(_mm256_max_epi32(inc, vlo), vhi);
            const __m256i av = _mm256_abs_epi32(inc);
            // Value-select, exactly as the reference: under a tie m2 == m1 so
            // every tied edge emits the same magnitude.
            __m256i g = _mm256_blendv_epi8(
                vc2, vc1, _mm256_cmpeq_epi32(av, vm1));
            // `parity != (inc <= 0)` per lane: with `positive = inc > 0`,
            // that is `positive` when parity is set and `!positive` when not.
            const __m256i positive = _mm256_cmpgt_epi32(inc, vzero);
            const __m256i flip =
                parity ? positive : _mm256_xor_si256(positive, vones);
            g = _mm256_blendv_epi8(g, _mm256_sub_epi32(vzero, g), flip);
            // Narrowed once; see narrow_store_cb_avx2.
            g = narrow_store_cb_avx2(cb + start + e, g);
            __m256i updated =
                _mm256_add_epi32(_mm256_sub_epi32(dlv, cbv), g);
            updated = _mm256_min_epi32(_mm256_max_epi32(updated, vplo), vphi);
            if constexpr (STICKY) {
                // Frozen on the current posterior, tested before the update:
                // a frozen lane stores back the value pass one gathered (the
                // current posterior, since a row names each column once), as
                // the wide sibling's blend does, so the stores carry no branch.
                const __m256i unfrozen =
                    _mm256_cmpgt_epi32(vphi, _mm256_abs_epi32(dlv));
                updated = _mm256_blendv_epi8(dlv, updated, unfrozen);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(stage), updated);
            dl32[static_cast<size_t>(ip[0])] = stage[0];
            dl32[static_cast<size_t>(ip[1])] = stage[1];
            dl32[static_cast<size_t>(ip[2])] = stage[2];
            dl32[static_cast<size_t>(ip[3])] = stage[3];
            dl32[static_cast<size_t>(ip[4])] = stage[4];
            dl32[static_cast<size_t>(ip[5])] = stage[5];
            dl32[static_cast<size_t>(ip[6])] = stage[6];
            dl32[static_cast<size_t>(ip[7])] = stage[7];
        }
        for (int k = start + e; k < end; ++k) {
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
    }
    return vectorized;
}

// The four compile-time arms, each at the member's first round
// (RoundArgsI8::initial) or a later one.
template <bool INITIAL>
uint64_t layered_iteration_i8_avx2_arm(const RoundArgsI8& a) {
    if (a.transform) {
        if (a.sticky) {
            return layered_iteration_int_avx2<true, true, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, a.row_dl);
        } else {
            return layered_iteration_int_avx2<true, false, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, a.row_dl);
        }
    } else if (a.sticky) {
        return layered_iteration_int_avx2<false, true, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, a.row_dl);
    } else {
        return layered_iteration_int_avx2<false, false, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, a.row_dl);
    }
}

}  // namespace

uint64_t layered_iteration_i8_avx2(const RoundArgsI8& a) {
    return a.initial ? layered_iteration_i8_avx2_arm<true>(a)
                     : layered_iteration_i8_avx2_arm<false>(a);
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_AVX2_HPP
