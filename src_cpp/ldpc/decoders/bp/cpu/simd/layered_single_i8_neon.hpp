// layered_single_i8_neon.hpp
//
// One serial-horizontal min-sum round of an int8 member of the ensemble, NEON,
// with sixteen edges of a check row in the lanes. layered_single_i8_avx2.hpp
// and layered_single_i8_avx512.hpp are the x86 versions.
//
// - The result must equal layered_iteration_dense<int8_t> byte for byte; the
//   reasons are above the iteration.
// - A row whose length is not a multiple of sixteen still runs in vectors: the
//   lanes without an edge are filled with values that change nothing. Only rows
//   shorter than kI8NeonVectorRowFloor run the scalar body.
//
// Only simd_executor_neon.cpp may include it. Every AArch64 CPU has NEON; the
// backend cap is applied before this kernel is chosen.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_NEON_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_NEON_HPP

#if !defined(LDPC_SIMD_ISA_NEON)
#error "layered_single_i8_neon.hpp must only be compiled into the NEON TU"
#endif

#include "bp_simd_engine.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ldpc {
namespace bpsimd {

namespace {

constexpr int kI8NeonWidth = 16;

// Below this degree the scalar row body wins: a block's fixed cost (sixteen
// lane loads, the merge) is not amortised. Rows of four to fifteen edges run
// one (underfilled) vector block.
constexpr int kI8NeonVectorRowFloor = 4;

inline unsigned i8_movemask16(uint8x16_t compare) {
    const int8x16_t shifts = {0, 1, 2, 3, 4, 5, 6, 7,
                              0, 1, 2, 3, 4, 5, 6, 7};
    const uint8x16_t placed = vshlq_u8(vshrq_n_u8(compare, 7), shifts);
    return static_cast<unsigned>(vaddv_u8(vget_low_u8(placed))) |
           (static_cast<unsigned>(vaddv_u8(vget_high_u8(placed))) << 8U);
}

// Lane i is all-ones when i < valid.
inline uint8x16_t i8_valid_lanes(int valid) {
    const uint8x16_t index = {0, 1, 2, 3, 4, 5, 6, 7,
                              8, 9, 10, 11, 12, 13, 14, 15};
    return vcltq_u8(index, vdupq_n_u8(static_cast<uint8_t>(valid)));
}

inline int32x4_t i8_gather4_s32(const int32_t* dl, const int* idx) {
    int32x4_t v = vld1q_dup_s32(dl + idx[0]);
    v = vld1q_lane_s32(dl + idx[1], v, 1);
    v = vld1q_lane_s32(dl + idx[2], v, 2);
    v = vld1q_lane_s32(dl + idx[3], v, 3);
    return v;
}

// The staged int32 posterior, narrowed: exact, every value within +-127.
inline int8x16_t i8_gather16(const int32_t* dl, const int* idx) {
    const int16x4_t n0 = vmovn_s32(i8_gather4_s32(dl, idx));
    const int16x4_t n1 = vmovn_s32(i8_gather4_s32(dl, idx + 4));
    const int16x4_t n2 = vmovn_s32(i8_gather4_s32(dl, idx + 8));
    const int16x4_t n3 = vmovn_s32(i8_gather4_s32(dl, idx + 12));
    return vcombine_s8(vmovn_s16(vcombine_s16(n0, n1)),
                       vmovn_s16(vcombine_s16(n2, n3)));
}

// Scatter the live, valid lanes of an updated posterior block. There is no
// scatter instruction and the STICKY freeze is a per-lane store suppression,
// so this is the one place the block turns into scalar stores.
inline void i8_scatter_lanes(int32_t* dl, const int* idx, int8x16_t updated,
                             unsigned live, int valid) {
    alignas(16) int8_t staged[16];
    vst1q_s8(staged, updated);
    for (int lane = 0; lane < valid; ++lane) {
        if ((live >> lane) & 1U) {
            dl[static_cast<size_t>(idx[lane])] =
                static_cast<int32_t>(staged[lane]);
        }
    }
}

// The two smallest of the union of the lanes' (a1 <= a2) pairs. The smallest
// is the smallest a1; the second smallest is the smaller of the smallest a2
// and the second-smallest a1, and is the smallest a1 itself when that value
// occurs in two lanes.
inline void i8_merge_two_minima(int8x16_t m1v, int8x16_t m2v, int8_t vhi_s,
                                int& m1, int& m2) {
    const int8_t lowest = vminvq_s8(m1v);
    const uint8x16_t ties = vceqq_s8(m1v, vdupq_n_s8(lowest));
    m1 = lowest;
    if (__builtin_popcount(i8_movemask16(ties)) >= 2) {
        m2 = lowest;
        return;
    }
    const int8_t rest = vminvq_s8(vbslq_s8(ties, vdupq_n_s8(vhi_s), m1v));
    const int8_t second = vminvq_s8(m2v);
    m2 = rest < second ? rest : second;
}

// One layered iteration, int8 lane, sixteen edges of each row per register
// with underfilled final blocks. The scalar branches are byte for byte the
// x86 siblings', which are byte for byte layered_iteration_dense's. INITIAL is a
// shot's first round: every old message is taken as 0 without loading `cb`.
//
// Why the vector rows equal layered_iteration_dense<int8_t>:
//
// - A lane without an edge gets the message +mag_max after the clamp. That is
//   the value both minima start from and has no parity, so it changes neither;
//   its check-to-bit byte is not stored and its posterior is not written.
//   Minima and parity do not depend on how a row is cut, so a partial block
//   gives those of the row's own edges.
// - The message is clamp(dl - cb) to +-mag_max, at most 127. A saturating int8
//   subtraction clamps to [-128, 127] first, and the second clamp lies inside
//   that range. The increment of the second pass is the same. |m| never meets
//   -128.
// - The posterior update `current + g - old` is not clamped in between by the
//   scalar code, and saturating in int8 would change it (128 - 127 is 1, not
//   0). It is widened to int16, clamped to +-pmax and narrowed, which is exact.
// - g lies in [0, mag_max], so -g exists in int8.
// - The posterior is int32, and every value lies within +-127, so narrowing and
//   widening are exact.
template <bool TRANSFORM, bool STICKY, bool INITIAL>
uint64_t layered_iteration_body_i8_neon(const int* csr_ptr, const int* csr_ind,
                               int check_count, const uint8_t* synd, int32_t* dl,
                               int8_t* cb, int8_t offset_q, int32_t norm_q15,
                               double norm_f, int8_t mag_max, int frac_bits,
                               int8_t post_max, int8_t* row_cache) {
    const int hi = static_cast<int>(mag_max);
    const int pmax =
        post_max == int8_t{0} ? hi : static_cast<int>(post_max);
    const int8x16_t vhi = vdupq_n_s8(mag_max);
    const int8x16_t vlo = vdupq_n_s8(static_cast<int8_t>(-hi));
    const int8x16_t vzero = vdupq_n_s8(0);
    const int8x16_t vphi8 = vdupq_n_s8(static_cast<int8_t>(pmax));
    const int16x8_t vphi16 = vdupq_n_s16(static_cast<int16_t>(pmax));
    const int16x8_t vplo16 = vdupq_n_s16(static_cast<int16_t>(-pmax));
    alignas(16) int index_buffer[kI8NeonWidth];
    alignas(16) int8_t byte_buffer[kI8NeonWidth];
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
            const int current = static_cast<int>(dl[col]);
            const bool frozen =
                STICKY && (current >= pmax || current <= -pmax);
            if (!frozen) {
                const int updated = current + static_cast<int>(g) - old;
                dl[col] = static_cast<int32_t>(
                    updated > pmax ? pmax
                                   : (updated < -pmax ? -pmax : updated));
            }
            continue;
        }
        if (degree < kI8NeonVectorRowFloor) {
            // The scalar body, byte for byte what layered_iteration_dense runs.
            int m1 = hi;
            int m2 = hi;
            bool parity = synd[r] != 0;
            for (int k = start; k < end; ++k) {
                int m = static_cast<int>(dl[static_cast<size_t>(csr_ind[k])]) -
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
                const int current = static_cast<int>(dl[col]);
                int inc = current - old;
                inc = inc > hi ? hi : (inc < -hi ? -hi : inc);
                const int av = inc < 0 ? -inc : inc;
                int8_t g = (av == m1) ? c1 : c2;
                if (parity != (inc <= 0)) g = static_cast<int8_t>(-g);
                cb[static_cast<size_t>(k)] = g;
                const bool frozen =
                    STICKY && (current >= pmax || current <= -pmax);
                if (!frozen) {
                    const int updated = current + static_cast<int>(g) - old;
                    dl[col] = static_cast<int32_t>(
                        updated > pmax ? pmax
                                       : (updated < -pmax ? -pmax : updated));
                }
            }
            continue;
        }

        ++vectorized;
        // ---- pass one: the two minima and the row parity -------------------
        int8x16_t m1v = vhi;
        int8x16_t m2v = vhi;
        unsigned pmask = 0;
        for (int j = 0; j < degree;) {
            const int valid = std::min(kI8NeonWidth, degree - j);
            const int* idx = csr_ind + start + j;
            int8x16_t cbv;
            if (valid < kI8NeonWidth) {
                // Pad the index block with the row's first column (a valid
                // address whose value is masked away) and the message block
                // with zeros; the padded lanes are blended to +mag_max
                // below, which is the accumulators' seed and no parity.
                for (int lane = 0; lane < kI8NeonWidth; ++lane) {
                    index_buffer[lane] = idx[lane < valid ? lane : 0];
                }
                idx = index_buffer;
                if constexpr (INITIAL) {
                    cbv = vzero;
                } else {
                    std::memset(byte_buffer, 0, sizeof(byte_buffer));
                    std::memcpy(byte_buffer, cb + start + j,
                                static_cast<size_t>(valid));
                    cbv = vld1q_s8(byte_buffer);
                }
            } else {
                cbv = INITIAL ? vzero : vld1q_s8(cb + start + j);
            }
            const int8x16_t dlv = i8_gather16(dl, idx);
            // Cached for pass two; nothing writes it in between because a
            // row names each column once.
            vst1q_s8(row_cache + j, dlv);
            int8x16_t m = vqsubq_s8(dlv, cbv);
            m = vminq_s8(vmaxq_s8(m, vlo), vhi);
            if (valid < kI8NeonWidth) {
                m = vbslq_s8(i8_valid_lanes(valid), m, vhi);
            }
            const int8x16_t av = vabsq_s8(m);
            m2v = vminq_s8(m2v, vmaxq_s8(av, m1v));
            m1v = vminq_s8(m1v, av);
            pmask ^= i8_movemask16(vcleq_s8(m, vzero));
            j += valid;
        }
        int m1 = 0;
        int m2 = 0;
        i8_merge_two_minima(m1v, m2v, mag_max, m1, m2);
        const bool parity = (synd[r] != 0) ^
                            ((__builtin_popcount(pmask) & 1) != 0);

        int8_t c1 = static_cast<int8_t>(m2);
        int8_t c2 = static_cast<int8_t>(m1);
        if constexpr (TRANSFORM) {
            c1 = std::max(static_cast<int8_t>(c1 - offset_q), int8_t{0});
            c2 = std::max(static_cast<int8_t>(c2 - offset_q), int8_t{0});
            c1 = scale_mag<int8_t>(c1, norm_q15, norm_f);
            c2 = scale_mag<int8_t>(c2, norm_q15, norm_f);
        }

        // ---- pass two: emit, and the guarded posterior update --------------
        const int8x16_t vm1 = vdupq_n_s8(static_cast<int8_t>(m1));
        const int8x16_t vc1 = vdupq_n_s8(c1);
        const int8x16_t vc2 = vdupq_n_s8(c2);
        for (int e = 0; e < degree;) {
            const int valid = std::min(kI8NeonWidth, degree - e);
            const int* const idx = csr_ind + start + e;
            const int8x16_t dlv = vld1q_s8(row_cache + e);
            int8x16_t cbv = vzero;
            if constexpr (!INITIAL) {
                if (valid < kI8NeonWidth) {
                    std::memset(byte_buffer, 0, sizeof(byte_buffer));
                    std::memcpy(byte_buffer, cb + start + e,
                                static_cast<size_t>(valid));
                    cbv = vld1q_s8(byte_buffer);
                } else {
                    cbv = vld1q_s8(cb + start + e);
                }
            }
            int8x16_t inc = vqsubq_s8(dlv, cbv);
            inc = vminq_s8(vmaxq_s8(inc, vlo), vhi);
            const int8x16_t av = vabsq_s8(inc);
            // Value-select, exactly as the reference: under a tie m2 == m1 so
            // every tied edge emits the same magnitude.
            int8x16_t g = vbslq_s8(vceqq_s8(av, vm1), vc1, vc2);
            // `parity != (inc <= 0)` per lane: with `positive = inc > 0`,
            // that is `positive` when parity is set and `!positive` when not.
            const uint8x16_t positive = vcgtq_s8(inc, vzero);
            const uint8x16_t flip = parity ? positive : vmvnq_u8(positive);
            g = vbslq_s8(flip, vreinterpretq_s8_u8(vsubq_u8(vdupq_n_u8(0), vreinterpretq_u8_s8(g))), g);
            if (valid < kI8NeonWidth) {
                vst1q_s8(byte_buffer, g);
                std::memcpy(cb + start + e, byte_buffer,
                            static_cast<size_t>(valid));
            } else {
                vst1q_s8(cb + start + e, g);
            }
            // `current + g - old`, unclamped in between, then +-pmax: int16.
            const int16x8_t lo = vminq_s16(
                vmaxq_s16(vaddq_s16(vsubq_s16(vmovl_s8(vget_low_s8(dlv)),
                                              vmovl_s8(vget_low_s8(cbv))),
                                    vmovl_s8(vget_low_s8(g))),
                          vplo16),
                vphi16);
            const int16x8_t hi16 = vminq_s16(
                vmaxq_s16(vaddq_s16(vsubq_s16(vmovl_s8(vget_high_s8(dlv)),
                                              vmovl_s8(vget_high_s8(cbv))),
                                    vmovl_s8(vget_high_s8(g))),
                          vplo16),
                vphi16);
            const int8x16_t updated =
                vcombine_s8(vmovn_s16(lo), vmovn_s16(hi16));
            unsigned live = 0xFFFFU;
            if constexpr (STICKY) {
                // Frozen on the current posterior, tested before the update;
                // the freeze suppresses the lane's store.
                live = i8_movemask16(vcgtq_s8(vphi8, vabsq_s8(dlv)));
            }
            i8_scatter_lanes(dl, idx, updated, live, valid);
            e += valid;
        }
    }
    return vectorized;
}

// The int8 ensemble member team runs one iteration at a time on
// the member's int32-staged posterior. `row_dl` is the caller's int32 cache
// sized to the widest row rounded up to sixteen dwords, reused here as a byte
// cache (a quarter of it suffices). RoundArgsI8::initial picks the member's
// first-round arm.
template <bool INITIAL>
uint64_t layered_iteration_i8_neon_arm(const RoundArgsI8& a) {
    int8_t* const row_cache = reinterpret_cast<int8_t*>(a.row_dl);
    if (a.transform) {
        if (a.sticky) {
            return layered_iteration_body_i8_neon<true, true, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, row_cache);
        } else {
            return layered_iteration_body_i8_neon<true, false, INITIAL>(
                a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
                a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
                a.post_max, row_cache);
        }
    } else if (a.sticky) {
        return layered_iteration_body_i8_neon<false, true, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, row_cache);
    } else {
        return layered_iteration_body_i8_neon<false, false, INITIAL>(
            a.csr_ptr, a.csr_ind, a.check_count, a.synd, a.dl32, a.cb,
            a.offset_q, a.norm_q15, a.norm_f, a.mag_max, a.frac_bits,
            a.post_max, row_cache);
    }
}

}  // namespace

uint64_t layered_iteration_i8_neon(const RoundArgsI8& a) {
    return a.initial ? layered_iteration_i8_neon_arm<true>(a)
                     : layered_iteration_i8_neon_arm<false>(a);
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_LAYERED_SINGLE_I8_NEON_HPP
