// decision_parity.hpp
//
// The convergence test of the BP decoders: does the hard decision reproduce the
// requested syndrome, row for row? It is written in two forms, each for the
// callers where it is the fastest:
//
// - sparse_decision_rows_match, for BpDecoder: the nonzero decided bytes,
//   folded through the CSC;
// - probe_fold_rows_match, for the serial-horizontal min-sum rounds, the
//   members of the ensemble and the fused flooding rounds: a short scan of
//   rows, then the nonpositive posteriors folded through the CSC. Without a CSC
//   it is the plain gather, gathered_rows_match.
//
// The forms that read posteriors decide a bit by a DecisionRule: the strict
// sign of the serial kernels (the default) or the tolerance band of the
// flooding kernels.
//
// Every form XORs the same (row, column) pairs, so a coordinate that a row
// repeats cancels in each, and they agree on every input;
// tests/cpp/decision_parity.cpp holds each to the row scan. Everything here has
// internal linkage, so that the objects built for different instruction sets
// keep their own copies.

#ifndef LDPC_DECODERS_BP_CPU_SUPPORT_DECISION_PARITY_HPP
#define LDPC_DECODERS_BP_CPU_SUPPORT_DECISION_PARITY_HPP

#include "../../../../core/platform.hpp"
#include "../../shared/bp_numerics.hpp"
#include "../../shared/bp_row_cache.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(LDPC_NO_ISA_DISPATCH)
#include <arm_neon.h>
#endif

namespace ldpc::bp_detail {

// The sparse fold, over decided bytes (0 or 1). A row's parity is the XOR of
// its decided bytes and a zero byte adds nothing, so the parities are
// accumulated from the nonzero decisions alone, each XORed into its column's
// rows through the CSC; the decision is scanned eight bytes at a time and at
// the decoders' low noise is almost all zero. The rows are compared last, so a
// failing test pays the fold and a passing one saves a gather per edge.
// `parity` is caller-owned scratch of `check_count` bytes; nothing aliases it.
// The fold of the columns [first, last) alone is sparse_decision_rows_fold:
// parity is XOR, so folds of disjoint column ranges into separate rows XOR to
// the whole fold, which is how a team splits one test by column range.
static inline void sparse_decision_rows_fold(
    const int* LDPC_RESTRICT col_ptr, const int* LDPC_RESTRICT col_ind,
    const std::uint8_t* LDPC_RESTRICT bits, std::size_t first,
    std::size_t last, std::size_t check_count,
    std::uint8_t* LDPC_RESTRICT parity) noexcept {
    if (check_count != 0) {
        std::memset(parity, 0, check_count);
    }
    const auto fold = [&](std::size_t col) {
        const std::uint8_t decided = bits[col];
        for (int k = col_ptr[col]; k < col_ptr[col + 1U]; ++k) {
            parity[static_cast<std::size_t>(col_ind[static_cast<std::size_t>(k)])] ^=
                decided;
        }
    };
    std::size_t col = first;
    for (; col + 8U <= last; col += 8U) {
        std::uint64_t block = 0;
        std::memcpy(&block, bits + col, sizeof(block));
        if (block != 0) {
            for (std::size_t lane = 0; lane < 8U; ++lane) {
                if (bits[col + lane] != 0) {
                    fold(col + lane);
                }
            }
        }
    }
    for (; col < last; ++col) {
        if (bits[col] != 0) {
            fold(col);
        }
    }
}

static inline bool sparse_decision_rows_match(
    const int* LDPC_RESTRICT col_ptr, const int* LDPC_RESTRICT col_ind,
    const std::uint8_t* LDPC_RESTRICT bits, std::size_t bit_count,
    const std::uint8_t* syndrome, std::size_t check_count,
    std::uint8_t* LDPC_RESTRICT parity) noexcept {
    sparse_decision_rows_fold(col_ptr, col_ind, bits, 0, bit_count,
                              check_count, parity);
    for (std::size_t r = 0; r < check_count; ++r) {
        if (parity[r] != syndrome[r]) {
            return false;
        }
    }
    return true;
}

// The decision rules of the posterior forms. Strict is bp::negative_sign,
// `value <= 0`, the serial kernels' rule; Tolerance is bp::llr_is_nonpositive,
// `value <= llr_zero_tolerance`, the flooding kernels' hard_decision_from_llr.
// Under either, NaN decides zero and both signed zeroes decide one.
enum class DecisionRule { Strict, Tolerance };

template <DecisionRule Rule, typename P>
static inline bool decides_one(P value) noexcept {
    if constexpr (Rule == DecisionRule::Strict) {
        return bp::negative_sign(value);
    } else {
        return bp::llr_is_nonpositive(value);
    }
}

// The gather, over posteriors: each bit decided by the rule, under which a
// posterior of exactly zero decodes to one on every backend. One gather per
// edge; the first mismatching row exits.
template <DecisionRule Rule = DecisionRule::Strict, typename Posterior>
static inline bool gathered_rows_match(const int* csr_ptr, const int* csr_ind,
                                       int check_count,
                                       const std::uint8_t* syndrome,
                                       const Posterior* posterior) noexcept {
    for (int row = 0; row < check_count; ++row) {
        std::uint8_t parity = 0;
        for (int edge = csr_ptr[static_cast<std::size_t>(row)];
             edge < csr_ptr[static_cast<std::size_t>(row) + 1U]; ++edge) {
            parity ^= static_cast<std::uint8_t>(
                decides_one<Rule>(posterior[static_cast<std::size_t>(
                    csr_ind[static_cast<std::size_t>(edge)])])
                    ? 1
                    : 0);
        }
        if (parity != syndrome[static_cast<std::size_t>(row)]) {
            return false;
        }
    }
    return true;
}

#if !defined(__SSE2__) && defined(__ARM_NEON) && defined(__aarch64__) && \
    !defined(LDPC_NO_ISA_DISPATCH)
// Collapse sixteen NEON compare lanes (each all-ones or all-zeroes) into one
// 16-bit mask by ANDing each compare with its per-lane bit weights and summing
// across the lanes.
static inline unsigned neon_pack_mask16(uint32x4_t m0, uint32x4_t m1,
                                        uint32x4_t m2, uint32x4_t m3) noexcept {
    alignas(16) static constexpr std::uint32_t kW0[4] = {1U, 2U, 4U, 8U};
    const uint32x4_t w0 = vld1q_u32(kW0);
    const uint32x4_t w1 = vshlq_n_u32(w0, 4);
    const uint32x4_t w2 = vshlq_n_u32(w0, 8);
    const uint32x4_t w3 = vshlq_n_u32(w0, 12);
    const uint32x4_t lo = vorrq_u32(vandq_u32(m0, w0), vandq_u32(m1, w1));
    const uint32x4_t hi = vorrq_u32(vandq_u32(m2, w2), vandq_u32(m3, w3));
    return static_cast<unsigned>(vaddvq_u32(vorrq_u32(lo, hi)));
}

static inline unsigned neon_pack_mask16(uint16x8_t lo, uint16x8_t hi) noexcept {
    alignas(16) static constexpr std::uint16_t kW0[8] = {
        1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    const uint16x8_t w0 = vld1q_u16(kW0);
    const uint16x8_t w1 = vshlq_n_u16(w0, 8);
    return static_cast<unsigned>(
        vaddvq_u16(vorrq_u16(vandq_u16(lo, w0), vandq_u16(hi, w1))));
}

static inline unsigned neon_pack_mask16(uint8x16_t m) noexcept {
    alignas(16) static constexpr std::uint8_t kW[16] = {
        1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U,
        1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U};
    const uint8x16_t weighted = vandq_u8(m, vld1q_u8(kW));
    return static_cast<unsigned>(vaddv_u8(vget_low_u8(weighted))) |
           (static_cast<unsigned>(vaddv_u8(vget_high_u8(weighted))) << 8U);
}
#endif

// Sixteen hard decisions `p <= 0` as a 16-bit mask: SSE2 (the x86-64
// baseline) or NEON (the AArch64 baseline) where either exists, the scalar
// predicate otherwise and in a LDPC_NO_ISA_DISPATCH build. NaN decides zero
// and both signed zeroes decide one, exactly as bp::negative_sign does.
template <typename P>
static inline unsigned nonpositive_mask16(const P* p) noexcept {
#if defined(__SSE2__) && !defined(LDPC_NO_ISA_DISPATCH)
    if constexpr (std::is_same_v<P, float>) {
        unsigned m = 0;
        for (int q = 0; q < 4; ++q) {
            m |= static_cast<unsigned>(_mm_movemask_ps(
                     _mm_cmple_ps(_mm_loadu_ps(p + 4 * q), _mm_setzero_ps())))
                 << (4 * q);
        }
        return m;
    } else if constexpr (std::is_same_v<P, double>) {
        unsigned m = 0;
        for (int q = 0; q < 8; ++q) {
            m |= static_cast<unsigned>(_mm_movemask_pd(
                     _mm_cmple_pd(_mm_loadu_pd(p + 2 * q), _mm_setzero_pd())))
                 << (2 * q);
        }
        return m;
    } else if constexpr (std::is_same_v<P, std::int32_t>) {
        // `v <= 0` is `1 > v` on integers.
        unsigned m = 0;
        for (int q = 0; q < 4; ++q) {
            m |= static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(
                     _mm_cmpgt_epi32(_mm_set1_epi32(1),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4 * q))))))
                 << (4 * q);
        }
        return m;
    } else if constexpr (std::is_same_v<P, std::int16_t>) {
        const __m128i one = _mm_set1_epi16(1);
        const __m128i low =
            _mm_cmpgt_epi16(one, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        const __m128i high =
            _mm_cmpgt_epi16(one, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
        return static_cast<unsigned>(_mm_movemask_epi8(_mm_packs_epi16(low, high)));
    } else if constexpr (std::is_same_v<P, std::int8_t>) {
        return static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpgt_epi8(
            _mm_set1_epi8(1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(LDPC_NO_ISA_DISPATCH)
    if constexpr (std::is_same_v<P, float>) {
        const float32x4_t zero = vdupq_n_f32(0.0F);
        return neon_pack_mask16(vcleq_f32(vld1q_f32(p), zero),
                                vcleq_f32(vld1q_f32(p + 4), zero),
                                vcleq_f32(vld1q_f32(p + 8), zero),
                                vcleq_f32(vld1q_f32(p + 12), zero));
    } else if constexpr (std::is_same_v<P, double>) {
        const float64x2_t zero = vdupq_n_f64(0.0);
        const auto pair = [&](int q) noexcept {
            return vuzp1q_u32(
                vreinterpretq_u32_u64(vcleq_f64(vld1q_f64(p + 4 * q), zero)),
                vreinterpretq_u32_u64(vcleq_f64(vld1q_f64(p + 4 * q + 2), zero)));
        };
        return neon_pack_mask16(pair(0), pair(1), pair(2), pair(3));
    } else if constexpr (std::is_same_v<P, std::int32_t>) {
        return neon_pack_mask16(vclezq_s32(vld1q_s32(p)),
                                vclezq_s32(vld1q_s32(p + 4)),
                                vclezq_s32(vld1q_s32(p + 8)),
                                vclezq_s32(vld1q_s32(p + 12)));
    } else if constexpr (std::is_same_v<P, std::int16_t>) {
        return neon_pack_mask16(vclezq_s16(vld1q_s16(p)),
                                vclezq_s16(vld1q_s16(p + 8)));
    } else if constexpr (std::is_same_v<P, std::int8_t>) {
        return neon_pack_mask16(vclezq_s8(vld1q_s8(p)));
    }
#endif
    unsigned m = 0;
    for (int i = 0; i < 16; ++i) {
        m |= static_cast<unsigned>(bp::negative_sign(p[i]) ? 1U : 0U) << i;
    }
    return m;
}

// The same sixteen decisions under the tolerance rule, `p <=
// llr_zero_tolerance`, for the floating lanes: SSE2's ordered compare against
// the band's edge where it exists, the scalar predicate otherwise (AArch64
// included) and in a LDPC_NO_ISA_DISPATCH build. NaN decides zero and both
// signed zeroes decide one, exactly as bp::llr_is_nonpositive does.
template <typename P>
static inline unsigned tolerance_mask16(const P* p) noexcept {
#if defined(__SSE2__) && !defined(LDPC_NO_ISA_DISPATCH)
    if constexpr (std::is_same_v<P, float>) {
        const __m128 edge = _mm_set1_ps(bp::llr_zero_tolerance<float>());
        unsigned m = 0;
        for (int q = 0; q < 4; ++q) {
            m |= static_cast<unsigned>(_mm_movemask_ps(_mm_cmple_ps(_mm_loadu_ps(p + 4 * q), edge)))
                 << (4 * q);
        }
        return m;
    } else if constexpr (std::is_same_v<P, double>) {
        const __m128d edge = _mm_set1_pd(bp::llr_zero_tolerance<double>());
        unsigned m = 0;
        for (int q = 0; q < 8; ++q) {
            m |= static_cast<unsigned>(_mm_movemask_pd(_mm_cmple_pd(_mm_loadu_pd(p + 2 * q), edge)))
                 << (2 * q);
        }
        return m;
    }
#endif
    unsigned m = 0;
    for (int i = 0; i < 16; ++i) {
        m |= static_cast<unsigned>(bp::llr_is_nonpositive(p[i]) ? 1U : 0U) << i;
    }
    return m;
}

template <DecisionRule Rule, typename P>
static inline unsigned decision_mask16(const P* p) noexcept {
    if constexpr (Rule == DecisionRule::Strict) {
        return nonpositive_mask16(p);
    } else {
        return tolerance_mask16(p);
    }
}

// The probe, then the fold, over posteriors: the serial ensemble's members,
// the serial-horizontal rounds and, under the tolerance rule, the fused
// flooding rounds. The leading rows (those whose edges fit in
// ceil(bits / 8), as many gathers as the fold scans eight-byte words, and at
// least one) are processed with the early exit a failing round usually takes;
// only a round that passes them folds its nonpositive posteriors (sixteen
// decisions a mask) through the CSC into row parities and compares the
// remaining rows. `csr_ptr`/`csr_ind` and
// `syndrome` are in the caller's row order; when `row_order` is given, the
// caller's row `s` is the matrix's row `row_order[s]`, the numbering `col_ind`
// uses (a member's permuted view against the matrix's CSC). With no CSC, or
// more rows than the stack scratch holds, it is the gather. Every decision is
// the rule's.
static constexpr int kProbeFoldRowsMax = 16384;

// The probe covers at least one edge. Round its budget up and the
// full-block endpoint down within the signed column range.
static constexpr int probe_edge_budget(int bits) noexcept {
    return bits == 0 ? 1 : 1 + (bits - 1) / 8;
}

static constexpr int fold_block_end(int bits) noexcept {
    return bits / 16 * 16;
}

template <DecisionRule Rule = DecisionRule::Strict, typename Posterior>
static inline bool probe_fold_rows_match(const int* csr_ptr, const int* csr_ind,
                                         int check_count, int bit_count,
                                         const std::uint8_t* syndrome,
                                         const Posterior* posterior,
                                         const int* col_ptr, const int* col_ind,
                                         const int* row_order) noexcept {
    if (col_ptr == nullptr || check_count > kProbeFoldRowsMax) {
        return gathered_rows_match<Rule>(csr_ptr, csr_ind, check_count, syndrome,
                                         posterior);
    }
    const int budget = probe_edge_budget(bit_count);
    int row = 0;
    for (; row < check_count && csr_ptr[static_cast<std::size_t>(row)] < budget;
         ++row) {
        std::uint8_t parity = 0;
        for (int edge = csr_ptr[static_cast<std::size_t>(row)];
             edge < csr_ptr[static_cast<std::size_t>(row) + 1U]; ++edge) {
            parity ^= static_cast<std::uint8_t>(
                decides_one<Rule>(posterior[static_cast<std::size_t>(
                    csr_ind[static_cast<std::size_t>(edge)])])
                    ? 1
                    : 0);
        }
        if (parity != syndrome[static_cast<std::size_t>(row)]) {
            return false;
        }
    }
    if (row == check_count) {
        return true;
    }
    std::uint8_t parity[kProbeFoldRowsMax];
    std::memset(parity, 0, static_cast<std::size_t>(check_count));
    const auto fold = [&](int bit) {
        for (int k = col_ptr[static_cast<std::size_t>(bit)];
             k < col_ptr[static_cast<std::size_t>(bit) + 1U]; ++k) {
            parity[static_cast<std::size_t>(col_ind[static_cast<std::size_t>(k)])] ^= 1U;
        }
    };
    int bit = 0;
    const int end = fold_block_end(bit_count);
    for (; bit < end; bit += 16) {
        for (unsigned m = decision_mask16<Rule>(posterior + bit); m != 0U; m &= m - 1U) {
            fold(bit + std::countr_zero(m));
        }
    }
    for (; bit < bit_count; ++bit) {
        if (decides_one<Rule>(posterior[static_cast<std::size_t>(bit)])) {
            fold(bit);
        }
    }
    for (; row < check_count; ++row) {
        const int matrix_row =
            row_order == nullptr ? row : row_order[static_cast<std::size_t>(row)];
        if (parity[static_cast<std::size_t>(matrix_row)] !=
            (syndrome[static_cast<std::size_t>(row)] != 0 ? 1U : 0U)) {
            return false;
        }
    }
    return true;
}

}  // namespace ldpc::bp_detail

#endif  // LDPC_DECODERS_BP_CPU_SUPPORT_DECISION_PARITY_HPP
