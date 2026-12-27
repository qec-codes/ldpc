// gpu/kernels/bp_fixed_device.cuh
//
// The integer rounds of BP on the device, with int8, int16 or int32 messages and posteriors. Values are converted to
// LLRs only when they are published.
//
// - A saturation is one int32 expression, clamped once (fixed_saturate): messages at the plan's message ceiling M; the
//   posterior and the vertical prefix and suffix at its posterior ceiling P >= M.
// - Only int8 freezes a saturated posterior; int16 never does.
// - The rounds take the wave context of the floating rounds (BpWaveContext): the vertical ones queue their rescans of
//   the row cache, and every round checks its bound at a join.

#pragma once
#include "../../shared/bp_fixed_point.hpp"
#include "../../../core/gpu/device_types.hpp"
namespace ldpc::gpu {
// Callers narrow at the store; at the int16 fill width (32767) this is the CPU
// vocabulary's fp_symmetric(fp_saturate(x)).
__device__ inline int fixed_saturate(int value, int cap) {
    return max(min(value, cap), -cap);
}
// The two ceilings a round clamps at. Narrow (bp_integer_narrow: integer_bits
// named below the fill width) reads the plan's; otherwise both are the
// format's maximum code, compiled in, which holds the default rounds' registers.
template <bool Narrow, class Code, class T>
__device__ __forceinline__ int message_ceiling([[maybe_unused]] const BpDevicePlan<T>& p) {
    if constexpr (Narrow) return p.quantized_max;
    else return std::numeric_limits<Code>::max();
}
template <bool Narrow, class Code, class T>
__device__ __forceinline__ int posterior_ceiling([[maybe_unused]] const BpDevicePlan<T>& p) {
    if constexpr (Narrow) return p.posterior_max;
    else return std::numeric_limits<Code>::max();
}
// The instance a plan needs; the posterior ceiling is never below the message one.
template <class T>
__host__ __device__ inline bool bp_integer_narrow(const BpDevicePlan<T>& p) {
    return p.message_bits != 0 && p.quantized_max < (1 << (p.message_bits - 1)) - 1;
}
// A row's message from its exclude-self magnitude, a code in [0, 32767] (a
// stored |code| or the degree-one code), in 32-bit arithmetic: on that domain
// no step of the int16 vocabulary's message_offset_and_normalization, negation
// or message_clamp saturates, so the two agree exactly.
template <class T>
__device__ int fixed_message(const BpDevicePlan<T>& p, int magnitude, bool negative) {
    int value = magnitude;
    if (p.quantized_offset > 0) value = max(value - int(p.quantized_offset), 0);
    if (p.normalization_q15 != 0) value = (value * int(p.normalization_q15) + 0x4000) >> 15;
    if (negative) value = -value;
    return p.quantized_clamp > 0 ? fixed_saturate(value, p.quantized_clamp) : value;
}
// Tracked check parity (decode_shot): a stored posterior whose strict sign
// changes flips one bit of each of its column's checks, twice for a repeated
// entry, which cancels as the full parity walk does. A wave's columns may share
// a check, so the flips are atomic. `words` is the words' byte offset in the
// launch's dynamic shared memory (negative: nothing is tracked).
template <class T>
__device__ __forceinline__ void bp_fixed_flip(const BpDevicePlan<T>& p, int c, int before, int after, int words) {
    extern __shared__ __align__(16) unsigned char hot_state[];
    if (words >= 0 && (before <= 0) != (after <= 0))
        bp_flip_checks(p, reinterpret_cast<unsigned*>(hot_state + words), c);
}
// Bits is the message format of a direct entry compiled for one (16 or 8),
// or 0: the plan's integer format, read at run time (the ensembles' members).
// No check-to-bit message is filled: a call's first round reads every one as 0
// without loading it (the rounds' first_round).
template <int Bits = 0, class T>
__device__ void bp_fixed_initialize(const BpDevicePlan<T>& p, BpDeviceState<T> s, int lane,
                                    int width) {
    if (Bits == 8 || (Bits == 0 && p.message_bits == 8)) {
        for (int c = lane; c < p.n; c += width) {
            const auto prior = p.quantized_prior_i8[c];
            s.quantized_posterior_i8[c] = prior;
            s.hard[c] = prior <= 0;
        }
        for (int k = lane; k < p.e; k += width)
            if (s.quantized_b2c_i8) s.quantized_b2c_i8[k] = p.quantized_prior_i8[p.csr_ind[k]];
        bp_barrier(width);
        if (s.quantized_row_summaries_i8)
            bp_build_summaries(p, s.quantized_b2c_i8, s.quantized_row_summaries_i8, lane, width);
        bp_barrier(width);
        return;
    }
    if constexpr (Bits != 8) {
        for (int c = lane; c < p.n; c += width) {
            s.quantized_posterior[c] = p.quantized_prior[c];
            s.hard[c] = p.quantized_prior[c] <= 0;
        }
        for (int k = lane; k < p.e; k += width)
            if (s.quantized_b2c) s.quantized_b2c[k] = p.quantized_prior[p.csr_ind[k]];
        bp_barrier(width);
        if (s.quantized_row_summaries)
            bp_build_summaries(p, s.quantized_b2c, s.quantized_row_summaries, lane, width);
        bp_barrier(width);
    }
}
// Convergence reads hard bits across columns, so every scan refreshes them
// from the stored integer posterior and closes with the barrier they need.
// Fold, fold: the scan folds the check parity where `fold` holds (bp_round's
// folded check).
template <class T, bool I8, bool Fold = false>
__device__ void bp_fixed_refresh_hard(const BpDevicePlan<T>& p, BpDeviceState<T> s, int lane,
                                      int width, bool fold = false) {
    for (int c = lane; c < p.n; c += width) {
        bool hard;
        if constexpr (I8)
            hard = s.quantized_posterior_i8[c] <= 0;
        else
            hard = s.quantized_posterior[c] <= 0;
        s.hard[c] = hard;
        if constexpr (Fold)
            if (hard && fold) bp_flip_checks(p, bp_fold_words(), c);
    }
    bp_barrier(width);
}
// A scan the caller knows to be the member's last carries the publication in
// the same pass, off the one load the hard bit already needs. Every other scan
// uses the refresh above and leaves publication to the terminal boundary.
template <class T, bool I8, bool Fold = false>
__device__ void bp_fixed_refresh_and_publish(const BpDevicePlan<T>& p, BpDeviceState<T> s, int lane,
                                             int width, bool fold = false) {
    for (int c = lane; c < p.n; c += width) {
        bool hard;
        if constexpr (I8) {
            const auto value = s.quantized_posterior_i8[c];
            s.posterior[c] = T(value) * p.dequant_step;
            hard = value <= 0;
        } else {
            const auto value = s.quantized_posterior[c];
            s.posterior[c] = T(value) * p.dequant_step;
            hard = value <= 0;
        }
        s.hard[c] = hard;
        if constexpr (Fold)
            if (hard && fold) bp_flip_checks(p, bp_fold_words(), c);
    }
    bp_barrier(width);
}
// Dequantisation is a publication step: it reads the same stored array the hard
// bit came from and runs once, at a terminal boundary.
template <int Bits = 0, class T>
__device__ void bp_fixed_export_posterior(const BpDevicePlan<T>& p, const BpDeviceState<T>& s,
                                          T* out, int lane, int width) {
    if (Bits == 8 || (Bits == 0 && p.message_bits == 8)) {
        for (int c = lane; c < p.n; c += width)
            out[c] = T(s.quantized_posterior_i8[c]) * p.dequant_step;
        return;
    }
    if constexpr (Bits != 8)
        for (int c = lane; c < p.n; c += width)
            out[c] = T(s.quantized_posterior[c]) * p.dequant_step;
}
// All lanes of the owning warp (of `mask`'s half warp) enter together,
// including lanes with no edge.
// The returned two minima and latest winning CSR edge match the serial fold.
__device__ inline void bp_integer_warp_reduce(int& min1, int& min2, int& argmin, int& parity,
                                               unsigned mask = 0xffffffffU) {
    // The winning edge is unique even when multiple lanes share the minimum.
    // Excluding that edge leaves its lane's second minimum and all other
    // lanes' first minima. No message or posterior arithmetic is reordered.
    // `mask`: the row's half warp (bp_horizontal_warp_wave), else the warp.
    const int row_min1 = __reduce_min_sync(mask, min1);
    const int row_argmin = __reduce_max_sync(mask, min1 == row_min1 ? argmin : -1);
    min2 = __reduce_min_sync(mask, argmin == row_argmin ? min2 : min1);
    min1 = row_min1;
    argmin = row_argmin;
    parity = int(__reduce_xor_sync(mask, unsigned(parity)));
}
// Integer edges cooperate within a complete row, preserving format-specific
// saturation and latest-edge minimum ties. First: the call's first round,
// whose old messages are 0 and unread.
template <class T, bool I8, bool Narrow = true, bool First = false>
__device__ void bp_integer_horizontal_warp_wave(const BpDevicePlan<T>& p, BpDeviceState<T> s,
    const unsigned char* syndrome, int begin, int end, int lane, int width, int words = -1) {
    using Code = std::conditional_t<I8, std::int8_t, std::int16_t>;
    const int M = message_ceiling<Narrow, Code>(p), P = posterior_ceiling<Narrow, Code>(p);
    Code* posterior;
    Code* c2b;
    if constexpr (I8) {
        posterior = s.quantized_posterior_i8;
        c2b = s.quantized_c2b_i8;
    } else {
        posterior = s.quantized_posterior;
        c2b = s.quantized_c2b;
    }
    const int edge_lane = lane & 31, warp = lane / 32, warps = width / 32;
    for (int j = begin + warp; j < end; j += warps) {
        const int row = p.order[j], first = p.csr_ptr[row], last = p.csr_ptr[row + 1];
        int min1 = M, min2 = min1, argmin = -1, parity = 0;
        for (int k = first + edge_lane; k < last; k += 32) {
            const int incoming =
                fixed_saturate(int(posterior[p.csr_ind[k]]) - (First ? 0 : int(c2b[k])), M);
            const int magnitude = incoming < 0 ? -incoming : incoming;
            parity ^= incoming <= 0;
            if (magnitude <= min1) { min2 = min1; min1 = magnitude; argmin = k; }
            else if (magnitude <= min2) min2 = magnitude;
        }
        bp_integer_warp_reduce(min1, min2, argmin, parity);
        parity ^= syndrome[row] != 0;
        for (int k = first + edge_lane; k < last; k += 32) {
            const int c = p.csr_ind[k];
            const auto magnitude = static_cast<std::int16_t>(
                k == argmin ? (last - first <= 1 ? p.degree_one_magnitude : min2) : min1);
            const int current = posterior[c], old = First ? 0 : int(c2b[k]);
            const int incoming = fixed_saturate(current - old, M);
            const auto message = static_cast<Code>(fixed_message(p, magnitude,
                                                   bool(parity) != (incoming <= 0)));
            const bool frozen = I8 && p.sticky_posterior &&
                (current >= P || current <= -P);
            if (!frozen) {
                const int next = fixed_saturate(current + int(message) - old, P);
                posterior[c] = static_cast<Code>(next);
                bp_fixed_flip(p, c, current, next, words);
            }
            c2b[k] = message;
        }
    }
}
// The paired wave at an integer store (the code-plane one-shot member loops,
// Paired), bp_horizontal_paired_wave's: of R rows on W warps, S = min(R, W - R)
// rows (the first of the wave in the owner's heaviest-first order p.order[m ...])
// take warps 2s and 2s + 1, each folding its half of the row's edges; the rest
// take a warp each. A row's minima, latest-edge argmin and parity are one function
// of its edges' (magnitude, edge) multiset, so the pair joins its two warp summaries
// by bp_integer_warp_reduce's rule, through its two shared slots and named barrier
// 1 + s; the wave's join orders a slot's next write after both reads. Pass 2 loads
// an edge's column, old message and posterior one edge ahead of the stores: a row's
// columns are distinct and its wave's rows share none, so no store aliases a later
// load. Tracked words stay on the warp wave.
template <class T, bool I8, bool Narrow = true, bool First = false>
__device__ void bp_integer_horizontal_paired_wave(const BpDevicePlan<T>& p, BpDeviceState<T> s,
    const unsigned char* syndrome, int begin, int end, int lane, int width) {
    using Code = std::conditional_t<I8, std::int8_t, std::int16_t>;
    __shared__ int4 partial[16];  // kBpPairSlots: at most 16 warps (the ensemble owner's bound)
    const int M = message_ceiling<Narrow, Code>(p), P = posterior_ceiling<Narrow, Code>(p);
    Code* posterior;
    Code* c2b;
    if constexpr (I8) {
        posterior = s.quantized_posterior_i8;
        c2b = s.quantized_c2b_i8;
    } else {
        posterior = s.quantized_posterior;
        c2b = s.quantized_c2b;
    }
    const int edge_lane = lane & 31, warp = lane / 32, rows = end - begin, pairs = min(rows, width / 32 - rows);
    const int pair = warp < 2 * pairs ? warp / 2 : -1, half = warp & 1;
    const int j = pair >= 0 ? begin + pair : begin + warp - pairs;
    if (j >= end) return;
    const int row = p.order[p.m + j], row_first = p.csr_ptr[row], row_last = p.csr_ptr[row + 1];
    const int mid = row_first + (row_last - row_first + 1) / 2;
    const int first = pair >= 0 && half ? mid : row_first, last = pair >= 0 && !half ? mid : row_last;
    int min1 = M, min2 = min1, argmin = -1, parity = 0;
    for (int k = first + edge_lane; k < last; k += 32) {
        const int incoming = fixed_saturate(int(posterior[p.csr_ind[k]]) - (First ? 0 : int(c2b[k])), M);
        const int magnitude = incoming < 0 ? -incoming : incoming;
        parity ^= incoming <= 0;
        if (magnitude <= min1) { min2 = min1; min1 = magnitude; argmin = k; }
        else if (magnitude <= min2) min2 = magnitude;
    }
    bp_integer_warp_reduce(min1, min2, argmin, parity);
    if (pair >= 0) {
        if (edge_lane == 0) partial[2 * pair + half] = make_int4(min1, min2, argmin, parity);
        asm volatile("barrier.sync %0, 64;" ::"r"(1 + pair) : "memory");
        const int4 other = partial[2 * pair + (half ^ 1)];
        const int row_min1 = min(min1, other.x);
        const int row_argmin = max(min1 == row_min1 ? argmin : -1, other.x == row_min1 ? other.z : -1);
        min2 = min(argmin == row_argmin ? min2 : min1, other.z == row_argmin ? other.y : other.x);
        min1 = row_min1;
        argmin = row_argmin;
        parity ^= other.w;
    }
    parity ^= syndrome[row] != 0;
    int k = first + edge_lane;
    if (k >= last) return;
    int c = p.csr_ind[k], old = First ? 0 : int(c2b[k]), current = posterior[c];
    for (;;) {
        const int next = k + 32;
        int next_c = 0, next_old = 0, next_current = 0;
        if (next < last) {
            next_c = p.csr_ind[next];
            next_old = First ? 0 : int(c2b[next]);
            next_current = posterior[next_c];
        }
        const auto magnitude = static_cast<std::int16_t>(
            k == argmin ? (row_last - row_first <= 1 ? p.degree_one_magnitude : min2) : min1);
        const int incoming = fixed_saturate(current - old, M);
        const auto message = static_cast<Code>(fixed_message(p, magnitude, bool(parity) != (incoming <= 0)));
        const bool frozen = I8 && p.sticky_posterior && (current >= P || current <= -P);
        if (!frozen) posterior[c] = static_cast<Code>(fixed_saturate(current + int(message) - old, P));
        c2b[k] = message;
        if (next >= last) return;
        k = next;
        c = next_c;
        old = next_old;
        current = next_current;
    }
}
// first_round: the call's first round, whose old messages are 0 and unread.
// ctx (null: none) carries the wave-join bound check; a round that leaves
// returns before its hard scan. words (negative: none) are the shot's tracked
// check parity (bp_fixed_flip): a round that keeps them refreshes no hard bit
// before its last. Fold, fold: the scan's folded check (bp_fixed_refresh_hard).
// Paired: a wave of fewer rows than the block has warps runs the paired wave.
template <class T, bool Narrow = true, bool Fold = false, bool Paired = false>
__device__ void bp_i8_horizontal_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                       const unsigned char* syndrome, int lane, int width,
                                       bool first_round, bool last, BpWaveContext* ctx = nullptr,
                                       int words = -1, bool fold = false) {
    const int M = message_ceiling<Narrow, std::int8_t>(p), P = posterior_ceiling<Narrow, std::int8_t>(p);
    for (int w = 1; w <= p.waves; ++w) {
        bp_wave_open(ctx, lane);
        if (bp_horizontal_warp_route(p, w, width)) {
            if constexpr (Paired)
                if (p.wave_begin[w + 1] - p.wave_begin[w] < width / 32) {
                    if (first_round)
                        bp_integer_horizontal_paired_wave<T, true, Narrow, true>(p, s, syndrome, p.wave_begin[w],
                                                                                 p.wave_begin[w + 1], lane, width);
                    else
                        bp_integer_horizontal_paired_wave<T, true, Narrow>(p, s, syndrome, p.wave_begin[w],
                                                                           p.wave_begin[w + 1], lane, width);
                    bp_wave_join(ctx, lane, width);
                    if (bp_wave_left(ctx)) return;
                    continue;
                }
            if (first_round)
                bp_integer_horizontal_warp_wave<T, true, Narrow, true>(p, s, syndrome,
                    p.wave_begin[w], p.wave_begin[w + 1], lane, width, words);
            else
                bp_integer_horizontal_warp_wave<T, true, Narrow>(p, s, syndrome,
                    p.wave_begin[w], p.wave_begin[w + 1], lane, width, words);
            bp_wave_join(ctx, lane, width);
            if (bp_wave_left(ctx)) return;
            continue;
        }
        for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += width) {
            const int row = p.order[j], start = p.csr_ptr[row], end = p.csr_ptr[row + 1];
            int min1 = M, min2 = min1, argmin = -1;
            bool parity = syndrome[row] != 0;
            for (int k = start; k < end; ++k) {
                const int incoming = fixed_saturate(int(s.quantized_posterior_i8[p.csr_ind[k]]) -
                                                    (first_round ? 0 : int(s.quantized_c2b_i8[k])), M);
                const int magnitude = incoming < 0 ? -incoming : incoming;
                s.signs[k] = incoming <= 0;
                parity ^= incoming <= 0;
                if (magnitude <= min1) {
                    min2 = min1;
                    min1 = magnitude;
                    argmin = k;
                } else if (magnitude <= min2)
                    min2 = magnitude;
            }
            for (int k = start; k < end; ++k) {
                const auto magnitude = static_cast<std::int16_t>(
                    k == argmin ? (end - start <= 1 ? p.degree_one_magnitude : min2) : min1);
                const auto message = static_cast<std::int8_t>(
                    fixed_message(p, magnitude, parity != (s.signs[k] != 0)));
                const int c = p.csr_ind[k], posterior = s.quantized_posterior_i8[c];
                const bool frozen = p.sticky_posterior &&
                                    (posterior >= P || posterior <= -P);
                if (!frozen) {
                    const int next = fixed_saturate(
                        posterior + int(message) - (first_round ? 0 : int(s.quantized_c2b_i8[k])), P);
                    s.quantized_posterior_i8[c] = static_cast<std::int8_t>(next);
                    bp_fixed_flip(p, c, posterior, next, words);
                }
                s.quantized_c2b_i8[k] = message;
            }
        }
        bp_wave_join(ctx, lane, width);
        if (bp_wave_left(ctx)) return;
    }
    if (last) bp_fixed_refresh_and_publish<T, true, Fold>(p, s, lane, width, fold);
    else if (words < 0) bp_fixed_refresh_hard<T, true, Fold>(p, s, lane, width, fold);
}
// The shot-word round: one horizontal min-sum round of four shots of one int8
// member on the CTA (member_slot_body), shot j in byte j of every posterior,
// c2b and hard word (x * 4 + j). A warp takes a row: its lanes stride the
// row's edges, read a column's four posteriors and the edge's four messages as
// one word each and widen bytes 0/2 and 1/3 into signed 16-bit pairs
// (bp_word_widen), on which the subtractions, clamps, magnitudes and minima
// are 16x2 SIMD. The exclusive minimum is value based: the row minimum
// everywhere but on its unique holder, which takes the second minimum (equal
// to the minimum when it repeats). So every message is
// bp_i8_horizontal_round's latest-edge rule's. Every byte lane updates: a lane
// without a shot belongs to a slot that has exported and is never read again.
// `syndromes` holds m words, byte j shot j's target bit. Every round reads its
// old messages: a claim zeroes the shot's c2b, which is what the scalar round's
// first round reads.
__device__ __forceinline__ unsigned bp_word_lanes(unsigned value) {  // a 16-bit sign bit -> its 16-bit lane
    return ((value >> 15) & 0x00010001u) * 0xffffu;
}
// PRMT's sign-replicating selector (a nibble's high bit), which __byte_perm
// masks off: 0xA280 widens bytes 0 and 2, 0xB391 bytes 1 and 3, to s16x2.
__device__ __forceinline__ unsigned bp_word_widen(unsigned word, unsigned order) {
    unsigned pair;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(pair) : "r"(word), "r"(order));
    return pair;
}
template <class T>
__device__ void bp_i8_horizontal_word_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                            const unsigned* syndromes, int width) {
    const int M = message_ceiling<true, std::int8_t>(p), P = posterior_ceiling<true, std::int8_t>(p);
    const auto pair = [](int v) { return (unsigned(v) & 0xffffu) * 0x00010001u; };
    const unsigned M2 = pair(M), P2 = pair(P), one = 0x00010001u, sign = 0x80008000u;
    auto* post = reinterpret_cast<unsigned*>(s.quantized_posterior_i8);
    auto* c2b = reinterpret_cast<unsigned*>(s.quantized_c2b_i8);
    const int edge_lane = threadIdx.x & 31, warp = threadIdx.x / 32, warps = width / 32;
    // The clamped incoming message of an edge, a shot pair a register.
    const auto incoming = [&](unsigned pw, unsigned cw, unsigned order) {
        const unsigned v = __vsub2(bp_word_widen(pw, order), bp_word_widen(cw, order));
        return __vmaxs2(__vmins2(v, M2), __vneg2(M2));
    };
    for (int w = 1; w <= p.waves; ++w) {
        for (int j = p.wave_begin[w] + warp; j < p.wave_begin[w + 1]; j += warps) {
            const int row = p.order[j], first = p.csr_ptr[row], last = p.csr_ptr[row + 1];
            unsigned m1[2] = {M2, M2}, m2[2] = {M2, M2}, odd[2] = {0, 0};
            for (int k = first + edge_lane; k < last; k += 32) {
                const unsigned pw = post[p.csr_ind[k]], cw = c2b[k];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned v = incoming(pw, cw, h ? 0xB391u : 0xA280u);
                    const unsigned a = __vmaxs2(v, __vneg2(v));
                    m2[h] = __vmins2(m2[h], __vmaxs2(m1[h], a));
                    m1[h] = __vmins2(m1[h], a);
                    odd[h] ^= __vsub2(v, one) & sign;  // the strict sign v <= 0
                }
            }
            // Per shot: the row minimum, the second minimum (the minimum again
            // when two edges hold it) and the parity with the target bit.
            const unsigned target = syndromes[row];
            const unsigned parity = __reduce_xor_sync(0xffffffffu,
                ((odd[0] >> 15) & 1u) | ((odd[1] >> 14) & 2u) | ((odd[0] >> 29) & 4u) | ((odd[1] >> 28) & 8u)) ^
                ((target & 1u) | ((target >> 7) & 2u) | ((target >> 14) & 4u) | ((target >> 21) & 8u));
            int least[4], exclusive[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned shift = (q >> 1) * 16;
                const int a1 = int((m1[q & 1] >> shift) & 0xffffu), a2 = int((m2[q & 1] >> shift) & 0xffffu);
                least[q] = __reduce_min_sync(0xffffffffu, a1);
                const unsigned holders = __ballot_sync(0xffffffffu, a1 == least[q]);
                exclusive[q] = __popc(holders) > 1 ? least[q]
                    : __reduce_min_sync(0xffffffffu, a1 == least[q] ? a2 : a1);
            }
            // The messages a row sends, by magnitude: the minimum, and the
            // exclusive one its unique holder takes (degree one: the plan's).
            unsigned send1[2] = {0, 0}, send2[2] = {0, 0};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned shift = (q >> 1) * 16;
                send1[q & 1] |= (unsigned(fixed_message(p, std::int16_t(least[q]), false)) & 0xffffu) << shift;
                send2[q & 1] |= (unsigned(fixed_message(p, std::int16_t(last - first <= 1
                    ? p.degree_one_magnitude : exclusive[q]), false)) & 0xffffu) << shift;
            }
            const unsigned flip_lo = ((parity & 1u) ? 0xffffu : 0u) | ((parity & 4u) ? 0xffff0000u : 0u);
            const unsigned flip_hi = ((parity & 2u) ? 0xffffu : 0u) | ((parity & 8u) ? 0xffff0000u : 0u);
            for (int k = first + edge_lane; k < last; k += 32) {
                const int c = p.csr_ind[k];
                const unsigned pw = post[c], cw = c2b[k];
                unsigned next_post[2], next_c2b[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned order = h ? 0xB391u : 0xA280u;
                    const unsigned v = incoming(pw, cw, order), a = __vmaxs2(v, __vneg2(v));
                    const unsigned old = bp_word_widen(cw, order), current = bp_word_widen(pw, order);
                    // The holder of the minimum takes send2: a lane equal to the minimum.
                    const unsigned holds = ((a & 0xffffu) == unsigned(least[h]) ? 0xffffu : 0u) |
                        ((a >> 16) == unsigned(least[h + 2]) ? 0xffff0000u : 0u);
                    const unsigned magnitude = (send1[h] & ~holds) | (send2[h] & holds);
                    const unsigned negative = bp_word_lanes(__vsub2(v, one)) ^ (h ? flip_hi : flip_lo);
                    const unsigned message = (magnitude & ~negative) | (__vneg2(magnitude) & negative);
                    const unsigned sum = __vmaxs2(__vmins2(__vsub2(__vadd2(current, message), old), P2), __vneg2(P2));
                    const unsigned held =
                        p.sticky_posterior ? ~bp_word_lanes(__vsub2(__vmaxs2(current, __vneg2(current)), P2)) : 0u;
                    next_post[h] = (sum & ~held) | (current & held);
                    next_c2b[h] = message;
                }
                post[c] = __byte_perm(next_post[0], next_post[1], 0x6240u);
                c2b[k] = __byte_perm(next_c2b[0], next_c2b[1], 0x6240u);
            }
        }
        bp_barrier(width);
    }
    // The strict hard bits of every shot, a column's four in one word.
    auto* hard = reinterpret_cast<unsigned*>(s.hard);
    for (int c = threadIdx.x; c < p.n; c += width) {
        const unsigned pw = post[c];
        const unsigned lo = __vsub2(bp_word_widen(pw, 0xA280u), one), hi = __vsub2(bp_word_widen(pw, 0xB391u), one);
        hard[c] = ((lo >> 15) & 1u) | ((hi >> 7) & 0x100u) | ((lo >> 15) & 0x10000u) | ((hi >> 7) & 0x1000000u);
    }
    bp_barrier(width);
}
// The int16 twin of the shot-word round: four shots of one int16 member, shot j in 16-bit lane j of a column's or an
// edge's eight bytes, so a load is the two shot pairs themselves. A difference below the message ceiling M is exact in
// 16 bits, and there the new posterior (posterior + message - old) is that difference plus the message, saturated once; a
// lane whose difference meets M takes the sum in 32 bits. Every row is the scalar round's (fixed_saturate).
template <class T>
__device__ void bp_i16_horizontal_word_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                             const unsigned* syndromes, int width) {
    const int M = message_ceiling<true, std::int16_t>(p), P = posterior_ceiling<true, std::int16_t>(p);
    const auto pair = [](int v) { return (unsigned(v) & 0xffffu) * 0x00010001u; };
    const unsigned M2 = pair(M), P2 = pair(P), one = 0x00010001u, sign = 0x80008000u;
    auto* post = reinterpret_cast<uint2*>(s.quantized_posterior);
    auto* c2b = reinterpret_cast<uint2*>(s.quantized_c2b);
    const int edge_lane = threadIdx.x & 31, warp = threadIdx.x / 32, warps = width / 32;
    const auto clamp = [](unsigned v, unsigned cap) { return __vmaxs2(__vmins2(v, cap), __vneg2(cap)); };
    for (int w = 1; w <= p.waves; ++w) {
        for (int j = p.wave_begin[w] + warp; j < p.wave_begin[w + 1]; j += warps) {
            const int row = p.order[j], first = p.csr_ptr[row], last = p.csr_ptr[row + 1];
            unsigned m1[2] = {M2, M2}, m2[2] = {M2, M2}, odd[2] = {0, 0};
            for (int k = first + edge_lane; k < last; k += 32) {
                const uint2 pw = post[p.csr_ind[k]], cw = c2b[k];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned v = clamp(__vsubss2(h ? pw.y : pw.x, h ? cw.y : cw.x), M2), a = __vmaxs2(v, __vneg2(v));
                    m2[h] = __vmins2(m2[h], __vmaxs2(m1[h], a));
                    m1[h] = __vmins2(m1[h], a);
                    odd[h] ^= __vsub2(v, one) & sign;  // the strict sign v <= 0
                }
            }
            const unsigned target = syndromes[row];
            const unsigned parity = __reduce_xor_sync(0xffffffffu,
                ((odd[0] >> 15) & 1u) | ((odd[0] >> 30) & 2u) | ((odd[1] >> 13) & 4u) | ((odd[1] >> 28) & 8u)) ^
                ((target & 1u) | ((target >> 7) & 2u) | ((target >> 14) & 4u) | ((target >> 21) & 8u));
            // Per shot: the row minimum, and the exclusive one its unique holder takes.
            int least[4];
            unsigned send1[2] = {0, 0}, send2[2] = {0, 0};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned shift = (q & 1) * 16;
                const int a1 = int((m1[q >> 1] >> shift) & 0xffffu), a2 = int((m2[q >> 1] >> shift) & 0xffffu);
                least[q] = __reduce_min_sync(0xffffffffu, a1);
                const unsigned holders = __ballot_sync(0xffffffffu, a1 == least[q]);
                const int exclusive = __popc(holders) > 1 ? least[q]
                    : __reduce_min_sync(0xffffffffu, a1 == least[q] ? a2 : a1);
                send1[q >> 1] |= (unsigned(fixed_message(p, std::int16_t(least[q]), false)) & 0xffffu) << shift;
                send2[q >> 1] |= (unsigned(fixed_message(p, std::int16_t(last - first <= 1
                    ? p.degree_one_magnitude : exclusive), false)) & 0xffffu) << shift;
            }
            for (int k = first + edge_lane; k < last; k += 32) {
                const int c = p.csr_ind[k];
                const uint2 pw = post[c], cw = c2b[k];
                unsigned next_post[2], next_c2b[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned current = h ? pw.y : pw.x, old = h ? cw.y : cw.x;
                    const unsigned v = clamp(__vsubss2(current, old), M2), a = __vmaxs2(v, __vneg2(v));
                    const unsigned holds = ((a & 0xffffu) == unsigned(least[2 * h]) ? 0xffffu : 0u) |
                        ((a >> 16) == unsigned(least[2 * h + 1]) ? 0xffff0000u : 0u);
                    const unsigned magnitude = (send1[h] & ~holds) | (send2[h] & holds);
                    const unsigned flip = ((parity >> (2 * h) & 1u) ? 0xffffu : 0u) | ((parity >> (2 * h + 1) & 1u) ? 0xffff0000u : 0u);
                    const unsigned negative = bp_word_lanes(__vsub2(v, one)) ^ flip;
                    const unsigned message = (magnitude & ~negative) | (__vneg2(magnitude) & negative);
                    unsigned sum = clamp(__vaddss2(v, message), P2);
                    if ((a & 0xffffu) == unsigned(M) || (a >> 16) == unsigned(M)) {
                        const auto wide = [&](int shift) {
                            const auto code = [&](unsigned lanes) { return int(std::int16_t(lanes >> shift)); };
                            return unsigned(fixed_saturate(code(current) + code(message) - code(old), P)) & 0xffffu;
                        };
                        sum = wide(0) | wide(16) << 16;
                    }
                    next_post[h] = sum;
                    next_c2b[h] = message;
                }
                post[c] = make_uint2(next_post[0], next_post[1]);
                c2b[k] = make_uint2(next_c2b[0], next_c2b[1]);
            }
        }
        bp_barrier(width);
    }
    // The strict hard bits of every shot, a column's four in one word.
    auto* hard = reinterpret_cast<unsigned*>(s.hard);
    for (int c = threadIdx.x; c < p.n; c += width) {
        const uint2 pw = post[c];
        const unsigned lo = __vsub2(pw.x, one), hi = __vsub2(pw.y, one);
        hard[c] = ((lo >> 15) & 1u) | ((lo >> 23) & 0x100u) | ((hi << 1) & 0x10000u) | ((hi >> 7) & 0x1000000u);
    }
    bp_barrier(width);
}
// Integer twin of bp_vertical_column_window: same operations, same order,
// parked prefixes and messages in registers; longer columns keep the arrays.
// Slots > 1 (shot slots, bp_integer_vertical_slot_round): the column of shot
// slot `slot`, whose posterior and b2c interleave at x * Slots + slot and whose
// rows, cached edge ids and queued rescans are tagged alike (bp_build_summaries).
template <class T, bool I8, bool Narrow = true, int Slots = 1>
__device__ bool bp_integer_vertical_column_window(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                                  const unsigned char* syndrome, int c,
                                                  BpWaveContext* ctx = nullptr, int slot = 0) {
    const auto at = [slot](int x) { return Slots == 1 ? x : x * Slots + slot; };
    using Code = std::conditional_t<I8, std::int8_t, std::int16_t>;
    const int M = message_ceiling<Narrow, Code>(p), P = posterior_ceiling<Narrow, Code>(p);
    const int start = p.csc_ptr[c], degree = p.csc_ptr[c + 1] - start;
    if (degree > kBpColumnWindow) return false;
    // The column's edge lists, read once: to the compiler a code or byte store
    // below may alias a plan held by reference, which would reload them.
    const int* const edges = p.csc_edge + start;
    const int* const checks = p.csc_ind + start;
    Code* b2c;
    bp::RowSummary<Code>* rows;
    int running;
    if constexpr (I8) {
        b2c = s.quantized_b2c_i8; rows = s.quantized_row_summaries_i8; running = p.quantized_prior_i8[c];
    } else {
        b2c = s.quantized_b2c; rows = s.quantized_row_summaries; running = p.quantized_prior[c];
    }
    // Intermediates stay 32-bit (each saturation already bounds them to the
    // format); a code narrows only where it is stored. A message is a code of
    // its format by construction: its magnitude is a stored |code| or the
    // degree-one code (capped at the message ceiling), offset and Q0.15
    // normalisation only shrink it and a clamp never widens it. Each edge's
    // parked prefix (low half) and message (high half), one register.
    std::uint32_t held[kBpColumnWindow];
#pragma unroll
    for (int i = 0; i < kBpColumnWindow; ++i) {
        if (i < degree) {
            const int k = at(edges[i]), r = checks[i];
            const auto summary = rows[at(r)];
            const auto magnitude = summary.degree <= 1 ? p.degree_one_magnitude
                : static_cast<std::int16_t>(k == summary.min1_edge ? summary.min2_abs : summary.min1_abs);
            const bool negative = (summary.sign_parity != (b2c[k] <= 0)) != (syndrome[r] != 0);
            const int message = fixed_message(p, magnitude, negative);
            held[i] = std::uint16_t(running) | std::uint32_t(message) << 16;
            if (!(I8 && p.sticky_posterior) || (running < P && running > -P))
                running = fixed_saturate(running + message, P);
        }
    }
    if constexpr (I8) s.quantized_posterior_i8[at(c)] = static_cast<Code>(running);
    else s.quantized_posterior[at(c)] = static_cast<Code>(running);
    int suffix = 0;
#pragma unroll
    for (int i = kBpColumnWindow - 1; i >= 0; --i) {
        if (i < degree) {
            const int k = at(edges[i]), r = at(checks[i]);
            const int parked = std::int16_t(held[i]), message = std::int32_t(held[i]) >> 16;
            bp_update_summary(p, b2c, rows[r], r, k, static_cast<Code>(fixed_saturate(parked + suffix, M)), ctx);
            suffix = fixed_saturate(suffix + message, P);
        }
    }
    return true;
}
// The shot-slot round: one round of Slots shots of one integer vertical member
// on the CTA (member_slot_body). Lane t works column slot t / Slots of shot
// slot t % Slots through the strided window; a slot that is not `active` only
// joins. The hard scan writes the active slots' strict bits interleaved, so a
// column's Slots bytes are one word for the caller's check. No bound check and
// no publication: the caller retires slots at round boundaries and exports
// their rows. Every column fits the window and the queue holds every push of a
// wave (Slots x the widest wave's rows): the entry's admission.
template <class T, bool I8, int Slots>
__device__ void bp_integer_vertical_slot_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                               const unsigned char* syndrome, bool active,
                                               BpWaveContext* ctx) {
    const int slot = threadIdx.x % Slots, lane = threadIdx.x / Slots, lanes = blockDim.x / Slots;
    const int width = blockDim.x;
    for (int w = 1; w <= p.waves; ++w) {
        bp_wave_open(ctx, threadIdx.x);
        if (active)
            for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += lanes)
                bp_integer_vertical_column_window<T, I8, true, Slots>(p, s, syndrome, p.order[j], ctx, slot);
        bp_wave_join(ctx, threadIdx.x, width);
        if constexpr (I8) bp_wave_close<Slots>(p, s.quantized_b2c_i8, s.quantized_row_summaries_i8, ctx, threadIdx.x, width);
        else bp_wave_close<Slots>(p, s.quantized_b2c, s.quantized_row_summaries, ctx, threadIdx.x, width);
    }
    if (active)
        for (int c = lane * Slots + slot; c < p.n * Slots; c += width) {
            if constexpr (I8) s.hard[c] = s.quantized_posterior_i8[c] <= 0;
            else s.hard[c] = s.quantized_posterior[c] <= 0;
        }
    bp_barrier(width);
}
// The vertical lane freezes only the forward posterior prefix at saturation;
// the exclude-self suffix and cached bit-to-check messages still update.
// Window: the entry runs integer vertical members, so it holds the register
// window (bp_integer_vertical_column_window); other entries compile without it.
// ctx (null: none) carries the rescan queue and the wave-join bound check.
template <class T, bool Window = false, bool Narrow = true>
__device__ void bp_i8_vertical_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                     const unsigned char* syndrome, int lane, int width,
                                     bool last, BpWaveContext* ctx = nullptr) {
    const int M = message_ceiling<Narrow, std::int8_t>(p), P = posterior_ceiling<Narrow, std::int8_t>(p);
    for (int w = 1; w <= p.waves; ++w) {
        bp_wave_open(ctx, lane);
        for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += width) {
            const int c = p.order[j], start = p.csc_ptr[c], end = p.csc_ptr[c + 1];
            if constexpr (Window)
                if (bp_integer_vertical_column_window<T, true, Narrow>(p, s, syndrome, c, ctx)) continue;
            auto running = p.quantized_prior_i8[c];
            for (int idx = start; idx < end; ++idx) {
                const int edge = p.csc_edge[idx], row = p.csc_ind[idx];
                const auto summary = s.quantized_row_summaries_i8[row];
                const auto magnitude = summary.degree <= 1 ? p.degree_one_magnitude
                    : static_cast<std::int16_t>(edge == summary.min1_edge
                        ? summary.min2_abs : summary.min1_abs);
                const bool negative = (summary.sign_parity !=
                    (s.quantized_b2c_i8[edge] <= 0)) != (syndrome[row] != 0);
                const auto message = static_cast<std::int8_t>(fixed_message(p, magnitude, negative));
                s.quantized_temporary_i8[edge] = running;
                s.quantized_c2b_i8[edge] = message;
                if (!p.sticky_posterior || (running < P && running > -P))
                    running = static_cast<std::int8_t>(
                        fixed_saturate(int(running) + int(message), P));
            }
            s.quantized_posterior_i8[c] = running;
            std::int8_t suffix = 0;
            for (int idx = end - 1; idx >= start; --idx) {
                const int edge = p.csc_edge[idx], row = p.csc_ind[idx];
                bp_update_summary(p, s.quantized_b2c_i8, s.quantized_row_summaries_i8[row],
                    row, edge, static_cast<std::int8_t>(fixed_saturate(
                        int(s.quantized_temporary_i8[edge]) + int(suffix), M)), ctx);
                suffix = static_cast<std::int8_t>(
                    fixed_saturate(int(suffix) + int(s.quantized_c2b_i8[edge]), P));
            }
        }
        // Units in a wave share no check, so their row caches are disjoint.
        bp_wave_join(ctx, lane, width);
        if (bp_wave_close(p, s.quantized_b2c_i8, s.quantized_row_summaries_i8, ctx, lane, width)) return;
    }
    if (last) bp_fixed_refresh_and_publish<T, true>(p, s, lane, width);
    else bp_fixed_refresh_hard<T, true>(p, s, lane, width);
}
// first_round: the call's first round, whose old messages are 0 and unread.
// ctx (null: none): the vertical rounds' rescan queue, and both axes' wave-join
// bound check.
// words (negative: none): the horizontal rounds' tracked check parity, as
// bp_i8_horizontal_round's; Fold, fold its folded check.
template <class T, BpSchedule Schedule, bool Window, bool Narrow, bool Fold = false,
          bool Paired = false>
__device__ void bp_fixed_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                               const unsigned char* syndrome, int lane, int width, bool first_round,
                               bool last, BpWaveContext* ctx = nullptr, int words = -1,
                               bool fold = false) {
    const int M = message_ceiling<Narrow, std::int16_t>(p), P = posterior_ceiling<Narrow, std::int16_t>(p);
    for (int w = 1; w <= p.waves; ++w) {
        bp_wave_open(ctx, lane);
        if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise) {
            if (bp_horizontal_warp_route(p, w, width)) {
                if constexpr (Paired)
                    if (p.wave_begin[w + 1] - p.wave_begin[w] < width / 32) {
                        if (first_round)
                            bp_integer_horizontal_paired_wave<T, false, Narrow, true>(p, s, syndrome, p.wave_begin[w],
                                                                                      p.wave_begin[w + 1], lane, width);
                        else
                            bp_integer_horizontal_paired_wave<T, false, Narrow>(p, s, syndrome, p.wave_begin[w],
                                                                                p.wave_begin[w + 1], lane, width);
                        bp_wave_join(ctx, lane, width);
                        if (bp_wave_left(ctx)) return;
                        continue;
                    }
                if (first_round)
                    bp_integer_horizontal_warp_wave<T, false, Narrow, true>(p, s, syndrome,
                        p.wave_begin[w], p.wave_begin[w + 1], lane, width, words);
                else
                    bp_integer_horizontal_warp_wave<T, false, Narrow>(p, s, syndrome,
                        p.wave_begin[w], p.wave_begin[w + 1], lane, width, words);
                bp_wave_join(ctx, lane, width);
                if (bp_wave_left(ctx)) return;
                continue;
            }
        }
        for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += width) {
            const int unit = p.order[j];
            if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise) {
                const int start = p.csr_ptr[unit], end = p.csr_ptr[unit + 1];
                int min1 = M, min2 = min1;
                int argmin = -1;
                bool parity = syndrome[unit] != 0;
                for (int k = start; k < end; ++k) {
                    const int incoming = fixed_saturate(int(s.quantized_posterior[p.csr_ind[k]]) -
                                                        (first_round ? 0 : int(s.quantized_c2b[k])), M);
                    const int magnitude = incoming < 0 ? -incoming : incoming;
                    s.signs[k] = incoming <= 0;
                    parity ^= incoming <= 0;
                    if (magnitude <= min1) {
                        min2 = min1;
                        min1 = magnitude;
                        argmin = k;
                    } else if (magnitude <= min2)
                        min2 = magnitude;
                }
                for (int k = start; k < end; ++k) {
                    const auto magnitude = static_cast<std::int16_t>(
                        k == argmin ? (end - start <= 1 ? p.degree_one_magnitude : min2) : min1);
                    const auto message = fixed_message(p, magnitude, parity != (s.signs[k] != 0));
                    const int c = p.csr_ind[k];
                    const int old = first_round ? 0 : int(s.quantized_c2b[k]);
                    const int current = s.quantized_posterior[c], next = fixed_saturate(current + message - old, P);
                    s.quantized_posterior[c] = static_cast<std::int16_t>(next);
                    bp_fixed_flip(p, c, current, next, words);
                    s.quantized_c2b[k] = message;
                }
            } else {
                if constexpr (Window)
                    if (bp_integer_vertical_column_window<T, false, Narrow>(p, s, syndrome, unit, ctx)) continue;
                const int start = p.csc_ptr[unit], end = p.csc_ptr[unit + 1];
                std::int16_t running = p.quantized_prior[unit];
                for (int idx = start; idx < end; ++idx) {
                    const int edge = p.csc_edge[idx], r = p.csc_ind[idx];
                    const auto summary = s.quantized_row_summaries[r];
                    std::int16_t minimum =
                        edge == summary.min1_edge ? summary.min2_abs : summary.min1_abs;
                    const bool parity =
                        (summary.sign_parity != (s.quantized_b2c[edge] <= 0)) != (syndrome[r] != 0);
                    if (summary.degree <= 1) minimum = p.degree_one_magnitude;
                    const auto message = fixed_message(p, minimum, parity);
                    s.quantized_temporary[edge] = running;
                    s.quantized_c2b[edge] = message;
                    running = static_cast<std::int16_t>(
                        fixed_saturate(int(running) + int(message), P));
                }
                s.quantized_posterior[unit] = running;
                std::int16_t suffix = 0;
                for (int idx = end - 1; idx >= start; --idx) {
                    const int edge = p.csc_edge[idx];
                    const int r = p.csc_ind[idx];
                    bp_update_summary(p, s.quantized_b2c, s.quantized_row_summaries[r], r, edge,
                        static_cast<std::int16_t>(fixed_saturate(
                            int(s.quantized_temporary[edge]) + int(suffix), M)), ctx);
                    suffix = static_cast<std::int16_t>(
                        fixed_saturate(int(suffix) + int(s.quantized_c2b[edge]), P));
                }
            }
        }
        bp_wave_join(ctx, lane, width);
        if constexpr (Schedule == BpSchedule::SerialVerticalBitwise) {
            if (bp_wave_close(p, s.quantized_b2c, s.quantized_row_summaries, ctx, lane, width)) return;
        } else if (bp_wave_left(ctx)) return;
    }
    if (last) bp_fixed_refresh_and_publish<T, false, Fold>(p, s, lane, width, fold);
    else if (words < 0) bp_fixed_refresh_hard<T, false, Fold>(p, s, lane, width, fold);
}
}  // namespace ldpc::gpu
