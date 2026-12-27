// serial_ensemble_avx2_f64.cpp
//
// serial_ensemble_avx2.cpp for float64: four shots at once.
// The schedule, refill, cutoff and export come from
// serial_ensemble_span_stream.hpp and the row rule from
// bp/cpu/simd/min_sum_row_pair.hpp; this file supplies the round body in
// __m256d.
//
// An unused lane holds a quiet NaN here too, for the reason given in the
// float32 file. The commuting row-pair plan (R = 2) is declined, as for
// float32.
//
// The symbols are explained in serial_ensemble_backend.hpp.

// First: this TU is ISA-flagged (see isa_neutral_std.hpp).
#include "../../isa_neutral_std.hpp"

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/cpu/simd/min_sum_row_pair.hpp"
#include "../../bp/shared/bp_numerics.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <vector>

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr uint64_t kPoisonBits = 0x7ff8000000000001ULL;

// The four-lane mask, built from the low four bits of a lane word. epi64
// throughout: a lane is eight bytes wide here.
__m256d lane_mask(uint32_t bits) {
    const __m256i lane_bits = _mm256_setr_epi64x(1, 2, 4, 8);
    const __m256i selected = _mm256_and_si256(
        _mm256_set1_epi64x(static_cast<long long>(bits)), lane_bits);
    return _mm256_castsi256_pd(
        _mm256_cmpgt_epi64(selected, _mm256_setzero_si256()));
}

// This object's lane vocabulary for the shared min-sum row rule; see the f32
// sibling. MINPD/MAXPD return their second operand on an equal or unordered
// compare, so the operands are swapped to give std::min / std::max.
struct RowLanes {
    using v = __m256d;
    using mask = __m256d;
    static v zero() { return _mm256_setzero_pd(); }
    static v sub(v a, v b) { return _mm256_sub_pd(a, b); }
    static v mul(v a, v b) { return _mm256_mul_pd(a, b); }
    // Emitted as VMINPD/VMAXPD, as the f32 sibling emits its fold:
    // left to the optimiser the pass-1 fold becomes a compare and two blends
    // an edge.
    static v min(v a, v b) {
        v r;
        __asm__("vminpd %2, %1, %0" : "=x"(r) : "x"(b), "x"(a));
        return r;
    }
    static v max(v a, v b) {
        v r;
        __asm__("vmaxpd %2, %1, %0" : "=x"(r) : "x"(b), "x"(a));
        return r;
    }
    static mask lt(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static mask eq(v a, v b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static v select(mask m, v on_true, v on_false) {
        return _mm256_blendv_pd(on_false, on_true, m);
    }
    static v negate_where(mask m, v a) {
        return _mm256_xor_pd(a, _mm256_and_pd(m, _mm256_set1_pd(-0.0)));
    }
};
using RowPair = bp::lanes::MinSumRowPairLanes<RowLanes>;
using RowTransform = bp::lanes::MinSumRowTransform<RowLanes>;

// Width-4 f64 glue for the shared span stream.
struct Avx2SpanTraitsF64 {
    static constexpr int kWidth = 4;
    using Scalar = double;
    static constexpr HorizontalBackendKind kBackend =
        HorizontalBackendKind::Avx2;

    const HorizontalBatchInputF64& input;
    HorizontalBatchOutputF64& output;
    WorkerScratchF64& scratch;

    __m256d poison_vector;
    __m256d zero;
    __m256d sign_bit;
    __m256d offset;
    __m256d normalization;
    __m256d lower_clamp;
    __m256d upper_clamp;
    __m256d degree_one;
    bool default_transform;

    // Set once per span. Written by begin_span() before any body reads them.
    __m256d occupied_mask{};
    __m256d initial_c2b{};
    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule{};
    // The row parities the convergence test keeps across the rounds of a
    // member pass (serial_ensemble_span_stream.hpp, SpanParityState).
    SpanParityState parity_state;

    // -- span setup ------------------------------------------------------
    void begin_span(const size_t* span_shots,
                    int span_size,
                    uint32_t bits) {
        occupied_mask = lane_mask(bits);
        initial_c2b = _mm256_blendv_pd(poison_vector, zero, occupied_mask);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        schedule = member_schedule(input, member);
        span_parity_prepare(input, parity_state);
        parity_state.valid = false;
        // Every occupied lane receives the shared prior; tail lanes are
        // poisoned and must stay poisoned through every active blend.
        for (int bit = 0; bit < input.bit_count; ++bit) {
            __m256d prior = _mm256_set1_pd(
                input.channel_llrs[static_cast<size_t>(bit)]);
            if (bits != 0xfU) {
                prior = _mm256_blendv_pd(poison_vector, prior, occupied_mask);
            }
            _mm256_store_pd(
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth,
                prior);
        }
        // No c2b clear is needed: round zero reads the synthetic initial
        // vector and its first active-blended store writes valid values plus
        // quiet-NaN tail poison.
    }

    // Shared, intrinsic-free: see serial_ensemble_span_stream.hpp.
    void restore_syndrome_bits() {
        span_restore_syndrome_bits(input, scratch);
    }

    void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits) {
        span_write_syndrome_bits(input, scratch, lane_shot, write_bits);
    }

    // -- boundary seeding --------------------------------------------------
    void seed_posterior(uint32_t fresh_bits) {
        const __m256d fresh_mask = lane_mask(fresh_bits);
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const double* const channel_llrs = input.channel_llrs;
        double* const posterior_base = scratch.posterior.data();
        for (int bit = 0; bit < bit_count; ++bit) {
            double* const ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m256d prior = _mm256_set1_pd(
                channel_llrs[static_cast<size_t>(bit)]);
            _mm256_store_pd(
                ptr,
                _mm256_blendv_pd(_mm256_load_pd(ptr), prior, fresh_mask));
        }
    }

    // -- exports -----------------------------------------------------------
    void secs_lane(int lane, std::size_t shot) {
        span_secs_lane<kWidth>(input, output, scratch, lane, shot);
    }

    void export_lanes(const size_t* lane_shot,
                      uint32_t lane_bits,
                      int member_id) {
        if (output.compact_retirement) {
            span_export_compact_lanes<kWidth>(
                input, output, scratch, lane_shot, lane_bits, member_id);
            return;
        }
        int lane_list[static_cast<size_t>(kWidth)];
        const int lane_count = span_lane_list(lane_bits, lane_list);
        // The row index depends on shot and member alone, so it is computed once
        // a lane.
        size_t lane_base[static_cast<size_t>(kWidth)];
        for (int index = 0; index < lane_count; ++index) {
            lane_base[static_cast<size_t>(index)] = output.bit_index(
                lane_shot[static_cast<size_t>(lane_list[index])], member_id,
                input.member_count, input.bit_count);
        }
        for (int bit = 0; bit < input.bit_count; ++bit) {
            alignas(32) double lanes[kWidth];
            _mm256_store_pd(
                lanes,
                _mm256_load_pd(scratch.posterior.data() +
                               static_cast<size_t>(bit) * kWidth));
            for (int index = 0; index < lane_count; ++index) {
                output.posterior_llrs[lane_base[static_cast<size_t>(index)] +
                                      static_cast<size_t>(bit)] =
                    lanes[static_cast<size_t>(lane_list[index])];
            }
        }
    }

    void verify_retained_lanes(uint32_t bits) {
#ifndef NDEBUG
        if (bits == 0xfU) {
            return;
        }
        const int occupied = std::popcount(bits);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const double* lanes =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(std::bit_cast<uint64_t>(
                           lanes[static_cast<size_t>(lane)]) == kPoisonBits);
            }
        }
        for (int edge = 0; edge < input.edge_count; ++edge) {
            const double* lanes =
                scratch.c2b.data() + static_cast<size_t>(edge) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(std::bit_cast<uint64_t>(
                           lanes[static_cast<size_t>(lane)]) == kPoisonBits);
            }
        }
#else
        (void)bits;
#endif
    }

    // -- the round body ----------------------------------------------------
    //
    // `Source` is a template parameter for the same reason as at f32: the
    // fresh-free body compiles to the plain-load instruction stream with no
    // residual predicate, and round zero keeps the load-elided form.
    // `kAllActive` is the f32 object's all-active body: every lane active, so
    // no poison and unblended stores, whatever the c2b source (a Fresh round
    // keeps its fresh-lane c2b blend).
    template <C2bSource Source, bool kAllActive = false>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        // Locals: the compiler cannot prove that the stores below leave the
        // members alone, and would load every constant again after each store.
        const __m256d zero_v = zero;
        const __m256d sign_bit_v = sign_bit;
        const __m256d degree_one_v = degree_one;
        const __m256d bound_v = _mm256_set1_pd(bp::message_bound<double>(input.check_count));
        const __m256d initial_c2b_v = initial_c2b;
        const RowTransform row_transform{
            offset,
            normalization,
            lower_clamp,
            upper_clamp,
            !default_transform,
            input.min_sum_offset > 0.0,
            input.min_sum_clamp > 0.0,
        };
        double* const posterior_base = scratch.posterior.data();
        double* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits = scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = input.csr_ptr;
        const int* const csr_ind = input.csr_ind;

        [[maybe_unused]] const __m256d active_mask = lane_mask(active_bits);
        const __m256d fresh_mask =
            Source == C2bSource::Fresh ? lane_mask(fresh_bits) : zero_v;

        // An active-lane blend, which the all-active body does not need.
        const auto keep_active = [&](__m256d old_value, __m256d new_value) {
            if constexpr (kAllActive) {
                (void)old_value;
                return new_value;
            } else {
                return _mm256_blendv_pd(old_value, new_value, active_mask);
            }
        };

        // One row's live min-sum state; this kernel declines the R = 2 plan,
        // so exactly one is alive per row.
        struct RowState {
            __m256d min1;
            __m256d min2;
            __m256d parity;
            RowPair pair;
            // on_min1 ^ otherwise, and otherwise with the row's parity sign
            // applied: the row constants of emit_edge's select.
            __m256d pair_diff;
            __m256d signed_otherwise;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const double* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return initial_c2b_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return _mm256_load_pd(ptr);
            } else {
                // The fresh lanes read +0: the lane mask is all-ones or
                // all-zero, so clearing them is the blend against zero bit
                // for bit, in one operation with the load folded.
                return _mm256_andnot_pd(fresh_mask, _mm256_load_pd(ptr));
            }
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = _mm256_set1_pd(
                std::numeric_limits<double>::max());
            state.min2 = state.min1;
            state.parity = zero_v;
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        const auto scan_edge = [&](__m256d& min1, __m256d& min2,
                                   __m256d& parity, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const __m256d posterior = _mm256_load_pd(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            const __m256d old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
            const __m256d message = _mm256_sub_pd(posterior, old_c2b);
            const __m256d magnitude = _mm256_andnot_pd(sign_bit_v, message);
            const __m256d sign =
                _mm256_cmp_pd(message, zero_v, _CMP_LE_OQ);

            // Poisoned lanes are masked to +0 first on a partial round
            // (MINPD/MAXPD would otherwise raise FE_INVALID on the quiet
            // NaN); every store is blended on `active_mask`, so the
            // substituted zero is invisible.
            if constexpr (kAllActive) {
                bp::lanes::min_sum_row_fold<RowLanes>(min1, min2, magnitude);
            } else {
                bp::lanes::min_sum_row_fold<RowLanes>(
                    min1, min2, _mm256_and_pd(magnitude, active_mask));
            }
            parity = _mm256_xor_pd(parity, sign);
        };

        // FENV, exactly as at f32: no pair for a degree-zero row, whose
        // +DBL_MAX seed times a normalisation above one would overflow for a
        // message no edge carries.
        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = _mm256_xor_pd(
                state.parity,
                lane_mask(syndrome_bits[static_cast<size_t>(row)]));
            if (state.degree > 0) {
                // The pair forms from the minima clipped at the message
                // bound (MINPD, the bound first; the minima hold no
                // poison); the raw min1 still recognises the argmin edge in
                // pass 2.
                state.pair = bp::lanes::min_sum_row_pair<RowLanes>(
                    _mm256_min_pd(bound_v, state.min1), _mm256_min_pd(bound_v, state.min2),
                    state.degree, degree_one_v, row_transform);
                state.pair_diff = _mm256_xor_pd(state.pair.on_min1,
                                                state.pair.otherwise);
                state.signed_otherwise = _mm256_xor_pd(
                    state.pair.otherwise,
                    _mm256_and_pd(state.parity, sign_bit_v));
            }
        };

        const auto emit_edge = [&](const RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            double* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m256d old_posterior = _mm256_load_pd(posterior_ptr);
            const __m256d old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);

            // Canonical rows name each column once, so this is the
            // difference pass 1 folded.
            const __m256d incoming =
                _mm256_sub_pd(old_posterior, old_c2b);
            const __m256d incoming_sign =
                _mm256_cmp_pd(incoming, zero_v, _CMP_LE_OQ);

            // min_sum_row_message with the on_min1/otherwise select written
            // as otherwise ^ (equal & (on_min1 ^ otherwise)) and the sign as
            // two XORs, the parity half folded into the row constant: the
            // same bits (every mask is all-ones or all-zero a lane) without
            // VBLENDVPD. The row minima and an active lane's magnitude are
            // non-negative ordered doubles (an inactive lane's was masked to
            // +0 in the fold and its store is blended away), on which
            // equality is equality of the bits.
            const __m256d is_min1 = _mm256_castsi256_pd(_mm256_cmpeq_epi64(
                _mm256_castpd_si256(_mm256_andnot_pd(sign_bit_v, incoming)),
                _mm256_castpd_si256(state.min1)));
            const __m256d selected = _mm256_xor_pd(
                state.signed_otherwise,
                _mm256_and_pd(is_min1, state.pair_diff));
            const __m256d new_c2b = _mm256_xor_pd(
                selected, _mm256_and_pd(incoming_sign, sign_bit_v));
            _mm256_store_pd(
                c2b_base + static_cast<size_t>(edge) * kWidth,
                keep_active(old_c2b, new_c2b));

            const __m256d updated_posterior = _mm256_add_pd(
                old_posterior, _mm256_sub_pd(new_c2b, old_c2b));
            _mm256_store_pd(posterior_ptr,
                            keep_active(old_posterior, updated_posterior));
        };

        const auto run_row = [&](int row) {
            RowState state = begin_row(row);
            // Pass 1 over kChains interleaved (min1, min2) accumulators. The
            // fold is a loop-carried MINPD chain of four cycles an edge that
            // the rest of the edge's work cannot hide; dealing the edges
            // round-robin over independent pairs and merging them once a row
            // divides that latency. The merged min1/min2 are the two smallest
            // magnitudes of the row's multiset (with the +DBL_MAX seeds),
            // exactly what one chain leaves: every value the fold sees is a
            // non-negative ordered double (an inactive lane's is the masked
            // +0), on which MINPD/MAXPD are a pair of order statistics, so the
            // grouping cannot change a bit. Parity is an XOR.
            constexpr int kChains = 2;
            __m256d chain_min1[kChains];
            __m256d chain_min2[kChains];
            for (int chain = 0; chain < kChains; ++chain) {
                chain_min1[chain] = state.min1;
                chain_min2[chain] = state.min2;
            }
            __m256d parity = zero_v;
            int scan = state.start;
            for (; scan + kChains <= state.end; scan += kChains) {
                for (int chain = 0; chain < kChains; ++chain) {
                    scan_edge(chain_min1[chain], chain_min2[chain], parity,
                              scan + chain);
                }
            }
            for (int chain = 0; scan < state.end; ++scan, ++chain) {
                scan_edge(chain_min1[chain], chain_min2[chain], parity, scan);
            }
            for (int chain = 1; chain < kChains; ++chain) {
                // The other chain's min1 folds as a magnitude; its min2 can
                // only lower min2.
                bp::lanes::min_sum_row_fold<RowLanes>(
                    chain_min1[0], chain_min2[0], chain_min1[chain]);
                chain_min2[0] = RowLanes::min(chain_min2[0], chain_min2[chain]);
            }
            state.min1 = chain_min1[0];
            state.min2 = chain_min2[0];
            state.parity = parity;
            fold_syndrome(state, row);
            for (int edge = state.start; edge < state.end; ++edge) {
                emit_edge(state, edge);
            }
        };

        // Declines the member's R = 2 row-pair plan for the size of its
        // code, as the f32 objects do; byte-exact either way, because
        // a plan groups adjacent commuting rows and never reorders them.
        for_each_scheduled_unit(schedule, run_row);
    }

    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        // One branch per round. A round with all
        // four lanes active runs the unblended body, for every source.
        if (active_bits == 0xfU) {
            if (source == C2bSource::Initial) {
                round_body<C2bSource::Initial, true>(active_bits, fresh_bits);
            } else if (source == C2bSource::Plain) {
                round_body<C2bSource::Plain, true>(active_bits, fresh_bits);
            } else {
                round_body<C2bSource::Fresh, true>(active_bits, fresh_bits);
            }
            return;
        }
        switch (source) {
            case C2bSource::Initial:
                round_body<C2bSource::Initial>(active_bits, fresh_bits);
                break;
            case C2bSource::Plain:
                round_body<C2bSource::Plain>(active_bits, fresh_bits);
                break;
            default:
                round_body<C2bSource::Fresh>(active_bits, fresh_bits);
                break;
        }
    }

    // The per-ISA half of the per-bit lane-bitmask convergence test.
    // `_mm256_movemask_pd` of the ordered `<= +0.0` compare, so every
    // lane's hard decision is the strict `<= 0` bit,
    // including the tail lanes, whose quiet-NaN poison compares false
    // under the ordered predicate.
    //
    // Four bits a step, as the f32 sibling: the pass is bound by its stores,
    // so a step writes its four decision masks as one 64-bit store (the masks
    // are little-endian uint16 neighbours) and its four history vectors back
    // to back. The non-finite lanes are ORed in a vector (the exponent
    // compare of span_nonfinite_lanes(), one movemask at the end).
    void build_decision_bits() {
        const __m256d zero_v = zero;
        const double* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        // The fused round-minimum fold (WorkerScratch::fused_history):
        // min(posterior, held), posterior first, as the rule reads, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        double* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const __m256i exponent = _mm256_set1_epi64x(0x7ff0000000000000LL);
        __m256i nonfinite = _mm256_setzero_si256();
        const auto note = [&](__m256d value) {
            nonfinite = _mm256_or_si256(
                nonfinite,
                _mm256_cmpeq_epi64(
                    _mm256_and_si256(_mm256_castpd_si256(value), exponent),
                    exponent));
        };
        const auto decide = [&](__m256d value) {
            return static_cast<uint64_t>(static_cast<unsigned>(
                _mm256_movemask_pd(_mm256_cmp_pd(value, zero_v, _CMP_LE_OQ))));
        };
        const auto store_decisions = [&](int bit, uint64_t m0, uint64_t m1,
                                         uint64_t m2, uint64_t m3) {
            const uint64_t packed = m0 | (m1 << 16U) | (m2 << 32U) | (m3 << 48U);
            __builtin_memcpy(decision + static_cast<size_t>(bit), &packed,
                             sizeof(packed));
        };
        int bit = 0;
        if (history == nullptr) {
            for (; bit + 4 <= bit_count; bit += 4) {
                const double* const p =
                    posterior_base + static_cast<size_t>(bit) * kWidth;
                const __m256d v0 = _mm256_load_pd(p);
                const __m256d v1 = _mm256_load_pd(p + kWidth);
                const __m256d v2 = _mm256_load_pd(p + 2 * kWidth);
                const __m256d v3 = _mm256_load_pd(p + 3 * kWidth);
                note(v0);
                note(v1);
                note(v2);
                note(v3);
                store_decisions(bit, decide(v0), decide(v1), decide(v2),
                                decide(v3));
            }
            for (; bit < bit_count; ++bit) {
                const __m256d value = _mm256_load_pd(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                note(value);
                decision[static_cast<size_t>(bit)] =
                    static_cast<uint16_t>(decide(value));
            }
        } else {
            const __m256d fresh = lane_mask(scratch.fused_fresh);
            // The blend against the fresh lanes as and/andnot/or: the mask is
            // all-ones or all-zero a lane, so the bits are VBLENDVPD's.
            const auto fold = [&](__m256d value, const double* held) {
                return _mm256_or_pd(
                    _mm256_andnot_pd(fresh,
                                     _mm256_min_pd(value, _mm256_load_pd(held))),
                    _mm256_and_pd(fresh, value));
            };
            for (; bit + 4 <= bit_count; bit += 4) {
                const double* const p =
                    posterior_base + static_cast<size_t>(bit) * kWidth;
                double* const held = history + static_cast<size_t>(bit) * kWidth;
                const __m256d v0 = _mm256_load_pd(p);
                const __m256d v1 = _mm256_load_pd(p + kWidth);
                const __m256d v2 = _mm256_load_pd(p + 2 * kWidth);
                const __m256d v3 = _mm256_load_pd(p + 3 * kWidth);
                note(v0);
                note(v1);
                note(v2);
                note(v3);
                const __m256d h0 = fold(v0, held);
                const __m256d h1 = fold(v1, held + kWidth);
                const __m256d h2 = fold(v2, held + 2 * kWidth);
                const __m256d h3 = fold(v3, held + 3 * kWidth);
                _mm256_store_pd(held, h0);
                _mm256_store_pd(held + kWidth, h1);
                _mm256_store_pd(held + 2 * kWidth, h2);
                _mm256_store_pd(held + 3 * kWidth, h3);
                store_decisions(bit, decide(v0), decide(v1), decide(v2),
                                decide(v3));
            }
            for (; bit < bit_count; ++bit) {
                const __m256d value = _mm256_load_pd(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                note(value);
                double* const held = history + static_cast<size_t>(bit) * kWidth;
                _mm256_store_pd(held, fold(value, held));
                decision[static_cast<size_t>(bit)] =
                    static_cast<uint16_t>(decide(value));
            }
        }
        scratch.lane_nonfinite = static_cast<uint32_t>(
            _mm256_movemask_pd(_mm256_castsi256_pd(nonfinite)));
        scratch.lane_nonfinite_valid = true;
    }

    // Packed lane convergence at the exact full-iteration checkpoint, on the
    // row parities kept across the rounds of the member pass (the f32
    // sibling's incremental test; span_convergence_fold()'s answer).
    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
        if (!parity_state.valid) {
            span_parity_rebuild(input, parity_state,
                                scratch.decision_bits.data());
        }
        return span_parity_test_avx2(parity_state,
                                     scratch.decision_bits.data(),
                                     input.bit_count,
                                     scratch.syndrome_lane_bits.data(),
                                     input.check_count, active_bits);
    }
};

}  // namespace

// The any-axis horizontal adapter at width 4 / float64; see the
// AVX-512 sibling for why it exists. The poison lane value is this object's
// own: AVX2 has no store masking, so an inactive lane still passes through
// the arithmetic and must be a quiet NaN that no `_OQ` comparison can turn
// into a minimum.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx2_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool default_transform) {
    const double poison = std::bit_cast<double>(kPoisonBits);
    return std::make_unique<SpanTraitsForwarder<Avx2SpanTraitsF64>>(
        Avx2SpanTraitsF64{
            input,
            output,
            scratch,
            _mm256_set1_pd(poison),
            _mm256_setzero_pd(),
            _mm256_set1_pd(-0.0),
            _mm256_set1_pd(input.min_sum_offset),
            _mm256_set1_pd(input.min_sum_normalization),
            _mm256_set1_pd(-input.min_sum_clamp),
            _mm256_set1_pd(input.min_sum_clamp),
            _mm256_set1_pd(bp::degree_one_min_sum_magnitude<double>()),
            default_transform,
        });
}

HorizontalBatchReport run_horizontal_batch_avx2_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    // The driver (preflight, stable compaction, the zero-syndrome fast
    // path, the worker partition, the launch forms and the metric reduction)
    // is the f32 objects' driver, instantiated here so everything it
    // inlines is compiled with this TU's -mavx2.
    const double poison = std::bit_cast<double>(kPoisonBits);
    return run_horizontal_batch_cross_shot<Avx2SpanTraitsF64>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF64& scratch, bool default_transform) {
            return Avx2SpanTraitsF64{
                input,
                output,
                scratch,
                _mm256_set1_pd(poison),
                _mm256_setzero_pd(),
                _mm256_set1_pd(-0.0),
                _mm256_set1_pd(input.min_sum_offset),
                _mm256_set1_pd(input.min_sum_normalization),
                _mm256_set1_pd(-input.min_sum_clamp),
                _mm256_set1_pd(input.min_sum_clamp),
                _mm256_set1_pd(bp::degree_one_min_sum_magnitude<double>()),
                default_transform,
            };
        });
}

}  // namespace ldpc::ensemble_simd::detail
