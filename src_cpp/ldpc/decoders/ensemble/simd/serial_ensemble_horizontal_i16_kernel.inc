// serial_ensemble_horizontal_i16_kernel.inc
//
// Horizontal serial min-sum for ensembles over many shots at once, int16. The
// units serial_ensemble_avx2_i16.cpp, _avx512_i16.cpp and _neon_i16.cpp include
// this one body, each with its own vector type.
//
// - The result must equal the scalar int16 code
//   (run_horizontal_batch_scalar<int16_t>) byte for byte. Every step below has
//   one scalar counterpart in bp_fixed_point.hpp, which that code executes. It
//   does not equal the float32 kernel, whose messages are not quantised.
// - The row rule is bp/cpu/simd/min_sum_row_pair.hpp over the int16 operations:
//   the first pass folds min1, min2 and the parity, and the second selects by
//   equality with min1 and applies the sign.
// - `adds` and `subs` saturate, and max(v, -32767) follows every operation
//   whose result is stored or whose magnitude is taken. abs() therefore never
//   meets -32768.
//
// The symbols are explained in serial_ensemble_backend.hpp. The default format
// Q10.5 has five fraction bits: steps of 1/32, up to +/-1023.97.

// First: the including TU is ISA-flagged (see isa_neutral_std.hpp).
#include "../../isa_neutral_std.hpp"

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/shared/bp_fixed_point.hpp"
#include "../../bp/cpu/simd/i16_lane_vector.hpp"
#include "../../bp/cpu/simd/min_sum_row_pair.hpp"
#include "../../../core/error.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

// The AVX2 width-16 object alone takes the steps marked with this macro: the
// row parities kept across the rounds of a member pass (the float objects'
// incremental convergence test; its record holds uint16 decision masks, this
// width's), the four-bit decision step and the and-not Fresh read. They are
// the same integers either way; the AVX-512BW and NEON wrappers compile the
// body without them.
#if !defined(LDPC_ENSEMBLE_I16_AVX512_W32) && \
    !defined(LDPC_ENSEMBLE_I16_NEON_W8)
#define LDPC_ENSEMBLE_I16_AVX2_W16 1
#endif

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr int kWidth = kI16CrossShotWidth;

// What an unused lane holds: -32768, which no message can be. Stores write
// whole registers, so on a round with a stopped lane a blend restores that
// lane's bits. This value lets a debug build see that it did.
constexpr std::int16_t kPoisonValue = kFixedPointPoison;
constexpr uint32_t kAllLanes = kI16AllLaneBits;

// This object's lane vocabulary for the shared min-sum row rule is
// I16RowLanes, with the RowPairI16 / RowTransformI16 aliases
// (i16_lane_vector.hpp); the AVX2 int16 node lane runs the same adapter.

// Width-specialised integer glue for the shared span stream. Everything here is
// per-TU by necessity (intrinsics, poison, the round body); the lane
// bookkeeping, boundary events and drain are not, and live in the skeleton
// header.
struct HorizontalSpanTraitsI16 {
    static constexpr int kWidth = kI16CrossShotWidth;
    // The lane value type this object streams; the shared span stream and
    // the driver take every view type from it.
    using Scalar = std::int16_t;
    // The driver template reports provenance from the traits, so the width
    // and the backend name it publishes cannot disagree.
    static constexpr HorizontalBackendKind kBackend = kI16CrossShotBackend;

    const HorizontalBatchInputI16& input;
    HorizontalBatchOutputI16& output;
    WorkerScratchI16& scratch;

    I16Vector poison_vector;
    I16Vector zero;
    // `set1(1)`: the strict sign test `v <= 0` is `cmpgt(1, v)`, matching the
    // scalar oracle without a less-than-or-equal vector primitive.
    I16Vector one;
    I16Vector offset;
    I16Vector normalization;
    // `set1(-mag_max)`: the symmetric repair's floor.
    I16Vector magnitude_floor;
    I16Vector clamp_low;
    I16Vector clamp_high;
    I16Vector degree_one;
    I16Vector sentinel;
    bool has_offset;
    bool has_normalization;
    bool has_clamp;

    // Set once per span. Written by begin_span() before any body reads them.
    I16Mask occupied_mask{};
    I16Vector initial_c2b{};

    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule{};
#if defined(LDPC_ENSEMBLE_I16_AVX2_W16)
    // The row parities the convergence test keeps across the rounds of a
    // member pass (serial_ensemble_span_stream.hpp, SpanParityState).
    SpanParityState parity_state;
#endif

    // -- span setup --------------------------------------------------------
    void begin_span(const size_t* span_shots,
                    int span_size,
                    uint32_t bits) {
        occupied_mask = i16m_lane(bits);
        initial_c2b = i16v_blend(poison_vector, zero, occupied_mask);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        schedule = member_schedule(input, member);
#if defined(LDPC_ENSEMBLE_I16_AVX2_W16)
        span_parity_prepare(input, parity_state);
        parity_state.valid = false;
#endif
        // Every occupied lane receives the shared quantised prior. Tail lanes
        // are poisoned and must remain poisoned through every active blend.
        for (int bit = 0; bit < input.bit_count; ++bit) {
            I16Vector prior = i16v_set1(
                input.channel_llrs[static_cast<size_t>(bit)]);
            if (bits != kAllLanes) {
                prior = i16v_blend(poison_vector, prior,
                                           occupied_mask);
            }
            i16v_store(
                reinterpret_cast<I16Vector*>(
                    scratch.posterior.data() +
                    static_cast<size_t>(bit) * kWidth),
                prior);
        }
        // No c2b clear is needed. On round zero every edge reads the
        // synthetic initial_c2b vector and its first active-blended store
        // writes valid values plus the tail poison.
    }

    // Shared, intrinsic-free: see serial_ensemble_span_stream.hpp.
    void restore_syndrome_bits() {
        span_restore_syndrome_bits(input, scratch);
    }

    void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits) {
        span_write_syndrome_bits(input, scratch, lane_shot, write_bits);
    }

    // -- boundary seeding --------------------------------------------------
    //
    // One pass over the posterior, whatever the lane count: load, blend the
    // broadcast prior into the fresh lanes, store. Every other lane comes back
    // bit-exactly: only a seed may change a lane that has stopped. c2b is not
    // touched: the fresh lane's first round reads +0 through the round body.
    void seed_posterior(uint32_t fresh_bits) {
        const I16Mask fresh_mask = i16m_lane(fresh_bits);
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const std::int16_t* const channel_llrs = input.channel_llrs;
        std::int16_t* const posterior_base = scratch.posterior.data();
        for (int bit = 0; bit < bit_count; ++bit) {
            std::int16_t* const ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const I16Vector prior = i16v_set1(
                channel_llrs[static_cast<size_t>(bit)]);
            i16v_store(
                reinterpret_cast<I16Vector*>(ptr),
                i16v_blend(
                    i16v_load(
                        reinterpret_cast<const I16Vector*>(ptr)),
                    prior, fresh_mask));
        }
    }

    // -- exports -----------------------------------------------------------
    void secs_lane(int lane, std::size_t shot) {
        span_secs_lane<kWidth>(input, output, scratch, lane, shot);
    }

    // The exported row is still the message format; dequantisation belongs to
    // the member-posterior boundary in the caller, where the float tail
    // begins.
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
            const std::int16_t* const lanes =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            for (int index = 0; index < lane_count; ++index) {
                output.posterior_llrs[lane_base[static_cast<size_t>(index)] +
                                      static_cast<size_t>(bit)] =
                    lanes[static_cast<size_t>(lane_list[index])];
            }
        }
    }

    void verify_retained_lanes(uint32_t bits) {
#ifndef NDEBUG
        if (bits == kAllLanes) {
            return;
        }
        const int occupied = std::popcount(bits);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const std::int16_t* lanes =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(lanes[static_cast<size_t>(lane)] == kPoisonValue);
            }
        }
        for (int edge = 0; edge < input.edge_count; ++edge) {
            const std::int16_t* lanes =
                scratch.c2b.data() + static_cast<size_t>(edge) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(lanes[static_cast<size_t>(lane)] == kPoisonValue);
            }
        }
#else
        (void)bits;
#endif
    }

    // -- the round body ----------------------------------------------------
    //
    // `Source` is a template parameter so the fresh-free body compiles with
    // no residual predicate: the c2b read is a plain load, and the blend
    // against the fresh mask exists only in the body that has fresh lanes to
    // serve. Round zero keeps the load-elided form.
    //
    // `kAllActive` is the round every one of whose lanes is active, whatever
    // its c2b source (run_round decides). An active lane is an occupied lane,
    // so no lane holds poison and every active blend is the identity: the
    // body stores unblended. A Fresh round keeps its fresh-lane c2b blend;
    // partial rounds keep the active blend.
    template <C2bSource Source, bool kAllActive = false>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        // Locals: the compiler cannot prove that the stores below leave the
        // members alone, and would load every constant again after each store.
        const I16Vector one_v = one;
        const I16Vector magnitude_floor_v = magnitude_floor;
        const I16Vector degree_one_v = degree_one;
        const I16Vector sentinel_v = sentinel;
        const I16Vector initial_c2b_v = initial_c2b;
        // The transform is skipped whenever the offset and the normalisation
        // are both the identity, whatever the clamp.
        const RowTransformI16 row_transform{
            offset,
            normalization,
            clamp_low,
            clamp_high,
            has_offset || has_normalization,
            has_offset,
            has_clamp,
        };
        std::int16_t* const posterior_base = scratch.posterior.data();
        std::int16_t* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = input.csr_ptr;
        const int* const csr_ind = input.csr_ind;

        [[maybe_unused]] const I16Mask active_mask = i16m_lane(active_bits);
        const I16Mask fresh_mask =
            Source == C2bSource::Fresh ? i16m_lane(fresh_bits) : i16m_none();

        // An active-lane blend, which the all-active body does not need.
        const auto keep_active = [&](I16Vector old_value,
                                     I16Vector new_value) {
            if constexpr (kAllActive) {
                (void)old_value;
                return new_value;
            } else {
                return i16v_blend(old_value, new_value, active_mask);
            }
        };

        // One row's live min-sum state. No argmin is kept: pass 2 selects by
        // equality with min1 (min_sum_row_pair.hpp).
        struct RowState {
            I16Vector min1;
            I16Vector min2;
            // The row's pair, formed once where min1/min2 die.
            RowPairI16 pair;
            I16Mask parity;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const std::int16_t* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return initial_c2b_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return i16v_load(
                    reinterpret_cast<const I16Vector*>(ptr));
            } else {
#if defined(LDPC_ENSEMBLE_I16_AVX2_W16)
                // The fresh lanes read 0: the lane mask is all-ones or
                // all-zero, so clearing them is the blend against zero bit
                // for bit, in one operation with the load folded.
                return _mm256_andnot_si256(
                    fresh_mask,
                    i16v_load(reinterpret_cast<const I16Vector*>(ptr)));
#else
                return i16v_blend(
                    i16v_load(
                        reinterpret_cast<const I16Vector*>(ptr)),
                    i16v_zero(), fresh_mask);
#endif
            }
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = sentinel_v;
            state.min2 = sentinel_v;
            state.parity = i16m_none();
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        // message_difference(): saturating subtract, then the symmetric
        // repair that makes abs() safe. Pass 2 recomputes the same value:
        // canonical rows name each column once, so neither operand has
        // changed since pass 1 read it.
        const auto difference = [&](I16Vector posterior, I16Vector old_c2b) {
            return i16v_max(i16v_subs(posterior, old_c2b), magnitude_floor_v);
        };

        const auto scan_edge = [&](RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const I16Vector posterior = i16v_load(
                reinterpret_cast<const I16Vector*>(
                    posterior_base + static_cast<size_t>(bit) * kWidth));
            const I16Vector old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
            const I16Vector message = difference(posterior, old_c2b);
            bp::lanes::min_sum_row_fold<I16RowLanes>(
                state.min1, state.min2, i16v_abs(message));
            // The strict sign test `v <= 0` is `1 > v`.
            state.parity = i16m_xor(state.parity, i16v_cmpgt(one_v, message));
        };

        // A degree-zero row has no edge and forms no pair.
        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = i16m_xor(
                state.parity,
                i16m_lane(syndrome_bits[static_cast<size_t>(row)]));
            if (state.degree > 0) {
                state.pair = bp::lanes::min_sum_row_pair<I16RowLanes>(
                    state.min1, state.min2, state.degree, degree_one_v,
                    row_transform);
            }
        };

        const auto emit_edge = [&](const RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            std::int16_t* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const I16Vector old_posterior = i16v_load(
                reinterpret_cast<const I16Vector*>(posterior_ptr));
            const I16Vector old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);

            const I16Vector incoming = difference(old_posterior, old_c2b);
            const I16Mask negative =
                i16m_xor(state.parity, i16v_cmpgt(one_v, incoming));
            const I16Vector new_c2b =
                bp::lanes::min_sum_row_message<I16RowLanes>(
                    state.pair, i16v_abs(incoming), state.min1, negative);
            i16v_store(
                reinterpret_cast<I16Vector*>(
                    c2b_base + static_cast<size_t>(edge) * kWidth),
                keep_active(old_c2b, new_c2b));

            // message_advance(): one wide old-posterior + new - old
            // expression and one final saturation. Reusing `incoming` here
            // would nest a saturated subtract and add, which loses
            // cancellation information at the lane boundary.
            i16v_store(
                reinterpret_cast<I16Vector*>(posterior_ptr),
                keep_active(old_posterior,
                            i16v_adddelta(old_posterior, new_c2b, old_c2b)));
        };

        const auto run_row = [&](int row) {
            RowState state = begin_row(row);
            for (int edge = state.start; edge < state.end; ++edge) {
                scan_edge(state, edge);
            }
            fold_syndrome(state, row);
            for (int edge = state.start; edge < state.end; ++edge) {
                emit_edge(state, edge);
            }
        };

        // This kernel walks the order one row at a time. A row-pair plan only
        // groups adjacent rows that commute, so the result is the same.
        for_each_scheduled_unit(schedule, run_row);
    }

    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        // One branch per round. A round with every
        // lane active runs the unblended body, for every source.
        if (active_bits == kAllLanes) {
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

    // The per-ISA half of the per-bit lane-bitmask convergence test. The
    // predicate is `posterior <= 0`, the same strict rule the oracle and the
    // f32 object use. AVX2 packs its sixteen predicates; AVX-512BW extracts
    // the native 32-bit word, including lane 31.
    void build_decision_bits() {
        const I16Vector one_v = one;
        const std::int16_t* const posterior_base = scratch.posterior.data();
        SpanDecisionBits<kWidth>* const decision =
            span_decision_bits<kWidth>(scratch);
#if defined(LDPC_ENSEMBLE_I16_AVX2_W16)
        // Four bits a step: the pass is bound by its stores, so a step writes
        // its four decision masks as one 64-bit store (little-endian uint16
        // neighbours) and, under the fused round-minimum fold, its four
        // history vectors back to back. The same masks and the same history.
        static_assert(sizeof(SpanDecisionBits<kWidth>) == 2);
        std::int16_t* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        const I16Mask fresh =
            history != nullptr ? i16m_lane(scratch.fused_fresh)
                               : i16m_none();
        const int bit_count = input.bit_count;
        const auto load = [&](int bit) {
            return i16v_load(reinterpret_cast<const I16Vector*>(
                posterior_base + static_cast<size_t>(bit) * kWidth));
        };
        const auto decide = [&](I16Vector value) {
            return static_cast<std::uint64_t>(
                i16m_bits(i16v_cmpgt(one_v, value)));
        };
        const auto fold = [&](I16Vector value, int bit) {
            return i16v_blend(
                i16v_min(value,
                         i16v_load(reinterpret_cast<const I16Vector*>(
                             history + static_cast<size_t>(bit) * kWidth))),
                value, fresh);
        };
        const auto keep = [&](int bit, I16Vector value) {
            i16v_store(reinterpret_cast<I16Vector*>(
                           history + static_cast<size_t>(bit) * kWidth),
                       value);
        };
        int bit = 0;
        for (; bit + 4 <= bit_count; bit += 4) {
            const I16Vector v0 = load(bit);
            const I16Vector v1 = load(bit + 1);
            const I16Vector v2 = load(bit + 2);
            const I16Vector v3 = load(bit + 3);
            if (history != nullptr) {
                const I16Vector h0 = fold(v0, bit);
                const I16Vector h1 = fold(v1, bit + 1);
                const I16Vector h2 = fold(v2, bit + 2);
                const I16Vector h3 = fold(v3, bit + 3);
                keep(bit, h0);
                keep(bit + 1, h1);
                keep(bit + 2, h2);
                keep(bit + 3, h3);
            }
            const std::uint64_t packed =
                decide(v0) | (decide(v1) << 16U) | (decide(v2) << 32U) |
                (decide(v3) << 48U);
            __builtin_memcpy(decision + static_cast<size_t>(bit), &packed,
                             sizeof(packed));
        }
        for (; bit < bit_count; ++bit) {
            const I16Vector value = load(bit);
            if (history != nullptr) {
                keep(bit, fold(value, bit));
            }
            decision[static_cast<size_t>(bit)] =
                static_cast<SpanDecisionBits<kWidth>>(decide(value));
        }
#else
        // The fused round-minimum fold (WorkerScratch::fused_history): the
        // integer min, exact on codes, and the posterior itself in the lanes
        // this round seeded (fused_fresh).
        std::int16_t* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history != nullptr) {
            const I16Mask fresh = i16m_lane(scratch.fused_fresh);
            const int bit_count = input.bit_count;
            for (int bit = 0; bit < bit_count; ++bit) {
                const I16Vector value = i16v_load(
                    reinterpret_cast<const I16Vector*>(
                        posterior_base + static_cast<size_t>(bit) * kWidth));
                I16Vector* const held = reinterpret_cast<I16Vector*>(
                    history + static_cast<size_t>(bit) * kWidth);
                i16v_store(held, i16v_blend(i16v_min(value, i16v_load(held)),
                                            value, fresh));
                decision[static_cast<size_t>(bit)] =
                    static_cast<SpanDecisionBits<kWidth>>(
                        i16m_bits(i16v_cmpgt(one_v, value)));
            }
            return;
        }
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const I16Mask predicate = i16v_cmpgt(
                one_v,
                i16v_load(reinterpret_cast<const I16Vector*>(
                    posterior_base + static_cast<size_t>(bit) * kWidth)));
            decision[static_cast<size_t>(bit)] =
                static_cast<SpanDecisionBits<kWidth>>(i16m_bits(predicate));
        }
#endif
    }

    // Packed lane convergence at the exact full-iteration checkpoint. A lane
    // is a GF(2) bit mask: XOR accumulates every canonical row coordinate.
    // The fold is intrinsic-free and shared.
    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
#if defined(LDPC_ENSEMBLE_I16_AVX2_W16)
        // The row parities kept across the rounds of the member pass: the
        // first test of a pass derives every row's parity, every later one
        // folds only the decision masks that changed. span_convergence_fold()'s
        // answer.
        if (!parity_state.valid) {
            span_parity_rebuild(input, parity_state,
                                span_decision_bits<kWidth>(scratch));
        }
        return span_parity_test_avx2(
            parity_state, span_decision_bits<kWidth>(scratch),
            input.bit_count, scratch.syndrome_lane_bits.data(),
            input.check_count, active_bits);
#else
        return span_convergence_fold(input, span_decision_bits<kWidth>(scratch),
                                     scratch.syndrome_lane_bits.data(),
                                     active_bits);
#endif
    }
};

}  // namespace

#if defined(LDPC_ENSEMBLE_I16_AVX512_W32)
HorizontalBatchReport run_horizontal_batch_avx512_i16(
#elif defined(LDPC_ENSEMBLE_I16_NEON_W8)
HorizontalBatchReport run_horizontal_batch_neon_i16(
#else
HorizontalBatchReport run_horizontal_batch_avx2_i16(
#endif
    const HorizontalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    // The driver (preflight, stable compaction, the zero-syndrome fast
    // path, the worker partition, the launch forms and the metric reduction)
    // lives once in run_horizontal_batch_cross_shot(). This TU supplies
    // only the width-specialised integer traits factory.
    return run_horizontal_batch_cross_shot<HorizontalSpanTraitsI16>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchI16& scratch, bool default_transform) {
            // The row transform is resolved from the three flags below.
            (void)default_transform;
            return HorizontalSpanTraitsI16{
                input,
                output,
                scratch,
                i16v_set1(kPoisonValue),
                i16v_zero(),
                i16v_set1(1),
                i16v_set1(input.min_sum_offset),
                i16v_set1(input.fixed_point.normalization_q15),
                i16v_set1(-kFixedPointMagnitudeMax),
                i16v_set1(
                    static_cast<short>(-input.min_sum_clamp)),
                i16v_set1(input.min_sum_clamp),
                i16v_set1(
                    input.fixed_point.degree_one_magnitude),
                i16v_set1(
                    message_minimum_sentinel<std::int16_t>()),
                input.min_sum_offset > 0,
                input.fixed_point.normalization_q15 != 0,
                input.min_sum_clamp > 0,
            };
        });
}

#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include "serial_ensemble_i16_exports_neon.inc"
#endif

#if !defined(LDPC_ENSEMBLE_I16_AVX512_W32) && \
    !defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include "serial_ensemble_i16_exports_avx2.inc"
#endif

#undef LDPC_ENSEMBLE_I16_AVX2_W16

}  // namespace ldpc::ensemble_simd::detail
