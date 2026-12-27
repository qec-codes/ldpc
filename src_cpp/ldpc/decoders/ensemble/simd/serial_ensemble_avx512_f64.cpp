// serial_ensemble_avx512_f64.cpp
//
// serial_ensemble_avx512.cpp for float64: eight shots at once.
// The schedule, refill, cutoff and export come from
// serial_ensemble_span_stream.hpp and the row rule from
// bp/cpu/simd/min_sum_row_pair.hpp; this file supplies the round body.
//
// A round whose lanes are all active stores without a mask. Every other round
// must mask its stores, which keeps the unused lanes as they are, and sets
// their magnitudes to zero before the fold. The commuting row-pair plan (R = 2)
// is declined, as for float32.
//
// The symbols are explained in serial_ensemble_backend.hpp.

// First: this TU is ISA-flagged (see isa_neutral_std.hpp).
#include "../../isa_neutral_std.hpp"

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/shared/bp_numerics.hpp"
#include "../../bp/cpu/simd/min_sum_row_pair.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <vector>

namespace ldpc::ensemble_simd::detail {
namespace {

// std::min/max return the first operand on ties and unordered compares.
// AVX-512 MIN/MAX return the second, so reverse their operands as on AVX2.
struct RowLanes {
    using v = __m512d;
    using mask = __mmask8;
    static v zero() { return _mm512_setzero_pd(); }
    static v sub(v a, v b) { return _mm512_sub_pd(a, b); }
    static v mul(v a, v b) { return _mm512_mul_pd(a, b); }
    static v min(v a, v b) { return _mm512_min_pd(b, a); }
    static v max(v a, v b) { return _mm512_max_pd(b, a); }
    static mask lt(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static mask eq(v a, v b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
    static v select(mask m, v on_true, v on_false) {
        return _mm512_mask_blend_pd(m, on_false, on_true);
    }
    static v negate_where(mask m, v a) {
        return _mm512_mask_xor_pd(a, m, a, _mm512_set1_pd(-0.0));
    }
};
using RowPair = bp::lanes::MinSumRowPairLanes<RowLanes>;
using RowTransform = bp::lanes::MinSumRowTransform<RowLanes>;


// Width-8 f64 glue for the shared span stream; the mirror of
// Avx512SpanTraits at eight-byte lanes.
struct Avx512SpanTraitsF64 {
    static constexpr int kWidth = 8;
    using Scalar = double;
    static constexpr HorizontalBackendKind kBackend =
        HorizontalBackendKind::Avx512;

    const HorizontalBatchInputF64& input;
    HorizontalBatchOutputF64& output;
    WorkerScratchF64& scratch;

    __m512d zero;
    __m512d sign_bit;
    __m512d offset;
    __m512d normalization;
    __m512d lower_clamp;
    __m512d upper_clamp;
    __m512d degree_one;
    bool default_transform;

    // Set once per span.
    __mmask8 occupied_mask = 0;
    int occupied = 0;
#ifndef NDEBUG
    uint64_t frozen_checksum = 0;
#endif
    // Set once per member pass, by begin_member() before any body reads them.
    int member = 0;
    MemberSchedule schedule{};

    void begin_span(const size_t* span_shots, int span_size, uint32_t bits) {
        occupied_mask = static_cast<__mmask8>(bits);
        occupied = std::min(kWidth, span_size);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
#ifndef NDEBUG
        frozen_checksum = occupied == kWidth ? uint64_t{0} :
            span_frozen_lane_checksum<double, kWidth>(scratch, input.bit_count, input.edge_count, occupied);
#endif
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        (void)bits;
        schedule = member_schedule(input, member);
        // Every occupied lane receives the shared prior. Inactive lanes are
        // excluded by the store mask and keep their previous bits.
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const __m512d prior = _mm512_set1_pd(
                input.channel_llrs[static_cast<size_t>(bit)]);
            _mm512_mask_store_pd(
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth,
                occupied_mask, prior);
        }
        // No c2b clear is needed: round zero reads the synthetic initial +0
        // and its first masked store writes occupied lanes only.
    }

    // Shared, intrinsic-free: see serial_ensemble_span_stream.hpp.
    void restore_syndrome_bits() {
        span_restore_syndrome_bits(input, scratch);
    }

    void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits) {
        span_write_syndrome_bits(input, scratch, lane_shot, write_bits);
    }

    // One masked broadcast per bit. Only the fresh lanes are written.
    void seed_posterior(uint32_t fresh_bits) {
        const __mmask8 fresh_mask = static_cast<__mmask8>(fresh_bits);
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const double* const channel_llrs = input.channel_llrs;
        double* const posterior_base = scratch.posterior.data();
        for (int bit = 0; bit < bit_count; ++bit) {
            _mm512_mask_store_pd(
                posterior_base + static_cast<size_t>(bit) * kWidth,
                fresh_mask,
                _mm512_set1_pd(channel_llrs[static_cast<size_t>(bit)]));
        }
    }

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
            alignas(64) double lanes[kWidth];
            _mm512_store_pd(
                lanes,
                _mm512_load_pd(scratch.posterior.data() +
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
        const int lane_count = std::popcount(bits);
        if (lane_count != kWidth) {
            assert((span_frozen_lane_checksum<double, kWidth>(scratch, input.bit_count, input.edge_count,
                                        lane_count) == frozen_checksum));
        }
#else
        (void)bits;
#endif
    }

    template <C2bSource Source, bool kAllActive = false>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        // Locals: the compiler cannot prove that the stores below leave the
        // members alone, and would load every constant again after each store.
        const __m512d zero_v = zero;
        const __m512d sign_bit_v = sign_bit;
        const __m512d degree_one_v = degree_one;
        const __m512d bound_v = _mm512_set1_pd(bp::message_bound<double>(input.check_count));
        const RowTransform row_transform{
            offset, normalization, lower_clamp, upper_clamp,
            !default_transform, input.min_sum_offset > 0,
            input.min_sum_clamp > 0,
        };
        double* const posterior_base = scratch.posterior.data();
        double* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = input.csr_ptr;
        const int* const csr_ind = input.csr_ind;

        const __mmask8 active_mask = static_cast<__mmask8>(active_bits);
        const __mmask8 fresh_mask =
            Source == C2bSource::Fresh ? static_cast<__mmask8>(fresh_bits)
                                       : static_cast<__mmask8>(0);

        struct RowState {
            __m512d min1;
            __m512d min2;
            RowPair pair;
            __mmask8 parity;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const double* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return zero_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return _mm512_load_pd(ptr);
            } else {
                // Fresh lanes read +0; every other lane reads its retained
                // value. One masked move, no materialised mask vector.
                return _mm512_mask_mov_pd(_mm512_load_pd(ptr), fresh_mask,
                                          zero_v);
            }
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = _mm512_set1_pd(
                std::numeric_limits<double>::max());
            state.min2 = state.min1;
            state.parity = 0;
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        const auto scan_edge = [&](RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const __m512d posterior = _mm512_load_pd(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            const __m512d old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
            const __m512d message = _mm512_sub_pd(posterior, old_c2b);
            const __m512d magnitude = _mm512_andnot_pd(sign_bit_v, message);
            const __mmask8 sign =
                _mm512_cmp_pd_mask(message, zero_v, _CMP_LE_OQ);

            // Inactive retained values may be non-finite. Zero their
            // magnitudes before MIN/MAX, whose unordered input raises invalid.
            if constexpr (kAllActive) {
                bp::lanes::min_sum_row_fold<RowLanes>(
                    state.min1, state.min2, magnitude);
            } else {
                bp::lanes::min_sum_row_fold<RowLanes>(
                    state.min1, state.min2,
                    _mm512_maskz_mov_pd(active_mask, magnitude));
            }
            state.parity = _kxor_mask8(state.parity, sign);
        };

        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = _kxor_mask8(
                state.parity,
                static_cast<__mmask8>(syndrome_bits[static_cast<size_t>(row)]));
            // No pair for a degree-zero row: its minima still hold the
            // +DBL_MAX seed. The pair forms from the minima clipped at the
            // message bound (MINPD, the bound first, so a NaN passes); the
            // raw min1 still recognises the argmin edge in pass 2.
            if (state.degree > 0) {
                state.pair = bp::lanes::min_sum_row_pair<RowLanes>(
                    _mm512_min_pd(bound_v, state.min1), _mm512_min_pd(bound_v, state.min2),
                    state.degree, degree_one_v, row_transform);
            }
        };

        const auto emit_edge = [&](RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            double* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m512d old_posterior = _mm512_load_pd(posterior_ptr);
            const __m512d old_c2b =
                read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);

            // Canonical rows name each column once, so this is the
            // same difference whose magnitude was folded in pass 1.
            const __m512d incoming = _mm512_sub_pd(old_posterior, old_c2b);
            const __mmask8 incoming_sign =
                _mm512_cmp_pd_mask(incoming, zero_v, _CMP_LE_OQ);
            const __mmask8 negative =
                _kxor_mask8(state.parity, incoming_sign);

            const __m512d new_c2b = bp::lanes::min_sum_row_message<RowLanes>(
                state.pair, _mm512_andnot_pd(sign_bit_v, incoming),
                state.min1, negative);
            if constexpr (kAllActive) {
                _mm512_store_pd(c2b_base + static_cast<size_t>(edge) * kWidth,
                                new_c2b);
            } else {
                _mm512_mask_store_pd(
                    c2b_base + static_cast<size_t>(edge) * kWidth,
                    active_mask, new_c2b);
            }

            const __m512d updated_posterior = _mm512_add_pd(
                old_posterior, _mm512_sub_pd(new_c2b, old_c2b));
            if constexpr (kAllActive) {
                _mm512_store_pd(posterior_ptr, updated_posterior);
            } else {
                _mm512_mask_store_pd(posterior_ptr, active_mask, updated_posterior);
            }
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

        // Declines the member's R = 2 row-pair plan for the same
        // code-size reason as every other vector object here; byte-exact
        // either way.
        for_each_scheduled_unit(schedule, run_row);
    }

    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        if (active_bits == 0xffU) {
            if (source == C2bSource::Initial) {
                round_body<C2bSource::Initial, true>(
                    active_bits, fresh_bits);
                return;
            }
            if (source == C2bSource::Plain) {
                round_body<C2bSource::Plain, true>(
                    active_bits, fresh_bits);
                return;
            }
            round_body<C2bSource::Fresh, true>(active_bits, fresh_bits);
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

    // One opmask per bit, taken with the ordered `<= +0.0` compare, so
    // every lane's hard decision is the strict `<= 0`
    // bit.
    void build_decision_bits() {
        const __m512d zero_v = zero;
        const double* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        uint32_t nonfinite = 0;
        // The fused round-minimum fold (WorkerScratch::fused_history):
        // min(posterior, held), posterior first, as the rule reads, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        double* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history == nullptr) {
            for (int bit = 0; bit < input.bit_count; ++bit) {
                const __m512d value = _mm512_load_pd(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                nonfinite |= span_nonfinite_lanes(value);
                decision[static_cast<size_t>(bit)] = static_cast<uint16_t>(
                    _mm512_cmp_pd_mask(value, zero_v, _CMP_LE_OQ));
            }
            scratch.lane_nonfinite = nonfinite;
            scratch.lane_nonfinite_valid = true;
            return;
        }
        const __mmask8 fresh = static_cast<__mmask8>(scratch.fused_fresh);
        // The count in a local: the vector store below may alias, so a
        // member read would be reloaded on every bit.
        const int bit_count = input.bit_count;
        for (int bit = 0; bit < bit_count; ++bit) {
            const __m512d value = _mm512_load_pd(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            nonfinite |= span_nonfinite_lanes(value);
            double* const held = history + static_cast<size_t>(bit) * kWidth;
            _mm512_store_pd(
                held, _mm512_mask_blend_pd(fresh, _mm512_min_pd(value, _mm512_load_pd(held)), value));
            decision[static_cast<size_t>(bit)] = static_cast<uint16_t>(
                _mm512_cmp_pd_mask(value, zero_v, _CMP_LE_OQ));
        }
        scratch.lane_nonfinite = nonfinite;
        scratch.lane_nonfinite_valid = true;
    }

    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
        return span_convergence_fold(input, scratch.decision_bits.data(),
                                     scratch.syndrome_lane_bits.data(),
                                     active_bits);
    }
};

}  // namespace

// The any-axis horizontal adapter at this width and lane. The
// all-horizontal entry point below streams the same traits object directly
// and devirtualised; this is the virtual handle the any-axis driver needs so
// a mixed float64 member set can switch axes per member inside one span
// stream.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx512_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool default_transform) {
    return std::make_unique<SpanTraitsForwarder<Avx512SpanTraitsF64>>(
        Avx512SpanTraitsF64{
            input,
            output,
            scratch,
            _mm512_setzero_pd(),
            _mm512_set1_pd(-0.0),
            _mm512_set1_pd(input.min_sum_offset),
            _mm512_set1_pd(input.min_sum_normalization),
            _mm512_set1_pd(-input.min_sum_clamp),
            _mm512_set1_pd(input.min_sum_clamp),
            _mm512_set1_pd(bp::degree_one_min_sum_magnitude<double>()),
            default_transform,
        });
}

HorizontalBatchReport run_horizontal_batch_avx512_f64(
    const HorizontalBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    // Same driver as every other cross-shot object, from the same source;
    // this TU supplies only the width-8 f64 traits factory. Every store is
    // masked, so unused lanes need no special value.
    return run_horizontal_batch_cross_shot<Avx512SpanTraitsF64>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF64& scratch, bool default_transform) {
            return Avx512SpanTraitsF64{
                input,
                output,
                scratch,
                _mm512_setzero_pd(),
                _mm512_set1_pd(-0.0),
                _mm512_set1_pd(input.min_sum_offset),
                _mm512_set1_pd(input.min_sum_normalization),
                _mm512_set1_pd(-input.min_sum_clamp),
                _mm512_set1_pd(input.min_sum_clamp),
                _mm512_set1_pd(bp::degree_one_min_sum_magnitude<double>()),
                default_transform,
            };
        });
}

}  // namespace ldpc::ensemble_simd::detail
