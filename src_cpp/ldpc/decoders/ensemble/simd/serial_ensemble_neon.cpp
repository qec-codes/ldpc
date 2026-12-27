// serial_ensemble_neon.cpp
//
// Horizontal serial min-sum for ensembles over four float32 or two float64
// shots at once, NEON. It follows serial_ensemble_avx2.cpp and
// serial_ensemble_avx2_f64.cpp on the same span stream, written once over a set
// of lane operations for each precision.
//
// - Spell min and max as a compare and a select, never as vmin or vmax. The
//   float32 fold (bp::lanes::min_sum_row_fold) depends on the operand order of
//   std::min and std::max, which leaves both minima unchanged on a NaN.
// - An unused lane holds +0.0, not a quiet NaN: the ordered vector compares of
//   AArch64 raise Invalid on a quiet NaN.

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/cpu/simd/min_sum_row_pair.hpp"
#include "../../bp/shared/bp_numerics.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace ldpc::ensemble_simd::detail {
namespace {

struct NeonLanesF32 {
    using Scalar = float;
    using Bits = uint32_t;
    using v = float32x4_t;
    using vi = int32x4_t;
    using m = uint32x4_t;
    static constexpr int kWidth = 4;
    static constexpr uint32_t kAllBits = 0xfU;
    // +0.0, not the x86 objects' quiet NaN: AArch64's ordered vector compares
    // (FCMGT/FCMGE/FCMLT/FCMLE) raise FE_INVALID on any NaN operand, quiet
    // ones included, where the AVX2 _CMP_*_OQ forms stay silent. A zero
    // poison is inert lane-wise, never exported, and the retained-lane
    // assertions stay exact because inactive lanes are never stored.
    static constexpr Bits kPoisonBits = 0U;

    static v zero() { return vdupq_n_f32(0.0F); }
    static v set1(float x) { return vdupq_n_f32(x); }
    static v load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, v x) { vst1q_f32(p, x); }
    static m lane_mask(uint32_t bits) {
        const uint32x4_t weights = {1U, 2U, 4U, 8U};
        return vceqq_u32(vandq_u32(vdupq_n_u32(bits), weights), weights);
    }
    static uint32_t movemask(m mask) {
        const uint32x4_t weights = {1U, 2U, 4U, 8U};
        return vaddvq_u32(vandq_u32(mask, weights));
    }
    static v blendv(v a, v b, m mask) { return vbslq_f32(mask, b, a); }
    static v add(v a, v b) { return vaddq_f32(a, b); }
    static v sub(v a, v b) { return vsubq_f32(a, b); }
    static v mul(v a, v b) { return vmulq_f32(a, b); }
    static v xor_(v a, v b) {
        return vreinterpretq_f32_u32(
            veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
    }
    // ~a & b, the operand order of _mm256_andnot_ps.
    static v andnot(v a, v b) {
        return vreinterpretq_f32_u32(
            vbicq_u32(vreinterpretq_u32_f32(b), vreinterpretq_u32_f32(a)));
    }
    static v and_mask(v a, m mask) {
        return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), mask));
    }
    static m cmp_le(v a, v b) { return vcleq_f32(a, b); }
    static m cmp_lt(v a, v b) { return vcltq_f32(a, b); }
    static m cmp_gt(v a, v b) { return vcgtq_f32(a, b); }
    static m mxor(m a, m b) { return veorq_u32(a, b); }
    // std::min / std::max, (b < a) ? b : a and (a < b) ? b : a: the
    // row-method fold's operand order (a NaN magnitude changes no minimum).
    static v min(v a, v b) { return vbslq_f32(vcltq_f32(b, a), b, a); }
    static v max(v a, v b) { return vbslq_f32(vcltq_f32(a, b), b, a); }
    static vi iset1(int x) { return vdupq_n_s32(x); }
    static m icmpeq(vi a, vi b) { return vceqq_s32(a, b); }
    static vi iblendv(vi a, vi b, m mask) { return vbslq_s32(mask, b, a); }
    static Bits bits_of(Scalar x) { return std::bit_cast<Bits>(x); }
};

struct NeonLanesF64 {
    using Scalar = double;
    using Bits = uint64_t;
    using v = float64x2_t;
    using vi = int64x2_t;
    using m = uint64x2_t;
    static constexpr int kWidth = 2;
    static constexpr uint32_t kAllBits = 0x3U;
    static constexpr Bits kPoisonBits = 0ULL;  // see the f32 vocabulary

    static v zero() { return vdupq_n_f64(0.0); }
    static v set1(double x) { return vdupq_n_f64(x); }
    static v load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, v x) { vst1q_f64(p, x); }
    static m lane_mask(uint32_t bits) {
        const uint64x2_t weights = {1U, 2U};
        return vceqq_u64(vandq_u64(vdupq_n_u64(bits), weights), weights);
    }
    static uint32_t movemask(m mask) {
        return static_cast<uint32_t>(vgetq_lane_u64(mask, 0) & 1U) |
               (static_cast<uint32_t>(vgetq_lane_u64(mask, 1) & 1U) << 1U);
    }
    static v blendv(v a, v b, m mask) { return vbslq_f64(mask, b, a); }
    static v add(v a, v b) { return vaddq_f64(a, b); }
    static v sub(v a, v b) { return vsubq_f64(a, b); }
    static v mul(v a, v b) { return vmulq_f64(a, b); }
    static v xor_(v a, v b) {
        return vreinterpretq_f64_u64(
            veorq_u64(vreinterpretq_u64_f64(a), vreinterpretq_u64_f64(b)));
    }
    static v andnot(v a, v b) {
        return vreinterpretq_f64_u64(
            vbicq_u64(vreinterpretq_u64_f64(b), vreinterpretq_u64_f64(a)));
    }
    static v and_mask(v a, m mask) {
        return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a), mask));
    }
    static m cmp_le(v a, v b) { return vcleq_f64(a, b); }
    static m cmp_lt(v a, v b) { return vcltq_f64(a, b); }
    static m cmp_gt(v a, v b) { return vcgtq_f64(a, b); }
    static m mxor(m a, m b) { return veorq_u64(a, b); }
    static m mandnot(m a, m b) { return vbicq_u64(b, a); }
    static vi iset1(int x) { return vdupq_n_s64(static_cast<int64_t>(x)); }
    static m icmpeq(vi a, vi b) { return vceqq_s64(a, b); }
    static vi iblendv(vi a, vi b, m mask) { return vbslq_s64(mask, b, a); }
    static Bits bits_of(Scalar x) { return std::bit_cast<Bits>(x); }
};

template <typename L>
struct NeonSpanTraits {
    using Scalar = typename L::Scalar;
    using v = typename L::v;
    using vi = typename L::vi;
    using m = typename L::m;
    static constexpr int kWidth = L::kWidth;
    static constexpr HorizontalBackendKind kBackend =
        HorizontalBackendKind::Neon;

    const HorizontalBatchInput<Scalar>& input;
    HorizontalBatchOutput<Scalar>& output;
    WorkerScratch<Scalar>& scratch;

    v poison_vector;
    v zero;
    v sign_bit;
    v offset;
    v normalization;
    v lower_clamp;
    v upper_clamp;
    v degree_one;
    bool default_transform;

    m occupied_mask{};
    v initial_c2b{};
    int member = 0;
    MemberSchedule schedule{};

    void begin_span(const size_t* span_shots, int span_size, uint32_t bits) {
        occupied_mask = L::lane_mask(bits);
        initial_c2b = L::blendv(poison_vector, zero, occupied_mask);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        schedule = member_schedule(input, member);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            v prior = L::set1(input.channel_llrs[static_cast<size_t>(bit)]);
            if (bits != L::kAllBits) {
                prior = L::blendv(poison_vector, prior, occupied_mask);
            }
            L::store(scratch.posterior.data() +
                         static_cast<size_t>(bit) * kWidth,
                     prior);
        }
    }

    void restore_syndrome_bits() {
        span_restore_syndrome_bits(input, scratch);
    }

    void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits) {
        span_write_syndrome_bits(input, scratch, lane_shot, write_bits);
    }

    void seed_posterior(uint32_t fresh_bits) {
        const m fresh_mask = L::lane_mask(fresh_bits);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            Scalar* const ptr =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            const v prior =
                L::set1(input.channel_llrs[static_cast<size_t>(bit)]);
            L::store(ptr, L::blendv(L::load(ptr), prior, fresh_mask));
        }
    }

    void secs_lane(int lane, std::size_t shot) {
        span_secs_lane<kWidth>(input, output, scratch, lane, shot);
    }

    void export_lanes(const size_t* lane_shot,
                      uint32_t lane_bits,
                      int member_id) {
        if (output.compact_retirement) {
            span_export_compact_lanes<kWidth>(input, output, scratch,
                                              lane_shot, lane_bits, member_id);
            return;
        }
        int lane_list[static_cast<size_t>(kWidth)];
        const int lane_count = span_lane_list(lane_bits, lane_list);
        size_t lane_base[static_cast<size_t>(kWidth)];
        for (int index = 0; index < lane_count; ++index) {
            lane_base[static_cast<size_t>(index)] = output.bit_index(
                lane_shot[static_cast<size_t>(lane_list[index])], member_id,
                input.member_count, input.bit_count);
        }
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const Scalar* const lanes =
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
        if (bits == L::kAllBits) {
            return;
        }
        const int occupied = std::popcount(bits);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const Scalar* lanes =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(L::bits_of(lanes[static_cast<size_t>(lane)]) ==
                       L::kPoisonBits);
            }
        }
        for (int edge = 0; edge < input.edge_count; ++edge) {
            const Scalar* lanes =
                scratch.c2b.data() + static_cast<size_t>(edge) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(L::bits_of(lanes[static_cast<size_t>(lane)]) ==
                       L::kPoisonBits);
            }
        }
#else
        (void)bits;
#endif
    }

    template <C2bSource Source>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        const v zero_v = zero;
        const v sign_bit_v = sign_bit;
        const v offset_v = offset;
        const v normalization_v = normalization;
        const v lower_clamp_v = lower_clamp;
        const v upper_clamp_v = upper_clamp;
        const v degree_one_v = degree_one;
        const v bound_v = L::set1(bp::message_bound<Scalar>(input.check_count));
        const v initial_c2b_v = initial_c2b;
        const bool default_transform_v = default_transform;
        const Scalar min_sum_offset_v = input.min_sum_offset;
        const Scalar min_sum_clamp_v = input.min_sum_clamp;
        Scalar* const posterior_base = scratch.posterior.data();
        Scalar* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = input.csr_ptr;
        const int* const csr_ind = input.csr_ind;
        const m active_mask = L::lane_mask(active_bits);
        const m fresh_mask = Source == C2bSource::Fresh
                                 ? L::lane_mask(fresh_bits)
                                 : L::lane_mask(0U);

        struct RowState {
            v min1;
            v min2;
            vi min1_edge;
            m parity;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const Scalar* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return initial_c2b_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return L::load(ptr);
            } else {
                return L::blendv(L::load(ptr), zero_v, fresh_mask);
            }
        };

        const auto read_edge = [&](int edge) {
            return read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = L::set1(std::numeric_limits<Scalar>::max());
            state.min2 = state.min1;
            state.min1_edge = L::iset1(-1);
            state.parity = L::lane_mask(0U);
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        const auto scan_edge = [&](RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const v posterior =
                L::load(posterior_base + static_cast<size_t>(bit) * kWidth);
            const v old_c2b = read_edge(edge);
            const v message = L::sub(posterior, old_c2b);
            const v magnitude = L::andnot(sign_bit_v, message);
            const m sign = L::cmp_le(message, zero_v);
            const m take_min1 = L::cmp_le(magnitude, state.min1);
            if constexpr (std::is_same_v<Scalar, float>) {
                // The f32 twin's ladder: the masked magnitude through the
                // shared row-method fold.
                bp::lanes::min_sum_row_fold<L>(
                    state.min1, state.min2,
                    L::and_mask(magnitude, active_mask));
            } else {
                // float64 folds min2 with two selects: the same minima.
                const v old_min1 = state.min1;
                const m take_min2 = L::mandnot(
                    take_min1, L::cmp_le(magnitude, state.min2));
                state.min2 = L::blendv(state.min2, old_min1, take_min1);
                state.min2 = L::blendv(state.min2, magnitude, take_min2);
                state.min1 = L::blendv(state.min1, magnitude, take_min1);
            }
            state.min1_edge =
                L::iblendv(state.min1_edge, L::iset1(edge), take_min1);
            state.parity = L::mxor(state.parity, sign);
        };

        const auto transform_magnitude = [&](v magnitude) {
            if (!default_transform_v) {
                magnitude = L::and_mask(magnitude, active_mask);
                if (min_sum_offset_v > static_cast<Scalar>(0)) {
                    magnitude = L::sub(magnitude, offset_v);
                    const m below_zero = L::cmp_lt(magnitude, zero_v);
                    magnitude = L::blendv(magnitude, zero_v, below_zero);
                }
                magnitude = L::mul(magnitude, normalization_v);
            }
            return magnitude;
        };

        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = L::mxor(
                state.parity,
                L::lane_mask(syndrome_bits[static_cast<size_t>(row)]));
            // Index-recognised argmin: the minima clip in place at the
            // message bound (a NaN passes).
            state.min1 = L::blendv(state.min1, bound_v, L::cmp_gt(state.min1, bound_v));
            state.min2 = L::blendv(state.min2, bound_v, L::cmp_gt(state.min2, bound_v));
        };

        const auto emit_edge = [&](const RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            Scalar* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const v old_posterior = L::load(posterior_ptr);
            const v old_c2b = read_edge(edge);
            const m is_argmin = L::icmpeq(state.min1_edge, L::iset1(edge));
            const v incoming = L::sub(old_posterior, old_c2b);
            const m incoming_sign = L::cmp_le(incoming, zero_v);
            const m negative = L::mxor(state.parity, incoming_sign);
            v magnitude = L::blendv(state.min1, state.min2, is_argmin);
            if (state.degree <= 1) {
                magnitude = L::blendv(magnitude, degree_one_v, is_argmin);
            }
            magnitude = transform_magnitude(magnitude);
            v new_c2b = L::xor_(magnitude, L::and_mask(sign_bit_v, negative));
            if (min_sum_clamp_v > static_cast<Scalar>(0)) {
                const m below = L::cmp_lt(new_c2b, lower_clamp_v);
                new_c2b = L::blendv(new_c2b, lower_clamp_v, below);
                const m above = L::cmp_gt(new_c2b, upper_clamp_v);
                new_c2b = L::blendv(new_c2b, upper_clamp_v, above);
            }
            L::store(c2b_base + static_cast<size_t>(edge) * kWidth,
                     L::blendv(old_c2b, new_c2b, active_mask));
            const v updated_posterior =
                L::add(old_posterior, L::sub(new_c2b, old_c2b));
            L::store(posterior_ptr,
                     L::blendv(old_posterior, updated_posterior, active_mask));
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
        for_each_scheduled_unit(schedule, run_row);
    }

    void run_round(uint32_t active_bits, uint32_t fresh_bits,
                   C2bSource source) {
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

    void build_decision_bits() {
        const v zero_v = zero;
        const Scalar* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        uint32_t nonfinite = 0;
        // The fused round-minimum fold (WorkerScratch::fused_history): a
        // compare and select, because FMIN orders the signed zeros and
        // propagates NaN where the rule keeps the held value; the lanes this
        // round seeded (fused_fresh) take the posterior.
        Scalar* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history == nullptr) {
            for (int bit = 0; bit < input.bit_count; ++bit) {
                const v value =
                    L::load(posterior_base + static_cast<size_t>(bit) * kWidth);
                nonfinite |= span_nonfinite_lanes(value);
                decision[static_cast<size_t>(bit)] =
                    static_cast<uint16_t>(L::movemask(L::cmp_le(value, zero_v)));
            }
            scratch.lane_nonfinite = nonfinite;
            scratch.lane_nonfinite_valid = true;
            return;
        }
        const m fresh = L::lane_mask(scratch.fused_fresh);
        // The count in a local: the vector store below may alias, so a
        // member read would be reloaded on every bit.
        const int bit_count = input.bit_count;
        for (int bit = 0; bit < bit_count; ++bit) {
            const v value =
                L::load(posterior_base + static_cast<size_t>(bit) * kWidth);
            nonfinite |= span_nonfinite_lanes(value);
            Scalar* const held = history + static_cast<size_t>(bit) * kWidth;
            const v kept = L::load(held);
            L::store(held, L::blendv(L::blendv(kept, value, L::cmp_lt(value, kept)),
                                     value, fresh));
            decision[static_cast<size_t>(bit)] =
                static_cast<uint16_t>(L::movemask(L::cmp_le(value, zero_v)));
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

template <typename L>
NeonSpanTraits<L> make_traits(
    const HorizontalBatchInput<typename L::Scalar>& input,
    HorizontalBatchOutput<typename L::Scalar>& output,
    WorkerScratch<typename L::Scalar>& scratch, bool default_transform) {
    using Scalar = typename L::Scalar;
    const Scalar poison = std::bit_cast<Scalar>(L::kPoisonBits);
    return NeonSpanTraits<L>{
        input,
        output,
        scratch,
        L::set1(poison),
        L::zero(),
        L::set1(static_cast<Scalar>(-0.0)),
        L::set1(input.min_sum_offset),
        L::set1(input.min_sum_normalization),
        L::set1(-input.min_sum_clamp),
        L::set1(input.min_sum_clamp),
        L::set1(bp::degree_one_min_sum_magnitude<Scalar>()),
        default_transform,
    };
}

}  // namespace

std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_neon_f32(
    const HorizontalBatchInputF32& input, HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch, bool default_transform) {
    return std::make_unique<SpanTraitsForwarder<NeonSpanTraits<NeonLanesF32>>>(
        make_traits<NeonLanesF32>(input, output, scratch, default_transform));
}

std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_neon_f64(
    const HorizontalBatchInputF64& input, HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch, bool default_transform) {
    return std::make_unique<SpanTraitsForwarder<NeonSpanTraits<NeonLanesF64>>>(
        make_traits<NeonLanesF64>(input, output, scratch, default_transform));
}

HorizontalBatchReport run_horizontal_batch_neon_f32(
    const HorizontalBatchInputF32& input, HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    return run_horizontal_batch_cross_shot<NeonSpanTraits<NeonLanesF32>>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF32& scratch, bool default_transform) {
            return make_traits<NeonLanesF32>(input, output, scratch,
                                             default_transform);
        });
}

HorizontalBatchReport run_horizontal_batch_neon_f64(
    const HorizontalBatchInputF64& input, HorizontalBatchOutputF64& output,
    std::vector<WorkerScratchF64>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    return run_horizontal_batch_cross_shot<NeonSpanTraits<NeonLanesF64>>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF64& scratch, bool default_transform) {
            return make_traits<NeonLanesF64>(input, output, scratch,
                                             default_transform);
        });
}

}  // namespace ldpc::ensemble_simd::detail
