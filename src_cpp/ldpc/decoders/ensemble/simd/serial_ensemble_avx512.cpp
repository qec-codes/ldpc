// serial_ensemble_avx512.cpp
//
// Horizontal serial min-sum for ensembles over sixteen shots at once, float32,
// AVX-512. It does the operations of serial_ensemble_avx2.cpp in the same
// order, so its results are those of the scalar code bit for bit. The control
// flow is the same source, serial_ensemble_span_stream.hpp.
//
// Compile it with -mavx512f -mavx512dq -ffp-contract=off only: AVX512VL and
// AVX512BW must not be needed. serial_ensemble_dispatch.cpp calls it after it
// has checked that the operating system saves the mask and ZMM registers.
//
// It differs from the AVX2 file in two ways:
//
// - The bits of active lanes are the mask register, so there is no lane mask to
//   build. (Two masks are vectors all the same, because that is faster on
//   Zen 5; see read_c2b and scan_edge.)
// - Every store into the posterior and the c2b messages must be masked. An
//   unused lane is never written, keeps its old bits and needs no special
//   value.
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
#include <memory>
#include <vector>

namespace ldpc::ensemble_simd::detail {
namespace {

// std::min/max return the first operand on ties and unordered compares.
// AVX-512 MIN/MAX return the second, so reverse their operands as on AVX2.
struct RowLanes {
    using v = __m512;
    using mask = __mmask16;
    static v zero() { return _mm512_setzero_ps(); }
    static v sub(v a, v b) { return _mm512_sub_ps(a, b); }
    static v mul(v a, v b) { return _mm512_mul_ps(a, b); }
    static v min(v a, v b) { return _mm512_min_ps(b, a); }
    static v max(v a, v b) { return _mm512_max_ps(b, a); }
    static mask lt(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static mask eq(v a, v b) { return _mm512_cmp_ps_mask(a, b, _CMP_EQ_OQ); }
    static v select(mask m, v on_true, v on_false) {
        return _mm512_mask_blend_ps(m, on_false, on_true);
    }
    static v negate_where(mask m, v a) {
        return _mm512_mask_xor_ps(a, m, a, _mm512_set1_ps(-0.0F));
    }
};
using RowPair = bp::lanes::MinSumRowPairLanes<RowLanes>;
using RowTransform = bp::lanes::MinSumRowTransform<RowLanes>;

constexpr int kWidth = 16;

// Width-16 glue for the shared span stream; the mirror of Avx2SpanTraits.
// This object has no poison at all, because its mask-predicated stores never
// write an inactive lane.
//
// Unused lanes. The first fill of the prior and the refill store under the
// occupied mask, the two kernel stores under active_mask. Unused lanes hold
// zeros or finite values of an earlier shot, and every comparison is an ordered
// quiet one (_CMP_LE_OQ, _CMP_LT_OQ, _CMP_GT_OQ), so they raise no
// floating-point flag; since their stores are masked they recompute the same
// values each round.
//
// Debug builds check this: an FNV-1a checksum over the lanes outside the span's
// occupied set is taken at the start of a span and compared after every member,
// O(N + E) a member. A lane that stops during a pass is checked by the parity
// suite instead, because a later update would change its published posterior.
//
// The first iteration of a lane reads +0 for every c2b message, as in the AVX2
// file.
struct Avx512SpanTraits {
    static constexpr int kWidth = 16;
    // The lane value type this object streams; the shared span stream and
    // the driver take every view type from it.
    using Scalar = float;
    static constexpr HorizontalBackendKind kBackend =
        HorizontalBackendKind::Avx512;

    const HorizontalBatchInputF32& input;
    HorizontalBatchOutputF32& output;
    WorkerScratchF32& scratch;

    __m512 zero;
    __m512 sign_bit;
    __m512 offset;
    __m512 normalization;
    __m512 lower_clamp;
    __m512 upper_clamp;
    __m512 degree_one;
    bool default_transform;

    // Set once per span.
    __mmask16 occupied_mask = 0;
    int occupied = 0;
#ifndef NDEBUG
    uint64_t frozen_checksum = 0;
#endif
    // Set once per member pass, by begin_member() before any body reads them.
    int member = 0;
    MemberSchedule schedule{};
    // The row parities the convergence test keeps across the rounds of a
    // member pass (serial_ensemble_span_stream.hpp, SpanParityState), as in the AVX2 sibling.
    SpanParityState parity_state{};
    // The member's CSR in schedule order (begin_member builds it, as in the
    // AVX2 sibling). Empty in an object that never opened a member pass
    // (the resident round), whose round then runs over the canonical CSR and
    // the caller's canonical c2b layout.
    std::vector<int> perm_ptr{};
    std::vector<int> perm_row{};
    std::vector<int> perm_ind{};

    void begin_span(const size_t* span_shots, int span_size, uint32_t bits) {
        occupied_mask = static_cast<__mmask16>(bits);
        occupied = std::min(kWidth, span_size);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
#ifndef NDEBUG
        frozen_checksum =
            occupied == kWidth
                ? uint64_t{0}
                : span_frozen_lane_checksum<float, kWidth>(scratch, input.bit_count,
                                       input.edge_count, occupied);
#endif
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        (void)bits;
        schedule = member_schedule(input, member);
        span_parity_prepare(input, parity_state);
        parity_state.valid = false;
        // The c2b store and the edge list in schedule order
        // (span_build_schedule_csr): at sixteen lanes an edge's c2b is a
        // whole cache line, so a round that hops a row at a time in the
        // canonical layout misses on every row's first edge, and one that
        // streams the member's own order does not. The layout is private to
        // the member pass: its first round reads no c2b (Initial), and a
        // refilled lane reads +0 until it has written (Fresh).
        span_build_schedule_csr(input, schedule, perm_ptr, perm_row, perm_ind);
        // Every occupied lane receives the shared prior. Inactive lanes are
        // excluded by the store mask and keep their previous bits.
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const __m512 prior = _mm512_set1_ps(
                input.channel_llrs[static_cast<size_t>(bit)]);
            _mm512_mask_store_ps(
                scratch.posterior.data() +
                    static_cast<size_t>(bit) * kWidth,
                occupied_mask, prior);
        }
        // No c2b clear is needed. On round zero every edge reads the synthetic
        // initial +0 and its first masked store writes occupied lanes only.
    }

    // Shared, intrinsic-free: see serial_ensemble_span_stream.hpp.
    void restore_syndrome_bits() {
        span_restore_syndrome_bits(input, scratch);
    }

    void write_syndrome_bits(const size_t* lane_shot, uint32_t write_bits) {
        span_write_syndrome_bits(input, scratch, lane_shot, write_bits);
    }

    // One masked broadcast per bit, whatever the lane count. Only the fresh
    // lanes are written.
    void seed_posterior(uint32_t fresh_bits) {
        const __mmask16 fresh_mask = static_cast<__mmask16>(fresh_bits);
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const float* const channel_llrs = input.channel_llrs;
        float* const posterior_base = scratch.posterior.data();
        for (int bit = 0; bit < bit_count; ++bit) {
            _mm512_mask_store_ps(
                posterior_base + static_cast<size_t>(bit) * kWidth,
                fresh_mask,
                _mm512_set1_ps(channel_llrs[static_cast<size_t>(bit)]));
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
            alignas(64) float lanes[kWidth];
            _mm512_store_ps(
                lanes,
                _mm512_load_ps(scratch.posterior.data() +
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
        // The required debug-build assertion: no store reached a lane outside
        // the span's occupied set during this member pass.
        const int lane_count = std::popcount(bits);
        if (lane_count != kWidth) {
            assert((span_frozen_lane_checksum<float, kWidth>(scratch, input.bit_count,
                                        input.edge_count, lane_count) ==
                   frozen_checksum));
        }
#else
        (void)bits;
#endif
    }

    // The row is the row method (bp/cpu/simd/min_sum_row_pair.hpp), as in the
    // AVX2 sibling: pass 1 folds min1/min2 and the parity, the row forms one
    // transformed and clamped pair, and pass 2 selects by equality with min1
    // and applies the sign.
    //
    // `kAllActive` is the round every one of whose sixteen lanes is active,
    // whatever its c2b source (run_round decides): the body stores
    // unpredicated and folds the raw magnitude. A Fresh round keeps its
    // fresh-lane c2b move; partial rounds keep both.
    template <C2bSource Source, bool kAllActive = false>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        // Locals: the compiler cannot prove that the stores below leave the
        // members alone, and would load every constant again after each store.
        const __m512 zero_v = zero;
        const __m512 sign_bit_v = sign_bit;
        const __m512 degree_one_v = degree_one;
        const __m512 bound_v = _mm512_set1_ps(bp::message_bound<float>(input.check_count));
        const RowTransform row_transform{
            offset, normalization, lower_clamp, upper_clamp,
            !default_transform, input.min_sum_offset > 0.0F,
            input.min_sum_clamp > 0.0F,
        };
        float* const posterior_base = scratch.posterior.data();
        float* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        // The schedule-ordered CSR of the member pass (unit = schedule
        // position), or the canonical one in an object that never opened a
        // pass (unit = row; see perm_ptr).
        const bool ordered = !perm_ptr.empty();
        const int* const csr_ptr = ordered ? perm_ptr.data() : input.csr_ptr;
        const int* const csr_ind = ordered ? perm_ind.data() : input.csr_ind;
        const int* const unit_row = ordered ? perm_row.data() : schedule.order;

        const __mmask16 active_mask = static_cast<__mmask16>(active_bits);
        const __mmask16 fresh_mask =
            Source == C2bSource::Fresh
                ? static_cast<__mmask16>(fresh_bits)
                : static_cast<__mmask16>(0);
        // All-ones in the lanes that keep their c2b, zero in the fresh ones.
        [[maybe_unused]] const __m512 keep_v = _mm512_castsi512_ps(
            _mm512_maskz_set1_epi32(_knot_mask16(fresh_mask), -1));

        // A predicated store, which the all-active body does not need.
        // Inactive lanes are not written, so their bits
        // are frozen by construction.
        const auto store_active = [&](float* ptr, __m512 value) {
            if constexpr (kAllActive) {
                _mm512_store_ps(ptr, value);
            } else {
                _mm512_mask_store_ps(ptr, active_mask, value);
            }
        };

        // One row's live min-sum state. This kernel keeps exactly one alive:
        // it declines the row-pair plan (see the row loop at the end of this
        // function), so there is one dependency chain per lane group and one
        // copy of the per-edge arithmetic below.
        struct RowState {
            __m512 min1;
            __m512 min2;
            // The row's pair, formed once where min1/min2 die.
            RowPair pair;
            __mmask16 parity;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const float* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return zero_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return _mm512_load_ps(ptr);
            } else {
                // Fresh lanes read +0; every other lane reads its retained
                // value. One AND with the load folded into it: the masked
                // move is a second uop per read (twice an edge), and its
                // mask register is one the compiler ran out of and reloaded
                // from the stack inside the edge loops.
                return _mm512_and_ps(keep_v, _mm512_load_ps(ptr));
            }
        };

        const auto read_edge = [&](int edge) {
            return read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = _mm512_set1_ps(
                std::numeric_limits<float>::max());
            state.min2 = state.min1;
            state.parity = 0;
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        // The row fold on the magnitudes' bit patterns, as in the AVX2
        // sibling: every value the fold sees is a non-negative ordered float
        // (a magnitude, a masked +0, the +FLT_MAX seed), on which the signed
        // 32-bit order is the float order, so VPMINSD/VPMAXSD return the
        // bits MINPS/MAXPS return with a one-cycle loop-carried chain.
        const auto fold_magnitude = [](__m512& min1, __m512& min2,
                                       __m512 magnitude) {
            const __m512i m = _mm512_castps_si512(magnitude);
            const __m512i low = _mm512_castps_si512(min1);
            min2 = _mm512_castsi512_ps(_mm512_min_epi32(
                _mm512_castps_si512(min2), _mm512_max_epi32(m, low)));
            min1 = _mm512_castsi512_ps(_mm512_min_epi32(low, m));
        };

        // The row parity of pass 1 is a vector: a lane is all-ones where the
        // fold of the edges' `message <= 0` masks so far is odd, and each
        // edge's mask complements its lanes with one masked ternary-logic
        // not. Folded as a mask (KXORW) the parity is the one loop-carried
        // value of pass 1 the compiler keeps in a general register between
        // iterations, moving it into a mask register and back out every
        // trip; that round trip then bounds the loop. The vector
        // chain is one cycle an edge and the same bits.
        const auto scan_edge = [&](__m512& min1, __m512& min2,
                                   __m512i& parity, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const __m512 posterior = _mm512_load_ps(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            const __m512 old_c2b = read_edge(edge);
            const __m512 message = _mm512_sub_ps(posterior, old_c2b);
            const __m512 magnitude = _mm512_andnot_ps(sign_bit_v, message);
            const __mmask16 sign =
                _mm512_cmp_ps_mask(message, zero_v, _CMP_LE_OQ);

            // Inactive retained values may be non-finite. Zero their
            // magnitudes before the fold, which orders bit patterns (the
            // float order only without a NaN).
            if constexpr (kAllActive) {
                fold_magnitude(min1, min2, magnitude);
            } else {
                fold_magnitude(min1, min2,
                               _mm512_maskz_mov_ps(active_mask, magnitude));
            }
            parity = _mm512_mask_ternarylogic_epi32(parity, sign, parity,
                                                    parity, 0x55);
        };

        // FENV. The pair is formed only for a row with an edge: a
        // degree-zero row's minima still hold the +FLT_MAX seed. On a row
        // with an edge an inactive lane's minima are the masked +0, so a
        // partial round's pair raises nothing an active lane's does not.
        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = _kxor_mask16(
                state.parity,
                static_cast<__mmask16>(
                    syndrome_bits[static_cast<size_t>(row)]));
            if (state.degree > 0) {
                // The pair forms from the minima clipped at the message
                // bound (MINPS, the bound first, so a NaN passes); the raw
                // min1 still recognises the argmin edge in pass 2.
                state.pair = bp::lanes::min_sum_row_pair<RowLanes>(
                    _mm512_min_ps(bound_v, state.min1), _mm512_min_ps(bound_v, state.min2),
                    state.degree, degree_one_v, row_transform);
                // The row's parity is applied to the pair here, once: an
                // edge's sign is parity ^ incoming_sign and a sign is one
                // XOR of the sign bit, so pass 2 flips by its own incoming
                // sign alone and carries no row mask through its edge loop.
                state.pair.on_min1 =
                    RowLanes::negate_where(state.parity, state.pair.on_min1);
                state.pair.otherwise =
                    RowLanes::negate_where(state.parity, state.pair.otherwise);
            }
        };

        const auto emit_edge = [&](const RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            float* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m512 old_posterior = _mm512_load_ps(posterior_ptr);
            const __m512 old_c2b = read_edge(edge);

            // Canonical rows name each column once, so this is the
            // same difference whose magnitude was folded in pass 1.
            const __m512 incoming = _mm512_sub_ps(old_posterior, old_c2b);
            const __mmask16 incoming_sign =
                _mm512_cmp_ps_mask(incoming, zero_v, _CMP_LE_OQ);

            // (the pair already carries the row's parity: fold_syndrome)
            const __m512 new_c2b = bp::lanes::min_sum_row_message<RowLanes>(
                state.pair, _mm512_andnot_ps(sign_bit_v, incoming),
                state.min1, incoming_sign);
            store_active(c2b_base + static_cast<size_t>(edge) * kWidth,
                         new_c2b);

            store_active(posterior_ptr,
                         _mm512_add_ps(old_posterior,
                                       _mm512_sub_ps(new_c2b, old_c2b)));
        };

        const auto run_row = [&](int position) {
            const int row = unit_row[static_cast<size_t>(position)];
            RowState state = begin_row(ordered ? position : row);
            // Pass 1 over two interleaved (min1, min2) accumulators, merged
            // once per row, as in the AVX2 sibling: the same two order
            // statistics, half the loop-carried latency.
            constexpr int kChains = 2;
            __m512 chain_min1[kChains];
            __m512 chain_min2[kChains];
            __m512i chain_parity[kChains];
            for (int chain = 0; chain < kChains; ++chain) {
                chain_min1[chain] = state.min1;
                chain_min2[chain] = state.min2;
                chain_parity[chain] = _mm512_setzero_si512();
            }
            int scan = state.start;
            for (; scan + kChains <= state.end; scan += kChains) {
                for (int chain = 0; chain < kChains; ++chain) {
                    scan_edge(chain_min1[chain], chain_min2[chain],
                              chain_parity[chain], scan + chain);
                }
            }
            for (int chain = 0; scan < state.end; ++scan, ++chain) {
                scan_edge(chain_min1[chain], chain_min2[chain],
                          chain_parity[chain], scan);
            }
            for (int chain = 1; chain < kChains; ++chain) {
                // The other chain's min1 folds as a magnitude; its min2 can
                // only lower min2.
                fold_magnitude(chain_min1[0], chain_min2[0], chain_min1[chain]);
                chain_min2[0] = _mm512_castsi512_ps(_mm512_min_epi32(
                    _mm512_castps_si512(chain_min2[0]),
                    _mm512_castps_si512(chain_min2[chain])));
                chain_parity[0] =
                    _mm512_xor_si512(chain_parity[0], chain_parity[chain]);
            }
            state.min1 = chain_min1[0];
            state.min2 = chain_min2[0];
            // The odd lanes, once a row, as the mask pass 2 reads.
            state.parity =
                _mm512_test_epi32_mask(chain_parity[0], chain_parity[0]);
            fold_syndrome(state, row);
            for (int edge = state.start; edge < state.end; ++edge) {
                emit_edge(state, edge);
            }
        };

        // Declines the member's R = 2 row-pair plan for the size of its
        // code, as the AVX2 sibling does; see the note there. Byte-exact
        // either way: a plan groups adjacent commuting rows, it never reorders
        // them. The walk is for_each_scheduled_unit's: every position of the
        // member's order, once, in order.
        for (int position = 0; position < schedule.unit_count; ++position) {
            run_row(position);
        }
    }

    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        // A round with all sixteen lanes active runs the unpredicated body,
        // for every source.
        if (active_bits == 0xffffU) {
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

    // The per-ISA half of the per-bit lane-bitmask convergence test. One opmask
    // per bit, taken with `_CMP_LE_OQ` against +0.0 (the strict `<= 0` bit);
    // the pass reads bit_count 64-byte
    // lines sequentially.
    void build_decision_bits() {
        const __m512 zero_v = zero;
        const float* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        uint32_t nonfinite = 0;
        // The fused round-minimum fold (WorkerScratch::fused_history):
        // min(posterior, held), posterior first, as the rule reads, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        float* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history == nullptr) {
            for (int bit = 0; bit < input.bit_count; ++bit) {
                const __m512 value = _mm512_load_ps(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                nonfinite |= span_nonfinite_lanes(value);
                decision[static_cast<size_t>(bit)] = static_cast<uint16_t>(
                    _mm512_cmp_ps_mask(value, zero_v, _CMP_LE_OQ));
            }
            scratch.lane_nonfinite = nonfinite;
            scratch.lane_nonfinite_valid = true;
            return;
        }
        const __mmask16 fresh = static_cast<__mmask16>(scratch.fused_fresh);
        // The count in a local: the vector store below may alias, so a
        // member read would be reloaded on every bit.
        const int bit_count = input.bit_count;
        for (int bit = 0; bit < bit_count; ++bit) {
            const __m512 value = _mm512_load_ps(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            nonfinite |= span_nonfinite_lanes(value);
            float* const held = history + static_cast<size_t>(bit) * kWidth;
            _mm512_store_ps(
                held, _mm512_mask_blend_ps(fresh, _mm512_min_ps(value, _mm512_load_ps(held)), value));
            decision[static_cast<size_t>(bit)] = static_cast<uint16_t>(
                _mm512_cmp_ps_mask(value, zero_v, _CMP_LE_OQ));
        }
        scratch.lane_nonfinite = nonfinite;
        scratch.lane_nonfinite_valid = true;
    }

    // Packed lane convergence at the exact full-iteration checkpoint. A lane
    // is a GF(2) bit mask: XOR accumulates every canonical row coordinate.
    // Inactive lanes start clear in `satisfied` and
    // this fold only clears bits, so their stale posterior values cannot set
    // one. The fold itself is intrinsic-free and shared: see
    // span_convergence_fold().
    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
        // The first test of a member pass derives every row's parity; every
        // later one folds only the decisions that changed since the last.
        // Same answer as span_convergence_fold().
        if (!parity_state.valid) {
            span_parity_rebuild(input, parity_state,
                                scratch.decision_bits.data());
        }
        return span_parity_test(parity_state, scratch.decision_bits.data(),
                                input.bit_count,
                                scratch.syndrome_lane_bits.data(),
                                input.check_count, active_bits);
    }
};

}  // namespace

// The traits object that the all-horizontal entry point below streams with,
// behind the virtual boundary, so the baseline-ISA any-axis driver can switch
// axes per member without naming a __m512.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx512_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool default_transform) {
    return std::make_unique<SpanTraitsForwarder<Avx512SpanTraits>>(Avx512SpanTraits{
        input,
        output,
        scratch,
        _mm512_setzero_ps(),
        _mm512_set1_ps(-0.0F),
        _mm512_set1_ps(input.min_sum_offset),
        _mm512_set1_ps(input.min_sum_normalization),
        _mm512_set1_ps(-input.min_sum_clamp),
        _mm512_set1_ps(input.min_sum_clamp),
        _mm512_set1_ps(bp::degree_one_min_sum_magnitude<float>()),
        default_transform,
    });
}

HorizontalBatchReport run_horizontal_batch_avx512_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    // Same driver as the AVX2 object, from the same source: see
    // run_horizontal_batch_cross_shot(). This TU supplies only the width-16
    // traits factory, which sets no poison because every store here is masked.
    return run_horizontal_batch_cross_shot<Avx512SpanTraits>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF32& scratch, bool default_transform) {
            return Avx512SpanTraits{
                input,
                output,
                scratch,
                _mm512_setzero_ps(),
                _mm512_set1_ps(-0.0F),
                _mm512_set1_ps(input.min_sum_offset),
                _mm512_set1_ps(input.min_sum_normalization),
                _mm512_set1_ps(-input.min_sum_clamp),
                _mm512_set1_ps(input.min_sum_clamp),
                _mm512_set1_ps(bp::degree_one_min_sum_magnitude<float>()),
                default_transform,
            };
        });
}

}  // namespace ldpc::ensemble_simd::detail
