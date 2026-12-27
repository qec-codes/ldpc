// serial_ensemble_avx2.cpp
//
// Horizontal serial min-sum for ensembles over eight shots at once, float32,
// AVX2. Members, iterations, rows and edges are scalar loops, and a lane is a
// shot.
//
// The control flow is in serial_ensemble_span_stream.hpp: a worker streams a
// span of shots through the lanes, one member after another. This file supplies
// the round bodies and the glue for eight lanes. Compile it with -mavx2 and
// -ffp-contract=off only; it is reached through serial_ensemble_dispatch.cpp.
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
#include <memory>
#include <vector>

namespace ldpc::ensemble_simd::detail {
namespace {

// What an unused lane holds. AVX2 cannot mask a store, so a store writes all
// eight lanes, and a blend with the active mask restores the lanes that have
// stopped (a round with eight active lanes stores without the blend). Unused
// lanes still pass through the arithmetic, so the value is a quiet NaN: a
// signalling one would raise FE_INVALID.
//
// A lane that gets no shot at the start of a member gets none later, because
// lanes take shots in ascending order from the head of the queue. It keeps this
// value for the whole span.
constexpr uint32_t kPoisonBits = 0x7fc00001U;

__m256 lane_mask(uint32_t bits) {
    const __m256i lane_bits = _mm256_setr_epi32(
        1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i selected = _mm256_and_si256(
        _mm256_set1_epi32(static_cast<int>(bits)), lane_bits);
    return _mm256_castsi256_ps(
        _mm256_cmpgt_epi32(selected, _mm256_setzero_si256()));
}

// This object's lane vocabulary for the shared min-sum row rule
// (bp/cpu/simd/min_sum_row_pair.hpp): value masks, as everywhere in this TU.
// MINPS/MAXPS return their second operand on an equal or unordered compare,
// so std::min(a, b) is _mm256_min_ps(b, a) and std::max(a, b) is
// _mm256_max_ps(b, a).
struct RowLanes {
    using v = __m256;
    using mask = __m256;
    static v zero() { return _mm256_setzero_ps(); }
    static v sub(v a, v b) { return _mm256_sub_ps(a, b); }
    static v mul(v a, v b) { return _mm256_mul_ps(a, b); }
    // Emitted as VMINPS/VMAXPS: left to the optimiser the pass-1
    // fold (min2 = min(min2, max(m, min1))) is rewritten into a compare plus
    // two VBLENDVPS per edge, which costs more uops than the three MINPS/MAXPS.
    static v min(v a, v b) {
        v r;
        __asm__("vminps %2, %1, %0" : "=x"(r) : "x"(b), "x"(a));
        return r;
    }
    static v max(v a, v b) {
        v r;
        __asm__("vmaxps %2, %1, %0" : "=x"(r) : "x"(b), "x"(a));
        return r;
    }
    static mask lt(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static mask eq(v a, v b) { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
    static v select(mask m, v on_true, v on_false) {
        return _mm256_blendv_ps(on_false, on_true, m);
    }
    static v negate_where(mask m, v a) {
        return _mm256_xor_ps(a, _mm256_and_ps(m, _mm256_set1_ps(-0.0F)));
    }
};
using RowPair = bp::lanes::MinSumRowPairLanes<RowLanes>;
using RowTransform = bp::lanes::MinSumRowTransform<RowLanes>;

// Width-8 glue for the shared span stream. Everything here is per-TU by
// necessity (intrinsics, poison, the round bodies); the lane bookkeeping,
// boundary events and drain are not, and live in the skeleton header.
//
// No lane ever reads a c2b message that it did not write. An edge belongs to
// one row, a member's order visits each row once an iteration, and convergence
// is tested only at the end, so the first iteration of a lane visits every edge
// for the first time and takes +0 instead. When every lane is new (round zero,
// or a refill of a full tile) the load is left out (`C2bSource::Initial`). On
// another refill the new lanes read +0 through a blend (`C2bSource::Fresh`).
struct Avx2SpanTraits {
    static constexpr int kWidth = 8;
    // The lane value type this object streams; the shared span stream and
    // the driver take every view type from it.
    using Scalar = float;
    // The driver template reports provenance from the traits, so
    // the width and the backend name it publishes cannot disagree.
    static constexpr HorizontalBackendKind kBackend =
        HorizontalBackendKind::Avx2;

    const HorizontalBatchInputF32& input;
    HorizontalBatchOutputF32& output;
    WorkerScratchF32& scratch;

    __m256 poison_vector;
    __m256 zero;
    __m256 sign_bit;
    __m256 offset;
    __m256 normalization;
    __m256 lower_clamp;
    __m256 upper_clamp;
    __m256 degree_one;
    bool default_transform;

    // Set once per span. Written by begin_span() before any body reads
    // them.
    __m256 occupied_mask{};
    __m256 initial_c2b{};
    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule{};
    // The member's CSR in schedule order (see begin_member).
    std::vector<int> perm_ptr;
    std::vector<int> perm_row;
    std::vector<int> perm_ind;
    // The row parities the convergence test keeps across the rounds of a
    // member pass (serial_ensemble_span_stream.hpp, SpanParityState).
    SpanParityState parity_state;
    // The row's messages, one lane vector an edge of the longest row: pass 1
    // of the dense round leaves each edge's bit-to-check difference here and
    // pass 2 reads it back (round_body_dense). `row_messages` is the
    // 64-byte-aligned start inside the owning store.
    std::vector<float> row_message_store;
    float* row_messages = nullptr;

    // -- span setup ------------------------------------------------------
    void begin_span(const size_t* span_shots,
                    int span_size,
                    uint32_t bits) {
        occupied_mask = lane_mask(bits);
        initial_c2b = _mm256_blendv_ps(poison_vector, zero, occupied_mask);
        span_seed_syndrome_bits<kWidth>(input, scratch, span_shots,
                                        span_size);
    }

    void begin_member(int member_id, uint32_t bits) {
        member = member_id;
        schedule = member_schedule(input, member);
        span_parity_prepare(input, parity_state);
        parity_state.valid = false;
        // The c2b store and the edge list in schedule order
        // (span_build_schedule_csr).
        span_build_schedule_csr(input, schedule, perm_ptr, perm_row, perm_ind);
        // The row buffer of the dense round, sized for the longest row.
        int longest_row = 0;
        for (int row = 0; row < input.check_count; ++row) {
            const int degree = input.csr_ptr[static_cast<size_t>(row) + 1U] -
                               input.csr_ptr[static_cast<size_t>(row)];
            longest_row = degree > longest_row ? degree : longest_row;
        }
        const size_t message_floats =
            (static_cast<size_t>(longest_row) + 2U) * kWidth + 16U;
        if (row_message_store.size() < message_floats) {
            row_message_store.resize(message_floats);
        }
        row_messages =
            row_message_store.data() +
            ((64U - (reinterpret_cast<uintptr_t>(row_message_store.data()) &
                     63U)) &
             63U) /
                sizeof(float);
        // Every occupied lane receives the shared prior. Tail lanes are
        // poisoned and must remain poisoned through every active blend.
        for (int bit = 0; bit < input.bit_count; ++bit) {
            __m256 prior = _mm256_set1_ps(
                input.channel_llrs[static_cast<size_t>(bit)]);
            if (bits != 0xffU) {
                prior = _mm256_blendv_ps(poison_vector, prior, occupied_mask);
            }
            _mm256_store_ps(
                scratch.posterior.data() +
                    static_cast<size_t>(bit) * kWidth,
                prior);
        }
        // No c2b clear is needed. On round zero every edge reads the synthetic
        // initial_c2b vector and its first active-blended store writes valid
        // values plus quiet-NaN tail poison.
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
        const __m256 fresh_mask = lane_mask(fresh_bits);
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const float* const channel_llrs = input.channel_llrs;
        float* const posterior_base = scratch.posterior.data();
        for (int bit = 0; bit < bit_count; ++bit) {
            float* const ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m256 prior = _mm256_set1_ps(
                channel_llrs[static_cast<size_t>(bit)]);
            _mm256_store_ps(
                ptr,
                _mm256_blendv_ps(_mm256_load_ps(ptr), prior, fresh_mask));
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
            alignas(32) float lanes[kWidth];
            _mm256_store_ps(
                lanes,
                _mm256_load_ps(scratch.posterior.data() +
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
        if (bits == 0xffU) {
            return;
        }
        const int occupied = std::popcount(bits);
        for (int bit = 0; bit < input.bit_count; ++bit) {
            const float* lanes =
                scratch.posterior.data() + static_cast<size_t>(bit) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(std::bit_cast<uint32_t>(
                           lanes[static_cast<size_t>(lane)]) == kPoisonBits);
            }
        }
        for (int edge = 0; edge < input.edge_count; ++edge) {
            const float* lanes =
                scratch.c2b.data() + static_cast<size_t>(edge) * kWidth;
            for (int lane = occupied; lane < kWidth; ++lane) {
                assert(std::bit_cast<uint32_t>(
                           lanes[static_cast<size_t>(lane)]) == kPoisonBits);
            }
        }
#else
        (void)bits;
#endif
    }

    // -- the round bodies -------------------------------------------------
    //
    // `Source` is a template parameter so the fresh-free body compiles to the
    // plain-load instruction stream with no residual predicate: the c2b read
    // is a plain load, and the blend against the fresh mask exists only in the
    // body that has fresh lanes to serve. Round zero keeps the load-elided
    // form.
    //
    // The row is the row method (bp/cpu/simd/min_sum_row_pair.hpp): pass 1
    // folds min1/min2 and the parity, the row forms one transformed and
    // clamped pair, and pass 2 selects by equality with min1 and applies the
    // sign.
    //
    // `kAllActive` is the dense round every one of whose eight lanes is
    // active, whatever its c2b source (run_round decides). An active lane is
    // an occupied lane, so no lane holds poison and every active blend is the
    // identity: the body stores unblended and folds the raw magnitude. A Fresh
    // round keeps its fresh-lane c2b blend; partial rounds keep both.
    template <C2bSource Source, bool kAllActive = false>
    void round_body(uint32_t active_bits, uint32_t fresh_bits) {
        // Locals: the compiler cannot prove that the stores below leave the
        // members alone, and would load every constant again after each store.
        const __m256 zero_v = zero;
        const __m256 sign_bit_v = sign_bit;
        const __m256 degree_one_v = degree_one;
        const __m256 bound_v = _mm256_set1_ps(bp::message_bound<float>(input.check_count));
        const __m256 initial_c2b_v = initial_c2b;
        const RowTransform row_transform{
            offset,
            normalization,
            lower_clamp,
            upper_clamp,
            !default_transform,
            input.min_sum_offset > 0.0F,
            input.min_sum_clamp > 0.0F,
        };
        float* const posterior_base = scratch.posterior.data();
        float* const c2b_base = scratch.c2b.data();
        const uint32_t* const syndrome_bits = scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = perm_ptr.data();
        const int* const csr_ind = perm_ind.data();
        const int* const perm_rows = perm_row.data();

        [[maybe_unused]] const __m256 active_mask = lane_mask(active_bits);
        const __m256 fresh_mask =
            Source == C2bSource::Fresh ? lane_mask(fresh_bits) : zero_v;

        [[maybe_unused]] const __m256 inactive_negzero =
            _mm256_andnot_ps(active_mask, _mm256_set1_ps(-0.0F));

        // An active-lane blend, which the all-active body does not need.
        const auto keep_active = [&](__m256 old_value, __m256 new_value) {
            if constexpr (kAllActive) {
                (void)old_value;
                return new_value;
            } else {
                return _mm256_blendv_ps(old_value, new_value, active_mask);
            }
        };

        // One row's live min-sum state. This kernel keeps exactly one alive:
        // it declines the row-pair plan (see the row loop at the end of this
        // function), so there is one dependency chain per lane group and one
        // copy of the per-edge arithmetic below.
        struct RowState {
            __m256 min1;
            __m256 min2;
            __m256 parity;
            // The row's pair, formed once where min1/min2 die.
            RowPair pair;
            __m256 pair_diff;
            // pair.otherwise with the row's parity sign already applied.
            __m256 signed_otherwise;
            int start;
            int end;
            int degree;
        };

        const auto read_c2b = [&](const float* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return initial_c2b_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return _mm256_load_ps(ptr);
            } else {
                // The fresh lanes read +0: the lane mask is all-ones or
                // all-zero, so clearing them is the blend against zero_v bit
                // for bit, in one uop (the load folded) where VBLENDVPS
                // costs three. Nearly every round of a refilled stream is a
                // Fresh round, and this read runs twice per edge.
                return _mm256_andnot_ps(fresh_mask, _mm256_load_ps(ptr));
            }
        };

        const auto read_edge = [&](int edge) {
            return read_c2b(c2b_base + static_cast<size_t>(edge) * kWidth);
        };
        // On a Fresh round pass 1 writes the cleared c2b back, so the emit pass reads it with a plain load. The
        // stored bits are the bits it would have read: each edge is in one row, and the emit store overwrites them.
        const auto read_edge_emit = [&](int edge) {
            if constexpr (Source == C2bSource::Fresh) {
                return _mm256_load_ps(c2b_base + static_cast<size_t>(edge) * kWidth);
            } else {
                return read_edge(edge);
            }
        };

        const auto begin_row = [&](int row) {
            RowState state;
            state.min1 = _mm256_set1_ps(
                std::numeric_limits<float>::max());
            state.min2 = state.min1;
            state.parity = zero_v;
            state.start = csr_ptr[static_cast<size_t>(row)];
            state.end = csr_ptr[static_cast<size_t>(row + 1)];
            state.degree = state.end - state.start;
            return state;
        };

        // The row fold (min_sum_row_fold: min2 = min(min2, max(m, min1)),
        // min1 = min(min1, m)) on the magnitudes' bit patterns. Every value
        // the fold sees is a non-negative, ordered float: a magnitude has
        // its sign cleared, an inactive lane's is the masked +0, the seeds
        // are +FLT_MAX, and no active lane holds a NaN (c2b is clipped at the
        // message bound, so a message is never inf - inf). On those the
        // signed 32-bit order is the float order, so VPMINSD/VPMAXSD return
        // the bits MINPS/MAXPS return. They do it in one cycle, which is
        // what bounds pass 1 (a loop-carried chain), and off
        // the floating-point adders the subtractions need.
        const auto fold_magnitude = [](__m256& min1, __m256& min2,
                                       __m256 magnitude) {
            const __m256i m = _mm256_castps_si256(magnitude);
            const __m256i low = _mm256_castps_si256(min1);
            min2 = _mm256_castsi256_ps(_mm256_min_epi32(
                _mm256_castps_si256(min2), _mm256_max_epi32(m, low)));
            min1 = _mm256_castsi256_ps(_mm256_min_epi32(low, m));
        };

        const auto scan_edge = [&](__m256& min1, __m256& min2,
                                   __m256& parity, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            const __m256 posterior = _mm256_load_ps(
                posterior_base + static_cast<size_t>(bit) * kWidth);
            const __m256 old_c2b = read_edge(edge);
            if constexpr (Source == C2bSource::Fresh) {
                _mm256_store_ps(c2b_base + static_cast<size_t>(edge) * kWidth, old_c2b);
            }
            const __m256 message =
                _mm256_sub_ps(posterior, old_c2b);
            const __m256 magnitude =
                _mm256_andnot_ps(sign_bit_v, message);
            const __m256 sign =
                _mm256_cmp_ps(message, zero_v, _CMP_LE_OQ);

            // Mask the inactive quiet-NaN poison first on a partial round:
            // the fold orders bit patterns, which is the float order only
            // without a NaN, and the pair formed from an unmasked lane could
            // raise a flag. Every store is guarded by active_mask, so the
            // substituted zero is invisible; an all-active round has no
            // poison to mask.
            if constexpr (kAllActive) {
                fold_magnitude(min1, min2, magnitude);
            } else {
                fold_magnitude(min1, min2,
                               _mm256_and_ps(magnitude, active_mask));
            }
            parity = _mm256_xor_ps(parity, sign);
        };

        // FENV. The pair is formed only for a row with an edge: a
        // degree-zero row's minima still hold the +FLT_MAX seed, and
        // multiplying that by a normalisation above one would raise
        // FE_OVERFLOW for a message no edge carries. On a row with an edge an
        // inactive lane's minima are the masked +0 (min2 of a degree-one row
        // is replaced by the degree-one constant), so a partial round's pair
        // raises nothing an active lane's does not.
        const auto fold_syndrome = [&](RowState& state, int row) {
            state.parity = _mm256_xor_ps(
                state.parity,
                lane_mask(syndrome_bits[static_cast<size_t>(row)]));
            if (state.degree > 0) {
                // The pair forms from the minima clipped at the message
                // bound (MINPS, the bound first; the minima hold no
                // poison); the raw min1 still recognises the argmin edge in
                // pass 2.
                state.pair = bp::lanes::min_sum_row_pair<RowLanes>(
                    _mm256_min_ps(bound_v, state.min1), _mm256_min_ps(bound_v, state.min2),
                    state.degree, degree_one_v, row_transform);
                state.pair_diff = _mm256_xor_ps(state.pair.on_min1,
                                                state.pair.otherwise);
                state.signed_otherwise = _mm256_xor_ps(
                    state.pair.otherwise,
                    _mm256_and_ps(state.parity, sign_bit_v));
            }
        };

        const auto emit_edge = [&](const RowState& state, int edge) {
            const int bit = csr_ind[static_cast<size_t>(edge)];
            float* const posterior_ptr =
                posterior_base + static_cast<size_t>(bit) * kWidth;
            const __m256 old_posterior = _mm256_load_ps(posterior_ptr);
            const __m256 old_c2b = read_edge_emit(edge);

            // Canonical rows name each column once, so this is the
            // difference pass 1 folded.
            const __m256 incoming =
                _mm256_sub_ps(old_posterior, old_c2b);
            const __m256 incoming_sign =
                _mm256_cmp_ps(incoming, zero_v, _CMP_LE_OQ);

            // min_sum_row_message with the on_min1/otherwise select written
            // as otherwise ^ (equal & (on_min1 ^ otherwise)): the same bits
            // (the mask is all-ones or all-zero per lane) in two uops where
            // VBLENDVPS costs three, the xor of the pair hoisted per row.
            // The sign is (parity ^ incoming_sign) & sign_bit; its parity
            // half is a row constant and is already in signed_otherwise.
            // Equality of two non-negative ordered floats is equality of
            // their bits (see fold_magnitude); the integer compare keeps the
            // floating-point ports for the subtractions.
            const __m256 is_min1 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_castps_si256(_mm256_andnot_ps(sign_bit_v, incoming)),
                _mm256_castps_si256(state.min1)));
            const __m256 selected = _mm256_xor_ps(
                state.signed_otherwise,
                _mm256_and_ps(is_min1, state.pair_diff));
            const __m256 new_c2b = _mm256_xor_ps(
                selected, _mm256_and_ps(incoming_sign, sign_bit_v));
            _mm256_store_ps(
                c2b_base + static_cast<size_t>(edge) * kWidth,
                keep_active(old_c2b, new_c2b));

            const __m256 delta = _mm256_sub_ps(new_c2b, old_c2b);
            if constexpr (kAllActive) {
                _mm256_store_ps(posterior_ptr,
                                _mm256_add_ps(old_posterior, delta));
            } else {
                // An inactive lane adds -0.0, which returns every posterior
                // bit pattern (+-0, infinities, the quiet-NaN poison) as it
                // was: the blend against old_posterior is not needed.
                _mm256_store_ps(
                    posterior_ptr,
                    _mm256_add_ps(
                        old_posterior,
                        _mm256_or_ps(_mm256_and_ps(delta, active_mask),
                                     inactive_negzero)));
            }
        };

        const auto run_row = [&](int position) {
            const int row = perm_rows[static_cast<size_t>(position)];
            RowState state = begin_row(position);
            // Pass 1 over kChains interleaved accumulators. The fold is a
            // loop-carried chain that the rest of the edge's work cannot
            // hide on a long row; splitting the edges round-robin over
            // independent (min1, min2, parity) triples and merging them once
            // per row divides that latency. The merged min1/min2 are the two
            // smallest magnitudes of the row's multiset (with the +FLT_MAX
            // seeds), exactly what the single chain leaves: the fold is a
            // pair of order statistics (fold_magnitude), so the grouping
            // cannot change a bit. Parity is an XOR.
            constexpr int kChains = 2;
            __m256 chain_min1[kChains];
            __m256 chain_min2[kChains];
            __m256 chain_parity[kChains];
            for (int chain = 0; chain < kChains; ++chain) {
                chain_min1[chain] = state.min1;
                chain_min2[chain] = state.min2;
                chain_parity[chain] = zero_v;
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
                chain_min2[0] = _mm256_castsi256_ps(_mm256_min_epi32(
                    _mm256_castps_si256(chain_min2[0]),
                    _mm256_castps_si256(chain_min2[chain])));
                chain_parity[0] = _mm256_xor_ps(chain_parity[0], chain_parity[chain]);
            }
            state.min1 = chain_min1[0];
            state.min2 = chain_min2[0];
            state.parity = chain_parity[0];
            fold_syndrome(state, row);
            for (int edge = state.start; edge < state.end; ++edge) {
                emit_edge(state, edge);
            }
        };

        // This kernel walks the order one row at a time. A row-pair plan only
        // groups adjacent rows that commute, so the result is the same.
        for (int position = 0; position < schedule.unit_count; ++position) {
            run_row(position);
        }
    }

    // The dense round: all eight lanes active (no poison, no active blend),
    // which is nearly every round of a refilled stream. The same row rule and
    // the same bits as round_body<Source, true>, arranged around what the
    // round is bound by: the vector ports, and the stores:
    //
    //   * Pass 1 keeps the message. Each edge's bit-to-check difference goes
    //     to a row buffer (two edges a cache line, stored back to back, which
    //     the store buffer drains as one line), so pass 2 neither subtracts
    //     again nor needs the posterior before its own update.
    //   * The sign is the message's sign bit. The row rule's predicate is
    //     `message <= 0`. For every message that is not a zero that is its
    //     sign bit, so the parity is the XOR of the messages themselves (bit
    //     31) and an edge's sign is `message & sign_bit`, no compare in
    //     either pass. A message of +0 satisfies the predicate with a clear
    //     sign bit; a row has one only if some lane's min1 is zero, which the
    //     row tests once, and such a row recomputes its parity from the
    //     predicate and emits through the predicate (the exact path). No active lane holds a
    //     NaN (see fold_magnitude in round_body).
    //   * Pass 2 emits two edges a step, its two c2b stores back to back.
    //
    // A fresh lane's c2b reads as +0 in both passes, as in round_body; the
    // canonical-row argument (a row names each column once) is what makes the
    // kept message the difference pass 2 would recompute.
    template <C2bSource Source>
    void round_body_dense(uint32_t fresh_bits) {
        // Locals first, for the aliasing reason round_body states.
        const __m256 zero_v = zero;
        const __m256 sign_bit_v = sign_bit;
        const __m256 degree_one_v = degree_one;
        const __m256 bound_v =
            _mm256_set1_ps(bp::message_bound<float>(input.check_count));
        const __m256 initial_c2b_v = initial_c2b;
        const RowTransform row_transform{
            offset,
            normalization,
            lower_clamp,
            upper_clamp,
            !default_transform,
            input.min_sum_offset > 0.0F,
            input.min_sum_clamp > 0.0F,
        };
        float* const posterior_base = scratch.posterior.data();
        float* const c2b_base = scratch.c2b.data();
        float* const messages = row_messages;
        const uint32_t* const syndrome_bits = scratch.syndrome_lane_bits.data();
        const int* const csr_ptr = perm_ptr.data();
        const int* const csr_ind = input.csr_ind;
        const int* const perm_rows = perm_row.data();
        const int unit_count = schedule.unit_count;
        const __m256 fresh_mask =
            Source == C2bSource::Fresh ? lane_mask(fresh_bits) : zero_v;

        const auto read_c2b = [&](const float* ptr) {
            if constexpr (Source == C2bSource::Initial) {
                (void)ptr;
                return initial_c2b_v;
            } else if constexpr (Source == C2bSource::Plain) {
                return _mm256_load_ps(ptr);
            } else {
                return _mm256_andnot_ps(fresh_mask, _mm256_load_ps(ptr));
            }
        };
        // The row fold on the magnitudes' bit patterns (round_body).
        const auto fold_magnitude = [](__m256& min1, __m256& min2,
                                       __m256 magnitude) {
            const __m256i m = _mm256_castps_si256(magnitude);
            const __m256i low = _mm256_castps_si256(min1);
            min2 = _mm256_castsi256_ps(_mm256_min_epi32(
                _mm256_castps_si256(min2), _mm256_max_epi32(m, low)));
            min1 = _mm256_castsi256_ps(_mm256_min_epi32(low, m));
        };

        for (int position = 0; position < unit_count; ++position) {
            const int row = perm_rows[static_cast<size_t>(position)];
            const int start = csr_ptr[static_cast<size_t>(position)];
            const int degree =
                csr_ptr[static_cast<size_t>(position) + 1U] - start;
            const int* const columns = csr_ind + input.csr_ptr[static_cast<size_t>(row)];
            float* const c2b_row =
                c2b_base + static_cast<size_t>(start) * kWidth;

            // Pass 1 on two interleaved chains (round_body, run_row).
            __m256 min1_a = _mm256_set1_ps(std::numeric_limits<float>::max());
            __m256 min2_a = min1_a;
            __m256 min1_b = min1_a;
            __m256 min2_b = min1_a;
            __m256 parity_a = zero_v;
            __m256 parity_b = zero_v;
            const auto scan = [&](__m256& min1, __m256& min2, __m256& parity,
                                  int k) {
                const __m256 message = _mm256_sub_ps(
                    _mm256_load_ps(
                        posterior_base +
                        static_cast<size_t>(columns[k]) * kWidth),
                    read_c2b(c2b_row + static_cast<size_t>(k) * kWidth));
                fold_magnitude(min1, min2,
                               _mm256_andnot_ps(sign_bit_v, message));
                parity = _mm256_xor_ps(parity, message);
                return message;
            };
            int k = 0;
            for (; k + 2 <= degree; k += 2) {
                const __m256 message_a = scan(min1_a, min2_a, parity_a, k);
                const __m256 message_b = scan(min1_b, min2_b, parity_b, k + 1);
                _mm256_store_ps(messages + static_cast<size_t>(k) * kWidth,
                                message_a);
                _mm256_store_ps(
                    messages + (static_cast<size_t>(k) + 1U) * kWidth,
                    message_b);
            }
            if (k < degree) {
                _mm256_store_ps(messages + static_cast<size_t>(k) * kWidth,
                                scan(min1_a, min2_a, parity_a, k));
            }
            // The other chain's min1 folds as a magnitude; its min2 can only
            // lower min2.
            fold_magnitude(min1_a, min2_a, min1_b);
            const __m256 min1 = min1_a;
            const __m256 min2 = _mm256_castsi256_ps(_mm256_min_epi32(
                _mm256_castps_si256(min2_a), _mm256_castps_si256(min2_b)));
            __m256 parity = _mm256_xor_ps(parity_a, parity_b);

            // A zero magnitude in some lane: the sign bit of a +0 message is
            // not its predicate, so the row takes the predicate itself.
            const bool exact = _mm256_movemask_ps(_mm256_castsi256_ps(
                                   _mm256_cmpeq_epi32(
                                       _mm256_castps_si256(min1),
                                       _mm256_setzero_si256()))) != 0;
            if (exact) [[unlikely]] {
                parity = zero_v;
                for (int edge = 0; edge < degree; ++edge) {
                    parity = _mm256_xor_ps(
                        parity,
                        _mm256_cmp_ps(
                            _mm256_load_ps(messages +
                                           static_cast<size_t>(edge) * kWidth),
                            zero_v, _CMP_LE_OQ));
                }
            }
            parity = _mm256_xor_ps(
                parity, lane_mask(syndrome_bits[static_cast<size_t>(row)]));
            if (degree == 0) {
                continue;
            }
            // The pair from the minima clipped at the message bound, formed
            // only for a row with an edge (round_body, fold_syndrome).
            const RowPair pair = bp::lanes::min_sum_row_pair<RowLanes>(
                _mm256_min_ps(bound_v, min1), _mm256_min_ps(bound_v, min2),
                degree, degree_one_v, row_transform);
            const __m256 pair_diff =
                _mm256_xor_ps(pair.on_min1, pair.otherwise);
            const __m256 signed_otherwise = _mm256_xor_ps(
                pair.otherwise, _mm256_and_ps(parity, sign_bit_v));

            // Pass 2. The new message of the row's k-th edge, and through
            // `delta` its posterior increment.
            const auto message_of = [&](int edge, bool exact_sign,
                                        __m256& delta) {
                const __m256 incoming = _mm256_load_ps(
                    messages + static_cast<size_t>(edge) * kWidth);
                const __m256 old_c2b =
                    read_c2b(c2b_row + static_cast<size_t>(edge) * kWidth);
                const __m256 is_min1 =
                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(
                        _mm256_castps_si256(
                            _mm256_andnot_ps(sign_bit_v, incoming)),
                        _mm256_castps_si256(min1)));
                const __m256 sign =
                    exact_sign ? _mm256_cmp_ps(incoming, zero_v, _CMP_LE_OQ)
                               : incoming;
                const __m256 new_c2b = _mm256_xor_ps(
                    _mm256_xor_ps(signed_otherwise,
                                  _mm256_and_ps(is_min1, pair_diff)),
                    _mm256_and_ps(sign, sign_bit_v));
                delta = _mm256_sub_ps(new_c2b, old_c2b);
                return new_c2b;
            };
            const auto emit_row = [&](bool exact_sign) {
                int edge = 0;
                for (; edge + 2 <= degree; edge += 2) {
                    __m256 delta_a;
                    __m256 delta_b;
                    const __m256 new_a = message_of(edge, exact_sign, delta_a);
                    const __m256 new_b =
                        message_of(edge + 1, exact_sign, delta_b);
                    float* const posterior_a =
                        posterior_base +
                        static_cast<size_t>(columns[edge]) * kWidth;
                    float* const posterior_b =
                        posterior_base +
                        static_cast<size_t>(columns[edge + 1]) * kWidth;
                    const __m256 updated_a =
                        _mm256_add_ps(_mm256_load_ps(posterior_a), delta_a);
                    const __m256 updated_b =
                        _mm256_add_ps(_mm256_load_ps(posterior_b), delta_b);
                    _mm256_store_ps(
                        c2b_row + static_cast<size_t>(edge) * kWidth, new_a);
                    _mm256_store_ps(
                        c2b_row + (static_cast<size_t>(edge) + 1U) * kWidth,
                        new_b);
                    _mm256_store_ps(posterior_a, updated_a);
                    _mm256_store_ps(posterior_b, updated_b);
                }
                if (edge < degree) {
                    __m256 delta;
                    const __m256 new_c2b = message_of(edge, exact_sign, delta);
                    float* const posterior_ptr =
                        posterior_base +
                        static_cast<size_t>(columns[edge]) * kWidth;
                    const __m256 updated =
                        _mm256_add_ps(_mm256_load_ps(posterior_ptr), delta);
                    _mm256_store_ps(
                        c2b_row + static_cast<size_t>(edge) * kWidth, new_c2b);
                    _mm256_store_ps(posterior_ptr, updated);
                }
            };
            if (exact) [[unlikely]] {
                emit_row(true);
            } else {
                emit_row(false);
            }
        }
    }

    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        // A round with all eight lanes active runs unblended: the dense body
        // when the lanes hold c2b, and the load-elided body on a round that
        // seeds every lane (no c2b to read, so a row buffer would save
        // nothing there).
        if (active_bits == 0xffU) {
            if (source == C2bSource::Initial) {
                round_body<C2bSource::Initial, true>(active_bits, fresh_bits);
            } else if (source == C2bSource::Plain) {
                round_body_dense<C2bSource::Plain>(fresh_bits);
            } else {
                round_body_dense<C2bSource::Fresh>(fresh_bits);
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

    // The per-ISA half of the per-bit lane-bitmask convergence test:
    // `_mm256_movemask_ps` of the `_CMP_LE_OQ` compare, so every lane's hard
    // decision is the strict `<= 0` bit, including the tail lanes, whose
    // quiet-NaN poison compares false under the ordered predicate.
    //
    // Four bits a step. The pass is bound by its stores: the store buffer
    // drains one cache line a cycle, and a 16-bit decision
    // store between two history stores makes every store its own line. So a
    // step takes four bits, writes their four decision masks as one 64-bit
    // store (the masks are little-endian uint16 neighbours) and its four
    // history vectors back to back, two to a line.
    //
    // The non-finite lanes are the lanes whose largest magnitude bit pattern
    // over the bits lies above the largest finite one: one AND and one integer
    // maximum a bit in a vector accumulator, the same lanes
    // span_nonfinite_lanes() ORs together a bit at a time.
    void build_decision_bits() {
        const __m256 zero_v = zero;
        const float* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        // The fused round-minimum fold (WorkerScratch::fused_history):
        // min(posterior, held), posterior first, as the rule reads, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        float* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        // Locals: the stores below may alias the input and scratch members.
        const int bit_count = input.bit_count;
        const __m256i magnitude_bits = _mm256_set1_epi32(0x7fffffff);
        __m256i largest = _mm256_setzero_si256();
        const auto note = [&](__m256 value) {
            largest = _mm256_max_epi32(
                largest,
                _mm256_and_si256(_mm256_castps_si256(value), magnitude_bits));
        };
        const auto decide = [&](__m256 value) {
            return static_cast<uint64_t>(static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_cmp_ps(value, zero_v, _CMP_LE_OQ))));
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
                const float* const p =
                    posterior_base + static_cast<size_t>(bit) * kWidth;
                const __m256 v0 = _mm256_load_ps(p);
                const __m256 v1 = _mm256_load_ps(p + kWidth);
                const __m256 v2 = _mm256_load_ps(p + 2 * kWidth);
                const __m256 v3 = _mm256_load_ps(p + 3 * kWidth);
                note(v0);
                note(v1);
                note(v2);
                note(v3);
                store_decisions(bit, decide(v0), decide(v1), decide(v2),
                                decide(v3));
            }
            for (; bit < bit_count; ++bit) {
                const __m256 value = _mm256_load_ps(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                note(value);
                decision[static_cast<size_t>(bit)] =
                    static_cast<uint16_t>(decide(value));
            }
        } else {
            const __m256 fresh = lane_mask(scratch.fused_fresh);
            // The blend against the fresh lanes as and/andnot/or: the mask is
            // all-ones or all-zero a lane, so the bits are VBLENDVPS's.
            const auto fold = [&](__m256 value, const float* held) {
                return _mm256_or_ps(
                    _mm256_andnot_ps(fresh,
                                     _mm256_min_ps(value, _mm256_load_ps(held))),
                    _mm256_and_ps(fresh, value));
            };
            for (; bit + 4 <= bit_count; bit += 4) {
                const float* const p =
                    posterior_base + static_cast<size_t>(bit) * kWidth;
                float* const held = history + static_cast<size_t>(bit) * kWidth;
                const __m256 v0 = _mm256_load_ps(p);
                const __m256 v1 = _mm256_load_ps(p + kWidth);
                const __m256 v2 = _mm256_load_ps(p + 2 * kWidth);
                const __m256 v3 = _mm256_load_ps(p + 3 * kWidth);
                note(v0);
                note(v1);
                note(v2);
                note(v3);
                const __m256 h0 = fold(v0, held);
                const __m256 h1 = fold(v1, held + kWidth);
                const __m256 h2 = fold(v2, held + 2 * kWidth);
                const __m256 h3 = fold(v3, held + 3 * kWidth);
                _mm256_store_ps(held, h0);
                _mm256_store_ps(held + kWidth, h1);
                _mm256_store_ps(held + 2 * kWidth, h2);
                _mm256_store_ps(held + 3 * kWidth, h3);
                store_decisions(bit, decide(v0), decide(v1), decide(v2),
                                decide(v3));
            }
            for (; bit < bit_count; ++bit) {
                const __m256 value = _mm256_load_ps(
                    posterior_base + static_cast<size_t>(bit) * kWidth);
                note(value);
                float* const held = history + static_cast<size_t>(bit) * kWidth;
                _mm256_store_ps(held, fold(value, held));
                decision[static_cast<size_t>(bit)] =
                    static_cast<uint16_t>(decide(value));
            }
        }
        scratch.lane_nonfinite = static_cast<uint32_t>(_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpgt_epi32(
                largest, _mm256_set1_epi32(0x7f7fffff)))));
        scratch.lane_nonfinite_valid = true;
    }

    // Packed lane convergence at the exact full-iteration checkpoint. A lane is
    // a GF(2) bit mask: XOR accumulates every canonical row coordinate. The
    // fold is intrinsic-free and shared: see span_convergence_fold(); its
    // accumulator is an ordinary integer, so no per-row `lane_mask()` is
    // materialised.
    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
        // The first test of a member pass derives every row's parity; every
        // later one folds only the decisions that changed since the last.
        // Same answer as span_convergence_fold().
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

// The any-axis boundary's horizontal half.
//
// This is a thin forwarder (SpanTraitsForwarder) onto the very
// traits object run_span_stream() streams above. A mixed member
// set therefore runs the identical
// horizontal arithmetic the all-H entry point runs, and there is exactly one
// place where a horizontal round can change.
//
// It exists only so the any-axis driver, which is compiled at the package
// baseline ISA, can switch axes per member without naming a __m256. The
// all-H entry point below does not go through it.
std::unique_ptr<SpanMemberKernel> make_horizontal_span_kernel_avx2_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool default_transform) {
    const float poison = std::bit_cast<float>(kPoisonBits);
    return std::make_unique<SpanTraitsForwarder<Avx2SpanTraits>>(Avx2SpanTraits{
        input,
        output,
        scratch,
        _mm256_set1_ps(poison),
        _mm256_setzero_ps(),
        _mm256_set1_ps(-0.0F),
        _mm256_set1_ps(input.min_sum_offset),
        _mm256_set1_ps(input.min_sum_normalization),
        _mm256_set1_ps(-input.min_sum_clamp),
        _mm256_set1_ps(input.min_sum_clamp),
        _mm256_set1_ps(bp::degree_one_min_sum_magnitude<float>()),
        default_transform,
    });
}


HorizontalBatchReport run_horizontal_batch_avx2_f32(
    const HorizontalBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    std::vector<WorkerScratchF32>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    // The driver (preflight, stable compaction, the zero-syndrome
    // fast path, the worker partition, the launch forms and the metric
    // reduction) lives once in run_horizontal_batch_cross_shot(). This TU
    // supplies only the width-8 traits factory, which is the one step that
    // cannot be shared: the constants below are __m256, a type the shared
    // header must not name. The template is instantiated here, so everything
    // it inlines is still compiled with this TU's -mavx2.
    const float poison = std::bit_cast<float>(kPoisonBits);
    return run_horizontal_batch_cross_shot<Avx2SpanTraits>(
        input, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchF32& scratch, bool default_transform) {
            return Avx2SpanTraits{
                input,
                output,
                scratch,
                _mm256_set1_ps(poison),
                _mm256_setzero_ps(),
                _mm256_set1_ps(-0.0F),
                _mm256_set1_ps(input.min_sum_offset),
                _mm256_set1_ps(input.min_sum_normalization),
                _mm256_set1_ps(-input.min_sum_clamp),
                _mm256_set1_ps(input.min_sum_clamp),
                _mm256_set1_ps(bp::degree_one_min_sum_magnitude<float>()),
                default_transform,
            };
        });
}

}  // namespace ldpc::ensemble_simd::detail
