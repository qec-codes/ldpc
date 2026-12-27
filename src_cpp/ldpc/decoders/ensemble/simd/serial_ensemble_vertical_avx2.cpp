// serial_ensemble_vertical_avx2.cpp
//
// Vertical serial min-sum for ensembles over eight float32 or four float64
// shots at once, AVX2. Members, iterations, columns and edges are scalar loops,
// and a lane is a shot. serial_ensemble_vertical_neon.cpp includes this same
// body with the NEON lane operations.
//
// It is a kernel of its own, because it
// keeps other state: it walks columns and reads each check-to-bit message from
// a summary of the row that it updates after every edge. The axis is chosen
// once for each member, in `begin_member` (serial_ensemble_anyaxis.cpp).
//
// It must take the steps of bp/cpu/schedules/serial_vertical_bitwise.tpp in the
// same order; the lists above the kernel say which details count. Compile it
// with -mavx2 -ffp-contract=off; it is reached through
// serial_ensemble_dispatch.cpp.
//
// The symbols are explained in serial_ensemble_backend.hpp.

#include "serial_ensemble_span_stream.hpp"

#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
#define LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_NEON 1
#else
#define LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX2 1
#endif
#include "serial_ensemble_vertical_lanes.hpp"

#include "../../bp/shared/bp_numerics.hpp"
#include "../../bp/shared/bp_row_cache.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if !defined(LDPC_ENSEMBLE_VERTICAL_NEON)
#include <immintrin.h>
#endif
#include <limits>
#include <memory>
#include <type_traits>

namespace ldpc::ensemble_simd::detail {
namespace {

// The lane vocabulary of this object, per scalar: float32 at eight lanes,
// float64 at four; `kWidth` is read from it.
// The vocabulary this TU is compiled against: the 256-bit AVX2 one, or the
// 128-bit NEON one when the AArch64 wrapper (serial_ensemble_vertical_neon.cpp)
// includes this body. One source-level schedule at both widths.
#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
template <typename Scalar>
using V256v = VerticalNeonLanes<Scalar>;
#else
template <typename Scalar>
using V256v = VerticalAvx2Lanes<Scalar>;
#endif
// The all-lanes bitmask, per width: 0xFF at eight lanes, 0x0F at four.
template <typename Scalar>
constexpr uint32_t kFullLaneMaskFor =
    (uint32_t{1} << V256v<Scalar>::kWidth) - 1U;
// Identical to the horizontal object's poison, for the same reason.
#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
// On AArch64 the tail-lane poison is +0.0. The ordered vector
// compares this body issues (FCMGT/FCMGE/FCMLT/FCMLE) raise the Invalid
// Operation flag on any NaN operand, quiet ones included, where the AVX2
// _CMP_*_OQ forms stay silent on a quiet NaN; a NaN poison would therefore
// set FE_INVALID on every tile with an invalid tail lane. A zero poison is
// inert in every lane-wise operation (no overflow, no invalid), is never
// exported (only occupied lanes leave a span) and keeps the retained-lane
// assertions below exact, since inactive lanes are never stored.
constexpr uint32_t kPoisonBits = 0U;
#else
constexpr uint32_t kPoisonBits = 0x7fc00001U;
#endif
// The float64 twin of the same quiet NaN, with the same non-zero payload.
#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
constexpr uint64_t kPoisonBits64 = 0ULL;
#else
constexpr uint64_t kPoisonBits64 = 0x7ff8000000000001ULL;
#endif
// The int companions stay int32 at both widths, so their poison does not
// move.
//
// What an unused lane holds in the integer arrays; the floating arrays hold a
// quiet NaN (zero with NEON, whose ordered compares signal on a NaN). AVX2
// cannot mask a store, so unused lanes pass through the arithmetic, every
// comparison is a quiet one (_OQ), and every store is blended with a mask that
// leaves them out. verify_retained_lanes() checks that their bits have not
// changed.
constexpr int kIntPoison = 0x5a5a5a5a;

template <typename Scalar>
Scalar poison_value() {
    if constexpr (std::is_same_v<Scalar, double>) {
        return std::bit_cast<double>(kPoisonBits64);
    } else {
        return std::bit_cast<float>(kPoisonBits);
    }
}

// The unsigned integer of the lane's own width, which is what a bit-for-bit
// comparison of a poisoned lane has to go through: `std::bit_cast` requires
// the two types to be the same size, so the f32 lane checks a uint32 image
// and the f64 lane a uint64 one.
template <typename Scalar>
using PoisonBits =
    std::conditional_t<sizeof(Scalar) == sizeof(uint64_t), uint64_t, uint32_t>;

template <typename Scalar, typename V = V256v<Scalar>>
typename V::mask lane_mask(uint32_t bits) {
    return V::lane_bits_mask(bits);
}

template <typename Scalar, typename V = V256v<Scalar>>
typename V::vi lane_mask_i32(uint32_t bits) {
    return V::mask_to_int(lane_mask<Scalar>(bits));
}

template <typename Scalar, typename V = V256v<Scalar>>
uint32_t mask_bits(typename V::mask mask) {
    return static_cast<uint32_t>(
        static_cast<unsigned>(V::movemask(mask)));
}

template <typename Scalar, typename V = V256v<Scalar>>
typename V::v select_ps(typename V::mask mask, typename V::v yes,
                        typename V::v no) {
    return V::blendv(no, yes, mask);
}

template <typename Scalar, typename V = V256v<Scalar>>
typename V::vi select_i32(typename V::mask mask, typename V::vi yes,
                          typename V::vi no) {
    return V::iblendv(no, yes, mask);
}

// bp::negative_sign(v) == (v <= 0). `_OQ` so a poisoned (quiet NaN) lane
// cannot raise FE_INVALID; a NaN compares false either way, which is what the
// scalar's `v <= 0` also produces.
template <typename Scalar, typename V = V256v<Scalar>>
typename V::mask negative_sign_ps(typename V::v value) {
    return V::template cmp<_CMP_LE_OQ>(value, V::zero());
}

// bp::row_cache_abs(v) == (v < 0) ? -v : v. Not an andnot of the
// sign bit: -0.0 must stay -0.0, and it is observable in the posterior bytes.
template <typename Scalar, typename V = V256v<Scalar>>
typename V::v row_cache_abs_ps(typename V::v value) {
    const typename V::mask negative =
        V::template cmp<_CMP_LT_OQ>(value, V::zero());
    const typename V::v negated = V::xor_(value, V::set1(-Scalar{0}));
    return select_ps<Scalar>(negative, negated, value);
}

// bp::row_cache_key_less: smaller magnitude first, and on an exact magnitude
// tie the later edge (larger CSR id) first.
template <typename Scalar, typename V = V256v<Scalar>>
typename V::mask row_cache_key_less_ps(typename V::v lhs_abs,
                                       typename V::vi lhs_edge,
                                       typename V::v rhs_abs,
                                       typename V::vi rhs_edge) {
    const typename V::mask less =
        V::template cmp<_CMP_LT_OQ>(lhs_abs, rhs_abs);
    const typename V::mask equal =
        V::template cmp<_CMP_EQ_OQ>(lhs_abs, rhs_abs);
    const typename V::mask later = V::icmpgt(lhs_edge, rhs_edge);
    return V::or_(less, V::and_(equal, later));
}

// `known` = (min1_edge < 0) ? 0 : (min2_edge < 0) ? 1 : (min3_edge < 0) ? 2 : 3.
// The ladder fills the slots in order, so counting the occupied ones is the
// same expression.
template <typename Scalar, typename V = V256v<Scalar>>
typename V::vi prefix_length(typename V::vi edge1, typename V::vi edge2,
                            typename V::vi edge3) {
    const typename V::vi none = V::iset1(-1);
    const typename V::vi has1 = V::icmpgt_raw(edge1, none);
    const typename V::vi has2 = V::icmpgt_raw(edge2, none);
    const typename V::vi has3 = V::icmpgt_raw(edge3, none);
    return V::isub(
        V::izero(),
        V::iadd(V::iadd(has1, has2), has3));
}

// ---------------------------------------------------------------------------
// The vertical span kernel
// ---------------------------------------------------------------------------

// The visit of a column:
//
// 1. Forward over its CSC entries: form the message from the row summary
//    without this edge, apply guard 1 (`posterior == incoming ? incoming :
//    posterior`), park the partial posterior by CSC position, and add the
//    message to the running posterior. The summaries are not written.
// 2. Publish the posterior.
// 3. Backward: publish `parked + suffix` under guard 2, which compares with the
//    parked value and not with the array, and update the row summary exactly
//    once an edge.
//
// The row summary has two exact rules. V1, the one in use, is
// bp::update_row_summary_min3 on vectors: the order (|value|, -edge_id), an
// O(1) update, and a rescan of the minima and `known` (never the parity)
// exactly where the scalar code calls refresh_row_summary_minima_min3. V2
// (kScheduleVerticalReferenceSummary, tests only) rebuilds the row after every
// changed edge and is the second reference. The summary depends only on the
// row's current messages under a strict total order, so either way of keeping
// it gives the same bytes.
//
// Details that the tests check: negative_sign(v) is v <= 0; row_cache_abs keeps
// the signed zero (never fabs); of two equal magnitudes the later edge wins;
// rows of degree 0 and 1 take max_llr before offset, normalisation and clamp;
// the order is bound, offset, normalisation, sign, clamp, and a clamp of 0 is
// skipped; a change from +0 to -0 is written and rescans the minima, but not
// the parity, since both are <= 0; an unchanged message does nothing; converged
// lanes do not move.
template <typename Scalar>
struct VerticalAvx2SpanKernel final : SpanMemberKernel {
    using V = V256v<Scalar>;
    using v = typename V::v;
    using vi = typename V::vi;
    using vmask = typename V::mask;
    static constexpr int kWidth = V::kWidth;

    const AnyAxisBatchInput<Scalar>& input;
    const HorizontalBatchInput<Scalar>& graph;
    HorizontalBatchOutput<Scalar>& output;
    WorkerScratch<Scalar>& scratch;
    // V2 when true: rebuild the whole row after every changed edge.
    bool reference_summary;

    v poison_vector = V::zero();
    v zero = V::zero();
    v sign_bit = V::zero();
    v offset = V::zero();
    v normalization = V::zero();
    v message_bound = V::zero();
    v clamp_low = V::zero();
    v clamp_high = V::zero();
    v degree_one = V::zero();
    bool offset_active = false;
    bool clamp_active = false;

    // Set once per span.
    uint32_t occupied_bits = 0;
    vmask occupied_mask{};
    bool partial_span = false;

    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule;

    // run_span_stream() calls seed_posterior(fresh) and then
    // write_syndrome_bits(lane_shot, fresh) with the same mask, in that order,
    // at every refill boundary. The vertical row parity is the one piece of
    // seeded state that depends on the incoming shot's syndrome, so it is
    // written by the second of those two calls; this carries the mask between
    // them and is asserted to agree.
    uint32_t pending_fresh_bits = 0;

    VerticalAvx2SpanKernel(const AnyAxisBatchInput<Scalar>& any_axis_input,
                           HorizontalBatchOutput<Scalar>& batch_output,
                           WorkerScratch<Scalar>& worker_scratch,
                           bool use_reference_summary)
        : input(any_axis_input),
          graph(any_axis_input.horizontal),
          output(batch_output),
          scratch(worker_scratch),
          reference_summary(use_reference_summary) {
        // Every constant here is built at the lane's own scalar, which is what
        // makes this object and its AVX-512 twin the same kernel at
        // two widths. Naming `float` in any of these
        // rounds a float64 lane's constant to binary32, and a bound that is
        // half an ulp away from the one the caller asked for is a different
        // bound: it puts a different set of messages on the clamp, and the two
        // objects then publish different corrections for the same input.
        poison_vector = V::set1(poison_value<Scalar>());
        sign_bit = V::set1(-Scalar{0});
        offset = V::set1(graph.min_sum_offset);
        normalization = V::set1(graph.min_sum_normalization);
        // The scalar's message bound (bp::message_bound) and configured
        // clamp, skipped at 0.
        message_bound = V::set1(bp::message_bound<Scalar>(graph.check_count));
        clamp_low = V::set1(-graph.min_sum_clamp);
        clamp_high = V::set1(graph.min_sum_clamp);
        degree_one =
            V::set1(bp::degree_one_min_sum_magnitude<Scalar>());
        offset_active = graph.min_sum_offset > Scalar{0};
        clamp_active = graph.min_sum_clamp > Scalar{0};
    }

    static std::size_t lane_offset(int item) {
        return static_cast<std::size_t>(item) * kWidth;
    }

    // -- lane-tail poison --------------------------------------------------

    void poison_float_tail(AlignedVector<Scalar>& values,
                           int item_count,
                           int occupied) const {
        // The poison is the lane's own quiet NaN. `kPoisonBits` is the 32-bit
        // pattern; float64 needs the 64-bit one, chosen so the same argument
        // holds: a poisoned lane never becomes a minimum, because every
        // comparison against a NaN is false under the `_OQ` predicates this
        // object uses.
        const Scalar poison = poison_value<Scalar>();
        for (int item = 0; item < item_count; ++item) {
            Scalar* const base = values.data() + lane_offset(item);
            for (int lane = occupied; lane < kWidth; ++lane) {
                base[static_cast<std::size_t>(lane)] = poison;
            }
        }
    }

    void poison_int_tail(AlignedIntVector& values,
                         int item_count,
                         int occupied) const {
        for (int item = 0; item < item_count; ++item) {
            int* const base = values.data() + lane_offset(item);
            for (int lane = occupied; lane < kWidth; ++lane) {
                base[static_cast<std::size_t>(lane)] = kIntPoison;
            }
        }
    }

    void poison_tail_lanes(int occupied) {
        poison_float_tail(scratch.c2b, graph.edge_count, occupied);
        poison_float_tail(scratch.posterior, graph.bit_count, occupied);
        poison_float_tail(scratch.row_min1, graph.check_count, occupied);
        poison_float_tail(scratch.row_min2, graph.check_count, occupied);
        poison_float_tail(scratch.row_min3, graph.check_count, occupied);
        poison_float_tail(scratch.column_parked, input.max_column_degree,
                          occupied);
        poison_float_tail(scratch.column_message, input.max_column_degree,
                          occupied);
        poison_int_tail(scratch.row_min1_edge, graph.check_count, occupied);
        poison_int_tail(scratch.row_min2_edge, graph.check_count, occupied);
        poison_int_tail(scratch.row_min3_edge, graph.check_count, occupied);
        poison_int_tail(scratch.row_known, graph.check_count, occupied);
        poison_int_tail(scratch.row_parity, graph.check_count, occupied);
    }

    // -- masked stores -----------------------------------------------------

    static void blend_store_ps(Scalar* ptr, v value, vmask mask) {
        V::store(ptr, select_ps<Scalar>(mask, value, V::load(ptr)));
    }

    static void blend_store_i32(int* ptr, vi value, vmask mask) {
        V::istore(ptr, select_i32<Scalar>(mask, value, V::iload(ptr)));
    }

    // The same blend with the previous content supplied by the caller: the
    // summary arrays are plain float*/int*, so a compiler cannot prove the
    // edge write in between did not alias them and would otherwise reload
    // every field it has already read.
    static void blend_store_ps(Scalar* ptr,
                               v value,
                               v previous,
                               vmask mask) {
        V::store(ptr, select_ps<Scalar>(mask, value, previous));
    }

    static void blend_store_i32(int* ptr,
                                vi value,
                                vi previous,
                                vmask mask) {
        V::istore(ptr, select_i32<Scalar>(mask, value, previous));
    }

    // -- span/member seeding ----------------------------------------------

    void begin_span(const std::size_t* span_shots,
                    int span_size,
                    uint32_t bits) override {
        occupied_bits = bits;
        occupied_mask = lane_mask<Scalar>(bits);
        partial_span = bits != kFullLaneMaskFor<Scalar>;
        span_seed_syndrome_bits<kWidth>(graph, scratch, span_shots, span_size);
        if (partial_span) {
            // A lane outside the span's occupied set is never seeded at all
            // (lanes take shots in ascending index from the head of the FIFO
            // queue), so poisoning once per span is enough.
            poison_tail_lanes(std::min(kWidth, span_size));
        }
    }

    // Every syndrome-independent piece of one member's start state, for the
    // named lanes. The row parity is the one field that is not here; it is
    // seeded beside the syndrome masks, which is the only place the incoming
    // shot's syndrome is known.
    //
    // This is `seed_state`, the vertical generalisation of the horizontal
    // `seed_posterior`: O(E + N + C) rather than O(N), because a fresh lane
    // must reset every b2c edge and all eight row-summary fields as well
    // as the posterior. That cost is the vertical axis's, and it is
    // why the byte model prices the two axes apart.
    void seed_axis_state(vmask mask) {
        // Every bit-to-check message starts at its bit's channel prior.
        const int* const csr_ind = graph.csr_ind;
        const Scalar* const channel = graph.channel_llrs;
        Scalar* const b2c = scratch.c2b.data();
        for (int edge = 0; edge < graph.edge_count; ++edge) {
            const int bit = csr_ind[static_cast<std::size_t>(edge)];
            blend_store_ps(
                b2c + lane_offset(edge),
                V::set1(channel[static_cast<std::size_t>(bit)]), mask);
        }
        Scalar* const posterior = scratch.posterior.data();
        for (int bit = 0; bit < graph.bit_count; ++bit) {
            blend_store_ps(
                posterior + lane_offset(bit),
                V::set1(channel[static_cast<std::size_t>(bit)]), mask);
        }
        // The summary of every row: broadcast the shot-independent
        // template. Every vertical shot starts from the same messages,
        // so the minima, their argmin edges and the prefix length are shot- and
        // lane-independent; only the parity moves, and only by the syndrome
        // bit.
        const Scalar* const t_min1 = scratch.template_min1.data();
        const Scalar* const t_min2 = scratch.template_min2.data();
        const Scalar* const t_min3 = scratch.template_min3.data();
        const int* const t_edge1 = scratch.template_min1_edge.data();
        const int* const t_edge2 = scratch.template_min2_edge.data();
        const int* const t_edge3 = scratch.template_min3_edge.data();
        const int* const t_known = scratch.template_known.data();
        for (int row = 0; row < graph.check_count; ++row) {
            const std::size_t base = lane_offset(row);
            const std::size_t index = static_cast<std::size_t>(row);
            blend_store_ps(scratch.row_min1.data() + base,
                           V::set1(t_min1[index]), mask);
            blend_store_ps(scratch.row_min2.data() + base,
                           V::set1(t_min2[index]), mask);
            blend_store_ps(scratch.row_min3.data() + base,
                           V::set1(t_min3[index]), mask);
            blend_store_i32(scratch.row_min1_edge.data() + base,
                            V::iset1(t_edge1[index]), mask);
            blend_store_i32(scratch.row_min2_edge.data() + base,
                            V::iset1(t_edge2[index]), mask);
            blend_store_i32(scratch.row_min3_edge.data() + base,
                            V::iset1(t_edge3[index]), mask);
            blend_store_i32(scratch.row_known.data() + base,
                            V::iset1(t_known[index]), mask);
        }
    }

    // parity = template_parity XOR the row's requested syndrome lane mask.
    void seed_row_parity(vmask mask) {
        const int* const t_parity = scratch.template_parity.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        for (int row = 0; row < graph.check_count; ++row) {
            const std::size_t index = static_cast<std::size_t>(row);
            const vi seed = V::ixor(
                V::iset1(t_parity[index]),
                lane_mask_i32<Scalar>(syndrome_bits[index]));
            blend_store_i32(scratch.row_parity.data() + lane_offset(row), seed,
                            mask);
        }
    }

    void begin_member(int member_id, uint32_t /*bits*/) override {
        member = member_id;
        schedule = any_axis_member_schedule(input, member);
        seed_axis_state(occupied_mask);
    }

    void restore_syndrome_bits() override {
        span_restore_syndrome_bits(graph, scratch);
        // The span head binding is now in place, so the member pass's parity
        // seed is knowable. run_span_stream() calls this immediately after
        // begin_member(), which is why the two halves
        // of the seed are split this way.
        seed_row_parity(occupied_mask);
    }

    void write_syndrome_bits(const std::size_t* lane_shot,
                             uint32_t write_bits) override {
        span_write_syndrome_bits(graph, scratch, lane_shot, write_bits);
        assert(pending_fresh_bits == write_bits &&
               "vertical refill seeds state and syndrome with one mask");
        pending_fresh_bits = 0;
        seed_row_parity(lane_mask<Scalar>(write_bits));
    }

    void seed_posterior(uint32_t fresh_bits) override {
        pending_fresh_bits = fresh_bits;
        seed_axis_state(lane_mask<Scalar>(fresh_bits));
    }

    // -- exports -----------------------------------------------------------

    void secs_lane(int lane, std::size_t shot) override {
        span_secs_lane<kWidth>(graph, output, scratch, lane, shot);
    }

    void export_lanes(const std::size_t* lane_shot,
                      uint32_t lane_bits,
                      int member_id) override {
        if (output.compact_retirement) {
            span_export_compact_lanes<kWidth>(
                graph, output, scratch, lane_shot, lane_bits, member_id);
            return;
        }
        int lane_list[static_cast<std::size_t>(kWidth)];
        const int lane_count = span_lane_list(lane_bits, lane_list);
        // The row index depends on shot and member alone, so it is computed once
        // a lane.
        std::size_t lane_base[static_cast<std::size_t>(kWidth)];
        for (int index = 0; index < lane_count; ++index) {
            lane_base[static_cast<std::size_t>(index)] = output.bit_index(
                lane_shot[static_cast<std::size_t>(lane_list[index])],
                member_id,
                graph.member_count, graph.bit_count);
        }
        for (int bit = 0; bit < graph.bit_count; ++bit) {
            alignas(32) Scalar lanes[static_cast<std::size_t>(kWidth)];
            V::store(lanes,
                            V::load(scratch.posterior.data() +
                                           lane_offset(bit)));
            for (int index = 0; index < lane_count; ++index) {
                output.posterior_llrs[
                    lane_base[static_cast<std::size_t>(index)] +
                    static_cast<std::size_t>(bit)] =
                    lanes[static_cast<std::size_t>(lane_list[index])];
            }
        }
    }

    void verify_retained_lanes(uint32_t bits) override {
#ifndef NDEBUG
        if (bits == kFullLaneMaskFor<Scalar>) {
            return;
        }
        const int occupied = std::popcount(bits);
        // The check is against what poison_float_tail() wrote, at whichever
        // lane type this object was instantiated at: the scratch vectors are
        // `AlignedVector<Scalar>`, so naming one lane type here would compile
        // at that one alone.
        using Bits = PoisonBits<Scalar>;
        const Bits poison_image = std::bit_cast<Bits>(poison_value<Scalar>());
        const auto floats_intact = [&](const AlignedVector<Scalar>& values,
                                       int items) {
            for (int item = 0; item < items; ++item) {
                const Scalar* const base = values.data() + lane_offset(item);
                for (int lane = occupied; lane < kWidth; ++lane) {
                    assert(std::bit_cast<Bits>(
                               base[static_cast<std::size_t>(lane)]) ==
                           poison_image);
                }
            }
        };
        const auto ints_intact = [&](const AlignedIntVector& values,
                                     int items) {
            for (int item = 0; item < items; ++item) {
                const int* const base = values.data() + lane_offset(item);
                for (int lane = occupied; lane < kWidth; ++lane) {
                    assert(base[static_cast<std::size_t>(lane)] == kIntPoison);
                }
            }
        };
        floats_intact(scratch.c2b, graph.edge_count);
        floats_intact(scratch.posterior, graph.bit_count);
        floats_intact(scratch.row_min1, graph.check_count);
        floats_intact(scratch.row_min2, graph.check_count);
        floats_intact(scratch.row_min3, graph.check_count);
        floats_intact(scratch.column_parked, input.max_column_degree);
        floats_intact(scratch.column_message, input.max_column_degree);
        ints_intact(scratch.row_min1_edge, graph.check_count);
        ints_intact(scratch.row_min2_edge, graph.check_count);
        ints_intact(scratch.row_min3_edge, graph.check_count);
        ints_intact(scratch.row_known, graph.check_count);
        ints_intact(scratch.row_parity, graph.check_count);
#else
        (void)bits;
#endif
    }

    // -- row summary maintenance ------------------------------------------

    // refresh_row_summary_minima_min3(): minima, argmin edges and `known`
    // only. The sign parity is untouched: the incremental rule
    // keeps it exact in O(1) before it ever asks for a rescan.
    //
    // The fold walks the whole row for every lane at once, and its
    // compare/blend chain costs the same for one lane as for all of them,
    // while most rescans serve one or two lanes. Up to kLaneRescanLanes
    // lanes therefore take refresh_minima_lane() instead, one scalar walk
    // each.
    static constexpr int kLaneRescanLanes = 4;

    void refresh_minima_masked(int row, vmask mask) {
        const uint32_t bits = mask_bits<Scalar>(mask);
        if (bits == 0) {
            return;
        }
        if (std::popcount(bits) <= kLaneRescanLanes) {
            for (uint32_t rest = bits; rest != 0; rest &= rest - 1U) {
                refresh_minima_lane(row, std::countr_zero(rest));
            }
            return;
        }
        const v empty = V::set1(std::numeric_limits<Scalar>::max());
        const vi none = V::iset1(-1);
        v min1 = empty;
        v min2 = empty;
        v min3 = empty;
        vi min1_edge = none;
        vi min2_edge = none;
        vi min3_edge = none;
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const v abs_msg = row_cache_abs_ps<Scalar>(
                V::load(scratch.c2b.data() + lane_offset(edge)));
            const vi edge_id = V::iset1(edge);
            const vmask take1 = V::template cmp<_CMP_LE_OQ>(abs_msg, min1);
            const vmask take2 = V::andnot(
                take1, V::template cmp<_CMP_LE_OQ>(abs_msg, min2));
            const vmask take3 = V::andnot(
                V::or_(take1, take2),
                V::template cmp<_CMP_LE_OQ>(abs_msg, min3));
            const vmask shift_down = V::or_(take1, take2);
            const v new_min3 =
                select_ps<Scalar>(shift_down, min2, select_ps<Scalar>(take3, abs_msg, min3));
            const vi new_min3_edge = select_i32<Scalar>(
                shift_down, min2_edge, select_i32<Scalar>(take3, edge_id, min3_edge));
            const v new_min2 =
                select_ps<Scalar>(take1, min1, select_ps<Scalar>(take2, abs_msg, min2));
            const vi new_min2_edge = select_i32<Scalar>(
                take1, min1_edge, select_i32<Scalar>(take2, edge_id, min2_edge));
            min1 = select_ps<Scalar>(take1, abs_msg, min1);
            min1_edge = select_i32<Scalar>(take1, edge_id, min1_edge);
            min2 = new_min2;
            min2_edge = new_min2_edge;
            min3 = new_min3;
            min3_edge = new_min3_edge;
        }
        const std::size_t base = lane_offset(row);
        blend_store_ps(scratch.row_min1.data() + base, min1, mask);
        blend_store_ps(scratch.row_min2.data() + base, min2, mask);
        blend_store_ps(scratch.row_min3.data() + base, min3, mask);
        blend_store_i32(scratch.row_min1_edge.data() + base, min1_edge, mask);
        blend_store_i32(scratch.row_min2_edge.data() + base, min2_edge, mask);
        blend_store_i32(scratch.row_min3_edge.data() + base, min3_edge, mask);
        blend_store_i32(scratch.row_known.data() + base,
                        prefix_length<Scalar>(min1_edge, min2_edge, min3_edge), mask);
    }

    // One lane of refresh_minima_masked(): the same take ladder over the
    // row_cache_abs magnitudes in CSR order, so the three slots, their argmin
    // edges and `known` are the vector fold's bits for that lane. The
    // compares are the quiet forms, as the vector's _CMP_*_OQ are. The slots
    // stay sorted, so a magnitude above min3 takes none of them: the common
    // case, and the one test it pays, on std::fabs: numerically the same
    // magnitude (row_cache_abs keeps a zero's sign only for the slot it
    // stores).
    void refresh_minima_lane(int row, int lane) {
        Scalar min1 = std::numeric_limits<Scalar>::max();
        Scalar min2 = min1;
        Scalar min3 = min1;
        int min1_edge = -1;
        int min2_edge = -1;
        int min3_edge = -1;
        const Scalar* const values = scratch.c2b.data() + lane;
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const Scalar value = values[lane_offset(edge)];
            if (!std::islessequal(std::fabs(value), min3)) {
                continue;
            }
            const Scalar magnitude =
                std::isless(value, Scalar{0}) ? -value : value;
            if (std::islessequal(magnitude, min1)) {
                min3 = min2;
                min3_edge = min2_edge;
                min2 = min1;
                min2_edge = min1_edge;
                min1 = magnitude;
                min1_edge = edge;
            } else if (std::islessequal(magnitude, min2)) {
                min3 = min2;
                min3_edge = min2_edge;
                min2 = magnitude;
                min2_edge = edge;
            } else {
                min3 = magnitude;
                min3_edge = edge;
            }
        }
        const std::size_t slot =
            lane_offset(row) + static_cast<std::size_t>(lane);
        scratch.row_min1.data()[slot] = min1;
        scratch.row_min2.data()[slot] = min2;
        scratch.row_min3.data()[slot] = min3;
        scratch.row_min1_edge.data()[slot] = min1_edge;
        scratch.row_min2_edge.data()[slot] = min2_edge;
        scratch.row_min3_edge.data()[slot] = min3_edge;
        scratch.row_known.data()[slot] = (min1_edge >= 0 ? 1 : 0) +
                                         (min2_edge >= 0 ? 1 : 0) +
                                         (min3_edge >= 0 ? 1 : 0);
    }

    // V2: build_row_summary_min3() over the row's current messages, syndrome
    // bit included. Exact by construction: a rebuild is the reference fold.
    void rebuild_row_masked(int row, vmask mask) {
        if (mask_bits<Scalar>(mask) == 0) {
            return;
        }
        const v empty = V::set1(std::numeric_limits<Scalar>::max());
        const vi none = V::iset1(-1);
        v min1 = empty;
        v min2 = empty;
        v min3 = empty;
        vi min1_edge = none;
        vi min2_edge = none;
        vi min3_edge = none;
        // The rebuild folds every edge sign itself, so the seed is the row's
        // syndrome bit alone, exactly build_row_summary_min3's
        // `syndrome_bit` argument. The template's own parity must not enter
        // here: it already contains the start messages' folded signs.
        vi parity = lane_mask_i32<Scalar>(
            scratch.syndrome_lane_bits[static_cast<std::size_t>(row)]);
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const v msg =
                V::load(scratch.c2b.data() + lane_offset(edge));
            const v abs_msg = row_cache_abs_ps<Scalar>(msg);
            const vi edge_id = V::iset1(edge);
            const vmask take1 = V::template cmp<_CMP_LE_OQ>(abs_msg, min1);
            const vmask take2 = V::andnot(
                take1, V::template cmp<_CMP_LE_OQ>(abs_msg, min2));
            const vmask take3 = V::andnot(
                V::or_(take1, take2),
                V::template cmp<_CMP_LE_OQ>(abs_msg, min3));
            const vmask shift_down = V::or_(take1, take2);
            const v new_min3 =
                select_ps<Scalar>(shift_down, min2, select_ps<Scalar>(take3, abs_msg, min3));
            const vi new_min3_edge = select_i32<Scalar>(
                shift_down, min2_edge, select_i32<Scalar>(take3, edge_id, min3_edge));
            const v new_min2 =
                select_ps<Scalar>(take1, min1, select_ps<Scalar>(take2, abs_msg, min2));
            const vi new_min2_edge = select_i32<Scalar>(
                take1, min1_edge, select_i32<Scalar>(take2, edge_id, min2_edge));
            min1 = select_ps<Scalar>(take1, abs_msg, min1);
            min1_edge = select_i32<Scalar>(take1, edge_id, min1_edge);
            min2 = new_min2;
            min2_edge = new_min2_edge;
            min3 = new_min3;
            min3_edge = new_min3_edge;
            parity = V::ixor(
                parity, V::mask_to_int(negative_sign_ps<Scalar>(msg)));
        }
        const std::size_t base = lane_offset(row);
        blend_store_ps(scratch.row_min1.data() + base, min1, mask);
        blend_store_ps(scratch.row_min2.data() + base, min2, mask);
        blend_store_ps(scratch.row_min3.data() + base, min3, mask);
        blend_store_i32(scratch.row_min1_edge.data() + base, min1_edge, mask);
        blend_store_i32(scratch.row_min2_edge.data() + base, min2_edge, mask);
        blend_store_i32(scratch.row_min3_edge.data() + base, min3_edge, mask);
        blend_store_i32(scratch.row_known.data() + base,
                        prefix_length<Scalar>(min1_edge, min2_edge, min3_edge), mask);
        blend_store_i32(scratch.row_parity.data() + base, parity, mask);
    }

    // bp::message_from_summary() in lanes, in the scalar's exact operation
    // order: exclude-self magnitude, the degree-one substitution, the message
    // bound, offset floored at zero, normalisation, the sign, then the
    // configured clamp.
    v message_from_summary(int row, int edge, v incoming) const {
        const std::size_t base = lane_offset(row);
        const v min1 = V::load(scratch.row_min1.data() + base);
        const v min2 = V::load(scratch.row_min2.data() + base);
        const vi min1_edge = V::iload(scratch.row_min1_edge.data() +
                                             base);
        const vi parity = V::iload(scratch.row_parity.data() + base);
        const vmask is_min1 = V::icmpeq(min1_edge, V::iset1(edge));
        v magnitude = select_ps<Scalar>(is_min1, min2, min1);
        const int degree = graph.csr_ptr[static_cast<std::size_t>(row + 1)] -
                           graph.csr_ptr[static_cast<std::size_t>(row)];
        if (degree <= 1) {
            magnitude = select_ps<Scalar>(is_min1, degree_one, magnitude);
        }
        // bp::clip_minimum, through an ordered compare: a poisoned lane's
        // quiet NaN passes without a flag.
        magnitude = select_ps<Scalar>(
            V::template cmp<_CMP_GT_OQ>(magnitude, message_bound), message_bound,
            magnitude);
        if (offset_active) {
            magnitude = V::sub(magnitude, offset);
            magnitude = select_ps<Scalar>(
                V::template cmp<_CMP_LT_OQ>(magnitude, zero), zero, magnitude);
        }
        // The scalar multiplies unconditionally, including by 1.0F, so this
        // does too: there is no default-transform bypass on this axis.
        magnitude = V::mul(magnitude, normalization);
        // `sign_parity != negative_sign(incoming)` is a unary negation, i.e. a
        // sign-bit flip. `0.0F - magnitude` would turn -0 into +0.
        const vmask negate = V::int_to_mask(V::ixor(
            parity, V::mask_to_int(negative_sign_ps<Scalar>(incoming))));
        v message =
            select_ps<Scalar>(negate, V::xor_(magnitude, sign_bit), magnitude);
        if (clamp_active) {
            message = select_ps<Scalar>(V::template cmp<_CMP_LT_OQ>(message, clamp_low),
                                clamp_low, message);
            message = select_ps<Scalar>(V::template cmp<_CMP_GT_OQ>(message, clamp_high),
                                clamp_high, message);
        }
        return message;
    }

    // One edge of a row's summary: guard 2 against the parked baseline,
    // the signed-zero repair, then the maintenance rule.
    void update_edge(int row,
                     int edge,
                     v new_value,
                     v guard_value,
                     vmask live_mask) {
        Scalar* const edge_ptr = scratch.c2b.data() + lane_offset(edge);
        const v old_value = V::load(edge_ptr);
        const vmask guard_hit =
            V::template cmp<_CMP_EQ_OQ>(new_value, guard_value);
        const v stored = select_ps<Scalar>(guard_hit, guard_value, new_value);
        const vmask equal = V::template cmp<_CMP_EQ_OQ>(stored, old_value);
        const vmask sign_differs = V::sign_mask(V::xor_(stored, old_value));
        // Numerically equal with a different bit pattern: only +/-0.0 can do
        // that. The reference kernel moves those bits and refolds the
        // magnitudes, and the sign parity is provably unchanged (both zeros
        // are `<= 0`), so this writes and rescans the minima only.
        const vmask zero_repair =
            V::and_(V::and_(equal, sign_differs), live_mask);
        const vmask changed = V::andnot(equal, live_mask);
        const vmask write = V::or_(zero_repair, changed);
        if (mask_bits<Scalar>(write) == 0) {
            return;
        }
        V::store(edge_ptr, select_ps<Scalar>(write, stored, old_value));

        if (reference_summary) {
            rebuild_row_masked(row, write);
            return;
        }

        const std::size_t base = lane_offset(row);
        // The sign parity is a pure XOR fold and is always O(1). XOR is the
        // identity where sign_flip is zero (frozen and invalid lanes
        // included), so this needs no mask and no branch.
        const vmask sign_flip = V::and_(
            changed, V::xor_(negative_sign_ps<Scalar>(old_value),
                                   negative_sign_ps<Scalar>(stored)));
        int* const parity_target = scratch.row_parity.data() + base;
        V::istore(parity_target, V::ixor(V::iload(parity_target),
                                            V::mask_to_int(sign_flip)));
        if (mask_bits<Scalar>(changed) == 0) {
            refresh_minima_masked(row, zero_repair);
            return;
        }

        const vi edge_id = V::iset1(edge);
        const v abs_new = row_cache_abs_ps<Scalar>(stored);
        const v min1 = V::load(scratch.row_min1.data() + base);
        const v min2 = V::load(scratch.row_min2.data() + base);
        const v min3 = V::load(scratch.row_min3.data() + base);
        const vi min1_edge = V::iload(scratch.row_min1_edge.data() +
                                             base);
        const vi min2_edge = V::iload(scratch.row_min2_edge.data() +
                                             base);
        const vi min3_edge = V::iload(scratch.row_min3_edge.data() +
                                             base);
        const vi known = V::iload(scratch.row_known.data() + base);

        // known < 2 has no trusted min2 to serve: rescan, slots untouched.
        const vmask short_known = V::icmpgt(V::iset1(2), known);
        const vmask active = V::andnot(short_known, changed);
        vmask rescan =
            V::or_(zero_repair, V::and_(short_known, changed));

        const vmask at_three =
            V::icmpeq(known, V::iset1(3));
        const v bound_abs = select_ps<Scalar>(at_three, min3, min2);
        const vi bound_edge = select_i32<Scalar>(at_three, min3_edge, min2_edge);
        const vmask fits =
            row_cache_key_less_ps<Scalar>(abs_new, edge_id, bound_abs, bound_edge);

        const vmask is_slot0 =
            V::icmpeq(min1_edge, edge_id);
        const vmask is_slot1 =
            V::icmpeq(min2_edge, edge_id);
        const vmask is_slot2 = V::and_(
            at_three,
            V::icmpeq(min3_edge, edge_id));
        const vmask touches =
            V::or_(V::or_(is_slot0, is_slot1), is_slot2);

        if (mask_bits<Scalar>(V::or_(
                rescan,
                V::and_(active, V::or_(touches, fits)))) == 0) {
            // Every changed lane is outside its trusted prefix and stays
            // outside: nothing observable moved, which is where the scalar
            // returns too.
            return;
        }

        // Evict the updated edge from the prefix, shifting the tail down.
        const vmask shift_low = V::or_(is_slot0, is_slot1);
        const v empty = V::set1(std::numeric_limits<Scalar>::max());
        const vi none = V::iset1(-1);
        v slot0 = select_ps<Scalar>(is_slot0, min2, min1);
        vi slot0_edge = select_i32<Scalar>(is_slot0, min2_edge, min1_edge);
        v slot1 = select_ps<Scalar>(shift_low, min3, min2);
        vi slot1_edge = select_i32<Scalar>(shift_low, min3_edge, min2_edge);
        v slot2 = select_ps<Scalar>(touches, empty, min3);
        vi slot2_edge = select_i32<Scalar>(touches, none, min3_edge);
        // `touches` is 0 or -1 per lane, so the add is
        // "known - (touches ? 1 : 0)".
        const vi known_after_evict =
            V::iadd(known, V::mask_to_int(touches));
        vi length = known_after_evict;

        // Sorted insert into the sentinel-padded slots, dropping the largest.
        // Skipped outright when no active lane's new key enters its prefix.
        if (mask_bits<Scalar>(V::and_(fits, active)) != 0) {
            const vmask before0 =
                row_cache_key_less_ps<Scalar>(abs_new, edge_id, slot0, slot0_edge);
            const vmask before1 =
                row_cache_key_less_ps<Scalar>(abs_new, edge_id, slot1, slot1_edge);
            const vmask before01 = V::or_(before0, before1);
            const v inserted0 = select_ps<Scalar>(before0, abs_new, slot0);
            const vi inserted0_edge =
                select_i32<Scalar>(before0, edge_id, slot0_edge);
            const v inserted1 =
                select_ps<Scalar>(before0, slot0, select_ps<Scalar>(before1, abs_new, slot1));
            const vi inserted1_edge = select_i32<Scalar>(
                before0, slot0_edge, select_i32<Scalar>(before1, edge_id, slot1_edge));
            const v inserted2 = select_ps<Scalar>(before01, slot1, abs_new);
            const vi inserted2_edge =
                select_i32<Scalar>(before01, slot1_edge, edge_id);
            const vi inserted_length =
                V::imin(V::iadd(length,
                                                  V::iset1(1)),
                                 V::iset1(3));
            slot0 = select_ps<Scalar>(fits, inserted0, slot0);
            slot0_edge = select_i32<Scalar>(fits, inserted0_edge, slot0_edge);
            slot1 = select_ps<Scalar>(fits, inserted1, slot1);
            slot1_edge = select_i32<Scalar>(fits, inserted1_edge, slot1_edge);
            slot2 = select_ps<Scalar>(fits, inserted2, slot2);
            slot2_edge = select_i32<Scalar>(fits, inserted2_edge, slot2_edge);
            length = select_i32<Scalar>(fits, inserted_length, length);
        }

        // Not re-inserted, and the eviction left fewer than two trusted slots.
        const vmask too_short = V::icmpgt(V::iset1(2), known_after_evict);
        rescan = V::or_(
            rescan, V::and_(active, V::andnot(fits, too_short)));

        blend_store_ps(scratch.row_min1.data() + base, slot0, min1, active);
        blend_store_ps(scratch.row_min2.data() + base, slot1, min2, active);
        blend_store_ps(scratch.row_min3.data() + base, slot2, min3, active);
        blend_store_i32(scratch.row_min1_edge.data() + base, slot0_edge,
                        min1_edge, active);
        blend_store_i32(scratch.row_min2_edge.data() + base, slot1_edge,
                        min2_edge, active);
        blend_store_i32(scratch.row_min3_edge.data() + base, slot2_edge,
                        min3_edge, active);
        blend_store_i32(scratch.row_known.data() + base, length, known,
                        active);

        refresh_minima_masked(row, rescan);
    }

    // -- the round ---------------------------------------------------------
    //
    // `fresh_bits` and `C2bSource` are horizontal vocabulary and are unused
    // here by construction: a vertical member's state is fully seeded before
    // its first round and fully re-seeded for a refilled lane (see
    // seed_axis_state), so no round body ever has to substitute a synthetic
    // first-visit value. That is a real difference between the axes: the
    // horizontal c2b is legitimately unwritten on a lane's first
    // round, while a vertical b2c is the channel prior from the start.
    void run_round(uint32_t active_bits,
                   uint32_t /*fresh_bits*/,
                   C2bSource /*source*/) override {
        const vmask live_mask = lane_mask<Scalar>(active_bits);
        const vmask valid_mask = occupied_mask;
        const int* const csc_ptr = input.csc_ptr;
        const int* const csc_ind = input.csc_ind;
        const int* const csc_edge = input.csc_edge;
        const Scalar* const channel = graph.channel_llrs;
        Scalar* const b2c = scratch.c2b.data();
        Scalar* const posterior_base = scratch.posterior.data();
        Scalar* const parked_base = scratch.column_parked.data();
        Scalar* const message_base = scratch.column_message.data();
        const int* const order = schedule.order;
        const int unit_count = schedule.unit_count;

        for (int position = 0; position < unit_count; ++position) {
            const int column = order[static_cast<std::size_t>(position)];
            const int start = csc_ptr[static_cast<std::size_t>(column)];
            const int end = csc_ptr[static_cast<std::size_t>(column + 1)];
            v posterior =
                V::set1(channel[static_cast<std::size_t>(column)]);
            // Forward: emit, park the partial under guard 1, accumulate. The
            // row summaries are not written, so a column that names one row
            // twice emits both messages from the same state, exactly what
            // the fused scalar iteration does.
            for (int index = start; index < end; ++index) {
                const int row = csc_ind[static_cast<std::size_t>(index)];
                const int edge = csc_edge[static_cast<std::size_t>(index)];
                const v incoming =
                    V::load(b2c + lane_offset(edge));
                const v message =
                    message_from_summary(row, edge, incoming);
                const vmask park_hit =
                    V::template cmp<_CMP_EQ_OQ>(posterior, incoming);
                const std::size_t slot = lane_offset(index - start);
                blend_store_ps(message_base + slot, message, valid_mask);
                blend_store_ps(parked_base + slot,
                               select_ps<Scalar>(park_hit, incoming, posterior),
                               valid_mask);
                posterior = V::add(posterior, message);
            }
            blend_store_ps(posterior_base + lane_offset(column), posterior,
                           live_mask);
            // Backward suffix scan: one summary update per edge, guarded
            // against the parked value.
            v suffix = zero;
            for (int index = end - 1; index >= start; --index) {
                const int row = csc_ind[static_cast<std::size_t>(index)];
                const int edge = csc_edge[static_cast<std::size_t>(index)];
                const std::size_t slot = lane_offset(index - start);
                const v parked = V::load(parked_base + slot);
                update_edge(row, edge, V::add(parked, suffix), parked,
                            live_mask);
                suffix =
                    V::add(suffix,
                                  V::load(message_base + slot));
            }
        }
    }

    // The per-ISA half of the per-bit lane-bitmask convergence test, identical
    // to the horizontal object's: `_mm256_movemask_ps` of the same
    // `_CMP_LE_OQ` compare, so every lane's hard decision is the strict
    // `posterior <= 0` rule, tail lanes included (a quiet NaN compares false
    // under the ordered predicate).
    void build_decision_bits() {
        const Scalar* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        uint32_t nonfinite = 0;
        // The fused round-minimum fold (WorkerScratch::fused_history): a
        // compare and blend, `posterior < held ? posterior : held`, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        Scalar* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history == nullptr) {
            for (int bit = 0; bit < graph.bit_count; ++bit) {
                const auto value = V::load(posterior_base + lane_offset(bit));
                nonfinite |= span_nonfinite_lanes(value);
                decision[static_cast<std::size_t>(bit)] = static_cast<uint16_t>(
                    V::movemask(V::template cmp<_CMP_LE_OQ>(value, zero)));
            }
            scratch.lane_nonfinite = nonfinite;
            scratch.lane_nonfinite_valid = true;
            return;
        }
        const auto fresh = lane_mask<Scalar>(scratch.fused_fresh);
        // The count in a local: the vector store below may alias, so a
        // member read would be reloaded on every bit.
        const int bit_count = graph.bit_count;
        for (int bit = 0; bit < bit_count; ++bit) {
            const auto value = V::load(posterior_base + lane_offset(bit));
            nonfinite |= span_nonfinite_lanes(value);
            Scalar* const held = history + lane_offset(bit);
            const auto kept = V::load(held);
            V::store(held, V::blendv(V::blendv(kept, value, V::template cmp<_CMP_LT_OQ>(value, kept)),
                                     value, fresh));
            decision[static_cast<std::size_t>(bit)] = static_cast<uint16_t>(
                V::movemask(V::template cmp<_CMP_LE_OQ>(value, zero)));
        }
        scratch.lane_nonfinite = nonfinite;
        scratch.lane_nonfinite_valid = true;
    }

    uint32_t convergence_bits(uint32_t active_bits) override {
        build_decision_bits();
        return span_convergence_fold(graph, scratch.decision_bits.data(),
                                     scratch.syndrome_lane_bits.data(),
                                     active_bits);
    }
};

}  // namespace

#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_neon_f32(
#else
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx2_f32(
#endif
    const AnyAxisBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool reference_summary) {
    return std::make_unique<VerticalAvx2SpanKernel<float>>(
        input, output, scratch, reference_summary);
}

// The float64 twin. Four lanes, the same body, and
// the same quiet-NaN poison subsystem: AVX2 still has no store masking, so
// an inactive lane still passes through the arithmetic and still has to be
// proven unchanged. The poison constant is the 64-bit pattern.
#if defined(LDPC_ENSEMBLE_VERTICAL_NEON)
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_neon_f64(
#else
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx2_f64(
#endif
    const AnyAxisBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool reference_summary) {
    return std::make_unique<VerticalAvx2SpanKernel<double>>(
        input, output, scratch, reference_summary);
}

}  // namespace ldpc::ensemble_simd::detail
