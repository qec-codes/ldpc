// serial_ensemble_vertical_i16_kernel.inc
//
// Vertical serial min-sum for ensembles over many shots at once, int16. The
// three units serial_ensemble_vertical_crossshot_*i16.cpp include this one
// body, each with its own vector type.
//
// - The result must equal ScalarVerticalMemberI16
//   (serial_ensemble_vertical_i16.cpp), which takes the same steps in the same
//   order.
// - All members are vertical. A mixed int16 set is refused at construction
//   (serial_ensemble_vertical_i16_backend.inc), so there is no test of the axis
//   here.
// - `adds` and `subs` saturate, and max(v, -32767) follows every operation
//   whose result is stored or whose magnitude is taken. abs() therefore never
//   meets -32768.
// - A summary names an edge by its position in the row, because a lane has two
//   bytes and an edge id may not fit. The position is the CSR id minus the
//   row's start, so the order of the edges and the rule for ties are the same.
//
// The symbols are explained in serial_ensemble_backend.hpp. The b2c messages of
// this schedule are held in `scratch.c2b`. V1 and V2 are the two rules for the
// row summary, incremental and full rebuild. The default format Q10.5 has five
// fraction bits.

// First: the including TU is ISA-flagged (see isa_neutral_std.hpp).
#include "../../isa_neutral_std.hpp"

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/shared/bp_fixed_point.hpp"
#include "../../bp/cpu/simd/i16_lane_vector.hpp"
#include "../../../core/error.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#if defined(LDPC_ENSEMBLE_I16_NEON_W8)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr int kWidth = kI16CrossShotWidth;

// What an unused lane holds, in every array: -32768. No magnitude, row position
// (-1 to degree - 1), `known` (0 to 3) or parity (0 or -1) has this value.
constexpr std::int16_t kPoisonValue = kFixedPointPoison;
constexpr uint32_t kAllLanes = kI16AllLaneBits;
constexpr std::int16_t kMagMax = kFixedPointMagnitudeMax;

std::int16_t* item(AlignedVector<std::int16_t>& values, int index) {
    return values.data() + static_cast<std::size_t>(index) * kWidth;
}

[[maybe_unused]] const std::int16_t* item(
    const AlignedVector<std::int16_t>& values,
    int index) {
    return values.data() + static_cast<std::size_t>(index) * kWidth;
}

I16Vector load(const std::int16_t* ptr) {
    return i16v_load(reinterpret_cast<const I16Vector*>(ptr));
}

void store(std::int16_t* ptr, I16Vector value) {
    i16v_store(reinterpret_cast<I16Vector*>(ptr), value);
}

// Both ISA bodies use whole-register stores, so the blend restores the lanes
// this call must not touch: inactive poison included. `previous` is supplied
// by the caller wherever it is already in a register.
void blend_store(std::int16_t* ptr, I16Vector value, I16Mask mask) {
    store(ptr, i16v_blend(load(ptr), value, mask));
}

void blend_store(std::int16_t* ptr,
                 I16Vector value,
                 I16Vector previous,
                 I16Mask mask) {
    store(ptr, i16v_blend(previous, value, mask));
}

// bp::negative_sign at int16: the strict `v <= 0` rule, spelled `1 > v` to
// match the scalar oracle without a less-than-or-equal vector primitive.
I16Mask negative_sign(I16Vector value) {
    return i16v_cmpgt(i16v_set1(1), value);
}

// summary_magnitude(): safe because every value that reaches it has been
// through the symmetric repair, so -32768 is never a payload.
I16Vector summary_magnitude(I16Vector value) {
    return i16v_abs(value);
}

// summary_key_less(): smaller magnitude first, and on an exact magnitude tie
// the later position first.
I16Mask key_less(I16Vector left_abs,
                 I16Vector left_pos,
                 I16Vector right_abs,
                 I16Vector right_pos) {
    const I16Mask less = i16v_cmpgt(right_abs, left_abs);
    const I16Mask equal = i16v_cmpeq(left_abs, right_abs);
    const I16Mask later = i16v_cmpgt(left_pos, right_pos);
    return i16m_or(less, i16m_and(equal, later));
}

// `known` = the number of occupied prefix slots, which is the number of
// positions that are not the empty sentinel -1. Each compare yields -1 where
// occupied, so the count is the negated sum.
I16Vector prefix_length(I16Vector pos1, I16Vector pos2, I16Vector pos3) {
    const I16Vector none = i16v_set1(-1);
    const I16Vector has1 = i16v_from_mask(i16v_cmpgt(pos1, none));
    const I16Vector has2 = i16v_from_mask(i16v_cmpgt(pos2, none));
    const I16Vector has3 = i16v_from_mask(i16v_cmpgt(pos3, none));
    return i16v_sub(
        i16v_zero(),
        i16v_add(i16v_add(has1, has2), has3));
}

// ---------------------------------------------------------------------------
// The width-specialised integer vertical traits
// ---------------------------------------------------------------------------

// The visit of a column:
//
// 1. Forward over its CSC entries: form the message from the row summary
//    without this edge, apply guard 1, park the partial posterior by CSC
//    position, and add the message to the running posterior with
//    `fp_symmetric(fp_adds(...))`. The summaries are not written.
// 2. Publish the posterior.
// 3. Backward: publish `parked + suffix` under guard 2, which compares with the
//    parked value, and update the summary once for each changed edge.
//
// Both guards are the identity here, since equal integers have equal bits. They
// are written out as in the scalar reference. For the same reason there is no
// repair of signed zeros, so an edge has two cases where the float kernel has
// three.
struct VerticalSpanTraitsI16 {
    static constexpr int kWidth = kI16CrossShotWidth;
    using Scalar = std::int16_t;
    static constexpr HorizontalBackendKind kBackend = kI16CrossShotBackend;

    const VerticalBatchInputI16& input;
    const HorizontalBatchInputI16& graph;
    HorizontalBatchOutputI16& output;
    WorkerScratchI16& scratch;
    // V2 when true: rebuild the whole row after every changed edge.
    bool reference_summary;

    I16Vector poison_vector;
    I16Vector zero;
    I16Vector one;
    I16Vector offset;
    I16Vector normalization;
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
    uint32_t occupied_bits = 0;

    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule{};

    // run_span_stream() calls seed_posterior(fresh) and then
    // write_syndrome_bits(lane_shot, fresh) with the same mask, in that order,
    // at every refill boundary. The row parity is the one piece of seeded
    // state that depends on the incoming shot's syndrome, so it is written by
    // the second of those two calls; this carries the mask between them and is
    // asserted to agree.
    uint32_t pending_fresh_bits = 0;

    // -- lane-tail poison --------------------------------------------------

    void poison_tail(AlignedVector<std::int16_t>& values,
                     int item_count,
                     int lanes) const {
        for (int index = 0; index < item_count; ++index) {
            std::int16_t* const base = item(values, index);
            for (int lane = lanes; lane < kWidth; ++lane) {
                base[static_cast<std::size_t>(lane)] = kPoisonValue;
            }
        }
    }

    void poison_tail_lanes(int lanes) {
        poison_tail(scratch.c2b, graph.edge_count, lanes);
        poison_tail(scratch.posterior, graph.bit_count, lanes);
        poison_tail(scratch.row_min1, graph.check_count, lanes);
        poison_tail(scratch.row_min2, graph.check_count, lanes);
        poison_tail(scratch.row_min3, graph.check_count, lanes);
        poison_tail(scratch.row_min1_edge, graph.check_count, lanes);
        poison_tail(scratch.row_min2_edge, graph.check_count, lanes);
        poison_tail(scratch.row_min3_edge, graph.check_count, lanes);
        poison_tail(scratch.row_known, graph.check_count, lanes);
        poison_tail(scratch.row_parity, graph.check_count, lanes);
        poison_tail(scratch.column_parked, input.max_column_degree, lanes);
        poison_tail(scratch.column_message, input.max_column_degree, lanes);
    }

    // -- span/member seeding ----------------------------------------------

    void begin_span(const std::size_t* span_shots,
                    int span_size,
                    uint32_t bits) {
        occupied_bits = bits;
        occupied_mask = i16m_lane(bits);
        span_seed_syndrome_bits<kWidth>(graph, scratch, span_shots, span_size);
        if (bits != kAllLanes) {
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
    // This is the vertical generalisation of the horizontal `seed_posterior`:
    // O(E + N + C) rather than O(N), because a fresh lane must reset every b2c
    // edge and all eight summary fields as well as the
    // posterior. That cost is the vertical axis's.
    void seed_axis_state(I16Mask mask) {
        const int* const csr_ind = graph.csr_ind;
        const std::int16_t* const channel = graph.channel_llrs;
        for (int edge = 0; edge < graph.edge_count; ++edge) {
            const int bit = csr_ind[static_cast<std::size_t>(edge)];
            blend_store(item(scratch.c2b, edge),
                        i16v_set1(
                            channel[static_cast<std::size_t>(bit)]),
                        mask);
        }
        for (int bit = 0; bit < graph.bit_count; ++bit) {
            blend_store(item(scratch.posterior, bit),
                        i16v_set1(
                            channel[static_cast<std::size_t>(bit)]),
                        mask);
        }
        // Broadcast the shot-independent summary template. Every vertical shot
        // starts from the same messages, so the minima, their argmin positions
        // and the prefix length are shot- and lane-independent; only the
        // parity moves, and only by the syndrome bit.
        const std::int16_t* const t_min1 = scratch.template_min1.data();
        const std::int16_t* const t_min2 = scratch.template_min2.data();
        const std::int16_t* const t_min3 = scratch.template_min3.data();
        const std::int16_t* const t_pos1 = scratch.template_min1_edge.data();
        const std::int16_t* const t_pos2 = scratch.template_min2_edge.data();
        const std::int16_t* const t_pos3 = scratch.template_min3_edge.data();
        const std::int16_t* const t_known = scratch.template_known.data();
        for (int row = 0; row < graph.check_count; ++row) {
            const std::size_t index = static_cast<std::size_t>(row);
            blend_store(item(scratch.row_min1, row),
                        i16v_set1(t_min1[index]), mask);
            blend_store(item(scratch.row_min2, row),
                        i16v_set1(t_min2[index]), mask);
            blend_store(item(scratch.row_min3, row),
                        i16v_set1(t_min3[index]), mask);
            blend_store(item(scratch.row_min1_edge, row),
                        i16v_set1(t_pos1[index]), mask);
            blend_store(item(scratch.row_min2_edge, row),
                        i16v_set1(t_pos2[index]), mask);
            blend_store(item(scratch.row_min3_edge, row),
                        i16v_set1(t_pos3[index]), mask);
            blend_store(item(scratch.row_known, row),
                        i16v_set1(t_known[index]), mask);
        }
    }

    // parity = template_parity XOR the row's requested syndrome lane mask.
    void seed_row_parity(I16Mask mask) {
        const std::int16_t* const t_parity = scratch.template_parity.data();
        const uint32_t* const syndrome_bits =
            scratch.syndrome_lane_bits.data();
        for (int row = 0; row < graph.check_count; ++row) {
            const std::size_t index = static_cast<std::size_t>(row);
            const I16Mask seed = i16m_xor(
                i16m_from_vector(i16v_set1(t_parity[index])),
                i16m_lane(syndrome_bits[index]));
            blend_store(item(scratch.row_parity, row),
                        i16v_from_mask(seed), mask);
        }
    }

    void begin_span_member_schedule(int member_id) {
        member = member_id;
        // On this route every member is vertical, so the unit count is the bit
        // axis and there is no per-member axis question to ask.
        schedule = MemberSchedule{};
        schedule.unit_count = graph.bit_count;
        if (graph.bit_count != 0) {
            schedule.order =
                graph.member_orders +
                static_cast<std::size_t>(member_id) * graph.member_order_stride;
        }
    }

    void begin_member(int member_id, uint32_t /*bits*/) {
        begin_span_member_schedule(member_id);
        seed_axis_state(occupied_mask);
    }

    void restore_syndrome_bits() {
        span_restore_syndrome_bits(graph, scratch);
        // The span head binding is now in place, so the member pass's parity
        // seed is knowable. run_span_stream() calls this immediately after
        // begin_member(), which is why the two halves
        // of the seed are split this way.
        seed_row_parity(occupied_mask);
    }

    void write_syndrome_bits(const std::size_t* lane_shot,
                             uint32_t write_bits) {
        span_write_syndrome_bits(graph, scratch, lane_shot, write_bits);
        assert(pending_fresh_bits == write_bits &&
               "vertical refill seeds state and syndrome with one mask");
        pending_fresh_bits = 0;
        seed_row_parity(i16m_lane(write_bits));
    }

    void seed_posterior(uint32_t fresh_bits) {
        pending_fresh_bits = fresh_bits;
        seed_axis_state(i16m_lane(fresh_bits));
    }

    // -- exports -----------------------------------------------------------
    //
    // The exported row is still the message format; dequantisation belongs to
    // the member-posterior boundary in the caller.

    void secs_lane(int lane, std::size_t shot) {
        span_secs_lane<kWidth>(graph, output, scratch, lane, shot);
    }

    void export_lanes(const std::size_t* lane_shot,
                      uint32_t lane_bits,
                      int member_id) {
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
            const std::int16_t* const lanes = item(scratch.posterior, bit);
            for (int index = 0; index < lane_count; ++index) {
                output.posterior_llrs[
                    lane_base[static_cast<std::size_t>(index)] +
                    static_cast<std::size_t>(bit)] =
                    lanes[static_cast<std::size_t>(lane_list[index])];
            }
        }
    }

    void verify_retained_lanes(uint32_t bits) {
#ifndef NDEBUG
        if (bits == kAllLanes) {
            return;
        }
        const int lanes = std::popcount(bits);
        const auto intact = [&](const AlignedVector<std::int16_t>& values,
                                int items) {
            for (int index = 0; index < items; ++index) {
                const std::int16_t* const base = item(values, index);
                for (int lane = lanes; lane < kWidth; ++lane) {
                    assert(base[static_cast<std::size_t>(lane)] ==
                           kPoisonValue);
                }
            }
        };
        intact(scratch.c2b, graph.edge_count);
        intact(scratch.posterior, graph.bit_count);
        intact(scratch.row_min1, graph.check_count);
        intact(scratch.row_min2, graph.check_count);
        intact(scratch.row_min3, graph.check_count);
        intact(scratch.row_min1_edge, graph.check_count);
        intact(scratch.row_min2_edge, graph.check_count);
        intact(scratch.row_min3_edge, graph.check_count);
        intact(scratch.row_known, graph.check_count);
        intact(scratch.row_parity, graph.check_count);
        intact(scratch.column_parked, input.max_column_degree);
        intact(scratch.column_message, input.max_column_degree);
#else
        (void)bits;
#endif
    }

    // -- row summary maintenance ------------------------------------------

    // refresh_summary_i16(): minima, argmin positions and `known` only. The
    // sign parity is untouched: the incremental rule keeps it
    // exact in O(1) before it ever asks for a rescan.
    void refresh_minima_masked(int row, I16Mask mask) {
        if (i16m_bits(mask) == 0) {
            return;
        }
        const I16Vector none = i16v_set1(-1);
        I16Vector min1 = sentinel;
        I16Vector min2 = sentinel;
        I16Vector min3 = sentinel;
        I16Vector pos1 = none;
        I16Vector pos2 = none;
        I16Vector pos3 = none;
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const I16Vector abs_msg =
                summary_magnitude(load(item(scratch.c2b, edge)));
            const I16Vector position =
                i16v_set1(static_cast<short>(edge - start));
            // `abs <= minN` is `!(abs > minN)`; both operands are non-negative,
            // so the signed compare is the right one.
            const I16Mask ones = i16m_lane(kAllLanes);
            const I16Mask take1 = i16m_andnot(
                i16v_cmpgt(abs_msg, min1), ones);
            const I16Mask take2 = i16m_andnot(
                take1,
                i16m_andnot(i16v_cmpgt(abs_msg, min2), ones));
            const I16Mask take3 = i16m_andnot(
                i16m_or(take1, take2),
                i16m_andnot(i16v_cmpgt(abs_msg, min3), ones));
            const I16Mask shift_down = i16m_or(take1, take2);
            const I16Vector new_min3 = i16v_blend(
                i16v_blend(min3, abs_msg, take3), min2, shift_down);
            const I16Vector new_pos3 = i16v_blend(
                i16v_blend(pos3, position, take3), pos2, shift_down);
            const I16Vector new_min2 = i16v_blend(
                i16v_blend(min2, abs_msg, take2), min1, take1);
            const I16Vector new_pos2 = i16v_blend(
                i16v_blend(pos2, position, take2), pos1, take1);
            min1 = i16v_blend(min1, abs_msg, take1);
            pos1 = i16v_blend(pos1, position, take1);
            min2 = new_min2;
            pos2 = new_pos2;
            min3 = new_min3;
            pos3 = new_pos3;
        }
        blend_store(item(scratch.row_min1, row), min1, mask);
        blend_store(item(scratch.row_min2, row), min2, mask);
        blend_store(item(scratch.row_min3, row), min3, mask);
        blend_store(item(scratch.row_min1_edge, row), pos1, mask);
        blend_store(item(scratch.row_min2_edge, row), pos2, mask);
        blend_store(item(scratch.row_min3_edge, row), pos3, mask);
        blend_store(item(scratch.row_known, row),
                    prefix_length(pos1, pos2, pos3), mask);
    }

    // V2: build_summary_i16() over the row's current messages, syndrome bit
    // included. Exact by construction: a rebuild is the reference fold.
    void rebuild_row_masked(int row, I16Mask mask) {
        if (i16m_bits(mask) == 0) {
            return;
        }
        const I16Vector none = i16v_set1(-1);
        I16Vector min1 = sentinel;
        I16Vector min2 = sentinel;
        I16Vector min3 = sentinel;
        I16Vector pos1 = none;
        I16Vector pos2 = none;
        I16Vector pos3 = none;
        // The rebuild folds every edge sign itself, so the seed is the row's
        // syndrome bit alone. The template's own parity must not enter here:
        // it already contains the start messages' folded signs.
        I16Mask parity = i16m_lane(
            scratch.syndrome_lane_bits[static_cast<std::size_t>(row)]);
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const I16Vector message = load(item(scratch.c2b, edge));
            const I16Vector abs_msg = summary_magnitude(message);
            const I16Vector position =
                i16v_set1(static_cast<short>(edge - start));
            const I16Mask ones = i16m_lane(kAllLanes);
            const I16Mask take1 = i16m_andnot(
                i16v_cmpgt(abs_msg, min1), ones);
            const I16Mask take2 = i16m_andnot(
                take1,
                i16m_andnot(i16v_cmpgt(abs_msg, min2), ones));
            const I16Mask take3 = i16m_andnot(
                i16m_or(take1, take2),
                i16m_andnot(i16v_cmpgt(abs_msg, min3), ones));
            const I16Mask shift_down = i16m_or(take1, take2);
            const I16Vector new_min3 = i16v_blend(
                i16v_blend(min3, abs_msg, take3), min2, shift_down);
            const I16Vector new_pos3 = i16v_blend(
                i16v_blend(pos3, position, take3), pos2, shift_down);
            const I16Vector new_min2 = i16v_blend(
                i16v_blend(min2, abs_msg, take2), min1, take1);
            const I16Vector new_pos2 = i16v_blend(
                i16v_blend(pos2, position, take2), pos1, take1);
            min1 = i16v_blend(min1, abs_msg, take1);
            pos1 = i16v_blend(pos1, position, take1);
            min2 = new_min2;
            pos2 = new_pos2;
            min3 = new_min3;
            pos3 = new_pos3;
            parity = i16m_xor(parity, negative_sign(message));
        }
        blend_store(item(scratch.row_min1, row), min1, mask);
        blend_store(item(scratch.row_min2, row), min2, mask);
        blend_store(item(scratch.row_min3, row), min3, mask);
        blend_store(item(scratch.row_min1_edge, row), pos1, mask);
        blend_store(item(scratch.row_min2_edge, row), pos2, mask);
        blend_store(item(scratch.row_min3_edge, row), pos3, mask);
        blend_store(item(scratch.row_known, row),
                    prefix_length(pos1, pos2, pos3), mask);
        blend_store(item(scratch.row_parity, row),
                    i16v_from_mask(parity), mask);
    }

    // message_from_summary_i16() in lanes, in the oracle's exact operation
    // order: exclude-self magnitude, the degree-one substitution, the
    // quantised offset floored at zero, the Q0.15 normalisation, the sign,
    // then the optional clamp.
    I16Vector message_from_summary(int row,
                                 int position_in_row,
                                 int degree,
                                 I16Vector incoming) const {
        const I16Vector min1 = load(item(scratch.row_min1, row));
        const I16Vector min2 = load(item(scratch.row_min2, row));
        const I16Vector pos1 = load(item(scratch.row_min1_edge, row));
        const I16Mask parity =
            i16m_from_vector(load(item(scratch.row_parity, row)));
        const I16Mask is_min1 = i16v_cmpeq(
            pos1, i16v_set1(static_cast<short>(position_in_row)));
        I16Vector magnitude = i16v_blend(min1, min2, is_min1);
        if (degree <= 1) {
            magnitude = i16v_blend(magnitude, degree_one, is_min1);
        }
        if (has_offset) {
            magnitude = i16v_max(
                i16v_subs(magnitude, offset), zero);
        }
        if (has_normalization) {
            magnitude = i16v_mulhrs(magnitude, normalization);
        }
        // `magnitude` is in [0, mag_max], so the negation is exact and the
        // saturating subtract is a formality.
        const I16Mask negate =
            i16m_xor(parity, negative_sign(incoming));
        I16Vector message = i16v_blend(
            magnitude, i16v_subs(zero, magnitude), negate);
        if (has_clamp) {
            message = i16v_min(message, clamp_high);
            message = i16v_max(message, clamp_low);
        }
        return message;
    }

    // update_summary_i16(): guard 2 against the parked baseline, then the
    // maintenance rule. Two cases: see the traits above.
    void update_edge(int row,
                     int edge,
                     int position_in_row,
                     I16Vector new_value,
                     I16Vector guard_value,
                     I16Mask live_mask) {
        std::int16_t* const edge_ptr = item(scratch.c2b, edge);
        const I16Vector old_value = load(edge_ptr);
        // Guard 2, written out and inert: integer `==` is bit equality.
        const I16Mask guard_hit = i16v_cmpeq(new_value, guard_value);
        const I16Vector stored =
            i16v_blend(new_value, guard_value, guard_hit);
        const I16Mask equal = i16v_cmpeq(stored, old_value);
        const I16Mask changed =
            i16m_andnot(equal, live_mask);
        if (i16m_bits(changed) == 0) {
            return;
        }
        store(edge_ptr, i16v_blend(old_value, stored, changed));

        if (reference_summary) {
            rebuild_row_masked(row, changed);
            return;
        }

        // The sign parity is a pure XOR fold and is always O(1). XOR is the
        // identity where sign_flip is zero (frozen and invalid lanes
        // included), so this needs no mask and no branch.
        std::int16_t* const parity_ptr = item(scratch.row_parity, row);
        const I16Mask sign_flip = i16m_and(
            changed, i16m_xor(negative_sign(old_value),
                              negative_sign(stored)));
        // Toggle the parity bits in their stored vector representation. Do
        // not round-trip the whole vector through an AVX-512 mask: expanding
        // that mask canonicalises every negative untouched lane to -1 and
        // would therefore overwrite a partial tile's -32768 tail poison.
        // XOR is the identity outside `sign_flip`, preserving every retained
        // lane bit-for-bit on both the W16 and W32 objects.
        store(parity_ptr,
              i16v_xor(load(parity_ptr), i16v_from_mask(sign_flip)));

        const I16Vector abs_new = summary_magnitude(stored);
        const I16Vector position =
            i16v_set1(static_cast<short>(position_in_row));
        const I16Vector min1 = load(item(scratch.row_min1, row));
        const I16Vector min2 = load(item(scratch.row_min2, row));
        const I16Vector min3 = load(item(scratch.row_min3, row));
        const I16Vector pos1 = load(item(scratch.row_min1_edge, row));
        const I16Vector pos2 = load(item(scratch.row_min2_edge, row));
        const I16Vector pos3 = load(item(scratch.row_min3_edge, row));
        const I16Vector known = load(item(scratch.row_known, row));

        // known < 2 has no trusted min2 to serve: rescan, slots untouched.
        const I16Mask short_known =
            i16v_cmpgt(i16v_set1(2), known);
        const I16Mask active = i16m_andnot(short_known, changed);
        I16Mask rescan = i16m_and(short_known, changed);

        const I16Mask at_three =
            i16v_cmpeq(known, i16v_set1(3));
        const I16Vector bound_abs = i16v_blend(min2, min3, at_three);
        const I16Vector bound_pos = i16v_blend(pos2, pos3, at_three);
        const I16Mask fits =
            key_less(abs_new, position, bound_abs, bound_pos);

        const I16Mask is_slot0 = i16v_cmpeq(pos1, position);
        const I16Mask is_slot1 = i16v_cmpeq(pos2, position);
        const I16Mask is_slot2 = i16m_and(
            at_three, i16v_cmpeq(pos3, position));
        const I16Mask touches =
            i16m_or(i16m_or(is_slot0, is_slot1), is_slot2);

        if (i16m_bits(i16m_or(
                rescan,
                i16m_and(
                    active, i16m_or(touches, fits)))) == 0) {
            // Every changed lane is outside its trusted prefix and stays
            // outside: nothing observable moved, which is where the oracle
            // returns too.
            return;
        }

        // Evict the updated edge from the prefix, shifting the tail down.
        const I16Mask shift_low = i16m_or(is_slot0, is_slot1);
        const I16Vector none = i16v_set1(-1);
        I16Vector slot0 = i16v_blend(min1, min2, is_slot0);
        I16Vector slot0_pos = i16v_blend(pos1, pos2, is_slot0);
        I16Vector slot1 = i16v_blend(min2, min3, shift_low);
        I16Vector slot1_pos = i16v_blend(pos2, pos3, shift_low);
        I16Vector slot2 = i16v_blend(min3, sentinel, touches);
        I16Vector slot2_pos = i16v_blend(pos3, none, touches);
        // `touches` is 0 or -1 per lane, so the add is
        // "known - (touches ? 1 : 0)".
        const I16Vector known_after_evict =
            i16v_add(known, i16v_from_mask(touches));
        I16Vector length = known_after_evict;

        // Sorted insert into the sentinel-padded slots, dropping the largest.
        // Skipped outright when no active lane's new key enters its prefix.
        if (i16m_bits(i16m_and(fits, active)) != 0) {
            const I16Mask before0 =
                key_less(abs_new, position, slot0, slot0_pos);
            const I16Mask before1 =
                key_less(abs_new, position, slot1, slot1_pos);
            const I16Mask before01 = i16m_or(before0, before1);
            const I16Vector inserted0 =
                i16v_blend(slot0, abs_new, before0);
            const I16Vector inserted0_pos =
                i16v_blend(slot0_pos, position, before0);
            const I16Vector inserted1 = i16v_blend(
                i16v_blend(slot1, abs_new, before1), slot0, before0);
            const I16Vector inserted1_pos = i16v_blend(
                i16v_blend(slot1_pos, position, before1), slot0_pos,
                before0);
            const I16Vector inserted2 =
                i16v_blend(abs_new, slot1, before01);
            const I16Vector inserted2_pos =
                i16v_blend(position, slot1_pos, before01);
            const I16Vector inserted_length = i16v_min(
                i16v_add(length, i16v_set1(1)),
                i16v_set1(3));
            slot0 = i16v_blend(slot0, inserted0, fits);
            slot0_pos = i16v_blend(slot0_pos, inserted0_pos, fits);
            slot1 = i16v_blend(slot1, inserted1, fits);
            slot1_pos = i16v_blend(slot1_pos, inserted1_pos, fits);
            slot2 = i16v_blend(slot2, inserted2, fits);
            slot2_pos = i16v_blend(slot2_pos, inserted2_pos, fits);
            length = i16v_blend(length, inserted_length, fits);
        }

        // Not re-inserted, and the eviction left fewer than two trusted slots.
        const I16Mask too_short =
            i16v_cmpgt(i16v_set1(2), known_after_evict);
        rescan = i16m_or(
            rescan,
            i16m_and(active,
                     i16m_andnot(fits, too_short)));

        blend_store(item(scratch.row_min1, row), slot0, min1, active);
        blend_store(item(scratch.row_min2, row), slot1, min2, active);
        blend_store(item(scratch.row_min3, row), slot2, min3, active);
        blend_store(item(scratch.row_min1_edge, row), slot0_pos, pos1, active);
        blend_store(item(scratch.row_min2_edge, row), slot1_pos, pos2, active);
        blend_store(item(scratch.row_min3_edge, row), slot2_pos, pos3, active);
        blend_store(item(scratch.row_known, row), length, known, active);

        refresh_minima_masked(row, rescan);
    }

    // -- the round ---------------------------------------------------------
    //
    // `fresh_bits` and `C2bSource` are horizontal vocabulary and are unused
    // here by construction: a vertical member's state is fully seeded before
    // its first round and fully re-seeded for a refilled lane (see
    // seed_axis_state), so no round body ever has to substitute a synthetic
    // first-visit value.
    void run_round(uint32_t active_bits,
                   uint32_t /*fresh_bits*/,
                   C2bSource /*source*/) {
        const I16Mask live_mask = i16m_lane(active_bits);
        const I16Mask valid_mask = occupied_mask;
        const int* const csc_ptr = input.csc_ptr;
        const int* const csc_ind = input.csc_ind;
        const int* const csc_edge = input.csc_edge;
        const int* const csr_ptr = graph.csr_ptr;
        const std::int16_t* const channel = graph.channel_llrs;
        const I16Vector floor_v = magnitude_floor;
        const int* const order = schedule.order;
        const int unit_count = schedule.unit_count;

        for (int position = 0; position < unit_count; ++position) {
            const int column = order[static_cast<std::size_t>(position)];
            const int start = csc_ptr[static_cast<std::size_t>(column)];
            const int end = csc_ptr[static_cast<std::size_t>(column) + 1U];
            I16Vector running =
                i16v_set1(channel[static_cast<std::size_t>(column)]);
            // Forward: emit, park the partial under guard 1, accumulate. The
            // row summaries are not written, so a column that names one row
            // twice emits both messages from the same state, exactly what
            // the fused oracle iteration does.
            for (int index = start; index < end; ++index) {
                const int row = csc_ind[static_cast<std::size_t>(index)];
                const int edge = csc_edge[static_cast<std::size_t>(index)];
                const int row_start = csr_ptr[static_cast<std::size_t>(row)];
                const int degree =
                    csr_ptr[static_cast<std::size_t>(row + 1)] - row_start;
                const I16Vector incoming = load(item(scratch.c2b, edge));
                const I16Vector message = message_from_summary(
                    row, edge - row_start, degree, incoming);
                const int slot = index - start;
                // Guard 1, written out and inert.
                const I16Mask park_hit =
                    i16v_cmpeq(running, incoming);
                blend_store(item(scratch.column_message, slot), message,
                            valid_mask);
                blend_store(item(scratch.column_parked, slot),
                            i16v_blend(running, incoming, park_hit),
                            valid_mask);
                running = i16v_max(
                    i16v_adds(running, message), floor_v);
            }
            blend_store(item(scratch.posterior, column), running, live_mask);
            // Backward suffix scan: one summary update per changed edge,
            // guarded against the parked value.
            I16Vector suffix = zero;
            for (int index = end - 1; index >= start; --index) {
                const int row = csc_ind[static_cast<std::size_t>(index)];
                const int edge = csc_edge[static_cast<std::size_t>(index)];
                const int row_start = csr_ptr[static_cast<std::size_t>(row)];
                const int slot = index - start;
                const I16Vector parked = load(item(scratch.column_parked, slot));
                update_edge(row, edge, edge - row_start,
                            i16v_max(i16v_adds(parked, suffix),
                                             floor_v),
                            parked, live_mask);
                suffix = i16v_max(
                    i16v_adds(
                        suffix, load(item(scratch.column_message, slot))),
                    floor_v);
            }
        }
    }

    // The per-ISA half of the per-bit lane-bitmask convergence test, the same
    // one the horizontal int16 tile uses. AVX2 packs sixteen predicates;
    // AVX-512BW publishes its native 32-bit mask, including lane 31.
    void build_decision_bits() {
        const I16Vector one_v = one;
        SpanDecisionBits<kWidth>* const decision =
            span_decision_bits<kWidth>(scratch);
        // The fused round-minimum fold (WorkerScratch::fused_history): the
        // integer min, exact on codes, and the posterior itself in the lanes
        // this round seeded (fused_fresh).
        std::int16_t* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history != nullptr) {
            const I16Mask fresh = i16m_lane(scratch.fused_fresh);
            const int bit_count = graph.bit_count;
            for (int bit = 0; bit < bit_count; ++bit) {
                const I16Vector value = load(item(scratch.posterior, bit));
                std::int16_t* const held =
                    history + static_cast<std::size_t>(bit) * kWidth;
                store(held, i16v_blend(i16v_min(value, load(held)), value, fresh));
                decision[static_cast<std::size_t>(bit)] =
                    static_cast<SpanDecisionBits<kWidth>>(
                        i16m_bits(i16v_cmpgt(one_v, value)));
            }
            return;
        }
        for (int bit = 0; bit < graph.bit_count; ++bit) {
            const I16Mask predicate =
                i16v_cmpgt(one_v, load(item(scratch.posterior, bit)));
            decision[static_cast<std::size_t>(bit)] =
                static_cast<SpanDecisionBits<kWidth>>(
                    i16m_bits(predicate));
        }
    }

    uint32_t convergence_bits(uint32_t active_bits) {
        build_decision_bits();
        return span_convergence_fold(graph,
                                     span_decision_bits<kWidth>(scratch),
                                     scratch.syndrome_lane_bits.data(),
                                     active_bits);
    }
};

}  // namespace

#if defined(LDPC_ENSEMBLE_I16_AVX512_W32)
HorizontalBatchReport run_vertical_cross_shot_batch_avx512_i16(
#elif defined(LDPC_ENSEMBLE_I16_NEON_W8)
HorizontalBatchReport run_vertical_cross_shot_batch_neon_i16(
#else
HorizontalBatchReport run_vertical_cross_shot_batch_avx2_i16(
#endif
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    std::vector<WorkerScratchI16>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff) {
    const HorizontalBatchInputI16& graph = input.horizontal;
    const bool reference_summary =
        (graph.schedule_flags & kScheduleVerticalReferenceSummary) != 0U;
    // The driver (preflight, stable compaction, the zero-syndrome fast path,
    // the worker partition, the launch forms and the metric reduction) lives
    // once in run_horizontal_batch_cross_shot(). This TU supplies only the
    // width-specialised integer vertical traits factory.
    return run_horizontal_batch_cross_shot<VerticalSpanTraitsI16>(
        graph, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratchI16& scratch, bool /*default_transform*/) {
            return VerticalSpanTraitsI16{
                input,
                graph,
                output,
                scratch,
                reference_summary,
                i16v_set1(kPoisonValue),
                i16v_zero(),
                i16v_set1(1),
                i16v_set1(graph.min_sum_offset),
                i16v_set1(graph.fixed_point.normalization_q15),
                i16v_set1(-kMagMax),
                i16v_set1(static_cast<short>(-graph.min_sum_clamp)),
                i16v_set1(graph.min_sum_clamp),
                i16v_set1(
                    graph.fixed_point.degree_one_magnitude),
                i16v_set1(
                    message_minimum_sentinel<std::int16_t>()),
                graph.min_sum_offset > 0,
                graph.fixed_point.normalization_q15 != 0,
                graph.min_sum_clamp > 0,
            };
        },
        /*vertical_members=*/true,
        static_cast<size_t>(std::max(input.max_column_degree, 0)),
        [&](int thread_count, int width, bool exact_fit) {
            prepare_vertical_cross_shot_worker_scratch_i16(
                input, worker_scratch, thread_count, width, exact_fit);
        });
}

}  // namespace ldpc::ensemble_simd::detail
