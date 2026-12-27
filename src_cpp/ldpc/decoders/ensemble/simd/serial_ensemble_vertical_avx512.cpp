// serial_ensemble_vertical_avx512.cpp
//
// Vertical serial min-sum for ensembles over sixteen float32 or eight float64
// shots at once, AVX-512. It does the operations of
// serial_ensemble_vertical_avx2.cpp in the same order; a lane depends on its
// own shot alone, so the results are the same bytes
// (tests/cpp/serial_ensemble_kernels.cpp).
//
// Compile it with -mavx512f -mavx512dq -ffp-contract=off only.
// serial_ensemble_dispatch.cpp calls it after it has checked that the operating
// system saves the mask and ZMM registers.
//
// Every store into the lanes' state must be masked, so that an unused lane is
// never written and needs no special value, unlike in the AVX2 file.
//
// The symbols are explained in serial_ensemble_backend.hpp.

#include "serial_ensemble_span_stream.hpp"

#define LDPC_SERIAL_ENSEMBLE_VERTICAL_LANES_AVX512 1
#include "serial_ensemble_vertical_lanes.hpp"

#include "../../bp/shared/bp_numerics.hpp"
#include "../../bp/shared/bp_row_cache.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <memory>

namespace ldpc::ensemble_simd::detail {
namespace {

// The debug checksum folds bits, so it needs the lane's own bit
// image. A float is one uint32; a double is two, folded low half first so the
// order is stable and the witness stays sensitive to a changed sign bit or
// NaN payload in either half.
inline uint32_t scalar_lane_bits(float value) {
    return std::bit_cast<uint32_t>(value);
}
inline uint64_t scalar_lane_bits(double value) {
    return std::bit_cast<uint64_t>(value);
}


// The lane vocabulary of this object, per scalar: float32 at sixteen lanes,
// float64 at eight; `kWidth` is read from it, so every [item][lane] stride
// below follows the lane.
template <typename Scalar>
using V512 = VerticalAvx512Lanes<Scalar>;

// bp::negative_sign(v) == (v <= 0). The ordered quiet predicate, exactly as
// the width-8 object spells it.
template <typename Scalar, typename V = V512<Scalar>>
typename V::mask negative_sign_ps(typename V::v value) {
    return V::template cmp<_CMP_LE_OQ>(value, V::zero());
}

// bp::row_cache_abs(v) == (v < 0) ? -v : v. Not an andnot of the
// sign bit: -0.0 must stay -0.0, and it is observable in the posterior bytes.
template <typename Scalar, typename V = V512<Scalar>>
typename V::v row_cache_abs_ps(typename V::v value) {
    const typename V::mask negative =
        V::template cmp<_CMP_LT_OQ>(value, V::zero());
    return V::mask_xor(value, negative, value, V::set1(-Scalar{0}));
}

// bp::row_cache_key_less: smaller magnitude first, and on an exact magnitude
// tie the later edge (larger CSR id) first.
template <typename Scalar, typename V = V512<Scalar>>
typename V::mask row_cache_key_less_ps(typename V::v lhs_abs,
                                       typename V::vi lhs_edge,
                                       typename V::v rhs_abs,
                                       typename V::vi rhs_edge) {
    const typename V::mask less =
        V::template cmp<_CMP_LT_OQ>(lhs_abs, rhs_abs);
    const typename V::mask equal =
        V::template cmp<_CMP_EQ_OQ>(lhs_abs, rhs_abs);
    const typename V::mask later = V::icmpgt(lhs_edge, rhs_edge);
    return static_cast<typename V::mask>(less | (equal & later));
}

// `known` = number of occupied prefix slots, the same ladder count the
// width-8 object forms.
template <typename Scalar, typename V = V512<Scalar>>
typename V::vi prefix_length(typename V::vi edge1, typename V::vi edge2,
                             typename V::vi edge3) {
    const typename V::vi none = V::iset1(-1);
    typename V::vi length = V::imaskz_set1(
        V::icmpgt(edge1, none), 1);
    length = V::imask_add(
        length, V::icmpgt(edge2, none), length,
        V::iset1(1));
    length = V::imask_add(
        length, V::icmpgt(edge3, none), length,
        V::iset1(1));
    return length;
}

#ifndef NDEBUG
// The debug-build witness that inactive lanes retain their previous bit
// pattern, in the horizontal AVX-512 object's shape: one FNV-1a fold over the
// raw uint32 image of every inactive lane of every per-lane array this kernel
// writes. Signed-zero and NaN-payload changes are
// caught because the fold is over bits.
template <typename Scalar, int kWidth = V512<Scalar>::kWidth>
uint64_t vertical_frozen_lane_checksum(const WorkerScratch<Scalar>& scratch,
                                       int bit_count,
                                       int check_count,
                                       int edge_count,
                                       int max_column_degree,
                                       int lane_count) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    // The whole bit image, in both halves. The fold takes a uint32 at a time,
    // so a float goes in once and a double goes in twice: low half first, as
    // the note on scalar_lane_bits() describes. Handing the fold a uint64
    // directly would convert it, silently dropping the high half, and the high
    // half is where a double keeps its sign bit and exponent: the witness
    // would then have been blind to exactly the signed-zero and NaN-payload
    // changes it exists to catch.
    const auto fold_lane_bits = [&hash](auto bits) {
        if constexpr (sizeof(bits) == sizeof(uint64_t)) {
            hash = span_fold_fnv1a_u32(
                hash, static_cast<uint32_t>(bits & 0xffffffffULL));
            hash = span_fold_fnv1a_u32(
                hash, static_cast<uint32_t>(bits >> 32));
        } else {
            hash = span_fold_fnv1a_u32(hash, bits);
        }
    };
    const auto fold_floats = [&fold_lane_bits, lane_count](const Scalar* base,
                                                           int count) {
        for (int index = 0; index < count; ++index) {
            for (int lane = lane_count; lane < kWidth; ++lane) {
                fold_lane_bits(
                    scalar_lane_bits(
                        base[static_cast<size_t>(index) * kWidth +
                             static_cast<size_t>(lane)]));
            }
        }
    };
    const auto fold_ints = [&hash, lane_count](const int* base, int count) {
        for (int index = 0; index < count; ++index) {
            for (int lane = lane_count; lane < kWidth; ++lane) {
                hash = span_fold_fnv1a_u32(
                    hash, static_cast<uint32_t>(
                              base[static_cast<size_t>(index) * kWidth +
                                   static_cast<size_t>(lane)]));
            }
        }
    };
    fold_floats(scratch.posterior.data(), bit_count);
    fold_floats(scratch.c2b.data(), edge_count);
    fold_floats(scratch.row_min1.data(), check_count);
    fold_floats(scratch.row_min2.data(), check_count);
    fold_floats(scratch.row_min3.data(), check_count);
    fold_floats(scratch.column_parked.data(), max_column_degree);
    fold_floats(scratch.column_message.data(), max_column_degree);
    fold_ints(scratch.row_min1_edge.data(), check_count);
    fold_ints(scratch.row_min2_edge.data(), check_count);
    fold_ints(scratch.row_min3_edge.data(), check_count);
    fold_ints(scratch.row_known.data(), check_count);
    fold_ints(scratch.row_parity.data(), check_count);
    return hash;
}
#endif

// ---------------------------------------------------------------------------
// The vertical span kernel
// ---------------------------------------------------------------------------

// Unused lanes. The seed (seed_axis_state, seed_row_parity) stores under the
// occupied or the fresh mask; the two column temporaries and the posterior
// under the occupied and the live mask; update_edge under `zero_repair |
// changed`, both within the live mask, and the parity under the sign-flip set;
// the two ways of keeping the summary under their own `mask`. Debug builds take
// an FNV-1a checksum over the unused lanes of all twelve arrays at the start of
// a span and compare it after every member.
//
// Unused lanes hold finite values or the zeros of a new buffer, and every
// comparison is an ordered quiet one, so they raise no floating-point flag.
template <typename Scalar>
struct VerticalAvx512SpanKernel final : SpanMemberKernel {
    using V = V512<Scalar>;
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
    vmask occupied_mask = 0;
    int occupied = 0;
#ifndef NDEBUG
    uint64_t frozen_checksum = 0;
#endif

    // Set once per member pass.
    int member = 0;
    MemberSchedule schedule;

    // run_span_stream() calls seed_posterior(fresh) and then
    // write_syndrome_bits(lane_shot, fresh) with the same mask, in that order,
    // at every refill boundary. The vertical row parity is the one piece of
    // seeded state that depends on the incoming shot's syndrome, so it is
    // written by the second of those two calls; this carries the vmask between
    // them and is asserted to agree.
    uint32_t pending_fresh_bits = 0;

    VerticalAvx512SpanKernel(const AnyAxisBatchInput<Scalar>& any_axis_input,
                             HorizontalBatchOutput<Scalar>& batch_output,
                             WorkerScratch<Scalar>& worker_scratch,
                             bool use_reference_summary)
        : input(any_axis_input),
          graph(any_axis_input.horizontal),
          output(batch_output),
          scratch(worker_scratch),
          reference_summary(use_reference_summary) {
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

    // -- span/member seeding ----------------------------------------------

    void begin_span(const std::size_t* span_shots,
                    int span_size,
                    uint32_t bits) override {
        occupied_mask = static_cast<vmask>(bits);
        occupied = std::min(kWidth, span_size);
        span_seed_syndrome_bits<kWidth>(graph, scratch, span_shots, span_size);
#ifndef NDEBUG
        frozen_checksum =
            occupied == kWidth
                ? uint64_t{0}
                : vertical_frozen_lane_checksum<Scalar>(
                      scratch, graph.bit_count, graph.check_count,
                      graph.edge_count, input.max_column_degree, occupied);
#endif
    }

    // Every syndrome-independent piece of one member's start state, for the
    // named lanes. The row parity is the one field that is not here; it is
    // seeded beside the syndrome masks, which is the only place the incoming
    // shot's syndrome is known.
    void seed_axis_state(vmask mask) {
        // Every bit-to-check message starts at its bit's channel prior.
        const int* const csr_ind = graph.csr_ind;
        const Scalar* const channel = graph.channel_llrs;
        Scalar* const b2c = scratch.c2b.data();
        for (int edge = 0; edge < graph.edge_count; ++edge) {
            const int bit = csr_ind[static_cast<std::size_t>(edge)];
            V::mask_store(
                b2c + lane_offset(edge), mask,
                V::set1(channel[static_cast<std::size_t>(bit)]));
        }
        Scalar* const posterior = scratch.posterior.data();
        for (int bit = 0; bit < graph.bit_count; ++bit) {
            V::mask_store(
                posterior + lane_offset(bit), mask,
                V::set1(channel[static_cast<std::size_t>(bit)]));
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
            V::mask_store(scratch.row_min1.data() + base, mask,
                                 V::set1(t_min1[index]));
            V::mask_store(scratch.row_min2.data() + base, mask,
                                 V::set1(t_min2[index]));
            V::mask_store(scratch.row_min3.data() + base, mask,
                                 V::set1(t_min3[index]));
            V::imask_store(scratch.row_min1_edge.data() + base, mask,
                                    V::iset1(t_edge1[index]));
            V::imask_store(scratch.row_min2_edge.data() + base, mask,
                                    V::iset1(t_edge2[index]));
            V::imask_store(scratch.row_min3_edge.data() + base, mask,
                                    V::iset1(t_edge3[index]));
            V::imask_store(scratch.row_known.data() + base, mask,
                                    V::iset1(t_known[index]));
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
                V::imaskz_set1(
                    static_cast<vmask>(syndrome_bits[index]), -1));
            V::imask_store(scratch.row_parity.data() +
                                        lane_offset(row),
                                    mask, seed);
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
        seed_row_parity(static_cast<vmask>(write_bits));
    }

    void seed_posterior(uint32_t fresh_bits) override {
        pending_fresh_bits = fresh_bits;
        seed_axis_state(static_cast<vmask>(fresh_bits));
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
            alignas(64) Scalar lanes[static_cast<std::size_t>(kWidth)];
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
        const int lane_count = std::popcount(bits);
        if (lane_count != kWidth) {
            assert(vertical_frozen_lane_checksum<Scalar>(
                       scratch, graph.bit_count, graph.check_count,
                       graph.edge_count, input.max_column_degree,
                       lane_count) == frozen_checksum);
        }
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
        if (mask == 0) {
            return;
        }
        const uint32_t bits = static_cast<uint32_t>(mask);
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
            const vmask take1 =
                V::template cmp<_CMP_LE_OQ>(abs_msg, min1);
            const vmask take2 = static_cast<vmask>(
                ~take1 & V::template cmp<_CMP_LE_OQ>(abs_msg, min2));
            const vmask take3 = static_cast<vmask>(
                ~(take1 | take2) &
                V::template cmp<_CMP_LE_OQ>(abs_msg, min3));
            const vmask shift_down = static_cast<vmask>(take1 | take2);
            const v new_min3 = V::blend(
                shift_down, V::blend(take3, min3, abs_msg), min2);
            const vi new_min3_edge = V::iblend(
                shift_down, V::iblend(take3, min3_edge, edge_id),
                min2_edge);
            const v new_min2 = V::blend(
                take1, V::blend(take2, min2, abs_msg), min1);
            const vi new_min2_edge = V::iblend(
                take1, V::iblend(take2, min2_edge, edge_id),
                min1_edge);
            min1 = V::blend(take1, min1, abs_msg);
            min1_edge = V::iblend(take1, min1_edge, edge_id);
            min2 = new_min2;
            min2_edge = new_min2_edge;
            min3 = new_min3;
            min3_edge = new_min3_edge;
        }
        const std::size_t base = lane_offset(row);
        V::mask_store(scratch.row_min1.data() + base, mask, min1);
        V::mask_store(scratch.row_min2.data() + base, mask, min2);
        V::mask_store(scratch.row_min3.data() + base, mask, min3);
        V::imask_store(scratch.row_min1_edge.data() + base, mask,
                                min1_edge);
        V::imask_store(scratch.row_min2_edge.data() + base, mask,
                                min2_edge);
        V::imask_store(scratch.row_min3_edge.data() + base, mask,
                                min3_edge);
        V::imask_store(
            scratch.row_known.data() + base, mask,
            prefix_length<Scalar>(min1_edge, min2_edge, min3_edge));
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
        if (mask == 0) {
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
        vmask parity = static_cast<vmask>(
            scratch.syndrome_lane_bits[static_cast<std::size_t>(row)]);
        const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
        const int end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
        for (int edge = start; edge < end; ++edge) {
            const v msg =
                V::load(scratch.c2b.data() + lane_offset(edge));
            const v abs_msg = row_cache_abs_ps<Scalar>(msg);
            const vi edge_id = V::iset1(edge);
            const vmask take1 =
                V::template cmp<_CMP_LE_OQ>(abs_msg, min1);
            const vmask take2 = static_cast<vmask>(
                ~take1 & V::template cmp<_CMP_LE_OQ>(abs_msg, min2));
            const vmask take3 = static_cast<vmask>(
                ~(take1 | take2) &
                V::template cmp<_CMP_LE_OQ>(abs_msg, min3));
            const vmask shift_down = static_cast<vmask>(take1 | take2);
            const v new_min3 = V::blend(
                shift_down, V::blend(take3, min3, abs_msg), min2);
            const vi new_min3_edge = V::iblend(
                shift_down, V::iblend(take3, min3_edge, edge_id),
                min2_edge);
            const v new_min2 = V::blend(
                take1, V::blend(take2, min2, abs_msg), min1);
            const vi new_min2_edge = V::iblend(
                take1, V::iblend(take2, min2_edge, edge_id),
                min1_edge);
            min1 = V::blend(take1, min1, abs_msg);
            min1_edge = V::iblend(take1, min1_edge, edge_id);
            min2 = new_min2;
            min2_edge = new_min2_edge;
            min3 = new_min3;
            min3_edge = new_min3_edge;
            parity = static_cast<vmask>(parity ^ negative_sign_ps<Scalar>(msg));
        }
        const std::size_t base = lane_offset(row);
        V::mask_store(scratch.row_min1.data() + base, mask, min1);
        V::mask_store(scratch.row_min2.data() + base, mask, min2);
        V::mask_store(scratch.row_min3.data() + base, mask, min3);
        V::imask_store(scratch.row_min1_edge.data() + base, mask,
                                min1_edge);
        V::imask_store(scratch.row_min2_edge.data() + base, mask,
                                min2_edge);
        V::imask_store(scratch.row_min3_edge.data() + base, mask,
                                min3_edge);
        V::imask_store(
            scratch.row_known.data() + base, mask,
            prefix_length<Scalar>(min1_edge, min2_edge, min3_edge));
        V::imask_store(scratch.row_parity.data() + base, mask,
                                V::imaskz_set1(parity, -1));
    }

    // bp::message_from_summary() in lanes, in the scalar's exact operation
    // order: exclude-self magnitude, the degree-one substitution, the message
    // bound, offset floored at zero, normalisation, the sign, then the
    // configured clamp.
    v message_from_summary(int row,
                                int edge,
                                v incoming,
                                vmask live_mask) const {
        const std::size_t base = lane_offset(row);
        const v min1 = V::load(scratch.row_min1.data() + base);
        const v min2 = V::load(scratch.row_min2.data() + base);
        const vi min1_edge =
            V::iload(scratch.row_min1_edge.data() + base);
        const vi parity =
            V::iload(scratch.row_parity.data() + base);
        const vmask is_min1 =
            V::icmpeq(min1_edge, V::iset1(edge));
        v magnitude = V::blend(is_min1, min1, min2);
        const int degree = graph.csr_ptr[static_cast<std::size_t>(row + 1)] -
                           graph.csr_ptr[static_cast<std::size_t>(row)];
        if (degree <= 1) {
            magnitude = V::blend(is_min1, magnitude, degree_one);
        }
        // Retired lanes are no longer semantically evaluated. In particular,
        // a degree-one retired lane can carry the FLT_MAX sentinel; allowing
        // the unmasked transform/add chain below to consume it can raise
        // FE_OVERFLOW even though every live lane is finite. Zero those lanes
        // before arithmetic. Stores remain independently masked, so this is
        // output-neutral and keeps the fenv contract exact in AVX-512-only
        // builds where every call reaches this object.
        magnitude = V::maskz_mov(live_mask, magnitude);
        // bp::clip_minimum, through an ordered compare.
        magnitude = V::blend(
            V::template cmp<_CMP_GT_OQ>(magnitude, message_bound), magnitude,
            message_bound);
        if (offset_active) {
            magnitude = V::sub(magnitude, offset);
            magnitude = V::blend(
                V::template cmp<_CMP_LT_OQ>(magnitude, zero), magnitude,
                zero);
        }
        // The scalar multiplies unconditionally, including by 1.0F, so this
        // does too: there is no default-transform bypass on this axis.
        magnitude = V::mul(magnitude, normalization);
        // `sign_parity != negative_sign(incoming)` is a unary negation, i.e. a
        // sign-bit flip. `0.0F - magnitude` would turn -0 into +0.
        const vmask negate = static_cast<vmask>(
            V::imovepi_mask(parity) ^ negative_sign_ps<Scalar>(incoming));
        v message =
            V::mask_xor(magnitude, negate, magnitude, sign_bit);
        if (clamp_active) {
            message = V::blend(
                V::template cmp<_CMP_LT_OQ>(message, clamp_low), message,
                clamp_low);
            message = V::blend(
                V::template cmp<_CMP_GT_OQ>(message, clamp_high), message,
                clamp_high);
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
        const v stored =
            V::blend(guard_hit, new_value, guard_value);
        const vmask equal =
            V::template cmp<_CMP_EQ_OQ>(stored, old_value);
        const vmask sign_differs = V::sign_mask(V::xor_(stored, old_value));
        // Numerically equal with a different bit pattern: only +/-0.0 can do
        // that. The reference kernel moves those bits and refolds the
        // magnitudes, and the sign parity is provably unchanged (both zeros
        // are `<= 0`), so this writes and rescans the minima only.
        const vmask zero_repair =
            static_cast<vmask>(equal & sign_differs & live_mask);
        const vmask changed = static_cast<vmask>(~equal & live_mask);
        const vmask write = static_cast<vmask>(zero_repair | changed);
        if (write == 0) {
            return;
        }
        V::mask_store(edge_ptr, write, stored);

        if (reference_summary) {
            rebuild_row_masked(row, write);
            return;
        }

        const std::size_t base = lane_offset(row);
        // The sign parity is a pure XOR fold and is always O(1). Only the
        // lanes whose stored sign actually moved flip, so this is one masked
        // store of the complemented parity word.
        const vmask sign_flip = static_cast<vmask>(
            changed & (negative_sign_ps<Scalar>(old_value) ^ negative_sign_ps<Scalar>(stored)));
        int* const parity_ptr = scratch.row_parity.data() + base;
        // Unconditional, exactly as the width-8 object's XOR-with-zero is: a
        // masked store with an empty vmask writes nothing, and costs less than
        // the branch that would skip it.
        V::imask_store(
            parity_ptr, sign_flip,
            V::ixor(V::iload(parity_ptr),
                             V::iset1(-1)));
        if (changed == 0) {
            refresh_minima_masked(row, zero_repair);
            return;
        }

        const vi edge_id = V::iset1(edge);
        const v abs_new = row_cache_abs_ps<Scalar>(stored);
        const v min1 = V::load(scratch.row_min1.data() + base);
        const v min2 = V::load(scratch.row_min2.data() + base);
        const v min3 = V::load(scratch.row_min3.data() + base);
        const vi min1_edge =
            V::iload(scratch.row_min1_edge.data() + base);
        const vi min2_edge =
            V::iload(scratch.row_min2_edge.data() + base);
        const vi min3_edge =
            V::iload(scratch.row_min3_edge.data() + base);
        const vi known = V::iload(scratch.row_known.data() +
                                                base);

        // known < 2 has no trusted min2 to serve: rescan, slots untouched.
        const vmask short_known =
            V::icmpgt(V::iset1(2), known);
        const vmask active = static_cast<vmask>(~short_known & changed);
        vmask rescan =
            static_cast<vmask>(zero_repair | (short_known & changed));

        const vmask at_three =
            V::icmpeq(known, V::iset1(3));
        const v bound_abs = V::blend(at_three, min2, min3);
        const vi bound_edge =
            V::iblend(at_three, min2_edge, min3_edge);
        const vmask fits =
            row_cache_key_less_ps<Scalar>(abs_new, edge_id, bound_abs, bound_edge);

        const vmask is_slot0 = V::icmpeq(min1_edge, edge_id);
        const vmask is_slot1 = V::icmpeq(min2_edge, edge_id);
        const vmask is_slot2 = static_cast<vmask>(
            at_three & V::icmpeq(min3_edge, edge_id));
        const vmask touches =
            static_cast<vmask>(is_slot0 | is_slot1 | is_slot2);

        if ((rescan | (active & (touches | fits))) == 0) {
            // Every changed lane is outside its trusted prefix and stays
            // outside: nothing observable moved, which is where the scalar
            // returns too.
            return;
        }

        // Evict the updated edge from the prefix, shifting the tail down.
        const vmask shift_low = static_cast<vmask>(is_slot0 | is_slot1);
        const v empty = V::set1(std::numeric_limits<Scalar>::max());
        const vi none = V::iset1(-1);
        v slot0 = V::blend(is_slot0, min1, min2);
        vi slot0_edge =
            V::iblend(is_slot0, min1_edge, min2_edge);
        v slot1 = V::blend(shift_low, min2, min3);
        vi slot1_edge =
            V::iblend(shift_low, min2_edge, min3_edge);
        v slot2 = V::blend(touches, min3, empty);
        vi slot2_edge = V::iblend(touches, min3_edge, none);
        // "known - (touches ? 1 : 0)", spelled as a masked subtract.
        const vi known_after_evict = V::imask_sub(
            known, touches, known, V::iset1(1));
        vi length = known_after_evict;

        // Sorted insert into the sentinel-padded slots, dropping the largest.
        // Skipped outright when no active lane's new key enters its prefix.
        if ((fits & active) != 0) {
            const vmask before0 =
                row_cache_key_less_ps<Scalar>(abs_new, edge_id, slot0, slot0_edge);
            const vmask before1 =
                row_cache_key_less_ps<Scalar>(abs_new, edge_id, slot1, slot1_edge);
            const vmask before01 =
                static_cast<vmask>(before0 | before1);
            const v inserted0 =
                V::blend(before0, slot0, abs_new);
            const vi inserted0_edge =
                V::iblend(before0, slot0_edge, edge_id);
            const v inserted1 = V::blend(
                before0, V::blend(before1, slot1, abs_new), slot0);
            const vi inserted1_edge = V::iblend(
                before0,
                V::iblend(before1, slot1_edge, edge_id),
                slot0_edge);
            const v inserted2 =
                V::blend(before01, abs_new, slot1);
            const vi inserted2_edge =
                V::iblend(before01, edge_id, slot1_edge);
            const vi inserted_length = V::imin(
                V::iadd(length, V::iset1(1)),
                V::iset1(3));
            slot0 = V::blend(fits, slot0, inserted0);
            slot0_edge =
                V::iblend(fits, slot0_edge, inserted0_edge);
            slot1 = V::blend(fits, slot1, inserted1);
            slot1_edge =
                V::iblend(fits, slot1_edge, inserted1_edge);
            slot2 = V::blend(fits, slot2, inserted2);
            slot2_edge =
                V::iblend(fits, slot2_edge, inserted2_edge);
            length = V::iblend(fits, length, inserted_length);
        }

        // Not re-inserted, and the eviction left fewer than two trusted slots.
        const vmask too_short =
            V::icmpgt(V::iset1(2), known_after_evict);
        rescan = static_cast<vmask>(rescan | (active & ~fits & too_short));

        V::mask_store(scratch.row_min1.data() + base, active, slot0);
        V::mask_store(scratch.row_min2.data() + base, active, slot1);
        V::mask_store(scratch.row_min3.data() + base, active, slot2);
        V::imask_store(scratch.row_min1_edge.data() + base, active,
                                slot0_edge);
        V::imask_store(scratch.row_min2_edge.data() + base, active,
                                slot1_edge);
        V::imask_store(scratch.row_min3_edge.data() + base, active,
                                slot2_edge);
        V::imask_store(scratch.row_known.data() + base, active,
                                length);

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
                   C2bSource /*source*/) override {
        run_round_impl(active_bits);
    }

    // The round body.
    void run_round_impl(uint32_t active_bits) {
        const vmask live_mask = static_cast<vmask>(active_bits);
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
            v posterior = V::set1(channel[static_cast<std::size_t>(column)]);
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
                    message_from_summary(row, edge, incoming, live_mask);
                const vmask park_hit =
                    V::template cmp<_CMP_EQ_OQ>(posterior, incoming);
                const std::size_t slot = lane_offset(index - start);
                V::mask_store(message_base + slot, valid_mask, message);
                V::mask_store(
                    parked_base + slot, valid_mask,
                    V::blend(park_hit, posterior, incoming));
                posterior = V::add(posterior, message);
            }
            V::mask_store(posterior_base + lane_offset(column),
                                 live_mask, posterior);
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
    // to the horizontal object's: the same `_CMP_LE_OQ` compare, so every
    // lane's hard decision is the strict `posterior <= 0` rule.
    void build_decision_bits() {
        const Scalar* const posterior_base = scratch.posterior.data();
        uint16_t* const decision = scratch.decision_bits.data();
        uint32_t nonfinite = 0;
        // The fused round-minimum fold (WorkerScratch::fused_history): a
        // masked blend, `posterior < held ? posterior : held`, and the
        // posterior itself in the lanes this round seeded (fused_fresh).
        Scalar* const history = scratch.fused_history;
        scratch.fused_history = nullptr;
        if (history == nullptr) {
            for (int bit = 0; bit < graph.bit_count; ++bit) {
                const auto value = V::load(posterior_base + lane_offset(bit));
                nonfinite |= span_nonfinite_lanes(value);
                decision[static_cast<std::size_t>(bit)] = static_cast<uint16_t>(
                    V::template cmp<_CMP_LE_OQ>(value, zero));
            }
            scratch.lane_nonfinite = nonfinite;
            scratch.lane_nonfinite_valid = true;
            return;
        }
        const vmask fresh = static_cast<vmask>(scratch.fused_fresh);
        // The count in a local: the vector store below may alias, so a
        // member read would be reloaded on every bit.
        const int bit_count = graph.bit_count;
        for (int bit = 0; bit < bit_count; ++bit) {
            const auto value = V::load(posterior_base + lane_offset(bit));
            nonfinite |= span_nonfinite_lanes(value);
            Scalar* const held = history + lane_offset(bit);
            const auto kept = V::load(held);
            V::store(held, V::blend(static_cast<vmask>(V::template cmp<_CMP_LT_OQ>(value, kept) | fresh),
                                    kept, value));
            decision[static_cast<std::size_t>(bit)] = static_cast<uint16_t>(
                V::template cmp<_CMP_LE_OQ>(value, zero));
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

std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx512_f32(
    const AnyAxisBatchInputF32& input,
    HorizontalBatchOutputF32& output,
    WorkerScratchF32& scratch,
    bool reference_summary) {
    return std::make_unique<VerticalAvx512SpanKernel<float>>(
        input, output, scratch, reference_summary);
}

// The float64 twin. Same body at eight lanes, and no separate
// source: the only difference is the lane vocabulary.
std::unique_ptr<SpanMemberKernel> make_vertical_span_kernel_avx512_f64(
    const AnyAxisBatchInputF64& input,
    HorizontalBatchOutputF64& output,
    WorkerScratchF64& scratch,
    bool reference_summary) {
    return std::make_unique<VerticalAvx512SpanKernel<double>>(
        input, output, scratch, reference_summary);
}

}  // namespace ldpc::ensemble_simd::detail
