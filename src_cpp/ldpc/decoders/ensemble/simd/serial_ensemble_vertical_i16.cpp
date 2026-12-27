// serial_ensemble_vertical_i16.cpp
//
// The vertical int16 members of an ensemble at the baseline instruction set:
// the input checks, the scalar reference, the scratch, and the drivers for one
// shot.
//
// - One shot: run_vertical_batch_i16 runs the members one after another with a
//   shrinking cutoff, and run_vertical_batch_parallel_i16 runs them on a team.
//   Each member uses BP's int16 wave kernel (several columns of a commuting
//   wave at once, entered after its own CPU check) where the shape allows, and
//   the scalar iteration elsewhere, always at int16.
// - Many shots: at the bottom are the check, the sizes and the scalar reference
//   of the kernels in serial_ensemble_vertical_crossshot_*i16.cpp.
//
// ScalarVerticalMemberI16 is the reference for both. It walks one column at a
// time, keeps its row summaries by global edge id and follows bp_row_cache.hpp
// with the operations of bp_fixed_point.hpp. It shares no code and no layout
// with the wave kernel. Keep it so:
// tests/cpp/serial_ensemble_kernels.cpp compares the two, and a
// shared representation would only agree with itself. Do not write the scalar
// arithmetic a second time either, since the two could drift apart.
//
// The symbols are explained in serial_ensemble_backend.hpp. A wave is one level
// of a member's order, a tile the columns of it that one register takes, and
// `parked` the partial posterior of the forward scan, by CSC position.

#include "serial_ensemble_backend_internal.hpp"

#include "../../bp/cpu/simd/vertical_wave.hpp"
#include "../../bp/cpu/simd/vertical_wave_i16.hpp"
#include "../../../core/pcm.hpp"
#include "../../../runtime/memory/retained_bytes.hpp"
#include "../../bp/shared/bp_fixed_point.hpp"
#include "../serial_ensemble_team.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::ensemble_simd {

namespace {

using detail::admit_convergence_round;
using detail::syndrome_satisfied;

constexpr std::int32_t kMagMax =
    static_cast<std::int32_t>(kFixedPointMagnitudeMax);

// ---------------------------------------------------------------------------
// The scalar oracle's row summary
// ---------------------------------------------------------------------------
//
// bp::RowSummary<T> in the message format, with the magnitudes widened to
// int32 lanes for the comparisons and the argmin ids kept as global CSR edge
// ids: the encoding `scalar_vertical_member_pass` (the f32 oracle) uses; the
// wave kernel uses row-local ids. The two orders agree
// because a global id is a row-local id plus a per-row constant and the shift
// is monotone, so "the later edge wins an exact tie" is the same relation on
// both; proving that agreement is the parity suite's job.
//
// The empty sentinel is (mag_max, -1). It loses every comparison it must lose:
// `key_less(m, e, mag_max, -1)` is `m < mag_max || (m == mag_max && e > -1)`,
// true for every real edge, exactly as (FLT_MAX, -1) is at f32. `known` is
// what keeps an unfilled slot from ever being read as a minimum.
struct VerticalSummaryI16 {
    std::int32_t min1_abs = kMagMax;
    std::int32_t min2_abs = kMagMax;
    std::int32_t min3_abs = kMagMax;
    int min1_edge = -1;
    int min2_edge = -1;
    int min3_edge = -1;
    bool sign_parity = false;
    int degree = 0;
    int known = 0;
};

inline std::int32_t summary_magnitude(std::int16_t value) noexcept {
    return value < 0 ? -static_cast<std::int32_t>(value)
                     : static_cast<std::int32_t>(value);
}

// bp::row_cache_key_less: smaller magnitude first, later edge on an exact tie.
inline bool summary_key_less(std::int32_t left_abs,
                             int left_edge,
                             std::int32_t right_abs,
                             int right_edge) noexcept {
    return left_abs < right_abs ||
           (left_abs == right_abs && left_edge > right_edge);
}

// bp::build_row_summary_min3 in the message format.
inline VerticalSummaryI16 build_summary_i16(const std::int16_t* messages,
                                            int start,
                                            int degree,
                                            bool syndrome_bit) noexcept {
    VerticalSummaryI16 summary;
    summary.sign_parity = syndrome_bit;
    summary.degree = degree;
    for (int local = 0; local < degree; ++local) {
        const std::int16_t value =
            messages[static_cast<std::size_t>(start + local)];
        const std::int32_t magnitude = summary_magnitude(value);
        const int edge = start + local;
        if (magnitude <= summary.min1_abs) {
            summary.min3_abs = summary.min2_abs;
            summary.min3_edge = summary.min2_edge;
            summary.min2_abs = summary.min1_abs;
            summary.min2_edge = summary.min1_edge;
            summary.min1_abs = magnitude;
            summary.min1_edge = edge;
        } else if (magnitude <= summary.min2_abs) {
            summary.min3_abs = summary.min2_abs;
            summary.min3_edge = summary.min2_edge;
            summary.min2_abs = magnitude;
            summary.min2_edge = edge;
        } else if (magnitude <= summary.min3_abs) {
            summary.min3_abs = magnitude;
            summary.min3_edge = edge;
        }
        // bp::negative_sign at int16: the strict `v <= 0` rule.
        summary.sign_parity ^= (value <= 0);
    }
    summary.known =
        (summary.min1_edge < 0)
            ? 0
            : ((summary.min2_edge < 0) ? 1
                                       : ((summary.min3_edge < 0) ? 2 : 3));
    return summary;
}

// bp::refresh_row_summary_minima_min3: minima and `known` only; the parity is
// left alone because the incremental rule keeps it exact in O(1) before it
// ever asks for a rescan.
inline void refresh_summary_i16(VerticalSummaryI16& summary,
                                const std::int16_t* messages,
                                int start,
                                int degree) noexcept {
    const bool parity = summary.sign_parity;
    const int kept_degree = summary.degree;
    summary = build_summary_i16(messages, start, degree, /*syndrome=*/false);
    summary.sign_parity = parity;
    summary.degree = kept_degree;
}

// As bp::update_row_summary_min3: returns true when the
// summary could not be repaired in O(1) and the caller must rescan the row.
// The caller has already stored `new_value`.
inline bool update_summary_i16(VerticalSummaryI16& summary,
                               int edge,
                               std::int16_t old_value,
                               std::int16_t new_value) noexcept {
    if (new_value == old_value) {
        return false;
    }
    if ((old_value <= 0) != (new_value <= 0)) {
        summary.sign_parity = !summary.sign_parity;
    }
    const int known = summary.known;
    if (known < 2) {
        return true;
    }
    const std::int32_t abs_new = summary_magnitude(new_value);
    const bool at_three = (known == 3);
    const bool fits =
        at_three ? summary_key_less(abs_new, edge, summary.min3_abs,
                                    summary.min3_edge)
                 : summary_key_less(abs_new, edge, summary.min2_abs,
                                    summary.min2_edge);

    std::int32_t slot0_abs = summary.min1_abs;
    std::int32_t slot1_abs = summary.min2_abs;
    std::int32_t slot2_abs = summary.min3_abs;
    int slot0_edge = summary.min1_edge;
    int slot1_edge = summary.min2_edge;
    int slot2_edge = summary.min3_edge;
    int length = known;
    if (edge == slot0_edge) {
        slot0_abs = slot1_abs;
        slot0_edge = slot1_edge;
        slot1_abs = slot2_abs;
        slot1_edge = slot2_edge;
        slot2_abs = kMagMax;
        slot2_edge = -1;
        --length;
    } else if (edge == slot1_edge) {
        slot1_abs = slot2_abs;
        slot1_edge = slot2_edge;
        slot2_abs = kMagMax;
        slot2_edge = -1;
        --length;
    } else if (at_three && edge == slot2_edge) {
        slot2_abs = kMagMax;
        slot2_edge = -1;
        --length;
    } else if (!fits) {
        return false;
    }

    if (fits) {
        if (summary_key_less(abs_new, edge, slot0_abs, slot0_edge)) {
            slot2_abs = slot1_abs;
            slot2_edge = slot1_edge;
            slot1_abs = slot0_abs;
            slot1_edge = slot0_edge;
            slot0_abs = abs_new;
            slot0_edge = edge;
        } else if (summary_key_less(abs_new, edge, slot1_abs, slot1_edge)) {
            slot2_abs = slot1_abs;
            slot2_edge = slot1_edge;
            slot1_abs = abs_new;
            slot1_edge = edge;
        } else {
            slot2_abs = abs_new;
            slot2_edge = edge;
        }
        length = (length < 3) ? (length + 1) : 3;
    } else if (length < 2) {
        return true;
    }

    summary.min1_abs = slot0_abs;
    summary.min2_abs = slot1_abs;
    summary.min3_abs = slot2_abs;
    summary.min1_edge = slot0_edge;
    summary.min2_edge = slot1_edge;
    summary.min3_edge = slot2_edge;
    summary.known = length;
    return false;
}

// bp::message_from_summary in the message format: exclude-self magnitude, the
// quantised offset/normalisation transform, the row parity with this edge's
// own contribution removed, and the optional clamp, in that order, which is
// the order the wave kernel issues.
inline std::int16_t message_from_summary_i16(
    const VerticalSummaryI16& summary,
    int target_edge,
    std::int16_t incoming,
    std::int16_t offset,
    std::int16_t clamp,
    const FixedPointPlan& plan) noexcept {
    std::int32_t magnitude = (target_edge == summary.min1_edge)
                                 ? summary.min2_abs
                                 : summary.min1_abs;
    if (summary.degree <= 1 && target_edge == summary.min1_edge) {
        // The degree-one rule is the canonical finite 100-LLR BP bound in
        // this run's Q format. It is distinct from `min2`'s
        // empty-slot sentinel (the storage ceiling).
        magnitude = plan.degree_one_magnitude;
    }
    std::int16_t value = message_offset_and_normalization<std::int16_t>(
        static_cast<std::int16_t>(magnitude), offset, std::int16_t{1}, plan);
    if (summary.sign_parity != (incoming <= 0)) {
        // `value` is in [0, mag_max], so the negation is exact.
        value = static_cast<std::int16_t>(-value);
    }
    if (clamp > 0) {
        value = message_clamp<std::int16_t>(value, clamp);
    }
    return value;
}

// ---------------------------------------------------------------------------
// The scalar oracle: one vertical member over one shot
// ---------------------------------------------------------------------------
//
// The schedule of the f32 any-axis oracle's `scalar_vertical_member_pass`
// (begin-shot seeding followed by complete
// vertical iterations with the same convergence checkpoint) with
// every arithmetic step replaced by its bp_fixed_point.hpp
// counterpart. Seeding and one round are separate entry points because two
// schedules drive this arithmetic: the member-major sequential pass and the
// member-pace team, which advances its members round by round.
//
// Both guards are written out as in the float32 iteration. With integers they
// change nothing (`a == b ? b : a` is `a`), and the wave kernel omits them.
class ScalarVerticalMemberI16 {
public:
    struct Arrays {
        std::int16_t* b2c = nullptr;             // [edge_count]
        VerticalSummaryI16* summaries = nullptr;  // [check_count]
        std::int16_t* parked = nullptr;           // [max_column_degree]
        std::int16_t* column_message = nullptr;   // [max_column_degree]
        std::int32_t* posterior = nullptr;        // [bit_count], staged
    };

    ScalarVerticalMemberI16(const HorizontalBatchInputI16& graph,
                            const int* csc_ptr,
                            const int* csc_ind,
                            const int* csc_edge,
                            const std::uint8_t* syndrome,
                            const int* order,
                            const Arrays& arrays) noexcept
        : graph_(graph),
          csc_ptr_(csc_ptr),
          csc_ind_(csc_ind),
          csc_edge_(csc_edge),
          syndrome_(syndrome),
          order_(order),
          a_(arrays) {}

    // Every message starts as its bit's prior; then the summary of every row.
    void seed() const {
        for (int edge = 0; edge < graph_.edge_count; ++edge) {
            a_.b2c[static_cast<std::size_t>(edge)] =
                graph_.channel_llrs[static_cast<std::size_t>(
                    graph_.csr_ind[static_cast<std::size_t>(edge)])];
        }
        for (int bit = 0; bit < graph_.bit_count; ++bit) {
            a_.posterior[static_cast<std::size_t>(bit)] =
                static_cast<std::int32_t>(
                    graph_.channel_llrs[static_cast<std::size_t>(bit)]);
        }
        for (int row = 0; row < graph_.check_count; ++row) {
            const int start = graph_.csr_ptr[static_cast<std::size_t>(row)];
            const int degree =
                graph_.csr_ptr[static_cast<std::size_t>(row + 1)] - start;
            a_.summaries[static_cast<std::size_t>(row)] = build_summary_i16(
                a_.b2c, start, degree,
                syndrome_[static_cast<std::size_t>(row)] != 0U);
        }
    }

    // One complete traversal of the member's own bit permutation, then the
    // complete-round convergence checkpoint.
    bool run_round() const {
        const std::int16_t offset = graph_.min_sum_offset;
        const std::int16_t clamp = graph_.min_sum_clamp;
        const FixedPointPlan& plan = graph_.fixed_point;
        for (int position = 0; position < graph_.bit_count; ++position) {
            const int column = order_[static_cast<std::size_t>(position)];
            const int start = csc_ptr_[static_cast<std::size_t>(column)];
            const int end = csc_ptr_[static_cast<std::size_t>(column) + 1U];
            std::int16_t running =
                graph_.channel_llrs[static_cast<std::size_t>(column)];
            for (int index = start; index < end; ++index) {
                const int row = csc_ind_[static_cast<std::size_t>(index)];
                const int edge = csc_edge_[static_cast<std::size_t>(index)];
                const std::int16_t incoming =
                    a_.b2c[static_cast<std::size_t>(edge)];
                const std::int16_t message = message_from_summary_i16(
                    a_.summaries[static_cast<std::size_t>(row)], edge,
                    incoming, offset, clamp, plan);
                a_.column_message[static_cast<std::size_t>(index - start)] =
                    message;
                // Guard 1, written out and inert (see the class banner).
                a_.parked[static_cast<std::size_t>(index - start)] =
                    (running == incoming) ? incoming : running;
                running = fp_symmetric(fp_adds(running, message));
            }
            a_.posterior[static_cast<std::size_t>(column)] =
                static_cast<std::int32_t>(running);
            std::int16_t suffix = 0;
            for (int index = end - 1; index >= start; --index) {
                const int row = csc_ind_[static_cast<std::size_t>(index)];
                const int edge = csc_edge_[static_cast<std::size_t>(index)];
                const std::int16_t guard_value =
                    a_.parked[static_cast<std::size_t>(index - start)];
                const std::int16_t new_value =
                    fp_symmetric(fp_adds(guard_value, suffix));
                // Guard 2, written out and inert.
                const std::int16_t stored_value =
                    (new_value == guard_value) ? guard_value : new_value;
                const std::int16_t old_value =
                    a_.b2c[static_cast<std::size_t>(edge)];
                // The f32 schedule has a third case here: numerically
                // unchanged but the bits moved, which only +/-0.0 can produce
                // and which still refolds the minima. In two's complement
                // `stored == old` is `bits equal`, so there are two cases.
                if (stored_value != old_value) {
                    VerticalSummaryI16& summary =
                        a_.summaries[static_cast<std::size_t>(row)];
                    const int row_start =
                        graph_.csr_ptr[static_cast<std::size_t>(row)];
                    const int row_degree =
                        graph_.csr_ptr[static_cast<std::size_t>(row + 1)] -
                        row_start;
                    a_.b2c[static_cast<std::size_t>(edge)] = stored_value;
                    if (update_summary_i16(summary, edge, old_value,
                                           stored_value)) {
                        refresh_summary_i16(summary, a_.b2c, row_start,
                                            row_degree);
                    }
                }
                suffix = fp_symmetric(fp_adds(
                    suffix,
                    a_.column_message[static_cast<std::size_t>(index -
                                                               start)]));
            }
        }
        return syndrome_satisfied(graph_, syndrome_, a_.posterior);
    }

private:
    const HorizontalBatchInputI16& graph_;
    const int* csc_ptr_;
    const int* csc_ind_;
    const int* csc_edge_;
    const std::uint8_t* syndrome_;
    const int* order_;
    Arrays a_;
};

// The call-shape half, which prepare() does not ask: it is handed a shape.
void validate_vertical_input_i16(const VerticalBatchInputI16& input) {
    if (input.horizontal.shot_count != 1) {
        LDPC_THROW(kVerticalI16NotBatchOneReason);
    }
    if (input.horizontal.check_count != 0 && input.horizontal.syndromes == nullptr) {
        LDPC_THROW("vertical int16 batch: a syndrome row is required");
    }
}

// A zero-syndrome shot's per-member publication: the quantised prior, which is
// what "the member's posterior at iteration zero" means in this format. The
// dense row is live output on this route for the reason it is on the int16
// node-lane route: the caller republishes the selected member's posterior
// from it.
void publish_zero_syndrome_member(const HorizontalBatchInputI16& graph,
                                  HorizontalBatchOutputI16& output,
                                  int member) {
    const std::size_t state =
        output.state_index(0, member, graph.member_count);
    const std::size_t bit_base =
        output.bit_index(0, member, graph.member_count, graph.bit_count);
    if (graph.bit_count != 0) {
        std::copy_n(graph.channel_llrs, graph.bit_count,
                    output.posterior_llrs.begin() +
                        static_cast<std::ptrdiff_t>(bit_base));
    }
    output.iterations[state] = 0;
    output.converged[state] = 1;
}

// The narrowing export, exact: every staged value went through the symmetric
// repair and is inside the int16 range.
void publish_member_row(const HorizontalBatchInputI16& graph,
                        HorizontalBatchOutputI16& output,
                        int member,
                        const std::int32_t* staged,
                        int iterations,
                        bool converged) {
    const std::size_t state =
        output.state_index(0, member, graph.member_count);
    const std::size_t bit_base =
        output.bit_index(0, member, graph.member_count, graph.bit_count);
    std::int16_t* const row = output.posterior_llrs.data() + bit_base;
    for (int bit = 0; bit < graph.bit_count; ++bit) {
        row[static_cast<std::size_t>(bit)] =
            static_cast<std::int16_t>(staged[static_cast<std::size_t>(bit)]);
    }
    output.iterations[state] = iterations;
    output.converged[state] = converged ? 1U : 0U;
}

}  // namespace

// ---------------------------------------------------------------------------
// The scratch
// ---------------------------------------------------------------------------

// One per-member working set. The wave arm's storage is bp_simd's own opaque
// state; the scalar arm's is edge-major and summary-major, which is a
// different shape and not shared with it. Both arms write the
// same staged int32 posterior, so the driver, the convergence check and the
// export do not know which arm ran.
struct VerticalMemberSlabI16 {
    bp_simd::VerticalWaveStateI16 wave;
    std::vector<std::int16_t> b2c;
    std::vector<VerticalSummaryI16> summaries;
    std::vector<std::int16_t> parked;
    std::vector<std::int16_t> column_message;
    std::vector<std::int32_t> posterior;
};

struct VerticalI16Scratch::Impl {
    HorizontalBackendKind backend = HorizontalBackendKind::Scalar;
    // One layout per member, in member order, built by vertical_wave.hpp's tiler.
    // Empty on a member the gate declined: a declined member runs the scalar
    // arm and never addresses a tile.
    std::vector<bp_simd::VerticalWaveLayout> layouts;
    std::vector<std::uint8_t> wave_adopted;
    std::vector<bp_simd::VerticalWavePolicyDecision> decisions;

    // The sequential entry's single reseeded slab; grow-only, so the first
    // shot settles it at the maximum over the member set and later shots
    // allocate nothing.
    VerticalMemberSlabI16 buffers;
    // The sequential entry's K earliest convergence rounds; grow-only, like
    // the slab.
    std::vector<int> earliest_rounds;
    // The member-parallel entry's slabs: one per member (a
    // worker that owns two members holds both rounds open, which keeps the
    // member-pace schedule exact for every team size). Allocated on the
    // first member-parallel call and never before.
    std::vector<VerticalMemberSlabI16> member_buffers;
    std::vector<std::uint8_t> member_converged;
    std::vector<int> member_rounds;
    std::vector<std::exception_ptr> worker_exceptions;

    int check_count = -1;
    int bit_count = -1;
    int edge_count = -1;
    int member_count = 0;
    int max_column_degree = 0;
    VerticalWaveI16Shape shape;

    void require_prepared_for(const VerticalBatchInputI16& input) const {
        const HorizontalBatchInputI16& graph = input.horizontal;
        if (check_count != graph.check_count ||
            bit_count != graph.bit_count ||
            edge_count != graph.edge_count ||
            member_count != graph.member_count ||
            layouts.size() != static_cast<std::size_t>(graph.member_count) ||
            max_column_degree < input.max_column_degree) {
            LDPC_THROW(
                "the vertical int16 scratch was prepared for a different "
                "shape");
        }
    }

    void size_slab(VerticalMemberSlabI16& slab) const {
        const std::size_t edges = static_cast<std::size_t>(edge_count);
        const std::size_t rows = static_cast<std::size_t>(check_count);
        const std::size_t bits = static_cast<std::size_t>(bit_count);
        const std::size_t widest =
            static_cast<std::size_t>(std::max(max_column_degree, 1));
        if (slab.b2c.size() != edges) {
            slab.b2c.assign(edges, std::int16_t{0});
        }
        if (slab.summaries.size() != rows) {
            slab.summaries.assign(rows, VerticalSummaryI16{});
        }
        if (slab.parked.size() != widest) {
            slab.parked.assign(widest, std::int16_t{0});
            slab.column_message.assign(widest, std::int16_t{0});
        }
        if (slab.posterior.size() != bits) {
            slab.posterior.assign(bits, 0);
        }
    }

    void ensure_member_buffers(int worker_count) {
        const std::size_t members = static_cast<std::size_t>(member_count);
        if (member_buffers.size() < members) {
            member_buffers.resize(members);
        }
        for (std::size_t member = 0; member < members; ++member) {
            size_slab(member_buffers[member]);
        }
        if (member_converged.size() != members) {
            member_converged.assign(members, std::uint8_t{0});
        }
        if (member_rounds.size() != members) {
            member_rounds.assign(members, 0);
        }
        const std::size_t workers = static_cast<std::size_t>(worker_count);
        if (worker_exceptions.size() < workers) {
            worker_exceptions.resize(workers);
        }
    }
};

VerticalI16Scratch::VerticalI16Scratch() = default;
VerticalI16Scratch::~VerticalI16Scratch() = default;
VerticalI16Scratch::VerticalI16Scratch(VerticalI16Scratch&&) noexcept = default;
VerticalI16Scratch& VerticalI16Scratch::operator=(
    VerticalI16Scratch&&) noexcept = default;

bool VerticalI16Scratch::prepared() const noexcept {
    return impl_ != nullptr && impl_->member_count != 0;
}

std::size_t VerticalI16Scratch::retained_bytes() const noexcept {
    if (!impl_) return 0;
    runtime::memory::RetainedBytes bytes(sizeof(Impl));
    bytes.vector(impl_->layouts);
    for (const auto& layout : impl_->layouts) {
        bytes.vector(layout.tile_col);
        bytes.vector(layout.tile_active);
        bytes.vector(layout.tile_slot_begin);
        bytes.vector(layout.slot_row);
        bytes.vector(layout.slot_local_plus_one);
        bytes.vector(layout.slot_active);
        bytes.vector(layout.slot_degree_one);
        bytes.vector(layout.edge_pos);
    }
    bytes.vector(impl_->wave_adopted);
    bytes.vector(impl_->decisions);
    const auto slab = [&](const VerticalMemberSlabI16& state) {
        bytes.add(state.wave.retained_bytes());
        bytes.vector(state.b2c);
        bytes.vector(state.summaries);
        bytes.vector(state.parked);
        bytes.vector(state.column_message);
        bytes.vector(state.posterior);
    };
    slab(impl_->buffers);
    bytes.vector(impl_->member_buffers);
    for (const auto& member : impl_->member_buffers) slab(member);
    bytes.vector(impl_->member_converged);
    bytes.vector(impl_->member_rounds);
    bytes.vector(impl_->worker_exceptions);
    return bytes.bytes();
}

void VerticalI16Scratch::priors_changed() noexcept {
    if (!impl_) return;
    impl_->buffers.wave.invalidate_template();
    for (auto& member : impl_->member_buffers) member.wave.invalidate_template();
}

bool vertical_i16_available() noexcept {
    return (bp_simd::vertical_wave_i16_compiled() &&
            bp_simd::vertical_wave_i16_runtime_available()) ||
           bp_simd::vertical_wave_i16_avx2_available();
}

// ---------------------------------------------------------------------------
// Adoption
// ---------------------------------------------------------------------------

VerticalWaveI16Shape vertical_i16_prepare(const PCM& pcm,
                                          const VerticalBatchInputI16& input,
                                          VerticalI16Scratch& scratch,
                                          bool primary_permitted,
                                          bool avx2_permitted) {
    const HorizontalBatchInputI16& graph = input.horizontal;
    if (pcm.check_count != graph.check_count ||
        pcm.bit_count != graph.bit_count ||
        static_cast<int>(pcm.csr_ind.size()) != graph.edge_count) {
        LDPC_THROW(
            "the vertical int16 route was prepared with a matrix that is not "
            "its graph view");
    }
    if (!scratch.impl_) {
        scratch.impl_ = std::make_unique<VerticalI16Scratch::Impl>();
    }
    auto& impl = *scratch.impl_;
    impl.backend = HorizontalBackendKind::Scalar;
    if (primary_permitted && bp_simd::vertical_wave_i16_runtime_available())
        impl.backend = bp_simd::vertical_wave_i16_backend() == runtime::CpuSimdBackend::Neon
            ? HorizontalBackendKind::Neon : HorizontalBackendKind::Avx512;
    else if (avx2_permitted && bp_simd::vertical_wave_i16_avx2_available())
        impl.backend = HorizontalBackendKind::Avx2;

    impl.check_count = graph.check_count;
    impl.bit_count = graph.bit_count;
    impl.edge_count = graph.edge_count;
    impl.member_count = graph.member_count;
    impl.max_column_degree = input.max_column_degree;
    impl.layouts.assign(static_cast<std::size_t>(graph.member_count),
                        bp_simd::VerticalWaveLayout{});
    impl.wave_adopted.assign(static_cast<std::size_t>(graph.member_count),
                             std::uint8_t{0});
    impl.decisions.assign(static_cast<std::size_t>(graph.member_count),
                          bp_simd::VerticalWavePolicyDecision{});
    // A re-prepare changes the shape, so the slabs built for the previous one
    // are dropped.
    impl.member_buffers.clear();
    impl.member_converged.clear();
    impl.member_rounds.clear();
    impl.buffers = VerticalMemberSlabI16{};
    impl.shape = VerticalWaveI16Shape{};

    int max_row_degree = 0;
    for (int row = 0; row < graph.check_count; ++row) {
        max_row_degree = std::max(
            max_row_degree,
            graph.csr_ptr[static_cast<std::size_t>(row + 1)] -
                graph.csr_ptr[static_cast<std::size_t>(row)]);
    }
    // The gate is evaluated twice, by the same function, on progressively more
    // information: the f32 route's sequence, unchanged. The first evaluation
    // knows the wave count (one O(edge_count) level pass) and reports no
    // padding, so it answers exactly "could the mean-wave clause ever pass?".
    // Every non-layered vertical order fails it, and on those the tiler and
    // its arrays are never built at all.
    for (int member = 0; member < graph.member_count; ++member) {
        const int* order = graph.member_orders +
                           static_cast<std::size_t>(member) *
                               graph.member_order_stride;
        bp_simd::VerticalWavePolicyInput policy;
        policy.enabled = input.wave_enabled;
        policy.compiled = bp_simd::vertical_wave_i16_compiled() ||
                          bp_simd::vertical_wave_i16_avx2_available();
        // Both caps: the probe answers for the process (`LDPC_SIMD_BACKEND`
        // is inside it) and `primary_permitted` for this decoder's own
        // `backend=`, so a decoder built with `backend='avx2'` never runs the
        // AVX-512 wave. One clause, so the decline keeps the vocabulary the
        // capability decline already has.
        policy.runtime_available = impl.backend != HorizontalBackendKind::Scalar;
        policy.vector_width =
            static_cast<std::size_t>(bp_simd::kVerticalWaveWidthI16);
        policy.bit_count = graph.bit_count;
        policy.check_count = graph.check_count;
        policy.max_row_degree = max_row_degree;
        policy.real_edges = static_cast<std::size_t>(graph.edge_count);
        policy.total_units = static_cast<std::size_t>(graph.bit_count);
        if (!policy.enabled || !policy.compiled ||
            !policy.runtime_available ||
            policy.max_row_degree > bp_simd::kVerticalWaveMaxRowDegree) {
            // Answered without a level pass and without a layout: these four
            // clauses are decidable from the configuration alone, and the
            // tiling is the expensive part of this function.
            policy.total_waves = 1;
            impl.decisions[static_cast<std::size_t>(member)] =
                bp_simd::vertical_wave_policy(policy);
            continue;
        }
        policy.total_waves = static_cast<std::size_t>(
            std::max(bp_simd::vertical_wave_count(pcm, order), 1));
        policy.padded_lanes = 0;
        auto decision = bp_simd::vertical_wave_policy(policy);
        if (!decision.adopt) {
            impl.decisions[static_cast<std::size_t>(member)] = decision;
            continue;
        }
        auto& layout = impl.layouts[static_cast<std::size_t>(member)];
        bp_simd::build_vertical_wave_layout(pcm, order, layout);
        policy.total_waves = layout.total_waves;
        policy.padded_lanes = layout.padded_lanes;
        policy.real_edges = layout.real_edges;
        policy.total_units = layout.total_units;
        decision = bp_simd::vertical_wave_policy(policy);
        impl.decisions[static_cast<std::size_t>(member)] = decision;
        if (!decision.adopt) {
            // The padding clause refused after tiling; the arrays go back.
            layout = bp_simd::VerticalWaveLayout{};
            continue;
        }
        impl.wave_adopted[static_cast<std::size_t>(member)] = 1U;
        impl.shape.total_waves += layout.total_waves;
        impl.shape.total_padded_lanes += layout.padded_lanes;
        impl.shape.total_edges += layout.real_edges;
        impl.shape.total_units += layout.total_units;
        impl.shape.occupancy.add(
            bp_simd::vertical_wave_layout_occupancy(layout));
    }
    for (int member = 0; member < graph.member_count; ++member) {
        if (impl.wave_adopted[static_cast<std::size_t>(member)] != 0U) {
            ++impl.shape.adopted_members;
            impl.shape.mean_wave_size =
                impl.decisions[static_cast<std::size_t>(member)]
                    .mean_wave_size;
            impl.shape.lane_padding =
                impl.decisions[static_cast<std::size_t>(member)].lane_padding;
        } else {
            ++impl.shape.declined_members;
            if (impl.shape.decline_reason[0] == '\0') {
                impl.shape.decline_reason =
                    impl.decisions[static_cast<std::size_t>(member)]
                        .decline_reason;
            }
        }
    }
    impl.size_slab(impl.buffers);
    return impl.shape;
}

namespace {

// One member's seed and one member's round, for whichever arm the gate chose.
// Written once so the sequential schedule and the member-pace team cannot
// drift apart.
struct MemberEngine {
    const VerticalBatchInputI16* input = nullptr;
    VerticalI16Scratch::Impl* impl = nullptr;
    const std::uint8_t* syndrome = nullptr;

    bool wave_for(int member) const noexcept {
        return impl->wave_adopted[static_cast<std::size_t>(member)] != 0U;
    }

    const int* order_for(int member) const noexcept {
        return input->horizontal.member_orders +
               static_cast<std::size_t>(member) *
                   input->horizontal.member_order_stride;
    }

    bp_simd::VerticalWaveGraphI16 wave_graph() const noexcept {
        const HorizontalBatchInputI16& graph = input->horizontal;
        bp_simd::VerticalWaveGraphI16 view;
        view.avx2 = impl->backend == HorizontalBackendKind::Avx2;
        view.check_count = graph.check_count;
        view.bit_count = graph.bit_count;
        view.edge_count = graph.edge_count;
        view.csr_ptr = graph.csr_ptr;
        view.csr_ind = graph.csr_ind;
        view.channel_llrs = graph.channel_llrs;
        view.min_sum_offset = graph.min_sum_offset;
        view.min_sum_clamp = graph.min_sum_clamp;
        view.normalization_q15 = graph.fixed_point.normalization_q15;
        view.degree_one_magnitude =
            graph.fixed_point.degree_one_magnitude;
        return view;
    }

    ScalarVerticalMemberI16 scalar_member(int member,
                                          VerticalMemberSlabI16& slab) const {
        ScalarVerticalMemberI16::Arrays arrays;
        arrays.b2c = slab.b2c.data();
        arrays.summaries = slab.summaries.data();
        arrays.parked = slab.parked.data();
        arrays.column_message = slab.column_message.data();
        arrays.posterior = slab.posterior.data();
        return ScalarVerticalMemberI16(
            input->horizontal, input->csc_ptr, input->csc_ind,
            input->csc_edge, syndrome, order_for(member), arrays);
    }

    void seed(int member, VerticalMemberSlabI16& slab) const {
        if (wave_for(member)) {
            bp_simd::vertical_wave_i16_begin_shot(
                wave_graph(), impl->layouts[static_cast<std::size_t>(member)],
                syndrome, slab.wave, slab.posterior.data());
            return;
        }
        scalar_member(member, slab).seed();
    }

    // One complete round; returns the complete-round convergence answer.
    bool round(int member, VerticalMemberSlabI16& slab) const {
        if (wave_for(member)) {
            bp_simd::vertical_wave_i16_round(
                wave_graph(), impl->layouts[static_cast<std::size_t>(member)],
                slab.wave, slab.posterior.data());
            return syndrome_satisfied(input->horizontal, syndrome,
                                      slab.posterior.data());
        }
        return scalar_member(member, slab).run_round();
    }
};

HorizontalBatchReport vertical_batch_sequential(
    const VerticalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    VerticalI16Scratch::Impl& impl) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    const HorizontalBatchInputI16& graph = input.horizontal;
    output.resize(1, graph.member_count, graph.bit_count);

    HorizontalBatchReport report;
    // The report names the instruction set and the lane count of the wave
    // kernel, or Scalar and 1 where every member runs the scalar iteration.
    const bool any_wave =
        std::any_of(impl.wave_adopted.begin(), impl.wave_adopted.end(),
                    [](std::uint8_t adopted) { return adopted != 0U; });
    report.selected_backend = any_wave ? impl.backend
                                       : HorizontalBackendKind::Scalar;
    report.selected_vector_width =
        any_wave ? bp_simd::kVerticalWaveWidthI16 : 1;
    // A batch-one latency path with no worker partition
    // at all; the answer is one worker.
    report.effective_workers = 1;

    const std::uint8_t* const syndrome = graph.syndromes;
    const bool zero = detail::shot_uses_zero_shortcut(graph, 0);
    if (graph.collect_statistics) {
        if (zero) {
            ++report.zero_syndrome_fastpath_shots;
        } else {
            ++report.adopted_shots;
        }
    }
    if (zero) {
        for (int member = 0; member < graph.member_count; ++member) {
            publish_zero_syndrome_member(graph, output, member);
        }
        return report;
    }

    impl.size_slab(impl.buffers);
    const MemberEngine engine{&input, &impl, syndrome};

    std::vector<int>& earliest_rounds = impl.earliest_rounds;
    earliest_rounds.clear();
    earliest_rounds.reserve(static_cast<std::size_t>(graph.correction_limit));
    int cutoff_round = graph.max_iterations;

    // Member processing order, exactly as the scalar backend walks it;
    // `member_slot` walks positions, `member` is the true id. Not inert:
    // `cutoff_round` shrinks as members converge.
    for (int member_slot = 0; member_slot < graph.member_count;
         ++member_slot) {
        const int member =
            graph.member_processing_order == nullptr
                ? member_slot
                : graph.member_processing_order[
                      static_cast<std::size_t>(member_slot)];
        engine.seed(member, impl.buffers);
        bool converged = false;
        int iterations = 0;
        for (int iteration = 0; iteration < cutoff_round; ++iteration) {
            const bool satisfied = engine.round(member, impl.buffers);
            iterations = iteration + 1;
            if (graph.collect_statistics) {
                ++report.active_lane_iterations;
                report.tile_iterations += static_cast<std::uint64_t>(
                    impl.layouts[static_cast<std::size_t>(member)].tile_count);
            }
            if (satisfied) {
                converged = true;
                admit_convergence_round(iterations, graph.correction_limit,
                                        earliest_rounds);
                if (earliest_rounds.size() ==
                    static_cast<std::size_t>(graph.correction_limit)) {
                    cutoff_round = earliest_rounds.back();
                }
                break;
            }
            if (output.secs_posteriors &&
                iterations == ensemble_detail::secs_round(graph.max_iterations)) {
                ensemble_detail::secs_snapshot(
                    output.secs_posteriors + std::size_t(member) * std::size_t(graph.bit_count),
                    impl.buffers.posterior.data(), std::size_t(graph.bit_count));
            }
            // The round-minimum plane (HorizontalBatchOutput::history_rows).
            if (output.history_rows != nullptr && member < 2) {
                detail::fold_history_row(
                    output.history_rows + std::size_t(member) * std::size_t(graph.bit_count),
                    impl.buffers.posterior.data(), std::size_t(graph.bit_count),
                    iterations == 1);
            }
        }
        if (graph.collect_statistics) {
            report.dense_tiles += static_cast<std::uint64_t>(
                impl.layouts[static_cast<std::size_t>(member)].tile_count);
        }
        publish_member_row(graph, output, member, impl.buffers.posterior.data(),
                           iterations, converged);
    }
    return report;
}

}  // namespace

HorizontalBatchReport run_vertical_batch_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output,
    VerticalI16Scratch& scratch) {
    validate_vertical_input_i16(input);
    if (!scratch.impl_ || scratch.impl_->member_count == 0) {
        LDPC_THROW("the vertical int16 scratch was not prepared");
    }
    scratch.impl_->require_prepared_for(input);
    return vertical_batch_sequential(input, output, *scratch.impl_);
}

// The member-parallel sibling: same arms, same layouts and the same
// per-member arithmetic as the entry above; the whole difference is the
// schedule, and it is the one every other member team in this tree runs. The
// sequential entry is member-major with a shrinking `cutoff_round`, which
// needs a total order over members and one working set (exactly what
// concurrent members cannot have), so this one runs the member pace
// (ldpc::detail::MemberPace, no team barrier): a member starts round i once
// every running member has finished round i - 1 and stops once K members have
// proved by round i, so every member runs exactly the rounds of a round
// barrier and the K decision is the complete round's. The canonical cutoff
// is an order statistic, so the ensemble's published answer is identical
// under both schedules; the raw per-member state is not, so a raw comparison
// needs a complete-round reference. Under kScheduleArrival on a team of two
// or more the members race instead: the first K proofs are the candidates,
// returned in `arrival_admitted`.
// `member_processing_order` is inert; `thread_count` is this entry's worker
// request, capped at the member count.
HorizontalBatchReport run_vertical_batch_parallel_i16(
    const VerticalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    VerticalI16Scratch& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    validate_vertical_input_i16(input);
    if (!scratch.impl_ || scratch.impl_->member_count == 0) {
        LDPC_THROW("the vertical int16 scratch was not prepared");
    }
    auto& impl = *scratch.impl_;
    impl.require_prepared_for(input);
    const HorizontalBatchInputI16& graph = input.horizontal;
    const int member_count = graph.member_count;
#ifdef _OPENMP
    const int worker_count =
        std::min(graph.thread_count <= 0 ? 1 : graph.thread_count,
                 member_count);
#else
    // A build with no OpenMP has no team to give: one worker runs every
    // member on the member pace, which does not race at that width, and the
    // report says so.
    const int worker_count = 1;
#endif

    output.resize(1, member_count, graph.bit_count);

    HorizontalBatchReport report;
    const bool any_wave =
        std::any_of(impl.wave_adopted.begin(), impl.wave_adopted.end(),
                    [](std::uint8_t adopted) { return adopted != 0U; });
    report.selected_backend = any_wave ? impl.backend
                                       : HorizontalBackendKind::Scalar;
    report.selected_vector_width =
        any_wave ? bp_simd::kVerticalWaveWidthI16 : 1;
    report.effective_workers = worker_count;

    const std::uint8_t* const syndrome = graph.syndromes;
    const bool zero = detail::shot_uses_zero_shortcut(graph, 0);
    if (graph.collect_statistics) {
        if (zero) {
            ++report.zero_syndrome_fastpath_shots;
        } else {
            ++report.adopted_shots;
        }
    }
    impl.ensure_member_buffers(worker_count);
    if (zero) {
        for (int member = 0; member < member_count; ++member) {
            publish_zero_syndrome_member(graph, output, member);
        }
        return report;
    }

    std::uint8_t* const member_converged = impl.member_converged.data();
    int* const member_rounds = impl.member_rounds.data();
    std::fill_n(member_converged, static_cast<std::size_t>(member_count),
                std::uint8_t{0});
    std::fill_n(member_rounds, static_cast<std::size_t>(member_count), 0);
    // Every slot: a wider earlier call that parked
    // an exception would otherwise leave that object alive, unreachable by the
    // rethrow loop below.
    for (auto& parked : impl.worker_exceptions) {
        parked = nullptr;
    }

    const MemberEngine engine{&input, &impl, syndrome};
    const int max_iterations = graph.max_iterations;
    const bool arrival =
        (graph.schedule_flags & kScheduleArrival) != 0U && worker_count > 1;
    ldpc::detail::MemberPace<ensemble_detail::MemberMask128::kCapacity> pace(
        member_count, graph.correction_limit, arrival);
    // The width the runtime granted. `num_threads` is a request: with
    // OMP_DYNAMIC on, or under an OMP_THREAD_LIMIT the request exceeds,
    // libgomp staffs the region more narrowly. The schedule is correct either
    // way (each worker takes its slice of the members by the width that
    // arrives), but a report that published the request would overstate the
    // partition on exactly the runs where a reader needs the truth.
    int granted_workers = worker_count;

    // A member round can throw, and an exception escaping an OpenMP structured
    // block terminates the process, so each worker parks its own and keeps
    // reaching every collective construct.
    const auto seed_member = [&](std::size_t worker, int member) {
        try {
            engine.seed(member,
                        impl.member_buffers[static_cast<std::size_t>(member)]);
        } catch (...) {
            impl.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
    };
    // One member's round `round` (one-based); whether it proved the member.
    const auto run_member_iteration = [&](std::size_t worker, int member, int round) {
        const std::size_t id = static_cast<std::size_t>(member);
        if (impl.worker_exceptions[worker]) {
            return false;
        }
        bool proved = false;
        try {
            if (engine.round(member, impl.member_buffers[id])) {
                member_converged[id] = 1;
                proved = true;
            } else {
                if (output.secs_posteriors &&
                    round == ensemble_detail::secs_round(max_iterations)) {
                    ensemble_detail::secs_snapshot(
                        output.secs_posteriors + id * std::size_t(graph.bit_count),
                        impl.member_buffers[id].posterior.data(),
                        std::size_t(graph.bit_count));
                }
                // The member's own worker: no other writer touches its plane.
                if (output.history_rows != nullptr && id < 2) {
                    detail::fold_history_row(
                        output.history_rows + id * std::size_t(graph.bit_count),
                        impl.member_buffers[id].posterior.data(),
                        std::size_t(graph.bit_count), round == 1);
                }
            }
            member_rounds[id] = round;
        } catch (...) {
            impl.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
        return proved;
    };

    // Each worker seeds and advances its own contiguous slice of members.
    const auto team_body = [&](int id, const ensemble_detail::TeamSync& team) {
        const auto worker = static_cast<std::size_t>(id);
        if (worker == 0) granted_workers = team.width;
        pace.join(team.width);
        std::array<int, ensemble_detail::MemberMask128::kCapacity> mine;
        int owned = 0;
        const auto [first, last] = team.slice(member_count, id);
        for (int member = first; member < last; ++member) {
            mine[static_cast<std::size_t>(owned++)] = member;
            seed_member(worker, member);
        }
        pace.run_members(mine.data(), owned, max_iterations,
                         [&](int member, int iteration) {
                             return run_member_iteration(worker, member, iteration + 1);
                         });
    };
    ensemble_detail::run_member_team(worker_count, worker_count, team_body);

    // The partition record is the partition that ran, published before the
    // rethrow so a shot that threw still says how wide the team was.
    report.effective_workers = granted_workers;
    for (int index = 0; index < worker_count; ++index) {
        if (impl.worker_exceptions[static_cast<std::size_t>(index)]) {
            std::rethrow_exception(
                impl.worker_exceptions[static_cast<std::size_t>(index)]);
        }
    }

    // The race's candidates, for the owner's finaliser.
    report.arrival_raced = pace.racing();
    for (int member = 0; report.arrival_raced && member < member_count;
         ++member) {
        if (pace.admitted[static_cast<std::size_t>(member)] != 0U) {
            report.arrival_admitted.set(static_cast<std::size_t>(member));
        }
    }

    // Publication is serial and in member order, so the dense block and the
    // counters are the same bytes for every team size.
    for (int member = 0; member < member_count; ++member) {
        const std::size_t id = static_cast<std::size_t>(member);
        publish_member_row(graph, output, member,
                           impl.member_buffers[id].posterior.data(),
                           member_rounds[id], member_converged[id] != 0U);
        if (graph.collect_statistics) {
            const std::uint64_t tiles = static_cast<std::uint64_t>(
                impl.layouts[id].tile_count);
            report.dense_tiles += tiles;
            report.tile_iterations +=
                tiles * static_cast<std::uint64_t>(member_rounds[id]);
            report.active_lane_iterations +=
                static_cast<std::uint64_t>(member_rounds[id]);
        }
    }
    return report;
}


// ---------------------------------------------------------------------------
// The cross-shot shape: the scratch sizer, the scalar oracle and the entry
// ---------------------------------------------------------------------------
//
// Below a lane is a shot. The scalar oracle runs `ScalarVerticalMemberI16`
// above. The vector kernel is serial_ensemble_vertical_i16_kernel.inc, which
// the serial_ensemble_vertical_crossshot_*i16.cpp units compile, one for each
// instruction set.

namespace detail {

// The shot-independent start summary of one row, in the cross-shot object's
// encoding: magnitudes and row-local argmin positions, both int16. Folded with
// the same ladder `build_summary_i16` runs, and not by calling
// it, because that one keeps global edge ids and converting them here would be
// the place a shift could go missing.
struct CrossShotTemplateRowI16 {
    std::int16_t min1 = kFixedPointMagnitudeMax;
    std::int16_t min2 = kFixedPointMagnitudeMax;
    std::int16_t min3 = kFixedPointMagnitudeMax;
    std::int16_t pos1 = -1;
    std::int16_t pos2 = -1;
    std::int16_t pos3 = -1;
    std::int16_t known = 0;
    // Stored as an all-lanes mask (0 or -1) so the per-shot seed is one XOR
    // against the row's syndrome lane mask.
    std::int16_t parity = 0;
};

CrossShotTemplateRowI16 fold_cross_shot_template_row_i16(
    const HorizontalBatchInputI16& graph,
    int row) {
    CrossShotTemplateRowI16 fold;
    const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
    const int degree =
        graph.csr_ptr[static_cast<std::size_t>(row + 1)] - start;
    bool parity = false;
    for (int local = 0; local < degree; ++local) {
        const int column =
            graph.csr_ind[static_cast<std::size_t>(start + local)];
        // Every vertical shot starts from b2c[k] == channel[column(k)].
        const std::int16_t value =
            graph.channel_llrs[static_cast<std::size_t>(column)];
        const std::int16_t magnitude =
            static_cast<std::int16_t>(value < 0 ? -value : value);
        const std::int16_t position = static_cast<std::int16_t>(local);
        if (magnitude <= fold.min1) {
            fold.min3 = fold.min2;
            fold.pos3 = fold.pos2;
            fold.min2 = fold.min1;
            fold.pos2 = fold.pos1;
            fold.min1 = magnitude;
            fold.pos1 = position;
        } else if (magnitude <= fold.min2) {
            fold.min3 = fold.min2;
            fold.pos3 = fold.pos2;
            fold.min2 = magnitude;
            fold.pos2 = position;
        } else if (magnitude <= fold.min3) {
            fold.min3 = magnitude;
            fold.pos3 = position;
        }
        // bp::negative_sign at int16: the strict `v <= 0` rule.
        parity ^= (value <= 0);
    }
    fold.known = static_cast<std::int16_t>(
        fold.pos1 < 0 ? 0 : (fold.pos2 < 0 ? 1 : (fold.pos3 < 0 ? 2 : 3)));
    fold.parity = parity ? static_cast<std::int16_t>(-1)
                         : static_cast<std::int16_t>(0);
    return fold;
}

void prepare_vertical_cross_shot_worker_scratch_i16(
    const VerticalBatchInputI16& input,
    std::vector<WorkerScratchI16>& worker_scratch,
    int thread_count,
    int width,
    bool exact_fit) {
    const HorizontalBatchInputI16& graph = input.horizontal;
    const std::size_t lanes = static_cast<std::size_t>(width);
    const std::size_t rows = static_cast<std::size_t>(graph.check_count);
    const std::size_t row_lanes = rows * lanes;
    const std::size_t column_lanes =
        static_cast<std::size_t>(std::max(input.max_column_degree, 0)) * lanes;

    // Under a priced gate the surplus workers' vertical arrays go back, for
    // the reason the float sizer states: a stream's per-worker state is
    // admitted at this call's shape, and a team that shrank would otherwise
    // keep the wider one's arrays resident behind it.
    if (exact_fit) {
        for (std::size_t index = static_cast<std::size_t>(thread_count);
             index < worker_scratch.size(); ++index) {
            release_any_axis_worker_storage(worker_scratch[index]);
        }
    }
    for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
        WorkerScratchI16& worker =
            worker_scratch[static_cast<std::size_t>(worker_id)];
        size_any_axis_worker_storage(worker, row_lanes, column_lanes, rows, exact_fit);

        // Per worker: O(check_count) of storage and
        // O(edge_count) to fold, both negligible against one call's decode
        // work, and a private copy keeps the broadcast reading this worker's
        // own cache lines.
        for (int row = 0; row < graph.check_count; ++row) {
            const CrossShotTemplateRowI16 fold =
                fold_cross_shot_template_row_i16(graph, row);
            const std::size_t index = static_cast<std::size_t>(row);
            worker.template_min1[index] = fold.min1;
            worker.template_min2[index] = fold.min2;
            worker.template_min3[index] = fold.min3;
            worker.template_min1_edge[index] = fold.pos1;
            worker.template_min2_edge[index] = fold.pos2;
            worker.template_min3_edge[index] = fold.pos3;
            worker.template_known[index] = fold.known;
            worker.template_parity[index] = fold.parity;
        }
    }
}

// The cross-shot scalar oracle. Shot by shot, member-major, with the same
// running complete-round cutoff the all-horizontal reference keeps and the
// same zero-shot rule, and with every member's iteration executed by
// `ScalarVerticalMemberI16`, the very object the batch-one route's oracle
// runs. So this file holds one spelling of the vertical integer arithmetic and
// two schedules over it, which is what makes the cross-shot
// parity gate a statement about the lanes.
HorizontalBatchReport run_vertical_cross_shot_batch_scalar_i16_impl(
    const VerticalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
    const HorizontalBatchInputI16& graph = input.horizontal;
    if (graph.span_finaliser != nullptr) {
        // The reference has no worker partition to hand a span to, and
        // silently leaving a caller's shots
        // unfinalised would be a wrong answer.
        LDPC_THROW(
            "the int16 vertical cross-shot reference does not finalise spans");
    }
    output.resize(graph.shot_count, graph.member_count, graph.bit_count);

    HorizontalBatchReport report;
    report.selected_backend = HorizontalBackendKind::Scalar;
    report.selected_vector_width = 1;
    report.effective_workers = 1;

    const std::size_t rows = static_cast<std::size_t>(graph.check_count);
    const std::size_t degree =
        static_cast<std::size_t>(std::max(input.max_column_degree, 0));
    std::vector<std::int16_t> b2c(
        static_cast<std::size_t>(graph.edge_count));
    std::vector<VerticalSummaryI16> summaries(rows);
    std::vector<std::int16_t> parked(degree);
    std::vector<std::int16_t> column_message(degree);
    std::vector<std::int32_t> posterior(
        static_cast<std::size_t>(graph.bit_count));

    ScalarVerticalMemberI16::Arrays arrays;
    arrays.b2c = b2c.empty() ? nullptr : b2c.data();
    arrays.summaries = summaries.empty() ? nullptr : summaries.data();
    arrays.parked = parked.empty() ? nullptr : parked.data();
    arrays.column_message =
        column_message.empty() ? nullptr : column_message.data();
    arrays.posterior = posterior.empty() ? nullptr : posterior.data();

    std::vector<int> earliest_rounds;
    earliest_rounds.reserve(static_cast<std::size_t>(graph.correction_limit));

    for (std::size_t shot = 0; shot < graph.shot_count; ++shot) {
        const std::uint8_t* const syndrome =
            graph.check_count == 0
                ? nullptr
                : graph.syndromes + shot * graph.syndrome_stride;
        const bool zero = detail::shot_uses_zero_shortcut(graph, shot);
        if (graph.collect_statistics) {
            if (zero) {
                ++report.zero_syndrome_fastpath_shots;
            } else {
                ++report.scalar_fallback_shots;
            }
        }

        earliest_rounds.clear();
        int cutoff_round = graph.max_iterations;

        // Member processing order. `member_slot` walks positions; `member` is
        // always the member's true id, so every output index and every
        // published counter is keyed by the member itself.
        for (int member_slot = 0; member_slot < graph.member_count;
             ++member_slot) {
            const int member =
                graph.member_processing_order == nullptr
                    ? member_slot
                    : graph.member_processing_order[
                          static_cast<std::size_t>(member_slot)];
            const std::size_t state =
                output.state_index(shot, member, graph.member_count);
            const std::size_t bit_base = output.bit_index(
                shot, member, graph.member_count, graph.bit_count);

            if (zero) {
                // The zero-shot rule every cross-shot reference on this
                // boundary follows: the M x N posterior rows are not
                // materialised, because the finaliser answers zero shots
                // algebraically and provably never reads them.
                output.iterations[state] = 0;
                output.converged[state] = 1;
                continue;
            }

            const ScalarVerticalMemberI16 pass(
                graph, input.csc_ptr, input.csc_ind, input.csc_edge, syndrome,
                graph.member_orders +
                    static_cast<std::size_t>(member) *
                        graph.member_order_stride,
                arrays);
            pass.seed();
            bool converged = false;
            int iterations = 0;
            for (int iteration = 0; iteration < cutoff_round; ++iteration) {
                const bool satisfied = pass.run_round();
                iterations = iteration + 1;
                if (satisfied) {
                    converged = true;
                    admit_convergence_round(iterations,
                                            graph.correction_limit,
                                            earliest_rounds);
                    if (earliest_rounds.size() ==
                        static_cast<std::size_t>(graph.correction_limit)) {
                        cutoff_round = earliest_rounds.back();
                    }
                    break;
                }
                if (output.secs_sums &&
                    iterations == ensemble_detail::secs_round(graph.max_iterations)) {
                    ensemble_detail::secs_add_deficits(
                        output.secs_sums + shot * std::size_t(graph.bit_count), posterior.data(),
                        graph.channel_llrs, std::size_t(graph.bit_count), 1, output.secs_fraction);
                }
            }
            std::int16_t* const row =
                output.posterior_llrs.data() + bit_base;
            for (int bit = 0; bit < graph.bit_count; ++bit) {
                row[static_cast<std::size_t>(bit)] =
                    static_cast<std::int16_t>(
                        posterior[static_cast<std::size_t>(bit)]);
            }
            output.iterations[state] = iterations;
            output.converged[state] = converged ? 1U : 0U;
        }
    }
    return report;
}

}  // namespace detail

bool vertical_cross_shot_i16_available() noexcept {
#if !defined(LDPC_DISABLE_SIMD)
    bool available = false;
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16)
    // Exactly the horizontal narrow probe: CPUID + OS vector state, then AVX2.
    available = horizontal_backend_capabilities().avx2_runtime;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
    // NEON is baseline on AArch64; the process cap is the runtime question.
    available = available ||
                runtime::process_simd_backend_allows(
                    runtime::CpuSimdBackend::Neon);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512)
    // The wide sibling additionally needs word-granular AVX-512BW; ask the
    // route's width capability.
    available =
        available ||
        vertical_cross_shot_i16_widest_vector_width() ==
            kVerticalCrossShotVectorWidthAvx512I16;
#endif
    return available;
#else
    return false;
#endif
}

HorizontalBatchReport run_vertical_cross_shot_batch_scalar_i16(
    const VerticalBatchInputI16& input,
    HorizontalBatchOutputI16& output) {
    return detail::run_vertical_cross_shot_batch_scalar_i16_impl(input,
                                                                 output);
}


}  // namespace ldpc::ensemble_simd
