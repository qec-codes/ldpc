// node_lane_batch_input.hpp
//
// HorizontalBatchInput<Scalar>, the input of every horizontal vector route, of
// BP's horizontal wave and of the ensemble alike: the graph, the channel prior,
// the syndromes, the orders of the members, the min-sum transform and the
// fixed-point format. It owns nothing and holds no intrinsic type.
//
// A part of node_lane_backend.hpp; the ensemble's serial_ensemble_backend.hpp
// includes it directly. The kernels take it as it is: its owner, a decoder, has
// checked the graph, the channel, the orders and the syndromes. A new field
// needs a default that leaves existing callers unchanged, and a check of its
// range where the owner takes the value.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BATCH_INPUT_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BATCH_INPUT_HPP

#include "node_lane_vocabulary.hpp"
#include "../../shared/bp_fixed_point.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd {

template <typename Scalar>
class HorizontalSpanFinaliser;

// Non-owning, row-major input view. All members must be horizontal checkwise
// schedules. member_orders is [member][check] with member_order_stride entries
// between members; syndromes is [shot][check] with syndrome_stride bytes
// between shots. The channel prior is shared by every shot, matching the
// SerialScheduleEnsemble object contract.
//
// Scalar type. `Scalar` is float, double or int16_t; the ensemble instantiates
// the route at its own precision and the instantiations share every line
// of validation, partitioning, seeding and accounting.
template <typename Scalar>
struct HorizontalBatchInput {
    int check_count = 0;
    int bit_count = 0;
    int edge_count = 0;
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    // Optional: the CSC of the same matrix, which the members' convergence
    // test folds their decisions through (bp/cpu/support/decision_parity.hpp).
    // It must describe exactly these rows; nullptr keeps the row gather.
    const int* csc_ptr = nullptr;
    const int* csc_ind = nullptr;

    const Scalar* channel_llrs = nullptr;
    // Eligibility is independent of literal syndrome classification. Owners
    // cache this from accepted channel evidence before integer quantisation.
    // -1 derives once at a raw entry; owners pass 0/1 from unquantised priors.
    std::int8_t allow_zero_syndrome_shortcut = -1;
    const uint8_t* syndromes = nullptr;
    size_t shot_count = 0;
    size_t syndrome_stride = 0;

    // Optional bit-packed syndrome rows: row r of shot s is bit (r & 7) of
    // byte (r >> 3), little-endian (numpy.packbits(bits, bitorder='little')
    // per shot); `syndrome_packed_stride` is in bytes and must be at least
    // ceil(check_count / 8); bits above check_count and bytes beyond
    // bytes_per_shot are unspecified and ignored. nullptr (the normal case)
    // runs the byte path; the driver does not pack on the
    // caller's behalf (see resolve_packed_syndromes()), so this exists for
    // callers that already hold packed bits (the Sinter b8 path via
    // SerialScheduleEnsemble::batch_decode's `packed_syndromes`). The byte
    // array stays authoritative and is what the scalar oracle reads.
    const uint8_t* syndromes_packed = nullptr;
    size_t syndrome_packed_stride = 0;

    // Optional zero-syndrome classification for these `shot_count` shots: one
    // byte per shot, 1 when at least one check is set, in the caller's shot
    // order (a chunk's base is the caller's own offset into it). A caller that
    // already walked the rows (the ensemble validates every batch at its
    // boundary and classifies there, in the same pass) hands
    // the answer over, which is the one-scan rule
    // the ensemble's route matrix asserts. nullptr (every raw-ABI caller and
    // every parity suite) makes the driver classify the chunk itself. The
    // answer must agree with the byte rows: it is the byte rows' answer,
    // computed once.
    const uint8_t* shot_is_nonzero = nullptr;

    const int* member_orders = nullptr;
    int member_count = 0;
    size_t member_order_stride = 0;

    // Optional R = 2 commuting-row pair plan of the orders above: "the same
    // permutation, with the adjacent steps that provably commute marked as one
    // fused step". member_pair_plan is [member][2 * step] with
    // member_pair_plan_stride ints between members; member m's plan is the
    // 2 * member_pair_steps[m] entries starting at m * stride, holding row ids
    // (not positions): entry 2*s is the step's first row and entry 2*s + 1 is
    // its second row, or -1 for a lone row. Concatenating the steps must
    // reproduce that member's row of member_orders exactly (the plan may not
    // reorder anything) and the two rows of a fused step must share no bit;
    // bp::build_serial_row_pair_plan() keeps both rules. A step count of zero
    // is the per-member opt-out: that member keeps the plain row loop and its
    // plan row is never read. Null means no plan for any member; the arrays
    // never alter the arithmetic, only the interleaving, so plan on/off is a
    // parity axis. Plain int arrays for the ISA-neutral layout rule.
    //
    // The plan is advisory: a backend may execute every step as a lone row and
    // still be byte-exact, because the plan groups adjacent commuting rows and
    // never reorders them. The scalar kernel runs it; the AVX2 and AVX-512
    // kernels decline it for the size of their code (see the note at their
    // row loops), which is exactly why the parity suites compare a fused
    // scalar oracle against an unfused vector answer.
    const int* member_pair_plan = nullptr;
    const int* member_pair_steps = nullptr;
    // At least 2 * check_count (step counts differ per member).
    size_t member_pair_plan_stride = 0;

    // Member processing order (not a member's own permutation): optional
    // permutation of [0, member_count) giving the sequence in which a
    // member-major backend visits one shot's members; nullptr is identity.
    // Published state is invariant under it (`iterations`/`converged` are written at
    // each member's true index; the K-th smallest convergence round is a
    // property of the set); what changes is the work past the cutoff. Every
    // backend in a parity comparison must be handed the same contents, because
    // non-candidate `iterations` legitimately differ between orders.
    const int* member_processing_order = nullptr;

    // Canonical complete-round ensemble boundary: once the K-th earliest
    // convergence round is known for a shot, later members still execute that
    // whole round (same-round overshoot is admitted) but no later one; earlier
    // members may have run past the eventual bound (a monotone upper-bound
    // optimisation, not synchronised round-major work). In [1, member_count].
    int correction_limit = 1;
    int max_iterations = 0;
    // Lanes per tile this call is priced and executed at, in shots. Zero
    // (what every raw-ABI caller passes) means the process-selected width
    // (horizontal_selected_vector_width()). A caller that prices its own call
    // states the width it priced here (see horizontal_resolve_vector_width),
    // and the driver runs the object of that width, so the priced width and
    // the executed one cannot disagree. A width with no compiled object falls
    // back to the one this build has: width is never a capability decline.
    size_t vector_width = 0;
    // At an integer Scalar these three carry quantised steps of the message
    // format rather than LLR values: `min_sum_offset` and `min_sum_clamp` are
    // `round(x * 2^frac_bits)` and keep their "zero disables" meaning, while
    // `min_sum_normalization` has no int16 spelling at all and must be left
    // at one (the scale travels in `fixed_point.normalization_q15`).
    Scalar min_sum_offset = Scalar{0};
    Scalar min_sum_normalization = Scalar{1};
    Scalar min_sum_clamp = Scalar{0};

    // Int lanes only: the message Q-format and its Q0.15 normalisation scale
    // (bp/shared/bp_fixed_point.hpp). The f32 and f64 objects never read
    // it, so its presence on their input view is inert.
    FixedPointPlan fixed_point{};

    // Detailed telemetry is off by default; backend kind and vector width are
    // populated unconditionally.
    bool collect_statistics = false;

    // Sizes the reusable worker pool only (zero means one worker); tiles are
    // arithmetically independent, so it cannot change a result.
    int thread_count = 1;

    // One cross-shot worker's hot lane state in bytes, which decides whether
    // the team may use SMT siblings (ensemble_simd::horizontal_resolve_
    // available_threads); zero keeps one worker per physical core. The owner
    // passes the value its own partition decisions read, so the driver's team
    // and the owner's clone pool agree.
    size_t worker_hot_bytes = 0;

    // kSchedule* (node_lane_vocabulary.hpp): tile order and refill. Neither changes a published
    // field. Recorded in parity-dump provenance.
    uint32_t schedule_flags = kScheduleFlagsPackedRefill;

    // Optional tile-local finaliser; see HorizontalSpanFinaliser, declared
    // with the ensemble's cross-shot boundary (serial_ensemble_backend.hpp),
    // for the
    // contract and for what installing one does to the output block. nullptr
    // (every raw-ABI caller, every parity suite) keeps the dense chunk-indexed
    // block and the caller's own second pass.
    HorizontalSpanFinaliser<Scalar>* span_finaliser = nullptr;

    // Optional, for the int16 node-lane iterations of a path team's path (sector passing): the shot no longer needs
    // the path once `*cutoff < cutoff_path`. An iteration reads it before each tile and returns there, unfinished:
    // the caller makes the same test after it and abandons the path. nullptr runs every tile.
    const std::atomic<int>* cutoff = nullptr;
    int cutoff_path = 0;
};

using HorizontalBatchInputF32 = HorizontalBatchInput<float>;
using HorizontalBatchInputF64 = HorizontalBatchInput<double>;
// The opt-in fixed-point message store. Same view, same validation, same
// driver; only the lane value type and the arithmetic it selects differ.
using HorizontalBatchInputI16 = HorizontalBatchInput<std::int16_t>;

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_BATCH_INPUT_HPP
