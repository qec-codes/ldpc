// Internal sector kernel records and bodies, shared by the owner and the
// explicit task-shape instantiations. Keep layouts and device arithmetic here;
// launch selection and resource queries stay in sector_decoder.cu. Each heavy
// specialisation has one definition, with an external host launch stub; its
// body rejects instantiation unless the shared census lists that exact entry.
#pragma once
#include "../../bp/shared/bp_numerics.hpp"
#include "../../core/gpu/logical_projection.cuh"
#include "../shared/sector_commit_votes.hpp"
#include "../shared/sector_numerics.hpp"
#include "../shared/sector_pass_plan.hpp"
#include "../shared/sector_phi.hpp"
#include "../shared/sector_phi_table.hpp"
#include "../shared/sector_quantization.hpp"
#include "../shared/sector_reweight_plan.hpp"
#include "../shared/sector_vertical_cache.hpp"
#include "../shared/sector_projection.hpp"
#include "sector_tiles.hpp"
#include "sector_task_group.cuh"
#include "sector_visit_history.cuh"
#include "sector_decoder.hpp"
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <limits>

namespace ldpc::gpu::sector_kernels {
using sector_detail::RowTile;
using sector_detail::TileRow;
using sector_detail::ColumnTile;
constexpr unsigned warp_mask = 0xffffffffU;
__device__ inline int lane_index() { return int(threadIdx.x); }
// A row of parent decisions holds parent j at bit j & 31 of word j >> 5; the bits past the last parent are clear.
__host__ __device__ constexpr std::size_t row_words(int parents) { return (std::size_t(parents) + 31) >> 5; }
struct BitRow {
    const unsigned *words;
    __device__ std::uint8_t operator[](int j) const { return std::uint8_t(words[j >> 5] >> (j & 31) & 1U); }
};
// The first part of a residual frame: a byte a projection group and one for the forest's boundary, in whole words.
__host__ __device__ constexpr std::size_t group_bytes(int groups) { return (std::size_t(groups) + 4) & ~std::size_t(3); }
// RowTiles on the device.
struct RowTileView {
    const std::size_t *ptr{};
    const RowTile *tiles{};
    const TileRow *rows{};
    const std::uint16_t *places{};
};
// What a parent's message of a fixed-marginal visit needs of its group: the group, one-based and signed (a group's only
// parent negative, a parent in none 0), and the others' share of the group, phi(|excluded XOR|) with its sign.
template <class Real> struct GroupTerm {
    int item;
    Real exclusion;
};
// A parent and its lambda.
template <class Real> struct Slot {
    int parent;
    Real prior;
};
template <class Real> struct Graph {
    int rows{}, columns{}, edges{}, original_columns{}, row_xor_count{};
    const sector_detail::SectorRewritePlan::RowXor *row_xors{};
    const int *csc_ptr{}, *csc_edge{}, *csc_row{};
    const int *ptr{}, *ind{}, *detectors{}, *groups{}, *parents{}, *orders{};
    // The original sector rows, for the factorised proof: a group's rows proof_ind[proof_ptr[a] .. proof_ptr[a + 1]) and
    // each row's detector. They are the local ones unless a rewrite is active, which uploads them beside those.
    int proof_rows{};
    const int *proof_ptr{}, *proof_ind{}, *proof_detectors{};
    // Exact stores phi(|excluded XOR|); MinSum stores its magnitude.
    const Real *alpha0{}, *exclusion{};
    const std::uint8_t *exclusion_negative{};
    const std::size_t *order_ptr{};
    const std::uint8_t *vertical{};
    RowTileView row_tiles{};
    const GroupTerm<Real> *group_terms{};  // [parents]
    // Degree-two factors form a prefix, followed by stable degree buckets.
    const int *factor_order{};
    int pair_factors{};
    // The factors' parents 32 factors at a time, k-th parents side by side, so a warp's lanes walk their factors on
    // adjacent words: factor f's k-th parent sits in slot (slot_ptr[f] >> 1) + 32 k. Factors whose sizes would leave
    // many of those slots empty hold theirs in a row, k apart, and set the low bit of slot_ptr. outside: the parents in
    // no group [outsiders].
    const int *slot_ptr{}, *outside{};
    const Slot<Real> *slots{};
    int outsiders{};
    const ColumnTile *column_tiles{};
    const std::size_t *column_tile_ptr{};
};
// A path's priors, cavities and publications share its binary scale. Publications
// store negative magnitudes in ones' complement so both signs of zero survive
// the conversion to physical units for pricing. Priors and cavities use signed codes.
template <class Real, class Q = std::int8_t, class Table = sector_detail::SectorPhiTable>
struct CodeInterface {
    const Table *table{};
    const Q *lambda{};                   // lambda_q [parents]
    const Q *alpha0[2]{};                // the marginal's codes Q_f(alpha0) [local columns]
    const Q *exclusion[2]{};             // min-sum: the others' minimum magnitude [parents]
    const std::int32_t *excl_phi[2]{};   // exact: the others' Phi sum [parents]
    const std::uint8_t *negative[2]{};   // the others' sign parity (exact: bit 1, a zero among them)
    Real cap{}, scale{}, step{};         // C 2^-f, 2^f and 2^-f

    __host__ __device__ static constexpr Q encode(int magnitude, unsigned negative) {
        return Q(negative ? ~magnitude : magnitude);
    }
    __host__ __device__ static constexpr int value(Q raw) {
        return int(raw) + int(raw < 0);
    }
    __host__ __device__ static constexpr Real physical(Q raw, Real step) {
        const Real magnitude = Real(raw < 0 ? ~int(raw) : int(raw)) * step;
        return raw < 0 ? -magnitude : magnitude;
    }
    __device__ Q inverse(int sum, unsigned negative) const {
        return encode(table->inv(sum), negative);
    }
};
template <class Real> struct Plan {
    Graph<Real> sector[2];
    int detectors{}, parents{}, inputs{}, observables{}, groups{}, paths{};
    const double *lambda{};  // [parents], and under SectorOptions::commit_votes the parents' commit_words behind them
    const Real *prior{};  // lambda in the interface's precision
    const int *obs_ptr{}, *obs_ind{}, *original{};
    const std::uint8_t *shift{}, *logical_shift{}, *fixed{};
    const int *tree_parents{}, *tree_edges{}, *closed_roots{};  // the forest, and the roots of its closed components
    int closed_components{}, canonical{}, correction_limit{}, checkpoints{};
    const int *last_checkpoint{};
    const SectorPassPlan::Visit *schedule{};
    const std::size_t *schedule_ptr{};
    Real cap{}, offset{}, normalization{}, bound{};  // bound: a check message's, the cap or a lower clamp
    int check_interval{};
    std::size_t cache_rows{}, saved_codes{};
    // first_path selects the first valid path; prefix: this launch runs a shot's
    // paths one at a time (prefix_launch).
    bool warm{}, first_valid{}, first_path{}, negative{}, exact{}, prefix{};
    // Integer evidence sums codes in int32: degree x storage cap < 2^24 on every local column.
    bool integer_evidence{};
    // arrival_cutoff under correction_limit, admitted in path order, as the CPU does: after the join a path's
    // candidate (its convergence or the terminal repair latched as kArrivalRepair) competes iff fewer than K
    // lower paths converged; conv_count's first entry of a shot counts the converged paths (the raced flag), and a
    // path stops once K lower paths converged.
    bool arrival{};
    sector_detail::Quantization<std::int16_t> q16;
    sector_detail::Quantization<std::int8_t> q8;
    const sector_detail::SectorPathNumerics<Real>* path_numerics{};
    const CodeInterface<Real> *code{};  // [paths]: the int8 paths' interfaces
    // proof = logical_sector: the sector s the observables factor through (-1 otherwise) and, per group of s,
    // its canonical-lift entry: cheapest member << 1 | the parity of f0 = [lambda < 0] over the group
    // (SectorModel::canonical_lift).
    int proof_sector{-1};
    const int *proof_lift{};
    // The first-stage repair (SectorDecoder::first_stage_repair, proof = logical_sector): each path that proved
    // nothing at checkpoint 0 saves the proof sector's posterior there, and a shot no path's BP proved repairs
    // those states too. Pricing uses the saved companion publications of the soft paths in path order.
    bool first_stage{}, priced{};
    std::uint8_t feedback_bytes{};  // Widest interface value, shared by all paths.
    bool joint{};  // the joint repair (sector_joint.cuh) compares the ends of a launch's shots
    int soft_count{};
    int cavity_stride{};  // The entries of a cavity frame: the parents, or a sector's slots where they are more.
    // The votes that end a shot's paths (SectorOptions::commit_votes), negative where they have to be a lead, in a launch
    // whose repair and selection count them (voted_paths); 0 in any other.
    int votes{};
    const int *soft_index{};  // Dense publication slot per soft path, -1 for a hard path.
    __device__ const std::uint64_t *commit_words() const { return reinterpret_cast<const std::uint64_t *>(lambda + parents); }
};
// A residual frame: group_bytes for the groups' parities, then a byte a row of a proof, which holds the original rows of
// both sectors or the local rows of one.
template <class Real> __host__ __device__ std::size_t residual_bytes(const Plan<Real> &p) {
    const int original = p.sector[0].proof_rows + p.sector[1].proof_rows;
    const int local = p.sector[0].rows < p.sector[1].rows ? p.sector[1].rows : p.sector[0].rows;
    return group_bytes(p.groups) + group_bytes(original < local ? local : original);
}
template <class Real> struct Storage {
    void *posterior[2]{}, *messages[2]{}, *row_cache{}, *saved_messages{};
    std::uint8_t *dirty_rows{};
    std::uint8_t *publication[2]{};
    std::uint8_t *cavity{};
    // A row of parent decisions a slot, row_words(parents) words each: the checkpoint's thresholds, the incumbent and
    // the lift. The residual frame holds residual_bytes(plan) bytes.
    unsigned *threshold{}, *best{}, *lift{};
    std::uint8_t *residual{}, *local_target[2]{};
    SectorResult *results{};
    double *cavity_phi{}, *prefix{};
    int *repair_count{};
    // Concurrent first-valid paths: each shot's lowest proved path so far.
    int *lowest_valid{};
    // correction_limit: each (shot, path)'s convergence checkpoint (INT_MAX: none) and, per shot, how many
    // paths converged by each checkpoint [shot][checkpoint].
    int *path_conv{}, *conv_count{};
    // Plan::first_stage, per (shot, path): the proof sector's checkpoint-0 posterior (under a floating
    // round-minimum history its history frame, with the final posterior in `stage0_final`), the other sector's
    // checkpoint-0 publication on every parent (priced), whether the state was saved, and the price of the
    // slot's repaired candidate. `stage0_select` is set on the first-stage repair batch's view only.
    void *stage0_post{}, *stage0_final{};
    Real *stage0_pub{};
    std::uint8_t *stage0_saved{};
    const std::uint8_t *stage0_select{};
    double *price{};
    // llr_history = round_minimum (floating local state): per (slot, sector), the latest visit's signed minimum of
    // its posterior over its completed iterations (decoders/core/llr_history.hpp), which every repair reads.
    Real *history[2]{};
};
// Only segmented entrypoints receive this state; Plan/Storage and the
// whole-trajectory kernel arguments keep their own layout.
struct SegmentState {
    enum : unsigned { Initialized = 1U, Done = 2U, Pending = 4U,
                      PathValid = 8U,
                      Known0 = 32U, Satisfied0 = 128U, Attempted0 = 512U };
    std::size_t *cursor{};
    unsigned *flags{};
    std::uint8_t *hard[2]{};
    const std::uint8_t *correction[2]{}, *satisfied[2]{}, *active[2]{};
};
// The slots a launch has left to run (list_live_slots), and the next of them to take: one word each, on cache lines of
// their own, ahead of the list.
struct SlotList {
    static constexpr std::size_t kHeader = 64;
    unsigned *words{};
    __host__ __device__ unsigned *next() const { return words; }
    __host__ __device__ unsigned *count() const { return words + kHeader / 2; }
    __host__ __device__ unsigned *slots() const { return words + kHeader; }
};
struct TypedLocalStorage {
    void *posterior[2]{}, *messages[2]{}, *row_cache{}, *saved_messages{};
};
template <class Real> struct MixedStorage {
    Storage<Real> common;
    TypedLocalStorage typed[3];
    const std::uint8_t *path_types{};
    const int *path_type_indices{};
    int paths_per_type[3]{};
    std::size_t messages_stride[2]{};
    std::size_t row_cache_stride{}, saved_stride{};
};

// CUDA operations instantiate the same expression tree as CPU PhiLanes.
struct PhiOps {
    using v = float;
    using mask = unsigned;
    __device__ static v set(float x) { return x; }
    __device__ static v mul(v a, v b) { return __fmul_rn(a, b); }
    __device__ static v add(v a, v b) { return __fadd_rn(a, b); }
    __device__ static v sub(v a, v b) { return __fsub_rn(a, b); }
    __device__ static v div(v a, v b) { return __fdiv_rn(a, b); }
    __device__ static v fma(v a, v b, v c) { return __fmaf_rn(a, b, c); }
    __device__ static v vmin(v a, v b) { return a < b ? a : b; }
    __device__ static v vmax(v a, v b) { return a < b ? b : a; }
    __device__ static v nearest(v a) { return rintf(a); }
    __device__ static v pow2(v a) { return __uint_as_float(unsigned(int(a) + 127) << 23); }
    __device__ static v exponent(v a) { return float(int((__float_as_uint(a) >> 23) & 255) - 126); }
    __device__ static v mantissa(v a) {
        return __uint_as_float((__float_as_uint(a) & 0x807fffffU) | 0x3f000000U);
    }
    __device__ static mask lt(v a, v b) { return a < b; }
    __device__ static v blend(mask m, v a, v b) { return m ? b : a; }
};
// The Exact interface under exact_math = lane (float32 owners only) has its own
// kernel instances, keyed by this value past the public rules, so the double
// route's instances never carry its arithmetic and the lane's carry no FP64.
inline constexpr auto ExactLaneInterface = SectorInterfaceRule::ExactLaneInternal;

// The owner prices the widest eligible task. Each kernel chooses at compile time.
__host__ __device__ constexpr bool publishes_by_parent(bool exchange, bool lane, bool waves, bool capture,
                                                       bool per_path_numeric, bool preempt, int width) {
    return exchange && lane && waves && !capture && !per_path_numeric && !preempt && width >= 128;
}

// A float lane task can reconstruct the installation's exact sums when it publishes.
// The owner uses the same rule to reserve stored sums only for launches that read them.
__host__ __device__ constexpr bool rebuilds_exact_sums(bool exchange, bool waves, bool capture,
                                                       bool resumable, bool preempt, int width) {
    return width < 512 && !preempt && (exchange || (!resumable && waves && !capture));
}

// The consuming visits' exact phi and its prefix/suffix sums: libm phi in
// double (exact_math = double), or the shared float polynomial with float sums
// (lane), the CPU lane route's arithmetic.
template <bool Lane> using ExactSum = std::conditional_t<Lane, float, double>;
template <bool Lane, typename V> __device__ ExactSum<Lane> exact_phi(V magnitude) {
    if constexpr (Lane) return sector_detail::Phi<PhiOps>::phi(magnitude);
    else return sector_detail::phi_of(double(magnitude));
}
template <class Real> __device__ Real add_rn(Real a, Real b) {
    if constexpr (std::is_same_v<Real, float>) return __fadd_rn(a, b);
    else return __dadd_rn(a, b);
}
template <class Real> __device__ Real sub_rn(Real a, Real b) {
    if constexpr (std::is_same_v<Real, float>) return __fsub_rn(a, b);
    else return __dsub_rn(a, b);
}
template <class Real> __device__ Real mul_rn(Real a, Real b) {
    if constexpr (std::is_same_v<Real, float>) return __fmul_rn(a, b);
    else return __dmul_rn(a, b);
}
template <class Real> __device__ Real vmin(Real a, Real b) { return fmin(a, b); }
template <class Real> __device__ Real vmax(Real a, Real b) { return fmax(a, b); }
template <class Real> __device__ Real clip(Real a, Real cap) { return vmin(vmax(a, -cap), cap); }
// A magnitude passes an offset of 0 and a normalisation of 1 unchanged.
template <class Real> __device__ Real transform(Real a, const Plan<Real> &p, Real normalization) {
    return vmin(mul_rn(vmax(sub_rn(a, p.offset), Real(0)), normalization), p.bound);
}
template <auto Kernel> inline constexpr bool listed_kernel = false;
#include "kernels/sector_device.inc"
#ifndef LDPC_SECTOR_HISTORY_BODY
#include "kernels/sector_instantiations.inc"
#endif
#if !defined(LDPC_SECTOR_THREADS) || defined(LDPC_SECTOR_HISTORY_BODY)
#ifdef LDPC_SECTOR_HISTORY_BODY
#define LDPC_SECTOR_HISTORY_INSTANTIATION
#include "kernels/sector_trajectory_body.inc"
#ifndef LDPC_SECTOR_THREADS
#include "kernels/sector_gather_repair_body.inc"
#include "kernels/sector_prepare_repair_body.inc"
#include "kernels/sector_prepare_segmented_repair_body.inc"
#endif
#undef LDPC_SECTOR_HISTORY_INSTANTIATION
#endif
#include "kernels/sector_history_entries.inc"
#include "kernels/sector_history_instantiations.inc"
#include "kernels/sector_mixed_history_entries.inc"
#include "kernels/sector_mixed_history_instantiations.inc"
#endif
} // namespace ldpc::gpu::sector_kernels
