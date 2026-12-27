// shared/sector_options.hpp
//
// The options of the sector-passing decoder, and the one place that checks them
// (`validate_sector_options`). The decoder splits an undecomposed detector
// error model into two compact matrices, one a sector, joined by the error
// mechanisms that touch both.
//
// - Each enumerator selects a tested recurrence. There is no option without
//   effect.
// - A combination that the decoder does not implement is refused before a
//   decoder exists.
// - A setting that the resolved pass plan would ignore is refused at any value
//   but its default: for example warm visits without an exchange, repair rows
//   where no row repair runs, or solver options that no solver reads.
//
// These options are apart from those of the serial ensembles. A path here owns
// both local decoders and the interface between them; a member of an ensemble
// is one schedule over one matrix.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_OPTIONS_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_OPTIONS_HPP

#include "../../../core/error.hpp"
#include "../../core/llr_history.hpp"
#include "../../../runtime/backend_registry.hpp"
#include "../../../utils/axis_layering.hpp"
#include "../../ensemble/serial_ensemble_options.hpp"
#include "../../lsd/lsd_options.hpp"
#include "../../osd/osd_options.hpp"
#include "sector_quantization.hpp"

#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace ldpc {

class SectorModel;

// The local SISO schedule axis used on both sector matrices.
//   Horizontal: serial checkwise (layered) min-sum, rows in the path's order.
//   Vertical:   serial bitwise min-sum, columns in the path's order, with an
//               exact lazily-refreshed per-row (min1, min2, parity) summary.
//   Flooding:   flooding min-sum: every check updates from the posteriors as
//               they stood at the iteration's start (simd/sector_kernels.inc,
//               flooding_iteration). A flooding iteration has no order, so the axis
//               runs one path, through `axis` only (path_axes and explicit
//               axes refuse it), without layered or explicit orders, on the
//               CPU only.
enum class SectorAxis : std::uint8_t { Horizontal, Vertical, Flooding };

// Execution only: reuse ordered conflict waves. Off is the native default; the CUDA
// sector binding resolves an omitted mode by its own gate.
enum class SectorNodeLaneMode : std::uint8_t { Off, Force };

// FixedMarginals exchanges without feedback: every visit reuses
// the original rule-specific marginal, while local warm messages may persist.
// HardReweight exchanges hard rows instead of soft messages: a consuming visit
// installs the path's own cycle-0 marginal lowered by the hard-reweight rules
// (shared/sector_reweight_plan.hpp) of the opposite sector's latest certified
// group row: its local proof, else its counted order-0 projected repair
// (once per source visit), else none. No visit of the path publishes.
// It refuses per-path visit records and intervisit repair; windows admit it,
// and the CUDA owner keeps floating local state on every path.
enum class SectorPriorPolicy : std::uint8_t { Feedback, FixedMarginals, HardReweight };


// Which sector a serial cycle visits first. `Alternate` gives even paths
// X-first and odd paths Z-first, providing both visit orders in one cohort.
enum class SectorDirection : std::uint8_t { XFirst, ZFirst, Alternate, LogicalSupport };


// The projection-factor (parent <-> group) message rule.
//   Exact:  the exact binary-parity (boxplus) rule, with prefix / suffix
//           exclusions, in double or float lanes (`exact_math`): exact
//           initial marginals.
//   MinSum: the distinct O(d) min-sum approximation of the same factor,
//           vectorised across lanes. Its initial sector priors are not exact
//           XOR marginals; it is a rule of its own.
// ExactLaneInternal is an internal lane rule (the CUDA Exact interface's lane kernels); it is named so that
// CUDA 13.0's kernel stubs can spell the template argument. No binding or option accepts it.
enum class SectorInterfaceRule : std::uint8_t { Exact, MinSum, ExactLaneInternal = 3 };

// The arithmetic of the exact projection factor on the visits that consume a
// publication: the Exact aggregate and extrinsic (cycle 0 reads prepared
// tables on either setting).
//   Double: phi through libm in double, per lane, with double prefix/suffix
//           exclusion sums: the reference route.
//   Lane:   the float lane phi of simd/sector_phi.inc (the cycle-0 kernel's
//           polynomial) with prefix/suffix sums of positive float phis, the
//           zero count and the sign parity as lane masks, across the selected
//           kernel's lanes. A different rounding of the same rule:
//           float32 only, llr_cap <= 60
//           (the polynomial's range; wider caps bind the direct boxplus
//           route), the Exact interface, and a schedule in
//           which some visit consumes a publication.
//   Auto:   the default, resolved by the precision (sector_exact_lane): Lane
//           wherever it applies, Double elsewhere. Double and Lane are
//           native fields; no Python or plan keyword names them.
enum class SectorExactMath : std::uint8_t { Double, Lane, Auto };

// What happens when no BP-only candidate proves the original syndrome.
//   None:      report Unresolved (the "no fallback" configuration).
//   SectorLsd: order-0 LSD on each locally-unsatisfied sector's own compact
//              matrix from that sector's posterior, then the common lift and
//              the original-syndrome proof. This is the family's primary
//              terminal repair and never touches the full matrix.
//   SectorOsd: the same with the order-0 ordered-statistics solver.
enum class SectorRepair : std::uint8_t { None, SectorLsd, SectorOsd };

// Optional failed-only projected LSD/OSD repair of every visit, solved from that sector's local
// posterior. A successful solve replaces the sector's hard decisions until its next visit; they feed the
// checkpoint lift and its original-syndrome proof, early stop and terminal reuse; they never enter a
// message, prior, cavity or publication.
// A repaired path almost always proves, so more than one path needs cost or complete-round selection.
enum class SectorIntervisitRepair : std::uint8_t { Off, EveryVisit };

// An optional fallback on the full parent matrix, off unless the caller asks
// for it. It runs outside the sector method and has a counter of its own,
// `full_fallbacks`.
//   None:    never.
//   FullLsd: order-0 LSD on the full (detectors x parents) matrix from the
//            combined parent beliefs, only after the sector route,
//            including its own repair, has returned Unresolved.
//   FullOsd: order-0 OSD on the same matrix, from the same beliefs, at the same point.
enum class SectorFallback : std::uint8_t { None, FullLsd, FullOsd };

// What a proven candidate certifies.
//   Syndrome:      the whole original syndrome.
//   LogicalSector: also the rows of the one sector s the observables factor through (L = Lbar A_s,
//                  H_s = Hbar_s A_s, so L f = Lbar u_s for every f). At each checkpoint a lane whose
//                  thresholded beliefs satisfy s's original rows, or whose sector s is locally satisfied
//                  after a visit consuming the other sector's publication, gains a tier-2 candidate: the
//                  canonical lift of its u_s (SectorModel::canonical_lift), ranked after every whole-syndrome
//                  (tier-1) proof and, within tier 2, by sum_{u_a = 1} alpha0_{s,a} in double. Every stop
//                  and the selection read either tier; candidate repair solves sector s only.
enum class SectorProof : std::uint8_t { Syndrome, LogicalSector };

// Result route per shot, published beside every answer. `Unresolved` marks a
// shot without a proven candidate, which counts as a failure.
enum class SectorRoute : std::uint8_t {
    ZeroSyndrome,   // the all-zero syndrome: f = 0 without any BP
    Threshold,      // combined parent beliefs thresholded and proven
    Lift,           // locally valid hard decisions lifted to a proven parent
    SectorRepair,   // a terminal LSD/OSD lift, or a lift reading a current intervisit solve
    FullFallback,   // the requested full-matrix LSD or OSD fallback
    Unresolved,     // budget exhausted without a proven candidate
};

// The count an absent `message_frac_bits` resolves to, per precision: the
// shared resolver's sector role, the same on either axis (int16 6, int8 1).
// SectorOptions carries the sentinel by default and
// sector_message_frac_bits resolves it, so a caller that names only the format
// gets this count, and the binding parse site stores it for readback. Float is
// 6, the value the validator's float branch accepts; a floating store reads
// none.
constexpr int sector_default_frac_bits(SerialEnsembleMessagePrecision precision) noexcept {
    return precision == SerialEnsembleMessagePrecision::Float ? 6
        : ensemble_simd::default_fractional_bits(
              precision == SerialEnsembleMessagePrecision::Int16 ? 16 : 8,
              BpSchedule::SerialHorizontalCheckwise, ensemble_simd::FractionRole::SectorLocal);
}

// One path's exchange (bound as SectorDecoder's path_prior_policies and
// path_interface_rules, warm and the weight from the scalars): its prior
// policy (Feedback or HardReweight), interface rule, warm visits and
// hard-reweight weight. A path with integer local state keeps the scalar
// fields; a hard path keeps the exact rule, which it does not read.
struct SectorPathExchange {
    SectorPriorPolicy policy = SectorPriorPolicy::Feedback;
    SectorInterfaceRule rule = SectorInterfaceRule::Exact;
    bool warm = true;
    double hard_reweight_weight = 0.75;
    bool operator==(const SectorPathExchange&) const = default;
};

template <typename T>
struct SectorOptions {
    // -- work budget -------------------------------------------------------
    // A pass is one sector visit. The first two visits read their marginals
    // independently; later visits alternate, reading the opposite sector's
    // latest publication.
    int passes = 3;
    // An explicit vector gives one BP iteration limit for each pass.
    // Otherwise split the total for each sector evenly between its
    // visits, assigning the remainder to earlier visits.
    int iterations_per_sector = 5;
    std::vector<int> iterations_per_pass;
    // Check the local syndrome every k iterations and stop a satisfied
    // lane for this pass. Zero spends the full iteration budget.
    int local_check_interval = 1;
    // End a path at the first eligible proof. False keeps later passes
    // eligible for cost selection. A certified unique optimum can end the
    // search of a large CPU batch or of a one-worker call. With two passes the sole checkpoint is final.
    bool stop_at_first_valid = false;
    // A proof may be retained earlier, but early stopping waits until this
    // many visits have consumed an opposite-sector publication. The zero
    // default imposes no feedback-visit minimum.
    int min_feedback_visits = 0;
    // Complete-path ensemble: number of separately advanced paths. Path 0 is
    // identity (the lead colour-block order when layered); path k > 0 uses
    // deterministic seeded row/column permutations and the alternating
    // direction. Paths are a prefix-stable family: path k is the same object
    // for every `paths >= k + 1`.
    int paths = 1;
    // Explicit prepared local orders, indexed [path * 2 + sector]. Empty
    // outer storage retains the shared seeded generator; empty inner orders
    // are valid only for an empty scheduled axis.
    std::vector<std::vector<int>> explicit_orders;
    std::vector<SectorAxis> explicit_axes; // same [path * 2 + sector] indexing
    // Each optional path record gives (passes, iterations_per_sector, first sector).
    // Preparation owns each path's publication metadata.
    std::vector<std::vector<int>> path_visit_options;
    // Opt-in schedule change: order the colour blocks of `layered_colouring`
    // (Auto: DSATUR, or classes that fill the row lanes, utils/lane_colouring.hpp)
    // instead of individual rows/columns. Paths come
    // in pairs: path zero takes the lead block order of utils/axis_orders.hpp,
    // a later even path shuffles whole blocks with the same prefix-stable seed,
    // and each odd path runs its even partner's blocks backwards.
    // Within-block units stay ascending. Small colour spaces may repeat a
    // sector order, so paths is a work budget.
    bool layered = false;
    SerialEnsembleColouringSpec layered_colouring{};
    // Stop the ensemble at the first path (in path order) with a proven
    // candidate; otherwise run every path and keep the lowest-cost proof.
    bool stop_at_first_valid_path = true;
    // The complete-round alternative to the ordered rule above (0 = off). A path
    // converges at the first checkpoint that may stop it (stop_at_first_valid,
    // min_feedback_visits) at or after its first proof; the shot's cutoff is the
    // earliest checkpoint by which this many paths converged. Paths converging at
    // or before it compete on (cost, content, lower path id); later ones are cut
    // there. With fewer converging, every path completes and the proven ones
    // compete. Needs stop_at_first_valid (implied at passes = 2, whose one
    // checkpoint ends the path) and not stop_at_first_valid_path;
    // 1 <= limit <= paths.
    int correction_limit = 0;
    // The arrival cutoff (the ensemble's field name; the binding's member_cutoff = 'arrival'). Under
    // correction_limit = K the candidates are the first K paths to converge instead of those converged by
    // the complete-round cutoff. Accepted and inert without it.
    bool arrival_cutoff = false;
    // The early end of a shot's paths (votes_on_commits says where). A window publishes its committed columns alone.
    // Each path that proves a correction at a checkpoint, and so takes no repair at its end, therefore casts one vote,
    // the commit of its cheapest proof: the detectors (under proof = logical_sector that sector's) and the observables
    // its committed columns flip. A shot ends with the first path k at which `commit_votes` of the paths 0 to k agree
    // with the cheapest proof among them, and the usual selection chooses among those paths, their repairs included.
    // Path numbers alone decide it. 0 runs every path. The window owner names its columns. Without them the decoder
    // publishes its whole correction: a vote is then the class of the proof (what it flips of the observables), and the
    // agreeing paths have to outnumber all others of the paths 0 to k, those without a proof too, by `commit_votes`. A
    // problem without observables has no classes and runs every path.
    int commit_votes = 0;
    std::vector<std::uint8_t> commit_columns;  // [input parents], 1 for a committed column; empty: a whole problem
    std::uint64_t seed = 0x5EC7000000000001ULL;
    // The group price of a repair (a native option, no Python keyword): where the first-stage repair runs under
    // proof = logical_sector, a shot no path's BP proved ranks its repaired candidates by sum_{u_a = 1} abar_a
    // over the proof sector's group bits u = A f, abar the exact group aggregate of clip(lambda_j + nbar_j) and
    // nbar the mean, in path order, of the soft paths' checkpoint-0 publications of the other sector (an integer
    // path's codes dequantised); the cheapest wins, path order on ties (the terminal repairs first). Off ranks
    // them by configuration cost; inert under proof = syndrome. The CUDA owner runs it, with the first-stage
    // repair, under proof = logical_sector on one storage format.
    bool ensemble_b_price = true;
    // The round-minimum local history (SectorDecoder's llr_history='round_minimum'): each visit keeps,
    // per local column and lane, the signed minimum of its posterior over the visit's completed iterations
    // (decoders/core/llr_history.hpp's rule, a tie keeping the held value), reset at every prior install, and
    // every sector repair reads that plane instead of the final posterior.
    LlrHistoryMode llr_history = LlrHistoryMode::Final;

    // -- recurrence ----------------------------------------------------------
    SectorAxis axis = SectorAxis::Horizontal;
    // Empty: every path runs `axis`. Otherwise one axis per complete path (SectorDecoder's path_axes),
    // shared by both sectors and every visit: each axis draws its own generated family and a path takes
    // the entry of its rank among the paths on its axis, so a uniform
    // vector runs `axis`'s orders. It names every path's axis, so `axis` stays horizontal.
    std::vector<SectorAxis> path_axes;
    // Quantise local state. An int8 path also runs its interface on codes of
    // its local format, and so does an int16 path unless
    // sector_int16_codes says otherwise (sector_phi_table.hpp); repair
    // arithmetic remains T.
    SerialEnsembleMessagePrecision message_precision = SerialEnsembleMessagePrecision::Float;
    // The integer store's fractional bits. The default is the store's own width
    // (sector_default_frac_bits: int16 6, int8 1), so a caller that names
    // only the format gets the context rule. A floating store reads none: it
    // accepts the default sentinel or the explicit value 6.
    int message_frac_bits = ensemble_simd::kFractionalBitsFromContext;
    // Empty inherits `message_precision`. Otherwise one local storage type per
    // complete path. Terminal repair remains in T, and so does the parent
    // interface except on an integer path (sector_phi_table.hpp).
    std::vector<SerialEnsembleMessagePrecision> path_message_precisions;
    SectorPriorPolicy prior_policy = SectorPriorPolicy::Feedback;
    // prior_policy = HardReweight only: the targets' blend weight in (0, 1]
    // (SectorDecoder's hard_reweight_weight), and whether a warm consuming
    // visit refolds every column's posterior (dense, a native option)
    // or only the columns whose prior changed since the sector's last install
    // (floating state; int16 state after an install of its initial codes
    // under their headroom, by the change of code; other integer state folds
    // every column either way).
    double hard_reweight_weight = 0.75;
    bool hard_reweight_dense_install = false;
    // Empty: every path takes prior_policy, interface_rule, warm and
    // hard_reweight_weight. Otherwise one record per path.
    std::vector<SectorPathExchange> path_exchanges;
    // LogicalSupport repeats the sole sector through whose group parities
    // all stochastic logical rows factor exactly. Ambiguity uses X first;
    // callers can always request XFirst, ZFirst, or prefix-stable Alternate.
    SectorDirection direction = SectorDirection::LogicalSupport;
    SectorInterfaceRule interface_rule = SectorInterfaceRule::Exact;
    SectorExactMath exact_math = SectorExactMath::Auto;
    // Warm local visits keep the sector's check messages and replace the
    // prior by delta; cold visits restart the local decoder from the new
    // prior with zero messages. False is refused in the no-exchange mode.
    bool warm = true;
    // Symmetric clip of every interface message and every local prior, in
    // LLR units. Finite and positive; also the local message ceiling.
    T llr_cap = static_cast<T>(30);
    // Local min-sum transform (in this order: offset, normalisation,
    // sign, clamp). A zero clamp means the family ceiling `llr_cap` alone.
    T min_sum_offset = static_cast<T>(0);
    T min_sum_normalization = static_cast<T>(1);
    T min_sum_clamp = static_cast<T>(0);
    // Empty inherits the scalar transform. Otherwise one alpha per complete
    // path, fixed across both local sectors and every visit of that path.
    std::vector<T> path_min_sum_normalizations;
    // Empty: a path that keeps the scalar store takes `message_frac_bits`,
    // any other its own format's default (sector_path_message_frac_bits).
    // Otherwise one scale per path; floating entries must use zero while
    // integer entries keep their own valid band.
    std::vector<int> path_message_frac_bits;

    // -- terminal stages -----------------------------------------------------
    // A sector LSD/OSD repair solves each locally
    // unsatisfied sector's compact local matrix from that sector's local
    // posterior, then the common lift and the original-syndrome proof; the
    // full-matrix solve is the explicit `fallback`.
    SectorRepair repair = SectorRepair::SectorLsd;
    // Options of every order-0 solver the family builds: both sector repair
    // solvers and the full fallback. The family prices its
    // terminal pool itself, so `repair_pool_budget_bytes` stays 0; LSD
    // options with no LSD solver configured are refused.
    LsdOptions<T> lsd{};
    OsdOptions<T> osd{};
    // int16 local state, projected LSD/OSD repair only: add the consuming
    // visit's float prior minus its dequantised code to each dequantised
    // local posterior before the solver orders columns, so priors the
    // quantised grid merges (saturated or sub-step) keep their distinctions.
    // It changes inference and is off by default.
    bool repair_prior_residual = false;
    SectorIntervisitRepair intervisit_repair = SectorIntervisitRepair::Off;
    // The repair of a shot no path proved, under first-valid selection over
    // several paths (sector_row_repair; otherwise each path that proves nothing
    // is repaired as it ends and its candidate competes on cost, under
    // correction_limit until K paths decide the shot, and over several paths a shot no path's BP proved also
    // repairs each path's checkpoint-0 state, the cheapest repair winning on CPU, by the group price (ensemble_b_price) under
    // proof = logical_sector).
    // `failure_aggregate` names the rows built from every
    // path's terminal local posterior, per sector: FirstTwo the L2-normalised
    // mean of paths 0 and 1, Combined the SECS row over every path
    // (alpha0 + 1.5/M sum clip(P - alpha0, +-8)), Both the two, the cheaper
    // candidate kept. A row is one projected repair (a
    // solve per locally failed sector) lifted from the paths' strict-majority
    // thresholds, which are also an unresolved shot's answer.
    SerialEnsembleFailureAggregate failure_aggregate = SerialEnsembleFailureAggregate::Both;
    SectorFallback fallback = SectorFallback::None;
    SectorProof proof = SectorProof::Syndrome;

    // -- execution -------------------------------------------------------------
    // ISA cap for the lane kernels (a cap).
    runtime::CpuSimdBackend backend_cap = runtime::CpuSimdBackend::Avx512;
    // Provenance only (like the ensemble's `seed`): whether the caller named
    // the cap or left it at `auto`. Selection reads `backend_cap` alone; this
    // flag only decides whether the option reports back as 'auto' or by name.
    bool backend_forced = false;
    // Lane width override for tests: 0 = the selected kernel's width.
    int force_lane_width = 0;
    // For the CUDA tests' CPU twins: true runs the CUDA owner's rules on the CPU: no unique-optimum exit, and
    // the first-stage repair (SectorDecoder::first_stage_repair) only under proof = logical_sector on one
    // storage format, where the CUDA owner runs it. Private in Python (`_cuda_twin=True`).
    bool cuda_twin = false;
    // The joint repair (SectorDecoder::joint_repair) of a shot whose paths end with corrections of more than one class. It
    // runs where the first-stage repair does, with a path under hard_reweight, without a prior above one half
    // and with observables that factor through one sector, but not on the CUDA twin nor in a window under
    // proof = logical_sector, which commits one sector alone. Private in Python (`_joint_repair=False` turns it off).
    bool joint_repair = true;
    // Construction authority for a marked model under proof = logical_sector: the enclosing whole model, on
    // whose observables the pass plan certifies the sector the marker names (sector_pass_plan.hpp). CPU and CUDA
    // owners consume this handle at successful construction; their pass plans keep the certified sector. Rebuilding
    // or revalidating their options needs a fresh handle. Private in Python (`_window_proof_model`); null off.
    std::shared_ptr<const SectorModel> window_proof_model;
    // A CUDA execution lever (the device's independent-row node waves). The
    // CPU decoder does not read it: its int16 node-lane visit is adopted by
    // policy (SectorDecoder::node_lane_visit).
    SectorNodeLaneMode node_lane_mode = SectorNodeLaneMode::Off;
    // CPU batch only: compact still-unproven shot IDs after every complete
    // path, filling the next path's tiles. Single shots keep the path team.
    bool path_refill = false;
};

// Whether votes may end a shot's paths (SectorOptions::commit_votes): where the lowest cost selects among several paths
// that all run. kCommitVotes is the number taken by default, in a window and on a whole problem.
inline constexpr int kCommitVotes = 2;
template <typename T>
inline bool votes_on_commits(const SectorOptions<T>& o) noexcept {
    return o.paths > 1 && !o.stop_at_first_valid_path && o.correction_limit == 0 && !o.path_refill;
}

template <typename T>
inline SectorAxis sector_path_axis(const SectorOptions<T>& o, int path, int sector) noexcept {
    if (!o.path_axes.empty()) return o.path_axes[static_cast<std::size_t>(path)];
    return o.explicit_axes.empty() ? o.axis
        : o.explicit_axes[static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector)];
}
// Whether the decoder's one path uses flooding (only `axis` can name it).
template <typename T>
inline bool sector_uses_flooding(const SectorOptions<T>& o) noexcept {
    return o.axis == SectorAxis::Flooding && o.explicit_axes.empty() && o.path_axes.empty();
}
template <typename T>
inline bool sector_uses_vertical(const SectorOptions<T>& o, int sector) noexcept {
    if (o.explicit_axes.empty() && o.path_axes.empty()) return o.axis == SectorAxis::Vertical;
    for (int path = 0; path < o.paths; ++path)
        if (sector_path_axis(o, path, sector) == SectorAxis::Vertical) return true;
    return false;
}
// The exchange path `path` runs: its record, else the scalar fields.
template <typename T>
inline SectorPathExchange sector_path_exchange(const SectorOptions<T>& o, int path) noexcept {
    if (!o.path_exchanges.empty()) return o.path_exchanges[static_cast<std::size_t>(path)];
    return {o.prior_policy, o.interface_rule, o.warm, o.hard_reweight_weight};
}
// An Int16 path runs its parent interface on int16 codes of its own format
// (sector_phi_table.hpp's SectorPhiTable16), except under
// repair_prior_residual or llr_cap above 60, which keep the interface in the
// owner's floating type (the first reads a float prior; the last binds the
// direct boxplus route).
template <typename T>
inline bool sector_int16_codes(const SectorOptions<T>& o) noexcept {
    return !o.repair_prior_residual && o.llr_cap <= static_cast<T>(60);
}
template <typename T>
inline bool sector_uses_hard_reweight(const SectorOptions<T>& o) noexcept {
    if (o.path_exchanges.empty()) return o.prior_policy == SectorPriorPolicy::HardReweight;
    return std::any_of(o.path_exchanges.begin(), o.path_exchanges.end(),
                       [](const SectorPathExchange& e) { return e.policy == SectorPriorPolicy::HardReweight; });
}

namespace sector_detail {
// Which repair a configuration runs: the rows (a shot no path proved, repaired
// once) under first-valid selection over several paths, else the per-path
// repair (each path that proves nothing, as it ends; under correction_limit
// until K paths decide the shot).
template <typename T>
inline bool sector_row_repair(const SectorOptions<T>& o) noexcept {
    return o.repair != SectorRepair::None && o.stop_at_first_valid_path && o.paths > 1;
}
template <typename T>
inline bool sector_per_path_repair(const SectorOptions<T>& o) noexcept {
    return o.repair != SectorRepair::None && !sector_row_repair(o);
}
// The repair a resolved option set runs, as explain() names it: 'none', 'every_path' (the per-path repair),
// 'rows: first_two' (the L2 mean) or 'rows: <rows>, secs'.
template <typename T>
inline std::string sector_repair_form(const SectorOptions<T>& o) {
    if (o.repair == SectorRepair::None) return "none";
    if (!sector_row_repair(o)) return "every_path";
    if (o.failure_aggregate == SerialEnsembleFailureAggregate::FirstTwo) return "rows: first_two";
    return std::string("rows: ") + ensemble_detail::failure_aggregate_name(o.failure_aggregate) + ", secs";
}
// Whether any visit of the resolved pass plan reads the opposite sector's
// publication: the first two visits read the marginals. Explicit per-path
// plans consume when any path does.
template <typename T>
inline bool sector_options_consume_publication(const SectorOptions<T>& o) noexcept {
    if (o.path_visit_options.empty()) return o.passes > 2;
    for (const auto& visit : o.path_visit_options)
        if (visit[0] > 2) return true;
    return false;
}
}  // namespace sector_detail

// Whether the exact interface runs the float lane form: Lane named, or Auto where it applies; a float32
// owner, the exact interface, llr_cap <= 60, a feedback path on the exact rule and some visit consuming a
// publication (complete visit records only); float64 or a wider cap runs Double.
template <typename T>
inline bool sector_exact_lane(const SectorOptions<T>& o) noexcept {
    if (o.exact_math != SectorExactMath::Auto) return o.exact_math == SectorExactMath::Lane;
    if (!std::is_same_v<T, float> || o.interface_rule != SectorInterfaceRule::Exact || o.llr_cap > T(60) ||
        o.prior_policy == SectorPriorPolicy::FixedMarginals)
        return false;
    for (const auto& visit : o.path_visit_options)
        if (visit.size() != 3) return false;
    if (!o.path_exchanges.empty() && o.path_exchanges.size() != static_cast<std::size_t>(o.paths)) return false;
    bool soft_exact = false;
    for (int path = 0; path < o.paths; ++path) {
        const auto e = sector_path_exchange(o, path);
        soft_exact |= e.policy == SectorPriorPolicy::Feedback && e.rule == SectorInterfaceRule::Exact;
    }
    return soft_exact && sector_detail::sector_options_consume_publication(o);
}

namespace sector_detail {
// Whether an LSD option set equals the defaults in everything a solve reads.
template <typename T>
inline bool lsd_options_are_default(const LsdOptions<T>& o) noexcept {
    const LsdOptions<T> d{};
    return o.lsd_order == d.lsd_order && o.bits_per_step == d.bits_per_step &&
           o.candidate_tie_shift == d.candidate_tie_shift &&
           o.small_cluster_enum_max_bits == d.small_cluster_enum_max_bits &&
           o.lsd_refine == d.lsd_refine;
}

// One path of an explicit per-path plan as scalar options: the cohort's
// geometry, per-path lists and first stage cleared, one path, the default
// repair rows. The independent-mode settings (warm, early stop and the lane
// exact math) are judged once against the whole cohort, so a
// two-visit path may share them with a path that consumes publications; the
// copy resets them. The caller sets the path's pass count, per-sector budget and direction.
template <typename T>
SectorOptions<T> sector_single_path_options(const SectorOptions<T>& o) {
    auto local = o;
    local.path_visit_options.clear();
    local.iterations_per_pass.clear();
    local.intervisit_repair = SectorIntervisitRepair::Off;
    local.explicit_orders.clear();
    local.explicit_axes.clear();
    local.path_axes.clear();
    local.path_min_sum_normalizations.clear();
    local.path_message_precisions.clear();
    local.path_message_frac_bits.clear();
    local.path_exchanges.clear();
    local.paths = 1;
    local.commit_votes = 0;
    local.failure_aggregate = SerialEnsembleFailureAggregate::Both;
    local.warm = true;
    local.stop_at_first_valid = false;
    local.exact_math = SectorExactMath::Double;
    return local;
}

// The int8 band: the interface's Inv table takes one step per bucket only
// up to three fractional bits (sector_phi_table.hpp).
inline constexpr int kSectorInt8MaxFracBits = 3;

// An integer store's fraction band; `field` names the keyword in the refusal.
inline void validate_sector_frac_bits(SerialEnsembleMessagePrecision precision, int fraction, const char* field) {
    if (precision == SerialEnsembleMessagePrecision::Int16) {
        ensemble_simd::validate_fixed_point_frac_bits(fraction);
    } else if (fraction < 0 || fraction > kSectorInt8MaxFracBits) {
        LDPC_THROW(std::string("sector: int8 ") + field + " must be in [0, 3] (the int8 interface table)");
    }
}

// Prepared values only: the original scalar/vector options remain unchanged
// for readback. A uniform cohort retains one record and no device path table.
template <typename T> struct SectorPathNumerics {
    T normalization = T(1);
    Quantization<std::int16_t> q16;
    Quantization<std::int8_t> q8;
};

// One store's prepared numerics: the quantisation of an integer store
// (refused when a transform quantises to nothing), none for a floating one.
template <typename T>
SectorPathNumerics<T> sector_path_numerics(const SectorOptions<T>& o, SerialEnsembleMessagePrecision precision,
                                           int fraction, T alpha) {
    SectorPathNumerics<T> p;
    p.normalization = alpha;
    if (precision == SerialEnsembleMessagePrecision::Int16)
        p.q16 = make_quantization<std::int16_t>(fraction, o.llr_cap, o.min_sum_offset, alpha, o.min_sum_clamp);
    if (precision == SerialEnsembleMessagePrecision::Int8)
        p.q8 = make_quantization<std::int8_t>(fraction, o.llr_cap, o.min_sum_offset, alpha, o.min_sum_clamp);
    return p;
}
}  // namespace sector_detail

template <typename T>
inline SerialEnsembleMessagePrecision sector_path_message_precision(
        const SectorOptions<T>& o, int path) noexcept {
    return o.path_message_precisions.empty() ? o.message_precision
        : o.path_message_precisions[static_cast<std::size_t>(path)];
}

// The scalar store's width: its named count, or its format's own when omitted.
template <typename T>
inline int sector_message_frac_bits(const SectorOptions<T>& o) noexcept {
    return o.message_frac_bits == ensemble_simd::kFractionalBitsFromContext
        ? sector_default_frac_bits(o.message_precision) : o.message_frac_bits;
}

// The width one path's local store runs at: its entry in a named per-path
// list; the scalar store's width where the path keeps the scalar store;
// otherwise its own format's default (the scalar count sizes another format,
// and is unread where the scalar store is floating). A floating path has no
// width.
template <typename T>
inline int sector_path_message_frac_bits(const SectorOptions<T>& o, int path) noexcept {
    if (!o.path_message_frac_bits.empty())
        return o.path_message_frac_bits[static_cast<std::size_t>(path)];
    const auto precision = sector_path_message_precision(o, path);
    if (precision == SerialEnsembleMessagePrecision::Float) return 0;
    return precision == o.message_precision ? sector_message_frac_bits(o)
                                            : sector_default_frac_bits(precision);
}

template <typename T>
inline bool sector_uses_mixed_message_precision(const SectorOptions<T>& o) noexcept {
    if (o.path_message_precisions.empty()) return false;
    const auto first = o.path_message_precisions.front();
    return std::any_of(o.path_message_precisions.begin() + 1,
                       o.path_message_precisions.end(),
                       [first](auto value) { return value != first; });
}

// Whether the first-stage repair runs (SectorDecoder::first_stage_repair, the CUDA owner's Plan::first_stage):
// Cost selection or a correction limit with several paths and at least two checkpoints.
// The CUDA owner and its CPU twin also require a proof sector and one local storage format.
template <typename T>
inline bool sector_first_stage_repair(const SectorOptions<T>& o, bool cuda_route, bool proof_sector) noexcept {
    return (!cuda_route || (proof_sector && !sector_uses_mixed_message_precision(o))) && o.paths > 1 &&
           !o.stop_at_first_valid_path && sector_detail::sector_per_path_repair(o) &&
           o.intervisit_repair == SectorIntervisitRepair::Off && sector_detail::sector_options_consume_publication(o);
}

template <typename T>
inline void validate_sector_options(const SectorOptions<T>& o) {
    if (!o.iterations_per_pass.empty() && !o.path_visit_options.empty())
        LDPC_THROW("sector: iterations_per_pass does not combine with path_visit_options (per-path plans carry their own iterations)");
    if (o.correction_limit != 0 && !o.path_visit_options.empty())
        LDPC_THROW("sector: correction_limit does not combine with path_visit_options (per-path visit plans)");
    if (!o.explicit_orders.empty() && (o.paths < 1 ||
        o.explicit_orders.size() != static_cast<std::size_t>(o.paths) * 2U))
        LDPC_THROW("sector: explicit orders require two local orders per path");
    if (!o.explicit_orders.empty() && o.layered)
        LDPC_THROW("sector: explicit orders conflict with layered generation");
    if (o.axis != SectorAxis::Horizontal && o.axis != SectorAxis::Vertical && o.axis != SectorAxis::Flooding)
        LDPC_THROW("sector: invalid axis");
    if (o.axis == SectorAxis::Flooding) {
        // A flooding iteration has no order, so paths would differ only in their numeric recipe.
        if (o.paths != 1)
            LDPC_THROW("sector: axis = flooding runs one path (ensemble_size=1): a flooding iteration has no order to "
                       "generate a cohort from");
        if (o.layered)
            LDPC_THROW("sector: axis = flooding has no order to layer; leave layered at False");
        if (!o.explicit_orders.empty() || !o.explicit_axes.empty() || !o.path_visit_options.empty())
            LDPC_THROW("sector: axis = flooding takes no explicit_orders, explicit_axes or path_visit_options: a "
                       "flooding iteration has no order");
    }
    if (!o.explicit_axes.empty()) {
        if (o.explicit_orders.empty() || o.explicit_axes.size() != o.explicit_orders.size())
            LDPC_THROW("sector: explicit axes require one axis per explicit local order");
        for (auto axis : o.explicit_axes)
            if (axis != SectorAxis::Horizontal && axis != SectorAxis::Vertical)
                LDPC_THROW("sector: invalid explicit axis");
    }
    if (!o.path_axes.empty()) {
        if (o.path_axes.size() != static_cast<std::size_t>(o.paths))
            LDPC_THROW("sector: path_axes requires one axis per path");
        for (auto axis : o.path_axes)
            if (axis != SectorAxis::Horizontal && axis != SectorAxis::Vertical)
                LDPC_THROW("sector: path_axes entries must be horizontal or vertical");
        if (o.axis != SectorAxis::Horizontal)
            LDPC_THROW("sector: path_axes names every path's axis; it does not combine with axis");
        if (!o.explicit_orders.empty() || !o.explicit_axes.empty() || !o.path_visit_options.empty())
            LDPC_THROW("sector: path_axes does not combine with explicit_orders, explicit_axes or path_visit_options");
    }
    if (!o.path_visit_options.empty()) {
        if (o.paths < 1 || o.path_visit_options.size() != static_cast<std::size_t>(o.paths))
            LDPC_THROW("sector: explicit visits require one pass plan per path");
        // Copy cohort geometry once. The recursive
        // validator below sees only the scalar recurrence options.
        auto local = sector_detail::sector_single_path_options(o);
        for (const auto& visit : o.path_visit_options) {
            if (visit.size() != 3 || visit[0] < 2 || visit[1] < 1 || visit[2] < 0 || visit[2] > 1)
                LDPC_THROW("sector: explicit visits require three fields (passes, iterations_per_sector, first), "
                           "positive counts and a valid first sector");
            local.passes = visit[0];
            local.iterations_per_sector = visit[1];
            validate_sector_options(local);
            const int count = local.passes;
            if (local.iterations_per_sector < count / 2 + count % 2)
                LDPC_THROW("sector: total per-sector iteration budget must cover every visit");
        }
    }
    if (o.path_refill && !o.stop_at_first_valid_path)
        LDPC_THROW("sector: path_refill requires stop_at_first_valid_path");
    if (o.prior_policy != SectorPriorPolicy::Feedback && o.prior_policy != SectorPriorPolicy::FixedMarginals &&
        o.prior_policy != SectorPriorPolicy::HardReweight)
        LDPC_THROW("sector: invalid prior_policy");
    if (o.prior_policy == SectorPriorPolicy::FixedMarginals && o.min_feedback_visits != 0)
        LDPC_THROW("sector: fixed_marginals requires min_feedback_visits = 0");
    if (o.message_precision != SerialEnsembleMessagePrecision::Float &&
        o.message_precision != SerialEnsembleMessagePrecision::Int16 &&
        o.message_precision != SerialEnsembleMessagePrecision::Int8)
        LDPC_THROW("sector: invalid message_precision");
    if (o.message_precision != SerialEnsembleMessagePrecision::Float) {
        sector_detail::validate_sector_frac_bits(o.message_precision, sector_message_frac_bits(o),
                                                 "fractional_bits (native message_frac_bits)");
    } else if (o.message_frac_bits != ensemble_simd::kFractionalBitsFromContext && o.message_frac_bits != 6) {
        LDPC_THROW("sector: message_frac_bits requires integer message_precision");
    }
    if (!o.path_message_frac_bits.empty() && o.message_precision == SerialEnsembleMessagePrecision::Float &&
        o.path_message_precisions.empty())
        LDPC_THROW("sector: path_message_frac_bits requires integer message_precision");
    validate_colouring_spec(o.layered_colouring);
    if (!o.layered && !is_default_colouring(o.layered_colouring))
        LDPC_THROW("sector: layered_colouring requires layered=True");
    if (!o.explicit_orders.empty() && !is_default_colouring(o.layered_colouring))
        LDPC_THROW("sector: explicit orders conflict with colouring generation");
    if (o.node_lane_mode != SectorNodeLaneMode::Off && o.node_lane_mode != SectorNodeLaneMode::Force)
        LDPC_THROW("sector: node_lane_mode must be off or force");
    if (o.node_lane_mode == SectorNodeLaneMode::Force && !std::is_same_v<T, float>)
        LDPC_THROW("sector: forced node lanes require float32 MinSum");
    if (o.passes < 2) LDPC_THROW("sector: passes must be >= 2");
    const int visits = o.passes;
    if (o.min_feedback_visits < 0 || (o.path_visit_options.empty() && o.min_feedback_visits > visits - 2))
        LDPC_THROW("sector: min_feedback_visits must fit the number of consuming visits");
    if (o.iterations_per_sector < 1) LDPC_THROW("sector: iterations_per_sector must be >= 1");
    if (!o.iterations_per_pass.empty()) {
        if (o.iterations_per_pass.size() != static_cast<std::size_t>(visits))
            LDPC_THROW("sector: iterations_per_pass requires one entry per visit (passes)");
        if (*std::min_element(o.iterations_per_pass.begin(), o.iterations_per_pass.end()) < 1)
            LDPC_THROW("sector: every iterations_per_pass entry must be >= 1");
    }
    if (o.local_check_interval < 0)
        LDPC_THROW("sector: local_check_interval must be >= 0");
    if (o.paths < 1 || o.paths > 4096)
        LDPC_THROW("sector: paths must be in [1, 4096]");
    if (o.correction_limit != 0) {
        if (o.correction_limit < 1 || o.correction_limit > o.paths)
            LDPC_THROW("sector: correction_limit must be 0 (off) or in [1, paths]");
        if (o.stop_at_first_valid_path)
            LDPC_THROW("sector: correction_limit requires stop_at_first_valid_path = False (it is the "
                       "complete-round alternative to the ordered first-valid-path rule)");
        if (!o.stop_at_first_valid && sector_detail::sector_options_consume_publication(o))
            LDPC_THROW("sector: correction_limit requires stop_at_first_valid = True (a converged path "
                       "stops at its checkpoint)");
    }
    if (!(o.llr_cap > static_cast<T>(0)) || !std::isfinite(static_cast<double>(o.llr_cap)))
        LDPC_THROW("sector: llr_cap must be finite and positive");
    if (!(o.min_sum_offset >= static_cast<T>(0)) ||
        !std::isfinite(static_cast<double>(o.min_sum_offset)))
        LDPC_THROW("sector: min_sum_offset must be finite and >= 0");
    if (!(o.min_sum_normalization > static_cast<T>(0)) ||
        !std::isfinite(static_cast<double>(o.min_sum_normalization)))
        LDPC_THROW("sector: min_sum_normalization must be finite and > 0");
    if (!(o.min_sum_clamp >= static_cast<T>(0)) ||
        !std::isfinite(static_cast<double>(o.min_sum_clamp)))
        LDPC_THROW("sector: min_sum_clamp must be finite and >= 0");
    // `llr_cap` bounds every message after the clamp. A clamp above it changes
    // nothing and is refused.
    if (o.min_sum_clamp > o.llr_cap)
        LDPC_THROW("sector: min_sum_clamp must not exceed llr_cap (a larger clamp changes nothing)");
    if (o.interface_rule != SectorInterfaceRule::Exact && o.interface_rule != SectorInterfaceRule::MinSum)
        LDPC_THROW("sector: invalid interface_rule");
    if (o.exact_math != SectorExactMath::Double && o.exact_math != SectorExactMath::Lane &&
        o.exact_math != SectorExactMath::Auto)
        LDPC_THROW("sector: invalid exact_math");
    if (o.exact_math == SectorExactMath::Lane) {
        if (!std::is_same_v<T, float>)
            LDPC_THROW("sector: exact_math = lane runs the float32 lane kernels (the float64 decoder keeps "
                       "exact_math = double)");
        if (o.interface_rule == SectorInterfaceRule::MinSum)
            LDPC_THROW("sector: exact_math = lane applies to the exact interface "
                       "(the minsum interface has no exact aggregate)");
        if (o.llr_cap > static_cast<T>(60))
            LDPC_THROW("sector: exact_math = lane requires llr_cap <= 60 (wider caps run the direct "
                       "boxplus route)");
    }
    (void)sector_detail::sector_path_numerics(o, o.message_precision, sector_message_frac_bits(o),
                                              o.min_sum_normalization);
    // As on every other float route: a normalisation above one grows the
    // messages without bound (an integer store refused it in Q0.15 above).
    if (o.min_sum_normalization > static_cast<T>(1))
        LDPC_THROW("sector: min_sum_normalization must not exceed 1");
    if (!o.path_min_sum_normalizations.empty()) {
        if (o.path_min_sum_normalizations.size() != static_cast<std::size_t>(o.paths))
            LDPC_THROW("sector: path_min_sum_normalizations requires one value per path");
        for (T alpha : o.path_min_sum_normalizations)
            if (!(alpha > T(0)) || !std::isfinite(static_cast<double>(alpha)))
                LDPC_THROW("sector: path min_sum_normalization must be finite and > 0");
            else if (alpha > T(1))
                LDPC_THROW("sector: path min_sum_normalization must not exceed 1");
    }
    if (!o.path_message_precisions.empty()) {
        if (o.path_message_precisions.size() != static_cast<std::size_t>(o.paths))
            LDPC_THROW("sector: path_message_precisions requires one value per path");
        for (auto precision : o.path_message_precisions)
            if (precision != SerialEnsembleMessagePrecision::Float &&
                precision != SerialEnsembleMessagePrecision::Int16 &&
                precision != SerialEnsembleMessagePrecision::Int8)
                LDPC_THROW("sector: path_message_precisions supports float, int16 and int8");
        const bool mixed = sector_uses_mixed_message_precision(o);
        if (mixed && o.path_refill)
            LDPC_THROW("sector: mixed path message precision does not support path_refill");
    }
    if (!o.path_message_frac_bits.empty() &&
        o.path_message_frac_bits.size() != static_cast<std::size_t>(o.paths))
        LDPC_THROW("sector: path_message_frac_bits requires one value per path");
    if (!o.path_min_sum_normalizations.empty() || !o.path_message_precisions.empty() ||
        !o.path_message_frac_bits.empty()) {
        for (int path = 0; path < o.paths; ++path) {
            const T alpha = o.path_min_sum_normalizations.empty() ? o.min_sum_normalization
                : o.path_min_sum_normalizations[static_cast<std::size_t>(path)];
            const int fraction = sector_path_message_frac_bits(o, path);
            const auto precision = sector_path_message_precision(o, path);
            // Once either per-path numeric selector is present, validate the
            // resolved pair. In particular, an inherited scalar fraction is
            // not automatically valid for an overridden storage type.
            if (!o.path_message_precisions.empty() || !o.path_message_frac_bits.empty()) {
                if (precision == SerialEnsembleMessagePrecision::Float) {
                    // A floating scalar store reads no count; only an
                    // explicit per-path fraction recipe gives a floating
                    // entry a value that must be zero.
                    if (!o.path_message_frac_bits.empty() && fraction != 0)
                        LDPC_THROW("sector: floating path_message_frac_bits must be zero");
                } else {
                    sector_detail::validate_sector_frac_bits(precision, fraction, "path_message_frac_bits");
                }
            }
            (void)sector_detail::sector_path_numerics(o, precision, fraction, alpha);
        }
    }
    if (o.intervisit_repair != SectorIntervisitRepair::Off &&
        o.intervisit_repair != SectorIntervisitRepair::EveryVisit)
        LDPC_THROW("sector: invalid intervisit_repair");
    if (o.intervisit_repair != SectorIntervisitRepair::Off &&
        o.repair != SectorRepair::SectorLsd && o.repair != SectorRepair::SectorOsd)
        LDPC_THROW("sector: intervisit_repair requires projected LSD/OSD repair");
    if (o.intervisit_repair != SectorIntervisitRepair::Off && o.paths > 1 && o.stop_at_first_valid_path)
        LDPC_THROW("sector: intervisit_repair with paths > 1 requires stop_at_first_valid_path = False (a repaired "
                   "path almost always proves, so the first valid path would always be path 0)");
    if (o.failure_aggregate != SerialEnsembleFailureAggregate::FirstTwo &&
        o.failure_aggregate != SerialEnsembleFailureAggregate::Combined &&
        o.failure_aggregate != SerialEnsembleFailureAggregate::Both)
        LDPC_THROW("sector: invalid failure_aggregate");
    if (!sector_detail::sector_row_repair(o) && o.failure_aggregate != SerialEnsembleFailureAggregate::Both)
        LDPC_THROW("sector: failure_aggregate chooses the repair rows of a shot no path proved, which "
                   "run with a repair, paths > 1 and stop_at_first_valid_path = True (cost selection and "
                   "correction_limit repair every path that proves nothing)");
    // Compare with resolved per-visit budgets. In uneven visit plans a short
    // visit may finish before its first check; it still publishes at its end.
    // Reject only an interval that cannot fire in any visit (spelled 0).
    const int budget = o.iterations_per_sector;
    const int least_visits = visits / 2;
    const int longest_visit = !o.iterations_per_pass.empty()
        ? *std::max_element(o.iterations_per_pass.begin(), o.iterations_per_pass.end())
        : budget / least_visits + (budget % least_visits != 0);
    if (o.path_visit_options.empty() && o.local_check_interval > longest_visit)
        LDPC_THROW("sector: local_check_interval must not exceed the longest pass in BP iterations (0 uses the full budget)");
    if (o.repair != SectorRepair::None && o.repair != SectorRepair::SectorLsd &&
        o.repair != SectorRepair::SectorOsd)
        LDPC_THROW("sector: invalid repair");
    // The sector family's widest refinement: the CPU sector-passing decoder's own solvers take it; the CUDA owner
    // keeps kLsdRefineMax in each sector's repair owner (core/gpu/repair_decoder.inc) and in its binding.
    validate_lsd_options(o.lsd, kSectorLsdRefineMax);
    validate_osd_options(o.osd);
    // The OSD refinement's owners hand their priors over; the sector is not one of them.
    if (o.osd.osd_refine != 0) LDPC_THROW("sector: refinement is not supported with repair='osd'");
    if (o.lsd.repair_pool_budget_bytes != 0 || o.osd.repair_pool_budget_bytes != 0)
        LDPC_THROW("sector: the terminal solver pool is priced by the family; leave the solver "
                   "repair_pool_budget_bytes at 0");
    if (!sector_detail::lsd_options_are_default(o.lsd) &&
        o.repair != SectorRepair::SectorLsd && o.fallback != SectorFallback::FullLsd)
        LDPC_THROW("sector: LSD options (bits_per_step, candidate_tie_shift, refinement) "
                   "require repair='lsd' or the full_lsd fallback");
    if (o.lsd.lsd_refine != 0 && o.repair_prior_residual)
        LDPC_THROW("sector: refinement does not combine with repair_prior_residual (the refinement "
                   "scores by the priors the residual shifts the repair input against)");
    bool int8_path = false;
    for (int path = 0; path < o.paths; ++path)
        int8_path |= sector_path_message_precision(o, path) == SerialEnsembleMessagePrecision::Int8;
    if (int8_path && o.repair_prior_residual) LDPC_THROW("sector: the int8 interface refuses repair_prior_residual");
    if (o.repair_prior_residual) {
        if (o.message_precision == SerialEnsembleMessagePrecision::Float)
            LDPC_THROW("sector: repair_prior_residual requires integer local state "
                       "(a float posterior carries its prior exactly)");
        if (o.repair != SectorRepair::SectorLsd && o.repair != SectorRepair::SectorOsd)
            LDPC_THROW("sector: repair_prior_residual requires repair='lsd' or 'osd'");
    }
    if (o.proof != SectorProof::Syndrome && o.proof != SectorProof::LogicalSector)
        LDPC_THROW("sector: invalid proof");
    if (o.proof == SectorProof::LogicalSector) {
        if (o.fallback != SectorFallback::None)
            LDPC_THROW("sector: proof = logical_sector refuses the full-matrix fallback (repair solves the logical "
                       "sector only)");
        if (o.passes == 2)
            LDPC_THROW("sector: proof = logical_sector requires passes > 2 (no visit consumes a publication)");
        if (o.prior_policy == SectorPriorPolicy::FixedMarginals)
            LDPC_THROW("sector: proof = logical_sector refuses prior_policy = fixed_marginals (no visit consumes "
                       "a publication)");
        if (!o.path_visit_options.empty())
            LDPC_THROW("sector: proof = logical_sector refuses path_visit_options");
    }
    if (o.window_proof_model && o.proof != SectorProof::LogicalSector)
        LDPC_THROW("sector: window_proof_model certifies proof = logical_sector only");
    if (o.commit_votes < 0 || (o.commit_votes > 0 && (o.commit_votes > o.paths || !votes_on_commits(o))))
        LDPC_THROW("sector: commit_votes needs cost selection over at least as many paths");
    if (o.force_lane_width != 0 && o.force_lane_width != 1 &&
        o.force_lane_width != 4 && o.force_lane_width != 8 &&
        o.force_lane_width != 16)
        LDPC_THROW("sector: force_lane_width must be 0, 1, 4, 8 or 16");
    // No-exchange mode: two visits
    // (passes = 2) both read their marginals and no visit
    // consumes a publication. Warm messages are never reused, no later
    // checkpoint exists for an early stop and the lane exact math has no exact
    // aggregate to form, so a non-default value of any of the three is
    // refused. A per-path plan is
    // independent only when every path is.
    if (!sector_detail::sector_options_consume_publication(o)) {
        if (!o.warm || std::any_of(o.path_exchanges.begin(), o.path_exchanges.end(),
                                   [](const SectorPathExchange& e) { return !e.warm; }))
            LDPC_THROW("sector: warm = False has no effect in the no-exchange mode "
                       "(no visit consumes a publication; leave warm at True)");
        if (o.stop_at_first_valid)
            LDPC_THROW("sector: stop_at_first_valid has no effect in the no-exchange mode "
                       "(no visit consumes a publication; leave it False)");
        if (o.exact_math == SectorExactMath::Lane)
            LDPC_THROW("sector: exact_math = lane has no effect in the no-exchange mode "
                       "(no visit consumes a publication; leave exact_math at auto or double)");
    }
    // FixedMarginals reads the original marginals on every visit, so no
    // visit consumes a publication or forms an exact aggregate.
    if (o.prior_policy == SectorPriorPolicy::FixedMarginals && o.exact_math == SectorExactMath::Lane)
        LDPC_THROW("sector: exact_math = lane has no effect under prior_policy = fixed_marginals "
                   "(no visit consumes a publication; leave exact_math at auto or double)");
    // The round-minimum history: every route that reads it is a sector repair from the local posterior.
    if (o.llr_history == LlrHistoryMode::RoundMinimum) {
        if (o.repair == SectorRepair::None)
            LDPC_THROW("sector: llr_history='round_minimum' has no effect without a sector repair (it is what repair reads)");
        if (o.fallback != SectorFallback::None)
            LDPC_THROW("sector: llr_history='round_minimum' does not combine with fallback (the full fallback reads the "
                       "interface publications, not a local history)");
    }
    // Per-path exchange records and the hard-reweight
    // policy. A soft integer path keeps the scalar exchange; a hard path
    // publishes nothing and runs at any precision.
    const auto valid_weight = [](double w) { return w > 0.0 && w <= 1.0; };
    if (!valid_weight(o.hard_reweight_weight)) LDPC_THROW("sector: hard_reweight_weight must be in (0, 1]");
    if (!o.path_exchanges.empty()) {
        if (o.path_exchanges.size() != static_cast<std::size_t>(o.paths))
            LDPC_THROW("sector: path_prior_policies and path_interface_rules need one record per path");
        if (o.prior_policy == SectorPriorPolicy::FixedMarginals)
            LDPC_THROW("sector: per-path policies do not combine with prior_policy = fixed_marginals (it has no "
                       "consuming visit)");
        if (!o.path_visit_options.empty())
            LDPC_THROW("sector: per-path policies do not combine with path_visit_options");
        // A soft path reads no weight: its record keeps 0.75 whatever the hard paths take.
        const SectorPathExchange soft{o.prior_policy, o.interface_rule, o.warm, 0.75};
        for (int path = 0; path < o.paths; ++path) {
            const SectorPathExchange& e = o.path_exchanges[static_cast<std::size_t>(path)];
            if (e.policy != SectorPriorPolicy::Feedback && e.policy != SectorPriorPolicy::HardReweight)
                LDPC_THROW("sector: a per-path prior policy must be feedback or hard_reweight");
            if (e.rule != SectorInterfaceRule::Exact && e.rule != SectorInterfaceRule::MinSum)
                LDPC_THROW("sector: a per-path interface rule must be exact or minsum");
            if (!valid_weight(e.hard_reweight_weight))
                LDPC_THROW("sector: a per-path hard_reweight_weight must be in (0, 1]");
            if (e.policy == SectorPriorPolicy::Feedback && e.hard_reweight_weight != 0.75)
                LDPC_THROW("sector: a feedback path reads no hard_reweight_weight (leave it at 0.75)");
            if (e.policy == SectorPriorPolicy::Feedback && e.rule == SectorInterfaceRule::Exact &&
                o.interface_rule != SectorInterfaceRule::Exact)
                LDPC_THROW("sector: an exact feedback path needs interface_rule = exact (the exact cycle-0 tables)");
            // A hard path publishes nothing, so it reads none of the interface tables an integer format
            // prepares from the scalar options.
            if (sector_path_message_precision(o, path) != SerialEnsembleMessagePrecision::Float &&
                e.policy != SectorPriorPolicy::HardReweight && !(e == soft))
                LDPC_THROW("sector: a soft path with integer local state keeps the scalar prior_policy, "
                           "interface_rule, warm and hard_reweight_weight");
        }
    }
    if (!sector_uses_hard_reweight(o)) {
        if (o.hard_reweight_weight != 0.75 || o.hard_reweight_dense_install)
            LDPC_THROW("sector: hard_reweight_weight and hard_reweight_dense_install require "
                       "prior_policy = hard_reweight");
        return;
    }
    bool soft_exact = false;
    for (int path = 0; path < o.paths; ++path) {
        const SectorPathExchange e = sector_path_exchange(o, path);
        if (e.policy != SectorPriorPolicy::HardReweight) {
            soft_exact |= e.rule == SectorInterfaceRule::Exact;
            continue;
        }
        if (e.rule != SectorInterfaceRule::Exact)
            LDPC_THROW("sector: prior_policy = hard_reweight reads no interface rule (leave it at exact)");
    }
    bool warm_hard = false;
    for (int path = 0; path < o.paths; ++path) {
        const SectorPathExchange e = sector_path_exchange(o, path);
        if (e.policy == SectorPriorPolicy::HardReweight) warm_hard |= e.warm;
    }
    if (o.hard_reweight_dense_install && !warm_hard)
        LDPC_THROW("sector: hard_reweight_dense_install has no effect without a warm hard_reweight path "
                   "(leave it false)");
    if (!o.path_visit_options.empty()) LDPC_THROW("sector: prior_policy = hard_reweight refuses path_visit_options");
    if (o.intervisit_repair != SectorIntervisitRepair::Off)
        LDPC_THROW("sector: prior_policy = hard_reweight refuses intervisit_repair (its auxiliary repair "
                   "certifies the source row)");
    if (o.passes == 2)
        LDPC_THROW("sector: prior_policy = hard_reweight requires passes > 2 (no visit consumes a certified row)");
    if (o.exact_math == SectorExactMath::Lane && !soft_exact)
        LDPC_THROW("sector: exact_math = lane has no effect under prior_policy = hard_reweight (no exact feedback "
                   "path; leave exact_math at auto or double)");
}

namespace sector_detail {
template <typename T>
std::vector<SectorPathNumerics<T>> prepare_sector_path_numerics(const SectorOptions<T>& o) {
    const auto& alphas = o.path_min_sum_normalizations;
    const auto& fractions = o.path_message_frac_bits;
    const T first = alphas.empty() ? o.min_sum_normalization : alphas.front();
    const int first_fraction = sector_path_message_frac_bits(o, 0);
    const auto first_precision = sector_path_message_precision(o, 0);
    const bool uniform = (alphas.empty() || std::all_of(alphas.begin(), alphas.end(),
        [first](T value) { return value == first; })) &&
        (fractions.empty() || std::all_of(fractions.begin(), fractions.end(),
        [first_fraction](int value) { return value == first_fraction; })) &&
        (o.path_message_precisions.empty() ||
         std::all_of(o.path_message_precisions.begin(), o.path_message_precisions.end(),
         [first_precision](auto value) { return value == first_precision; }));
    std::vector<SectorPathNumerics<T>> result(uniform ? 1U : static_cast<std::size_t>(o.paths));
    for (std::size_t path = 0; path < result.size(); ++path) {
        const int fraction = sector_path_message_frac_bits(o, uniform ? 0 : static_cast<int>(path));
        const auto precision = sector_path_message_precision(o, uniform ? 0 : static_cast<int>(path));
        result[path] = sector_path_numerics(o, precision, fraction,
                                            alphas.empty() ? o.min_sum_normalization : alphas[uniform ? 0 : path]);
    }
    return result;
}
} // namespace sector_detail

}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_OPTIONS_HPP
