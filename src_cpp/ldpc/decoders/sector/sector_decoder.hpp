// sector_decoder.hpp
//
// SectorDecoder<T>: belief propagation on a code with two sectors. A path visits
// the sectors in turn, an ensemble runs several paths, and the decoder repairs
// what they leave open and chooses among the corrections they prove.
//
// The class holds the declarations, each rule beside the member that follows it.
// The bodies are in sector_decoder.tpp (construction, tiles) and its fragments:
// sector_decoder_entries.inc (calls, batches), sector_decoder_paths.inc (visits,
// paths), sector_decoder_terminal.inc (repair, choice) and sector_decoder_rules.inc
// (what the sectors send each other). A new option goes into
// shared/sector_options.hpp, a new check or column update into simd/sector_kernels.inc.
#ifndef LDPC_DECODERS_SECTOR_SECTOR_DECODER_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_DECODER_HPP

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "../../runtime/worker_pool.hpp"
#include "../bp/shared/bp_numerics.hpp"
#include "../core/batch_types.hpp"
#include "../core/detail/pool_rule.hpp"
#include "../core/detail/batch_shot_failure.hpp"
#include "../core/detail/canonical_syndrome.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/packed_byte_codec.hpp"
#include "../core/detail/calling_thread_team.hpp"
#include "../core/detail/team_validation.hpp"
#include "../core/detail/spin_wait.hpp"
#include "../core/detail/team_parts.hpp"
#include "../core/detail/scope_exit.hpp"
#include "../lsd/lsd_decoder.hpp"
#include "../osd/osd_decoder.hpp"
#include "../bp/cpu/simd/aligned_lane_storage.hpp"
#include "../bp/cpu/simd/node_lane_backend_internal.hpp"
#include "../core/detail/smt_worker_rule.hpp"
#include "../core/path_capacity.hpp"
#include "../pipelines/detail/ensemble_postprocess_driver.hpp"
#include "shared/sector_commit_votes.hpp"
#include "shared/sector_joint_price.hpp"
#include "shared/sector_initial_priors.hpp"
#include "shared/sector_interface_approx.hpp"
#include "shared/sector_model.hpp"
#include "sector_interface.hpp"
#include "sector_code_lanes.hpp"
#include "sector_quiet_exchange.hpp"
#include "sector_marginal_table.hpp"
#include "shared/sector_numerics.hpp"
#include "shared/sector_options.hpp"
#include "shared/sector_pass_plan.hpp"
#include "shared/sector_phi_table.hpp"
#include "shared/sector_quantization_report.hpp"
#include "shared/sector_reweight_plan.hpp"
#include "simd/sector_simd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#if defined(__APPLE__) && defined(__aarch64__)
#include <mach/mach_time.h>
#include <pthread.h>
#include "../../runtime/cpu_topology_darwin.hpp"
#endif
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ldpc {

#ifdef LDPC_SECTOR_SPLIT_TESTING
// The team seams, compiled only into the sector probes that define the macro before their includes
// (tests/cpp/sector_decoder_probe.cpp, tests/cpp/sector_repair_price_probe.cpp), each the one translation unit of its
// binary that instantiates the decoder. The split seam: the path whose helper visit, or whose own visit 0 beside a
// posted helper visit, throws, so the probe reaches both exception paths of the split.
namespace sector_split_seam {
inline std::atomic<int> helper_throw{-1};
inline std::atomic<int> worker_throw{-1};
// The complete-round cut: path cut_loser's second settled test at a checkpoint c >= 1 (an install phase's or an iteration's
// poll in that visit) waits until path cut_prover has published its first convergence count and no later one, so the
// test cuts the loser while the last count is short of K; a repair of the loser throws, and the prover publishes its
// later counts once the loser's path body has ended. The prover's first count is the K-th at its checkpoint: it
// waits for the other provers' (a cut case's provers converge together), so the cut does not depend on when their
// workers ran. cut_stage: 1 the loser waits, 2 the first count is published,
// 3 the loser ended after waiting, 4 it ended without. With cut_retire the loser waits instead after its failed
// checkpoint-0 evaluation, until K paths' first counts are published, and retires at that checkpoint.
inline std::atomic<int> cut_loser{-1};
inline std::atomic<int> cut_prover{-1};
inline std::atomic<int> cut_stage{0};
inline std::atomic<bool> cut_retire{false};
// The evaluation cut: with cut_evaluation = b + 8 c the loser waits instead at boundary b (4 after the deferred
// publication, 1 after the thresholds' route, 2 before the forest lift, 3 before the proof sector's tier) of its
// evaluation at checkpoint c, bounded,
// until its settled test holds, having set cut_stage to 1; under first valid path the prover lowers the cutoff only
// once the loser waits, so the test holds at that boundary and no earlier. cut_evaluation_ended: the boundary at
// which the loser's evaluation ended early, plus 16 where it had proved by then. evaluations_ended: every
// evaluation the settled test ended early, [0] having proved nothing and [1] after a proof (the seam's and the
// races' own).
inline std::atomic<int> cut_evaluation{0};
inline std::atomic<int> cut_evaluation_ended{0};
inline std::atomic<long> evaluations_ended[2];
// The pass cut: with cut_pass = p + 8 r + 64 (c + 1) the loser waits instead inside pass p of its visit to checkpoint
// c (c = -1: a visit with none) or of its evaluation at c, at the pass's r-th reading of its settled test (r in 1..7),
// bounded, until the test holds, having set cut_stage to 1; the prover lets it hold as for the evaluation cut. The
// passes: 1 a consuming visit's publication of the other sector, 2 its code aggregate, 3 a checkpoint's deferred
// publication (its marks, then its listed publication), 4 its members' thresholds. cut_pass_ended: p + 8 r where the
// test held at that reading. pass_stride: when positive, the members a pass runs between two readings (pass 4: four
// times as many), so a small model's passes read the test. pass_now, pass_reads: the pass the calling thread is in
// (0: none) and its readings of the test there.
inline std::atomic<int> cut_pass{0};
inline std::atomic<int> cut_pass_ended{0};
inline std::atomic<int> pass_stride{0};
inline thread_local int pass_now = 0;
inline thread_local int pass_reads = 0;
// marks_left: the marks of a deferred threshold (publish_marked, and code_lane_negative of the members' thresholds)
// found set on a path team's workspaces at the end of its path region, summed over calls. Each clears the marks it set
// on its way out, stopped or not.
inline std::atomic<long> marks_left{0};
// The path team's width when positive (a short grant on demand), the path whose BP throws, and the workspaces (a bit
// each) whose first-stage repair throws.
inline std::atomic<int> path_region_width{0};
inline std::atomic<int> bp_throw{-1};
inline std::atomic<unsigned> first_stage_throw{0U};
// While set, a short shot takes every member asked for, as a long one does (shot_team).
inline std::atomic<bool> whole_team{false};
// Apple silicon: the paths below 32 dealt to the last team's members for their first claims, a bit each
// (deal_first_claims).
inline std::atomic<unsigned> first_dealt{0U};
// The OpenMP place each path-region member ran on (omp_get_place_num(): -1 unbound), members below 64.
inline std::atomic<int> member_place[64];
// When positive, every team path waits on entry (bounded) until that many paths have entered (member_arrived); a
// wait the bound ended counts in member_rendezvous_missed.
inline std::atomic<int> member_rendezvous{0};
inline std::atomic<int> member_arrived{0};
// The path schedule (0 the team's claims): 1 the caller runs every path itself, from the last to the first, and no
// other member claims one; 2 member m of the c claiming members runs the paths k with k % c == (m + 1) % c, in
// ascending order, so no path runs on the member whose own it is and a member runs several.
inline std::atomic<int> path_schedule{0};
// The outranked terminal repair on the path team: [0] the repairs a path left unsolved (the seed's or a lower
// path's proof was final as it ended), [1] those that ran and the path-order rule leaves uncounted.
inline std::atomic<long> repairs_outranked[2];
// While set, no terminal repair is left unsolved as outranked, on the tiles or the team: the oracle of the rule.
inline std::atomic<bool> repair_every_path{false};
inline std::atomic<int> member_rendezvous_missed{0};
// The member-order thresholds' oracle: every such evaluation is checked against lambda + n_X + n_Z over the two
// rows as a dense pass would read them (threshold_checks), a differing list or mask word counts in
// threshold_mismatches, and threshold_cases counts the parents found negative by kind: 0 a member of a group without
// evidence (its cavity), 1 a member of a group with evidence (its cavity plus its message), 2 a parent outside the
// visited sector (its prior plus the other sector's message), 3 a negative parent at the first checkpoint.
// Kinds 4 and 5 count parents passing the initial bound in one or both sectors respectively.
inline std::atomic<long> threshold_checks{0};
// The quiet exchange's oracle (quiet_reference): the priors and the checkpoints checked; a differing one counts in
// threshold_mismatches.
inline std::atomic<long> quiet_checks[2];
inline std::atomic<long> threshold_mismatches{0};
inline std::atomic<long> threshold_cases[6];
}  // namespace sector_split_seam
#endif

namespace sector_detail {
// Takes a one-shot path job in place of the decoder's own team, so that a caller runs the jobs of two decoders on one
// team. `run` gives the body and the width it asks for and returns once every member that entered it has left.
class PathJobHost {
public:
    struct Job {
        void (*call)(const void*, int, int);
        const void* body;
        int width;
        detail::TeamJob mode;
        void operator()(int member, int members) const { call(body, member, members); }
    };
    template <class Body>
    void run(int width, const Body& body, detail::TeamJob mode) {
        take(Job{[](const void* context, int member, int members) {
                     (*static_cast<const Body*>(context))(member, members);
                 }, &body, width, mode});
    }

protected:
    virtual void take(const Job& job) = 0;
    ~PathJobHost() = default;
};

// The hard-reweight probe's access to one workspace and visit.
struct HardReweightAccess;

// A correction as its set parents in ascending order: the form of every candidate from its proof to the published row.
using ParentList = std::span<const int>;
// The order of the byte rows of two corrections: the later parent leaves a zero at the first difference, and a proper
// prefix comes first.
inline bool precedes(ParentList a, ParentList b) noexcept {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), std::greater<int>());
}
// A kept one. A short list fits beside the score, a longer one uses the vector alone. The count selects the storage.
struct PathSupport {
    static constexpr int kHead = 7;
    int count = 0;
    int head[kHead]{};
    ensemble_simd::detail::AlignedVector<int> full;

    void assign(ParentList sorted) {
        count = static_cast<int>(sorted.size());
        if (count <= kHead) std::copy(sorted.begin(), sorted.end(), head);
        else full.assign(sorted.begin(), sorted.end());
    }
    ParentList parents() const noexcept { return {count <= kHead ? head : full.data(), static_cast<std::size_t>(count)}; }
};

// A set of indices under flips: a bit an index, and a bit a word that a flip touched, so that reading the set costs its
// touched words alone.
struct FlipSet {
    ensemble_simd::detail::AlignedVector<std::uint64_t> bits, touched;

    void resize(std::size_t indices) {
        bits.assign((indices + 63) / 64, 0U);
        touched.assign((bits.size() + 63) / 64, 0U);
    }
    void flip(int index) noexcept {
        const auto word = static_cast<std::size_t>(index) / 64;
        bits[word] ^= std::uint64_t{1} << (index % 64);
        touched[word / 64] |= std::uint64_t{1} << (word % 64);
    }
    // The set indices, ascending, in `out`. The set is empty again.
    ParentList take(int* out) noexcept {
        std::size_t count = 0;
        for (std::size_t t = 0; t < touched.size(); ++t)
            for (std::uint64_t words = std::exchange(touched[t], 0U); words; words &= words - 1U) {
                const std::size_t word = 64 * t + static_cast<std::size_t>(std::countr_zero(words));
                for (std::uint64_t rest = std::exchange(bits[word], 0U); rest; rest &= rest - 1U)
                    out[count++] = static_cast<int>(64 * word + static_cast<std::size_t>(std::countr_zero(rest)));
            }
        return {out, count};
    }
};
}  // namespace sector_detail
// A window adapter's access to the parent-space witness of a logical-sector inner (window/window_inner.hpp).
namespace detail { struct SectorWindowAccess; }

template <typename T>
class SectorDecoder {
public:
    struct Counters {
        std::uint64_t shots = 0;
        std::uint64_t zero_syndrome = 0;
        std::uint64_t threshold_valid = 0;
        std::uint64_t lift_valid = 0;
        std::uint64_t sector_repairs = 0;      // LSD or OSD invocations (per sector)
        std::uint64_t sector_repair_valid = 0;
        // hard_reweight: the order-0 solves of an uncertified source row (counted in sector_repairs too) and those
        // that certified it.
        std::uint64_t auxiliary_repairs = 0;
        std::uint64_t auxiliary_repair_valid = 0;
        std::uint64_t full_fallbacks = 0;
        std::uint64_t full_fallback_valid = 0;
        std::uint64_t sector_repair_routes = 0;  // shots whose published route is SectorRepair
        std::uint64_t full_fallback_routes = 0;  // shots whose published route is FullFallback
        std::uint64_t unresolved = 0;
        std::uint64_t repair_lift_infeasible = 0;  // repaired sectors that no parent vector realises jointly
        std::uint64_t paths_started = 0;       // sum over shots (BP-only path starts; a lane that left its tile starts path 0 twice)
        std::uint64_t paths_rederived = 0;     // path re-derivations (terminal stage, refill rows, first-stage states, finish_whole)
        std::uint64_t paths_cancelled = 0;     // path team: running paths stopped at a visit boundary
        std::uint64_t paths_skipped = 0;       // path team: paths never started after a cutoff (a lane the unique-optimum exit certified lowers paths_started only)
        std::uint64_t checkpoints_run = 0;     // candidate checkpoints
        std::uint64_t passes_run = 0;          // sector visits summed over shots and paths
        std::uint64_t feedback_visits = 0;     // visits consuming an opposite publication
        std::uint64_t local_visits = 0;        // tile-level visits
        std::uint64_t iterations_executed = 0;     // tile-level iterations, including exact reuse
        // Tile-level graph work, without a lane multiplier or instruction/
        // memory-access interpretation. Masked and tail lanes are not prorated.
        std::uint64_t local_edge_iterations = 0;  // local (rewritten) edges * iterations_executed
        // Subsets of the preceding logical work supplied by exact marginal states.
        std::uint64_t reused_iterations = 0, reused_edge_iterations = 0;
        std::uint64_t active_lane_iterations = 0;
        std::uint64_t interface_group_publications = 0;  // groups a visit reads or a checkpoint lists; none at a width-one integer feedback checkpoint
        // Tile-level sector hard checks actually run (hard decisions and the
        // local syndrome of every lane). A checkpoint reuses the sector's
        // current check state instead when
        // the sector has not been visited since it was established.
        std::uint64_t hard_checks = 0;
        std::uint64_t candidates_proven = 0;
        std::uint64_t tiles = 0;
        std::uint64_t path_refill_passes = 0; // actual batch compaction rounds
        std::uint64_t arrival_shots = 0;      // every shot run on the path team under arrival_cutoff
        // lsd_refine > 0 only (published then and only then): LSD solves with a collecting cluster and the shots
        // with one, second-stage admissions, captured witnesses, descent moves, and the solves (and shots) whose
        // arena filled and so kept their order-0 correction.
        std::uint64_t lsd_refine_solves = 0, lsd_refine_shots = 0, lsd_refine_admissions = 0;
        std::uint64_t lsd_refine_witnesses = 0, lsd_refine_moves = 0;
        std::uint64_t lsd_refine_arena_full = 0, lsd_refine_arena_full_shots = 0;
        // Per sector (index = sector): the solves counted in sector_repairs, which sum to it, and the sector solvers'
        // share of lsd_refine_solves, lsd_refine_witnesses and lsd_refine_moves (whose totals also count the full
        // fallback's); and the checkpoint-0 solves, counted in sector_repairs too.
        std::array<std::uint64_t, 2> sector_repairs_by_sector{};
        std::array<std::uint64_t, 2> lsd_refine_solves_by_sector{}, lsd_refine_witnesses_by_sector{};
        std::array<std::uint64_t, 2> lsd_refine_moves_by_sector{};
        std::uint64_t checkpoint0_repairs = 0;
        std::uint64_t joint_repairs = 0;  // shots that the joint repair took
        int workers_used = 0;
        int lane_width = 1;
        const char* kernel = "scalar";
        // The path capacity record of the call (decoders/core/path_capacity.hpp): the paths of one shot, the threads
        // they asked for at once (one a path: a member beyond them is never counted) and the threads that ran one
        // shot's paths at once: the path team the call was given, 1 on the tiled route, whose worker runs a tile's
        // paths in turn, 0 where the call ran no path. Set once a call, never accumulated.
        PathCapacity path_capacity{};
        // The team's narrowing (runtime/worker_pool.hpp's record), set once a call where the terminal pool's byte
        // budget admitted fewer workers than the team asked for (prepare_terminal_workers; never accumulated): the
        // owner plus the clones the budget priced, one clone's price (terminal_slot_byte_ceiling()) and the budget.
        runtime::TeamNarrowing team_narrowing{};
        void reset() noexcept { *this = Counters{}; }
        void accumulate(const Counters& o) noexcept {
            shots += o.shots; zero_syndrome += o.zero_syndrome;
            threshold_valid += o.threshold_valid; lift_valid += o.lift_valid;
            sector_repairs += o.sector_repairs; sector_repair_valid += o.sector_repair_valid;
            auxiliary_repairs += o.auxiliary_repairs; auxiliary_repair_valid += o.auxiliary_repair_valid;
            full_fallbacks += o.full_fallbacks; full_fallback_valid += o.full_fallback_valid;
            sector_repair_routes += o.sector_repair_routes; full_fallback_routes += o.full_fallback_routes;
            unresolved += o.unresolved; repair_lift_infeasible += o.repair_lift_infeasible;
            paths_started += o.paths_started; paths_rederived += o.paths_rederived;
            paths_cancelled += o.paths_cancelled; paths_skipped += o.paths_skipped;
            checkpoints_run += o.checkpoints_run; passes_run += o.passes_run; local_visits += o.local_visits;
            feedback_visits += o.feedback_visits;
            iterations_executed += o.iterations_executed; candidates_proven += o.candidates_proven;
            local_edge_iterations += o.local_edge_iterations;
            reused_iterations += o.reused_iterations;
            reused_edge_iterations += o.reused_edge_iterations;
            active_lane_iterations += o.active_lane_iterations;
            interface_group_publications += o.interface_group_publications;
            hard_checks += o.hard_checks;
            tiles += o.tiles; path_refill_passes += o.path_refill_passes; arrival_shots += o.arrival_shots;
            lsd_refine_solves += o.lsd_refine_solves; lsd_refine_shots += o.lsd_refine_shots;
            lsd_refine_admissions += o.lsd_refine_admissions; lsd_refine_witnesses += o.lsd_refine_witnesses;
            lsd_refine_moves += o.lsd_refine_moves; lsd_refine_arena_full += o.lsd_refine_arena_full;
            lsd_refine_arena_full_shots += o.lsd_refine_arena_full_shots;
            for (std::size_t s = 0; s < 2; ++s) {
                sector_repairs_by_sector[s] += o.sector_repairs_by_sector[s];
                lsd_refine_solves_by_sector[s] += o.lsd_refine_solves_by_sector[s];
                lsd_refine_witnesses_by_sector[s] += o.lsd_refine_witnesses_by_sector[s];
                lsd_refine_moves_by_sector[s] += o.lsd_refine_moves_by_sector[s];
            }
            checkpoint0_repairs += o.checkpoint0_repairs;
            joint_repairs += o.joint_repairs;
        }
    };

    struct ShotResult {
        SectorRoute route = SectorRoute::Unresolved;
        bool valid = false;
        double cost = 0.0;
        int path = -1;
        int cycle = -1;
    };

    // Preparation-only validation: no worker, repair owner or mutable scratch.
    static void validate_preparation(const std::shared_ptr<const SectorModel>& model,
                                    const SectorOptions<T>& options);
    SectorDecoder(std::shared_ptr<const SectorModel> model, SectorOptions<T> options);
    // Neither moved nor copied: the retained workspaces borrow this object's
    // kernel tables and worker-zero terminal state (Workspace::kernels,
    // Workspace::terminal), so a moved decoder would read the source's storage
    // once that is destroyed. Hold one by pointer to transfer it.
    SectorDecoder(SectorDecoder&&) = delete;
    SectorDecoder& operator=(SectorDecoder&&) = delete;

    // Single shot. Returns the correction in the input parent index space
    // (deterministic parents at their fixed values). `num_threads > 1` with
    // `paths > 1` runs the paths on a worker team; 0 takes a worker a
    // physical core, within the thread budget and for at most `paths`. Under proof = logical_sector
    // decode and a physical batch keep the correction of the logical entries on their sector and take the other sector's
    // from the same path (join_lanes), so its flips are theirs. A shot whose other sector stays open is Unresolved.
    // Each returns a reference to a decoder-owned row that holds this call's
    // answer until the next call on the decoder; each publishes only its own
    // row, from its one correction (a raced shot's is not reproducible).
    const std::vector<std::uint8_t>& decode(detail::SyndromeView syndrome, int num_threads = 1);
    const std::vector<std::uint8_t>& decode_logical(detail::SyndromeView syndrome, int num_threads = 1);
    const ShotResult& last_result() const noexcept { return last_result_; }

    // Flat batch. `out` rows are `input_parent_count()` wide (physical) or
    // `observable_count()` wide (logical); `route_out`, when given, receives
    // one SectorRoute byte per shot. The three blocks must not overlap: a
    // zero shot's row is published while later shots still read their
    // syndromes.
    // `packed`: both blocks hold a bit a value, little-endian, at strides in bytes, and `checks` and `width` still count
    // bits. A worker unpacks the rows of its own tile, so no copy of the batch at a byte a bit exists.
    void batch_decode(detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
                      std::uint8_t* route_out, int num_threads, bool logical_output, bool packed = false) {
        reject_batch_overlap(syndromes, out, route_out, packed);
        batch_decode_rows(syndromes, out, route_out, num_threads, logical_output, false, packed);
    }
    static void reject_batch_overlap(detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
                                     std::uint8_t* route_out, bool packed = false) {
        constexpr const char* overlap = "sector: batch syndrome, output and route blocks must not overlap";
        if (packed) syndromes.checks = (syndromes.checks + 7) / 8, out.width = (out.width + 7) / 8;
        syndrome_detail::reject_output_overlap(syndromes, out, overlap);
        if (route_out != nullptr) {
            const auto routes = detail::make_mutable_rows(route_out, 1, syndromes.shots, 1);
            syndrome_detail::reject_output_overlap(syndromes, routes, overlap);
            syndrome_detail::reject_output_overlap(
                detail::make_syndrome_rows(out.data, out.stride, out.shots, out.width), routes, overlap);
        }
    }

    const SectorModel& model() const noexcept { return *model_; }
    // Other priors in place: `llrs` holds log((1 - p) / p) for each input parent. Every table that follows from the
    // priors is written again where the decoder reads it, while the graph, the orders, the workspaces and the solvers
    // stay. The next shot is then decoded as by a new decoder with these priors, each a finite ratio above 0.
    // - Nothing is checked. As many values are read as both sides hold, NaN and infinity count as the bound
    //   SectorModel::kLlrBound, and a parent at probability 0 or 1 stays there. A value below 0 counts as 0 where a path
    //   reweights hard or path_refill is on, which take no probability above one half.
    // - The first call makes a copy of the model, which other decoders may share, and the later ones write into it.
    void update_llrs(std::span<const float> llrs) { install_llrs(llrs); }
    void update_llrs(std::span<const double> llrs) { install_llrs(llrs); }
    const SectorOptions<T>& options() const noexcept { return options_; }
    // The repair this owner runs, as explain()['repair'] names it (sector_repair_form).
    std::string repair_form() const { return sector_detail::sector_repair_form(options_); }
    // Whether a shot whose paths disagree is repaired in both sectors together (sector_decoder_joint.inc).
    bool joint_repair() const noexcept { return joint_sector_ >= 0; }
    // The integer local state's configuration-time quantisation report (one
    // record per sector local graph plus the combined view), from alpha0 and
    // the local_quantization of the store that runs (sector_report_options);
    // null at float local state. The first read under the priors of the moment
    // computes it. Nothing decodes from it.
    const quantization::SectorQuantizationReport* quantization_report() const {
        if (!quantization_report_)
            if (const auto reported = sector_detail::sector_report_options(options_);
                reported.message_precision != SerialEnsembleMessagePrecision::Float)
                quantization_report_ = sector_detail::make_sector_quantization_report<T>(*model_, reported, alpha0_);
        return quantization_report_ ? &*quantization_report_ : nullptr;
    }
    const SectorPassPlan& pass_plan() const noexcept { return *pass_plan_; }
    int lane_width() const noexcept { return kernels_.width; }
    const char* kernel_name() const noexcept { return kernels_.name; }
    // Same shape gate used by batch dispatch and execution introspection
    // (which reads the automatic call): a one-row batch, and under the
    // automatic team (`num_threads == 0`, two or more workers) a batch too
    // small for the tiles to use more workers than the team, runs each shot in
    // turn on the single-shot route: at most team x min(lane width,
    // kInTurnLaneCap) shots on two sectors, at most the team's worker count
    // on the one-sector first-valid-path form or where a batch of whole shots can staff that team (on x86, where
    // node_visits, that or fewer shots than paths), counting zero rows. A call whose
    // `nonzero` shots (when the caller knows them) are no more than the team's
    // workers runs in turn too, the base rule. An explicit count and an explicit
    // lane width keep the tiled control. These are prepared routes (the
    // prepared queries read the rows); zero-prior shortcuts and team work remain
    // data-dependent and are reported by counters after the call.
    // `paths`: the paths of one shot (0: this decoder's; SectorHalves names those of both its halves).
    bool batch_uses_single_route(std::size_t shots, int num_threads = 0,
                                 std::size_t nonzero = static_cast<std::size_t>(-1), int paths = 0) const noexcept;
    // The widest tile at which the in-turn team has been read against the tiles (four lanes, eight workers): a wider
    // table's tiles are more efficient a shot, so its bound stays at four lanes' worth.
    static constexpr int kInTurnLaneCap = 4;
    const char* prepared_batch_kernel_name(std::size_t shots) const {
        if (!shots) return "empty";
        const int lanes = prepared_batch_lane_width(shots);
        return batch_uses_single_route(shots) ? single_kernel_name_
            : lanes == kernels_.width         ? kernels_.name
            : lanes > 1                       ? narrow_kernels_.name
                                              : single_kernel_name_;
    }
    const char* single_kernel_name() const noexcept { return single_kernel_name_; }
    int prepared_batch_lane_width(std::size_t shots) const {
        if (!shots) return 0;
        if (batch_uses_single_route(shots)) return single_kernels_.width;
        const int resolved = batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::ForceSingle>(0);
        return batch_lanes(shots, batch_team(shots, resolved));
    }
    // The first read after a one-shot call on a path team adds the team's own counts, so a read overlaps no other use
    // of the decoder.
    const Counters& counters() const noexcept {
        add_team_counters();
        return counters_;
    }
    // Counters describe the most recent call, including a rejected one. The
    // native entries reset them before validation; a binding that validates
    // its arguments before reaching them calls this first.
    void reset_call_witness() noexcept {
        counters_.reset();
        uncounted_members_ = 0;
    }
    const std::vector<int>& path_order(int path, int sector) const {
        if (path < 0 || path >= options_.paths || sector < 0 || sector > 1) {
            LDPC_THROW("sector: path/sector index out of range");
        }
        return orders_[order_index(path, sector)];
    }
    // One worker's selected lane arrays (the first workspace): neither the other workers, the terminal solvers, the
    // loops of the joint repair nor the parents of a long correction are counted.
    std::size_t workspace_bytes() const noexcept;
    int worker_cap() const noexcept { return worker_rule_.cap(); }
    // The configuration's path capacity record (decoders/core/path_capacity.hpp): one shot's paths against the
    // threads the path team may run them on at once, one worker a physical core of the process's affinity within
    // the pool cap and the live worker budget. `rounds` above
    // 1: a single shot's paths run in turns. The path count is never lowered to fit; a call's own record is in
    // counters().
    PathCapacity path_capacity() const noexcept;
    int terminal_pool_size() const noexcept { return terminal_pool_.constructed(); }
    // One additional terminal slot's complete price, what the pool admits
    // against its byte budget: its LSD solvers' bounded-retention ceilings
    // (a slot's clones trim at every solve exit), its OSD solvers' ceilings
    // and its scratch. The configured owner is outside the budget.
    std::size_t terminal_slot_byte_ceiling() const noexcept {
        return detail::retained_ceiling_add(terminal_heap_byte_ceiling_,
            sizeof(TerminalState) + sizeof(std::unique_ptr<TerminalState>));
    }
    // Measured heap of each terminal slot, the configured owner first and then
    // every retained pool slot: its solvers' retained-byte census plus their
    // objects, and its scratch capacities. A verification read-back: each
    // pool slot's entry stays within terminal_slot_byte_ceiling().
    std::vector<std::size_t> terminal_retained_bytes() const;

private:
    using ParentList = sector_detail::ParentList;
    using LsdSolver = detail::LsdSolverAdapter<T>;
    using OsdSolver = detail::OsdSolverAdapter<T>;
    // Width-independent terminal state, shared by the scalar and SIMD route
    // of the same worker. Worker zero uses the configured owner directly;
    // only additional complete slots enter the byte-capped grow-only pool.
    struct TerminalState {
        std::unique_ptr<LsdSolver> lsd[2];
        std::unique_ptr<OsdSolver> osd[2];
        std::unique_ptr<LsdSolver> lsd_full;
        std::unique_ptr<OsdSolver> osd_full;
        std::vector<std::uint8_t> local_syndrome[2], full_syndrome;
        std::vector<T> local_llrs[2], full_llrs;
    };
    // An array of one worker, on cache lines of its own. A [slot][W] row is one whole vector, which a base off the
    // line would split, and two workers never write to one line. Every array of a workspace is of this kind.
    template <typename U> using LaneVector = ensemble_simd::detail::AlignedVector<U>;
    template <typename Q> struct IntegerState {
        LaneVector<Q> posterior, messages;
        // llr_history = RoundMinimum: this format's round-minimum plane of codes [columns][W] (SectorState::history_rounds
        // counts its iterations)
        LaneVector<Q> history, numbered_history;
        // Where a visit left the plane: whole in `history`, in the posterior itself, or in both, `history` in the numbers
        // of a node layout (LocalVisitArgs). A change of the posterior ends the plane, which the next visit folds anew.
        bool history_on_posterior = false;
        const std::uint16_t* history_number = nullptr;
        bool use_avx2() const noexcept { return kernels.isa == runtime::CpuSimdBackend::Avx2; }
        // The whole plane, written out of a layout's numbers where it stands in them.
        const Q* history_codes() {
            if (history_on_posterior) return posterior.data();
            if constexpr (std::is_same_v<Q, std::int16_t>)
                if (history_number) {
                    history.swap(numbered_history);
                    ensemble_simd::gather_node_lane_words(history.data(), numbered_history.data(), history_number,
                                                          history.size(), use_avx2(), posterior.data());
                    history_number = nullptr;
                }
            return history.data();
        }
        const Q* initial_prior = nullptr; // borrowed immutable codes at this path's scale
        // The int16 code interface's warm prior delta: whether this path's initial codes leave headroom
        // (initial_headroom_i16_), and the codes the latest install started from while they stay unchanged (the
        // initial codes, else null). Together the posterior is exactly those codes plus the stored messages.
        bool prior_headroom = false;
        // With no opposite group every consuming code visit has the same priors: once code_alpha holds them, and
        // whether they are the initial codes.
        bool fixed_aggregate = false, initial_aggregate = false;
        const Q* installed_prior = nullptr;
        // The order `messages` is stored in: -1 CSR edge order, otherwise the
        // slot order of node_layouts_[message_layout] (node_lane_visit). Every
        // reader indexes through the matching CSC map (message_csc).
        int message_layout = -1;
        sector_simd::Kernels<Q> kernels;
        sector_detail::Quantization<Q> quantization;
        bool integer_evidence = false;  // sector_simd::integer_evidence_exact at preparation
        // The code interface of this state's type: the aggregate codes [columns][W],
        // the saturated evidence codes [columns][W], this sector's publication n_q
        // [parents][W] and, in int8 at width 1, the dense publication's per-parent
        // group words [parents] (simd/sector_row_lanes.inc; only this sector's
        // members are ever written, so every other entry stays 0).
        LaneVector<Q> code_alpha, code_evidence, code_n;
        LaneVector<std::int32_t> code_word;
        // The class form of this sector's cycle-0 publication (a width-1 workspace of the gather tables on the
        // deferred route; sector_code_lanes.hpp's CodeClassLanes): the class messages [most slots of an
        // interface + 1] and, while the publication is held in that form, the tables it was published under.
        // Then `code_n` is stale and its bytes are the expansion of the class row over this sector's members
        // (ensure_code_row); a parent-order writer of the row clears the pointer.
        LaneVector<std::int32_t> code_class;
        const sector_detail::CodeClassLanes<Q>* code_class_of = nullptr;
        // Whether a checkpoint thresholded this sector's waiting publication in member order and so left
        // `code_n` unwritten: the publication still waits, and its next reader's writer (a full publication or a
        // threshold's zero fill) defines the row before anything reads it.
        bool code_unwritten = false;
        // Lazy zero: when `code_dirty_valid`, `code_n` is all zero except the rows of the parents of the groups in
        // `code_dirty` (a threshold's listed publication into a cleared row); every other writer clears the flag.
        bool code_dirty_valid = false;
        LaneVector<int> code_dirty;
    };
    struct alignas(128) SectorState {  // two threads can each run a visit on one of a workspace's two
        IntegerState<std::int16_t> i16;
        IntegerState<std::int8_t> i8;
        LaneVector<T> posterior, messages, new_prior, evidence;
        LaneVector<std::uint16_t> syndrome_mask;
        // Width 1 only: syndrome_mask's one lane as a byte a row, the target of the
        // local check's fold (Kernels::local_satisfied_i16).
        LaneVector<std::uint8_t> syndrome_bytes;
        // Whether the sector's latest visit installed a prepared marginal prior
        // in place of `new_prior`, and which one: its path's own (path_alpha0;
        // null reads alpha0). The float prior a restored integer residual
        // (repair_prior_residual) reads.
        bool prior_marginal = true;
        const T* marginal = nullptr;
        LaneVector<std::uint8_t> hard;          // [columns][W]
        // Check state of the current posterior or repaired hard publication until this sector's
        // next visit (or the next tile) invalidates it: `satisfied` holds the
        // locally satisfied lanes, exact in the lanes of `satisfied_known`
        // (every lane after a full hard check; the visited lanes when the
        // visit's last executed iteration ended in its own local check);
        // `hard_valid` says `hard` holds current decisions (including repaired lanes)
        // in every lane. Full-width proof is established before repaired writes.
        std::uint32_t satisfied = 0;
        std::uint32_t satisfied_known = 0;
        bool hard_valid = false;
        // Current-state attempts; successful repaired bytes reuse hard above.
        std::uint32_t repair_attempted = 0;
        // llr_history = RoundMinimum: the latest float visit's plane [columns][W] (llr_history.hpp's signed minimum over
        // its completed iterations; an integer visit folds its codes into its format's plane) and the latest visit's
        // iterations; zero means no valid plane since the last install. A sector repair reads this plane in
        // place of the final posterior.
        LaneVector<T> history;
        int history_rounds = 0;
    };
    // A workspace's two sectors, each at an address of its own: run_visit_pair hands one over as a pointer.
    struct SectorStates {
        std::unique_ptr<SectorState> at[2] = {std::make_unique<SectorState>(), std::make_unique<SectorState>()};
        SectorState& operator[](std::size_t s) const noexcept { return *at[s]; }
    };
    // One row per (path, lane), with price data only on soft paths.
    // A team claims each path once and shares these rows within a shot.
    // Concurrent shots always have independent storage.
    struct StageRows {
        std::vector<std::uint8_t> hard[2], seed;
        std::vector<sector_detail::PathSupport> first, terminal;
        // An all-int16 cohort with a code interface retains the original checkpoint codes
        // until repair reads them at the saving path's scale.
        std::vector<T> input[2], price_source;
        std::vector<std::int16_t> input16[2], price_evidence;
        std::vector<std::size_t> price_offset;  // each soft path's first lane, counted in the kind of row it keeps
    };

    using CommitVote = sector_detail::CommitVote;
    // The joint repair (sector_decoder_joint.inc): its starts a shot and a class, and the BP iterations of a pass.
    static constexpr int kJointStarts = 8, kJointClassStarts = 2, kJointIterations = 3;
    // One start: the solution of the logical sector it comes from, a repair of `path` at `cycle` with the word of its
    // class; how many of its two passes found a solution, the first one's of the other sector and the second one's of the
    // logical sector; and its correction with the whole price.
    struct JointStart {
        sector_detail::PathSupport logical[2], other, faults;
        std::int64_t price = 0;
        std::uint64_t word = 0;
        int path = -1, cycle = -1, solved = 0;
    };
    // The prepared targets of a hard path's weight over its cycle-0 alpha0, per source sector.
    struct HardTargets {
        double weight = 0.0;
        int table = -1;
        std::vector<T> source[2];
    };
    // What a path left of a shot in its slot (Workspace::kept_valid): nothing, its terminal repair, or its cheapest BP
    // proof, of the whole syndrome or of the proof sector alone, which is held as that sector's groups.
    enum PathEnd : std::uint8_t { kNoEnd, kRepairEnd, kWholeEnd, kSectorEnd };
    struct TeamShare;
    struct Workspace {
        sector_detail::MarginalTable* marginals = nullptr;  // width-1 workspaces only (marginal_tables)
        int width = 1;
        SerialEnsembleMessagePrecision precision = SerialEnsembleMessagePrecision::Float;
        T normalization = T(1); // selected once at the complete-path boundary
        const sector_simd::Kernels<T>* kernels = nullptr;
        SectorStates sector;
        LaneVector<T> n[2];         // sector -> parent messages [parents][W]
        // n[s] holds only zeros (allocation, a hard initial visit's clear) until a publication
        // or a split hand-off writes it: a hard initial visit then skips its clear.
        bool n_zero[2] = {true, true};
        LaneVector<T> cavity;              // [parents][W]
        // An int8 path's interface (sector_phi_table.hpp; null on every other
        // path), its cavity codes [parents][W] and one group's exclusive Phi
        // prefix [max group size][W]. Its codes live in each sector's i8
        // state.
        const sector_detail::SectorCodeInterface* code = nullptr;
        LaneVector<std::int8_t> code_cavity;
        LaneVector<std::int32_t> code_prefix;
        // the cavities' Phi [parents][W], which the exact aggregate writes and
        // the exact extrinsic reads (an int8 or an int16 path's; empty under
        // the min-sum rule)
        LaneVector<std::int32_t> code_cavity_phi;
        // The i8 exact rule's all-groups route (a width-1 int8 table that
        // reads it): the interface's two sector layouts (null otherwise), the
        // member-order cavities and their Phi [max layout members] and one
        // widened input row [max(parents, columns)]; code_prefix then holds
        // [max group size][16]. Visit scratch, never state.
        const sector_detail::CodeGroupLanes<std::int8_t>* code_lanes = nullptr;
        LaneVector<std::int32_t> code_lane_cavity, code_lane_phi, code_lane_stage;
        // [chunks][16]: each group lane's least cavity code, kept by the all-groups aggregate for the deferred
        // threshold
        LaneVector<std::int32_t> code_lane_min;
        // [chunks]: the lanes whose group has negative evidence, as bits; zero outside member_thresholds
        LaneVector<std::uint16_t> code_lane_negative;
        // The last visit's priors as changes to those of a shot without detection events (quiet_aggregate): the rows of
        // sector_simd::QuietArgs, of which the changes and the marks are zero between two passes, and the sector the
        // latest pass served (-1: none since the path began, or its rows were written since). While it serves one, that
        // sector's cavities and the other sector's messages stand in no row.
        LaneVector<std::int32_t> quiet_change;
        LaneVector<std::uint8_t> quiet_marks;
        LaneVector<int> quiet_marked;
        LaneVector<std::int16_t> quiet_limit;
        int quiet_sector = -1;
        // The rows of the second half of its first pass, where another member of the path team takes that half.
        LaneVector<std::int32_t> quiet_more_change;
        LaneVector<std::uint8_t> quiet_more_marks;
        LaneVector<int> quiet_more_marked;
        // The feedback sector whose cavities determine the signs. Use 2 for
        // the independent pair's list, and -1 for a dense threshold pass.
        int threshold_sector = -1;
        // An int16 path's code interface (sector_int16_codes; null
        // otherwise), its lanes
        // and its cavity codes [parents][W]; its codes live in each sector's
        // i16 state.
        const sector_detail::BasicCodeInterface<std::int16_t>* code16 = nullptr;
        const sector_detail::CodeGroupLanes<std::int16_t>* code_lanes16 = nullptr;
        LaneVector<std::int16_t> code_cavity16;
        // A multi-lane exact code interface's [columns][W]: each group's least cavity code per lane, kept by
        // the aggregate for the deferred threshold after a consuming visit (empty otherwise)
        LaneVector<std::int32_t> code_group_min;
        // A multi-lane code interface's [columns of sector 0 + sector 1][W] lane bounds of the deferred cycle-0
        // threshold (sector_simd::ThresholdArgs::scratch; empty otherwise)
        LaneVector<std::int32_t> code_threshold_bound;
        // A code path's publication waits for a reader (publish_pending): `pending` marks a sector's
        // visit whose publication has not run, and a checkpoint's threshold publishes only what can hold a
        // negative belief (publish_threshold): `publish_list` the groups or, after a consuming visit, the
        // chunks, `publish_marked` their marks and `negative_groups` the groups passing the evidence
        // test. A float exact path also defers publications (defers_float_publication, publish_float_threshold).
        // `defer` is the path's route (bind_path).
        bool defer = false;
        const TeamShare* share = nullptr;  // on the path team, what this path may give to other threads
        bool pending[2] = {false, false};
        bool pending_initial[2] = {false, false};
        LaneVector<int> publish_list[2], negative_groups[2];
        LaneVector<std::uint8_t> publish_marked[2];
        // Width-1 row lanes (simd/sector_row_lanes.inc): the integer visit's
        // int32 posterior [local columns plus optional staging for the
        // x86 row lane's predecessor links] and one row of values
        // [max local row degree rounded up to 16]. Visit scratch,
        // never state.
        LaneVector<std::int32_t> posterior32, row_stash;
        // The int16 staging of a node lane (NodeLaneLayout::reads).
        LaneVector<std::int16_t> posterior16;
        // The int16 node-lane visit (node_lane_visit): one sector's messages in
        // CSR order while their storage order changes, one tile's pass-one cache
        // and the tile syndrome masks of every layout in node_layouts_ [layout][tiles
        // of the largest], each built once per shot: `node_tile_shot` [layout] the
        // value of `loaded_shots` (load_tile's count, from 1) it was built for.
        // Visit scratch, like the above.
        LaneVector<std::int16_t> node_c2b, node_pass_one;
        LaneVector<std::uint32_t> node_tile_syndrome;
        LaneVector<std::uint64_t> node_tile_shot;
        std::uint64_t loaded_shots = 0;
        // Scratch of a flooding or vertical visit (sector_simd::LocalVisitArgs::scratch), sized for the larger sector, in
        // the path's local format. Never state; empty where every visit is horizontal.
        LaneVector<T> scratch;
        LaneVector<std::int16_t> scratch16;
        LaneVector<std::int8_t> scratch8;
        LaneVector<double> cavity_phi;  // exact rule: phi(|m_{j->s}|) [parents][W], double whatever T is
        LaneVector<double> exact_prefix; // one group's cancellation-free prefix sums, reused per lane
        LaneVector<std::uint8_t> group_parity;               // [columns][W]
        LaneVector<int> group_zero;                          // [columns][W]
        LaneVector<int> group_zero_j;                        // [columns][W]
        // exact_math = Lane: T-precision phi(|m_{j->s}|) (0 for a zero
        // member) in padded member order (the width-1 all-groups route) and
        // one group's exclusive prefix sums [max group size][W], in place of the double
        // tables above; the per-group bodies keep each member's phi
        // [members][W] and zero/sign lane masks [members] in member order,
        // and form the cavity from `lane_other` (the visit's other-sector
        // messages) in the aggregate.
        LaneVector<T> lane_cavity_phi, lane_prefix, lane_member_phi;
        // [chunks][16]: each group lane's least cavity, kept by the width-1 all-groups aggregate for the threshold of
        // a deferred consuming publication (publish_float_threshold)
        LaneVector<T> lane_cavity_min;
        LaneVector<std::uint32_t> lane_member_mask;
        const T* lane_other = nullptr;
        LaneVector<std::uint8_t> lift_seed, lift_out, lift_u, lift_residual;
        sector_detail::FlipSet flips;  // empty between uses: a lift's parents, or a candidate's groups
        LaneVector<int> candidate;     // [parents, or a sector's rows] the list last formed
        // W > 1: the tile lift's lane words, local [groups], output [parents] and residual [groups + 1],
        // sized on the first tile lift (evaluate_candidates)
        LaneVector<std::uint16_t> lift_words;
        LaneVector<std::uint8_t> shifted;       // [W][detectors]
        LaneVector<std::uint16_t> det_mask;     // [detectors] lane bitmask of the shifted syndrome
        // W = 1: the detectors that fire in the shifted syndrome, ascending, and how many of them each sector holds.
        LaneVector<int> fired;  // [detectors]
        int fired_in[2] = {0, 0};
        LaneVector<std::uint16_t> parent_mask;  // [parents] lane bitmask of the thresholded beliefs
        LaneVector<int> nonzero_parents;        // [parents] ascending j with a nonzero parent_mask word
        int nonzero_count = 0;  // length of the current threshold list, retained across identical checkpoints
        LaneVector<int> lift_nonzero;  // W = 1 lists set groups. Wider tiles list parents in the lifted output.
        // Whether parent_mask's nonzero words are exactly those of mask_list (the member-order thresholds write
        // the words of the parents they find and clear the list before); a dense threshold pass clears the flag.
        bool mask_listed = false;
        LaneVector<int> mask_list, mask_next;  // (mask_next: the parents a listed threshold found, before they are applied)
        // Violated proof-sector lanes for these thresholds, kept with memo_bad.
        std::uint32_t proof_bad = 0;
        LaneVector<double> lane_cost;           // [W] per-lane configuration cost (the thresholded beliefs, then the tile lift's lanes)
        // The path's previous checkpoint (evaluate_candidates; bind_path clears it): set only where its
        // thresholds read zero messages on the float interface, with their unproven lanes, the lanes it lifted,
        // those lifts' feasible lanes and both sectors' hard bytes [columns][W] then (sized on first use).
        bool memo_valid = false;
        std::uint32_t memo_bad = 0, memo_lifted = 0, memo_feasible = 0;
        LaneVector<std::uint8_t> memo_hard[2];
        LaneVector<const std::uint8_t*> syndrome_rows;  // per lane (original)
        std::vector<std::uint8_t> unpacked_rows;  // [lanes][D] a packed batch's rows of the tile, for syndrome_rows
        std::vector<sector_detail::PathSupport> best_support;  // [W]
        LaneVector<double> best_cost;
        LaneVector<std::uint8_t> best_valid, best_route;
        LaneVector<std::uint8_t> best_tier;  // 1: a logical-sector-only (tier-2) candidate (proof = logical_sector)
        LaneVector<int> best_path, best_cycle;
        // correction_limit > 0 only: the best_* arrays carry 2 + C blocks of W lanes (C = checkpoints). Block 0
        // is the lane's answer (while a path runs, that path's own best); block 1 + c keeps the best candidate of the
        // paths converged at checkpoint c, and the last one the repaired candidates. path_conv is the running path's convergence checkpoint per lane
        // (INT_MAX: none), conv_count [lane][c] the paths run so far that converged by checkpoint c, and k_bound
        // the first c where K of them had (INT_MAX: none): a lane stops there, since a path still running then
        // cannot converge by the final cutoff.
        LaneVector<int> path_conv, conv_count, k_bound;
        // arrival_cutoff on the path team: whether the running path converged within the first K tickets
        // (admitted). On the path team, whether the settled test stopped the running path (cut): such a path is
        // no candidate, so it runs no repair, whatever count the caller reads after it.
        bool arrival_admitted = false;
        bool path_cut = false;
        // A path-team path's settled test for the running visit (run_path sets it), passed to the visit kernel's
        // iteration loop and to the code interface's aggregate and deferred publications, and whether it ended that
        // visit early; the checkpoint's evaluation reads the same test at its boundaries, and whether it ended
        // there having proved nothing (evaluate_candidates).
        bool (*visit_stop)(const void*) noexcept = nullptr;
        // The same test where it also chooses the route of a pass between the visits: with it an aggregate keeps every
        // member's cavity and a checkpoint publishes before its threshold. Null under votes_: there the passes keep
        // their faster routes, and the aggregate, the publications and the first checkpoint's threshold read visit_stop
        // between their slices.
        bool (*pass_stop)(const void*) noexcept = nullptr;
        const void* visit_stop_context = nullptr;
        // The part of the test a loop reads that is too short for a call (HorizontalBatchInput::cutoff): the shot does
        // not need path `cutoff_path` once *cutoff is below it. Null where no other path can end the running one.
        const std::atomic<int>* cutoff = nullptr;
        int cutoff_path = 0;
        bool visit_stopped = false;
        bool evaluation_stopped = false;
        // The first-stage repair (first_stage_repair()). Per [path][W]: whether the path proved nothing at
        // checkpoint 0 and its state there was saved; per sector its repair inputs [path][W][local columns],
        // whether it was locally satisfied and its hard bytes [path][W][columns]; the thresholds as a
        // whole-syndrome lift's seed [path][W][parents]. Then each path's terminal repair [path][W] with
        // its configuration cost, and the lanes a BP checkpoint of any path proved.
        std::shared_ptr<StageRows> stages;
        // Local flags guard reads and identify the paths assigned to this worker.
        LaneVector<std::uint8_t> stage0_saved, stage0_satisfied[2];
        // ... and each saved state's repair [path][W], whether it succeeded, and its configuration cost
        LaneVector<std::uint8_t> stage0_ok;
        LaneVector<double> stage0_cost;
        LaneVector<std::uint8_t> kept_valid;  // PathEnd: stages->terminal holds a proof there too (joint_proofs_)
        LaneVector<double> kept_cost;
        std::uint32_t lanes_proved = 0;
        // The unique-optimum exit (unique_exit_), armed by run_tile's `exit`: the
        // lanes whose best is a BP proof the model certifies as the one cheapest correction (consider), the lanes
        // whose first such proof was checked, and the certificate's lists and scratch (SectorModel::unique_optimum;
        // prepare_unique_exit).
        bool exit_armed = false;
        std::uint32_t certified = 0;
        std::uint32_t checked = 0;
        // The first of a batch's two rounds of tiles: whether the lanes the exit keeps may leave the tile at a
        // checkpoint of its first path (sector_detail::tile_leaves), those that did, and which of them that path had
        // proved without a certificate. Nothing of theirs is published.
        bool leave = false;
        std::uint32_t left = 0;
        std::uint32_t left_proved = 0;
        // What a path does at its first checkpoint for the first-stage repair: it saves its state (save_first_stage), or
        // it saves nothing, where another workspace ends the shot, or it runs again for that state alone and ends there.
        enum class FirstStage : std::uint8_t { Save, Skip, Only } first_stage = FirstStage::Save;
        // A batch tile of int16 node visits (node_visits): the worker's width-1 workspace, on which run_path finishes a
        // path's last few lanes (finish_whole), and those lanes of the running path, whose repair ran there too.
        Workspace* one = nullptr;
        std::uint32_t finished = 0;
        // votes_ > 0: `own` marks the lanes the running path proved at a checkpoint, `own_vote` holds its cheapest
        // proof there; per lane the words of the paths so far [W][paths] and their count, and the cheapest of their proofs.
        std::uint32_t own = 0;
        std::vector<CommitVote> own_vote, best_vote;  // [W]
        LaneVector<std::uint64_t> vote_words;
        LaneVector<int> vote_count;
        LaneVector<int> optimum_scratch;  // [detectors]: a tile lane's fired detectors
        LaneVector<double> optimum_y;     // [detectors]
        // ensemble_b_price: `stash_lanes` holds the lanes of the running path whose price row is taken at the
        // path's end (stash_price). The selection's proof-sector aggregate abar
        // [groups], computed for a group only when a candidate needs it: `price_stamp` the selection that
        // computed it (`price_generation`), `price_sums` the messages of its parents, each over the paths.
        std::uint32_t stash_lanes = 0;
        LaneVector<double> price_abar, price_sums;
        LaneVector<std::uint32_t> price_stamp;
        std::uint32_t price_generation = 0;
        LaneVector<std::uint8_t> zero_syndrome_row;
        TerminalState* terminal = nullptr;
        // The joint repair of one shot (joint_repair). `candidates` are its paths' ends and first stages, held by the
        // paths' slots as faults, or as groups of the logical sector (`groups`), with the word of each one's class.
        // `ran`: the workspace holds no path's state any more.
        struct Joint {
            struct Candidate {
                double price;
                std::uint64_t word;
                ParentList held;
                bool groups;
                int path, cycle;
            };
            std::vector<Candidate> candidates;
            std::array<JointStart, kJointStarts> starts;
            sector_detail::JointJoin join;
            sector_detail::JointLoopScratch loops;
            std::vector<int> faults;
            bool ran = false;
        } joint;
        // hard_reweight: whether the bound path runs it and with which targets, one lane's source row, the touched and
        // changed target columns, and per column a changed mark (zero between installs) and the old prior.
        bool hard = false;
        const HardTargets* targets = nullptr;
        LaneVector<std::uint8_t> hard_row, hard_mark;
        LaneVector<int> hard_touched, hard_changed;
        LaneVector<T> hard_old;
        // Row repair (sector_row_repair): per lane, the first-two and combined row sums [sector][column][W] over
        // the paths that proved nothing, the paths summed into each and their threshold votes [parents][W]; one
        // lane's row [column] before its solve.
        LaneVector<T> row_first[2], row_combined[2], row_value[2];
        LaneVector<int> row_first_paths, row_paths;
        LaneVector<std::uint16_t> row_votes;
        // A worker in an open path job may never enter. Only a workspace loaded for this call
        // contributes counters or checkpoint states. Keep the stamp with the counters the caller sums.
        alignas(128) std::uint64_t team_call = 0;
        Counters counters;
        // lsd_refine > 0: the lanes of the current tile a refined solve collected on / filled its arena on,
        // folded into the shot counters as each lane's route is counted.
        std::uint32_t refine_lanes = 0U, refine_full_lanes = 0U;
#if defined(__APPLE__)
        // Between the counters above and the workspace of the next worker (AlignedAllocator::allocate).
        std::uint8_t unused_line[ensemble_simd::detail::kCacheLineBytes] = {};
#endif
    };
    // What each of the first `leaders` paths of the path team gives to other members: its two initial visits side by side
    // (`visits`) and half of what its last visit reads (`halves`). A later path takes such a half before its own last visit.
    struct PathParts {
        detail::TeamParts visits, halves;
    };
    struct TeamShare {
        PathParts* paths;  // [path]
        int path, member, leaders;
        detail::TeamParts& visits() const noexcept { return paths[path].visits; }
        detail::TeamParts& halves() const noexcept { return paths[path].halves; }
    };

    // validate_preparation's checks, keeping the pass plan and the orders they build for the constructor.
    struct Prepared {
        SectorPassPlan passes;
        std::vector<std::vector<int>> orders;  // [path * 2 + sector]
        std::shared_ptr<sector_detail::HardReweightPlan> reweight;  // some path runs hard_reweight
    };
    static Prepared prepare(const std::shared_ptr<const SectorModel>& model,
                            const SectorOptions<T>& options);
    template <typename Real>
    void install_llrs(std::span<const Real> llrs);
    // Everything that follows from the priors of model_ and reweight_, written in place: the constructor and
    // install_llrs fill it here alone. The workspaces take their share in bind_priors.
    void set_priors();
    void bind_priors(Workspace& ws) const;
    void certify_finiteness();
    static std::size_t state_bytes(const SectorState& st) noexcept;
    void build_repair_templates();
    // The LSD refinement's priors (options_.lsd.lsd_refine > 0): each sector
    // solver its group priors alpha0, the full fallback the model's priors;
    // the arena joins the terminal pool's price.
    void prepare_refine_priors();
    // An additional slot's price for one of its terminal solvers: an LSD
    // solver's bounded-retention ceiling (clone_terminal bounds the slot's LSD
    // clones), an OSD solver's own ceiling.
    template <typename Solver>
    static std::size_t slot_solver_ceiling(const Solver& solver) noexcept {
        if constexpr (requires { solver.bounded_retained_byte_ceiling(); })
            return solver.bounded_retained_byte_ceiling();
        else
            return solver.retained_byte_ceiling();
    }
    // Admit the clones a team of `workers` needs (worker 0 is the owner) and
    // return the team the byte budget affords; a narrower team records its
    // admission and the reason in counters_.team_narrowing.
    int prepare_terminal_workers(int workers);
    TerminalState& terminal_for_worker(int worker) noexcept;
    std::unique_ptr<TerminalState> clone_terminal() const;
    void allocate_terminal_scratch(TerminalState& terminal) const;
    Workspace& workspace(int index);
    void allocate_workspace(Workspace& ws, const sector_simd::Kernels<T>& kernels,
                            TerminalState& terminal, std::shared_ptr<StageRows> shared = {}) const;
    void prepare_workspaces(int workers);
    std::size_t round_bytes() const noexcept;
    std::size_t priced_workspace_bytes() const noexcept;
    static std::size_t exchange_bytes(const Workspace& ws) noexcept;
    int batch_team(std::size_t shots, int resolved) const noexcept;
    int batch_lanes(std::size_t shots, int workers) const;
    // Whether a batch worker may decode whole int16 shots on the single-shot table. An explicit lane width keeps the tiles.
    bool whole_shot_options() const noexcept {
        return options_.force_lane_width == 0 && !options_.cuda_twin && !options_.path_refill && !options_.correction_limit &&
               every_path_stores(SerialEnsembleMessagePrecision::Int16) && i16_message_bound() >= 0;
    }
    // Whether every order that holds rows has a layout in the node-lane bank: its visits fill the vectors with rows of one
    // shot.
    bool node_lanes() const noexcept {
        for (std::size_t i = 0; i < orders_.size(); ++i)
            if (!orders_[i].empty() && node_layout_of_order_[i] < 0) return false;
        return true;
    }
    // Whether its visits fill lanes within one shot: serial visits row by row, in those layouts or in generated layers.
    bool node_visits() const noexcept { return whole_shot_options() && !column_batch() && (options_.layered || node_lanes()); }
    // The share of the first `paths` paths' visits that go column by column (vertical paths). Within one shot such a visit
    // leaves most lanes empty.
    double column_visits(int paths) const noexcept {
        int columns = 0, visits = 0;
        for (int path = 0; path < paths; ++path)
            for (int s = 0; s < 2; ++s) {
                if (model_->local_graph(s).columns == 0) continue;
                ++visits;
                columns += sector_path_axis(options_, path, s) == SectorAxis::Vertical;
            }
        return visits ? static_cast<double>(columns) / visits : 0.0;
    }
    // Whether they set a batch's pace: their share times the lanes of a tile is two or more. The paths every shot runs count,
    // the first one where the first valid path ends a shot and `correction_limit` of them where that many do.
    bool column_batch() const noexcept {
        const int paths = options_.correction_limit ? options_.correction_limit : options_.paths;
        return column_visits(options_.stop_at_first_valid_path ? 1 : paths) * kernels_.width >= 2.0;
    }
    bool every_path_stores(SerialEnsembleMessagePrecision precision) const noexcept {
        return std::all_of(path_precisions_.begin(), path_precisions_.end(),
                           [precision](auto own) { return own == precision; });
    }
    // Whether a path's messages between the sectors run in T: a float path's do, and an int16 path's unless
    // sector_int16_codes gives them codes. Only then a workspace holds their state, and the decoder the exclusions of
    // their first cycle (excl0_*, exact_lanes_, the rule tables' excl_*).
    bool float_interface() const noexcept {
        return std::any_of(path_precisions_.begin(), path_precisions_.end(), [this](auto own) {
            return own == SerialEnsembleMessagePrecision::Float ||
                   (own == SerialEnsembleMessagePrecision::Int16 && !sector_int16_codes(options_));
        });
    }
    // Whether a round sends beliefs between the sectors: both hold columns, and not every path runs hard_reweight.
    bool sectors_exchange() const noexcept {
        return model_->local_graph(0).columns != 0 && model_->local_graph(1).columns != 0 &&
               std::any_of(path_exchange_.begin(), path_exchange_.end(),
                           [](const auto& own) { return own.policy != SectorPriorPolicy::HardReweight; });
    }
    // Whether whole int16 shots run at their best rate, which the price of a tile's rounds (rounds_fit) assumes: horizontal
    // paths in generated layers, checked after every iteration, codes with headroom for 16-bit posteriors, and beliefs that
    // cross by the exact rule only where a visit reads them.
    bool best_whole_rounds() const noexcept {
        const auto headroom = [](const auto& blocks) { return std::find(blocks.begin(), blocks.end(), 0U) == blocks.end(); };
        return options_.layered && options_.local_check_interval == 1 && column_visits(options_.paths) == 0.0 &&
               headroom(initial_headroom_i16_[0]) && headroom(initial_headroom_i16_[1]) && cycle0_positive_ &&
               options_.intervisit_repair == SectorIntervisitRepair::Off && options_.fallback == SectorFallback::None;
    }
    bool whole_shots_lead() const;
    // Whether every batch deals whole shots: on NEON, where a tile carries four lanes.
    bool node_batch() const noexcept { return kernels_.isa == runtime::CpuSimdBackend::Neon && node_visits(); }
    void prepare_single_workspaces(int members);
    Workspace& whole_workspace(int index);
    void prepare_whole_workspaces(int workers, std::size_t shots);
    // The table of first visits that the width-1 workspaces share, built on first use. Null where the plan has none.
    sector_detail::MarginalTable* marginal_tables();
    Workspace& single_workspace(int index);
    void add_team_counters() const noexcept;

    // Tile execution.
    void load_tile(Workspace& ws, const std::uint8_t* const* rows, int lanes) const;
    // One path on the lanes of a tile:
    // - Visits 0 and 1: both sectors run on their initial marginal priors, and neither reads the other.
    // - Each later visit: the sector takes the other's latest publication through the sparse parent interface, installs
    //   its prior (warm: over its own messages; cold: afresh), runs a bounded number of local min-sum iterations and
    //   publishes in turn. A path under hard_reweight publishes nothing: it hands over certified rows
    //   (hard_reweight_prior).
    // - Checkpoints, after both initial visits and after each later one: two candidates are checked against the original
    //   syndrome, the thresholded beliefs of both sectors and the lift of locally valid hard decisions. The proof of
    //   lowest configuration cost sum lambda_j f_j is kept, then by content, then the earlier path and cycle.
    // A path has row or column orders and a direction of its own. Path 0 runs the identity order, or the lead colour
    // blocks when layered, and path k is the same in every ensemble that holds it.
    // `converged` (correction_limit on the batch-one path team): [checkpoint] the paths the team has
    // seen converge by it; a path not converging at a checkpoint where that count reaches K stops there.
    // `arrival` (arrival_cutoff on the batch-one path team): the team's tickets, one per converged path;
    // the path stops at a visit boundary once they reach correction_limit, and is
    // admitted when its first ticket is below it (ws.arrival_admitted; ws.path_cut when a settled test stopped it).
    std::uint32_t run_path(Workspace& ws, int path, std::uint32_t lanes, bool rederive = false,
                           const std::atomic<int>* cutoff = nullptr, int* converged = nullptr,
                           std::atomic<int>* arrival = nullptr) const;
    // A path's numerics (precision, normalisation, integer scales, the code interface) on a workspace.
    // `joint`: for a pass of the joint repair, in the path's layers and numerics with joint_targets_.
    void bind_path(Workspace& ws, int path, bool joint = false) const;
    // Whether a path's visits 0 and 1 can run side by side: both run on the marginals with no checkpoint between them,
    // on different sectors, and without intervisit repair.
    bool splits_pair(int path) const noexcept;
    // The edge updates of a path's visit.
    std::int64_t visit_work(int path, int index) const {
        const SectorPassPlan::Visit& visit = pass_plan_->visits(path)[static_cast<std::size_t>(index)];
        return std::int64_t{visit.iterations} * model_->local_graph(visit.sector).edge_count;
    }
    // The least work of a path's second visit for which a path team's members share its initial visits. The other member
    // reads the path's tables and leaves its state in its own cache, so a hand-over costs as much as some 2,500 edge
    // updates where cores share no cache below the last level.
    static constexpr std::int64_t kSharedVisitEdges = 4096;
    // Visits 0 and 1 of such a path as two parts of the team (Workspace::share).
    void run_visit_pair(Workspace& ws, int path, std::uint32_t lanes) const;
    static std::uint64_t& route_count(Counters& counters, SectorRoute route) noexcept;
    void run_sector_visit(Workspace& ws, int path, int s, const T* source_other,
                          bool warm, bool initial, int iterations, std::uint32_t lanes, bool final_visit = false) const;
    void build_initial_tables();
    void build_integer_initial_priors();
    void exact_aggregate(Workspace& ws, int s, std::uint32_t lanes) const;
    void exact_aggregate_boxplus(Workspace& ws, int s, std::uint32_t lanes) const;
    void exact_extrinsic(Workspace& ws, int s, std::uint32_t lanes, bool initial, T* out) const;
    void exact_extrinsic_initial(Workspace& ws, int s, std::uint32_t lanes, T* out,
                                 const LaneVector<int>* listed = nullptr) const;
    void exact_aggregate_lane(Workspace& ws, int s, std::uint32_t lanes) const;
    void exact_extrinsic_lane(Workspace& ws, int s, std::uint32_t lanes, bool initial, T* out) const;
    // A consuming visit's lane extrinsic, of the listed chunks only on the width-1 all-groups route when set.
    void exact_extrinsic_chunks(Workspace& ws, int s, std::uint32_t lanes, T* out, const LaneVector<int>* chunks) const;
    void exact_extrinsic_boxplus(Workspace& ws, int s, std::uint32_t lanes, bool initial, T* out) const;
    // The full hard check (decisions and local syndrome, every lane), and
    // the reuse rules around it: invalidate on a visit or tile load, record
    // a visit's own final local check, check only when a requested lane is
    // not known, export the decision bytes only when a consumer reads them.
    void sector_hard_check(Workspace& ws, int s) const;
    // Calls `run(kernels, args)` on sector s's local state in the path's format. `run` writes the decision bytes.
    template <typename Run> void write_hard_bytes(Workspace& ws, int s, const Run& run) const;
    static void invalidate_hard_state(SectorState& st) noexcept;
    static void record_local_check(SectorState& st, int width, int check_interval, int iterations_executed,
                                   std::uint32_t satisfied_mask, std::uint32_t lanes) noexcept;
    void ensure_satisfied(Workspace& ws, int s, std::uint32_t lanes) const;
    void ensure_hard_bytes(Workspace& ws, int s) const;
    // `installed`: the leading local columns the i8 min-sum aggregate already
    // installed (its fused warm install); the prior install skips them.
    template <typename Q> void quantized_visit(Workspace& ws, int path, int s,
        bool warm, bool initial, int iterations, std::uint32_t lanes, IntegerState<Q>& state,
        int installed = 0) const;
    // One immutable local order per path and sector, shared by every visit.
    static std::size_t order_index(int path, int sector) noexcept {
        return static_cast<std::size_t>(path) * 2U + static_cast<std::size_t>(sector);
    }
    // The int16 horizontal visit at width 1 through the BP node-lane iteration.
    // Its posterior is staged in int32 words, or in int16 ones on a layout with reads (posterior16).
    void node_lane_visit(sector_simd::LocalVisitArgs<std::int16_t>& a, Workspace& ws,
                         const sector_simd::Kernels<std::int16_t>& kernels, int layout,
                         bool use_avx2, bool cold) const;
#if defined(__aarch64__)
    // Whether that visit runs on the NEON row method (node_lane_iteration_neon_i16_row): every cap that admits
    // NEON, unnamed included. The slot-argmin object stays the fallback where the row entry declines.
    bool node_lane_round_row() const noexcept {
        return runtime::backend_cap_allows(options_.backend_cap, runtime::CpuSimdBackend::Neon);
    }
#endif
    // The int16 pair iteration's message bound and admission (sector_kernels.inc, horizontal_iteration_pairs), taken
    // where a workspace binds its visit body. C_max is the largest cap code over the int16 paths (-1 when one of
    // them is not at the storage cap 32767); every stored message of an int16 tile lies within it (zeros from
    // preparation and the cold install, an iteration's transform within its path's cap code). The body is admitted
    // when 2 C_max <= 32767 and no row of `g` names a column twice.
    int i16_message_bound() const noexcept;
    bool pair_iteration_admitted(const SectorGraph& g) const;
    // Re-store an int16 state's messages in `layout`'s order (-1: CSR).
    void reorder_messages(IntegerState<std::int16_t>& state, int layout, std::int16_t* scratch, int edges) const;
    const int* message_csc(int layout, const SectorGraph& g) const noexcept {
        return layout < 0 ? g.csc_edge.data() : node_csc_slot_[static_cast<std::size_t>(layout)].data();
    }
    void build_node_lane_bank();
    // The code interface's aggregate (cavity and alpha codes, and with `install`
    // the min-sum rule's warm install of the group columns) and publication,
    // for code type Q: those of an int8 path or of an int16 path.
    template <typename Q> void code_aggregate(Workspace& ws, int s, bool install, bool settled = false) const;
    template <typename Q> void code_publish(Workspace& ws, int s, bool initial, const LaneVector<int>* listed = nullptr,
                                            bool settled = false) const;
    // The priors of sector `s` on a path's last visit straight from the evidence of the other sector's first cycle, as
    // changes to a quiet exchange; false, with nothing done, where the path has none. It reads the settled test, as
    // code_aggregate does with `settled`. quiet_thresholds is then the checkpoint's member_thresholds.
    bool quiet_aggregate(Workspace& ws, int s) const;
    int quiet_thresholds(Workspace& ws) const;
#ifdef LDPC_SECTOR_SPLIT_TESTING
    // The priors of sector `t` and every parent's belief after a quiet aggregate, from the interface's definition alone.
    void quiet_reference(const Workspace& ws, int t, std::vector<int>& alpha, std::vector<int>& belief) const;
#endif
    // A sector's publication in parent order: expands a class-form publication into `code_n` (the row the full
    // publication writes); ensure_code_rows does both sectors of the path's code interface, for a reader of the rows.
    template <typename Q> void ensure_code_row(Workspace& ws, int s) const;
    void ensure_code_rows(Workspace& ws) const;
    template <typename Q> bool defers_publication(const Workspace& ws) const noexcept;
    template <typename Q> void publish_threshold(Workspace& ws) const;
    // Determine the signs from the last aggregate and return the size of the
    // ascending list of negative parents, as in a dense two-row threshold (kThresholdsCut: the settled test held).
    static constexpr int kThresholdsCut = -2;
    template <typename Q> int member_thresholds(Workspace& ws) const;
    // The first checkpoint screens groups by the least prior, evaluates the surviving parents
    // into mask_next and applies the list to parent_mask. Both checkpoints share that last step.
    template <typename Q> void initial_threshold(Workspace& ws) const;
    template <typename Q> int listed_thresholds(Workspace& ws) const;
    int apply_listed_thresholds(Workspace& ws) const;
    // The one-lane forest lift of the local hard bytes from parent_mask's nonzero list as the seed, or none:
    // LiftPlan::lift's correction and verdict, each seeded endpoint and each set group bit walked to its root where
    // those walks are at most as long as the forest's schedule, the schedule itself otherwise.
    std::optional<ParentList> lift_listed(Workspace& ws) const;
    // The forest lift of a repair's groups (lift_u) from `seed`, or none, counted as infeasible. The groups are locally
    // certified (a local check or a certified local solve), so H_s = Hbar_s A_s and A f = u prove the original syndrome.
    std::optional<ParentList> lift_repair(Workspace& ws, int lane, const std::uint8_t* seed) const;
    // SectorModel::canonical_lift of the proof sector's `groups`.
    ParentList canonical_parents(Workspace& ws, ParentList groups) const;
    // The set positions of a row of zeros and ones, ascending, in `out`.
    ParentList set_positions(const std::uint8_t* row, int n, LaneVector<int>& out) const noexcept {
        return {out.data(), static_cast<std::size_t>(kernels_.set_bytes(row, n, out.data()))};
    }
    // Lane `lane` of a list of parents: those whose word in `masks` holds its bit.
    ParentList lane_parents(Workspace& ws, int lane, const std::uint16_t* masks, ParentList list) const noexcept;
    // A float exact path's publications wait for their reader the same way, and its checkpoint threshold
    // publishes only the groups whose parents can hold a negative belief.
    bool defers_float_publication(const Workspace& ws, int path) const noexcept;
    void publish_float_threshold(Workspace& ws) const;
    void publish_pending(Workspace& ws, int s, bool settled = false) const;
    // A local graph as the kernels read it.
    static sector_simd::Geometry geometry(const SectorGraph& g) noexcept {
        return {g.rows, g.columns, g.edge_count, g.max_col_degree, g.csr_ptr.data(), g.csr_ind.data(),
                g.csc_ptr.data(), g.csc_row.data(), g.csc_edge.data()};
    }
    // Lane `lane` of the first `n` rows of a plane [..][width].
    template <typename In, typename Out>
    static void copy_lane(const In* plane, int width, int lane, std::size_t n, Out* out) noexcept {
        if (width == 1) std::copy_n(plane, n, out);
        else for (std::size_t i = 0; i < n; ++i) out[i] = plane[i * static_cast<std::size_t>(width) + static_cast<std::size_t>(lane)];
    }
    template <typename Q> static IntegerState<Q>& code_state(SectorState& st) noexcept {
        if constexpr (std::is_same_v<Q, std::int8_t>) return st.i8; else return st.i16;
    }
    template <typename Q> static const sector_detail::BasicCodeInterface<Q>& code_interface(const Workspace& ws) noexcept {
        if constexpr (std::is_same_v<Q, std::int8_t>) return *ws.code; else return *ws.code16;
    }
    // The all-groups lanes of the path's interface, one per sector, or null.
    template <typename Q> static const sector_detail::CodeGroupLanes<Q>* group_lanes(const Workspace& ws) noexcept {
        if constexpr (std::is_same_v<Q, std::int8_t>) return ws.code_lanes; else return ws.code_lanes16;
    }
    template <typename Q> static Q* code_cavity(Workspace& ws) noexcept {
        if constexpr (std::is_same_v<Q, std::int8_t>) return ws.code_cavity.data(); else return ws.code_cavity16.data();
    }
    // The configured sector / full solver of a workspace behind one call:
    // the solution row, or nullptr when the solver is absent or unsatisfied.
    // `refine` false: an LSD solve ends at order 0.
    const std::vector<std::uint8_t>* solve_sector(Workspace& ws, int s, int lane, bool refine = true) const;
    // lsd_refine > 0: one LSD solve's refinement statistics into the workspace counters and lane masks, and the
    // masks of a counted lane into the shot counters.
    // The refinement's counts of one solve; `sector` (0 or 1) adds them to that sector's share, -1 (the full fallback)
    // to the totals alone.
    void count_refine(Workspace& ws, const LsdSolver& solver, int lane, int sector) const;
    static void count_refine_shot(Workspace& ws, int lane) noexcept;
    const std::vector<std::uint8_t>* solve_local_lane(Workspace& ws, int s, int lane, bool refine = true) const;
    // An intervisit or auxiliary solve stands as the sector's certified decisions until its next visit.
    bool certified_solves(const Workspace& ws) const noexcept {
        return options_.intervisit_repair != SectorIntervisitRepair::Off || ws.hard;
    }
    // The repair input of local column c of a lane: the float posterior, or the dequantised integer one (plus
    // its prior residual under repair_prior_residual).
    T repair_input(Workspace& ws, int s, int c, int lane) const;
    // repair_input of every local column of a lane into `out`, the format and plane chosen once.
    void repair_inputs(Workspace& ws, int s, int lane, T* out) const;
    void reset_rows(Workspace& ws) const noexcept;
    // Add one path that proved nothing to a lane's rows: `inputs` its repair inputs by sector, f its thresholds.
    void add_to_rows(Workspace& ws, int lane, std::array<const T*, 2> inputs, const std::uint8_t* f) const;
    void accumulate_rows(Workspace& ws, std::uint32_t lanes) const;
    bool repair_row(Workspace& ws, int lane, bool first_two) const;
    bool repair_rows(Workspace& ws, int lane) const;
    void repair_visit(Workspace& ws, int s, std::uint32_t lanes) const;
    const std::vector<std::uint8_t>* solve_full(Workspace& ws, int lane) const;
    std::uint32_t evaluate_candidates(Workspace& ws, int path, int cycle, std::uint32_t lanes) const;
    // proof = logical_sector: the tier-2 checkpoint routes (sector s's original rows on the thresholded
    // beliefs; sector s locally satisfied after a consuming visit), and one tier-2 candidate from u_s.
    std::uint32_t evaluate_logical_sector(Workspace& ws, int path, int cycle, std::uint32_t lanes) const;
    // The candidate is the canonical lift of `groups`, at their sector_cost. `offer_only`: the caller reads no lift back
    // (evaluate_logical_sector), so a candidate consider would reject on (tier, cost) alone is counted and not lifted.
    ParentList consider_sector(Workspace& ws, int lane, ParentList groups, double cost, SectorRoute route,
                               int path, int cycle, bool offer_only = false) const;
    // The proof sector's cost of a set of its groups: the ascending sum of their priors in double.
    double sector_cost(ParentList groups) const noexcept;
    // Keep the correction when it ranks before the lane's best by (tier, cost, content); tier 2 (`sector_only`) ranks
    // after every tier-1 proof.
    void consider(Workspace& ws, int lane, ParentList parents, SectorRoute route,
                  int path, int cycle, double cost, bool sector_only = false) const;
    // Whether the model certifies the lane's best as the one cheapest correction of its syndrome.
    bool one_cheapest(Workspace& ws, int lane) const;
    // votes_ > 0, tiles filled again after each path: an unsettled shot between two of its paths. Its best
    // correction and votes, its refinement marks (count_refine_shot) and its paths' ends: their repairs while no path has
    // proved it, and all of them under joint_proofs_.
    struct VoteCarry {
        struct End {
            double cost;
            int path;
            std::size_t weight;
            std::uint8_t kind;  // PathEnd
        };
        std::size_t shot = 0;
        double cost = 0.0;
        CommitVote best;
        int path = -1, cycle = -1;
        std::uint8_t valid = 0, tier = 0, route = 0, proved = 0, checked = 0, marks = 0;
        std::vector<std::uint64_t> words;
        std::vector<int> support;
        std::vector<End> ends;
        std::vector<int> end_support;  // what their slots hold, one end after the other
    };
    // One checkpoint's proof of the running path, kept where it is the path's cheapest. The result says whether its
    // correction is to be kept too (keep_end).
    bool offer_word(Workspace& ws, int lane, std::uint64_t word, double cost, std::uint8_t tier) const noexcept;
    std::size_t keep_end(Workspace& ws, int path, int lane, PathEnd kind, ParentList held) const {
        const std::size_t at = static_cast<std::size_t>(path) * static_cast<std::size_t>(ws.width) + static_cast<std::size_t>(lane);
        ws.stages->terminal[at].assign(held);
        ws.kept_valid[at] = kind;
        return at;
    }
    // After a path ran on `ran`: files its proofs' words and returns the lanes whose cheapest proof has its votes.
    std::uint32_t settled_lanes(Workspace& ws, std::uint32_t ran, int paths) const;
    // Whether `votes` of the first `paths` paths settle a shot (SectorOptions::commit_votes).
    bool settles(std::ptrdiff_t votes, int paths) const noexcept {
        return votes - (options_.commit_columns.empty() ? paths - votes : 0) >= votes_;
    }
    void gather_beliefs(const Workspace& ws, int lane, std::uint8_t* f) const;
    // Fold best_* entry `from` into `to` (a lane, or a retained block of correction_limit): the cheaper by
    // (tier, cost, content, lower path id) stays.
    void keep_cheaper(Workspace& ws, std::size_t to, const Workspace& source, std::size_t from) const;
    bool repair_outranked(const Workspace& ws, int lane) const;
    std::uint32_t finish_whole(Workspace& ws, int path, std::uint32_t lanes) const;
    // Repair a path that proves nothing, as it ends: the order-0 solve of each unsatisfied sector from its local posterior,
    // then the common lift. The solves and the local certificates together prove the original syndrome (checked again in
    // debug builds). Under proof = logical_sector and no limit a shot that holds a whole-syndrome proof needs none
    // (repair_outranked). Under first-valid selection over several paths a shot that no path proves is repaired once for
    // each row of failure_aggregate instead (repair_rows). The full-matrix fallback is a request of its own, counted apart.
    bool repair_lane(Workspace& ws, int lane, int path) const;
    // The first-stage repair: under cost selection or correction_limit over several paths with the per-path
    // repair (no intervisit repair), a shot no path's BP proved takes the cheapest by configuration cost
    // of every path's terminal repair and every path's repaired checkpoint-0 state (then content; the terminal
    // repairs in path order first, then the first-stage ones).
    bool first_stage_repair() const noexcept;
    void save_first_stage(Workspace& ws, int path, std::uint32_t lanes) const;
    // ensemble_b_price reads a soft path's checkpoint-0 publication of the other sector at the few parents its
    // candidates touch. stash_price fills the path's row price_offset[path] + lane. Where the publication is codes
    // of the exact rule (keeps_evidence), the row is the evidence they follow from (price_evidence [groups]), and
    // add_price_messages computes those of one group's parents; any other path keeps the messages (price_source [group
    // parents]).
    bool keeps_evidence(std::size_t path) const noexcept;
    void stash_price(Workspace& ws, int path, int lane) const;
    void add_price_messages(const StageRows& stages, std::size_t path, std::size_t row, std::size_t group, double* sums) const;
    // Repair each checkpoint-0 state `ws` saved for `lane` into its stage0_* slots.
    void repair_first_stages(Workspace& ws, int lane) const;
    // `held(k)`: the workspace and lane holding path k's repairs (a null workspace: path k did not run).
    // `prices` (the path team's, priced by the workers that ran the paths): each path's terminal and
    // first-stage price [path][2], read in place of candidate_price; null prices each candidate here.
    template <class Held> void select_first_stage(Workspace& ws, int lane, Held&& held, const double* prices = nullptr) const;
    void take_repair(Workspace& ws, int lane, ParentList parents, double cost, int path, int cycle) const;
    // The joint repair of a lane's shot and its steps (sector_decoder_joint.inc).
    template <class Run> void joint_repair(Workspace& ws, int lane, Run&& run) const;
    template <class Held> int joint_ends(Workspace& ws, Held&& held) const;
    void take_end(Workspace& ws, int lane) const;
    std::uint64_t joint_class(ParentList held, bool groups) const noexcept;
    ParentList logical_groups(Workspace& ws, ParentList held, bool groups) const;
    int joint_starts(Workspace& ws) const;
    void joint_run(Workspace& ws, int lane, JointStart* starts, int count) const;
    bool joint_pass(Workspace& ws, int lane, int s, ParentList from, sector_detail::PathSupport& solution) const;
    void joint_correction(Workspace& ws, JointStart& start) const;
    void joint_loops(Workspace& ws, JointStart& start, bool same_shot) const;
    // ensemble_b_price: one lane's pricing. price_paths starts it in `ws` (a fresh abar memo) and returns how many
    // soft paths' saved publications the mean reads; candidate_price is the price of one candidate. `held(k)` names
    // path k's workspace and lane (nullptr: the path ran nowhere), as for select_first_stage.
    template <class Held> int price_paths(Workspace& ws, Held&& held) const;
    template <class Held> double candidate_price(Workspace& ws, Held&& held, int count, ParentList parents) const;
    bool full_fallback_lane(Workspace& ws, int lane) const;
    // The paths of one tile in path order, their repairs and the choice. The choice is among whole proven corrections: it
    // never joins one path's half with another path's. The end of a shot: the unique-optimum exit (unique_exit_), the
    // votes (settled_lanes) or, under correction_limit, the checkpoint by which that many paths converged.
    // `exit` arms the unique-optimum exit (after prepare_unique_exit); `leave` lets lanes leave (Workspace::leave).
    // `carried` ([lanes], null: every path): tiles filled again after each path (commit_votes). The lanes hold their
    // carries before path `first`. A tile runs that path alone, files the unsettled lanes and marks them ws.left, after the
    // last path those no path proved. A whole shot (one lane) runs the paths from `first` on and ends: for its first-stage
    // repair the paths before run again up to their first checkpoint, whose states no carry holds.
    void run_tile(Workspace& ws, const std::uint8_t* const* rows, int lanes, bool exit = false, bool leave = false,
                  VoteCarry* const* carried = nullptr, int first = 0) const;
    void save_votes(Workspace& ws, int lane, int path, VoteCarry& carry) const;
    void load_votes(Workspace& ws, int lane, const VoteCarry& carry) const;
    void prepare_unique_exit(Workspace& ws) const;
    void terminal_stage(Workspace& ws, std::uint32_t need, int held_path) const;
    void finish_tile(Workspace& ws, int lanes, detail::MutableRowsView out, const std::size_t* shots,
                     std::uint8_t* route_out, bool logical_output, bool packed) const;
    // One shot on one workspace a worker. A team of several workers runs its paths side by side; a tile (run_tile) runs W
    // shots, one a lane, through the same operations. Every route gives the scalar body's output: no lane reads another,
    // and the choice goes by path order whatever order the paths end in. The exception is arrival_cutoff, where the
    // candidates are the first correction_limit paths to converge in real time. Every team keeps its leader on its own
    // place (runtime::LeaderPlaceGuard).
    // `helpers`: the members beyond one a path, which take parts of the running paths alone (TeamShare).
    // `host`: runs the path job in place of this decoder's team (null: the decoder forms its own).
    void run_single(Workspace& ws, const std::uint8_t* syndrome, int workers, int helpers, int requested,
                    sector_detail::PathJobHost* host = nullptr);
    // `validated`: the caller (a one-row batch) has already validated the row;
    // so has a binding that lends it through `prevalidated_row_`.
    // `logical`: publish the logical row (decode_logical, a logical one-row batch), else the physical one.
    // The all-zero shifted syndrome of a model without a negative LLR is answered here, loading no workspace, with
    // the row, result and counters one tile of one lane publishes for it.
    // `host`: its team holds a worker for every path, so the shot asks for that many and for no helper.
    // `support`: publish no row, but the physical correction's set columns, ascending (window_support).
    void decode_shot(detail::SyndromeView syndrome, int num_threads, bool validated = false, bool logical = false,
                     sector_detail::PathJobHost* host = nullptr, std::vector<int>* support = nullptr);
    // A window's one-shot call: decode_shot's correction as its set columns, ascending, held until the next call.
    // Null, with nothing decoded, where the call runs a tile or a deterministic parent widens the row.
    const std::vector<int>* window_support(detail::SyndromeView syndrome, int num_threads);
    // The single-shot path team of a call asking for `num_threads` workers:
    // 0 resolves as in a batch, to OpenMP's thread count (OMP_NUM_THREADS), and a team forms only with
    // paths > 1 outside an OpenMP region (else 1). `paths`: as in batch_uses_single_route.
    int path_team(int num_threads, int paths = 0) const noexcept;
    // The members of that team that one shot's paths take: fewer on Apple silicon where the shot is short.
    int shot_team(int workers) const noexcept;
    static bool in_one_domain(int threads) noexcept;
    // The members beyond the `workers` of a call asking for `num_threads`: `workers` when the request is explicit and
    // gives every worker a second thread on its own physical core and some path splits its initial pair, else 0.
    int split_helpers(int num_threads, int workers) const noexcept;
    void write_lane(const Workspace& ws, int lane, std::uint8_t* row, bool logical_output, bool packed) const {
        const ParentList parents = ws.best_support[static_cast<std::size_t>(lane)].parents();
        if (logical_output) return publish_row<true>(parents, row, packed);
        publish_row<false>(parents, row, packed);
        if (chosen_rows_.data) choices_[static_cast<std::size_t>(row - chosen_rows_.data) / chosen_rows_.stride] = choice_of(ws, lane);
    }
    // One published row of a correction: its logical projection, or its input-parent expansion (the model's
    // projections). `packed`: the row holds a bit a value.
    template <bool Logical> void publish_row(ParentList parents, std::uint8_t* out, bool packed) const;
    void publish_row(ParentList parents, std::uint8_t* out, bool logical_output, bool packed = false) const {
        return logical_output ? publish_row<true>(parents, out, packed) : publish_row<false>(parents, out, packed);
    }
    // The corrections of proof = logical_sector. A shot is decoded as by the logical entries. Where its choice certifies
    // the proof sector alone (tier 1), the path of that choice runs again up to its checkpoint (join_lanes) and gives the
    // other sector's groups: its hard decisions where they satisfy that sector, else one solve from its beliefs, as
    // repair_lane's. The lift from the path's thresholds joins them with the groups of the choice. Where the solve fails, or
    // no correction has both solutions (their weight is odd in a component of the lift without the boundary), the row stays
    // that of the choice and the route becomes Unresolved.
    struct Choice {
        int path = -1, cycle = -1;  // -1: nothing to join
        SectorRoute route = SectorRoute::Unresolved;  // under which the shot was counted
    };
    static Choice choice_of(const Workspace& ws, int lane) noexcept {
        const auto l = static_cast<std::size_t>(lane);
        return ws.best_valid[l] && ws.best_tier[l]
                   ? Choice{ws.best_path[l], ws.best_cycle[l], static_cast<SectorRoute>(ws.best_route[l])} : Choice{};
    }
    // A shot whose sectors do not join is counted as unresolved in place of the route of its choice.
    static void count_unjoined(Counters& counters, SectorRoute choice) noexcept {
        --route_count(counters, choice);
        ++counters.unresolved;
    }
    void join_shot(const std::uint8_t* syndrome, std::uint8_t* row, bool packed);  // decode_shot's last shot
    void batch_decode_joined(detail::SyndromeRowsView syndromes, detail::MutableRowsView out, std::uint8_t* route_out,
                             int num_threads, bool packed);
    // `rows` [lanes]: the published rows of shots that chose `path`, each at its own checkpoint `cycles[lane]`. The result
    // is the lanes joined.
    std::uint32_t join_lanes(Workspace& ws, const std::uint8_t* const* syndromes, std::uint8_t* const* rows,
                             const int* cycles, int lanes, int path, bool packed) const;
    bool path_groups(Workspace& ws, int s, int lane, std::uint8_t* groups, bool refine = true) const;
    // SectorModel::configuration_cost of a correction: the same ascending sum of the same doubles.
    double configuration_cost(ParentList parents) const noexcept;

    std::shared_ptr<const SectorModel> model_;
    std::shared_ptr<SectorModel> own_model_;  // model_ after the first update_llrs, null before it
    std::vector<double> installed_llrs_;      // the priors that the tables follow from, empty before the first update_llrs
    std::vector<std::uint8_t> touched_[2];    // the groups of each sector with a member whose prior an update changes
    mutable double fired_fraction_ = -1.0;    // SectorModel::fired_fraction, below 0 until whole_shots_lead reads it
    int permutation_sector_ = -1;  // the only populated projection, with one group per stochastic parent
    SectorOptions<T> options_;
    std::vector<SerialEnsembleMessagePrecision> path_precisions_;
    std::vector<sector_detail::SectorPathNumerics<T>> path_numerics_;
    const sector_detail::SectorPathNumerics<T>& path_numerics(std::size_t path) const noexcept {
        return path_numerics_[path_numerics_.size() == 1 ? 0 : path];
    }
    // One [block][column] array of marginal codes, Q_f(alpha0), per sector and
    // integer format, a block per distinct (fraction, path rule table): the
    // path's own floating marginal (path_alpha0) at its own scale; and one i8
    // interface (its cycle-0 exclusions included) per distinct int8 scale,
    // shared by every workspace. Filled before workspaces borrow pointers.
    std::vector<std::int16_t> initial_priors_i16_[2];
    std::vector<std::int8_t> initial_priors_i8_[2];
    std::vector<std::size_t> path_i16_marginal_, path_i8_marginal_;  // an integer path's block
    // Per sector and int16 block: whether its codes leave headroom for any priors. The first codes and the
    // messages lie within the cap code, so no stored addition saturates where the local column degree plus
    // one times that code is within the storage limit.
    std::vector<std::uint8_t> initial_headroom_i16_[2];
    std::vector<sector_detail::SectorCodeInterface> code_interfaces_;
    // The exact rule's all-groups lanes of each i8 interface's two sectors
    // ([interface][sector]; float32 owner, exact rule), which a width-1
    // workspace whose int8 table reads them hands to the code entries.
    std::vector<sector_detail::CodeGroupLanes<std::int8_t>> code_lanes_;
    // The int16 code interfaces (sector_int16_codes): one (and its lanes) per
    // distinct int16 fraction, in the order path_prior_index_ counts them.
    std::vector<sector_detail::BasicCodeInterface<std::int16_t>> code16_interfaces_;
    std::vector<sector_detail::CodeGroupLanes<std::int16_t>> code_lanes16_;
    template <typename Q> void set_code_lanes(Workspace& ws, int s, sector_simd::GroupArgs<Q>& ga) const noexcept;
    // The class form of each interface's two cycle-0 publications, beside the lanes ([interface][sector]).
    std::vector<sector_detail::CodeClassLanes<std::int8_t>> code_classes_;
    std::vector<sector_detail::CodeClassLanes<std::int16_t>> code_classes16_;
    // The quiet exchange of what each sector sends in the first cycle ([interface][sector]), for the paths whose last
    // visit reads it: built on `ws` for the first shot on the priors of the construction, and for later priors once they
    // have served kQuietShots, which bounds its cost for a caller who changes them often. quiet_shots_ counts those, and
    // is -1 once the exchanges are built.
#ifdef LDPC_SECTOR_SPLIT_TESTING
    static constexpr std::int64_t kQuietShots = 2;  // the tests reach both sides of it
#else
    static constexpr std::int64_t kQuietShots = 256;
#endif
    std::vector<sector_detail::QuietExchange> quiet_exchanges_;
    std::int64_t quiet_shots_ = 0;
    void prepare_quiet_exchanges(Workspace& ws, std::size_t shots);
    // The path's interface's two class tables on a workspace that publishes in class form (null otherwise).
    template <typename Q> const sector_detail::CodeClassLanes<Q>* code_classes(const Workspace& ws) const noexcept;
    std::vector<std::size_t> path_prior_index_;
    std::unique_ptr<const SectorPassPlan> pass_plan_;
    // The exact factor of a consuming visit, bound once at construction: the
    // double reference, the direct boxplus (llr_cap > 60) or, under
    // exact_math = Lane, the float lane kernels of the workspace's table
    // (exact_lane_, sector_exact_lane of the options, read where a call needs it).
    bool exact_lane_ = false;
    // Floating local state is finite by construction: every prior a visit installs (the cap-clipped aggregates,
    // the cycle-0 marginals, the hard targets) plus a column's capped messages stays far below the type's
    // largest value, so no visit validates its posteriors; the repair rows are then finite by construction too,
    // as integer rows always are (repair_rows_finite_), and skip the hand-off sanitise. Set with the priors.
    bool posterior_finite_ = false;
    bool repair_rows_finite_ = false;
    // The unique-optimum exit, under cost selection over several paths, in every batch and on a one-shot call run on
    // one worker (run_single's one-worker branch), a window's or stream's call on its inner included: a shot whose
    // first BP proof SectorModel::unique_optimum certifies runs no later checkpoint or path, since no candidate can
    // displace it (consider). A path team's one-shot call runs every path. Set with the priors on a model
    // of at most SectorModel::kUniqueExitMaxDetectors detectors, a window's inner on its own local model, and beside
    // commit_votes only where the check is light (SectorModel::optimum_check_is_light): there it saves one path. The
    // CUDA tests' CPU twin keeps it off: the CUDA owner has no such exit.
    bool unique_exit_ = false;
    // The votes that end a shot: commit_votes, or every path's where the joint repair follows paths that all run. These end
    // none early and keep each path's proof for it.
    int votes_ = 0;
    // votes_ > 0: per stochastic parent the word of what committing it flips (sector_detail::commit_words), and per
    // group of the proof sector the word of its canonical lift. Empty otherwise.
    std::vector<std::uint64_t> commit_word_, commit_group_word_;
    // The joint repair: the sector of the observables (-1: it does not run)
    // and per stochastic parent the word of its class (sector_detail::commit_words).
    int joint_sector_ = -1;
    std::vector<std::uint64_t> joint_word_;
    bool joint_proofs_ = false;  // it opens shots with a proof too: every path ran, and the votes did not settle them
    sector_detail::JointLoops joint_tables_;  // of its loops; they hold no prior
    void (SectorDecoder::*aggregate_)(Workspace&, int, std::uint32_t) const = nullptr;
    void (SectorDecoder::*exact_publish_)(Workspace&, int, std::uint32_t, bool, T*) const = nullptr;
    sector_simd::Kernels<T> kernels_;         // the batch (lane) kernel set
    // The narrow batch set (a float32 decoder under an AVX-512 table: the AVX2 width-8 object, whose float and
    // integer tables every path's precision runs on) and whether this call's tiles
    // run it (batch_lanes). Every set publishes the same bytes.
    sector_simd::Kernels<T> narrow_kernels_{};
    bool has_narrow_ = false;
    bool narrow_call_ = false;
    sector_simd::Kernels<T> single_kernels_;  // the W = 1 set the single-shot routes use
    // The table the single-shot routes' local visits run: single_kernels_, or
    // its object's width-1 integer table when no path keeps float local state
    // (width 1 pairs integer local state with that table).
    const char* single_kernel_name_ = "scalar";
    std::vector<std::vector<int>> orders_;   // [path * 2 + sector]
    // Where an x86 object stages a row order in CSR positions, each edge's
    // predecessor and each column's last position, indexed by order. Seven zero
    // links follow: the AVX2 object reads links and stores updates eight at a
    // time from any edge, and a sector may have fewer columns than that.
    static constexpr std::size_t kSpareRowLinks = 7;
    std::vector<std::vector<std::uint16_t>> row_links_;
    // Per entry of orders_: 1 where it names every row of its sector exactly once (an iteration in it writes every
    // message, so a cold install may leave them unwritten: QuantizedInstallArgs::defer_message_zero).
    std::vector<std::uint8_t> order_full_;
    // The int16 node-lane bank (build_node_lane_bank): per entry of orders_, the
    // index of its layout (-1: the row-lane visit), built at construction for
    // the horizontal int16 orders the node-lane adoption policy admits, and
    // each layout's CSR edge -> slot-lane index.
    std::vector<int> node_layout_of_order_;
    std::vector<ensemble_simd::detail::NodeLaneLayout> node_layouts_;
    // Whether the orders' tiles of a register of rows have as few idle lanes as an ensemble's int16 members may. A sector
    // in tiles of twice as many rows answers by its first order.
    bool node_lanes_filled_ = true;
    std::vector<std::vector<int>> node_slot_of_edge_;
    // Per layout, its slot_col with the inactive lanes on the spare staged word past the sector's columns.
    std::vector<std::vector<int>> node_slot_col_padded_;
    std::vector<std::vector<int>> node_row_bit_;
    // [layout with reads]: its path's initial codes in the layout's numbers, with the words its idle lanes read behind them
    // (LocalVisitArgs::numbered_prior); written anew with the priors.
    std::vector<LaneVector<std::int16_t>> node_priors_;
    void set_node_priors();
    // Per layout, csc_edge mapped to slots; per sector, the largest slot extent.
    std::vector<std::vector<int>> node_csc_slot_;
    std::size_t node_slot_extent_[2] = {0, 0};
    std::vector<int> parents_in_sector_[2];
    std::vector<T> lambda_t_;  // the physical priors in T, for the lane kernels
    // A hard path's thresholds [lambda < 0] as an ascending list (empty where every prior is positive), and the
    // lift forest's closed roots and greatest height for lift_listed.
    std::vector<int> negative_parents_;
    std::vector<int> lift_closed_roots_;
    int lift_height_ = 0;
    // Cycle 0 (every interface message is zero, so every cavity is the
    // physical prior): the group aggregate alpha0 and each parent's exclusion
    // of the other members' priors are shot-independent, set with the priors,
    // under the configured rule. Exact: phi(|excl|) and the sign of excl.
    // Min-sum: the others' minimum magnitude (+inf for a singleton) and the
    // parity of their strict signs.
    std::vector<T> alpha0_[2];
    std::vector<T> excl0_phi_[2];
    // The float lanes' coefficient classes of excl0_phi_ (empty otherwise).
    sector_detail::ExclusionClasses<T> excl0_classes_[2];
    std::vector<double> excl0_wide_llr_[2];  // only the construction-bound wide-cap exact route
    std::vector<T> excl0_mag_[2];
    std::vector<std::uint8_t> excl0_neg_[2];
    // The exact rule with every prior positive, and so every cycle-0 exclusion (excl0_neg_ all zero): a cycle-0
    // message takes its evidence's sign and a parent's belief is negative only through a negative message
    // (defers_float_publication).
    bool cycle0_positive_ = false;
    mutable std::optional<quantization::SectorQuantizationReport> quantization_report_;
    detail::PoolRule worker_rule_ = detail::PoolRule::with_cap(runtime::hardware_worker_budget());
    TerminalState terminal_owner_;
    runtime::WorkerPool<TerminalState, detail::PoolRule> terminal_pool_{worker_rule_.cap()};
    // One additional slot's complete heap price (its solvers' ceilings, LSD
    // under bounded retention, and its scratch); 0 where no repair solver exists.
    std::size_t terminal_heap_byte_ceiling_ = 0;
    std::vector<std::unique_ptr<Workspace>> workspaces_;         // width = kernels_.width
    std::vector<std::unique_ptr<Workspace>> narrow_workspaces_;  // width = narrow_kernels_.width, grown on first use
    std::unique_ptr<sector_detail::MarginalTable[]> marginal_tables_;
    bool marginal_tables_prepared_ = false;
    std::vector<std::unique_ptr<Workspace>> single_workspaces_;  // width = 1
    // width = 1, single_kernels_, one terminal state a worker (terminal_for_worker), grown on first use: the batch
    // route's whole-shot set (batch_lanes), where each worker decodes whole shots on the single-shot route
    std::vector<std::unique_ptr<Workspace>> whole_workspaces_;
    // Fixed at construction: whether any path splits its initial pair, and whether path 0's is worth sharing on every team.
    bool pair_split_ = false, pair_shared_ = false;
    std::unique_ptr<PathParts[]> path_parts_;  // [path]
    std::vector<std::uint8_t> last_bits_, last_logicals_;
    std::vector<std::uint8_t> unpacked_row_;  // a packed batch's row, where the caller decodes shot after shot
    std::vector<int> last_support_;  // window_support's result
    // A physical batch under proof = logical_sector: its rows, null outside such a call, and each shot's choice.
    detail::MutableRowsView chosen_rows_{};
    mutable std::vector<Choice> choices_;  // [shot], each written by the worker that publishes the shot
    // Parent observable columns packed for publish_row when the model has at most 64 observables.
    std::vector<std::uint64_t> observable_words_;
    // Path-parallel single-shot route: one candidate slot per path, so the
    // merge can apply the sequential selection rule in path order. Under row
    // repair a path that proved nothing leaves its thresholds in its bits slot
    // and its repair inputs in path_rows_ (both sectors' local columns).
    // A path's record and its bits slot each start on their own cache line: the workers filing their paths
    // share none.
    struct alignas(128) PathRecord {
        double cost = 0.0;
        int cycle = -1;
        int conv = std::numeric_limits<int>::max();  // correction_limit > 0: the path's convergence checkpoint
        int worker = -1;  // first_stage_repair(): the worker that ran the path (-1: none)
        std::uint8_t valid = 0U, route = 0U, tier = 0U;
        std::uint8_t admitted = 0U;  // arrival_cutoff: the path was admitted as a candidate
        std::uint8_t repaired = 0U;  // path team, outranked terminal repair: the path ran it (path_repairs_ holds its counts)
        // path team: how the path's BP ended (a path left out counts as unproved; kWhole: a whole-syndrome proof). Other
        // members read it while the job runs, so the atomic word `bp` holds the call above the state, and a state of an
        // earlier call reads as running. The member that claims a path resets the record's other fields.
        static constexpr std::uint8_t kRunning = 0U, kUnproved = 1U, kProved = 2U, kWhole = 3U;
        std::uint64_t bp = 0U;
        sector_detail::PathSupport support;  // the correction count and short list fit in the first line
    };
    static_assert(sizeof(PathRecord) == 128);
    std::vector<PathRecord> path_records_;
    // Path team, outranked terminal repair: [path] its terminal repair's counters and refine marks, added to the
    // call's after the join where the path-order rule keeps the solve (run_single).
    struct PathRepair {
        Counters counters;
        std::uint32_t refine_lanes = 0U, refine_full_lanes = 0U;
    };
    std::vector<PathRepair> path_repairs_;
    // Path team, votes_ > 0: [path] its cheapest proof (where `voted`). `filed` holds the call once it is
    // written, so another member that reads it may read the rest.
    struct alignas(128) PathVote {
        std::uint64_t filed = 0;
        CommitVote own;
        bool voted = false;
    };
    std::vector<PathVote> path_votes_;
    // Path team: [path] who runs it. A member claims the path by exchanging the number of the call that claimed it last
    // for this call's (team_call_), so the caller clears nothing before a job. Each claim lies on a line of its own (two of
    // 64 bytes, one of Apple silicon's), so members that claim different paths wait for no line of each other's, and a
    // member that claims the path it ran in the last call finds the line in its own cache.
    struct alignas(128) PathClaim {
        std::uint64_t call = 0;
        // Apple silicon: the time of the path's run_path, an exponential average (1/8) in mach_absolute_time ticks,
        // written by the member that ran it (deal_first_claims).
        std::int64_t expected = 0;
    };
    std::vector<PathClaim> path_claims_;
#if defined(__APPLE__) && defined(__aarch64__)
    // Apple silicon: [member] the path its first claim takes (deal_first_claims), and the team's order of the paths
    // (sector_detail::order_team_paths), sorted anew every kSortCalls calls and for a team of another size.
    static constexpr std::uint64_t kSortCalls = 64;
    std::vector<int> first_claims_, path_order_;
    // ... and whether each member was on a fast-class core at its last first claim, a line each (its worker writes it only
    // where it changed, so the caller's read costs nothing on a team that stays where it is).
    struct alignas(128) MemberClass { bool fast = false; };
    std::vector<MemberClass> member_class_;
    // Whether the paths of one shot together take less than kShortShotNs, by their expected times at the last sort.
    static constexpr std::int64_t kShortShotNs = 80000;
    bool short_shot_ = true;
    void deal_first_claims(int workers, int paths);
#endif
    // The paths every shot waits for because none before the last of them can end it, or 0 where it waits for them all.
    int needed_paths() const noexcept {
        return options_.commit_votes > 0 ? options_.commit_votes : options_.stop_at_first_valid_path ? 1 : 0;
    }
    LaneVector<std::uint8_t> path_bits_;  // row repair: [path][parents, padded to 64 bytes]
    std::vector<T> path_rows_;
    std::vector<int> team_converged_;  // correction_limit > 0, path team: [checkpoint] paths converged by it
    // ... and, under ensemble_b_price, each path's terminal and first-stage price [path][2], priced in the
    // path job by the worker that ran the path
    std::vector<double> path_price_;
    std::uint64_t team_call_ = 0;  // the path-team calls made (run_single)
    ShotResult last_result_;
    mutable Counters counters_;
    // The team of the last run_single whose members' counts counters_ does not hold yet, and the paths that call had
    // to run (0 where it threw): the members leave their counts in their workspaces, whose lines the caller then
    // reads only where somebody asks (add_team_counters).
    mutable int uncounted_members_ = 0;
    int uncounted_paths_ = 0;
    // A binding's borrow of one row it has already checked, for one
    // synchronous decode (FlatBatchAccess::with_prepared_row), and of a block
    // binary by type or by its checked conversion
    // (FlatBatchAccess::with_binary_rows); a copy starts empty.
    syndrome_detail::ValidatedRowMarker prevalidated_row_;
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    friend struct detail::FlatBatchAccess;
    // The batch body. `window_witness`: a window's physical call on a logical-sector inner, whose rows are the
    // chosen candidates' parent bits with only the proof sector certified; the window owner proves that sector and
    // publishes logical rows only (detail::SectorWindowAccess). A public physical call joins the sectors
    // (batch_decode_joined).
    void batch_decode_rows(detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
                           std::uint8_t* route_out, int num_threads, bool logical_output, bool window_witness,
                           bool packed = false);
    friend struct detail::SectorWindowAccess;
    // The floating interface's group rules (MinSum and every rule sharing
    // its O(d) group walk: the cavity formed in the aggregate's own loop,
    // the fused warm install, the cycle-0 exclusion tables), one call per
    // visit from run_sector_visit; the body is the one of the path's rule.
    // `path_rule_` is that rule per path: the rule of the path's exchange under
    // path_exchanges, else the configured one.
    void group_aggregate(Workspace& ws, int s, const T* source_other,
                         const sector_simd::InstallArgs<T>* install) const;
    void group_publish(Workspace& ws, int path, int s, bool initial, T* target) const;
    std::vector<SectorInterfaceRule> path_rule_;
    // The per-path exchange seam (SectorOptions::path_exchanges, resolved per path). A path whose rule is not the
    // configured one reads its own cycle-0 tables (rule_tables_[path_table_[path]], built once per distinct rule
    // by the shared initial_local_priors); -1 reads the configured ones. A hard path reads its own cycle-0 alpha0
    // and the prepared targets of its weight (hard_targets_[path_targets_[path]], per source sector).
    // Selection costs and the shared repair rows keep the configured alpha0 as the cohort's common scale.
    struct RuleTables {
        SectorInterfaceRule rule = SectorInterfaceRule::Exact;
        std::vector<T> alpha0[2], excl_mag[2];
        std::vector<std::uint8_t> excl_neg[2];
    };
    std::vector<SectorPathExchange> path_exchange_;
    std::vector<RuleTables> rule_tables_;
    std::vector<int> path_table_;
    std::shared_ptr<sector_detail::HardReweightPlan> reweight_;
    std::vector<HardTargets> hard_targets_;
    HardTargets joint_targets_;  // the joint repair's passes: weight 1 over the cycle-0 alpha0 of path 0
    std::vector<int> path_targets_;
    friend struct sector_detail::HardReweightAccess;
    template <typename> friend class SectorHalves;
    void build_path_tables();
    const T* path_alpha0(int path, int s) const noexcept;
    const T* path_excl_mag(int path, int s) const noexcept;
    const std::uint8_t* path_excl_neg(int path, int s) const noexcept;
    // A hard path's consuming visit of sector s: certify the source row, write the prior into new_prior and,
    // under `sparse`, refold the posterior of every changed column (floating state) or add the change of code to
    // every lowered column's posterior (int16 state after an install of its initial codes under their headroom).
    void hard_reweight_prior(Workspace& ws, int path, int s, std::uint32_t lanes, bool sparse) const;
    // Whether path-team workers run solves of their own (per-path or intervisit repair, or a hard path's
    // auxiliary repair), so each holds a terminal slot.
    bool worker_terminals() const noexcept;
    // The all-groups width-1 layout of each sector's groups with MinSum's
    // cycle-0 exclusions (shared/sector_group_lanes.hpp,
    // shared/sector_interface_approx.hpp), built for a float32 owner with a
    // min-sum path; a width-1 workspace whose table reads it
    // (Kernels::group_bucket_lanes) hands it to the group entries.
    sector_detail::MinSumGroupLanes<T> group_buckets_[2];
    void set_group_buckets(const Workspace& ws, int s, sector_simd::GroupArgs<T>& ga) const noexcept;
    // The exact rule's all-groups layout of each sector with the cycle-0
    // classes over it (shared/sector_initial_priors.hpp), built with the
    // classes for a float32 owner; a width-1 workspace whose table reads it
    // hands it to the exact entries.
    sector_detail::ExactGroupLanes<T> exact_lanes_[2];
    template <typename Args> void set_exact_lanes(Workspace& ws, int s, Args& a) const noexcept;
};

}  // namespace ldpc

#include "sector_decoder.tpp"

#endif  // LDPC_DECODERS_SECTOR_SECTOR_DECODER_HPP
