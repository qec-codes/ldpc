// serial_schedule_ensemble.hpp
//
// SerialScheduleEnsemble<T>, the serial-schedule ensemble on the CPU. Its
// members are serial min-sum BP decoders of the same problem that differ only
// in the axis (horizontal checks or vertical bits) and the order of their
// updates. A shot runs all members until K of them converge or the budget ends,
// after complete rounds, and returns the converged correction with the lowest
// negative log-likelihood on the original channel. When no member converges it
// publishes the rows that a repair takes.
//
// - ShotParallel advances the members of a shot in step on one thread;
//   PathParallelLatency gives one shot a team. Both use the same rounds and the
//   same selection.
// - One float member that no batch kernel can serve is a plain BpDecoder, and
//   one horizontal integer member is the direct integer lane
//   (serial_ensemble_integer_lane.hpp). Neither allocates anything for
//   candidates. Every other object, also one float member under `Force`, owns
//   its member set.
// - The object owns an immutable copy of the matrix, shared by its members and
//   clones.
//
// The implementation is in serial_schedule_ensemble.tpp and the
// serial_ensemble_*.tpp units, included at the bottom;
// serial_schedule_ensemble.tpp lists them. Two blocks of the class are
// fragments: its private route members (serial_schedule_ensemble_routes.inc)
// and its data (serial_schedule_ensemble_state.inc).
//
// Symbols used in all of these files:
//
//     T              the scalar type, float or double
//     M / K          the number of members / correction_limit
//     B / N / C / E  shots in a batch / bits / checks / edges of the matrix
//     L              layers of a layered member family
//     nnz            shots of a call whose syndrome is not all zero
//     w4 to w32      width of a vector over shots, in shots a register
//     f32 / f64      32-bit / 64-bit floating point
//     L2 / L3        the cache sizes that the host reports
//     CSR / CSC      the matrix compressed by rows / by columns
//     LLR / NLL      log-likelihood ratio / negative log-likelihood
//     ISA            instruction set (AVX2, AVX-512, NEON)

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_HPP

#include "../core/detail/canonical_syndrome.hpp"
#include "../bp/cpu/simd/vertical_wave_i16.hpp"
#include "../../core/error.hpp"
#include "../../core/pcm_graph.hpp"
#include "serial_ensemble_member_mask.hpp"
#include "serial_ensemble_team.hpp"
#include "../bp/cpu/bp_decoder.hpp"
// The int8 member store runs the direct family's unchanged serial iterations per
// member, and its quantisation helpers. On horizontal members that is the
// layered iteration (the exported per-round entry of its vector int8 objects
// where the direct lane's own selection admits one, the scalar iteration
// otherwise), on vertical members the vertical round
// (serial_vertical_scalar.hpp). The header is ISA-neutral scalar code plus declarations, and
// instantiating the scalar iterations here is the baseline-flag instantiation the
// ISA COMDAT gate already polices.
#include "../bp/cpu/simd/bp_simd_engine.hpp"
#include "../core/batch_types.hpp"
#include "../core/channel_llr.hpp"
#include "../core/detail/batch_shot_failure.hpp"
#include "../core/detail/flat_batch_boundary.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/packed_byte_codec.hpp"
#include "../core/decode_request.hpp"
#include "../core/detail/persistent_team.hpp"
#include "../core/detail/pool_rule.hpp"
#include "../core/detail/spin_wait.hpp"
#include "../core/gf2_dense.hpp"
#include "../core/logical_projection_plan.hpp"
#include "serial_ensemble_options.hpp"
#include "../bp/shared/bp_prior_rank.hpp"
#include "../bp/shared/quantization_report.hpp"
#include "serial_ensemble_validation.hpp"
#include "simd/serial_ensemble_backend.hpp"
#include "../../runtime/worker_pool.hpp"
#include "../../utils/axis_layer_plan.hpp"
#include "../../utils/axis_layering.hpp"

#include <algorithm>
#include <initializer_list>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
#include <mutex>
#if defined(__linux__)
#include <sched.h>
#endif
#endif

namespace ldpc {

namespace detail { struct WindowMatrixAccess; }

#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
// The finaliser seam. Five observations that no published value can make,
// each needed by exactly one ensemble correctness gate and each reachable only
// from a build that defines LDPC_MEMBER_TEAM_SCORE_TESTING, which is one
// tests/cpp target and nothing else. A shipped build contains none of
// this: neither the logs, the mutex and its include nor the
// recording/poison call sites in serial_ensemble_selection.tpp and
// serial_ensemble_logical.tpp.
//
//  1. Writer provenance. `record_team_score_write` is called from inside the
//     member team's member loop at the moment a member's prior-NLL sum is
//     stored, and captures the team thread that stored it (its member index
//     on the persistent team, its OpenMP thread number in a region). Reading the
//     storage afterwards proves only that something filled it; this proves
//     the team filled it, because a master that recomputed the same sums
//     serially would report one writer at every width.
//  2. Consumption. `install_team_score_poison` replaces the team's stored
//     scores immediately before finalisation. If the finaliser really selects
//     out of that storage, the poison decides the winner; if it recomputed,
//     the poison is invisible. That is the other half of "the team's storage
//     is what the selection reads".
//  3. Candidate admission. `record_candidates` captures the mask and the
//     ascending candidate list at the point the finaliser builds them, keyed
//     by the shot's syndrome. A `ShotParallel` batch runs its shots on worker
//     clones and publishes no per-shot mask, so this is the only way to hold
//     that route's admitted set to the scalar oracle's: same-round
//     admissions all present, none dropped.
//  4. Placement. `record_team_thread_mask` is called by each thread of the
//     batch-one member team right after its TeamCorePlacement::Pin and
//     captures its OpenMP place and the CPUs of the affinity mask it runs
//     under there: where the team ran, which no published value says.
//  5. Pace. `record_member_team_pace` counts the member team's paced round
//     starts (a member that waits on the others before its round), which
//     move no published value: an all-member shot runs unpaced.
//
// The logs are process-wide because a batch finalises on several clones at
// once, and the mutex is what makes the record set well defined under that. A
// seam build is never a timing build.
namespace ensemble_seam {

struct TeamScoreWrite {
    std::size_t member = 0;
    int thread = 0;
    double score = 0.0;
};

// Where a logical projection happened. Value equality cannot
// tell an in-path projection from a post-join one (both publish the same
// bits), so placement needs its own witness.
// `in_team` is true only for the record written from inside the member team's
// worksharing loop, and `thread` is then that team member's id, not the
// owner's.
struct LogicalProjectionWrite {
    std::size_t member = 0;
    int thread = 0;
    bool in_team = false;
};

struct CandidateRecord {
    std::vector<std::uint8_t> syndrome;
    ensemble_detail::MemberMask128 mask{};
    std::vector<int> candidates;
    int cutoff = 0;
};

inline std::mutex& seam_mutex() {
    static std::mutex guard;
    return guard;
}

inline std::vector<TeamScoreWrite>& team_score_writes() {
    static std::vector<TeamScoreWrite> log;
    return log;
}

inline std::vector<CandidateRecord>& candidate_records() {
    static std::vector<CandidateRecord> log;
    return log;
}

inline std::vector<LogicalProjectionWrite>& logical_projection_writes() {
    static std::vector<LogicalProjectionWrite> log;
    return log;
}

struct TeamThreadMask {
    int thread = 0;
    int place = -1;
    std::vector<int> cpus;
};

inline std::vector<TeamThreadMask>& team_thread_masks() {
    static std::vector<TeamThreadMask> log;
    return log;
}

// Empty means "no poison installed"; otherwise it is copied over the team's
// score vector just before finalisation.
inline std::vector<double>& team_score_poison() {
    static std::vector<double> poison;
    return poison;
}

inline std::atomic<long long>& member_team_paces() {
    static std::atomic<long long> count{0};
    return count;
}

inline void clear_seam_logs() {
    const std::lock_guard<std::mutex> guard(seam_mutex());
    team_score_writes().clear();
    candidate_records().clear();
    logical_projection_writes().clear();
    team_thread_masks().clear();
    member_team_paces().store(0, std::memory_order_relaxed);
}

// The team member a thread runs as, set by the member team's body for the
// length of its job (-1 elsewhere): a persistent-team worker is no OpenMP
// thread, so the records below read this in place of omp_get_thread_num().
inline int& team_member_slot() {
    thread_local int member = -1;
    return member;
}

inline int team_thread_identity() {
    if (team_member_slot() >= 0) {
        return team_member_slot();
    }
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// Called by a member-team thread before a paced round.
inline void record_member_team_pace() {
    member_team_paces().fetch_add(1, std::memory_order_relaxed);
}

inline void install_team_score_poison(std::vector<double> poison) {
    const std::lock_guard<std::mutex> guard(seam_mutex());
    team_score_poison() = std::move(poison);
}

inline void clear_team_score_poison() {
    const std::lock_guard<std::mutex> guard(seam_mutex());
    team_score_poison().clear();
}

// Called from inside the member team's worksharing loop, so the thread it
// reads is the team's, not the caller's.
inline void record_team_score_write(std::size_t member, double score) {
    TeamScoreWrite record;
    record.member = member;
    record.score = score;
    record.thread = team_thread_identity();
    const std::lock_guard<std::mutex> guard(seam_mutex());
    team_score_writes().push_back(record);
}

// Returns whether a poison was installed and applied, so a caller that keeps
// a second representation of the same scores converts it only when these
// doubles have actually been replaced.
inline bool apply_team_score_poison(std::vector<double>& scores) {
    const std::lock_guard<std::mutex> guard(seam_mutex());
    const std::vector<double>& poison = team_score_poison();
    if (poison.empty()) {
        return false;
    }
    const std::size_t count = std::min(poison.size(), scores.size());
    for (std::size_t index = 0; index < count; ++index) {
        scores[index] = poison[index];
    }
    return true;
}

// Called from inside the member team's worksharing loop when `in_team` is
// true, so the thread it reads is the team's; and from the publication site
// otherwise, where it is the owner's.
inline void record_logical_projection(std::size_t member, bool in_team) {
    LogicalProjectionWrite record;
    record.member = member;
    record.in_team = in_team;
    record.thread = team_thread_identity();
    const std::lock_guard<std::mutex> guard(seam_mutex());
    logical_projection_writes().push_back(record);
}

// Called by each member-team thread inside its Pin, so the mask it reads is
// the one that thread runs under. Linux only: elsewhere nothing is recorded.
inline void record_team_thread_mask() {
#if defined(__linux__)
    TeamThreadMask record;
    record.thread = team_thread_identity();
#ifdef _OPENMP
    record.place = omp_get_place_num();
#endif
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(static_cast<std::size_t>(cpu), &mask)) {
                record.cpus.push_back(cpu);
            }
        }
    }
    const std::lock_guard<std::mutex> guard(seam_mutex());
    team_thread_masks().push_back(std::move(record));
#endif
}

inline void record_candidates(const std::uint8_t* syndrome,
                              std::size_t checks,
                              ensemble_detail::MemberMask128 mask,
                              const std::vector<int>& candidates,
                              int cutoff) {
    CandidateRecord record;
    record.syndrome.assign(syndrome, syndrome + checks);
    record.mask = mask;
    record.candidates = candidates;
    record.cutoff = cutoff;
    const std::lock_guard<std::mutex> guard(seam_mutex());
    candidate_records().push_back(std::move(record));
}

}  // namespace ensemble_seam
#endif  // LDPC_MEMBER_TEAM_SCORE_TESTING

namespace ensemble_detail {

// What a caller already knows about one shot's syndrome. The batch boundary
// classifies every shot in its validation pass (syndrome_detail::
// ZeroSyndromeClassification), so every route below it is told the answer and
// never walks the row again; `Unknown` is what a caller that has not walked
// the row hands over, and makes the callee classify it once.
enum class ShotSyndromeState : std::uint8_t { Unknown, Zero, Nonzero };

// Whether the ensemble finaliser must publish the selected physical
// correction into its full-N `output_` row.  Logical-only callers read the
// selected member's projected row and need no physical row;
// composed physical pipelines need a row only when BP converged because the
// repair solver overwrites every failed row.
enum class PhysicalOutputMaterialisation : std::uint8_t {
    None,
    ConvergedOnly,
    All,
};

inline constexpr bool materialises_converged_output(
    PhysicalOutputMaterialisation policy) noexcept {
    return policy != PhysicalOutputMaterialisation::None;
}

inline constexpr bool materialises_failed_output(
    PhysicalOutputMaterialisation policy) noexcept {
    return policy == PhysicalOutputMaterialisation::All;
}

// A dense finaliser can publish its selected member while the backend's
// borrowed MemberHardView is still alive.  The ordinary single-shot entries
// leave this disabled and retain their decoder-owned return buffers; the
// cross-shot flat engine points it straight at the caller's row and therefore
// needs neither the full-N `output_` staging row nor the logical_output_
// staging row.  `kind` is explicit because a zero-width row is a valid active
// destination and an empty span cannot serve as the sentinel.
enum class SelectedOutputKind : std::uint8_t { None, Physical, Logical };

struct SelectedOutputPublication {
    SelectedOutputKind kind = SelectedOutputKind::None;
    detail::MutableRowView row{};
    // A repair pipeline leaves a failed row for its one solver;
    // bare ensemble logical output publishes member zero on the same outcome.
    bool publish_failed_logical_output = true;

    bool active() const noexcept { return kind != SelectedOutputKind::None; }
};

// The same answer as the one-byte array the backends' `shot_is_nonzero` ABI
// takes, for the batch-one drivers whose "batch" is this single shot. nullptr
// for `Unknown` is that ABI's "classify it yourself".
inline const std::uint8_t* shot_state_flag(ShotSyndromeState state) noexcept {
    static constexpr std::uint8_t kZero = 0U;
    static constexpr std::uint8_t kNonzero = 1U;
    switch (state) {
        case ShotSyndromeState::Zero:
            return &kZero;
        case ShotSyndromeState::Nonzero:
            return &kNonzero;
        default:
            return nullptr;
    }
}

// Canonical candidate cutoff round: the complete round in which the
// correction_limit-th proven member converged, i.e. the K-th smallest
// member_iterations_ among proven_mask, clamped to max_iterations. The clamp
// and the skip of a negative recorded round are defensive: no route records
// a proven member's round outside [0, max_iterations].
inline int select_cutoff_round(uint64_t proven_mask,
                               const int* member_iterations,
                               std::size_t member_count,
                               int correction_limit,
                               int max_iterations) {
    if (correction_limit <= 0) {
        return 0;
    }
    // The caller's width dispatch bounds this overload to [1, 64],
    // so the order statistic fits a fixed
    // stack buffer and needs no allocation on the per-shot path.
    std::array<int, 64> proven_rounds{};
    std::size_t proven_count = 0;
    const std::size_t bounded =
        member_count < proven_rounds.size() ? member_count
                                            : proven_rounds.size();
    for (std::size_t member_id = 0; member_id < bounded; ++member_id) {
        if ((proven_mask & (uint64_t{1} << member_id)) != 0 &&
            member_iterations[member_id] >= 0) {
            proven_rounds[proven_count] = member_iterations[member_id];
            ++proven_count;
        }
    }
    if (proven_count < static_cast<std::size_t>(correction_limit)) {
        return max_iterations;
    }
    const auto kth = proven_rounds.begin() +
                     static_cast<std::ptrdiff_t>(correction_limit - 1);
    std::nth_element(
        proven_rounds.begin(),
        kth,
        proven_rounds.begin() + static_cast<std::ptrdiff_t>(proven_count));
    return *kth < max_iterations ? *kth : max_iterations;
}

// The two-word overload has the same cutoff contract. Both stay: the finaliser
// picks the uint64_t overload above for a cohort of at most 64 members, per shot.
inline int select_cutoff_round(MemberMask128 proven_mask,
                               const int* member_iterations,
                               std::size_t member_count,
                               int correction_limit,
                               int max_iterations) {
    if (member_count > MemberMask128::kCapacity) {
        LDPC_THROW("serial ensemble cutoff ensemble_size exceeds mask capacity");
    }
    if (correction_limit <= 0) {
        return 0;
    }
    // Only the assigned [0, proven_count) prefix reaches nth_element.
    std::array<int, MemberMask128::kCapacity> proven_rounds;
    std::size_t proven_count = 0;
    // Ignore bits outside the declared cohort, as the narrow scan does.
    // Ascending iteration includes every high-word member before selection.
    proven_mask &= MemberMask128::all(member_count);
    while (!proven_mask.empty()) {
        const auto member = proven_mask.pop_first();
        if (member_iterations[member] >= 0) {
            proven_rounds[proven_count++] = member_iterations[member];
        }
    }
    if (proven_count < static_cast<std::size_t>(correction_limit)) {
        return max_iterations;
    }
    const auto kth = proven_rounds.begin() +
                     static_cast<std::ptrdiff_t>(correction_limit - 1);
    std::nth_element(
        proven_rounds.begin(), kth,
        proven_rounds.begin() + static_cast<std::ptrdiff_t>(proven_count));
    return *kth < max_iterations ? *kth : max_iterations;
}

// The serial arrival order (`member_cutoff='arrival'` on an executor that runs
// a shot's members in turn): the first `correction_limit` proven members in
// (proven round, member id) order, the order in which the round-major scalar
// loop reaches their proofs. Both mask words are read, so a cohort of up to
// MemberMask128's capacity is ordered alike. A mask of at most K members comes
// back unchanged, so the order may follow a real-time restriction.
inline MemberMask128 first_arrivals(MemberMask128 proven_mask,
                                    const int* member_iterations,
                                    std::size_t member_count,
                                    int correction_limit) {
    if (member_count > MemberMask128::kCapacity) {
        LDPC_THROW("serial ensemble cutoff ensemble_size exceeds mask capacity");
    }
    proven_mask &= MemberMask128::all(member_count);
    if (correction_limit <= 0 || proven_mask.count() <= correction_limit) {
        return proven_mask;
    }
    // One key per proven member, round in the high bits and id in the low
    // byte, so the order is (round, id) and every key is distinct.
    std::array<std::int64_t, MemberMask128::kCapacity> keys;
    std::size_t proven_count = 0;
    for (auto scan = proven_mask; !scan.empty();) {
        const auto member = scan.pop_first();
        keys[proven_count++] =
            static_cast<std::int64_t>(member_iterations[member]) * 256 +
            static_cast<std::int64_t>(member);
    }
    const auto kth = keys.begin() +
                     static_cast<std::ptrdiff_t>(correction_limit - 1);
    std::nth_element(
        keys.begin(), kth,
        keys.begin() + static_cast<std::ptrdiff_t>(proven_count));
    MemberMask128 first;
    for (std::size_t index = 0; index < proven_count; ++index) {
        if (keys[index] <= *kth) {
            first.set(static_cast<std::size_t>(keys[index] & 255));
        }
    }
    return first;
}

// The largest |value|. Magnitudes order as their bits do, and a maximum over
// integers vectorises.
template <typename T>
inline double largest_magnitude(std::span<const T> values) noexcept {
    using Bits = std::conditional_t<sizeof(T) == sizeof(std::int32_t), std::int32_t, std::int64_t>;
    Bits largest = 0;
    for (const T value : values) {
        const Bits magnitude = std::bit_cast<Bits>(value) & std::numeric_limits<Bits>::max();
        largest = magnitude > largest ? magnitude : largest;
    }
    return static_cast<double>(std::bit_cast<T>(largest));
}

}  // namespace ensemble_detail

namespace detail {
template <class Family>
class EnsemblePipelineCore;
// The `commit` of an update_channel_probs() that excludes no reader.
struct RunNow {
    template <typename Exchange>
    void operator()(Exchange&& exchange) const { exchange(); }
};
}  // namespace detail

namespace ensemble_detail {
// The stage-one batch seam; defined after SerialScheduleEnsemble.
struct StageOneBatchAccess;
}  // namespace ensemble_detail

}  // namespace ldpc

#include "serial_ensemble_counters.hpp"
#include "serial_ensemble_integer_lane.hpp"

namespace ldpc {

template <typename T>
class SerialScheduleEnsemble {
    friend struct detail::WindowMatrixAccess;
    // Float and double messages only (the integer stores are member options,
    // not lane types): every route is written for those two types.
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "SerialScheduleEnsemble<T> takes float or double messages");
#ifdef LDPC_COMPACT_FINALISER_TESTING
    friend struct SerialEnsembleCompactFinaliserTestAccess;
#endif
#ifdef LDPC_LOGICAL_MATERIALISATION_TESTING
    friend struct SerialEnsembleLogicalMaterialisationTestAccess;
#endif
    // The member team's per-member prior-NLL storage, for the
    // one gate that has to see the producer: under
    // PathParallelLatency the team computes each converged member's
    // prior_nll_sum() in its resident stage and the finaliser selects out of
    // that storage. Nothing published distinguishes that from a master that
    // recomputed the same sums serially, so the gate reads the storage. A
    // friend declaration emits no code, and the macro is defined private on
    // one tests/cpp target, so a release build has neither the declaration nor
    // any accessor.
#ifdef LDPC_MEMBER_TEAM_SCORE_TESTING
    friend struct SerialEnsembleMemberTeamScoreTestAccess;
#endif
    // The visit-order invariance seam: reverses the member visit order of the
    // member-major backends (`horizontal_member_processing_order_`). Defined
    // private on the route identity grid's target only.
#ifdef LDPC_MEMBER_VISIT_ORDER_TESTING
    friend struct SerialEnsembleVisitOrderTestAccess;
#endif
    // The chunk block's accounting seam: what the block retains and its
    // release, and the worker clones' int8 engine workspaces. Defined in the
    // chunk-peak suite's translation unit only.
#ifdef LDPC_CHUNK_PEAK_TESTING
    friend struct SerialEnsembleChunkPeakTestAccess;
#endif

public:
    using ChannelInput = BpChannelInput<T>;
    struct CloneTag {};
    struct FinaliseCloneTag {};

    SerialScheduleEnsemble(const PCM& pcm,
                           const std::vector<T>& channel_probs,
                           std::vector<SerialEnsembleMember> members,
                           SerialEnsembleOptions<T> options);
    SerialScheduleEnsemble(const PCM& pcm,
                           ChannelInput channel,
                           std::vector<SerialEnsembleMember> members,
                           SerialEnsembleOptions<T> options);
    // Move-safe by construction: every self-referential pointer (the borrowed
    // PCM, the prepared layouts) points into `unique_ptr`-owned heap storage, so
    // a move transfers the owner and never relocates the pointee. Defaulted
    // explicitly because that safety is a contract.
    SerialScheduleEnsemble(SerialScheduleEnsemble&&) = default;
    SerialScheduleEnsemble& operator=(SerialScheduleEnsemble&&) = default;

    // Change the error probabilities. The constructor's own body builds the
    // ensemble again on the matrix, members and options held here, and takes
    // over what follows from those alone: the float member decoders, whose
    // channel changes in place, the fingerprints, layer plans and observables'
    // projection, and the node lane's timing. A refusal leaves this object as
    // it was. `commit` runs the exchange, which does not throw; a binding whose
    // read-backs of the members and options take no lock excludes them there.
    template <typename Commit = detail::RunNow>
    void update_channel_probs(const std::vector<T>& channel_probs, Commit commit = {}) {
        replace_channel(ChannelInput::from_probabilities(channel_probs), commit);
    }
    // The values are not checked; see BpDecoder::update_llrs(). They are
    // written where a decode reads them.
    template <typename Commit = detail::RunNow>
    void update_llrs(std::span<const float> llrs, Commit commit = {}) {
        load_llrs(llrs, bp::prior_bound<T>(), T(0), commit);
    }
    template <typename Commit = detail::RunNow>
    void update_llrs(std::span<const double> llrs, Commit commit = {}) {
        load_llrs(llrs, bp::prior_bound<T>(), T(0), commit);
    }

    // Generate member zero as identity, then distinct seeded Fisher-Yates
    // permutations. axes may contain one repeated axis or one axis per member;
    // an empty vector means horizontal-only. `member_cap` is the consuming
    // backend's cohort cap: this ensemble's 128 (MemberMask128) by default;
    // the CUDA owner passes its own. Generation is backend-neutral.
    static std::vector<SerialEnsembleMember> generate_members(
        const PCM& pcm,
        int member_count,
        uint64_t seed,
        const std::vector<SerialEnsembleAxis>& axes = {},
        int member_cap = static_cast<int>(SerialEnsembleCpuVoice::kMemberCap));

    // Opt-in layered member family: one conflict-graph colouring built once
    // (lazily, from incident-edge walks; no conflict matrix); every member's
    // order is a concatenation of the same colour classes, so members differ
    // only by layer order; member zero the colouring's own order (DSATUR's;
    // WeightAscending's for the one member of a vertical cohort, a single
    // path, under `Auto`), later members a seeded Fisher-Yates permutation of
    // the layer indices with used orders rejected; `member_count` above `L!`
    // is rejected. Within-layer positions
    // are never resampled (trace-equivalent orders decode bit-identically).
    // DSATUR being first-fit, every pair of layers carries a conflicting
    // cross pair, so every distinct layer order is a distinct trace (verified;
    // throws otherwise). Not a default and not a throughput device.
    //
    // `layers` replaces the colouring with the caller's own
    // disjoint exact cover of the axis, validated by the shared layer plan at
    // this call. The permutation machinery above is unchanged (it permutes
    // layer indices and never looks inside a layer, so it works on either
    // source), but the trace guarantee does not transfer: DSATUR's first-fit
    // property is what makes every layer pair conflict, and a caller's
    // partition need not have it, so two layer orders of a supplied partition
    // can be trace-equivalent. That is why `require_schedule_diversity`
    // remains the gate a caller who needs distinct traces asks for by name.
    // `member_cap` as for generate_members.
    static std::vector<SerialEnsembleMember> generate_layered_members(
        const PCM& pcm,
        int member_count,
        uint64_t seed,
        SerialEnsembleAxis axis = SerialEnsembleAxis::HorizontalChecks,
        SerialEnsembleColouringSpec colouring = {},
        int* out_layer_count = nullptr,
        const std::vector<std::vector<int>>* layers = nullptr,
        int member_cap = static_cast<int>(SerialEnsembleCpuVoice::kMemberCap));

    // Number of layers in the partition `generate_layered_members` would
    // permute for two or more members (`Auto`: DSATUR's). Reported separately
    // so a caller can see the `L!` ceiling before asking for members.
    //
    // `layers` is the caller's own partition in place of the colouring, and
    // its index space is the scheduled axis's own units: on
    // `HorizontalChecks` a group holds check rows, on `VerticalBits` it holds
    // bit columns. Validated here exactly as the generator validates it, so
    // this is also the cheapest way to have a supplied cover checked before
    // building a decoder around it.
    static int layered_layer_count(
        const PCM& pcm,
        SerialEnsembleAxis axis = SerialEnsembleAxis::HorizontalChecks,
        SerialEnsembleColouringSpec colouring = {},
        const std::vector<std::vector<int>>* layers = nullptr);

    const std::vector<uint8_t>& decode(
        const std::vector<uint8_t>& syndrome);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    void set_logical_observables(const PCM& logical_pcm,
                                 bool enable_logical_only = true);
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return logical_enabled_; }
    int logical_observable_count() const noexcept {
        return logical_enabled_ ? logical_pcm_.check_count : 0;
    }
    bool get_logical_only() const noexcept { return logical_only_; }
    // Defined out of line so it does what its two siblings
    // (set_logical_observables / clear_logical_observables) do: propagate to
    // the one-member bypass decoder and drop the cached clones. A bare field
    // write would leave `direct_decoder_` and every TLS/SIMD clone on the
    // previous mode.
    void set_logical_only(bool enabled);

    // The decoder's own ISA cap (`backend=`). Configuration time, and it
    // re-resolves everything the previous cap was baked into: the cached
    // node-lane decision, and the member decoders whose own within-shot route
    // levers read a cap. Defined out of line for the same reason
    // set_logical_only() is: a bare field write would leave the one-member
    // bypass decoder and every cached clone on the old cap.
    void set_backend_request(const char* request);
    const char* backend_request_name() const noexcept {
        return options_.backend_forced
                   ? runtime::backend_name(options_.backend_cap)
                   : "auto";
    }

    // `packed_syndromes` is the packed mirror's optional bit-packed mirror of
    // `syndromes`; see ldpc::PackedSyndromeRows. It reaches the cross-shot
    // driver and nothing else, so supplying it can only remove reads: every
    // other path, including the scalar oracle, still reads the byte rows.
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out_decodings,
                      std::vector<int>* out_iters = nullptr,
                      std::vector<uint8_t>* out_converged = nullptr,
                      std::vector<int>* out_selected_members = nullptr,
                      int num_threads = 0,
                      const PackedSyndromeRows* packed_syndromes = nullptr);
    void batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                              std::vector<std::vector<uint8_t>>& out_logicals,
                              std::vector<int>* out_iters = nullptr,
                              std::vector<uint8_t>* out_converged = nullptr,
                              std::vector<int>* out_selected_members = nullptr,
                              int num_threads = 0,
                              const PackedSyndromeRows* packed_syndromes =
                                  nullptr);

    bool last_converged() const noexcept { return last_converged_; }
    int last_iters() const noexcept { return last_iterations_; }
    int last_selected_member() const noexcept { return last_selected_member_; }
    SerialEnsembleAxis last_selected_axis() const noexcept {
        return last_selected_axis_;
    }
    int last_candidate_count() const noexcept { return last_candidate_count_; }
    // The one-word getter: exact for a mask that fits a word and a refusal
    // otherwise. Wide callers use the two-word getter.
    uint64_t last_converged_member_mask() const {
        if (last_converged_member_mask_.high_word() != 0U) {
            LDPC_THROW("converged member mask exceeds one word; use last_converged_member_mask_words");
        }
        return last_converged_member_mask_.low_word();
    }
    std::array<uint64_t, 2> last_converged_member_mask_words() const noexcept {
        return last_converged_member_mask_.words();
    }
    const std::vector<T>& last_aggregate_llrs() const {
        if (direct_decoder_) {
            // The row BpDecoder::round_history_handoff() names: the
            // round-minimum plane under llr_history = RoundMinimum once the
            // shot completed a round, the final posterior otherwise.
            return direct_decoder_->round_history_handoff().data() ==
                           direct_decoder_->decoding_llrs.data()
                       ? direct_decoder_->decoding_llrs
                       : direct_decoder_->round_minimum_llrs_;
        }
        if (integer_lane_) {
            return integer_lane_posterior();
        }
        return aggregate_llrs_;
    }
    const std::vector<T>& last_posterior_llrs() const {
        if (direct_decoder_) {
            return direct_decoder_->decoding_llrs;
        }
        if (integer_lane_) {
            return integer_lane_posterior();
        }
        if (last_selected_member_ >= 0) {
            // A node-lane decode never ran the scalar member
            // decoders, so their decoding_llrs are stale; the selected
            // member's posterior is republished from the dense backend block
            // instead. Every other path leaves the flag clear and reads the
            // member decoder; an integer store has none
            // (its executors publish above) and falls through.
            if (node_lane_posterior_published_) {
                return node_lane_selected_posterior_;
            }
            if (const auto& member = member_decoders_[static_cast<size_t>(
                    last_selected_member_)]) {
                return member->decoding_llrs;
            }
        }
        return aggregate_llrs_;
    }

    int member_count() const noexcept {
        return static_cast<int>(members_.size());
    }
    int correction_limit() const noexcept { return options_.correction_limit; }
    // The round-minimum history that runs: the configured value, resolved at
    // construction (serial_ensemble_effective_llr_history).
    LlrHistoryMode llr_history() const noexcept { return options_.llr_history; }
    // The two opt-in policy fields, reported so a configuration that set one
    // is distinguishable from one that did not.
    SerialEnsembleConvergenceCheck convergence_check() const noexcept {
        return options_.convergence_check;
    }
    SerialEnsembleFailureAggregate failure_aggregate() const noexcept {
        return options_.failure_aggregate;
    }
    // What the configured value runs here: Both resolves to FirstTwo unless a
    // repair pipeline solves the further rows (serial_ensemble_multi_row_repair).
    SerialEnsembleFailureAggregate resolved_failure_aggregate() const noexcept {
        return ensemble_detail::resolved_failure_aggregate(
            options_.failure_aggregate,
            ensemble_detail::serial_ensemble_multi_row_repair(options_, members_.size()));
    }
    const char* failure_aggregation_policy() const noexcept {
        return ensemble_detail::failure_aggregation_policy(
            members_.size(), resolved_failure_aggregate());
    }
    // The posterior rows a compact cross-shot payload stores per shot: the
    // members a failed shot's rows read (failure_posterior_member_count), then
    // the final-posterior tail where it applies (compact_final_tail). The int16
    // store and requested diagnostics keep every member's row.
    size_t compact_posterior_member_count() const noexcept {
        return (int16_messages() || options_.collect_statistics
                    ? members_.size()
                    : ensemble_detail::failure_posterior_member_count(
                          members_.size(), resolved_failure_aggregate())) +
               (compact_final_tail() ? ensemble_detail::kFinalPosteriorTailRows : 0U);
    }
    // Whether a compact payload carries members 0 and 1's final posteriors
    // after the members' rows (ensemble_detail::kFinalPosteriorTailRows): the
    // final first-two and all-member rows run and their own rows hold
    // round-minimum planes.
    bool compact_final_tail() const noexcept {
        return options_.llr_history == LlrHistoryMode::RoundMinimum &&
               ensemble_detail::has_further_failure_rows(members_.size(),
                                                   resolved_failure_aggregate());
    }
    // The further rows (ensemble_detail::has_further_failure_rows). A failed shot
    // then also carries the SECS, the final first-two and the all-member rows,
    // and a repair
    // stage stages [last_aggregate_llrs() | last_further_rows_llrs()],
    // handoff_width() values a shot; otherwise the further rows are empty and
    // the width is bit_count.
    std::span<const T> last_further_rows_llrs() const noexcept {
        return ensemble_detail::has_further_failure_rows(
                   members_.size(), resolved_failure_aggregate())
                   ? std::span<const T>(further_rows_llrs_)
                   : std::span<const T>();
    }
    std::size_t handoff_width() const noexcept {
        return static_cast<std::size_t>(pcm_->bit_count) *
               ensemble_detail::failure_row_count(members_.size(),
                                                  resolved_failure_aggregate());
    }
    // Whether correction `a` costs strictly less prior NLL than `b`, under the
    // configured score_arithmetic and the candidate selection's own tables.
    bool prior_cost_less(std::span<const uint8_t> a,
                         std::span<const uint8_t> b) const;
    // Member `member_id`'s own hand-off row of the last failed shot, under
    // options_.member_repair_rows: its round-minimum plane (every member keeps
    // one under llr_history = RoundMinimum), else its final posterior. Valid
    // until the next decode.
    const T* member_repair_row(size_t member_id) const {
        return member_repair_rows_.data() + member_id * static_cast<size_t>(pcm_->bit_count);
    }

    SerialEnsembleScoreArithmetic score_arithmetic() const noexcept {
        return options_.score_arithmetic;
    }
    bool collect_statistics() const noexcept {
        return options_.collect_statistics;
    }
    bool require_schedule_diversity() const noexcept {
        return options_.require_schedule_diversity;
    }
    // Option read-back: each accessor reports the value one constructor
    // keyword was given, allocates nothing and cannot change a decode
    // (provenance dumps, manifests and the preset round trip need it).
    int max_iterations() const noexcept { return options_.bp.max_iterations; }
    T min_sum_offset() const noexcept { return options_.bp.min_sum_offset; }
    T min_sum_normalization() const noexcept {
        return options_.bp.min_sum_normalization;
    }
    T min_sum_clamp() const noexcept { return options_.bp.min_sum_clamp; }
    SerialEnsembleSimdMode simd_mode() const noexcept {
        return options_.simd_mode;
    }
    SerialEnsembleExecutionPolicy execution_policy() const noexcept {
        return options_.execution_policy;
    }
    SerialEnsembleVerticalWaveMode vertical_wave_mode() const noexcept {
        return options_.vertical_wave_mode;
    }
    SerialEnsembleNodeLaneMode node_lane_mode() const noexcept {
        return options_.node_lane_mode;
    }
    SerialEnsembleChunkByteBudget chunk_byte_budget() const noexcept {
        return options_.chunk_byte_budget;
    }
    // The message store's precision and Q-format; see
    // SerialEnsembleMessagePrecision. `message_frac_bits` is validated and
    // kept at every precision, whether or not the format is on; an omitted
    // count is kept as the count it resolved to at construction.
    SerialEnsembleMessagePrecision message_precision() const noexcept {
        return options_.message_precision;
    }
    int message_frac_bits() const noexcept {
        return options_.message_frac_bits;
    }
    // The int8 store's posterior freeze as configured; true and
    // unread at every other store.
    bool sticky_posterior() const noexcept {
        return options_.sticky_posterior;
    }
    // The arrival cutoff as configured (SerialEnsembleOptions).
    bool arrival_cutoff() const noexcept {
        return options_.arrival_cutoff;
    }
    // The int8 store's test surface: the raw posterior codes and
    // per-member iteration counts of the last single-shot decode on this
    // object (member-major, bit_count codes per member), and the resolved
    // fraction bits that dequantise them. Empty at every other store. The
    // pi-identity gate reads them against BpDecoder(precision='i8') on the
    // row-permuted problem; nothing in the library decides anything on them.
    // On the one-member int8 delegate the one member is the lane: its raw
    // posterior codes and its rounds.
    const std::vector<std::int8_t>& int8_member_posteriors() const noexcept {
        if (integer_lane_ && integer_lane_->int8()) {
            const std::vector<std::int8_t>* codes = &int8_posteriors_;
            integer_lane_->visit([&](const auto& lane) {
                using L = typename std::remove_cvref_t<decltype(lane)>::lane_type;
                if constexpr (std::is_same_v<L, std::int8_t>) {
                    codes = &detail::BpSimdOwnerAccess::posterior_codes(lane);
                }
            });
            return *codes;
        }
        return int8_posteriors_;
    }
    const std::vector<int>& int8_member_iterations() const noexcept {
        return integer_lane_ && integer_lane_->int8() ? integer_lane_iterations_
                                                      : int8_iterations_;
    }
    int int8_frac_bits() const noexcept { return int8_frac_bits_; }
    // The integer store's configuration-time quantisation report, at the
    // resolved count (the int8 store's per-axis default made concrete, while
    // message_frac_bits() keeps the configured value); null at the
    // float store. Nothing decodes from it.
    // Built when it is first read.
    const quantization::QuantizationReport* quantization_report() const {
        if (!quantization_report_ && !integer_lane_ && (int16_messages() || int8_messages())) {
            build_quantization_report();
        }
        return quantization_report_ ? &*quantization_report_ : nullptr;
    }
    // The member backend the int8 node lane requires: the layered int8 iteration
    // of the same ISA as the node-lane object of this build.
    static bpsimd::LayeredSingleShotBackend
    int8_node_lane_member_backend() noexcept {
        return ensemble_simd::node_lane_i8_backend() ==
                       runtime::CpuSimdBackend::Neon
                   ? bpsimd::LayeredSingleShotBackend::Neon
                   : bpsimd::LayeredSingleShotBackend::Avx512;
    }
    // The cross-shot route's member-major posterior block of the last chunk
    // the last batch ran ([member][shot][bit]; empty when the batch took the
    // per-shot loop) and that route's kernel: the batch pi-identity gate's
    // read-back (tests/ensembles/test_serial_ensemble_int8_store.py). A zero-syndrome
    // shot's rows are not written and hold whatever the block held before,
    // unspecified bytes on a block that has just grown (it is never filled).
    using Int8PosteriorBlock =
        std::vector<std::int8_t, ensemble_detail::DefaultInitAllocator<std::int8_t>>;
    const Int8PosteriorBlock& int8_batch_member_posteriors()
        const noexcept {
        return int8_batch_posteriors_;
    }
    int int8_cross_shot_width() const noexcept { return int8_cross_shot_width_; }
    // The vector member kernel's reach tally: rows it processed
    // through a vector block on this object since the store was prepared,
    // summed over the members' own slots (`int8_rows_vectorized_`).
    uint64_t int8_member_rows_vectorized() const noexcept {
        uint64_t rows = 0;
        for (size_t slot = 0; slot < int8_rows_vectorized_.size();
             slot += kInt8RowsVectorizedStride) {
            rows += int8_rows_vectorized_[slot];
        }
        return rows;
    }
    // Whether this one-member integer store answers through the
    // direct integer lane (serial_ensemble_integer_lane_applies), and that
    // lane, for the route read-back. `visit_integer_lane` requires one.
    bool integer_lane_delegate() const noexcept {
        return integer_lane_ != nullptr;
    }
    template <typename F>
    void visit_integer_lane(F&& f) const {
        integer_lane_->visit(std::forward<F>(f));
    }
    // The preparation witness: how many one-time preparations this
    // decoder and the worker clones it has built have performed, ever.
    // Read it before and after a decode and the difference is what that
    // decode prepared. Everything whose inputs are the constructor's is
    // counted at construction, so a warm decoder's second decode adds
    // nothing; a first batch adds one group per clone it had to build,
    // which is the one preparation whose trigger is genuinely the call.
    uint64_t preparations_performed() const noexcept {
        // Every retained slot: the number is how many preparations
        // have ever happened, and a narrower call
        // does not un-prepare the clones a wider one built.
        uint64_t total = preparations_;
        for (const auto& worker : tls_pool_.slots()) {
            total += worker->preparations_;
        }
        for (const auto& worker : finaliser_pool_.slots()) {
            total += worker->preparations_;
        }
        return total;
    }
    // The member-generation seed, as constructed. See
    // SerialEnsembleOptions::member_seed: this is provenance, not a generator
    // input, and an explicitly supplied member cohort reports 0 because
    // `members` is that cohort's source.
    uint64_t seed() const noexcept { return options_.member_seed; }
    // Which family drew the member set, and under which colouring. See
    // SerialEnsembleOptions::member_family: provenance, not a generator
    // input, and an explicitly supplied cohort reports the defaults because
    // `members` is that cohort's source.
    SerialEnsembleMemberFamily member_family() const noexcept {
        return options_.member_family;
    }
    SerialEnsembleColouring layered_colouring() const noexcept {
        return options_.layered_colouring.strategy;
    }
    // Member identity is the trace. Two orders that
    // differ only by transposing non-conflicting neighbours are the same
    // decoder and decode bit-identically, so they are counted once here.
    int effective_distinct_schedules() const noexcept {
        return effective_distinct_schedules_;
    }
    // Companion counter: distinct raw `(axis, order)` descriptors. The gap
    // between this and `effective_distinct_schedules()` is exactly the
    // trace-identity trap: a generator that resamples within-wave positions
    // reports M distinct orders while running one decoder M times.
    int distinct_member_orders() const noexcept {
        return distinct_member_orders_;
    }
    int explicit_duplicate_count() const noexcept {
        return explicit_duplicate_count_;
    }
    const std::vector<SerialEnsembleMember>& members() const noexcept {
        return members_;
    }
    const std::vector<SerialScheduleFingerprint>& fingerprints() const noexcept {
        return fingerprints_;
    }
    const SerialEnsembleCounters& counters() const noexcept { return counters_; }
    // The path capacity record (decoders/core/path_capacity.hpp). path_capacity(): the configuration's, one shot's
    // members against the physical cores of the process's affinity, read live (the member team itself may run up to
    // the logical CPUs, so a cohort above the cores runs on SMT siblings: `rounds` above 1 says so).
    // last_path_capacity(): the last call's, what ran one shot's members at once: the member team or the cohort
    // (counters().path_capacity), else one worker a shot, its members in turn. The member count is never lowered.
    PathCapacity path_capacity() const noexcept {
        return make_path_capacity(member_count(), member_count(), detail::path_thread_capacity());
    }
    PathCapacity last_path_capacity() const noexcept {
        return counters_.path_capacity.paths != 0 ? counters_.path_capacity
                                                  : make_path_capacity(member_count(), member_count(), 1);
    }
    // The cross-shot dense block this decoder holds: one chunk's member
    // posterior rows plus its per-(shot, member) iteration and convergence
    // words; the state the tile-local finalisation consumes in place, and
    // the term the peak-state formula is stated in (under secs, also the
    // chunk's SECS sums). Capacities, because a smaller chunk
    // resizes down and keeps its storage, so the
    // capacity is the peak. Ungated (no statistics flag). Zero before the
    // first cross-shot batch and on a decoder that never runs one.
    size_t cross_shot_dense_state_bytes() const noexcept {
        if (!simd_output_) {
            return 0;
        }
        return simd_output_->posterior_llrs.capacity() * sizeof(T) +
               simd_output_->iterations.capacity() * sizeof(int) +
               simd_output_->converged.capacity() * sizeof(uint8_t) +
               simd_output_->hard_decisions.capacity() * sizeof(uint8_t) +
               simd_output_->posterior_finite.capacity() * sizeof(uint8_t) +
               simd_output_->posterior_saturations.capacity() *
                   sizeof(uint32_t) +
               secs_sums_.capacity() * sizeof(std::int32_t);
    }
    int bit_count() const noexcept { return pcm_->bit_count; }
    int check_count() const noexcept { return pcm_->check_count; }

    // Prepared within-shot route readback, before any decode. For a call of
    // `shots` shots through the batch methods (`batch_entry`) or the
    // single-shot decode it answers which route the call takes and what the
    // batch-one devices would do, from the same call-shape confinement, the
    // same cached node-lane decision (resolved at construction and again by
    // set_backend_request; one cache, one decision), the same prepared member
    // kernels and the same witness
    // helpers the decode path reads. Nothing is prepared or allocated here.
    // The published witnesses (`counters`) remain the record of what a call
    // ran; a member that proves its syndrome before any round publishes no
    // kernel.
    struct PreparedWithinShotRoute {
        // A multi-shot call at or above an integer store's per-shot crossover:
        // the cross-shot route is consulted. Whether the batch takes it or runs
        // the per-shot loop is what the vertical-wave fields answer (the
        // call-shape reason, or the members' own wave answer).
        bool cross_shot = false;
        // The one-member bypass answers the call on the maintained decoder;
        // the ensemble's node lane and vertical wave are not asked.
        bool maintained_bypass = false;
        // The node lane (horizontal members).
        bool node_lane_consulted = false;
        bool node_lane_adopted = false;
        const char* node_lane_reason = "";
        // The vertical wave (vertical int16 members); empty when no member
        // asks.
        bool vertical_wave_consulted = false;
        bool vertical_wave_adopted = false;
        const char* vertical_wave_reason = "";
        // The object the batch-one route would publish in
        // counters.selected_backend / selected_vector_width, when it is fixed
        // by preparation; `object_prepared` is false where the call itself
        // decides (a cross-shot call, or several shots on their per-shot
        // routes).
        bool object_prepared = false;
        SerialEnsembleBackend backend = SerialEnsembleBackend::Scalar;
        int width = 1;
        // The owner's own reason for the executor, where one route fixes it
        // (the int16 scalar oracle, the int16 member kernel, an integer call
        // below its per-shot crossover); empty otherwise.
        const char* executor_reason = "";
    };
    PreparedWithinShotRoute prepared_within_shot_route(std::size_t shots,
                                                       bool batch_entry,
                                                       int num_threads = 0);
    // The integer stores' per-shot crossover: the active-shot count below
    // which a call runs each shot on the store's per-shot route (T workers
    // over shots) instead of its cross-shot engine, at this store's precision
    // and member axis (runtime/call_shape.hpp holds the measured values); the
    // float stores' table entry is zero. The int16 store's lane floor and
    // int8_batch_route() both read it, so a one-shot call never enters a
    // cross-shot tile at either integer precision.
    size_t integer_per_shot_crossover(int workers) const noexcept;

private:
    // Whether a call of `active_shots` runs per shot because of that
    // crossover: an integer store whose cross-shot engine is reachable and a
    // call below it. The counters' reason and the route readback read it.
    bool integer_crossover_declines(size_t active_shots,
                                    int workers) const noexcept;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct PcmGraphOwnershipTestAccess;
#endif
    // The ensemble+LSD-0 and ensemble+OSD-0 pipelines' one body consumes the
    // stage-one products: the stable simd_failure_shots_ /
    // batch_aggregate_llrs_ pair, the worker counter lifecycle, and the
    // prevalidated single-shot and cross-shot entry points.
    template <class Family>
    friend class detail::EnsemblePipelineCore;
    // The batch drivers' failure stage and the route question it answers.
    friend struct ensemble_detail::StageOneBatchAccess;

    // One member's published hard decision, resolved once per member.
    // Scalar members publish their own decision array; a dense SIMD view
    // exposes only the member-major posterior block, whose strict sign is the
    // decision.
    struct MemberHardView {
        const uint8_t* published = nullptr;
        const uint8_t* packed = nullptr;
        const T* posterior = nullptr;

        uint8_t value(size_t bit) const noexcept {
            if (published != nullptr) {
                return published[bit];
            }
            if (packed != nullptr) {
                return static_cast<uint8_t>(
                    (packed[bit >> 3U] >> (bit & 7U)) & uint8_t{1});
            }
            return static_cast<uint8_t>(
                bp::negative_sign(posterior[bit]) ? 1U : 0U);
        }
    };

    // The two direct publication kernels.  The physical arm unpacks the
    // selected compact hard row (or copies/thresholds its scalar sibling)
    // straight into the caller's row.  The logical arm consumes a compact row
    // through the immutable adaptive observable plan, and a published byte
    // row through the same plan once packed into `pack_scratch` (the member's
    // logical_pack_row(), empty where the plan is CSR-shaped); a posterior
    // row, and a published row without scratch, keep the exact CSR fold.
    void unpack_member_hard(MemberHardView view,
                            detail::MutableRowView physical_out) const;
    void project_member_hard(MemberHardView view,
                             detail::MutableRowView logical_out,
                             std::span<uint8_t> pack_scratch = {}) const;
    // The bytes logical_pack_scratch_ holds for `plan`: one row of whole plan
    // words per member, none for a CSR-shaped plan, which reads bytes.
    static size_t logical_pack_bytes(
        const detail::PackedLogicalProjectionPlan* plan,
        size_t members) noexcept {
        return plan != nullptr &&
                       plan->mode() != detail::PackedLogicalProjectionMode::Csr
                   ? members * static_cast<size_t>(plan->words()) * 8U
                   : 0U;
    }
    // Member `member_id`'s row of logical_pack_scratch_, or an empty span.
    std::span<uint8_t> logical_pack_row(size_t member_id) noexcept {
        if (logical_pack_scratch_.empty()) {
            return {};
        }
        const size_t row = logical_pack_scratch_.size() / members_.size();
        return {logical_pack_scratch_.data() + member_id * row, row};
    }
    void publish_selected_output(
        bool zero_syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        const ensemble_detail::SelectedOutputPublication& publication);

    // What a candidate's score reads of the channel. The worker clones share
    // one object, which a new channel changes in place between two calls.
    struct SoftplusPriorTables {
        // The Double rule: softplus(+L_b) of a set bit, softplus(-L_b) of a
        // clear one.
        std::vector<double> hard1;
        std::vector<double> hard0;
        // The Integer rule. softplus(+L) - softplus(-L) = L, so a set bit costs
        // its LLR, in units of 2^-scale; the cost of the zero row is the same
        // for every candidate and is left out.
        std::vector<T> llrs;
        int scale = 0;
        double unit = 1.0;  // 2^scale
        long long cost(size_t bit) const noexcept {
            return std::llround(static_cast<double>(llrs[bit]) * unit);
        }
    };

    SerialScheduleEnsemble(const SerialScheduleEnsemble& src, CloneTag);
    SerialScheduleEnsemble(const SerialScheduleEnsemble& src,
                           FinaliseCloneTag);
    // Internal ownership-sharing seam for composed pipelines that have already
    // captured and validated the caller's PCM. The friend pipeline passes the
    // exact immutable snapshot it owns; public constructors remain value-based
    // and capture once at their boundary. It builds the composed store, never
    // the one-member integer delegate the public constructors take
    // (serial_ensemble_integer_lane_applies): a pipeline has already answered
    // its own one-member question before it composes an ensemble.
    SerialScheduleEnsemble(detail::PcmGraphPtr graph,
                           ChannelInput channel,
                           std::vector<SerialEnsembleMember> members,
                           SerialEnsembleOptions<T> options);
    // The one construction body; `integer_lane_allowed` is false exactly for
    // a pipeline's store.
    SerialScheduleEnsemble(detail::PcmGraphPtr graph,
                           ChannelInput channel,
                           std::vector<SerialEnsembleMember> members,
                           SerialEnsembleOptions<T> options,
                           bool integer_lane_allowed);
    // `src` on another channel, without its float member decoders until
    // hand_over_members() moves them in. For update_channel_probs().
    SerialScheduleEnsemble(const SerialScheduleEnsemble& src, ChannelInput channel);
    void hand_over_members(SerialScheduleEnsemble& next) noexcept;
    // Takes the values in place, each within +-bound and, where `least` is
    // positive, not below it. An integer store quantises them first, which can
    // refuse them.
    template <typename Source, typename Commit>
    void load_llrs(std::span<const Source> llrs, T bound, T least, Commit commit) {
        const auto raise = [least](std::vector<T>& channel) {
            if (least > T(0)) {
                for (T& value : channel) value = std::max(value, least);
            }
        };
        if (integer_lane_ || int16_messages() || int8_messages()) {
            std::vector<T> channel = channel_detail::with_bounded_llrs(channel_llrs_, llrs, bound);
            raise(channel);
            if (integer_lane_) {
                replace_channel(ChannelInput::from_llrs(channel), commit);
            } else if (int8_messages()) {
                change_integer_channel(channel, quantise_priors<std::int8_t>(channel), commit);
            } else {
                change_integer_channel(channel, quantise_priors<std::int16_t>(channel), commit);
            }
            return;
        }
        const bool negative = channel_detail::load_bounded_llrs(llrs, std::span<T>(channel_llrs_), bound);
        raise(channel_llrs_);
        allow_zero_syndrome_shortcut_ =
            llrs.size() < channel_llrs_.size()
                ? bp::allows_zero_syndrome_shortcut(channel_llrs_.data(), pcm_->bit_count)
                : least > T(0) || !negative;
        spread_channel();
    }
    // The codes of an integer store's priors, with what the quantiser did.
    template <typename Code>
    struct QuantisedPriors {
        std::vector<Code> codes;
        ensemble_simd::PriorRankReport rank;
        uint64_t saturations = 0;
    };
    template <typename Code>
    QuantisedPriors<Code> quantise_priors(const std::vector<T>& llrs);
    template <typename Code>
    void store_priors(const QuantisedPriors<Code>& priors);
    void place_int8_vertical_priors();
    void build_quantization_report() const;
    template <typename Code, typename Commit>
    void change_integer_channel(const std::vector<T>& channel, const QuantisedPriors<Code>& priors,
                                Commit commit) {
        commit([&] {
            std::copy(channel.begin(), channel.end(), channel_llrs_.begin());
            allow_zero_syndrome_shortcut_ =
                bp::allows_zero_syndrome_shortcut(channel_llrs_.data(), pcm_->bit_count);
            store_priors(priors);
            quantization_report_.reset();
            spread_channel();
        });
    }
    // Hands channel_llrs_ to what reads its own form of it.
    void spread_channel();
    void change_member_channels(const std::vector<T>& llrs) noexcept;
    // Brings a worker clone to the channel of the object it was cloned from.
    void follow_channel(const SerialScheduleEnsemble& src);
    template <typename Commit>
    void replace_channel(ChannelInput channel, Commit commit) {
        SerialScheduleEnsemble next(*this, channel);
        commit([&] {
            hand_over_members(next);
            *this = std::move(next);
        });
    }

    // What a one-member object builds: see
    // `serial_ensemble_one_member_bypass_applies` in
    // serial_ensemble_options.hpp, which is the one definition of that
    // question and is asked by this class and by the two repair pipelines
    // alike.
    // `src` is null, or the ensemble of the same matrix, members and options
    // whose channel-independent products this object already holds.
    void initialise(ChannelInput channel, bool direct_bypass,
                    const SerialScheduleEnsemble* src = nullptr);
    // A copy's return row and staging rows for the observables whose matrix
    // and projection it shares with its source.
    void install_shared_observables();
    // The one-member integer delegate's construction, single
    // shot, flat batch and posterior read-back
    // (serial_ensemble_integer_lane.tpp).
    void build_integer_lane();
    const std::vector<uint8_t>& decode_integer_lane(
        detail::SyndromeView syndrome, bool logical,
        ensemble_detail::ShotSyndromeState state);
    void batch_decode_integer_lane(detail::SyndromeRowsView syndromes,
                                   detail::MutableRowsView out,
                                   std::vector<int>* out_iters,
                                   std::vector<uint8_t>* out_converged,
                                   std::vector<int>* out_selected_members,
                                   int num_threads,
                                   bool logical_output);
    const std::vector<T>& integer_lane_posterior() const;
    void validate_options_and_members() const;
    void capture_channel_llrs(ChannelInput channel);
    void build_softplus_tables(const std::vector<T>& llrs);
    void build_member_decoders();
    void size_member_state();
    void size_first_two_history();
    void arm_direct_history();
    void build_fingerprints();
    std::unique_ptr<BpDecoder<T>> make_member_decoder(
        size_t member_id) const;
    // `state` is what the caller already knows about this row's syndrome; a
    // batch hands over the boundary classification's answer and `Unknown`
    // (the default, for a caller that validated one row and no more) makes
    // this call classify it: once, on whichever route it takes.
    const std::vector<uint8_t>& decode_prevalidated(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy =
            ensemble_detail::PhysicalOutputMaterialisation::All,
        ensemble_detail::ShotSyndromeState state =
            ensemble_detail::ShotSyndromeState::Unknown);
    const std::vector<uint8_t>& decode_logical_prevalidated(
        detail::SyndromeView syndrome,
        ensemble_detail::ShotSyndromeState state =
            ensemble_detail::ShotSyndromeState::Unknown);
    void run_multi_member(detail::SyndromeView syndrome,
                          ensemble_detail::PhysicalOutputMaterialisation
                              output_policy,
                          ensemble_detail::ShotSyndromeState state);
    // The per-shot prologue and the post-round member gather the scalar and
    // member-team routes share; see their definitions.
    bool begin_multi_member_shot(
        detail::SyndromeView syndrome,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state);
    bool gather_member_states(bool skip_witnesses,
                              bool count_mid_iteration_stops,
                              int shot_rounds);
    // Publish a maintained-member kernel after a non-zero shot ran;
    // worker-clone provenance is carried to its owner only after the scalar
    // batch route has joined.
    void publish_maintained_member_backend(bool horizontal_edge_ran) noexcept;
    // The (backend, width) witness of the horizontal edge object. Shared by
    // publish_maintained_member_backend() and the prepared route readback, so
    // the two cannot name different objects.
    static ensemble_detail::BackendWitness maintained_member_witness() noexcept;
    // Publish the vertical wave's per-round lane occupancy, summed over the
    // members that adopted it. Statistics-gated inside, so every caller reads
    // the same rule.
    // The wave's occupancy and, where it declined, the clause it declined by:
    // the four counters read zero for a decline and for an absent object
    // alike, so the sentence is what separates them.
    void publish_vertical_wave_occupancy(
        const ensemble_simd::NodeLaneOccupancy& occupancy,
        const char* decline_reason = "");
    // The scalar member decoders' zero-syndrome publication: member zero in
    // full (the copies the algebraic finaliser selects and
    // last_posterior_llrs() republishes), every other member its status alone
    // (nothing reads the other copies and the next shot re-seeds them).
    void publish_zero_syndrome_members();
    // Seed one member for a shot, cold, from the channel priors, at round 0.
    void begin_member_shot(size_t member_id) {
        auto& decoder = *member_decoders_[member_id];
        if (members_[member_id].axis == SerialEnsembleAxis::HorizontalChecks) {
            decoder.begin_serial_horizontal_checkwise_min_sum_shot();
        } else {
            decoder.begin_serial_vertical_bitwise_min_sum_shot();
        }
    }
    // `split_width` >= 2 runs the layer-split team member_split_width()
    // adopted; 1 runs one thread a member.
    void run_multi_member_path_parallel(
        detail::SyndromeView syndrome,
        int num_threads,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state,
        int split_width = 1);
    void finalise_member_states(detail::SyndromeView syndrome,
                                bool zero_syndrome,
                                ensemble_detail::PhysicalOutputMaterialisation
                                    output_policy,
                                bool stage_logical_row = true);
    // Statistics-only; see SerialEnsembleCounters::total_member_rounds.
    void accumulate_member_round_waste(int cutoff) noexcept;
    // `score_workers > 1` scores the candidates in a team of that many workers
    // (the composed node-lane route's finaliser) before the serial tail; 1 is
    // the serial finaliser the cross-shot finaliser clones run inside their own
    // region. A compact retirement view rejects a team: its workers read dense
    // posterior rows.
    void finalise_dense_member_states(
        detail::SyndromeView syndrome,
        const T* posterior_llrs,
        const int* iterations,
        const uint8_t* converged,
        ensemble_detail::PhysicalOutputMaterialisation output_policy,
        ensemble_detail::ShotSyndromeState state,
        int score_workers = 1,
        const uint8_t* compact_hard_decisions = nullptr,
        const uint8_t* compact_posterior_finite = nullptr,
        size_t compact_hard_row_stride = 0,
        ensemble_detail::SelectedOutputPublication publication = {});
    const T* member_posterior_data(size_t member_id) const;
    // The row member `member_id` gives a failed shot's aggregate: its
    // round-minimum plane where this shot folded one (members 0 and 1 under
    // llr_history = RoundMinimum), member_posterior_data() otherwise.
    const T* failure_posterior_data(size_t member_id) const;
    // The row member `member_id` gives the final first-two and all-member
    // rows: its final posterior under either history (the compact payload's
    // tail for members 0 and 1, compact_final_tail).
    const T* final_posterior_data(size_t member_id) const;
    MemberHardView member_hard_view(size_t member_id) const;
    // Publish the selected member's logical row, which this shot staged: the
    // member team's in-path projection, or the finaliser's
    // stage_selected_logical().
    void publish_selected_logical(size_t member_id,
                                  detail::MutableRowView logical_out) const;
    // Whether this call will publish a logical row: a property of the
    // call. `logical_enabled_` says observables are installed,
    // and a decoder that has them still answers ordinary physical `decode()`
    // and `batch_decode()`; gating the team's per-member projection on the
    // configuration would make every such call project M rows and discard all
    // of them, which on a projection-heavy observable matrix is most of the
    // work the call does. Set by the two entry points that go on to call
    // `publish_selected_logical`, and by nothing else: the repair pipelines
    // stage physical rows through the same `None` output policy and must not
    // be mistaken for logical callers.
    bool logical_publication_requested_ = false;
    // Scoped so a throwing decode cannot leave the request set for the next
    // call, and so the two entry points cannot forget to clear it.
    class LogicalPublicationScope {
    public:
        LogicalPublicationScope(SerialScheduleEnsemble& owner, bool requested)
            : owner_(owner),
              previous_(owner.logical_publication_requested_) {
            owner_.logical_publication_requested_ = requested;
        }
        ~LogicalPublicationScope() {
            owner_.logical_publication_requested_ = previous_;
        }
        LogicalPublicationScope(const LogicalPublicationScope&) = delete;
        LogicalPublicationScope& operator=(const LogicalPublicationScope&) =
            delete;

    private:
        SerialScheduleEnsemble& owner_;
        bool previous_;
    };
    // Workers score their members and check finiteness. On an all-failed
    // shot they compute L2 denominators in ascending bit order. A worker parks
    // its exception. The caller selects in member order.
    void score_team_members(size_t worker,
                            const ensemble_detail::TeamSync& team) noexcept;
    // Project this member into its staging row. A team worker owns
    // that row and its pack scratch until the join.
    void project_logical_row(size_t member_id);
    // The published member's logical row, staged by the finaliser while the
    // member's hard decision is still installed: one fold of the observable
    // matrix into the member's `team_scores_.logical` row, which
    // publish_selected_logical() copies. A row the member team already staged
    // is not projected again; without observables there is no row.
    void stage_selected_logical(size_t member_id);
    double prior_nll(size_t member_id) const;
    // The unchecked sum prior_nll() checks; the team stage stores it per
    // member and the master applies prior_nll()'s check to the candidates.
    double prior_nll_sum(size_t member_id) const noexcept;
    // The same score under score_arithmetic == Integer: base plus the hard
    // support's deltas, exact in int64 and therefore order-free. No overflow
    // check follows it: the scale was chosen at construction so every
    // partial fits, which is what makes the sum reorderable at all.
    long long prior_nll_sum_fixed(size_t member_id) const noexcept;
    void compute_failed_aggregate();
    bool is_zero_syndrome(detail::SyndromeView syndrome) const noexcept;
    // Returns whether the row has at least one set check: the same walk,
    // both answers; see syndrome_detail::validate.
    syndrome_detail::PreparedRow prepare_syndrome(detail::SyndromeView syndrome);
    int resolve_thread_count(int requested) const;
    // The batch-one member team's width. A request resolves as
    // resolve_thread_count() answers it: an explicit one exactly, above
    // OMP_NUM_THREADS too (the cross-shot SIMD teams narrow it to the OpenMP
    // runtime's limit instead; see pool_rule.hpp), an unspecified one through
    // the OpenMP runtime, and is then bounded by the machine's worker budget
    // for this call, SMT included. Callers clamp the answer to the member count, so the
    // default team is
    //   min(omp_get_max_threads(), budget, member_count)
    // and an explicit one min(num_threads, budget, M):
    // a process that narrowed OMP_NUM_THREADS keeps its width
    // (the budget is a cap, never a floor), and the budget stops a member set
    // wider than the machine from asking for a thread per member. A member set
    // wider than the resolved team is run round-major at that width: every
    // worker owns several members per round and the team advances together.
    // The resolved width is published on `effective_workers`, so
    // a test can assert this rule.
    int resolve_member_team_threads(int requested) const;
    // The layer-split member team's gate (serial_ensemble_route_policy.tpp):
    // the sub-thread width `width` >= 2 at which each member's rounds run when
    // the split adopts, 1 when every member keeps one thread. `decline` names
    // the clause that refused an explicit `num_threads` >= 2M, and is empty
    // when the split was not offered.
    struct MemberSplitWidth {
        int width = 1;
        const char* decline = "";
    };
    MemberSplitWidth member_split_width(int num_threads);
    // Both size their pool under the pool rule and return the count they
    // activated, which is at most the frozen cap. Callers must use the
    // returned value as their worker count: the pool is what the parallel
    // region indexes.
    int prepare_tls(int thread_count);
    int prepare_simd_finalisers(int thread_count);
    // Already-classified algebraic-zero batches need finalisation only. The
    // caller supplies its existing per-shot route width for provenance; no
    // decoding team is activated and the owner's last-shot state is untouched.
    bool finalise_zero_batch(
        detail::SyndromeRowsView syndromes, detail::MutableRowsView out,
        std::vector<int>* out_iters, std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members, int thread_count,
        bool logical_output);
    // The activation prefix, as the range every per-worker loop iterates.
    // Both pools are grow-only (decoders/core/detail/pool_rule.hpp), so a
    // smaller call keeps the larger pool, and must not touch it: a retained
    // clone beyond this prefix contributes no counter, publishes no service
    // second and answers no shot.
    std::span<std::unique_ptr<SerialScheduleEnsemble>> active_workers()
        noexcept {
        return tls_pool_.active_slots();
    }
    std::span<const std::unique_ptr<SerialScheduleEnsemble>> active_workers()
        const noexcept {
        return tls_pool_.active_slots();
    }
    std::span<std::unique_ptr<SerialScheduleEnsemble>> active_finalisers()
        noexcept {
        return finaliser_pool_.active_slots();
    }
    std::span<const std::unique_ptr<SerialScheduleEnsemble>>
    active_finalisers() const noexcept {
        return finaliser_pool_.active_slots();
    }
    // The call-shaped async-cohort gate, in one place because the cross-shot
    // decode and the forced call under the lane floor both ask it;
    // `shot_count` is the widest compacted span the call can produce, and
    // `vector_width` the width the caller resolved for this call, so the
    // cohort's extra-state model prices the tile
    // the driver will really execute.
    struct AsyncCohortGate {
        bool adopt = false;
        const char* decline_reason = "";
    };
    // `call_active_shots` is the active count of the call being priced, which
    // the team rule's work half reads. `resolved` says `thread_count` already
    // went through ensemble_simd::horizontal_resolve_available_threads(), so a
    // caller asking many shapes at one width reads the core budget once.
    AsyncCohortGate async_cohort_gate(int thread_count,
                                      size_t shot_count,
                                      size_t vector_width,
                                      size_t call_active_shots,
                                      bool resolved = false) const noexcept;

    // The executor half of the route read-back owed by a call that did not
    // execute the cross-shot backend; three surfaces owe the identical
    // statement. It never names an executor: with statistics on it records
    // why the cohort did not run, unless the call already carries its own
    // reason (an Auto decline, the Force active-lane floor). On the int16
    // scalar oracle it records that cause instead, with the store's
    // fixed-point configuration counters.
    void publish_non_cross_shot_executor(int thread_count,
                                         size_t shot_count,
                                         std::string& fallback_reason);

    // "Did the caller ask for an opt-in policy the SIMD kernels do not
    // implement?": one predicate, three callers (horizontal_auto_decision(),
    // node_lane_decision() before their eligibility screens so the reason
    // names the real cause; horizontal_simd_eligible() as the backstop).
    bool opt_in_scheduling_policy_requested() const noexcept {
        return options_.convergence_check !=
               SerialEnsembleConvergenceCheck::RoundBoundary;
    }

#include "serial_schedule_ensemble_routes.inc"
    // The private flat batch entry point (decoders/core/detail/flat_rows.hpp):
    // what a caller that already holds a contiguous block (the binding's NumPy
    // array, a packed batch after expansion) calls, so the block is borrowed
    // and nothing is packed on the way in or out; reached only through
    // detail::FlatBatchAccess. `out` must already address `syndromes.shots`
    // rows of the route's width; every byte is written, and a batch that
    // raises part way publishes zeros for the shots it never reached.
    void batch_decode_flat(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        const PackedSyndromeRows* packed_syndromes = nullptr);
    // The engine both entry points share, after validation, after the record
    // has been selected and cleared, and after `out` has been sized. Neither
    // input nor output is ever a nested container below this line.
    void run_batch_flat(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        const PackedSyndromeRows* packed_syndromes);
    void batch_decode_horizontal_simd(
        detail::SyndromeRowsView syndromes,
        detail::MutableRowsView out,
        std::vector<int>* out_iters,
        std::vector<uint8_t>* out_converged,
        std::vector<int>* out_selected_members,
        int num_threads,
        bool logical_output,
        ensemble_detail::PhysicalOutputMaterialisation output_policy =
            ensemble_detail::PhysicalOutputMaterialisation::All,
        size_t span_target_tiles =
            ensemble_simd::kHorizontalSpanTargetTiles,
        ensemble_simd::HorizontalChunkFloorPolicy floor_policy =
            ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast,
        const PackedSyndromeRows* packed_syndromes = nullptr,
        bool publish_failed_logical_output = true,
        // Once the staged failure pair reaches the call's flush bound F, a
        // repair pipeline's `repair_staged(context)` repairs it and it is
        // cleared, so a call never holds every failed row; the bare
        // ensemble, which never reads it, passes none.
        void (*repair_staged)(void*) = nullptr,
        void* repair_context = nullptr);
    void reset_last_state(bool clear_output);
    static SerialScheduleFingerprint fingerprint(
        const SerialEnsembleMember& member);
    static uint64_t bounded_random(uint64_t range, std::mt19937_64& rng);
    static void fisher_yates(std::vector<int>& order, std::mt19937_64& rng);
    // Trace identity: a fold of the FNV-1a form, with an initial value of its
    // own, over the canonical wave (level-set) index of every unit, which is invariant under commutation and therefore names the
    // Mazurkiewicz trace of the order. O(edge_count), no conflict graph.
    //
    // `plan` is the shared layer plan for this member's axis when the caller
    // holds one, and null otherwise. It is consumed read-only and changes no
    // byte of the answer: its incidence view is the same CSR (horizontal) or
    // the same in-CSR-order transpose (vertical) this function would otherwise
    // reach for, and the level pass it feeds is the identical shared call.
    // What it removes is the per-member transpose rebuild on the const path:
    // M transposes for one member set become one.
    static uint64_t schedule_trace_fingerprint(
        const PCM& pcm,
        const SerialEnsembleMember& member,
        std::vector<int>& unit_wave_scratch,
        std::vector<int>& opposite_wave_scratch,
        const axis_layering::AxisLayerPlan* plan = nullptr);

#include "serial_schedule_ensemble_state.inc"

    friend struct detail::FlatBatchAccess;
};

namespace ensemble_detail {

// The stage-one batch seam: the batch drivers' failure stage, read by the
// route readback and by the native history suite.
//
// `with_failure_stage` runs `body` (a flat batch of two
// or more shots on a ShotParallel ensemble) with `stage` as the batch's
// repair callback: on the cross-shot and int8 member-major drivers the
// ensemble stages each failed shot's aggregate row ([failure][bit], shots
// relative to the block) and calls `stage(context)` whenever that pair reaches
// the driver's flush bound, and once more after `body` for what remains (the
// pair is read through `failure_shots` / `failure_rows`). On any other route
// the batch decodes nothing, and the call returns false. The pair is
// released on exit.
struct StageOneBatchAccess {
    template <typename T, typename Body>
    static bool with_failure_stage(SerialScheduleEnsemble<T>& ensemble,
                                   void (*stage)(void*), void* context,
                                   Body&& body) {
        ensemble.failure_stage_ = stage;
        ensemble.failure_stage_context_ = context;
        ensemble.failure_stage_declined_ = false;
        const detail::ScopeExit reset([&ensemble]() noexcept {
            ensemble.failure_stage_ = nullptr;
            ensemble.failure_stage_context_ = nullptr;
            ensemble.release_failure_staging();
        });
        std::forward<Body>(body)();
        if (ensemble.failure_stage_declined_) {
            return false;
        }
        stage(context);
        return true;
    }
    // Whether a batch of `shots` active shots at `threads` takes a driver the
    // failure stage serves, as run_batch_flat() chooses it, read without
    // decoding (a route readback's question).
    template <typename T>
    static bool failure_stage_takes(const SerialScheduleEnsemble<T>& ensemble,
                                    size_t shots, int threads) {
        if (shots < 2 ||
            ensemble.options_.simd_mode == SerialEnsembleSimdMode::Off) {
            return false;
        }
        if (ensemble.int8_messages() &&
            ensemble.int8_cross_shot_kernel_ != runtime::SimdKernel::Scalar &&
            shots >= ensemble.integer_per_shot_crossover(
                         ensemble.resolve_thread_count(threads))) {
            return true;
        }
        if (ensemble.vertical_int16_route() &&
            !ensemble.vertical_int16_cross_shot_route(shots)) {
            return false;
        }
        syndrome_detail::ZeroSyndromeClassification active;
        active.reset(shots);
        for (size_t shot = 0; shot < shots; ++shot) {
            active.mark_nonzero(shot);
        }
        if (ensemble.options_.simd_mode == SerialEnsembleSimdMode::Force) {
            return !ensemble.horizontal_force_below_active_lane_floor(
                active, ensemble.resolve_thread_count(threads));
        }
        const size_t checks = static_cast<size_t>(ensemble.pcm_->check_count);
        return ensemble
            .horizontal_auto_decision(
                detail::SyndromeRowsView{nullptr, checks, shots, checks},
                threads, active)
            .adopt;
    }
    template <typename T>
    static std::span<const size_t> failure_shots(
        const SerialScheduleEnsemble<T>& ensemble) noexcept {
        return ensemble.simd_failure_shots_;
    }
    template <typename T>
    static std::span<const T> failure_rows(
        const SerialScheduleEnsemble<T>& ensemble) noexcept {
        return ensemble.batch_aggregate_llrs_;
    }
};

}  // namespace ensemble_detail

}  // namespace ldpc

// The template implementation, in definition order; see the unit list at the
// top of serial_schedule_ensemble.tpp.
#include "serial_schedule_ensemble.tpp"
#include "serial_ensemble_members.tpp"
#include "serial_ensemble_selection.tpp"
#include "serial_ensemble_single_shot.tpp"
#include "serial_ensemble_int8.tpp"
#include "serial_ensemble_int16.tpp"
#include "serial_ensemble_logical.tpp"
#include "serial_ensemble_route_policy.tpp"
#include "serial_ensemble_float_executors.tpp"
#include "serial_ensemble_batch.tpp"
#include "serial_ensemble_integer_lane.tpp"

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_SCHEDULE_ENSEMBLE_HPP
