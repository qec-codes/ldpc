// serial_ensemble_options.hpp
//
// The options of the serial-schedule ensemble: SerialEnsembleOptions<T>, its
// enums, and the tables of the candidate score that both backends use. A member
// is an axis (horizontal checks or vertical bits) and one exact update order.
//
// - BP inside an ensemble is min-sum and tests convergence after full
//   iterations unless convergence_check says otherwise.
// - correction_limit is the number of converged members a shot waits for.
// - The choice of an instruction set must never change an output.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_OPTIONS_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_OPTIONS_HPP

#include "../bp/shared/bp_fixed_point.hpp"
#include "serial_ensemble_failure_aggregation.hpp"
#include "../bp/shared/bp_options.hpp"
#include "../core/llr_history.hpp"
#include "../../core/error.hpp"
#include "../../core/platform.hpp"
#include "../../utils/colouring_options.hpp"
#include "../../runtime/backend_registry.hpp"
#include "serial_ensemble_secs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include <algorithm>  // std::max in serial_ensemble_softplus_costs

namespace ldpc {

// A member's update axis. `HorizontalChecks` walks the member's own check
// permutation, one complete row update per unit; `VerticalBits` walks its bit
// permutation, one complete column update per unit, through the maintained
// fused-parking iteration. Both axes have a scalar oracle and cross-shot vector
// objects; `SerialEnsembleSimdMode` below names the lanes and widths.
enum class SerialEnsembleAxis {
    HorizontalChecks,
    VerticalBits,
};

struct SerialEnsembleMember {
    SerialEnsembleAxis axis = SerialEnsembleAxis::HorizontalChecks;
    std::vector<int> order;

    bool operator==(const SerialEnsembleMember&) const = default;
};

struct SerialScheduleFingerprint {
    uint64_t low = 0;
    uint64_t high = 0;

    bool operator==(const SerialScheduleFingerprint&) const = default;
};

// Which generator drew the member set, when the caller did not draw it itself.
// The two families are the two static generators on `SerialScheduleEnsemble`,
// and this names which one a constructor is to
// call, so a caller states the family beside
// every other option.
//
//   Random: `generate_members`: independent permutations of the axis, the
//              default.
//   Layered: `generate_layered_members`: every member is a permutation of
//              one conflict-graph colouring's classes, so the members share
//              their layers and differ only in layer order. Opt-in (the
//              Python central classes infer it under 'latency'). Mixed axes
//              colour each axis present; a given `layers` partition belongs
//              to one axis and is refused with mixed axes.
//
// An explicit member list names neither: the caller drew the set and the
// constructor refuses a family beside it, exactly as it refuses a member
// count, an axes list and a seed. See `member_family` in
// SerialEnsembleOptions for what such an object reports.
enum class SerialEnsembleMemberFamily {
    Random,
    Layered,
};

// Cross-shot SIMD, one shot per lane; never changes a decoded bit. Float32
// horizontal and vertical objects ship at AVX2 W8 and AVX-512 W16; float64
// objects on both axes at W4/W8. A mixed-axis set at either float precision
// runs both axes through one span stream with one per-shot cutoff. Width is
// call-shaped; AVX2 remains the process default where present, while an
// AVX-512-only build uses its sole reachable object. `Auto` prices vertical members with their
// own terms.
enum class SerialEnsembleSimdMode {
    Off,
    Force,
    Auto,
};

// How a batch call spreads its work over workers. `AsyncMemberCohort` is an
// execution partition of the cross-shot route (workers own members over shot
// blocks) whose contract is stated on its enumerator.
enum class SerialEnsembleExecutionPolicy {
    // Shots to workers. The default of these C++ options.
    ShotParallel,
    // One shot's members to a persistent team. The Float member team (the
    // maintained member decoders, layer split included) has no team barrier:
    // a member publishes the round it proved in, and one about to run round i
    // stops once K members have proved in rounds <= i. Under the complete-round
    // rule a member starts round i only once every member still running has
    // finished round i - 1 (the slowest member is the critical path, so a
    // round run ahead could only add a tail), and payload, candidates, every
    // `last_*` field and the work counters are the round-major team's; at
    // K = M no member can be stopped, so none is paced or tested against a
    // cutoff. Under `member_cutoff='arrival'` on two or more threads a
    // member runs ahead of the round rule, and `total_member_rounds` and
    // `post_cutoff_member_rounds` count the rounds that ran
    // (timing-dependent, as under `AsyncMemberCohort`).
    // Every team (floating, node-lane, int8 and int16) is paced on one
    // lock-free member pace (`MemberPace`,
    // decoders/core/detail/spin_wait.hpp) with no round barrier, so a
    // stopped member never holds the others.
    // A batch call of more than one shot delegates to ShotParallel,
    // byte-identically, as the cohort's multi-shot calls do, and reads back
    // `ShotParallel`; one shot runs the team, and so does each shot of a call
    // within the in-turn bound, in turn; `member_team_in_turn`
    // (serial_ensemble_route_policy.tpp) states the bound.
    // `simd_mode = Force` is accepted
    // here: one shot cannot fill the forced lane floor at a float precision,
    // so the team runs the scalar members and says so on
    // `auto_fallback_reason` exactly as a one-row `ShotParallel` call does,
    // and at `message_precision = Int16` the team runs the int16 executors
    // (the node-lane twin where the gate admits, the integer member kernel
    // otherwise) so the configured message store is what decodes. The team is
    // one worker per
    // member, bounded by the caller's `num_threads` when it names one and
    // otherwise by the machine's worker budget (SMT included), so a member set
    // wider than the machine shares the cores.
    // When `node_lane_mode` admits a usable object at this precision and
    // geometry, each member thread runs its member through that node-lane
    // kernel: the same pace and the same K-th convergence in ascending
    // member id, so
    // payload, candidates and every `last_*` field are the scalar team's byte
    // for byte; `selected_backend` names the object that ran, and with
    // `collect_statistics` `effective_workers` publishes the width the team ran
    // at: the calling thread's persistent team's job width where the float
    // member team takes it (detail::calling_thread_team), and otherwise the
    // width the runtime granted the region (`min(T, M)` wherever it grants what it is asked, and
    // the narrower staffed width where `OMP_DYNAMIC` or `OMP_THREAD_LIMIT`
    // shrinks it), the shot
    // counts in `adopted_shots` and the tile counters fill in. A decline keeps
    // the member team and changes only the per-member kernel (the maintained
    // Float member decoders (which may independently adopt their horizontal
    // edge or vertical wave SIMD), or the integer member kernel at `Int16`)
    // and names itself on
    // `node_lane_decline_reason`;
    // `node_lane_mode = Off` is the node-lane lever (the members' edge object
    // stays). An explicit `num_threads` of at least two threads a member
    // splits each layered horizontal member's commuting waves over
    // `T' <= num_threads / M` threads (the layer split),
    // preferred to the node lane, with the same bytes;
    // `effective_workers` then reads `M x T'`. `selected_execution_policy`
    // reads `PathParallelLatency`; the rule covering every enumerator is
    // stated once, on the counter itself in `serial_ensemble_counters.hpp`.
    PathParallelLatency,
    // The asynchronous member cohort: the central classes' default wherever
    // it constructs, opt-in on these C++ options. See serial_ensemble_counters.hpp for the work counters.
    //
    // Partition: a stream is one worker running a contiguous member and tile
    // range of the call's compacted nonzero shots through the same cross-shot
    // span stream the member-major route runs; with `T` workers and `M`
    // members the `M x tiles` (member, tile) units, member-major, are cut
    // into `streams = min(T, M x tiles)` equal contiguous ranges, one per
    // worker (at `T = k x M` one member over one of k tile blocks each,
    // otherwise a range may hold complete members between partial end members),
    // so no worker idles. Every member of a shot
    // publishes into one shot-indexed cutoff table without a barrier. The span stream's rules apply unchanged: a state is published
    // only at a complete round; a convergence at round r enters the shot's
    // K-smallest list whose K-th entry is the provisional cutoff (unknown
    // until K convergences are in, only decreases afterwards; at `K = 1` that
    // list is one slot and the publication is a monotone atomic-min CAS on the
    // cutoff word itself, with no lock); a non-converged member retires after
    // completing a round at or beyond an acquired cutoff or at
    // max_iterations, a same-round convergence being admitted first; fewer
    // than K convergences means no cutoff and every member runs to budget.
    // At `K = M` the K-th convergence is the shot's last, so the list is not
    // kept and no stream reads the word.
    //
    // Payload neutrality: the cutoff is the K-th smallest convergence round of
    // the member set, candidates are the proven members that reached it, and
    // finalisation runs after the join in ascending ID with the usual
    // arithmetic, so correction, candidate set, selection, logical result and
    // all-failed aggregate are the scalar oracle's.
    //
    // Work-counter carve-out: a member can be stopped only by a bound it has
    // already acquired, so a non-candidate's raw `iterations` moves in both
    // directions against the member-major route. Under this executor,
    // `active_lane_iterations`, `tile_iterations`,
    // `post_cutoff_member_rounds`, `total_member_rounds` and, on the integer
    // stores, `saturated_member_posteriors` are opt-in telemetry, not
    // partition-, thread- or repeat-stable; no report or gate may anchor an
    // arm on them. (`tile_iterations`, and `dense_tiles` where it is
    // partition-dependent, also vary between identical calls at T > 1 under
    // ShotParallel.) The one work statement that holds: every member converged
    // or completed at least the final cutoff of its shot.
    //
    // Availability: float/int16 spans require the cross-shot backend with
    // `M > 1`, `T > 1`, outside an OpenMP region, and under the residency
    // rule; at `T < M` a stream owns a contiguous block of members. (a)
    // per-stream state is admitted by the member-major route's own gates (one stream
    // holds what one member-major worker holds and the cohort launches at
    // most one stream per worker); (b)
    // `serial_ensemble_async_cohort_byte_ceiling()` (`min(32 MiB, reported
    // L3)`) is applied to the extra state only
    // (`serial_ensemble_async_cohort_extra_bytes()`). Pools are exact-fit and
    // idle workers are released. Int8 member tasks require only `M > 1`
    // and `T > 1`; they have no extra-state residency gate.
    //
    // Delegation: at batch one (one shot, `decode()` or a one-row batch,
    // outside any OpenMP region) to the PathParallelLatency member team
    // whatever `simd_mode` says (a single shot has no shot axis for a
    // cross-shot lane, so `Force` runs the team's scalar members); the team's
    // width is the member team's rule (a one-row batch passes the caller's
    // `num_threads`, an unspecified request takes `min(M, the machine's
    // worker budget)`), and `selected_execution_policy` reads
    // `PathParallelLatency`. At one worker (`T <= 1`), with a single member,
    // or inside an OpenMP region, to ShotParallel,
    // byte-identically. This is the one request with a runtime gate:
    // `selected_execution_policy` names the executor that ran (the cohort,
    // the ShotParallel route it declined to, or the member team it delegated a
    // shot or an in-turn batch to), which makes an adoption distinguishable from a silent decline.
    // The rule covering every enumerator is stated once, on the counter itself in
    // `serial_ensemble_counters.hpp`. A decline names its gate on
    // `auto_fallback_reason`, except
    // the multi-shot call resolving to one worker or none, which must be the
    // ShotParallel call literally (a named reason there would make a configured Async
    // distinguishable from the same call without it, at every `simd_mode`).
    AsyncMemberCohort,
};

// Whether a single-shot decode may use the batch-one node-as-lane
// backend, where a lane is a check row of one commuting wave of a member's
// permutation rather than a shot. Output-neutral in both
// positions (the backend is byte-identical to the scalar oracle of its own
// message precision), so `Off` only changes latency and the reported
// backend. `Off` disables the node lane and nothing else: at float32 and
// float64 the members still run the maintained horizontal edge object
// wherever their own decoder adopts it, as they do at every batch shape. The scalar oracle levers
// are `backend='scalar'` and the member decoder's
// set_serial_horizontal_edge_simd_enabled(false). On an f32 ensemble at Float,
// `Auto` means the four-clause adoption
// policy decides (a usable node-lane object, exactly one shot, mean commuting
// wave >= 2x vector width, post-degree-sort lane padding <= 1.3):
// random-permutation families decline on the wave clause, while
// layered shapes adopt. Int16's precision-keyed parameters are stated below.
//
// On an f32 ensemble both message precisions have an object. The layout is a
// function of the graph, member orders and width alone, so both objects tile
// identically and run through the same integer-arithmetic policy function. The
// parameters are precision-keyed because the alternative kernel being priced
// is different:
// float32 uses the four clauses above; Int16 waives the mean-wave clause and
// uses a 37/20 padding ceiling. Capability is precision-keyed too:
// the float32 kernel wants AVX512F + AVX512DQ, while the Int16 kernels want
// saturating word arithmetic: AVX512BW + AVX512VL (preferred) or AVX2 on x86,
// NEON on AArch64, so a build or CPU can carry one and not the other. The decline reasons name whichever object
// is missing. An f64 ensemble has a width-8 node-lane object at Float and
// none at Int16, declining by name. The chosen gate is unchanged under
// `PathParallelLatency`, where an admitted decoder runs its node-lane members
// on the member team (the member pace, core/detail/spin_wait.hpp);
// `effective_workers` (with `collect_statistics`) separates the two routes:
// the team's width composed, nothing single.
enum class SerialEnsembleNodeLaneMode {
    Auto,
    Off,
};

// The vertical twin of the lever above: whether a `VerticalBits` member may
// run the vertical wave kernel (bp/cpu/simd/vertical_wave.hpp) instead of
// the scalar RowCache iteration. The width follows the message type (sixteen
// columns per register at f32, eight at f64) and the two routes produce the
// same bytes either way, because the columns of one commuting wave share no
// check row and their commits commute exactly. `Off` is therefore a performance
// and bisection lever, and it is what the parity suites drive their scalar
// oracles through. The int16 and int8 stores have wave kernels of their
// own under the same lever. `Auto` declines wherever the kernel's own gate
// declines: no vector object for this build, CPU or cap, the product-sum
// update, a mid-iteration checkpoint policy, a row too wide for the packed
// summary, a mean commuting wave under twice that object's vector width, or
// padding over the ceiling. The width appears in the clause, which is why a
// shape the sixteen-lane object refuses may still be admitted at eight.
enum class SerialEnsembleVerticalWaveMode {
    Auto,
    Off,
};

// Opt-in semantics variant: where inside a member's serial iteration the decoder
// may notice its hard decision already satisfies the syndrome. Not
// output-neutral: it changes which state a converged member publishes and so
// which correction selection can pick. Set it per decoder so both policies
// can run in the same process.
// The values are fixed: the CUDA member loop carries them.
enum class SerialEnsembleConvergenceCheck {
    // The default: the hard decision is published and tested once per
    // complete round. Byte-inert: nothing here is allocated, entered or
    // branched on inside a hot loop.
    RoundBoundary = 0,
    // Test after every dependency wave of a member's order (the stable level
    // sets of utils/axis_layering.hpp, so a layered member's wave is one of its
    // layers and a free permutation's are its many small level sets), with
    // the order run wave by wave and the check parities patched as
    // posterior signs move. Waves commute, so a complete
    // round publishes the serial order's bytes. A member satisfying the
    // syndrome at a wave boundary of round r stops there and publishes that
    // posterior; its convergence is still counted as round r, so the K-of-M
    // cutoff and the published iterations stay whole rounds.
    // CPU: floating members of either axis, on the member kernels (horizontal
    // rows on the edge object, vertical columns on the scalar RowCache iteration),
    // with an incremental tracker (cached per-row parity patched by bits whose
    // strict sign moved); Force and the integer stores refuse it,
    // and the node-lane route, Auto's cross-shot route and the member layer
    // split decline it. CUDA: floating horizontal members; with two or
    // more, the results have the accuracy of the CPU's and may differ from them.
    EveryLayer = 2,
};

// Which per-chunk byte budget the horizontal cross-shot chunk sizing prices
// against; arithmetic in `ensemble_simd::horizontal_chunk_capacity()`. A partition
// selector: it moves chunk boundaries and the partition-dependent counters
// (`dense_tiles`, `tile_iterations`, `executed_chunks`) and nothing else, so
// the two values are a byte-identity pairing axis. The 256 MiB
// `kForcedChunkByteCeiling` contract is untouched and still bounds both.
// An options field.
enum class SerialEnsembleChunkByteBudget {
    // The 64 MiB budget (`kMaximumForcedChunkBytes`), for a caller that
    // names it: a smaller transient chunk at the cost of the throughput
    // the wider budget buys.
    Default,
    // The default budget: the chunk is sized from available memory.
    // `kThroughputChunkBytes` (192 MiB) prices c0, the chunk a batch of at
    // most c0 shots runs as; such a batch reads the process's memory share A
    // only when its chunk would grow the retained block, and the reading
    // only shrinks the chunk, to what its cap holds. A larger batch reads A
    // once and runs chunks of up to min(A - F, G) bytes (F = min(256 MiB,
    // A / 4), G = 8 GiB), never fewer than one tile per worker or c0 if
    // smaller where the cap holds that floor, or c0 when the share is unknown
    // (`ensemble_simd::resolve_call_chunk()`). Payloads do not depend on it.
    Throughput,
};

namespace ensemble_detail {
// The L2 fallback's fixed scale: a power of two, so P/scale is exact. Any
// finite double over it squares below 2^848, so even INT_MAX of them sum
// finitely; a row whose plain squares overflowed holds a magnitude of at
// least 2^496, so its scaled squares stay normal.
inline constexpr double kL2OverflowScale = 0x1p600;
// The L2 underflow scale: a row whose squares sum below the normal range holds
// magnitudes under 2^-511, so P / kL2UnderflowScale squares stay finite, and
// the norm kL2UnderflowScale * sqrt(that sum) is at least the row's largest
// magnitude, a positive double.
inline constexpr double kL2UnderflowScale = 0x1p-600;
// A negative L2 denominator is a scaled root, and its magnitude names the
// scale: a row whose squares overflowed has a norm above 2^512, so its root
// over P / kL2OverflowScale is above 2^-88; a row whose norm is subnormal
// (below 2^-1022) has a root over P / kL2UnderflowScale below 2^-422. A
// magnitude below this split is the underflow scale's.
inline constexpr double kL2ScaledRootSplit = 0x1p-255;
// The reciprocal of the scale of a negative L2 denominator `d`, a power of two:
// its terms are P * factor / -d, P * factor being P / scale exactly.
LDPC_HOST_DEVICE constexpr double l2_scaled_root_factor(double d) noexcept {
    return -d < kL2ScaledRootSplit ? 1.0 / kL2UnderflowScale : 1.0 / kL2OverflowScale;
}
// Whether a failed shot builds the SECS row (its members' round-s terms are
// taken): a resolved Combined or Both, above two members.
inline constexpr bool secs_row(std::size_t members, SerialEnsembleFailureAggregate value) noexcept {
    return value != SerialEnsembleFailureAggregate::FirstTwo && members > 2;
}
// The versioned name of the hand-off a resolved value runs (at M <= 2 every
// value is the first-two row).
inline constexpr const char* failure_aggregation_policy(
    std::size_t members, SerialEnsembleFailureAggregate value) noexcept {
    return members <= 2 ? kFailureAggregationPolicy
           : value == SerialEnsembleFailureAggregate::Combined ? "combined_secs"
           : value == SerialEnsembleFailureAggregate::Both     ? "best_of_four"
                                                               : kFailureAggregationPolicy;
}
}  // namespace ensemble_detail

// The arithmetic the per-candidate prior-NLL score is summed in. The score
// itself, sum over bits of softplus(+/-L_b) picked by the candidate's hard
// decision, and the lowest-member-ID tie-break are the same under both.
//
// `Double` is one sequential double accumulation in bit order,
// whose last ulp decides an exact tie. Floating-point addition is not
// associative, so that sum must be evaluated in bit order everywhere.
//
// `Integer` sums the same per-bit costs as int64 at a fixed binary scale S.
// Integer addition is associative and commutative, so the sum is the same
// value in any order, and
//     sum_b q[hard_b][b] = base + sum over {b : hard_b = 1} delta[b]
// holds bit for bit (the work is the candidate's hard
// weight, and the reduction is order-free). It is also
// the more accurate rule: the double sum's comparison error is its rounding
// accumulated over all n terms, where the integer rule's is half a grain per
// set bit because `base` cancels in the comparison.
enum class SerialEnsembleScoreArithmetic {
    Double,
    Integer,
};

// The `Integer` rule's tables, built once from the same double softplus costs
// the `Double` rule sums, so both backends hold identical integers.
struct SerialEnsembleScoreFixedPoint {
    int scale = 0;                   // S; the stored integer is cost * 2^S
    long long base = 0;              // sum_b q0[b], the candidate-independent term
    std::vector<long long> delta;    // q1[b] - q0[b]
};

// The per-bit prior costs both score rules sum: softplus(+L) for a hard one
// and softplus(-L) for a hard zero, evaluated as `max(x, 0) + log1p(exp(-|x|))`
// in double. This is the one definition: the bare ensemble's tables
// (build_softplus_tables) and the per-lane scale rule below both call it, so
// a lane's scale is derived from exactly the doubles the tables would hold.
// Signed zero is carried faithfully (max(-0.0, 0.0) is -0.0).
struct SerialEnsembleSoftplusCosts {
    double hard0 = 0.0;    // softplus(-L): the cost of deciding zero
    double hard1 = 0.0;    // softplus(+L): the cost of deciding one
};

inline SerialEnsembleSoftplusCosts serial_ensemble_softplus_costs(double llr) {
    SerialEnsembleSoftplusCosts costs;
    costs.hard1 = std::max(llr, 0.0) + std::log1p(std::exp(-std::abs(llr)));
    const double negated = -llr;
    costs.hard0 =
        std::max(negated, 0.0) + std::log1p(std::exp(-std::abs(negated)));
    return costs;
}

// The nominal scale: 2^-46 is about a double ulp at the score magnitudes the
// packaged circuits reach, so the integer grain is no coarser than the
// `Double` rule's. It is a cap: see below.
inline constexpr int kSerialEnsembleScoreScale = 46;

// Build the tables at the largest scale, at or below the cap and possibly
// negative, that keeps every partial sum inside int64.
//
// The bound. Every partial the reduction can form is a subset sum
// of `q1` minus a subset sum of `q0`, and both lie in [0, n * max
// q], so `n * max q < 2^62` bounds every intermediate and the
// result with a bit to spare. At the cap that is `n * max|cost| <
// 2^16`, which a large model exceeds, so the scale is chosen per
// problem, which costs nothing: the identity above is exact at
// every scale, and both backends derive the same S from the same
// doubles. The scale is not floored at zero: a coarser grain that
// tracks an extreme channel's magnitude keeps the same relative
// resolution, so no finite cost is refused, only a non-finite one,
// which the builder rejects before it asks for the scale.
//
// The scale depends on the costs only through `worst`, their largest
// magnitude, so the loop is its own function: the per-lane rule below asks it
// the same question without building a table.
inline int serial_ensemble_score_scale_for_worst(double worst, int bits) {
    // n * q <= 2^62 - 1 as an exact integer test, so the product is never
    // formed and never overflows.
    constexpr long long kCeiling = (1LL << 62) - 1;
    const long long limit = bits > 0 ? kCeiling / bits : kCeiling;
    int scale = kSerialEnsembleScoreScale;
    // The double guard comes first so the exact test is only ever asked about
    // a magnitude int64 can hold: llround of an out-of-range value is not a
    // number the comparison could use (it yields a negative sentinel, which
    // would read as "fits" and hand back a garbage table).
    //
    // The scale may go below zero. The identity is exact at every scale, so a
    // channel whose costs are enormous is not refused; its grain simply tracks
    // its magnitude and the relative resolution stays the same. The floor is a
    // termination guard only: ldexp drives any finite cost below the bound
    // long before it is reached.
    constexpr int kScaleFloor = -1100;
    const double representable = std::ldexp(1.0, 63);
    while (std::ldexp(worst, scale) >= representable ||
           std::llround(std::ldexp(worst, scale)) > limit) {
        if (scale == kScaleFloor) {
            LDPC_THROW(
                "serial ensemble integer candidate score would overflow: the "
                "bit count times the largest prior cost does not fit int64");
        }
        --scale;
    }
    return scale;
}

inline SerialEnsembleScoreFixedPoint build_serial_ensemble_score_fixed_point(
    const double* cost0, const double* cost1, int bits) {
    double worst = 0.0;
    for (int bit = 0; bit < bits; ++bit) {
        const size_t index = static_cast<size_t>(bit);
        if (!std::isfinite(cost0[index]) || !std::isfinite(cost1[index])) {
            LDPC_THROW(
                "serial ensemble integer candidate score needs finite prior "
                "costs");
        }
        const double zero = std::abs(cost0[index]);
        const double one = std::abs(cost1[index]);
        worst = zero > worst ? zero : worst;
        worst = one > worst ? one : worst;
    }
    SerialEnsembleScoreFixedPoint tables;
    tables.scale = serial_ensemble_score_scale_for_worst(worst, bits);
    tables.delta.resize(static_cast<size_t>(bits));
    for (int bit = 0; bit < bits; ++bit) {
        const size_t index = static_cast<size_t>(bit);
        const long long zero =
            std::llround(std::ldexp(cost0[index], tables.scale));
        const long long one =
            std::llround(std::ldexp(cost1[index], tables.scale));
        tables.delta[index] = one - zero;
        tables.base += zero;
    }
    return tables;
}

// The per-lane scale without the tables. A caller that re-installs priors per
// visit (one lane per path or sector visit) needs the scale the builder above
// would choose over that lane's full cost row, without evaluating the row.
// Both costs of a bit share one log1p(exp(-|L|)) term, so the larger of the
// two is `|L| + log1p(exp(-|L|))` whatever the sign of L; the row's `worst`
// is the maximum of that per-bit value, and the scale is a non-increasing
// function of `worst`.
//
// Per-lane scale from the lane's largest |L| (the prior install pass's
// maximum), m. The row's worst is max over bits of f(|L_b|), where
// f(x) = fl(x + e(x)) and e(x) is the evaluated log1p(exp(-x)) term. f is
// not exactly monotone: where ulp(x) is below the error of e (x under about
// 0.5 in double, under 2^-30 in float) one rounding step of e can outweigh
// the step in x, so a smaller |L| elsewhere in the row can evaluate a few
// ulps above f(m). Two facts make the rule exact, taking e within 2 of its
// own ulps (log1p's error plus exp's error propagated through log1p):
//   (a) For m >= 4, f(m) is the row's worst. On [2, inf) consecutive doubles
//       differ by ulp(x) >= 2^-51 while e falls by under 0.12 ulp(x) plus
//       its error (under 2^-54), so f is non-decreasing there; every x < 2
//       gives x + e(x) < 2 + ln 2 + 2^-50 < 4 <= f(m).
//   (b) For m < 4, every f(x) with x <= m is below f(m) plus
//       ulp(f(m))/2 + 2 * err(e) <= 4.5 ulp(f(m)) (err(e) <= 2 ulp(e) and
//       ulp(e) <= ulp(f)), so if f(m) and f(m) raised by
//       kSerialEnsembleLaneWorstMarginUlps have the same scale, that is the
//       scale of the row's worst. When a scale step falls inside that margin
//       (a worst within a few ulps of an int64 boundary of a bit count of
//       16,300 or more) the rule returns -1 and the caller takes
//       serial_ensemble_row_score_scale over the lane's own values instead.
inline constexpr int kSerialEnsembleLaneWorstMarginUlps = 6;
inline constexpr double kSerialEnsembleLaneMonotoneFloor = 4.0;

inline int serial_ensemble_lane_score_scale(double max_abs_llr, int bits) {
    const SerialEnsembleSoftplusCosts costs =
        serial_ensemble_softplus_costs(max_abs_llr);
    const double worst = std::max(costs.hard0, costs.hard1);
    if (!std::isfinite(worst)) {
        LDPC_THROW(
            "serial ensemble integer candidate score needs finite prior "
            "costs");
    }
    const int scale = serial_ensemble_score_scale_for_worst(worst, bits);
    if (max_abs_llr >= kSerialEnsembleLaneMonotoneFloor) {
        return scale;
    }
    double raised = worst;
    for (int step = 0; step < kSerialEnsembleLaneWorstMarginUlps; ++step) {
        raised = std::nextafter(raised, HUGE_VAL);
    }
    return serial_ensemble_score_scale_for_worst(raised, bits) == scale ? scale
                                                                        : -1;
}

// The builder's scale over one lane's own values, evaluated per bit: the
// exact answer serial_ensemble_lane_score_scale defers to when it returns -1.
// It evaluates the costs of every bit but builds no table.
template <typename Llr>
inline int serial_ensemble_row_score_scale(const Llr* llrs, int bits) {
    double worst = 0.0;
    for (int bit = 0; bit < bits; ++bit) {
        const SerialEnsembleSoftplusCosts costs = serial_ensemble_softplus_costs(
            static_cast<double>(llrs[static_cast<size_t>(bit)]));
        if (!std::isfinite(costs.hard0) || !std::isfinite(costs.hard1)) {
            LDPC_THROW(
                "serial ensemble integer candidate score needs finite prior "
                "costs");
        }
        const double zero = std::abs(costs.hard0);
        const double one = std::abs(costs.hard1);
        worst = zero > worst ? zero : worst;
        worst = one > worst ? one : worst;
    }
    return serial_ensemble_score_scale_for_worst(worst, bits);
}

// The precision the BP messages and per-member posteriors are
// stored and updated in, on every route; the ensemble's own
// scalar type stays `T`. `Float` is the default; `Int16` and
// `Int8` are the opt-in fixed-point message stores.
//
// What int16 changes and what it does not. It changes the numbers BP
// computes: the channel prior is quantised once, the messages and posteriors
// live in a Q<15-f>.f signed 16-bit format with saturating arithmetic, and the
// result is not bit-identical to the float route (quantisation
// is the point). It changes nothing after the member-posterior boundary: each
// member's posterior row is dequantised to `T` (a multiply by a power of two,
// exact and sign-preserving, so the hard decision the kernel converged on is
// the hard decision the tail reads) and the aggregation, the prior-NLL
// arbitration, the candidate selection and the LSD/OSD repair are the
// float tail, unchanged. Nothing is ever accumulated across members in the
// integer domain.
//
// Where it is available. `simd_mode = Force` with one or more members on one
// axis: all-horizontal or all-vertical. A multi-shot call uses that axis's
// cross-shot tile (AVX2 W16, or AVX-512BW W32 where available and, in a
// build with both objects, where its hot lane state passes the axis's cache
// clause: horizontally the float routes' (four reported L2s, or half the L3
// for the call's workers per L3 domain); vertically, those workers' tiles
// within that L3 plus their L2s) from the
// store's measured per-shot crossover on; a thinner call, and batch one, uses
// the route-specific node/wave/member executor per shot; the horizontal
// node-lane object exists on f32 ensembles only, so an f64 horizontal call
// uses the integer member kernel. In an
// AVX-512-only build the sole W32 horizontal object answers that request with
// identical integer arithmetic. The vertical wave is an
// optional batch-one acceleration: its absence selects the scalar Int16
// iteration and does not remove the AVX2 W16 cross-shot capability. Mixed-axis
// cohorts have no integer executor and are refused; AsyncMemberCohort runs
// the integer tile through the shared cross-shot driver. No
// declined integer route is silently answered at float precision, because a
// message precision that depended on call shape would not be a precision at
// all.
//
// INT8: the member store whose in-member
// arithmetic is the direct family's int8 lane (saturating 8-bit
// messages and posteriors, the rank-preserving prior quantiser, sticky
// posterior saturation on by default) run per member on that member's own
// schedule order. What is different from Int16 is only where the kernel
// comes from and where it runs: each member walks a copy of the matrix whose
// rows (horizontal) or columns (vertical) are in its own order, through the
// direct family's int8 round, so an i8 member with
// order pi decodes exactly as BpDecoder(precision='i8') decodes the
// permuted problem. What is the same is the boundary: the posterior is
// dequantised to `T` at the member-posterior boundary and everything after
// it is the float tail. Its cross-shot route is the direct family's int8
// inter-frame engine run member-major on each member's order, on the 256-bit
// engine where the call's workers per L3 domain would crowd the 512-bit
// one's lane state out of the L3 (int8_call_kernel); `simd_mode =
// Force` names that route and is refused only where no vector int8 engine is
// reachable (build, cap or graph). AsyncMemberCohort is taken at both
// integer stores: the Int16 tile through the float tile's driver and shared
// cutoff table, the Int8 member tasks through a live per-shot cutoff of the
// same rule (the ShotParallel bytes either way, and per-member iterations
// that are the executor's carve-out telemetry at every precision).
// SerialEnsembleMessagePrecision itself is in bp/shared/bp_enums.hpp, shared with
// the sector's local states.

// "Use the store's shipped default for the members' schedule", and the
// default of `message_frac_bits`: at Int8 Q6.1 on horizontal (layered /
// serial-checkwise) members and Q5.2 on vertical ones (the direct family's
// per-schedule defaults) and Q4.3
// on horizontal members of a cohort of 16 or more (kLargeCohortMembers, the
// CUDA backend's rule too); Q10.5 at Int16. Each owner resolves it once, before validation
// (resolved_message_frac_bits below), through the one shared rule
// (ensemble_simd::default_fractional_bits); every explicit width is >= 0, so
// the sentinel cannot collide with one.
inline constexpr int kMessageFracBitsFromSchedule =
    ensemble_simd::kFractionalBitsFromContext;

// Who solves the tail.
//
// A repair pipeline's tail is one LSD-0 (or OSD-0) solve per shot BP failed to
// prove. Where a call has one such shot and the cores to spare, that solve can
// be given a team to spend inside itself (across the shot's own clusters),
// which otherwise leaves every core but one idle for the whole stage. That is
// LSD (P): the same decoder making the same decisions, publishing the serial
// solve's bytes, with one round phase shared out.
//
// It is a question of its own: `PathParallelLatency` chooses the
// member-parallel BP stage, and this enumeration chooses whether the tail
// solve gets a team.
//
//   Auto: the default. A joined member team can share distinct
//               aggregate rows and optional per-member rows across two or
//               more solvers (LSD or OSD). Each solve is serial.
//   Serial: LSD (S) everywhere. No route offers a budget, whatever the
//               policy. What a caller states when it owns the cores itself
//               and will not have them taken by a solve.
//   Parallel: an explicit request for the solve's own team on any policy
//               and any route. Where the solver's contract cannot spend it
//               (no OpenMP, a nested region, one available worker, the OSD
//               tail's dense elimination) the request is declined to the
//               byte-identical serial solve and the reason is published on
//               `tail_solver_decline_reason`.
//
// What it never changes: the bytes. The parallel solve is the serial solve
// with one phase shared out, so all three values publish the same correction,
// the same iteration counts and the same selection for the same shot. That is
// why the option needs witnesses at all: an output comparison cannot tell a
// budget that was spent from one that was declined, so the counters and the
// decline reason are what a route test asserts instead.
enum class SerialEnsembleTailSolver {
    Auto,
    Serial,
    Parallel,
};

template <typename T>
struct SerialEnsembleOptions {
    BpOptions<T> bp;
    // The number of members (paths) that must converge (at a complete
    // round) before the shot stops updating: every member converging in
    // that round is admitted and the lowest prior-NLL converged candidate is
    // kept; a converged member never updates again; if fewer than this ever
    // converge, every member runs to max_iterations and the converged ones
    // are the candidates. K in the semantic contract.
    int correction_limit = 1;
    // Force selects the cross-shot SIMD backend and rejects every unavailable
    // or incompatible configuration (never a silent capability fallback); its
    // one occupancy policy is the applicability floor: a chunk whose active
    // lane count is below `ensemble_simd::kForcedActiveLaneFloor` runs the
    // byte-identical scalar backend and is reported in `scalar_fallback_shots`
    // with a stable reason (set the constant to 1 for literal Force). Auto,
    // the default, adopts only after the batch/work/cache policy passes and
    // otherwise runs the Off route. Off is the cross-shot scalar oracle.
    // Backend choice never changes a result.
    SerialEnsembleSimdMode simd_mode = SerialEnsembleSimdMode::Auto;
    // See the enum; `PathParallelLatency` is a batch-one latency device.
    SerialEnsembleExecutionPolicy execution_policy =
        SerialEnsembleExecutionPolicy::ShotParallel;
    // Batch-one node-as-lane backend selection; see the enum. `Off` is the
    // one lever that disables the object, and disables no other kernel.
    SerialEnsembleNodeLaneMode node_lane_mode =
        SerialEnsembleNodeLaneMode::Auto;
    // Vertical wave kernel selection for `VerticalBits` members; see the enum.
    // `Off` is the one lever that disables the object.
    SerialEnsembleVerticalWaveMode vertical_wave_mode =
        SerialEnsembleVerticalWaveMode::Auto;
    // The decoder's own ISA cap (`backend=`). `backend_forced == false` is
    // `auto`: nothing is capped and the route policy in
    // runtime/backend_registry chooses. When it is true the cap is an upper
    // bound on every route this ensemble may enter (cross-shot width,
    // node lane, vertical wave alike) because it is carried into the
    // KernelRequest each of those routes submits. It is a cap, so it can only
    // narrow, and it never changes a decoded bit.
    bool backend_forced = false;
    runtime::CpuSimdBackend backend_cap = runtime::CpuSimdBackend::Avx512;
    // Which rows a failed shot's repair solves; see the enum. Never moves a
    // shot with a candidate. Both, the default, resolves to FirstTwo without
    // a further-row repair.
    SerialEnsembleFailureAggregate failure_aggregate =
        SerialEnsembleFailureAggregate::Both;
    // Not a keyword: set by the BP+LSD/OSD pipelines, which solve a failed
    // shot's further rows; see serial_ensemble_multi_row_repair.
    bool multi_row_repair = false;
    // The rows members 0 and 1 give a failed shot's first-two row
    // (core/llr_history.hpp): their round-minimum planes (RoundMinimum, the
    // default), the signed minimum of each bit's posterior over the member's
    // completed rounds, or their final posteriors (Final). Every store keeps
    // the planes (the integer planes hold codes, dequantised exactly at the
    // hand-off), and so does the one-member integer lane. The option reaches
    // every configuration with a first-two row; under
    // failure_aggregate='combined' at more than two members the constructors
    // resolve it to Final
    // (serial_ensemble_effective_llr_history) and store that value, so
    // options() reports what runs. Every route keeps the planes (the scalar
    // member loop, the member team, the node lane, the cross-shot span stream
    // and the asynchronous cohort, at int16 its executors, at int8 its member
    // loop, team and member tasks) and publishes its store's scalar rows. Under it last_aggregate_llrs() describes a
    // failed shot; on a shot with a candidate it is no contract.
    // The SECS row keeps its round-s terms and every member's published
    // posterior is unchanged.
    LlrHistoryMode llr_history = LlrHistoryMode::RoundMinimum;
    // Set by the repair pipelines under repair_each_member, never by a caller
    // of the bare ensemble: every member keeps a round-minimum plane (not only
    // members 0 and 1) under llr_history = RoundMinimum, a failed shot copies
    // each member's hand-off row (its plane, else its final posterior) into
    // member_repair_row() at finalisation, and the node lane declines (it folds
    // members 0 and 1 only). The aggregate rows still read members 0 and 1's
    // planes alone, so the option-off rows are unchanged.
    bool member_repair_rows = false;
    // The arithmetic the candidate prior-NLL score is summed in; see the enum.
    // Both rules pick the lowest prior cost and break exact ties by member ID.
    SerialEnsembleScoreArithmetic score_arithmetic =
        SerialEnsembleScoreArithmetic::Integer;
    // Detailed per-call work telemetry is diagnostic and off by default.
    // Backend kind/vector width remain available without this flag so callers
    // can prove which route executed without paying hot-loop counter costs.
    bool collect_statistics = false;
    // Construction-time, opt-in trace-diversity gate. The default is
    // report-and-warn. When enabled,
    // construction succeeds only if every member has a distinct canonical
    // schedule trace. The check reuses the report-only fingerprints already
    // built at setup and adds no decode-path work.
    bool require_schedule_diversity = false;
    // Opt-in fixed precision; see the enum. `Float` is the default.
    SerialEnsembleMessagePrecision message_precision =
        SerialEnsembleMessagePrecision::Float;
    // The int16 message format's fraction-bit count: the stored
    // integer is `round(llr * 2^message_frac_bits)`. The default
    // five is Q10.5 (step 1/32, magnitude range +/-1023.97) and the
    // band is [5, 8]. Validated at every precision, so a garbage
    // value is refused even while no format reads it.
    //
    // At Int8 the field is the int8 lane's fraction-bit count instead
    // (band [0, 6] as the direct family bounds it) and the validator
    // applies the band the configured store has. The default is per
    // format and schedule (kMessageFracBitsFromSchedule): the owner
    // resolves it at construction and reads the resolved count back.
    int message_frac_bits = kMessageFracBitsFromSchedule;
    // The int8 store's STICKY posterior saturation: once
    // |posterior| reaches the ceiling it is frozen there.
    //
    // True is the default, as in the direct family's int8 lane. Read
    // only at Int8; a store that has no freeze refuses `false`.
    bool sticky_posterior = true;
    // Horizontal cross-shot chunk-sizing byte budget; see the enum. The
    // scalar oracle has no chunks.
    SerialEnsembleChunkByteBudget chunk_byte_budget =
        SerialEnsembleChunkByteBudget::Throughput;

    // Checkpoint granularity inside a member's serial iteration; see the enum.
    // Scalar-oracle route only: `Force` rejects a non-default value, `Auto`
    // declines to the scalar route, and the batch-one node-lane backend
    // declines, because none of those kernels implements the semantics.
    SerialEnsembleConvergenceCheck convergence_check =
        SerialEnsembleConvergenceCheck::RoundBoundary;

    // The arrival cutoff (`member_cutoff='arrival'` at the binding; CUDA's
    // option of that name, the same rule), opt-in. Off (the default,
    // `'complete_round'`), a shot admits the canonical complete-round
    // candidates: the K-th smallest proven round and every member proven at or
    // before it, the same on every route, partition and run. On, the first
    // `correction_limit` members to prove, in execution order, are the candidates, and the
    // lowest prior cost among them wins as usual. Every executor and configuration accepts it.
    //   * Racing executors run a shot's members at once, so that order is real
    //     time: the batch-one `PathParallelLatency` member teams (floating,
    //     node-lane, int16 and int8) on a team the runtime granted two or more
    //     threads and the `AsyncMemberCohort`
    //     cross-shot streams and int8 member tasks (a stream that
    //     owns a member block proves its members in order, so the race is
    //     between streams). Every other member of the shot stops at its next
    //     round boundary once K have proved, and a member that reaches a
    //     decided shot later runs no round on it. The published correction is
    //     a proven member's, but which member is timing-dependent: two
    //     identical calls may publish different corrections and iterations.
    //   * Serial executors run the complete-round schedule and then admit the
    //     first K proofs in (round, member id) order, the order the
    //     round-major scalar loop reaches them: `ShotParallel` (scalar,
    //     the cross-shot route, every backend and width), a call
    //     the cohort declines, `PathParallelLatency` with more than one shot
    //     (a call the in-turn bound takes runs only under the complete-round
    //     cutoff, so the arrival cutoff never sees it),
    //     and a member team granted one thread. Their answer is
    //     deterministic, `Off` equals the cross-shot route on the
    //     complete published payload, and the work counters are the
    //     complete-round rule's.
    // On every executor, K = M is the complete-round rule byte for byte, a
    // shot no member proves takes no ticket and stops nobody (its row,
    // failure aggregate and repair solve are the complete-round rule's), and a
    // zero-syndrome shot publishes the complete-round record. A one-member
    // ensemble accepts it and is unchanged. `counters.selected_execution_policy`
    // names the executor that ran.
    bool arrival_cutoff = false;

    // Provenance only: nothing reads it and setting it generates nothing:
    // `generate_members` / `generate_layered_members` take the seed as an
    // argument before the options exist. Carried so a live decoder can answer
    // which seed its member family was drawn from. Zero is the default and
    // the value an explicit `members` list reports (which forbids a nonzero
    // seed).
    uint64_t member_seed = 0;

    // Provenance only, on the same terms as `member_seed`: the generator ran
    // before these options existed, so nothing reads either field and setting
    // one generates nothing. Carried so a live decoder can answer which
    // family drew its member set and under which colouring. `Random` and
    // `Auto` are the defaults and are what an explicit `members` list
    // reports, such a list forbids naming a family, exactly as it forbids a
    // nonzero seed.
    SerialEnsembleMemberFamily member_family =
        SerialEnsembleMemberFamily::Random;
    SerialEnsembleColouringSpec layered_colouring{};
};

namespace ensemble_detail {
// Whether 'both' runs as itself on the CPU: a repair pipeline solving the
// further rows above two members (every store; an integer store's SECS terms
// come from its codes at its own scale, as CUDA's). Every other case has no
// second solve.
template <typename T>
inline bool serial_ensemble_multi_row_repair(const SerialEnsembleOptions<T>& options,
                                           std::size_t members) noexcept {
    return options.multi_row_repair && members > 2;
}
}  // namespace ensemble_detail

// When a one-member configuration answers through a maintained decoder, on
// every surface. The bypass is a float maintained decoder, so an integer store
// never takes it: int16 and int8 answer at one member through the direct
// integer lane where `serial_ensemble_integer_lane_applies` says so and stay
// their member stores otherwise, under every mode a configuration admits (a
// scalar cap admits int16 `Off` and `Auto`). The member set is what the cross-shot tiles read, so it is built
// whenever a cross-shot route can be selected for the configuration, and
// skipped (for the bypass) when none can be. At one member that is exactly
// `Force`: `Off` never selects a cross-shot backend, and `Auto`'s cost model
// declines a one-member shape outright (`horizontal_auto_policy` requires two
// members before it prices anything), so neither can reach a tile at any
// batch shape.
//
// One predicate for the bare ensemble and both repair pipelines, so a
// one-member configuration builds the same ensemble and runs the same
// executor on all three. This is the one place that changes if the cost
// model ever prices one member.
template <typename T>
inline bool serial_ensemble_one_member_bypass_applies(
    const SerialEnsembleOptions<T>& options,
    size_t member_count) noexcept {
    // The bypass is a float maintained decoder, so it serves the float store
    // only: an integer store never decodes in float. A one-member integer
    // store answers through its own lane where
    // `serial_ensemble_integer_lane_applies` says so, and keeps the store
    // otherwise.
    return member_count == 1 &&
           options.simd_mode != SerialEnsembleSimdMode::Force &&
           options.message_precision == SerialEnsembleMessagePrecision::Float;
}

// The count an omitted `message_frac_bits` resolves to: the int8 store's at
// its members' axis and cohort size (the store visits one axis; a mixed set is
// refused by the validator; integer_bits needs a named fraction here, so no
// count is ever named beside an omitted one), the int16 store's Q10.5, and at
// Float the int16 format's shared default, where it is validated and unread. An explicit count
// is returned unchanged. The validator checks this count, and every owner
// stores it before it validates, so what an owner reads back is what runs.
template <typename T>
inline int resolved_message_frac_bits(
    const SerialEnsembleOptions<T>& options,
    const std::vector<SerialEnsembleMember>& members) noexcept {
    if (options.message_frac_bits != kMessageFracBitsFromSchedule) {
        return options.message_frac_bits;
    }
    // The int16 store updates its member posteriors in place: Q10.5
    // (ensemble_simd::kFixedPointInPlaceFracBits).
    if (options.message_precision == SerialEnsembleMessagePrecision::Int16) {
        return ensemble_simd::kFixedPointInPlaceFracBits;
    }
    const bool vertical = !members.empty() &&
        members.front().axis == SerialEnsembleAxis::VerticalBits;
    return ensemble_simd::default_fractional_bits(
        options.message_precision == SerialEnsembleMessagePrecision::Int8 ? 8 : 16,
        vertical ? BpSchedule::SerialVerticalBitwise
                 : BpSchedule::SerialHorizontalCheckwise,
        ensemble_simd::FractionRole::DirectLane, members.size());
}

// When a bare one-member integer ensemble answers through the direct integer
// lane, `BpSimdDecoder<int16_t>` / `<int8_t>`, at the store's fractional bits,
// transform, sticky state and backend cap, visiting the member's check order.
//
// The repair pipelines always build the store. `Force` included: the
// lane's own vector objects meet the forced-vector contract.
//
// The clauses:
//   * Horizontal members only. The BP stage is byte-identical on both axes
//     (corrections, iterations, convergence and
//     converged posteriors), but at one member the
//     direct lane's vertical engines are slower
//     than the stores' vertical objects, so the
//     vertical stores keep their executors.
//   * No min-sum clamp and round-boundary convergence: the lane implements
//     neither the clamp nor per-serial-step checkpoints.
// The float stores keep `serial_ensemble_one_member_bypass_applies`; the two
// predicates are disjoint.
template <typename T>
inline bool serial_ensemble_integer_lane_applies(
    const SerialEnsembleOptions<T>& options,
    const std::vector<SerialEnsembleMember>& members) noexcept {
    return members.size() == 1 &&
           options.message_precision != SerialEnsembleMessagePrecision::Float &&
           members.front().axis == SerialEnsembleAxis::HorizontalChecks &&
           options.bp.min_sum_clamp == static_cast<T>(0) &&
           options.convergence_check ==
               SerialEnsembleConvergenceCheck::RoundBoundary;
}

// The tail-solver enumeration, refused where it is not one of the three.
// It lives here, outside `validate_serial_ensemble_configuration`: the
// bare ensemble has no tail to
// solve, so only the two repair pipelines carry the keyword, and each one
// calls this from its own constructor (one definition, one message, on both).
//
// Nothing else about the value is refused here:
// `Parallel` asks for a team inside one shot's solve; whether one can be
// spent depends on the route the call takes and on what the solver's own
// contract admits, neither of which is a property of the configuration. Those
// requests are declined per call with a published reason (see
// `kTailSolverNestedReason` and its siblings in
// decoders/pipelines/detail/ensemble_postprocess_driver.hpp), because a
// decode that failed for a schedule reason would be a worse answer than a
// correct one solved serially.
inline void validate_serial_ensemble_tail_solver(
    SerialEnsembleTailSolver tail_solver) {
    switch (tail_solver) {
        case SerialEnsembleTailSolver::Auto:
        case SerialEnsembleTailSolver::Serial:
        case SerialEnsembleTailSolver::Parallel:
            return;
        default:
            break;
    }
    LDPC_THROW("serial ensemble has an invalid tail solver");
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_OPTIONS_HPP
