// serial_ensemble_history.cpp: under llr_history = round_minimum an ensemble gives the two rows of a failed shot the
// smallest posteriors over the rounds (core/llr_history.hpp).
//
// Oracle: a member's plane is the element-wise minimum of its posteriors after budgets 1 to T, each from an ensemble
// of that member alone. Two members publish the mean of their normalised planes (`first_two_row`). The scalar loop is
// held to that oracle, and every other route to the scalar loop: the member team, the layer split, the node lanes, the
// cross-shot stream, the asynchronous cohort and the repair pipelines, at every message format that has the route.
// Each comparison also counts the rows that differ from Final's, so a route that ignores the option fails.
//
// A route that this process does not have is skipped with a message.

#define LDPC_COMPACT_FINALISER_TESTING 1
#include "ldpc/decoders/ensemble/simd/serial_ensemble_span_stream.hpp"
#include "ldpc/ldpc.hpp"
#include "support/check.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {
struct SerialEnsembleCompactFinaliserTestAccess {
    // An int8 decoder times both routes of one shot at construction. This gives the node lane the better time, so that
    // the lane runs wherever the CPU and the graph allow it.
    template <typename T>
    static void prefer_node_lane(SerialScheduleEnsemble<T>& decoder) {
        decoder.int8_node_lane_calibration_ = {1, 2, true, false};
        decoder.select_int8_member_backend(true);
        decoder.node_lane_resolved_ = false;
    }
};
}  // namespace ldpc

namespace {

using ldpc::LlrHistoryMode, ldpc::PCM, ldpc::SerialEnsembleMember;
using ldpc::runtime::CpuSimdBackend;
using ldpc_test::expect, ldpc_test::same_bits;
using Aggregate = ldpc::SerialEnsembleFailureAggregate;
using Axis = ldpc::SerialEnsembleAxis;
using NodeLane = ldpc::SerialEnsembleNodeLaneMode;
using Policy = ldpc::SerialEnsembleExecutionPolicy;
using Precision = ldpc::SerialEnsembleMessagePrecision;
using Simd = ldpc::SerialEnsembleSimdMode;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;
using Members = std::vector<SerialEnsembleMember>;
template <typename T>
using EnsembleOf = ldpc::SerialScheduleEnsemble<T>;
template <typename T>
using OptionsOf = ldpc::SerialEnsembleOptions<T>;
using Ensemble = EnsembleOf<float>;
using Options = OptionsOf<float>;

constexpr int kRounds = 6;

ldpc_test::Tally tally;

template <typename T = float>
std::vector<T> priors(const PCM& pcm) {
    return std::vector<T>(static_cast<std::size_t>(pcm.bit_count), static_cast<T>(0.05));
}

// The scalar loop's options.
template <typename T = float>
OptionsOf<T> scalar_options(LlrHistoryMode history, Aggregate aggregate = Aggregate::FirstTwo) {
    OptionsOf<T> options;
    options.bp.max_iterations = kRounds;
    options.correction_limit = 1;
    options.simd_mode = Simd::Off;
    options.node_lane_mode = NodeLane::Off;
    options.llr_history = history;
    options.failure_aggregate = aggregate;
    return options;
}

template <typename T>
OptionsOf<T> with_history(OptionsOf<T> options, LlrHistoryMode history) {
    options.llr_history = history;
    return options;
}

template <typename T>
OptionsOf<T> with_policy(OptionsOf<T> options, Policy policy) {
    options.execution_policy = policy;
    return options;
}

Options with_scalar_cap(Options options) {
    options.backend_forced = true;
    options.backend_cap = CpuSimdBackend::Scalar;
    return options;
}

// The decoder, or none and a message where this process has no object for it.
template <typename T>
std::optional<EnsembleOf<T>> make_or_skip(const std::string& label, const PCM& pcm, const Members& members,
                                          const OptionsOf<T>& options) {
    try {
        return std::optional<EnsembleOf<T>>(std::in_place, pcm, priors<T>(pcm), members, options);
    } catch (const std::exception& error) {
        const std::string text = error.what();
        const bool missing = text.find("unavailable") != std::string::npos ||
                             text == ldpc::ensemble_simd::kHorizontalF64NoObjectReason ||
                             ldpc_test::is_unavailable_isa_refusal(text);
        if (!missing) throw;
        std::cout << "SKIP: " << label << ": " << text << '\n';
        tally("skipped cell");
        return std::nullopt;
    }
}

// What one shot publishes. The row is empty where the shot is solved.
template <typename T>
struct Answer {
    Bytes correction;
    int iterations = 0, selected = 0;
    bool converged = false;
    std::vector<T> row;
    std::uint64_t codes_at_ceiling = 0;
    bool operator==(const Answer& other) const {
        return correction == other.correction && iterations == other.iterations && selected == other.selected &&
               converged == other.converged && same_bits(row, other.row) && codes_at_ceiling == other.codes_at_ceiling;
    }
};

// `threads` of 0 is `decode`, any other count a batch of this one shot.
template <typename T>
Answer<T> answer(EnsembleOf<T>& ensemble, const Bytes& syndrome, int threads = 0) {
    Answer<T> found;
    if (threads == 0) {
        found.correction = ensemble.decode(syndrome);
        found.iterations = ensemble.last_iters();
        found.selected = ensemble.last_selected_member();
        found.converged = ensemble.last_converged();
    } else {
        Rows corrections;
        std::vector<int> iterations, selected;
        Bytes converged;
        ensemble.batch_decode(Rows{syndrome}, corrections, &iterations, &converged, &selected, threads);
        found = {corrections.front(), iterations.front(), selected.front(), converged.front() != 0U, {}, 0};
    }
    if (!found.converged) found.row = ensemble.last_aggregate_llrs();
    found.codes_at_ceiling = ensemble.counters().saturated_history_codes;
    return found;
}

struct Batch {
    Rows corrections;
    std::vector<int> iterations;
    Bytes converged;
    std::vector<int> selected;
    bool operator==(const Batch&) const = default;
};

template <typename T>
Batch decode_batch(EnsembleOf<T>& ensemble, const Rows& rows, int threads) {
    Batch batch;
    ensemble.batch_decode(rows, batch.corrections, &batch.iterations, &batch.converged, &batch.selected, threads);
    return batch;
}

template <typename Pipeline>
Rows repaired(Pipeline& pipeline, const Rows& rows, int threads) {
    Rows corrections;
    pipeline.batch_decode(rows, corrections, nullptr, nullptr, nullptr, nullptr, threads);
    return corrections;
}

// ---------------------------------------------------------------------------
// The scalar loop against the oracle
// ---------------------------------------------------------------------------

// Oracle: the plane of one member, from its final posteriors after budgets 1 to T.
std::vector<float> replayed_plane(const PCM& pcm, const SerialEnsembleMember& member, const Bytes& syndrome,
                                  Options options) {
    std::vector<float> plane;
    const int budget = options.bp.max_iterations;
    options.llr_history = LlrHistoryMode::Final;
    for (options.bp.max_iterations = 1; options.bp.max_iterations <= budget; ++options.bp.max_iterations) {
        Ensemble solo(pcm, priors(pcm), {member}, options);
        solo.decode(syndrome);
        const std::vector<float>& posterior = solo.last_posterior_llrs();
        if (plane.empty()) plane = posterior;
        for (std::size_t bit = 0; bit < plane.size(); ++bit) plane[bit] = std::min(plane[bit], posterior[bit]);
    }
    return plane;
}

// Oracle: the row of two members in the order of compute_failed_aggregate. Each member's terms are divided by its norm
// (serial_ensemble_l2_denominator; a negative one scales first, zero adds nothing), summed in double from +0.0 and
// halved.
std::vector<float> first_two_row(const std::vector<float>& first, const std::vector<float>& second) {
    std::vector<double> sum(first.size(), 0.0);
    for (const std::vector<float>* plane : {&first, &second}) {
        const double norm = ldpc::serial_ensemble_l2_denominator(plane->data(), static_cast<int>(plane->size()));
        if (norm == 0.0) continue;
        const double factor = norm < 0.0 ? ldpc::ensemble_detail::l2_scaled_root_factor(norm) : 1.0;
        for (std::size_t bit = 0; bit < sum.size(); ++bit) {
            const auto value = static_cast<double>((*plane)[bit]);
            sum[bit] += norm > 0.0 ? value / norm : value * factor / -norm;
        }
    }
    std::vector<float> row;
    for (const double value : sum) row.push_back(static_cast<float>(value * 0.5));
    return row;
}

// One member publishes its plane, two the row above.
void check_replay(const std::string& label, const PCM& pcm, const Rows& rows, const Members& members,
                  const Options& options, bool integer_lane = false) {
    Ensemble history(pcm, priors(pcm), members, options);
    Ensemble final_rows(pcm, priors(pcm), members, with_history(options, LlrHistoryMode::Final));
    expect(!integer_lane || history.integer_lane_delegate(), label + ": the integer lane does not run");
    std::size_t failed = 0, moved = 0;
    for (const Bytes& syndrome : rows) {
        const Answer<float> found = answer(history, syndrome), last = answer(final_rows, syndrome);
        expect(found.converged == last.converged, label + ": the option changes whether a shot converges");
        if (found.converged) continue;
        std::vector<float> expected = replayed_plane(pcm, members[0], syndrome, options);
        if (members.size() == 2U) {
            expected = first_two_row(expected, replayed_plane(pcm, members[1], syndrome, options));
        }
        expect(found.row == expected, label + ": the row is not the replayed one");
        ++failed;
        moved += same_bits(found.row, last.row) ? 0U : 1U;
    }
    expect(failed != 0U && moved != 0U, label + ": no failed shot, or none that the option moves");
    tally(label + ": failed shot", failed);
}

// `both` also hands over the rows of SECS and of all members, which keep the final posteriors.
void check_further_rows(const PCM& pcm, const Rows& rows) {
    const Members members = Ensemble::generate_members(pcm, 4, 17);
    Options options = scalar_options(LlrHistoryMode::RoundMinimum, Aggregate::Both);
    options.multi_row_repair = true;
    Ensemble history(pcm, priors(pcm), members, options);
    Ensemble final_rows(pcm, priors(pcm), members, with_history(options, LlrHistoryMode::Final));
    std::size_t moved = 0;
    for (const Bytes& syndrome : rows) {
        const Answer<float> found = answer(history, syndrome), last = answer(final_rows, syndrome);
        if (found.converged) continue;
        const auto further = history.last_further_rows_llrs(), expected = final_rows.last_further_rows_llrs();
        expect(!further.empty() && std::equal(further.begin(), further.end(), expected.begin(), expected.end()),
               "further rows: the option moves the row of SECS or of all members");
        moved += same_bits(found.row, last.row) ? 0U : 1U;
    }
    expect(moved != 0U, "further rows: the option moves no first row");
}

// ---------------------------------------------------------------------------
// The routes of one shot against the scalar loop
// ---------------------------------------------------------------------------

template <typename T = float>
struct Route {
    std::string name;
    OptionsOf<T> options;
    std::vector<int> threads{0};
};

template <typename T>
void prefer_node_lane(EnsembleOf<T>& decoder, const OptionsOf<T>& options) {
    if (options.message_precision != Precision::Int8 || options.node_lane_mode != NodeLane::Auto) return;
    ldpc::SerialEnsembleCompactFinaliserTestAccess::prefer_node_lane(decoder);
}

// The routes against `oracle`, whose answers they must have, and Final's. Returns the count of the oracle's codes at
// the ceiling. Tallies the shots of a route that a node lane, or a split of the layers, decodes.
template <typename T>
std::uint64_t check_routes(const std::string& label, const PCM& pcm, const Rows& rows, const Members& members,
                           const OptionsOf<T>& oracle_options, const std::vector<Route<T>>& routes,
                           std::vector<T> channel = {}) {
    if (channel.empty()) channel = priors<T>(pcm);
    EnsembleOf<T> oracle(pcm, channel, members, oracle_options);
    EnsembleOf<T> final_rows(pcm, channel, members, with_history(oracle_options, LlrHistoryMode::Final));
    std::vector<std::unique_ptr<EnsembleOf<T>>> decoders;
    for (const Route<T>& route : routes) {
        decoders.push_back(std::make_unique<EnsembleOf<T>>(pcm, channel, members, route.options));
        prefer_node_lane(*decoders.back(), route.options);
    }
    std::size_t failed = 0, moved = 0;
    std::uint64_t codes = 0;
    for (const Bytes& syndrome : rows) {
        const Answer<T> expected = answer(oracle, syndrome);
        codes += expected.codes_at_ceiling;
        if (!expected.converged) {
            ++failed;
            moved += same_bits(expected.row, answer(final_rows, syndrome).row) ? 0U : 1U;
        }
        for (std::size_t index = 0; index < routes.size(); ++index) {
            for (const int threads : routes[index].threads) {
                const Route<T>& route = routes[index];
                const std::string name = label + ", " + route.name + ", " + std::to_string(threads) + " threads";
                expect(answer(*decoders[index], syndrome, threads) == expected, name + " differs from the oracle");
                const auto& counters = decoders[index]->counters();
                const bool lane = route.options.node_lane_mode != NodeLane::Off && route.options.collect_statistics;
                if (lane && counters.node_lane_decline_reason.empty()) tally(name + ": node lane");
                if (counters.member_split_width >= 2) tally(name + ": split layers");
            }
        }
    }
    expect(failed != 0U && moved != 0U, label + ": no failed shot, or none that the option moves");
    tally(label + ": failed shot", failed);
    return codes;
}

void check_member_team(const PCM& pcm, const Rows& rows) {
    const Members members = Ensemble::generate_members(pcm, 4, 13);
    const Options options = scalar_options(LlrHistoryMode::RoundMinimum);
    check_routes("four members", pcm, rows, members, options,
                 {{"member team", with_policy(options, Policy::PathParallelLatency), {2, 4}}});
    // The batch of a repair pipeline runs clones of its decoder.
    const Options both = scalar_options(LlrHistoryMode::RoundMinimum, Aggregate::Both);
    ldpc::EnsembleOsdDecoder<float> single(pcm, priors(pcm), members, both), batch(pcm, priors(pcm), members, both);
    const Rows found = repaired(batch, rows, 4);
    for (std::size_t shot = 0; shot < rows.size(); ++shot) {
        expect(single.decode(rows[shot]) == found[shot], "the repair of a worker's clone");
    }
}

// The layers of one member shared among threads.
void check_split_layers() {
    const PCM pcm = ldpc_test::weight_three_pcm(2400, 4800, 20261103U);
    const Options options = scalar_options(LlrHistoryMode::RoundMinimum);
    check_routes("large graph", pcm, ldpc_test::nonzero_syndromes(pcm, 12, 0.05, 29U),
                 Ensemble::generate_layered_members(pcm, 2, 31), options,
                 {{"member team", with_policy(options, Policy::PathParallelLatency), {8}}});
    if (tally.of("large graph, member team, 8 threads: split layers") == 0U) {
        std::cout << "SKIP: the member team splits no layer on this process's cores\n";
    }
}

// The node lanes, alone and in the member team, on a graph of layers. `lane` has the format and the levers.
template <typename T>
void check_node_lane(const std::string& label, OptionsOf<T> lane, OptionsOf<T> oracle) {
    const PCM pcm = ldpc_test::layered_pcm(4, 48, 4);
    const Members members = Ensemble::generate_layered_members(pcm, 4, 24301ULL);
    lane.bp.max_iterations = oracle.bp.max_iterations = 5;
    lane.node_lane_mode = NodeLane::Auto;
    lane.collect_statistics = true;
#if defined(__aarch64__)
    // There a decoder takes the node lanes only where the backend is asked for by its name.
    if (ldpc::runtime::process_simd_backend_allows(CpuSimdBackend::Neon)) {
        lane.backend_forced = true;
        lane.backend_cap = CpuSimdBackend::Neon;
    }
#endif
    // Some priors of zero and some at the ceiling of an integer store.
    std::vector<T> channel = priors<T>(pcm);
    for (std::size_t bit = 0; bit < channel.size(); bit += 5) channel[bit] = static_cast<T>(bit % 2 == 0 ? 0.5 : 1e-9);
    check_routes(label, pcm, ldpc_test::nonzero_syndromes(pcm, 64, 0.07, 37U), members, oracle,
                 {{"lane", lane}, {"team", with_policy(lane, Policy::PathParallelLatency), {2, 4}}}, channel);
    EnsembleOf<T> probe(pcm, channel, members, lane);
    prefer_node_lane(probe, lane);
    probe.decode(Bytes(static_cast<std::size_t>(pcm.check_count), 1U));
    const std::string reason = probe.counters().node_lane_decline_reason;
    const auto ran = [&](const std::string& route) { return tally.of(label + route + ": node lane") != 0U; };
    if (ran(", lane, 0 threads") && (ran(", team, 2 threads") || ran(", team, 4 threads"))) return;
    std::cout << "SKIP: " << label << ": the node lane does not run (" << reason << ")\n";
    // Without vector kernels there is no such lane, and the 256-bit one has no float64.
    using Kind = ldpc::ensemble_simd::HorizontalBackendKind;
    const Kind widest = ldpc::ensemble_simd::horizontal_selected_backend_kind();
    expect(widest == Kind::Scalar || (sizeof(T) == 8 && widest == Kind::Avx2), label + ": no node lane");
}

// The default modes give the rows of Off and take the route, and name the reasons, of Final.
void check_default_modes(const PCM& pcm, const Rows& rows) {
    const Members members = Ensemble::generate_members(pcm, 4, 13);
    Options defaults;
    defaults.bp.max_iterations = kRounds;
    defaults.llr_history = LlrHistoryMode::RoundMinimum;
    expect(defaults.simd_mode == Simd::Auto && defaults.node_lane_mode == NodeLane::Auto, "the default modes");
    Options off = defaults;
    off.simd_mode = Simd::Off;
    off.node_lane_mode = NodeLane::Off;
    check_routes("default modes", pcm, rows, members, off, {{"defaults", defaults}});

    Options counted = defaults;
    counted.collect_statistics = true;
    Ensemble automatic(pcm, priors(pcm), members, defaults), scalar(pcm, priors(pcm), members, off);
    Ensemble witness(pcm, priors(pcm), members, counted);
    Ensemble last(pcm, priors(pcm), members, with_history(counted, LlrHistoryMode::Final));
    const auto route = witness.prepared_within_shot_route(rows.size(), true);
    const auto final_route = last.prepared_within_shot_route(rows.size(), true);
    expect(route.cross_shot == final_route.cross_shot &&
               std::string(route.executor_reason) == final_route.executor_reason,
           "default modes: the option moves the route that is read back");
    expect(decode_batch(automatic, rows, 4) == decode_batch(scalar, rows, 4), "default modes: the batch");
    decode_batch(witness, rows, 4);
    decode_batch(last, rows, 4);
    expect(witness.counters().executed_chunks == last.counters().executed_chunks &&
               witness.counters().selected_backend == last.counters().selected_backend &&
               witness.counters().auto_fallback_reason == last.counters().auto_fallback_reason,
           "default modes: the option moves the route of a batch");
    witness.decode(rows.front());
    last.decode(rows.front());
    expect(witness.counters().node_lane_decline_reason == last.counters().node_lane_decline_reason,
           "default modes: the option moves the node lane");
    ldpc::EnsembleOsdDecoder<float> pipeline(pcm, priors(pcm), members, defaults);
    ldpc::EnsembleOsdDecoder<float> pipeline_off(pcm, priors(pcm), members, off);
    expect(repaired(pipeline, rows, 4) == repaired(pipeline_off, rows, 4), "default modes: the batch of a pipeline");
}

// ---------------------------------------------------------------------------
// Where the option applies
// ---------------------------------------------------------------------------

// Whether a forced int16 owner finds a vector object. A build without SIMD has none.
bool int16_runs(const PCM& pcm) {
    static const bool runs = [&] {
        Options options = scalar_options(LlrHistoryMode::Final);
        options.message_precision = Precision::Int16;
        options.message_frac_bits = 6;
        options.simd_mode = Simd::Force;
        return make_or_skip("int16", pcm, Ensemble::generate_members(pcm, 2, 3), options).has_value();
    }();
    return runs;
}

// A configuration without such a row resolves to Final, by a name; no configuration is refused for the option.
void check_configurations(const PCM& pcm, const Rows& rows) {
    expect(Options{}.llr_history == LlrHistoryMode::RoundMinimum, "the default history");
    const auto check = [&](const std::string& label, const Options& options, int count, const char* phrase = nullptr) {
        const Members members = Ensemble::generate_members(pcm, count, 3);
        const char* reason = ldpc::serial_ensemble_round_minimum_inapplicable(options, members);
        expect(phrase == nullptr ? reason == nullptr
                                 : reason != nullptr && std::string(reason).find(phrase) != std::string::npos,
               label + ": the reason");
        Ensemble decoder(pcm, priors(pcm), members, options);
        expect(decoder.llr_history() == (phrase == nullptr ? LlrHistoryMode::RoundMinimum : LlrHistoryMode::Final),
               label + ": the history that runs");
    };
    const Options base = scalar_options(LlrHistoryMode::RoundMinimum);
    Options options = base;
    options.message_precision = Precision::Int8;
    options.message_frac_bits = 3;
    check("int8", options, 4);
    options = base;
    options.message_precision = Precision::Int16;
    options.message_frac_bits = 6;
    options.simd_mode = Simd::Force;
    check("int16, scalar", with_scalar_cap(options), 4);
    if (!int16_runs(pcm)) options = with_scalar_cap(options);
    check("int16, one member", options, 1);
    check_replay("int16 lane", pcm, rows, Ensemble::generate_members(pcm, 1, 3), options, true);
    options = base;
    options.failure_aggregate = Aggregate::Combined;
    check("combined, four members", options, 4, "'combined' has none");
    check("combined, two members", options, 2);
    options.failure_aggregate = Aggregate::Both;
    check("both, one repair", options, 4);
    options.multi_row_repair = true;
    check("both, four repairs", options, 4);
    options = base;
    options.node_lane_mode = NodeLane::Auto;
    options.simd_mode = Simd::Auto;
    check("default modes", options, 4);
    options.simd_mode = Simd::Force;
    make_or_skip("forced cross-shot route with node lanes", pcm, Ensemble::generate_members(pcm, 4, 3), options);
}

// ---------------------------------------------------------------------------
// Pipelines of one member
// ---------------------------------------------------------------------------

// A repair pipeline of one member is the single pipeline in that member's order.
template <typename Pipeline, typename Single>
void check_single_member(const std::string& name, const PCM& pcm, const Rows& rows) {
    for (const Axis axis : {Axis::HorizontalChecks, Axis::VerticalBits}) {
        const bool horizontal = axis == Axis::HorizontalChecks;
        const std::string label = name + (horizontal ? ", rows" : ", bits");
        const Members members = Ensemble::generate_members(pcm, 1, 19, {axis});
        const Options options = scalar_options(LlrHistoryMode::RoundMinimum);
        using Schedule = ldpc::BpSchedule;
        ldpc::BpOptions<float> bp = options.bp;
        bp.schedule = horizontal ? Schedule::SerialHorizontalCheckwise : Schedule::SerialVerticalBitwise;
        bp.check_update = ldpc::BpCheckUpdate::MinSum;
        const std::vector<int>* const order = &members[0].order;
        Single reference(pcm, priors(pcm), bp, {}, horizontal ? nullptr : order, horizontal ? order : nullptr,
                         LlrHistoryMode::RoundMinimum);
        Pipeline history(pcm, priors(pcm), members, options);
        Pipeline last(pcm, priors(pcm), members, with_history(options, LlrHistoryMode::Final));
        const Rows batch = repaired(history, rows, 2);
        std::size_t moved = 0;
        for (std::size_t shot = 0; shot < rows.size(); ++shot) {
            const Bytes expected = reference.decode(rows[shot]);
            expect(history.decode(rows[shot]) == expected && batch[shot] == expected, label + ": the single pipeline");
            moved += last.decode(rows[shot]) != expected ? 1U : 0U;
        }
        expect(moved != 0U, label + ": the option moves no correction");
    }
}

// ---------------------------------------------------------------------------
// The cross-shot stream
// ---------------------------------------------------------------------------

// One fold of span_history_round over three bits against `history_fold`, the rule's definition, by bits: NaN on either
// side, both ties of signed zeros, a lane that starts late, and lanes that are not active, which must keep their words.
template <int W, typename S>
void check_fold(const std::string& label) {
    using Word = std::conditional_t<sizeof(S) == 4, std::uint32_t, std::uint64_t>;
    constexpr std::size_t kBits = 3, kLanes = static_cast<std::size_t>(W);
    constexpr S kNaN = std::numeric_limits<S>::quiet_NaN();
    const S poison = std::bit_cast<S>(static_cast<Word>(~Word{0} >> 1U));
    std::vector<S> posterior{kNaN, S(1), -S(0), S(0)}, held{S(1), kNaN, S(0), -S(0)};
    for (std::size_t word = 4; word < kBits * kLanes; ++word) {
        const int bit = static_cast<int>(word / kLanes), lane = static_cast<int>(word % kLanes);
        posterior.push_back(static_cast<S>(lane % 3 - bit));
        held.push_back(static_cast<S>(bit - lane % 2));
    }
    const std::uint32_t all = ldpc::ensemble_simd::detail::low_lane_bits(W), late = std::uint32_t{1} << (W - 1);
    struct Tile {
        const char* name;
        std::uint32_t active, fresh;
        bool full;
    };
    for (const Tile& tile : {Tile{"full", all, 0U, true}, Tile{"full, a late lane", all, late, true},
                             Tile{"full, first round", all, all, true}, Tile{"partial", 0b1111U | late, late, false},
                             Tile{"partial, retired lanes", 0b0101U, 0U, false}}) {
        std::vector<S> plane = held, source = posterior;
        const auto idle = [&](std::size_t word) { return ((tile.active >> (word % kLanes)) & 1U) == 0U; };
        for (std::size_t word = 0; word < plane.size(); ++word) {
            if (idle(word)) plane[word] = source[word] = poison;
        }
        std::vector<S> expected = plane;
        for (std::size_t word = 0; word < plane.size(); ++word) {
            const bool first = ((tile.fresh >> (word % kLanes)) & 1U) != 0U;
            if (!idle(word)) ldpc::history_fold(expected[word], source[word], first);
        }
        ldpc::ensemble_simd::detail::span_history_round<W>(source.data(), plane.data(), kBits, tile.active, tile.fresh,
                                                           tile.full);
        expect(same_bits(plane, expected), "fold, " + label + ", " + tile.name);
    }
}

using ldpc::ensemble_detail::StageOneBatchAccess;

// The failed shots and rows that a batch hands to a repair, and its rounds and flags. None where the call does not
// stage them.
template <typename T>
struct Staged {
    std::vector<std::pair<std::size_t, std::vector<T>>> rows;
    std::vector<int> iterations;
    Bytes converged;
};

template <typename T>
std::optional<Staged<T>> staged_rows(EnsembleOf<T>& ensemble, const Rows& rows, int threads) {
    const std::size_t checks = rows.front().size(), bits = static_cast<std::size_t>(ensemble.bit_count());
    Bytes flat, decoded(rows.size() * bits);
    for (const Bytes& row : rows) flat.insert(flat.end(), row.begin(), row.end());
    Staged<T> staged;
    std::pair<EnsembleOf<T>*, Staged<T>*> context{&ensemble, &staged};
    const ldpc::detail::SyndromeRowsView block{flat.data(), checks, rows.size(), checks};
    const ldpc::detail::MutableRowsView sink{decoded.data(), bits, rows.size(), bits};
    const auto take = [](void* opaque) {
        const auto& [source, target] = *static_cast<decltype(context)*>(opaque);
        const auto shots = StageOneBatchAccess::failure_shots(*source);
        const auto values = StageOneBatchAccess::failure_rows(*source);
        const auto width = static_cast<std::ptrdiff_t>(source->bit_count());
        for (std::size_t index = 0; index < shots.size(); ++index) {
            const auto row = values.begin() + static_cast<std::ptrdiff_t>(index) * width;
            target->rows.emplace_back(shots[index], std::vector<T>(row, row + width));
        }
    };
    const bool ran = StageOneBatchAccess::with_failure_stage(ensemble, take, &context, [&] {
        ldpc::detail::FlatBatchAccess::with_binary_rows(ensemble, block, true, [&] {
            ldpc::detail::FlatBatchAccess::decode(ensemble, block, sink, &staged.iterations, &staged.converged, nullptr,
                                                  threads, false, nullptr);
        });
    });
    return ran ? std::optional(std::move(staged)) : std::nullopt;
}

// The staged rows against the single shots of the oracle. Returns their number.
template <typename T>
std::size_t check_staged(const std::string& label, const Staged<T>& staged, EnsembleOf<T>& oracle, const Rows& rows) {
    for (const auto& [shot, row] : staged.rows) {
        const Answer<T> expected = answer(oracle, rows[shot]);
        expect(!expected.converged && same_bits(row, expected.row), label + ": a staged row is not the oracle's");
    }
    return staged.rows.size();
}

// The forced cross-shot call, or the asynchronous cohort, against the scalar loop.
template <typename T>
void check_cross_shot(const std::string& label, const PCM& pcm, const Rows& rows, const Members& members,
                      OptionsOf<T> options, int threads) {
    options.llr_history = LlrHistoryMode::RoundMinimum;
    options.node_lane_mode = NodeLane::Off;
    OptionsOf<T> off = options;
    off.simd_mode = Simd::Off;
    options.simd_mode = Simd::Force;
    auto forced = make_or_skip(label, pcm, members, options);
    if (!forced) return;
    const Batch found = decode_batch(*forced, rows, threads);
    if (options.execution_policy == Policy::AsyncMemberCohort &&
        forced->counters().selected_execution_policy != Policy::AsyncMemberCohort) {
        std::cout << "SKIP: " << label << ": no cohort (" << forced->counters().auto_fallback_reason << ")\n";
        tally("skipped cell");
        return;
    }
    expect(forced->counters().executed_chunks > 0, label + ": no cross-shot chunk");
    tally("cross-shot cell of width " + std::to_string(forced->counters().selected_vector_width));
    EnsembleOf<T> oracle(pcm, priors<T>(pcm), members, off);
    EnsembleOf<T> last(pcm, priors<T>(pcm), members, with_history(off, LlrHistoryMode::Final));
    const Batch expected = decode_batch(oracle, rows, threads);
    expect(found == expected, label + ": the batch");
    const auto staged = staged_rows(*forced, rows, threads);
    expect(staged.has_value(), label + ": the call stages no failure");
    if (!staged) return;
    expect(staged->iterations == expected.iterations && staged->converged == expected.converged,
           label + ": rounds and flags of the staged call");
    const auto failed = static_cast<std::size_t>(std::count(expected.converged.begin(), expected.converged.end(), 0));
    expect(check_staged(label, *staged, oracle, rows) == failed, label + ": the count of the failed shots");
    std::size_t moved = 0;
    for (const auto& [shot, row] : staged->rows) moved += same_bits(row, answer(last, rows[shot]).row) ? 0U : 1U;
    expect(failed != 0U && moved != 0U, label + ": no failed shot, or none that the option moves");
}

void check_cross_shot_calls(const PCM& pcm) {
    check_fold<8, float>("float32, 8 lanes");
    check_fold<16, float>("float32, 16 lanes");
    check_fold<4, double>("float64, 4 lanes");
    check_fold<8, double>("float64, 8 lanes");
    const Rows full = ldpc_test::nonzero_syndromes(pcm, 128, 0.06, 41U);
    const Rows partial = ldpc_test::nonzero_syndromes(pcm, 133, 0.06, 43U);
    const Members horizontal = Ensemble::generate_members(pcm, 2, 17);
    const Members vertical = Ensemble::generate_members(pcm, 4, 19, std::vector<Axis>(4, Axis::VerticalBits));
    const Members mixed = Ensemble::generate_members(
        pcm, 4, 23, {Axis::HorizontalChecks, Axis::VerticalBits, Axis::HorizontalChecks, Axis::VerticalBits});
    for (const bool capped : {false, true}) {
        const std::string cap = capped ? ", AVX2" : "";
        const auto call = [&](const std::string& label, const Rows& rows, const Members& members, auto options,
                              int threads) {
            options.bp.max_iterations = kRounds;
            options.backend_forced = capped;
            options.backend_cap = CpuSimdBackend::Avx2;
            check_cross_shot(label + cap, pcm, rows, members, options, threads);
        };
        // Two members on one worker, which the rule of the width widens without a cap.
        call("float32, 2 members on rows, full tiles", full, horizontal, Options{}, 1);
        call("float32, 2 members on rows", partial, horizontal, Options{}, 1);
        call("float64, 2 members on rows", partial, horizontal, OptionsOf<double>{}, 1);
        call("float32, 4 members on bits", partial, vertical, scalar_options(LlrHistoryMode::RoundMinimum), 2);
        call("float32, 4 members on both", partial, mixed, scalar_options(LlrHistoryMode::RoundMinimum), 2);
        OptionsOf<double> wide;
        wide.correction_limit = 1;
        wide.failure_aggregate = Aggregate::FirstTwo;
        call("float64, 4 members on both", partial, mixed, wide, 2);
    }
    const Rows rows = ldpc_test::nonzero_syndromes(pcm, 133, 0.06, 47U);
    const auto cohort = [&](const std::string& label, const Members& members, auto options) {
        options.bp.max_iterations = kRounds;
        options.execution_policy = Policy::AsyncMemberCohort;
        check_cross_shot(label, pcm, rows, members, options, 2);
    };
    const Members rows_of_two = Ensemble::generate_members(pcm, 2, 29);
    cohort("float32 cohort on rows", rows_of_two, Options{});
    cohort("float32 cohort on bits",
           Ensemble::generate_members(pcm, 2, 31, std::vector<Axis>(2, Axis::VerticalBits)), Options{});
    cohort("float64 cohort on rows", rows_of_two, OptionsOf<double>{});
}

// ---------------------------------------------------------------------------
// The integer stores
// ---------------------------------------------------------------------------

struct Store {
    const char* name;
    Precision precision;
    int frac_bits;
    Simd simd_mode;
    bool counts;  // int8 alone counts the codes of a plane at the ceiling
};
constexpr Store kInt16{"int16", Precision::Int16, 6, Simd::Force, false};
constexpr Store kInt8{"int8", Precision::Int8, 2, Simd::Auto, true};

Options integer_options(const Store& store, LlrHistoryMode history, bool scalar_cap = false) {
    Options options = scalar_options(history);
    options.message_precision = store.precision;
    options.message_frac_bits = store.frac_bits;
    options.simd_mode = store.simd_mode;
    options.collect_statistics = store.counts;
    return scalar_cap ? with_scalar_cap(options) : options;
}

// Two equal members publish the row of their plane. On a shot that fails at every budget 1 to T that is the smallest of
// the final rows at these budgets, and the int8 store counts both members' codes at the ceiling.
void check_integer_replay(const Store& store, const PCM& pcm, const Rows& rows) {
    const std::string label = std::string(store.name) + ", two equal members";
    const SerialEnsembleMember one = Ensemble::generate_members(pcm, 1, 11).front();
    Ensemble history(pcm, priors(pcm), {one, one}, integer_options(store, LlrHistoryMode::RoundMinimum, true));
    // The final row of one member at a budget, empty where the shot is solved.
    const auto final_row = [&](const Bytes& syndrome, int budget) {
        Options options = integer_options(store, LlrHistoryMode::Final, store.counts || !int16_runs(pcm));
        options.bp.max_iterations = budget;
        Ensemble solo(pcm, priors(pcm), store.counts ? Members{one, one} : Members{one}, options);
        std::vector<float> row = answer(solo, syndrome).row;
        if (!store.counts) {
            expect(solo.integer_lane_delegate(), label + ": one member does not take the integer lane");
        } else if (!row.empty()) {
            const auto& codes = solo.int8_member_posteriors();
            expect(codes.size() == 2U * row.size(), label + ": the posterior codes");
            for (std::size_t bit = 0; bit < row.size(); ++bit) {
                row[bit] = static_cast<float>(codes[bit]) / static_cast<float>(1 << solo.int8_frac_bits());
            }
        }
        return row;
    };
    std::size_t shots = 0;
    for (const Bytes& syndrome : rows) {
        const Answer<float> found = answer(history, syndrome);
        if (found.converged) continue;
        std::vector<float> expected = final_row(syndrome, 1);
        for (int budget = 2; budget <= kRounds && !expected.empty(); ++budget) {
            const std::vector<float> row = final_row(syndrome, budget);
            if (row.empty()) expected.clear();
            for (std::size_t bit = 0; bit < expected.size(); ++bit) expected[bit] = std::min(expected[bit], row[bit]);
        }
        if (expected.empty()) continue;
        ++shots;
        expect(same_bits(found.row, first_two_row(expected, expected)), label + ": the row is not the replayed one");
        const auto at_ceiling = std::count_if(expected.begin(), expected.end(),
                                              [](float value) { return std::abs(value) >= 127.0F * 0.25F; });
        expect(!store.counts || found.codes_at_ceiling == 2U * static_cast<std::uint64_t>(at_ceiling),
               label + ": the count of codes at the ceiling");
    }
    expect(shots != 0U, label + ": no shot fails at every budget");
    tally(label + ": shot", shots);
}

// The single shot, the member team and the batch with its staged rows against the scalar oracle of the store.
void check_integer_routes(const Store& store, const PCM& pcm, const Rows& rows, const Members& members,
                          const std::string& axis) {
    const std::string label = std::string(store.name) + ", 4 members on " + axis;
    const Options options = integer_options(store, LlrHistoryMode::RoundMinimum);
    const Options capped = integer_options(store, LlrHistoryMode::RoundMinimum, true);
    auto vector = make_or_skip(label, pcm, members, options);
    if (!vector) return;
    const Route<> team{"member team", with_policy(options, Policy::PathParallelLatency), {2, 4}};
    const std::uint64_t codes = check_routes(label, pcm, rows, members, capped, {{"one shot", options}, team});
    tally(std::string(store.name) + ": code at the ceiling", codes);
    Ensemble oracle(pcm, priors(pcm), members, capped);
    const Batch found = decode_batch(*vector, rows, 2);
    const std::uint64_t batch_codes = vector->counters().saturated_history_codes;
    expect(found == decode_batch(oracle, rows, 2), label + ": the batch");
    expect(batch_codes == codes && oracle.counters().saturated_history_codes == codes,
           label + ": the codes at the ceiling of a batch and of its shots");
    // Under a scalar cap the int8 store has no cross-shot kernel, so nothing is staged.
    const auto staged = staged_rows(*vector, rows, 2);
    expect(staged.has_value() == StageOneBatchAccess::failure_stage_takes(*vector, rows.size(), 2),
           label + ": whether the batch stages its failures");
    if (staged) check_staged(label, *staged, oracle, rows);
    else tally("skipped cell");
}

void check_integer_store(const Store& store, const PCM& pcm) {
    const std::string name = store.name;
    const Rows rows = ldpc_test::nonzero_syndromes(pcm, 133, 0.06, 53U);
    check_integer_replay(store, pcm, rows);
    check_integer_routes(store, pcm, rows, Ensemble::generate_members(pcm, 4, 59), "rows");
    check_integer_routes(store, pcm, rows,
                         Ensemble::generate_members(pcm, 4, 61, std::vector<Axis>(4, Axis::VerticalBits)), "bits");
    if (!store.counts && !int16_runs(pcm)) return;
    check_node_lane(name + ", node lane", integer_options(store, LlrHistoryMode::RoundMinimum),
                    integer_options(store, LlrHistoryMode::RoundMinimum, true));
    expect(!store.counts || tally.of(name + ": code at the ceiling") != 0U, name + ": no code at the ceiling");

    const Members two = Ensemble::generate_members(pcm, 2, 71);
    Ensemble cohort(pcm, priors(pcm), two,
                    with_policy(integer_options(store, LlrHistoryMode::RoundMinimum), Policy::AsyncMemberCohort));
    Ensemble oracle(pcm, priors(pcm), two, integer_options(store, LlrHistoryMode::RoundMinimum, true));
    const Batch found = decode_batch(cohort, rows, 2);
    if (cohort.counters().selected_execution_policy != Policy::AsyncMemberCohort) {
        std::cout << "SKIP: " << name << ": no cohort\n";
        tally("skipped cell");
        return;
    }
    expect(found.corrections == decode_batch(oracle, rows, 2).corrections, name + ", cohort: the batch");
    const auto staged = staged_rows(cohort, rows, 2);
    expect(staged && check_staged(name + ", cohort", *staged, oracle, rows) != 0U, name + ", cohort: the staged rows");
}

// Every region of an int8 call opens at the call's width, so a region of that width between two calls meets the same
// threads, and the bytes equal those of one thread. Tallies the width where the route runs.
void check_int8_team([[maybe_unused]] const PCM& pcm) {
#if defined(_OPENMP) && defined(__linux__)
    const Rows rows = ldpc_test::nonzero_syndromes(pcm, 133, 0.06, 53U);
    const int width = std::min(ldpc::ensemble_simd::horizontal_resolve_available_threads(omp_get_max_threads()),
                               static_cast<int>(rows.size()));
    Ensemble ensemble(pcm, priors(pcm), Ensemble::generate_members(pcm, 4, 59),
                      integer_options(kInt8, LlrHistoryMode::RoundMinimum));
    const Batch reference = decode_batch(ensemble, rows, 1);
    std::set<long> threads;
    for (int call = 0; call < 12; ++call) {
        // Opened as the library opens its teams, so a binding that spreads them does not move this region's threads.
        ldpc::batch_detail::open_worker_team(width, [&] {
            const long thread = static_cast<long>(syscall(SYS_gettid));
#pragma omp critical
            threads.insert(thread);
        });
        expect(decode_batch(ensemble, rows, width).corrections == reference.corrections, "int8 team: the batch");
    }
    // One thread, or a call without the int8 kernels, opens no such region.
    if (width < 2 || !StageOneBatchAccess::failure_stage_takes(ensemble, rows.size(), width)) return;
    expect(static_cast<int>(threads.size()) == width, "int8 team: " + std::to_string(threads.size()) +
                                                          " threads in regions of " + std::to_string(width));
    tally("int8 team: thread", static_cast<std::uint64_t>(width));
#endif
}

}  // namespace

int main() {
#ifndef _OPENMP
    std::cout << "serial ensemble history: SKIP without OpenMP\n";
    return 77;
#endif
    const PCM pcm = ldpc_test::weight_three_pcm(48, 96, 20261103U);
    const Rows rows = ldpc_test::nonzero_syndromes(pcm, 64, 0.06, 23U);
    const Options options = scalar_options(LlrHistoryMode::RoundMinimum);
    check_replay("one member", pcm, rows, Ensemble::generate_members(pcm, 1, 19), options);
    check_replay("two members", pcm, rows, Ensemble::generate_members(pcm, 2, 11), options);
    check_further_rows(pcm, rows);
    check_member_team(pcm, rows);
    check_split_layers();
    check_default_modes(pcm, rows);
    check_configurations(pcm, rows);
    check_single_member<ldpc::EnsembleLsdDecoder<float>, ldpc::BpLsdDecoder<float>>("BP+LSD", pcm, rows);
    check_single_member<ldpc::EnsembleOsdDecoder<float>, ldpc::BpOsdDecoder<float>>("BP+OSD", pcm, rows);
    check_node_lane("float32, node lane", options, options);
    const auto wide = scalar_options<double>(LlrHistoryMode::RoundMinimum);
    check_node_lane("float64, node lane", wide, wide);
    check_cross_shot_calls(pcm);
    check_integer_store(kInt16, pcm);
    check_integer_store(kInt8, pcm);
    check_int8_team(pcm);
    tally.print();
    return ldpc_test::finish();
}
