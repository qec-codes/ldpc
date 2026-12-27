// bp_round_minimum_history.cpp: the least posterior of each bit over a shot's completed rounds, which a repair reads.
//
// Reference: a decoder without the history, run again with every budget of 1, 2, ... rounds. The first round is copied,
// and a later value replaces the held one only where it is less: of two zeros the first stays.
//
//   1. The BP decoder on every schedule, check update, order and route holds that minimum, bit for bit, and its own
//      answer is the same with and without it.
//   2. BP+OSD and BP+LSD, in float and double, and the integer BP+OSD give the solver's answer on that minimum where BP
//      fails, and BP's answer elsewhere: one shot or a batch, corrections or logical rows.
//   3. The vector streams write the minimum of the shots that fail, and nothing without the request.
//   4. The combinations without a history are refused by name.

#include "support/bp_vector_streams.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/core/detail/flat_rows.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"
#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::expect_refusal, ldpc_test::same_bits;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;
using enum ldpc::BpSchedule;
using ldpc::BpCheckUpdate, ldpc::BpSchedule, ldpc::LlrHistoryMode;

namespace ldpc {
struct RoundHistoryTestAccess {
    template <typename T>
    static void enable(BpDecoder<T>& decoder) {
        decoder.set_round_minimum_history(true);
    }
    template <typename T>
    static bpsimd::EngineArgs<T> native_args(const BpDecoder<T>& decoder) {
        return decoder.native_batch_args(false);
    }
    template <typename T>
    static std::span<T> handoff(BpDecoder<T>& decoder) {
        return decoder.round_history_handoff();
    }
};
}  // namespace ldpc

namespace {

using Access = ldpc::RoundHistoryTestAccess;

constexpr int kRounds = 12;

struct Problem {
    ldpc::PCM pcm, logical;
    std::vector<double> probs;
    Rows syndromes;
};

Problem make_problem(ldpc::PCM pcm, double p_max, std::size_t shots, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> prior(0.01, p_max);
    std::vector<double> probs(static_cast<std::size_t>(pcm.bit_count));
    for (double& p : probs) p = prior(rng);
    auto logical = ldpc_test::pcm_where(2, pcm.bit_count, [](int row, int bit) { return bit % (3 + 2 * row) == 0; });
    auto syndromes = ldpc_test::nonzero_syndromes(pcm, shots, 0.5 * (0.01 + p_max), seed + 1U);
    return {std::move(pcm), std::move(logical), std::move(probs), std::move(syndromes)};
}

// Three rows a bit, the even ones for the first half of the bits and the odd ones for the second: neighbouring rows are
// long and share no bit, so the decoder joins them in pairs.
ldpc::PCM paired_pcm(int checks, int bits, unsigned seed) {
    return ldpc_test::weight_three_pcm(checks, bits, [=, rng = std::mt19937(seed)](int bit) mutable {
        return 2U * (rng() % static_cast<unsigned>(checks / 2)) + (bit < bits / 2 ? 0U : 1U);
    });
}

// Rows (bit + {0, 3, 7}) mod checks: a layered order has many rows a layer, which the node lanes ask for.
ldpc::PCM circulant_pcm(int checks, int bits) {
    return ldpc_test::pcm_where(checks, bits, [=](int row, int bit) {
        const int offset = ((row - bit) % checks + checks) % checks;
        return offset == 0 || offset == 3 || offset == 7;
    });
}

enum class Route { Fastest, Scalar, NoRowObjects, LayerTests };

struct Config {
    BpSchedule schedule;
    BpCheckUpdate update = BpCheckUpdate::MinSum;
    bool layered = false;
    Route route = Route::Fastest;

    std::string name() const {
        return "schedule " + std::to_string(static_cast<int>(schedule)) + ", update " +
               std::to_string(static_cast<int>(update)) + (layered ? ", layered" : "") + ", route " +
               std::to_string(static_cast<int>(route));
    }
};

template <typename T>
std::vector<T> as(const std::vector<double>& values) {
    return {values.begin(), values.end()};
}

template <typename T>
std::unique_ptr<ldpc::BpDecoder<T>> make_bp(const Problem& problem, const Config& config) {
    auto bp = std::make_unique<ldpc::BpDecoder<T>>(problem.pcm, as<T>(problem.probs), kRounds, true, T(0), T(1), T(0),
                                                   T(0), T(1), T(0), nullptr, nullptr, config.schedule, config.update,
                                                   config.layered, nullptr);
    if (config.route == Route::Scalar) bp->set_backend_request("scalar");
    if (config.route == Route::NoRowObjects) {
        bp->set_serial_horizontal_edge_simd_enabled(false);
        bp->set_serial_horizontal_wave_enabled(false);
    }
    if (config.route == Route::LayerTests) bp->set_serial_layer_checkpoints(true);
    return bp;
}

// The reference: `after(t)` is the posterior after t rounds.
template <typename After>
auto least_over_rounds(int rounds, After&& after) {
    auto held = after(1);
    for (int round = 2; round <= rounds; ++round) {
        const auto next = after(round);
        for (std::size_t bit = 0; bit < held.size(); ++bit) {
            if (next[bit] < held[bit]) held[bit] = next[bit];
        }
    }
    return held;
}

template <typename T>
std::vector<T> least_posterior(ldpc::BpDecoder<T>& plain, const Bytes& syndrome) {
    auto held = least_over_rounds(kRounds, [&](int rounds) {
        plain.set_max_iterations(rounds);
        plain.decode(syndrome);
        return plain.decoding_llrs;
    });
    plain.set_max_iterations(kRounds);
    return held;
}

template <typename T>
void check_decoder(const Problem& problem, const Config& config) {
    const auto history = make_bp<T>(problem, config), plain = make_bp<T>(problem, config);
    Access::enable(*history);
    int failed = 0;
    for (const Bytes& syndrome : problem.syndromes) {
        const Bytes row = history->decode(syndrome);
        expect(row == plain->decode(syndrome) && history->last_iters() == plain->last_iters() &&
                   history->last_converged() == plain->last_converged() &&
                   same_bits(history->decoding_llrs, plain->decoding_llrs),
               config.name() + ": the history changes BP's answer");
        if (history->last_converged()) continue;
        ++failed;
        expect(same_bits(Access::handoff(*history), least_posterior(*plain, syndrome)),
               config.name() + ": the least posterior");
    }
    expect(failed >= 5, config.name() + ": shots that BP fails");
}

// ---------------------------------------------------------------------------
// The repairs
// ---------------------------------------------------------------------------

Bytes flat(const Rows& rows) {
    Bytes out;
    for (const Bytes& row : rows) out.insert(out.end(), row.begin(), row.end());
    return out;
}

template <template <typename> class Pipeline, template <typename> class Solver, typename Options, typename T>
void check_pipeline(const Problem& problem, const Config& config) {
    ldpc::BpOptions<T> bp;
    bp.max_iterations = kRounds;
    bp.schedule = config.schedule;
    bp.check_update = config.update;
    bp.layered = config.layered;
    const auto probs = as<T>(problem.probs);
    Pipeline<T> history(problem.pcm, probs, bp, Options{}, nullptr, nullptr, LlrHistoryMode::RoundMinimum);
    Pipeline<T> plain(problem.pcm, probs, bp, Options{}, nullptr, nullptr);
    expect(history.llr_history() == LlrHistoryMode::RoundMinimum && plain.llr_history() == LlrHistoryMode::Final,
           "the option reads back");
    const auto stage = make_bp<T>(problem, config);
    Solver<T> solver(problem.pcm, Options{});

    Rows expected, logical_rows, rows;
    int failed = 0;
    for (const Bytes& syndrome : problem.syndromes) {
        Bytes row = plain.decode(syndrome);
        if (!plain.last_converged_bp()) {
            ++failed;
            row = solver.solve(syndrome, least_posterior(*stage, syndrome));
        }
        expect(history.decode(syndrome) == row, config.name() + ": a shot's repair");
        expect(history.last_converged_bp() == plain.last_converged_bp() && history.last_iters() == plain.last_iters(),
               config.name() + ": the BP stage of a repair");
        logical_rows.push_back(ldpc_test::syndrome_of(problem.logical, row));
        expected.push_back(std::move(row));
    }
    expect(failed >= 5, config.name() + ": shots that the repair gets");

    const auto check_batches = [&](const Rows& want, bool logical) {
        if (logical) {
            history.batch_decode_logical(problem.syndromes, rows, nullptr, 2);
        } else {
            history.batch_decode(problem.syndromes, rows, nullptr, 2);
        }
        expect(rows == want, config.name() + ": a batch of rows");
        const Bytes input = flat(problem.syndromes);
        const std::size_t shots = want.size(), checks = problem.syndromes[0].size(), width = want[0].size();
        Bytes out(shots * width, 0xa5U);
        ldpc::detail::FlatBatchAccess::decode(
            history, ldpc::detail::make_syndrome_rows(input.data(), checks, shots, checks),
            ldpc::detail::make_mutable_rows(out.data(), width, shots, width), static_cast<std::vector<int>*>(nullptr),
            1, logical);
        expect(out == flat(want), config.name() + ": a flat batch");
    };
    check_batches(expected, false);
    history.set_logical_observables(problem.logical);
    check_batches(logical_rows, true);
    for (std::size_t shot = 0; shot < expected.size(); ++shot) {
        const Bytes row = history.decode_logical(problem.syndromes[shot]);
        expect(row == logical_rows[shot], config.name() + ": a logical row");
    }
}

// The integer decoder keeps the least code. The repair reads its value and what the rounding of the prior left.
template <typename T>
void check_integer_pipeline(const Problem& problem, BpSchedule schedule, const char* backend) {
    using Bp = ldpc::BpSimdDecoder<T>;
    const std::string name = "int" + std::to_string(8 * sizeof(T)) + ", " + Config{schedule}.name() + ", " + backend;
    const auto make = [&](LlrHistoryMode mode) {
        return std::make_unique<ldpc::BpSimdOsdDecoder<T>>(problem.pcm, problem.probs, false, kRounds,
                                                           Bp::kFracBitsFromSchedule, 0.0, 1, 0, 1.0,
                                                           ldpc::OsdOptions<double>{}, schedule, mode);
    };
    const auto history = make(LlrHistoryMode::RoundMinimum), plain = make(LlrHistoryMode::Final);
    try {
        history->set_backend_request(backend);
        plain->set_backend_request(backend);
    } catch (const std::exception& error) {
        std::printf("%s: not run: %s\n", name.c_str(), error.what());
        return;
    }
    const std::size_t shots = problem.syndromes.size(), bits = problem.probs.size();
    const Bytes input = flat(problem.syndromes);
    std::vector<std::vector<T>> codes;
    for (int rounds = 1; rounds <= kRounds; ++rounds) {
        Bp stage(problem.pcm, problem.probs, false, rounds, Bp::repair_frac_bits(Bp::kFracBitsFromSchedule, schedule),
                 0.0, 1, 0, 1.0, schedule);
        stage.set_backend_request(backend);
        Bytes ignored(shots * bits);
        codes.emplace_back(shots * bits);
        stage.batch_decode_with_posteriors(input.data(), shots, ignored.data(), codes.back().data(), nullptr, 1);
    }

    const auto& bp = history->bp();
    ldpc::OsdDecoder<double> osd(problem.pcm);
    Rows expected;
    int failed = 0, moved = 0;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        Bytes row = plain->decode(problem.syndromes[shot]);
        if (!plain->last_bp_converged()) {
            const auto least = least_over_rounds(kRounds, [&](int rounds) {
                const T* const first = codes[static_cast<std::size_t>(rounds - 1)].data() + shot * bits;
                return std::vector<T>(first, first + bits);
            });
            std::vector<double> soft(bits);
            for (std::size_t bit = 0; bit < bits; ++bit) {
                soft[bit] = bp.dequantize(least[bit]) +
                            (bp.channel_llrs_master()[bit] - bp.dequantize(bp.channel_llrs_quantized()[bit]));
            }
            const Bytes repaired = osd.solve(problem.syndromes[shot], soft);
            ++failed;
            moved += repaired != row;
            row = repaired;
        }
        expect(history->decode(problem.syndromes[shot]) == row, name + ": a shot's repair");
        expected.push_back(std::move(row));
    }
    expect(failed >= 5 && moved > 0, name + ": shots whose repair the history changes");
    for (const auto& [count, threads] : {std::pair<std::size_t, int>{shots, 2}, {shots - 5, 2}, {7, 1}}) {
        Bytes out(count * bits);
        history->batch_decode_flat(input.data(), count, out.data(), nullptr, threads);
        expect(out == flat(Rows(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(count))),
               name + ": a batch of " + std::to_string(count));
    }
}

// ---------------------------------------------------------------------------
// The vector streams
// ---------------------------------------------------------------------------

template <typename T>
struct Streamed {
    Bytes converged, written;
    std::vector<int> iterations;
    std::vector<T> least;
};

constexpr int kUntouched = -7;

template <typename T, typename Object>
Streamed<T> run_stream(const ldpc::BpDecoder<T>& scalar, const Object& object, const Rows& syndromes, bool requested) {
    const std::size_t shots = syndromes.size();
    const auto bits = static_cast<std::size_t>(scalar.get_bit_count());
    const Bytes input = flat(syndromes);
    Streamed<T> out{Bytes(shots), Bytes(shots), std::vector<int>(shots), std::vector<T>(shots * bits, T(kUntouched))};
    Bytes rows(shots * bits), exceptional(shots);
    std::vector<int> ids(shots);
    std::iota(ids.begin(), ids.end(), 0);
    // A comparison with a value that no round has set raises the invalid flag.
    std::vector<T> lanes(bits * static_cast<std::size_t>(object.width), std::numeric_limits<T>::quiet_NaN());
    ldpc::bpsimd::InterframeWorkspace workspace;
    auto args = Access::native_args(scalar);
    args.kernel_plan = nullptr;
    args.syndromes = input.data();
    args.syndrome_stride = syndromes[0].size();
    args.shot_ids = ids.data();
    args.shot_count = static_cast<int>(shots);
    args.out = rows.data();
    args.out_stride = bits;
    args.iters_out = out.iterations.data();
    args.converged_out = out.converged.data();
    args.exceptional_out = exceptional.data();
    args.interframe_workspace = &workspace;
    args.posterior_stride = bits;
    if (requested) {
        args.history_out = out.least.data();
        args.history_written = out.written.data();
        args.history_lanes = lanes.data();
        args.history_lanes_capacity = lanes.size();
    }
    const BpSchedule schedule = scalar.get_schedule();
    const auto& kernel = schedule == SerialHorizontalCheckwise ? object.layered
                         : schedule == SingleScanFlooding      ? object.flooding
                                                               : object.vertical;
    std::fexcept_t before;
    std::fegetexceptflag(&before, FE_ALL_EXCEPT);
    std::feclearexcept(FE_ALL_EXCEPT);
    kernel(args);
    expect(std::fetestexcept(FE_INVALID) == 0, std::string(object.name) + " reads a value that no round has set");
    std::fesetexceptflag(&before, FE_ALL_EXCEPT);
    return out;
}

template <typename T>
void check_streams(const Problem& problem) {
    const std::size_t bits = problem.probs.size();
    for (const auto schedule : {SerialHorizontalCheckwise, SingleScanFlooding, SerialVerticalBitwise}) {
        const auto scalar = make_bp<T>(problem, {schedule});
        Access::enable(*scalar);
        for (const auto& object : ldpc_test::vector_streams<T>()) {
            const std::string name = std::string(object.name) + ", " + Config{schedule}.name();
            for (const bool requested : {true, false}) {
                const auto out = run_stream(*scalar, object, problem.syndromes, requested);
                int failed = 0;
                for (std::size_t shot = 0; shot < problem.syndromes.size(); ++shot) {
                    scalar->decode(problem.syndromes[shot]);
                    const bool converged = scalar->last_converged();
                    expect((out.converged[shot] != 0U) == converged &&
                               std::abs(out.iterations[shot]) == scalar->last_iters(),
                           name + ": a shot's rounds");
                    const std::span<const T> row(out.least.data() + shot * bits, bits);
                    if (requested && !converged) {
                        ++failed;
                        expect(out.written[shot] == 1U && same_bits(row, Access::handoff(*scalar)),
                               name + ": the least posterior");
                    } else {
                        expect(out.written[shot] == 0U &&
                                   std::all_of(row.begin(), row.end(), [](T value) { return value == T(kUntouched); }),
                               name + ": a row that nobody asked for");
                    }
                }
                expect(!requested || failed >= 5, name + ": shots that BP fails");
            }
        }
    }
}

// Bit 0 has the prior -0.0 and one row, whose other bit has no magnitude: its posterior is -0.0 after the first round
// and +0.0 after every later one. The first zero stays.
template <typename T>
void check_zeros() {
    const Problem problem{ldpc::PCM(2, 3, {0, 2, 4}, {0, 1, 1, 2}), ldpc::PCM(1, 3, {0, 1}, {0}), {0.5, 0.5, 0.5},
                          Rows(3, {0U, 1U})};
    const auto scalar = make_bp<T>(problem, {SerialHorizontalCheckwise});
    Access::enable(*scalar);
    scalar->update_llrs(std::vector<T>(3, -T(0)));
    scalar->decode(problem.syndromes[0]);
    const std::span<const T> least = Access::handoff(*scalar);
    expect(!scalar->last_converged() && least[0] == T(0) && std::signbit(least[0]) &&
               !std::signbit(scalar->decoding_llrs[0]),
           "the first of two zeros stays");
    for (const auto& object : ldpc_test::vector_streams<T>()) {
        const auto out = run_stream(*scalar, object, problem.syndromes, true);
        for (std::size_t shot = 0; shot < 3; ++shot) {
            expect(out.written[shot] == 1U && same_bits(std::span<const T>(out.least.data() + 3 * shot, 3), least),
                   std::string(object.name) + ": the first of two zeros stays");
        }
    }
}

template <typename T>
void check_floating() {
    const Problem small = make_problem(ldpc_test::weight_three_pcm(48, 96, 20261031U), 0.10, 200, 1U);
    const Problem paired = make_problem(paired_pcm(40, 640, 20261101U), 0.05, 60, 2U);
    const Problem circulant = make_problem(circulant_pcm(256, 1536), 0.03, 40, 3U);
    for (const auto schedule : {Flooding, SingleScanFlooding, SerialVerticalBitwise, SerialHorizontalCheckwise}) {
        const bool serial = schedule == SerialVerticalBitwise || schedule == SerialHorizontalCheckwise;
        for (const auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum}) {
            for (const auto route : {Route::Fastest, Route::Scalar, Route::NoRowObjects, Route::LayerTests}) {
                if (route == Route::LayerTests && !serial) continue;
                check_decoder<T>(small, {schedule, update, false, route});
                if (serial) check_decoder<T>(small, {schedule, update, true, route});
            }
            check_pipeline<ldpc::BpOsdDecoder, ldpc::OsdDecoder, ldpc::OsdOptions<T>, T>(small, {schedule, update});
            check_pipeline<ldpc::BpLsdDecoder, ldpc::LsdDecoder, ldpc::LsdOptions<T>, T>(small, {schedule, update});
        }
        if (!serial) continue;
        for (const auto route : {Route::Fastest, Route::NoRowObjects}) {
            check_decoder<T>(paired, {schedule, BpCheckUpdate::MinSum, false, route});
            check_decoder<T>(circulant, {schedule, BpCheckUpdate::MinSum, true, route});
        }
        for (const Problem* problem : {&small, &circulant}) {
            check_pipeline<ldpc::BpOsdDecoder, ldpc::OsdDecoder, ldpc::OsdOptions<T>, T>(
                *problem, {schedule, BpCheckUpdate::MinSum, true});
        }
    }
    check_streams<T>(small);
    check_streams<T>(circulant);
    check_zeros<T>();

    ldpc::BpOptions<T> ratios;
    ratios.schedule = Flooding;
    ratios.check_update = BpCheckUpdate::ProductSumProbabilityRatios;
    expect_refusal(
        [&] {
            ldpc::BpOsdDecoder<T>(small.pcm, as<T>(small.probs), ratios, {}, nullptr, nullptr,
                                  LlrHistoryMode::RoundMinimum);
        },
        "ProductSumProbabilityRatios");
}

}  // namespace

int main() {
    check_floating<float>();
    check_floating<double>();

    const Problem small = make_problem(ldpc_test::weight_three_pcm(48, 96, 20261103U), 0.10, 133, 4U);
    for (const auto schedule : {SerialHorizontalCheckwise, SingleScanFlooding, SerialVerticalBitwise}) {
        for (const char* backend : {"auto", "avx2", "scalar"}) {
            check_integer_pipeline<std::int8_t>(small, schedule, backend);
            check_integer_pipeline<std::int16_t>(small, schedule, backend);
        }
    }
    return ldpc_test::finish();
}
