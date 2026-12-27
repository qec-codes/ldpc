// A failed shot of a batch, and the workers that run the shots.
//
// An exception that leaves an OpenMP region ends the process, so every loop over shots catches in the region and raises
// again on the calling thread (decoders/core/detail/batch_shot_failure.hpp): the exception itself, of the lowest failed
// shot, whichever worker met it and whichever stage raised it. One worker runs without a region of its own. The rows of
// failed shots are staged within their bound. The solvers alone refuse an output that is their input.
#include "support/check.hpp"

#include "ldpc/decoders/core/batch_types.hpp"
#include "ldpc/decoders/core/detail/batch_shot_failure.hpp"
#include "ldpc/decoders/pipelines/detail/ensemble_postprocess_driver.hpp"
#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace ldpc_test;
using ldpc::detail::BatchShotFailure;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;

// An exception that only the shot itself can have made.
struct ShotFailure : std::runtime_error {
    explicit ShotFailure(int index) : std::runtime_error("shot"), shot(index) {}
    int shot;
};

// The two schedules of the loops, with the lowest failure first, last and among others. Every shot below it ran.
void the_lowest_failure_is_raised() {
    constexpr int kShots = 257;  // no multiple of a count of workers
    for (const std::set<int>& failing : std::vector<std::set<int>>{{0}, {5}, {3, 7, 11}, {kShots - 1}, {2, 13, 200}, {1, 2, 3, 4, 5, 6, 7}, {}}) {
        const int lowest = failing.empty() ? kShots : *failing.begin();
        for (const bool dynamic : {false, true}) {
            for (const int workers : {1, 2, 3, 4, 8, 16}) {
                BatchShotFailure failure;
                Bytes ran(kShots, 0);
                const auto shot = [&](int index) {
                    ldpc::detail::run_contained(failure, index, [&] {
                        at(ran, index) = 1;
                        if (failing.contains(index)) throw ShotFailure(index);
                    });
                };
                if (dynamic) {
#pragma omp parallel for schedule(dynamic, 16) num_threads(workers)
                    for (int index = 0; index < kShots; ++index) shot(index);
                } else {
#pragma omp parallel for schedule(static) num_threads(workers)
                    for (int index = 0; index < kShots; ++index) shot(index);
                }
                int raised = kShots;
                try {
                    failure.rethrow_if_failed();
                } catch (const ShotFailure& error) {
                    raised = error.shot;
                }
                expect_equal(raised, lowest, "the failure of a batch on " + std::to_string(workers) + " workers");
                expect(std::count(ran.begin(), ran.begin() + lowest, 1) == lowest, "a shot below the lowest failure did not run");
            }
        }
    }
}

int level() {
#ifdef _OPENMP
    return omp_get_level();
#else
    return 0;
#endif
}

// Runs `call` once in a region of `threads`, on its last thread, where two levels of regions may be active.
template <typename Call>
void in_a_region([[maybe_unused]] int threads, Call&& call) {
#ifdef _OPENMP
    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(2);
#pragma omp parallel num_threads(threads)
    if (omp_get_thread_num() == threads - 1) call();
    omp_set_max_active_levels(levels);
#else
    call();
#endif
}

// One worker is a plain call on the calling thread, and is worker 0 also on another thread of an outer region.
void one_worker_opens_no_region() {
    std::vector<int> calls;
    in_a_region(2, [&] {
        const int outer = level();
        const auto note = [&](int worker) { calls.push_back(worker == 0 && level() == outer); };
        ldpc::batch_detail::run_worker_team(1, note);
        ldpc::batch_detail::run_static_shots(1, 1, [&](int, int worker) { note(worker); });
        ldpc::batch_detail::run_bp_shots(1, 1U, 1, [&](int, int worker) { note(worker); });
        BatchShotFailure failure;
        ldpc::detail::run_captured_parallel_for(2U, 1, failure, [&](std::size_t, int worker) { note(worker); });
        failure.rethrow_if_failed();
    });
    expect(calls == std::vector<int>(5, 1), "one worker opened a region, or took the number of its thread");
}

// In a region of one thread, which omp_in_parallel() does not see, a batch keeps to one worker.
void a_batch_in_a_region_has_one_worker() {
    const ldpc::PCM pcm(3, 4, {0, 2, 4, 6}, {0, 1, 1, 2, 2, 3});
    const std::vector<double> priors(4, 0.05);
    Rows rows(16, Bytes(3, 0)), out;
    for (std::size_t shot = 1; shot < rows.size(); shot += 2) rows[shot][0] = 1;
    ldpc::BpOptions<double> options;
    options.max_iterations = 2;
    const auto check = [&](const char* name, auto decoder) {
        in_a_region(1, [&] {
            if constexpr (requires { decoder.batch_decode(rows, out, nullptr, 16); }) decoder.batch_decode(rows, out, nullptr, 16);
            else decoder.batch_decode(rows, out, 16);
        });
        expect_equal(decoder.batch_worker_active_workers(), 1, std::string("workers in a region of one thread, ") + name);
    };
    ldpc::OsdDecoder<double> osd(pcm);
    osd.set_channel_probs(priors);
    ldpc::LsdDecoder<double> lsd(pcm);
    lsd.set_channel_probs(priors);
    check("OSD-0", std::move(osd));
    check("LSD-0", std::move(lsd));
    check("BP", ldpc::BpDecoder<double>(pcm, priors, 2));
    check("BP+OSD-0", ldpc::BpOsdDecoder<double>(pcm, priors, options));
    check("BP+LSD-0", ldpc::BpLsdDecoder<double>(pcm, priors, options));
}

// A stage with fewer workers than the call keeps the team of the call, whose threads stay the same round after round.
void a_narrow_stage_keeps_the_team() {
#if defined(_OPENMP) && defined(__linux__)
    std::set<long> threads;
    for (int round = 0; round < 40; ++round) {
        ldpc::batch_detail::open_worker_team(4, [&] {
#pragma omp critical
            threads.insert(static_cast<long>(syscall(SYS_gettid)));
        });
        std::vector<int> worker_of(7, -1), calls(7, 0);
        BatchShotFailure failure;
        ldpc::detail::run_captured_parallel_for(7U, 2, failure, [&](std::size_t index, int worker) {
            worker_of[index] = worker;
            ++calls[index];
        }, 4);
        failure.rethrow_if_failed();
        expect(worker_of == std::vector<int>{0, 0, 0, 0, 1, 1, 1} && calls == std::vector<int>(7, 1), "a narrow stage gives its items to other workers");
    }
    expect_equal(threads.size(), std::size_t{4}, "threads of the call's team");
#endif
}

// The first stage of a batch in two: `shot` says whether a shot fails, and may raise; `repair` sees what is staged.
struct Stage {
    Bytes failed, ran;
    std::vector<std::size_t> shots;
    std::vector<float> rows;

    explicit Stage(std::size_t count) : failed(count, 0), ran(count, 0) {}
    template <typename Shot, typename Repair>
    void run(int workers, std::size_t bound, Shot&& shot, Repair&& repair) {
        BatchShotFailure failure;
        ldpc::detail::run_stage_one_chunks(failed.size(), 1, workers, failure, failed, shots, rows, [&](std::size_t index, std::size_t local, int, float* staging) {
            ran[local] = 1;
            if (!shot(index)) return;
            failed[index] = 1;
            staging[local] = 1.0F;
        }, bound, repair);
    }
};

void stages() {
    constexpr std::size_t kForty = 40 * sizeof(float), kNoBound = std::numeric_limits<std::size_t>::max();
    for (const int workers : {1, 8}) {
        // The lowest failed shot wins, whether its repair or the first stage raised: with the rows of 40 shots staged shot 10
        // is repaired before shot 100 runs, and without a bound only the failure of shot 100 has it repaired.
        const std::vector<std::tuple<std::size_t, const char*, std::size_t>> cases{{10, "repair", kForty}, {150, "stage one", kForty}, {10, "repair", kNoBound}};
        for (const auto& [bad, expected, bound] : cases) {
            Stage stage(600);
            const auto shot = [](std::size_t index) { return index == 100 ? throw std::runtime_error("stage one") : true; };
            const auto repair = [&stage, bad = bad] {
                if (std::count(stage.shots.begin(), stage.shots.end(), bad)) throw std::runtime_error("repair");
            };
            const std::size_t rows = bound;
            expect_equal(refusal([&] { stage.run(workers, rows, shot, repair); }), std::string(expected), "the failure of a batch in two stages");
        }
        // A bound of 40 rows gives chunks of 40 shots, whose 30 failures are repaired before the next chunk's pass it.
        Stage bounded(600);
        std::size_t most = 0, repaired = 0;
        bounded.run(workers, kForty, [](std::size_t shot) { return shot % 4 != 0; }, [&] {
            most = std::max(most, bounded.rows.size());
            repaired += bounded.shots.size();
        });
        expect(std::count(bounded.ran.begin(), bounded.ran.end(), 1) == 40 && most <= 40 && repaired + bounded.shots.size() == 450, "the chunks of a bound of 40 rows");
        // The block of the staged rows is reserved once: 20 failures of the first chunk and 15 of the second stay in place.
        Stage kept(80);
        const float* first = nullptr;
        std::size_t capacity = 0;
        kept.run(workers, kForty, [&](std::size_t shot) {
            if (shot == 40) {
                first = kept.rows.data();
                capacity = kept.rows.capacity();
            }
            return shot % 40 < (shot < 40 ? 20U : 15U);
        }, [] {});
        expect(kept.rows.size() == 35 && kept.rows.capacity() <= 40 && capacity == kept.rows.capacity() && first == kept.rows.data(), "the block of staged rows moves");
    }
}

// H = [[1]] with the syndrome 1: sizing the output first would clear the syndrome, and a wrong answer would come back.
void solvers_refuse_their_input_as_output() {
    const ldpc::PCM pcm(1, 1, {0, 1}, {0});
    const auto check = [&](auto decoder) {
        decoder.set_channel_probs({0.1});
        decoder.set_logical_observables(pcm, false);
        Rows rows{{1}};
        expect_refusal([&] { decoder.batch_decode(rows, rows, 1); }, "must not alias");
        expect_refusal([&] { decoder.batch_decode_logical(rows, rows, 1); }, "must not alias");
        expect(rows == Rows{{1}}, "a refused call changed its input");
    };
    check(ldpc::OsdDecoder<double>(pcm));
    check(ldpc::LsdDecoder<double>(pcm));
}

}  // namespace

int main() {
    solvers_refuse_their_input_as_output();
    the_lowest_failure_is_raised();
    one_worker_opens_no_region();
    a_narrow_stage_keeps_the_team();
    a_batch_in_a_region_has_one_worker();
    stages();
    return finish();
}
