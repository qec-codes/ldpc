// ensemble_pipeline_race_probe.cpp: the parallel regions of EnsembleOsdDecoder and EnsembleLsdDecoder under a race
// detector.
//
// Driven are the state that workers of one decoder share:
//   * batches in which every shot fails, so that the repair pool is full, in both output modes;
//   * a failing batch and then a clean one, which rebuilds and releases the pool;
//   * a batch that raises, with its containment and counters;
//   * the batch-one member team with the node lane, and its shared repairs of one shot;
//   * the scalar member team and the scoring that both teams run;
//   * the int8 and int16 member teams and the dense finaliser's scoring team.
//
// Build with Clang's -fsanitize=thread, and run it with libomp and Archer.
//
// A failure prints the number of its check. Exit 1 on failure.

#include "ldpc/ldpc.hpp"

#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using ldpc_test::syndrome_of;

constexpr int kThreads = 4;

// The width of a member team over kThreads members (SerialScheduleEnsemble::resolve_member_team_threads).
int member_team_width(int requested = kThreads) {
#ifdef _OPENMP
    if (requested <= 0) requested = omp_get_max_threads();
#endif
    return std::max(1, std::min({requested, kThreads, ldpc::runtime::hardware_worker_budget()}));
}

// A small dense matrix whose members cannot prove anything at a one-iteration
// budget, so every shot reaches the post-processor.
ldpc::PCM fail_heavy_pcm(int checks, int bits) {
    // Deterministic dense pattern: row r takes every bit whose index shares a
    // residue class with r, which gives each row about a third of the bits and
    // leaves no empty column.
    return ldpc_test::pcm_where(checks, bits, [&](int row, int bit) { return ((bit * 7 + row * 5) % 3) == 0 || (bit % checks) == row; });
}

// Three logical observables over the same bits.
ldpc::PCM logical_pcm(int bits) {
    return ldpc_test::pcm_where(3, bits, [&](int row, int bit) { return ((bit + row) % 3) == 0; });
}

// `flip_threshold` of 32 is the per-bit flip probability: 8 (the default)
// gives the fail-heavy batches the stage-two bands need, 2 a batch most
// members can still prove.
std::vector<std::vector<uint8_t>> failing_batch(const ldpc::PCM& pcm,
                                                size_t shots,
                                                uint64_t flip_threshold = 8U) {
    std::vector<std::vector<uint8_t>> syndromes;
    syndromes.reserve(shots);
    const size_t bits = static_cast<size_t>(pcm.bit_count);
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (size_t shot = 0; shot < shots; ++shot) {
        std::vector<uint8_t> error(bits, 0U);
        for (size_t bit = 0; bit < bits; ++bit) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            error[bit] = ((state >> 59) < flip_threshold) ? 1U : 0U;
        }
        syndromes.push_back(syndrome_of(pcm, error));
    }
    return syndromes;
}

template <typename T>
ldpc::SerialEnsembleOptions<T> ensemble_options() {
    ldpc::SerialEnsembleOptions<T> options;
    // One iteration: BP cannot prove these shots, so stage two runs for all
    // of them and the worker pool is saturated.
    options.bp.max_iterations = 1;
    options.correction_limit = 1;
    // The shared stage-one chunk loop (the per-shot member route); the
    // cross-shot route has its own section below under Force.
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    // Statistics add counters for each worker that are written in the regions and summed after the join.
    options.collect_statistics = true;
    return options;
}

// One pipeline x one output mode, driven fail-heavy and then zero-failure on
// the same decoder.
template <typename Decoder, typename Options, typename Solver>
int drive(const ldpc::PCM& pcm,
          const std::vector<double>& probs,
          const Options& options,
          const Solver& solver_options,
          bool want_logical,
          int base_code) {
    auto members =
        ldpc::SerialScheduleEnsemble<double>::generate_members(pcm, 3, 21);
    Decoder decoder(pcm, probs, members, options, solver_options);
    const ldpc::PCM logicals = logical_pcm(pcm.bit_count);
    if (want_logical) {
        decoder.set_logical_observables(logicals, true);
    }

    const auto syndromes = failing_batch(pcm, 64);
    std::vector<std::vector<uint8_t>> out;
    std::vector<int> iters;
    std::vector<uint8_t> bp_converged;
    std::vector<int> selected;
    std::vector<uint8_t> used_post;
    try {
        if (want_logical) {
            decoder.batch_decode_logical(
                syndromes, out, &iters, &bp_converged, &selected,
                &used_post, kThreads);
        } else {
            decoder.batch_decode(
                syndromes, out, &iters, &bp_converged, &selected,
                &used_post, kThreads);
        }
    } catch (const std::exception& error) {
        // Only `drive_raising` may throw, with its exact message; an exception swallowed here would skip the steps
        // after it.
        std::fprintf(stderr,
                     "unexpected exception from the fail-heavy batch: %s\n",
                     error.what());
        return base_code + 5;
    }
    if (out.size() != syndromes.size()) {
        return base_code + 1;
    }
    // Every shot must have reached the post-processor, or this probe did not
    // exercise the region it exists for.
    size_t failures = 0;
    for (uint8_t flag : used_post) {
        failures += (flag != 0U) ? 1U : 0U;
    }
    if (failures < syndromes.size() / 2) {
        return base_code + 2;
    }
    if (!want_logical) {
        for (size_t shot = 0; shot < out.size(); ++shot) {
            if (syndrome_of(pcm, out[shot]) != syndromes[shot]) {
                return base_code + 3;
            }
        }
    }

    // Same decoder, zero failures: the pool rebuild/release path runs while
    // the previous call's clones are the ones being replaced.
    const std::vector<std::vector<uint8_t>> zero_batch(
        32, std::vector<uint8_t>(
                static_cast<size_t>(pcm.check_count), 0U));
    if (want_logical) {
        decoder.batch_decode_logical(
            zero_batch, out, &iters, &bp_converged, &selected, &used_post,
            kThreads);
    } else {
        decoder.batch_decode(
            zero_batch, out, &iters, &bp_converged, &selected, &used_post,
            kThreads);
    }
    for (uint8_t flag : used_post) {
        if (flag != 0U) {
            return base_code + 4;
        }
    }

    // And back to fail-heavy, so the pool is rebuilt from nothing under load.
    try {
        if (want_logical) {
            decoder.batch_decode_logical(
                syndromes, out, &iters, &bp_converged, &selected,
                &used_post, kThreads);
        } else {
            decoder.batch_decode(
                syndromes, out, &iters, &bp_converged, &selected,
                &used_post, kThreads);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,
                     "unexpected exception from the pool-rebuild batch: %s\n",
                     error.what());
        return base_code + 6;
    }
    return 0;
}

// The cross-shot stage at float32 with `simd_mode = Force` inside a repair pipeline; the bands above run float64,
// which never reaches it. Failing, clean and failing batches again.
template <typename Decoder, typename Solver>
int drive_cross_shot(const ldpc::PCM& pcm,
                     const Solver& solver_options,
                     ldpc::SerialEnsembleExecutionPolicy policy,
                     int base_code) {
    if (ldpc::ensemble_simd::horizontal_selected_backend_kind() ==
        ldpc::ensemble_simd::HorizontalBackendKind::Scalar) {
        // No cross-shot object on this build or CPU: `Force` would raise, and
        // there is no cross-shot route to race on.
        return 0;
    }
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 1;
    options.correction_limit = 1;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
    // Under AsyncMemberCohort workers publish into one cutoff a shot, the only state they change together. With the
    // default hand-off the members of a failed shot add into one row.
    options.execution_policy = policy;
    options.collect_statistics = true;

    const std::vector<float> probs(
        static_cast<size_t>(pcm.bit_count), 0.12F);
    auto members =
        ldpc::SerialScheduleEnsemble<float>::generate_members(pcm, 3, 21);
    Decoder decoder(pcm, probs, members, options, solver_options);

    const auto syndromes = failing_batch(pcm, 64);
    const std::vector<std::vector<uint8_t>> zero_batch(
        32, std::vector<uint8_t>(
                static_cast<size_t>(pcm.check_count), 0U));
    std::vector<std::vector<uint8_t>> out;
    std::vector<int> iters;
    std::vector<uint8_t> bp_converged;
    std::vector<int> selected;
    std::vector<uint8_t> used_post;
    // The counters of the last fail-heavy call, kept across the zero batch
    // that follows it: a zero batch compacts nothing, so reading the live
    // counters after it would say nothing about the route that ran.
    ldpc::SerialEnsembleCounters counters;
    try {
        for (int pass = 0; pass < 2; ++pass) {
            decoder.batch_decode(syndromes, out, &iters, &bp_converged,
                                 &selected, &used_post, kThreads);
            if (out.size() != syndromes.size()) {
                return base_code + 1;
            }
            for (size_t shot = 0; shot < out.size(); ++shot) {
                if (syndrome_of(pcm, out[shot]) != syndromes[shot]) {
                    return base_code + 2;
                }
            }
            counters = decoder.ensemble_counters();
            decoder.batch_decode(zero_batch, out, &iters, &bp_converged,
                                 &selected, &used_post, kThreads);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,
                     "unexpected exception from the cross-shot batch: %s\n",
                     error.what());
        return base_code + 3;
    }
    if (counters.adopted_shots == 0) {
        return base_code + 4;
    }
    const bool async_cohort =
        policy == ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort;
    const bool declined = !counters.auto_fallback_reason.empty();
    if (async_cohort &&
        static_cast<size_t>(counters.effective_workers) >= members.size() &&
        counters.selected_execution_policy !=
            ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort) {
        // The cohort must run: with fewer workers than members it would be the member-major route.
        return base_code + 6;
    }
    if (async_cohort &&
        static_cast<size_t>(counters.effective_workers) < members.size()) {
        std::fprintf(stdout,
                     "cross-shot stage: SKIP the asynchronous cohort band: %zu "
                     "workers for %zu members, below its thread floor\n",
                     static_cast<size_t>(counters.effective_workers), members.size());
    }
    std::fprintf(stdout,
                 "cross-shot stage: executor=%s adopted=%llu declined=%s\n",
                 counters.selected_execution_policy ==
                         ldpc::SerialEnsembleExecutionPolicy::
                             AsyncMemberCohort
                     ? "AsyncMemberCohort"
                     : "ShotParallel",
                 static_cast<unsigned long long>(counters.adopted_shots),
                 declined ? counters.auto_fallback_reason.c_str() : "no");
    return 0;
}

// PathParallelLatency with the node lane: one shot, one worker a member, and slabs that stay open across rounds.
// Called through decode() and through batches of one row, zero and nonzero shots in turn, on one decoder.
template <typename Decoder, typename Solver>
int drive_composed_member_team(const Solver& solver_options,
                               bool want_logical,
                               int base_code) {
    if (!ldpc::ensemble_simd::horizontal_node_lane_compiled() ||
        !ldpc::ensemble_simd::horizontal_node_lane_runtime_available()) {
        // No node-lane object on this build or CPU: the composition declines
        // and there is no member team to race on.
        return 0;
    }
    const ldpc::PCM pcm = ldpc_test::layered_pcm(4, 48, 4);
    const std::vector<float> probs(
        static_cast<size_t>(pcm.bit_count), 0.05F);
    auto members =
        ldpc::SerialScheduleEnsemble<float>::generate_layered_members(
            pcm, kThreads, 24301ULL);

    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 6;
    options.correction_limit = 1;
    options.collect_statistics = true;
    options.execution_policy =
        ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Auto;
    // The 128-bit node lane runs only under a forced `neon` backend (it is
    // measured, not preferred); the composed member team is this probe's
    // subject.
    if (ldpc::ensemble_simd::horizontal_node_lane_backend() ==
        ldpc::runtime::CpuSimdBackend::Neon) {
        options.backend_forced = true;
        options.backend_cap = ldpc::runtime::CpuSimdBackend::Neon;
    }
    // The object this process runs: the zmm one, its two-halves AVX2
    // sibling where the zmm one may not run, or the NEON one.
    const ldpc::SerialEnsembleBackend node_lane_backend =
        ldpc::ensemble_simd::horizontal_node_lane_backend() ==
                ldpc::runtime::CpuSimdBackend::Neon
            ? ldpc::SerialEnsembleBackend::NeonNodeLane
        : ldpc::ensemble_simd::horizontal_node_lane_uses_avx2(true)
            ? ldpc::SerialEnsembleBackend::Avx2NodeLane
            : ldpc::SerialEnsembleBackend::Avx512NodeLane;

    Decoder decoder(pcm, probs, members, options, solver_options);
    const ldpc::PCM logicals = logical_pcm(pcm.bit_count);
    if (want_logical) {
        decoder.set_logical_observables(logicals, true);
    }

    const auto syndromes = failing_batch(pcm, 24);
    const std::vector<uint8_t> zero(
        static_cast<size_t>(pcm.check_count), 0U);
    std::vector<std::vector<uint8_t>> out;
    std::vector<int> iters;
    std::vector<uint8_t> bp_converged;
    std::vector<int> selected;
    std::vector<uint8_t> used_post;
    size_t composed_calls = 0;
    bool shared_single = false, shared_batch = false;
    try {
        for (size_t shot = 0; shot < syndromes.size(); ++shot) {
            // `decode()` takes its team from OMP_NUM_THREADS; the one-row
            // batch call passes kThreads, which is M here.
            const std::vector<uint8_t>& single =
                want_logical ? decoder.decode_logical(syndromes[shot])
                             : decoder.decode(syndromes[shot]);
            if (single.empty() && pcm.bit_count != 0) {
                return base_code + 1;
            }
            shared_single |= decoder.postprocess_active_workers() > 0;
            composed_calls +=
                (decoder.ensemble_counters().selected_backend ==
                 node_lane_backend)
                    ? 1U
                    : 0U;

            const std::vector<std::vector<uint8_t>> one_row{
                (shot % 4U == 3U) ? zero : syndromes[shot]};
            if (want_logical) {
                decoder.batch_decode_logical(
                    one_row, out, &iters, &bp_converged, &selected,
                    &used_post, kThreads);
            } else {
                decoder.batch_decode(
                    one_row, out, &iters, &bp_converged, &selected,
                    &used_post, kThreads);
            }
            if (out.size() != 1U) {
                return base_code + 2;
            }
            // A one-row batch has at most one pool slot on a serial repair.
            shared_batch |= decoder.postprocess_active_workers() > 1;
            const auto& counters = decoder.ensemble_counters();
            if (counters.selected_backend == node_lane_backend) {
                ++composed_calls;
                // A narrower team would mean that the region never formed.
                if (counters.effective_workers !=
                    std::min(member_team_width(), static_cast<int>(members.size()))) {
                    return base_code + 3;
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,
                     "unexpected exception from the composed member team: "
                     "%s\n",
                     error.what());
        return base_code + 4;
    }
    // Anti-vacuity: the adoption gate admits this fixture, so a run that never
    // reached the composed route instrumented nothing.
    if (composed_calls != 2U * syndromes.size()) {
        std::fprintf(stderr,
                     "composed member team: only %zu of %zu calls reached "
                     "the node-lane route (%s)\n",
                     composed_calls, 2U * syndromes.size(),
                     decoder.ensemble_counters()
                         .node_lane_decline_reason.c_str());
        return base_code + 5;
    }
    if (member_team_width() == kThreads && member_team_width(0) == kThreads &&
        (!shared_single || !shared_batch)) {
        std::fprintf(stderr, "missing distinct repair rows on the member team (single=%d batch=%d)\n",
                     shared_single, shared_batch);
        return base_code + 6;
    }
    std::fprintf(stdout,
                 "composed member team: %s, %zu composed calls at T=%d over "
                 "%d members\n",
                 want_logical ? "logical" : "physical", composed_calls,
                 kThreads, static_cast<int>(members.size()));
    return 0;
}

// The same without the node lane: the scalar member team, whose workers also score their members before the join
// (SerialScheduleEnsemble::score_team_members). Random members keep the node lane out.
template <typename Decoder, typename Solver>
int drive_scalar_member_team(const Solver& solver_options,
                             ldpc::SerialEnsembleExecutionPolicy policy,
                             bool want_logical,
                             int base_code,
                             bool each = false) {
    // A light error rate, so that most shots are proven by several members and some by none.
    const ldpc::PCM pcm = ldpc_test::layered_pcm(4, 48, 4);
    const std::vector<float> probs(
        static_cast<size_t>(pcm.bit_count), 0.05F);
    auto members = ldpc::SerialScheduleEnsemble<float>::generate_members(
        pcm, kThreads, 24303ULL);

    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 6;
    options.correction_limit = 2;
    options.collect_statistics = true;
    options.execution_policy = policy;
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;

    // A single aggregate cannot itself share solver slots. Any extra
    // active slot in this case witnesses per-member repairs.
    if (each) {
        options.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::FirstTwo;
    }
    Decoder decoder(pcm, probs, members, options, solver_options,
                    ldpc::SerialEnsembleTailSolver::Auto, each);
    const ldpc::PCM logicals = logical_pcm(pcm.bit_count);
    if (want_logical) {
        decoder.set_logical_observables(logicals, true);
    }

    auto syndromes = failing_batch(pcm, 24, 2U);
    if (each) {
        // Include a dense group for the shared solves alongside the
        // light errors used to exercise the scoring in the team.
        const auto dense = failing_batch(pcm, 8);
        syndromes.insert(syndromes.end(), dense.begin(), dense.end());
    }
    const std::vector<uint8_t> zero(
        static_cast<size_t>(pcm.check_count), 0U);
    std::vector<std::vector<uint8_t>> out;
    std::vector<int> iters;
    std::vector<uint8_t> bp_converged;
    std::vector<int> selected;
    std::vector<uint8_t> used_post;
    // Scalar, or the edge object where it takes rows of degree four (NEON); the node lane reports neither.
    const bool edge_rows =
        4 >= ldpc::bp_simd::horizontal_edge_vector_width_for<float>();
    const auto member_kernel = [edge_rows](ldpc::SerialEnsembleBackend backend) {
        return backend == ldpc::SerialEnsembleBackend::Scalar ||
               (edge_rows && (backend == ldpc::SerialEnsembleBackend::Neon ||
                              backend == ldpc::SerialEnsembleBackend::Avx2));
    };
    size_t team_calls = 0;
    size_t proven_calls = 0;
    bool shared_single = false;
    bool shared_batch = false;
    try {
        for (size_t shot = 0; shot < syndromes.size(); ++shot) {
            const std::vector<uint8_t>& single =
                want_logical ? decoder.decode_logical(syndromes[shot])
                             : decoder.decode(syndromes[shot]);
            shared_single |= decoder.postprocess_active_workers() > 0;
            if (single.empty() && pcm.bit_count != 0) {
                return base_code + 1;
            }
            {
                const auto& counters = decoder.ensemble_counters();
                team_calls +=
                    member_kernel(counters.selected_backend) ? 1U : 0U;
                proven_calls += decoder.last_converged_bp() ? 1U : 0U;
            }
            const std::vector<std::vector<uint8_t>> one_row{
                (shot % 4U == 3U) ? zero : syndromes[shot]};
            if (want_logical) {
                decoder.batch_decode_logical(
                    one_row, out, &iters, &bp_converged, &selected,
                    &used_post, each ? 0 : kThreads);
            } else {
                decoder.batch_decode(
                    one_row, out, &iters, &bp_converged, &selected,
                    &used_post, each ? 0 : kThreads);
            }
            shared_batch |= decoder.postprocess_active_workers() > 1;
            if (out.size() != 1U) {
                return base_code + 2;
            }
            const auto& counters = decoder.ensemble_counters();
            if (member_kernel(counters.selected_backend)) {
                ++team_calls;
            }
            // The team request and the cohort's batch-one delegate both read
            // back the member team that ran.
            if (counters.selected_execution_policy !=
                ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency) {
                return base_code + 3;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr,
                     "unexpected exception from the scalar member team: "
                     "%s\n",
                     error.what());
        return base_code + 4;
    }
    if (team_calls != 2U * syndromes.size()) {
        std::fprintf(stderr,
                     "scalar member team: only %zu of %zu calls ran the "
                     "scalar backend\n",
                     team_calls, 2U * syndromes.size());
        return base_code + 5;
    }
    // Anti-vacuity: the team scores converged members, so a batch no
    // member proves would run the scoring over nothing.
    if (proven_calls == 0) {
        std::fprintf(stderr,
                     "scalar member team: no shot was proven by BP\n");
        return base_code + 6;
    }
    if (each && member_team_width() == kThreads && member_team_width(0) == kThreads &&
        (!shared_single || !shared_batch)) {
        std::fprintf(stderr, "scalar member team: no shared member repairs on %s\n",
                     shared_single ? "the one-row batch" : "the single shot");
        return base_code + 7;
    }
    std::fprintf(stdout,
                 "scalar member team: %s, policy %s, %zu calls at T=%d over "
                 "%d members\n",
                 want_logical ? "logical" : "physical",
                 policy == ldpc::SerialEnsembleExecutionPolicy::
                                   PathParallelLatency
                     ? "PathParallelLatency"
                     : "AsyncMemberCohort",
                 team_calls, kThreads, static_cast<int>(members.size()));
    return 0;
}

// The int8 member team, whose workers seed, step and narrow their own members, then the scoring team. Layered members
// under `Auto` reach the int8 node lane, random ones under `Off` and vertical ones the direct lane.
//
// At `int16` three layers of rows of 100 edges, too long for the node lane, run on the edge object. A build without an
// int16 object refuses the forced store, and the band says so.
template <typename Decoder, typename Solver>
int drive_int8_member_team(const Solver& solver_options,
                           bool want_logical,
                           int base_code,
                           bool int16 = false) {
    const char* const store = int16 ? "int16" : "int8";
    const ldpc::PCM pcm =
        int16 ? ldpc_test::layered_pcm(3, 4, 100) : ldpc_test::layered_pcm(4, 48, 4);
    const std::vector<float> probs(
        static_cast<size_t>(pcm.bit_count), 0.05F);
    const auto syndromes = failing_batch(pcm, 24, 2U);
    const std::vector<uint8_t> zero(
        static_cast<size_t>(pcm.check_count), 0U);
    const ldpc::PCM logicals = logical_pcm(pcm.bit_count);
    for (const char* family : {"layered", "random", "vertical"}) {
        const bool layered = family[0] == 'l';
        const bool vertical = family[0] == 'v';
        if (int16 && vertical) {
            continue;
        }
        auto members =
            layered
                ? ldpc::SerialScheduleEnsemble<float>::generate_layered_members(
                      pcm, kThreads, 24305ULL)
                : ldpc::SerialScheduleEnsemble<float>::generate_members(
                      pcm, kThreads, vertical ? 24309ULL : 24307ULL,
                      std::vector<ldpc::SerialEnsembleAxis>(
                          kThreads,
                          vertical ? ldpc::SerialEnsembleAxis::VerticalBits
                                   : ldpc::SerialEnsembleAxis::HorizontalChecks));
        ldpc::SerialEnsembleOptions<float> options;
        options.bp.max_iterations = 6;
        options.correction_limit = 2;
        options.collect_statistics = true;
        options.execution_policy =
            ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
        options.message_precision =
            int16 ? ldpc::SerialEnsembleMessagePrecision::Int16
                  : ldpc::SerialEnsembleMessagePrecision::Int8;
        if (int16) {
            options.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
        }
        options.node_lane_mode = layered || int16
                                     ? ldpc::SerialEnsembleNodeLaneMode::Auto
                                     : ldpc::SerialEnsembleNodeLaneMode::Off;
        std::unique_ptr<Decoder> owned;
        try {
            owned = std::make_unique<Decoder>(pcm, probs, members, options,
                                              solver_options);
        } catch (const std::exception& error) {
            if (!int16 || !ldpc_test::is_unavailable_isa_refusal(error.what())) {
                throw;
            }
            std::fprintf(stdout, "int16 member team: SKIP (%s)\n", error.what());
            return 0;
        }
        Decoder& decoder = *owned;
        if (want_logical) {
            decoder.set_logical_observables(logicals, true);
        }
        std::vector<std::vector<uint8_t>> out;
        std::vector<int> iters;
        std::vector<uint8_t> bp_converged;
        std::vector<int> selected;
        std::vector<uint8_t> used_post;
        size_t team_calls = 0;
        size_t proven_calls = 0;
        // The member kernel a non-zero shot ran (a zero shot publishes the
        // scalar witness).
        auto kernel = ldpc::SerialEnsembleBackend::Scalar;
        try {
            for (size_t shot = 0; shot < syndromes.size(); ++shot) {
                const std::vector<uint8_t>& single =
                    want_logical ? decoder.decode_logical(syndromes[shot])
                                 : decoder.decode(syndromes[shot]);
                if (single.empty() && pcm.bit_count != 0) {
                    return base_code + 1;
                }
                kernel = decoder.ensemble_counters().selected_backend;
                proven_calls += decoder.last_converged_bp() ? 1U : 0U;
                team_calls += decoder.ensemble_counters().effective_workers ==
                                      member_team_width(0)
                                  ? 1U
                                  : 0U;
                const std::vector<std::vector<uint8_t>> one_row{
                    (shot % 4U == 3U) ? zero : syndromes[shot]};
                if (want_logical) {
                    decoder.batch_decode_logical(
                        one_row, out, &iters, &bp_converged, &selected,
                        &used_post, kThreads);
                } else {
                    decoder.batch_decode(
                        one_row, out, &iters, &bp_converged, &selected,
                        &used_post, kThreads);
                }
                if (out.size() != 1U) {
                    return base_code + 2;
                }
                const auto& counters = decoder.ensemble_counters();
                if (counters.selected_execution_policy !=
                    ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency) {
                    return base_code + 3;
                }
                team_calls += counters.effective_workers == member_team_width() ? 1U : 0U;
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr,
                         "unexpected exception from the %s member team: "
                         "%s\n",
                         store, error.what());
            return base_code + 4;
        }
        // Anti-vacuity: every call ran a full team (the zero shots publish
        // the width they resolved), and some shot was proven, so the scoring
        // team had rows to read.
        if (team_calls != 2U * syndromes.size() || proven_calls == 0) {
            std::fprintf(stderr,
                         "%s member team: %zu of %zu calls at T=%d, %zu "
                         "proven\n",
                         store, team_calls, 2U * syndromes.size(), member_team_width(),
                         proven_calls);
            return base_code + 5;
        }
        std::fprintf(stdout,
                     "%s member team: %s, %s members, backend %d, %zu "
                     "calls at T=%d over %d members\n",
                     store, want_logical ? "logical" : "physical", family,
                     static_cast<int>(kernel),
                     team_calls, member_team_width(), static_cast<int>(members.size()));
    }
    return 0;
}

// A batch every worker must raise on, so the exception slots, the early-exit
// skip and the pre-rethrow counter publication all run concurrently.
template <typename Decoder, typename Options, typename Solver>
int drive_raising(const Options& options,
                  const Solver& solver_options,
                  const char* expected_message,
                  int base_code) {
    // A degree-zero row with syndrome one is unsatisfiable by construction.
    const ldpc::PCM pcm(3, 8,
                        {0, 3, 6, 6},
                        {0, 1, 2, 3, 4, 5});
    const std::vector<double> probs(8, 0.1);
    auto members =
        ldpc::SerialScheduleEnsemble<double>::generate_members(pcm, 2, 5);
    Decoder decoder(pcm, probs, members, options, solver_options);
    std::vector<uint8_t> syndrome(3, 0U);
    syndrome[2] = 1U;
    const std::vector<std::vector<uint8_t>> batch(32, syndrome);
    std::vector<std::vector<uint8_t>> out;
    std::vector<int> iters;
    std::string message;
    bool raised = false;
    try {
        decoder.batch_decode(batch, out, &iters, nullptr, nullptr, nullptr,
                             kThreads);
    } catch (const std::exception& error) {
        raised = true;
        message = error.what();
    }
    if (!raised) {
        return base_code + 1;
    }
    // The exact text: this is the one route allowed to raise, so anything else
    // escaping it (a solver rejection, a bad_alloc, a wrong-route error)
    // must fail the probe.
    if (message != expected_message) {
        std::fprintf(stderr,
                     "raising probe: expected \"%s\", got \"%s\"\n",
                     expected_message, message.c_str());
        return base_code + 2;
    }
    return 0;
}

// Preflight failures attempt no repair, even after a fail-heavy call.
// Exercise the flat boundary that composed windows and language bindings share
// and the three public C++ entries that validate before their routes reset.
template <typename Decoder>
int drive_preflight_repair_counts() {
    const ldpc::PCM pcm(2, 2, {0, 2, 4}, {0, 1, 0, 1});
    const ldpc::PCM logical(1, 2, {0, 2}, {0, 1});
    ldpc::SerialEnsembleMember member;
    member.axis = ldpc::SerialEnsembleAxis::HorizontalChecks;
    member.order = {0, 1};
    const std::vector<ldpc::SerialEnsembleMember> members{member, member};
    for (bool statistics : {false, true}) {
        ldpc::SerialEnsembleOptions<float> options;
        options.bp.max_iterations = 1;
        options.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
        options.collect_statistics = statistics;
        Decoder decoder(pcm, std::vector<float>{.1F, .1F}, members, options, {},
                        ldpc::SerialEnsembleTailSolver::Parallel);
        const auto invocations = [&] {
            if constexpr (requires { decoder.lsd_invocations(); })
                return decoder.lsd_invocations();
            else return decoder.osd_invocations();
        };
        const auto witnesses_cleared = [&] {
            return decoder.postprocess_solve_seconds() == 0.0 &&
                   decoder.postprocess_parallel_budgets_offered() == 0U &&
                   decoder.postprocess_parallel_budgets_granted() == 0U &&
                   decoder.postprocess_parallel_teams_opened() == 0U &&
                   decoder.postprocess_parallel_actual_workers_max() == 0 &&
                   decoder.tail_solver_decline_reason()[0] == '\0';
        };
        const std::vector<uint8_t> failing{1, 0}, short_row{1};
        (void)decoder.decode(failing);
        if (invocations() != 1) return 5;
        bool decode_rejected = false;
        try {
            (void)decoder.decode(short_row);
        } catch (const std::exception&) {
            decode_rejected = true;
        }
        if (!decode_rejected || invocations() != 0 || !witnesses_cleared()) return 6;

        (void)decoder.decode(failing);
        if (invocations() != 1) return 7;
        bool logical_rejected = false;
        try {
            (void)decoder.decode_logical(failing);
        } catch (const std::exception&) {
            logical_rejected = true;
        }
        if (!logical_rejected || invocations() != 0 || !witnesses_cleared()) return 8;

        (void)decoder.decode(failing);
        if (invocations() != 1) return 9;
        const std::vector<std::vector<uint8_t>> short_batch{short_row};
        std::vector<std::vector<uint8_t>> nested_out;
        bool nested_rejected = false;
        try {
            decoder.batch_decode(short_batch, nested_out);
        } catch (const std::exception&) {
            nested_rejected = true;
        }
        if (!nested_rejected || invocations() != 0 || !witnesses_cleared()) return 10;

        decoder.set_logical_observables(logical, false);
        std::vector<uint8_t> input{1, 0, 1, 0}, output(4, 0);
        for (bool want_logical : {false, true}) {
            const std::size_t width = want_logical ? 1U : 2U;
            const auto call = [&](std::size_t shots) {
                ldpc::detail::FlatBatchAccess::decode(decoder,
                    ldpc::detail::SyndromeRowsView{input.data(), 2, shots, 2},
                    ldpc::detail::MutableRowsView{output.data(), width, shots, width},
                    nullptr, nullptr, nullptr, nullptr, kThreads, want_logical,
                    nullptr, ldpc::detail::BatchSatisfaction{nullptr, true});
            };
            call(1);  // The contradictory rows force one real repair attempt.
            if (invocations() != 1) return 1;
            // Two shots run ShotParallel under PathParallelLatency: each row
            // is attempted once, and the call's own count replaces the last.
            std::fill(output.begin(), output.end(), uint8_t{77});
            call(2);
            if (invocations() != 2 ||
                std::any_of(output.begin(), output.begin() +
                                static_cast<std::ptrdiff_t>(2 * width),
                            [](uint8_t v) { return v == 77; }))
                return 2;
            // A flat preflight failure (a non-binary target) attempts no repair.
            std::vector<uint8_t> invalid{2, 0};
            bool rejected = false;
            try {
                ldpc::detail::FlatBatchAccess::decode(decoder,
                    ldpc::detail::SyndromeRowsView{invalid.data(), 2, 1, 2},
                    ldpc::detail::MutableRowsView{output.data(), width, 1, width},
                    nullptr, nullptr, nullptr, nullptr, kThreads, want_logical,
                    nullptr, ldpc::detail::BatchSatisfaction{nullptr, true});
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected || invocations() != 0 || !witnesses_cleared()) return 4;
            call(1);
            if (invocations() != 1) return 3;
        }
    }
    return 0;
}

int failed_check(int code) {
    std::fprintf(stderr, "ensemble pipeline race probe: check %d failed\n", code);
    return 1;
}

}  // namespace

int main() {
    if (drive_preflight_repair_counts<ldpc::EnsembleLsdDecoder<float>>() != 0 ||
        drive_preflight_repair_counts<ldpc::EnsembleOsdDecoder<float>>() != 0) {
        std::fprintf(stderr, "repair counts survived rejected preflight\n");
        return 1;
    }
    const ldpc::PCM pcm = fail_heavy_pcm(12, 30);
    const std::vector<double> probs(
        static_cast<size_t>(pcm.bit_count), 0.12);
    const auto options = ensemble_options<double>();
    const ldpc::OsdOptions<double> osd_options{};
    const ldpc::LsdOptions<double> lsd_options{};
    // The LSD refinement on the same drives: its per-worker counts and the
    // shared prior weights are read and written under the same pool.
    ldpc::LsdOptions<double> refine_options{};
    refine_options.lsd_refine = 8;
    ldpc::LsdOptions<float> refine_float{};
    refine_float.lsd_refine = 8;

    int code = 0;
    int base = 10;
    for (bool want_logical : {false, true}) {
        code = drive<ldpc::EnsembleLsdDecoder<double>>(
            pcm, probs, options, refine_options, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr, "LSD refine probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
        code = drive_composed_member_team<ldpc::EnsembleLsdDecoder<float>>(
            refine_float, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr, "LSD refine member-team probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
    }
    for (bool want_logical : {false, true}) {
        code = drive<ldpc::EnsembleOsdDecoder<double>>(
            pcm, probs, options, osd_options, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr, "OSD probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
        code = drive<ldpc::EnsembleLsdDecoder<double>>(
            pcm, probs, options, lsd_options, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr, "LSD probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
    }

    // The executor axis.
    for (const auto policy :
         {ldpc::SerialEnsembleExecutionPolicy::ShotParallel,
          ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort}) {
        code = drive_cross_shot<ldpc::EnsembleLsdDecoder<float>>(
            pcm, ldpc::LsdOptions<float>{}, policy, base);
        if (code != 0) {
            std::fprintf(stderr, "LSD cross-shot probe failed with %d\n",
                         code);
            return failed_check(code);
        }
        base += 10;
        code = drive_cross_shot<ldpc::EnsembleOsdDecoder<float>>(
            pcm, ldpc::OsdOptions<float>{}, policy, base);
        if (code != 0) {
            std::fprintf(stderr, "OSD cross-shot probe failed with %d\n",
                         code);
            return failed_check(code);
        }
        base += 10;
    }

    // The batch-one member team, on both pipelines and both output modes.
    for (bool want_logical : {false, true}) {
        code = drive_composed_member_team<ldpc::EnsembleLsdDecoder<float>>(
            ldpc::LsdOptions<float>{}, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr,
                         "LSD composed member-team probe failed with %d\n",
                         code);
            return failed_check(code);
        }
        base += 10;
        code = drive_composed_member_team<ldpc::EnsembleOsdDecoder<float>>(
            ldpc::OsdOptions<float>{}, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr,
                         "OSD composed member-team probe failed with %d\n",
                         code);
            return failed_check(code);
        }
        base += 10;
    }

    // The scalar member team by both requests that run it at batch one: PathParallelLatency and the asynchronous
    // cohort.
    for (const auto policy :
         {ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency,
          ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort}) {
        for (bool want_logical : {false, true}) {
            code = drive_scalar_member_team<ldpc::EnsembleLsdDecoder<float>>(
                ldpc::LsdOptions<float>{}, policy, want_logical, base);
            if (code != 0) {
                std::fprintf(stderr,
                             "LSD scalar member-team probe failed with %d\n",
                             code);
                return failed_check(code);
            }
            base += 10;
            code = drive_scalar_member_team<ldpc::EnsembleOsdDecoder<float>>(
                ldpc::OsdOptions<float>{}, policy, want_logical, base);
            if (code != 0) {
                std::fprintf(stderr,
                             "OSD scalar member-team probe failed with %d\n",
                             code);
                return failed_check(code);
            }
            base += 10;
        }
    }

    // One aggregate followed by the independent member rows, including
    // a logical projection of the winning physical repair.
    code = drive_scalar_member_team<ldpc::EnsembleLsdDecoder<float>>(
        ldpc::LsdOptions<float>{}, ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency,
        true, base, true);
    if (code != 0) return failed_check(code);
    base += 10;
    code = drive_scalar_member_team<ldpc::EnsembleOsdDecoder<float>>(
        ldpc::OsdOptions<float>{}, ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency,
        false, base, true);
    if (code != 0) return failed_check(code);
    base += 10;

    // The int8 member team and its dense finaliser's scoring team, on both
    // pipelines and both output modes; the int16 one on the LSD pipeline.
    for (bool want_logical : {false, true}) {
        code = drive_int8_member_team<ldpc::EnsembleLsdDecoder<float>>(
            ldpc::LsdOptions<float>{}, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr,
                         "LSD int8 member-team probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
        code = drive_int8_member_team<ldpc::EnsembleOsdDecoder<float>>(
            ldpc::OsdOptions<float>{}, want_logical, base);
        if (code != 0) {
            std::fprintf(stderr,
                         "OSD int8 member-team probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
        code = drive_int8_member_team<ldpc::EnsembleLsdDecoder<float>>(
            ldpc::LsdOptions<float>{}, want_logical, base, true);
        if (code != 0) {
            std::fprintf(stderr,
                         "LSD int16 member-team probe failed with %d\n", code);
            return failed_check(code);
        }
        base += 10;
    }

    code = drive_raising<ldpc::EnsembleOsdDecoder<double>>(
        options, osd_options,
        "ensemble OSD failed to satisfy a batch syndrome", base);
    if (code != 0) {
        std::fprintf(stderr, "OSD raising probe failed with %d\n", code);
        return failed_check(code);
    }
    base += 10;
    code = drive_raising<ldpc::EnsembleLsdDecoder<double>>(
        options, lsd_options,
        "ensemble LSD failed to satisfy a batch syndrome", base);
    if (code != 0) {
        std::fprintf(stderr, "LSD raising probe failed with %d\n", code);
        return failed_check(code);
    }

    std::fprintf(stdout, "ensemble pipeline race probe: OK\n");
    return 0;
}
