// serial_ensemble_team.hpp
//
// Runs one body on a team of threads for a single shot of the CPU ensemble: a
// persistent team, or an OpenMP region. The member rounds and the finalisation
// use it.
//
// A body must split its work by the width it was granted, reach the same
// barriers on every worker, and contain its own exceptions. Ask for a spread
// region when layers are split over the team, because its groups need the
// OpenMP placement of the whole team.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_TEAM_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_TEAM_HPP

#include "../core/detail/calling_thread_team.hpp"
#include "../core/detail/spin_wait.hpp"

#include <algorithm>
#include <atomic>
#include <utility>

namespace ldpc::ensemble_detail {

struct TeamSync {
    int width = 1;
    detail::SpinBarrier* spin = nullptr;
    // When BP and scoring own the same slice, other slices may still be
    // running. Only their atomic proof rounds are visible before the join.
    const std::atomic<int>* live_rounds = nullptr;
    void barrier() const noexcept {
        if (spin != nullptr) {
            spin->wait();
            return;
        }
#ifdef _OPENMP
#pragma omp barrier
#endif
    }
    // [first, last) of `count` items for `worker` of `width`.
    std::pair<int, int> slice(int count, int worker) const noexcept {
        const int base = count / width, extra = count % width;
        const int first = worker * base + std::min(worker, extra);
        return {first, first + base + (worker < extra ? 1 : 0)};
    }
};

// Keep BP, scoring and the LSD tail on the calling thread's workers.
// An OpenMP binding, active wait or a short grant uses the region with
// the caller's placement policy. The persistent team inherits its mask.
template <class Body>
inline void run_member_team(int workers, int requested, const Body& body,
                            bool split = false, int region_width = 0) {
#ifdef _OPENMP
    // A short repair turn can keep the preceding OpenMP region's width.
    // The persistent team keeps its workers even when a turn uses fewer.
    const bool spread = split || runtime::TeamCorePlacement::spreads(std::max(workers, region_width));
    auto* team = spread ? nullptr : detail::calling_thread_team(workers, true);
    if (!team && region_width > workers) workers = requested = region_width;
    const runtime::TeamCorePlacement cores(workers, team ? workers : requested,
                                           spread || omp_get_proc_bind() == omp_proc_bind_spread);
    const runtime::LeaderPlaceGuard leader(cores.active() ? 1 : workers, spread);
    if (team) {
        detail::SpinBarrier barrier;
        barrier.count = workers;
        team->run(workers, [&](int worker, int width) {
            body(worker, TeamSync{width, &barrier});
        }, detail::TeamJob::EveryMember);
        return;
    }
    const auto region = [&]() {
        const int worker = omp_get_thread_num();
        const runtime::TeamCorePlacement::Pin pin(cores, worker);
        body(worker, TeamSync{omp_get_num_threads()});
    };
    if (spread) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers)) proc_bind(spread)
        region();
    } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers))
        region();
    }
#else
    (void)workers;
    (void)requested;
    (void)split;
    (void)region_width;
    body(0, TeamSync{});
#endif
}

}  // namespace ldpc::ensemble_detail
#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_TEAM_HPP
