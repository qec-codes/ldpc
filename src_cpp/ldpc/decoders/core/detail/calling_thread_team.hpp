// calling_thread_team.hpp
//
// Chooses the worker threads of a batch-one region. calling_thread_team(width) returns the calling thread's persistent
// team (persistent_team.hpp), or null where the caller must open its OpenMP region instead. The member team of the
// ensembles, the cluster-parallel LSD solve and the path team of the sector decoder ask here.
//
// The persistent team spares the wake-up that OpenMP pays each time a region opens, and at every barrier inside it
// under a passive wait policy (the default of libomp on Apple silicon). No OMP_* setting is changed.
//
// To add a per-shot team, ask this function first and keep an OpenMP region as the fallback, both with one body that
// takes (member, width).

#ifndef LDPC_DECODERS_CORE_DETAIL_CALLING_THREAD_TEAM_HPP
#define LDPC_DECODERS_CORE_DETAIL_CALLING_THREAD_TEAM_HPP

#include "../../../runtime/cpu_topology.hpp"
#include "persistent_team.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <system_error>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc::detail {

// A worker inherits the affinity of the caller that starts it. Even a mask change
// that leaves the same first CPU on every core can remove an SMT sibling.
inline const runtime::TeamCpus& calling_thread_team_cpus() noexcept {
    thread_local runtime::TeamCpus table;
    thread_local std::uint64_t process = 0, affinity = 0;
    const auto budget = runtime::cpu_budget();
    if (process != budget.process_id || affinity != budget.affinity_fingerprint) {
        table = runtime::team_cpus();
        process = budget.process_id;
        affinity = budget.affinity_fingerprint;
        calling_thread_teams().clear();
    }
    return table;
}

// Whether the process asked its OpenMP runtime for an active wait (OMP_WAIT_POLICY=active), read once.
inline bool openmp_active_wait_requested() noexcept {
    static const bool active = [] {
        const char* policy = std::getenv("OMP_WAIT_POLICY");
        if (policy == nullptr) return false;
        const char word[] = "active";
        for (std::size_t i = 0; i < sizeof(word); ++i) {
            const char c = policy[i];
            if (std::tolower(static_cast<unsigned char>(c)) != word[i]) return false;
            if (c == '\0') return true;
        }
        return false;
    }();
    return active;
}

// Whether the calling thread's OpenMP regions bind their threads: a binding is requested and the runtime has places to
// bind them to. A runtime without thread affinity (macOS) reports the request and no place.
inline bool openmp_binds_threads() noexcept {
#ifdef _OPENMP
    return omp_get_proc_bind() != omp_proc_bind_false && omp_get_num_places() > 0;
#else
    return false;
#endif
}

// The calling thread's team, at least `width` wide, or null where an OpenMP region must run the work:
//
// - inside a parallel region or a team job, or from inside a job of that team;
// - under OMP_DYNAMIC, or an OMP_THREAD_LIMIT below `width`;
// - where `openmp_requests_keep_region` is set and OpenMP binds its threads, which the region honours place for place,
//   or the caller asked for OMP_WAIT_POLICY=active, whose threads spin between calls as the bounded spin of the
//   persistent team does not;
// - where a bound partition has fewer places than `width`;
// - where a worker cannot start.
//
// Without a binding the team takes the CPUs of runtime::team_cpus(), cached by process and affinity. Under one it takes
// one place each of the caller's partition (runtime::bound_team_cpus()), as the threads of a bound region do. A request
// that binds no thread (openmp_binds_threads()) changes nothing.
inline PersistentTeam* calling_thread_team(int width, bool openmp_requests_keep_region = false) {
#ifdef _OPENMP
    if (omp_get_level() != 0 || omp_get_dynamic() || omp_get_thread_limit() < width) {
        return nullptr;
    }
#endif
    const bool bound = openmp_binds_threads();
    if (width < 2 || team_job_depth() != 0 ||
        (openmp_requests_keep_region && (bound || openmp_active_wait_requested()))) {
        return nullptr;
    }
    const auto& table = calling_thread_team_cpus();
    const std::vector<int>& cpus = bound ? runtime::bound_team_cpus() : table.cpus;
    if (bound && static_cast<int>(cpus.size()) < width) {
        return nullptr;
    }
    auto& teams = calling_thread_teams();
    std::erase_if(teams, [](const auto& t) { return !t->usable(); });  // a parent's teams, in a child
    const auto at = std::find_if(teams.begin(), teams.end(), [&](const auto& t) { return t->placed_for(cpus); });
    if (at != teams.end() && (*at)->running()) {
        return nullptr;
    }
    if (at != teams.end() && (*at)->width() >= width) {
        return at->get();
    }
    try {
        auto fresh = std::make_unique<PersistentTeam>(width, cpus, table.core_of, table.domain_of, bound,
                                                      &runtime::settle_started_thread);
        PersistentTeam* team = fresh.get();
        if (at != teams.end()) {
            *at = std::move(fresh);
        } else {
            teams.push_back(std::move(fresh));
        }
        return team;
    } catch (const std::system_error&) {
        return nullptr;  // no thread to start: the OpenMP region runs the team
    }
}

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_DETAIL_CALLING_THREAD_TEAM_HPP
