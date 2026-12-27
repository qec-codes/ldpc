// The cores of a narrowed team (runtime::TeamCorePlacement, cpu_topology.hpp).
//
// Bound (`--bound`, registered under OMP_PROC_BIND=close and
// OMP_PLACES=threads): a team of W threads opened for a request of W + 1, on
// a set of at least two physical cores (W = min(cores, 4)). The team is opened
// close-bound, so where the places list each core's SMT siblings side by side
// libgomp puts pairs of threads on one core and only the helper separates
// them. What the helper guarantees is read from masks: inside its Pin every
// worker's mask lies on one core, no two workers share a core, and every mask
// is the one it had afterwards. The leader is checked only when the team opens,
// so it is held to nothing in the region unless it was pinned. Twice: first
// with the leader on the whole OpenMP set (as the Python startup restore leaves
// it), then confined to the workers' cores, where it must be pinned to a core
// no worker has, the budget must read its confined set meanwhile, and its mask
// must be that set again after the team. A team as wide as its request is not
// placed at all.
//
// Spread (`--spread`, same registration): the same, opened spread-bound as the
// layer split opens it; where the places OpenMP binds the workers to are
// already on distinct cores no worker's mask may change inside its Pin: the
// helper makes no syscall where the binding has already separated the team.
//
// Spreads, in both bound arms: a team of W is told to open spread exactly where
// the places pair SMT siblings (more places than cores) and hold two places
// and a core a thread.
//
// Unbound (no argument, OpenMP binding off): the helper never acts, and every
// thread keeps its mask (the placement is the OS's), and no team is told to
// open spread.
//
// Exit status 77 is a clean skip: no OpenMP, no Linux affinity, a binding the
// arm does not expect, or fewer than two physical cores.

#include "ldpc/runtime/cpu_topology.hpp"
#include "support/physical_core.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#if defined(__linux__) && defined(_OPENMP)
#include <omp.h>
#include <sched.h>

namespace {

using ldpc::runtime::TeamCorePlacement;

struct Seen {
    int place_core = -1;  // the core of the thread's OpenMP place, -1 if many
    int core = -1;        // the core its mask inside the Pin lies on, -1 if many
    bool narrowed = false;  // its mask inside the Pin is not the one before it
    bool restored = false;
};

// The one core every CPU of `mask` lies on, or -1.
int mask_core(const cpu_set_t& mask) {
    int core = -2;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &mask)) {
            const int own = ldpc_test::core_of(cpu);
            core = core == -2 || core == own ? own : -1;
        }
    }
    return core < 0 ? -1 : core;
}

// The core of an OpenMP place, or -1 when its CPUs span cores.
int place_core(int place) {
    if (place < 0) {
        return -1;
    }
    std::vector<int> ids(
        static_cast<std::size_t>(omp_get_place_num_procs(place)));
    omp_get_place_proc_ids(place, ids.data());
    int core = ids.empty() ? -1 : ldpc_test::core_of(ids.front());
    for (const int cpu : ids) {
        core = ldpc_test::core_of(cpu) == core ? core : -1;
    }
    return core;
}

// The body of one team thread: its mask read while its Pin holds. The
// leader's mask before is the one the placement left it, so its narrowing is
// read against the mask it had before the placement (`leader_before`).
void team_thread(const TeamCorePlacement& placement, std::vector<Seen>& seen,
                 const cpu_set_t& leader_before, int& budget_inside) {
    const int thread = omp_get_thread_num();
    Seen& mine = seen[static_cast<std::size_t>(thread)];
    mine.place_core = place_core(omp_get_place_num());
    cpu_set_t before;
    cpu_set_t inside;
    cpu_set_t after;
    (void)sched_getaffinity(0, sizeof(before), &before);
    {
        const TeamCorePlacement::Pin pin(placement, thread);
        (void)sched_getaffinity(0, sizeof(inside), &inside);
        if (thread == 0) {
            budget_inside = ldpc::runtime::hardware_worker_budget();
        }
    }
    (void)sched_getaffinity(0, sizeof(after), &after);
    mine.core = mask_core(inside);
    mine.narrowed = !CPU_EQUAL(thread == 0 ? &leader_before : &before, &inside);
    // The leader's mask is the placement's to restore, after the team.
    mine.restored = thread == 0 || CPU_EQUAL(&before, &after);
}

// One team of `workers` threads opened close- or spread-bound for a request
// of `requested`.
std::vector<Seen> open_team(int workers, int requested, bool spread,
                            bool& active, int& budget_inside) {
    std::vector<Seen> seen(static_cast<std::size_t>(workers));
    cpu_set_t leader_before;
    (void)sched_getaffinity(0, sizeof(leader_before), &leader_before);
    TeamCorePlacement placement(workers, requested, spread);
    active = placement.active();
    if (spread) {
#pragma omp parallel num_threads(workers) proc_bind(spread)
        team_thread(placement, seen, leader_before, budget_inside);
    } else {
#pragma omp parallel num_threads(workers) proc_bind(close)
        team_thread(placement, seen, leader_before, budget_inside);
    }
    return seen;
}

int bound(bool spread) {
    const int places = omp_get_num_places();
    if (omp_get_proc_bind() != omp_proc_bind_close || places < 2) {
        std::puts("team core placement: bound SKIP (not close-bound)");
        return 77;
    }
    cpu_set_t whole;
    CPU_ZERO(&whole);
    for (int place = 0; place < places; ++place) {
        std::vector<int> ids(
            static_cast<std::size_t>(omp_get_place_num_procs(place)));
        omp_get_place_proc_ids(place, ids.data());
        for (const int cpu : ids) {
            CPU_SET(static_cast<std::size_t>(cpu), &whole);
        }
    }
    std::set<int> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &whole)) {
            const int core = ldpc_test::core_of(cpu);
            if (core < 0) {
                std::puts("team core placement: bound SKIP (no topology)");
                return 77;
            }
            cores.insert(core);
        }
    }
    if (cores.size() < 2) {
        std::puts("team core placement: bound SKIP (one physical core)");
        return 77;
    }
    const int workers = static_cast<int>(std::min<std::size_t>(cores.size(), 4));
    const bool spreads_ok =
        TeamCorePlacement::spreads(workers) ==
            (places > static_cast<int>(cores.size()) &&
             places >= 2 * workers) &&
        !TeamCorePlacement::spreads(static_cast<int>(cores.size()) + 1);
    // What the helper guarantees for one team, from masks: every worker on
    // one core of its own, every worker mask restored, a pinned leader on a
    // core no worker has; and where the places already separate the workers,
    // none of them narrowed.
    struct Check {
        bool active = false;
        bool workers_apart = true;
        bool restored = true;
        bool leader_apart = true;
        bool untouched = true;
        bool separated = false;
        bool leader_pinned = false;
        std::set<int> cores;  // the workers' cores
    };
    const auto check = [&](const std::vector<Seen>& seen, bool active) {
        Check result;
        result.active = active;
        std::set<int> placed;
        for (std::size_t thread = 1; thread < seen.size(); ++thread) {
            const Seen& worker = seen[thread];
            result.workers_apart = result.workers_apart && worker.core >= 0 &&
                                   result.cores.insert(worker.core).second;
            result.restored = result.restored && worker.restored;
            result.untouched = result.untouched && !worker.narrowed;
            placed.insert(worker.place_core);
        }
        placed.insert(seen[0].place_core);
        result.separated = placed.count(-1) == 0 &&
                           static_cast<int>(placed.size()) == workers;
        result.leader_pinned = seen[0].narrowed;
        result.leader_apart = !seen[0].narrowed ||
                              (seen[0].core >= 0 &&
                               result.cores.count(seen[0].core) == 0);
        return result;
    };
    // The Python startup restore: the leader on the whole OpenMP set.
    if (sched_setaffinity(0, sizeof(whole), &whole) != 0) {
        return 1;
    }
    const int budget = ldpc::runtime::hardware_worker_budget();
    bool active = false;
    int budget_inside = 0;
    const std::vector<Seen> loose_seen =
        open_team(workers, workers + 1, spread, active, budget_inside);
    const Check loose = check(loose_seen, active);
    cpu_set_t after;
    (void)sched_getaffinity(0, sizeof(after), &after);
    const bool loose_ok = loose.active && loose.workers_apart && loose.restored &&
                         loose.leader_apart && CPU_EQUAL(&after, &whole) &&
                         budget_inside == budget &&
                         (!spread || !loose.separated || loose.untouched);
    // The leader confined to the workers' cores: the helper must pin it.
    cpu_set_t confined;
    CPU_ZERO(&confined);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(static_cast<std::size_t>(cpu), &whole) &&
            loose.cores.count(ldpc_test::core_of(cpu)) != 0) {
            CPU_SET(static_cast<std::size_t>(cpu), &confined);
        }
    }
    if (sched_setaffinity(0, sizeof(confined), &confined) != 0) {
        return 1;
    }
    const int confined_budget = ldpc::runtime::hardware_worker_budget();
    int confined_inside = 0;
    const std::vector<Seen> held_seen =
        open_team(workers, workers + 1, spread, active, confined_inside);
    const Check held = check(held_seen, active);
    (void)sched_getaffinity(0, sizeof(after), &after);
    const bool held_ok = held.active && held.workers_apart && held.restored &&
                         held.leader_pinned && held.leader_apart &&
                         CPU_EQUAL(&after, &confined) &&
                         confined_inside == confined_budget;
    if (sched_setaffinity(0, sizeof(whole), &whole) != 0) {
        return 1;
    }
    const bool budget_back = ldpc::runtime::hardware_worker_budget() == budget;
    bool wide_active = true;
    int wide_budget = 0;
    (void)open_team(workers, workers, spread, wide_active, wide_budget);
    if (!loose_ok || !held_ok || !budget_back || wide_active || !spreads_ok) {
        std::fprintf(stderr,
                     "team core placement: leader free: active %d, workers "
                     "apart %d, restored %d, leader apart %d, budget %d -> %d, "
                     "places separate %d, workers untouched %d; leader "
                     "confined: active %d, workers apart %d, restored %d, "
                     "leader pinned %d, leader apart %d, budget %d -> %d; "
                     "budget back %d; wide team placed %d; spreads %d\n",
                     loose.active ? 1 : 0, loose.workers_apart ? 1 : 0,
                     loose.restored ? 1 : 0, loose.leader_apart ? 1 : 0, budget,
                     budget_inside, loose.separated ? 1 : 0,
                     loose.untouched ? 1 : 0, held.active ? 1 : 0,
                     held.workers_apart ? 1 : 0, held.restored ? 1 : 0,
                     held.leader_pinned ? 1 : 0, held.leader_apart ? 1 : 0,
                     confined_budget, confined_inside, budget_back ? 1 : 0,
                     wide_active ? 1 : 0, spreads_ok ? 1 : 0);
        return 1;
    }
    std::printf("team core placement: %s OK (places separate %d)\n",
                spread ? "spread" : "bound", loose.separated ? 1 : 0);
    return 0;
}

int unbound() {
    if (omp_get_proc_bind() != omp_proc_bind_false) {
        std::puts("team core placement: unbound SKIP (binding is on)");
        return 77;
    }
    cpu_set_t start;
    cpu_set_t after;
    (void)sched_getaffinity(0, sizeof(start), &start);
    bool active = true;
    int budget_inside = 0;
    const std::vector<Seen> seen =
        open_team(2, 4, false, active, budget_inside);
    (void)sched_getaffinity(0, sizeof(after), &after);
    bool restored = CPU_EQUAL(&after, &start);
    for (const Seen& thread : seen) {
        restored = restored && thread.restored && !thread.narrowed;
    }
    const bool spreads = TeamCorePlacement::spreads(2);
    if (active || !restored || spreads) {
        std::fprintf(stderr,
                     "team core placement unbound: active %d, masks kept %d, "
                     "spreads %d\n",
                     active ? 1 : 0, restored ? 1 : 0, spreads ? 1 : 0);
        return 1;
    }
    std::puts("team core placement: unbound OK");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bound") == 0) {
        return bound(false);
    }
    if (argc > 1 && std::strcmp(argv[1], "--spread") == 0) {
        return bound(true);
    }
    return unbound();
}
#else
int main() {
    std::puts("team core placement: SKIP (no OpenMP or no Linux affinity)");
    return 77;
}
#endif
