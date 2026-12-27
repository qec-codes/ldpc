// The CPUs a process may use, read from its mask, cgroup and topology files, and the teams and pools sized by them.
#include "ldpc/decoders/core/batch_types.hpp"
#include "ldpc/decoders/core/detail/pool_rule.hpp"
#include "ldpc/runtime/cpu_topology.hpp"
#include "ldpc/runtime/worker_pool.hpp"
#include "support/check.hpp"
#include "support/physical_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <strings.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"
#include "ldpc/runtime/cpu_topology_darwin.hpp"

#include <unistd.h>
#endif

namespace {

using namespace ldpc_test;
namespace runtime = ldpc::runtime;

int skipped(const char* why) {
    std::printf("SKIP: %s\n", why);
    return 77;
}

// A seeded scope answers from its budget while it is open. The scope about it, which had not read, reads for itself.
void seeded_scopes(const runtime::CpuBudget& opening) {
    auto known = opening;
    known.logical_cpus += 7;
    known.recommended_workers += 7;
    const runtime::CallBudgetScope call;
    {
        const runtime::CallBudgetScope quota(known);
        expect_equal(runtime::hardware_worker_budget(), known.recommended_workers, "workers of a seeded scope");
    }
    expect_equal(runtime::hardware_worker_budget(), opening.recommended_workers, "workers after a seeded scope");
}

#if defined(__linux__)
constexpr char kCpus[] = "/sys/devices/system/cpu";

// The files of a cache of a CPU.
void put_cache(const Tree& tree, int cpu, int index, const std::string& level, const std::string& type, const std::string& size, const std::string& shared) {
    const std::string directory = "cpu" + std::to_string(cpu) + "/cache/index" + std::to_string(index) + "/";
    for (const auto& [leaf, text] : {std::pair{"level", level}, {"type", type}, {"size", size}, {"shared_cpu_list", shared}}) tree.put(directory + leaf, text + "\n");
}

// The CPU quota: the least ceil(quota / period) from the cgroup of the process up to the root, at least one; zero where no
// level states one and where a file is malformed.
void quota_files() {
    const Tree tree;
    std::filesystem::create_directories(tree.root + "/none/leaf");
    for (const auto& [directory, text] : std::vector<std::pair<std::string, std::string>>{
             {"max", "max 100000"}, {"two", "200000 100000"}, {"half", "150000 100000"}, {"one", "50000 100000"}, {"nest", "100000 100000"},
             {"nest/child", "400000 100000"}, {"nest/child/leaf", "max 100000"}, {"bad", "two cpus"}, {"bad/leaf", "200000 100000"}})
        tree.put(directory + "/cpu.max", text + "\n");
    for (const auto& [path, cpus] : std::vector<std::pair<const char*, int>>{
             {"/none/leaf", 0}, {"/max", 0}, {"/two", 2}, {"/half", 2}, {"/one", 1}, {"/nest/child/leaf", 1}, {"/nest/child/", 1}, {"/bad", 0}, {"/bad/leaf", 0}})
        expect_equal(runtime::detail::cgroup_cpu_quota(tree.root.c_str(), path), cpus, std::string("the quota of ") + path);
}

// An L2 counts for one core and an L3 whole. CPU 0's L2 is one core's of two threads, CPU 2's is shared by four cores, CPU 6
// has no cache directory and CPU 7 a malformed size.
void cache_files() {
    const Tree tree;
    for (int cpu = 0; cpu < 6; ++cpu) tree.put("cpu" + std::to_string(cpu) + "/topology/thread_siblings_list", cpu < 2 ? "0-1\n" : std::to_string(cpu) + "\n");
    put_cache(tree, 0, 0, "1", "Data", "48K", "0-1");
    put_cache(tree, 0, 1, "1", "Instruction", "32K", "0-1");
    put_cache(tree, 0, 2, "2", "Unified", "1024K", "0-1");
    put_cache(tree, 0, 3, "3", "Unified", "32768K", "0-7");
    put_cache(tree, 2, 0, "2", "Unified", "4096K", "2-5");
    put_cache(tree, 7, 0, "2", "Unified", "lots", "7");
    for (const auto& [cpu, level, mebibytes] : std::vector<std::array<int, 3>>{{0, 2, 1}, {2, 2, 1}, {6, 2, 0}, {7, 2, 0}, {0, 3, 32}, {2, 3, 0}})
        expect_equal(runtime::detail::sysfs_cache_bytes(tree.root.c_str(), cpu, level, level == 2), static_cast<std::size_t>(mebibytes) << 20U,
                     "L" + std::to_string(level) + " of CPU " + std::to_string(cpu));
}

// The most CPUs of a set that share an L3: CPUs 0 and 1 share one and 2 and 3 another; 4 publishes none, 5 to 7 publish
// lists that are malformed or do not name them, and index3 of CPU 8 is a level-2 cache.
void shared_cache_files(const Cpus& all) {
    const Tree tree;
    const std::vector<std::string> lists{"0-1", "0-1", "2-3", "2-3", "", "5garbage", "6-", "8-9", "8"};
    for (int cpu = 0; cpu < 9; ++cpu)
        if (cpu != 4) put_cache(tree, cpu, 3, cpu == 8 ? "2" : "3", "Unified", "1K", at(lists, cpu));
    const auto occupancy = [](const std::string& root, const std::vector<int>& cpus) {
        return runtime::detail::l3_domain_occupancy(root.c_str(), cpus.data(), cpus.size());
    };
    for (const auto& [cpus, most] : std::vector<std::pair<std::vector<int>, int>>{
             {{0, 1}, 2}, {{0, 2}, 1}, {{0, 1, 2, 3}, 2}, {{0, 1, 2}, 2}, {{0, 4}, 0}, {{5}, 0}, {{6}, 0}, {{7}, 0}, {{8}, 0}})
        expect_equal(occupancy(tree.root, cpus), most, "CPUs of a set from " + std::to_string(cpus.front()) + " that share a cache");

    // Of a team of four on the first and the last CPU: one worker in each of two domains, or both CPUs in one.
    const std::string first = std::to_string(*all.begin()), last = std::to_string(*all.rbegin());
    const Cpus ends{*all.begin(), *all.rbegin()};
    const Moved moved(ends);
    const int live = occupancy(kCpus, {ends.begin(), ends.end()});
    expect_equal(runtime::workers_per_l3_domain(4), static_cast<std::size_t>(live > 0 ? live : 4), "workers of four in a domain");
    expect_equal(runtime::workers_per_l3_domain(1), std::size_t{1}, "one worker in a domain");
    for (const bool together : {false, true}) {
        const Tree pair;
        for (const int cpu : ends) put_cache(pair, cpu, 3, "3", "Unified", "1K", together ? first + "," + last : std::to_string(cpu));
        expect_equal(runtime::detail::workers_per_l3_domain(4, pair.root.c_str()), together ? ends.size() : 1U, "workers of four in a domain of the tree");
    }
}

// The isolated CPUs: ranges and single CPUs in ascending order. A missing file, an empty one and every malformed text read
// as none.
void isolated_files() {
    const Tree tree;
    const auto read = [&] { return runtime::detail::isolated_cpus(tree.root.c_str()); };
    expect(read().empty(), "isolated CPUs without a file");
    std::vector<int> range(61);
    std::iota(range.begin(), range.end(), 4);
    for (const auto& [text, cpus] : std::vector<std::pair<std::string, std::vector<int>>>{{"4-64\n", range}, {"1,3-5,9", {1, 3, 4, 5, 9}}}) {
        tree.put("isolated", text);
        expect(read() == cpus, "isolated CPUs of " + text);
    }
    for (const char* text : {"\n", "", "4-", "-4\n", "4,,6\n", "6-4\n", "4,2\n", "4-6,6\n", "a\n", "4 \n", "4,\n", "4\n5\n", "2000000\n"}) {
        tree.put("isolated", text);
        expect(read().empty(), std::string("isolated CPUs of ") + text);
    }
}

// The cache a worker counts on never grows with the team, holds its part of the L3, and has no bound for one worker of a
// process on its own. The processes of a set share a domain, at most one a core.
void cache_of_a_worker() {
    for (const auto& [threads, cores, cpus, in_domain] : std::vector<std::array<std::size_t, 4>>{{16, 16, 32, 8}, {2, 16, 32, 1}, {5, 8, 12, 4}, {6, 0, 32, 6}})
        expect_equal(runtime::detail::threads_per_l3_domain(threads, cores, cpus), in_domain, "threads of " + std::to_string(threads) + " in a domain");
    const std::size_t l2 = runtime::reported_l2_cache_bytes(), l3 = runtime::reported_l3_cache_bytes(), own = runtime::worker_l2_bytes();
    const std::size_t few = runtime::worker_cache_bytes(2), many = runtime::worker_cache_bytes(4096);
    std::printf("L2 %zu, L3 %zu, of a worker %zu, %zu with two and %zu with 4096\n", l2, l3, own, few, many);
    expect(l2 == 0 || l3 == 0 || l2 <= l3, "the L2 is larger than the L3");
    expect((l3 == 0) == (few == 0) && few >= many && 2 * few >= l3, "the cache of a worker");
    expect(own <= l2 && (l3 == 0 || (own <= l3 && many >= 2 * own)), "the L2 of a worker");
    const auto of_set = [](std::size_t processes) {
        runtime::set_worker_processes(processes);
        return runtime::worker_cache_bytes(1);
    };
    const std::size_t pair = of_set(2), full = of_set(4096);
    expect(of_set(1) == 0 && (l3 == 0) == (full == 0) && pair >= full && 2 * pair >= l3, "the cache of a process of a set");
}

// The budget follows the mask, but within a call, and a call within a millisecond of the thread's last reading takes that.
// A pool made before follows too and constructs nothing again, and so does a forked child.
void moving_masks(const Cpus& all, const runtime::CpuBudget& opening) {
    const Cpus ends{*all.begin(), *all.rbegin()}, one{*all.begin()};
    const int cpus = static_cast<int>(ends.size()), workers = std::min(cpus, opening.recommended_workers);
    struct Slot {
        int number;
    };
    runtime::WorkerPool<Slot, ldpc::detail::PoolRule> pool(opening.recommended_workers);
    auto rule = ldpc::detail::PoolRule::with_cap(opening.recommended_workers);
    pool.activate(pool.target(4, 4), [](int slot) { return std::make_unique<Slot>(Slot{slot}); });
    const int constructed = pool.constructed();
    runtime::physical_core_budget();  // read before the mask changes, and before the fork
    {
        const Moved to_ends(ends);
        expect_equal(runtime::hardware_worker_budget(), workers, "workers on two CPUs");
        expect(runtime::physical_core_budget() >= 0 && runtime::physical_core_budget() <= cpus, "cores of two CPUs");
        const Moved to_one(one);
        expect_equal(runtime::hardware_worker_budget(), 1, "workers on one CPU");
        expect(runtime::physical_core_budget() == 0 || runtime::physical_core_budget() == 1, "cores of one CPU");
        {
            const runtime::CallBudgetScope call;
            expect_equal(runtime::hardware_worker_budget(), 1, "workers at the start of a call");
            const Moved wider(ends);
            {
                const runtime::CallBudgetScope nested;
                expect_equal(runtime::hardware_worker_budget(), 1, "workers of a call within a call");
            }
            expect_equal(runtime::hardware_worker_budget(), 1, "workers later in the call");
        }
        {
            const Moved wider(ends);
            expect(runtime::hardware_worker_budget() == workers && runtime::cpu_budget().logical_cpus == cpus, "workers after the call");
        }
        expect_equal(runtime::hardware_worker_budget(), 1, "workers on one CPU again");
        {
            const auto read = std::chrono::steady_clock::now();
            const Moved wider(ends);
            const auto within_a_call = [] {
                const runtime::CallBudgetScope call;
                return runtime::hardware_worker_budget();
            };
            const int soon = within_a_call();
            if (std::chrono::steady_clock::now() - read < std::chrono::microseconds(500)) expect_equal(soon, 1, "workers of a call at once");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            expect_equal(within_a_call(), workers, "workers of a call two milliseconds later");
        }
        expect_equal(runtime::hardware_worker_budget(), 1, "workers of a direct reading");

        const int target = pool.target(4, 4);
        pool.activate(target, [](int) { return std::unique_ptr<Slot>{}; });
        expect(target == 1 && rule.target(4, 4) == 1 && pool.active() == 1 && pool.constructed() == constructed, "a pool on one CPU");
        const pid_t child = fork();
        if (child == 0) _exit(runtime::hardware_worker_budget() == 1 ? 0 : 1);
        int status = 0;
        expect(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "workers of a forked child");
    }
    expect(pool.target(1000000, 1000000) <= pool.cap() && rule.target(1000000, 1000000) <= rule.cap(), "a pool on every CPU passes its cap");
}

// The CPUs of a team: one for each core of the mask, the first `domain_cores` of them in the first one's L3 domain and the
// others in other domains, with the core of each. A mask of one domain lists its cores too.
void cpus_of_a_team(const Cpus& all) {
    const auto domain = [&](int cpu) { return first_of(cpu, "cache/index3/shared_cpu_list"); };
    const auto check = [&](bool one_domain) {
        const auto team = runtime::team_cpus();
        const auto width = static_cast<int>(team.cpus.size());
        expect(team.cpus.empty() || (team.domain_cores > 0 && (one_domain ? team.domain_cores == width : team.domain_cores <= width)), "cores of the caller's domain");
        std::set<int> cores;
        for (int index = 0; index < width; ++index) {
            const int cpu = at(team.cpus, index), core = core_of(cpu);
            expect(mask_of_process().contains(cpu) && cores.insert(core).second, "a CPU outside the mask, or two of a core");
            expect((domain(cpu) == domain(team.cpus.front())) == (index < team.domain_cores), "the caller's domain is not first");
            expect(static_cast<std::size_t>(cpu) < team.core_of.size() && at(team.core_of, cpu) == core, "the core of a CPU");
        }
        return team.cpus;
    };
    const auto cpus = check(false);
    if (std::any_of(all.begin(), all.end(), [&](int cpu) { return domain(cpu) < 0; })) return;
    expect(!cpus.empty(), "no CPU for a team");
    if (cpus.empty()) return;
    Cpus home;
    for (const int cpu : all)
        if (domain(cpu) == domain(cpus.front())) home.insert(cpu);
    const Moved moved(home);
    expect(!check(true).empty(), "no CPU for a team of one domain");
}

#if defined(_OPENMP)
// The CPUs of an OpenMP place.
Cpus place(int number) {
    std::vector<int> cpus(static_cast<std::size_t>(omp_get_place_num_procs(number)));
    omp_get_place_proc_ids(number, cpus.data());
    return {cpus.begin(), cpus.end()};
}

// OpenMP that binds puts the leader on its first place when it loads. The budget still reads every place. A mask that the
// caller sets afterwards, of two places or of the second alone, bounds the budget and the CPUs of a team.
int bound_places() {
    const int places = omp_get_num_places();
    if (omp_get_proc_bind() == omp_proc_bind_false || places < 2) return skipped("no binding, or one place");
    const auto opening = runtime::cpu_budget();
    const auto check = [&](const Cpus& cpus, const char* what) {
        const auto budget = runtime::cpu_budget();
        std::set<int> cores;
        for (const int cpu : cpus) cores.insert(core_of(cpu));
        expect_equal(budget.logical_cpus, static_cast<int>(cpus.size()), std::string("CPUs of ") + what);
        expect_equal(budget.physical_cores, static_cast<int>(cores.size()), std::string("cores of ") + what);
        expect_equal(budget.recommended_workers, std::min(static_cast<int>(cpus.size()), opening.recommended_workers), std::string("workers of ") + what);
    };
    Cpus all;
    for (int number = 0; number < places; ++number) all.merge(place(number));
    check(all, "every place");
    const bool placed = !runtime::bound_team_cpus().empty();  // read before the mask changes
    Cpus two = place(0);
    two.merge(place(1));
    if (move_to(two)) check(two, "two places");
    if (!move_to(place(1))) return finish();
    check(place(1), "the second place");
    const auto& cpus = runtime::bound_team_cpus();
    const Cpus second = place(1);
    expect(!placed || (!cpus.empty() && std::all_of(cpus.begin(), cpus.end(), [&](int cpu) { return second.contains(cpu); })), "a bound team leaves the caller's mask");
    return finish();
}

// Under OMP_PROC_BIND=close, OMP_PLACES=cores and an active wait policy the leader has its whole mask back and sits on the
// CPU of the next place, as after the package's start. A team of two runs with the leader on its own place, the budget still
// reads the whole mask, and the mask is whole after the team.
int bound_leader() {
    const char* wait = std::getenv("OMP_WAIT_POLICY");
    if (omp_get_proc_bind() != omp_proc_bind_close || omp_get_num_places() < 2 || (wait != nullptr && strcasecmp(wait, "passive") == 0))
        return skipped("the guard has nothing to do");
    Cpus whole, inside;
    for (int number = 0; number < omp_get_num_places(); ++number) whole.merge(place(number));
    // In rare runs the scheduler moves the leader before the team opens; one of five attempts escapes that, and without the
    // guard every attempt runs the team on the whole mask.
    for (int attempt = 0; attempt < 5 && inside != place(0); ++attempt) {
        expect(move_to({*place(1).begin()}) && move_to(whole), "the leader cannot be moved");
        const int budget = runtime::hardware_worker_budget();
        int budget_inside = 0;
        ldpc::batch_detail::run_worker_team(2, [&](int thread) {
            if (thread != 0) return;
            inside = mask_of_process();
            budget_inside = runtime::hardware_worker_budget();
        });
        expect(budget_inside == budget && mask_of_process() == whole, "the budget in the team, and the mask after it");
    }
    expect(inside == place(0), "the leader is not on its own place");
    return finish();
}

// Where the mask holds an isolated CPU and OpenMP does not bind, the workers beyond the other CPUs each hold an isolated CPU
// of their own, no mask changes, and a second team of the width settles nothing again (or once, where 100 ms have passed).
// Elsewhere a team settles nothing.
void teams_on_isolated_cpus(const Cpus& all) {
    const auto isolated = runtime::detail::isolated_cpus(kCpus);
    const int held = static_cast<int>(std::count_if(isolated.begin(), isolated.end(), [&](int cpu) { return all.contains(cpu); }));
    const int others = static_cast<int>(all.size()) - held;
    const int width = std::min({static_cast<int>(all.size()), others + 5, omp_get_thread_limit()});
    const auto team = [&] {
        std::vector<int> cpus(static_cast<std::size_t>(width), -1);
        std::vector<char> kept(cpus.size(), 0);
#pragma omp parallel num_threads(runtime::openmp_team(width))
        {
            at(kept, omp_get_thread_num()) = mask_of_process() == all;
            at(cpus, omp_get_thread_num()) = sched_getcpu();
        }
        expect(std::count(kept.begin(), kept.end(), 1) == width, "the mask of a thread changed");
        return cpus;
    };
    const bool unbound = omp_get_proc_bind() == omp_proc_bind_false;
    if (held == 0 || !unbound || width < 2) {
        if (width >= 2 && unbound) team();
        else if (width >= 2) {
#pragma omp parallel num_threads(runtime::openmp_team(width))
            {}
        }
        expect(runtime::detail::settled_teams() == 0 && runtime::detail::settled_threads() == 0 &&
                   (width < 2 || runtime::openmp_team_settles.load() == (unbound && !isolated.empty())), "a team settled without an isolated CPU");
        return;
    }
    team();
    const auto settled = runtime::detail::settled_teams();
    const auto cpus = team();
    std::vector<int> found;
    std::copy_if(cpus.begin() + 1, cpus.end(), std::back_inserter(found), [&](int cpu) { return std::count(isolated.begin(), isolated.end(), cpu) > 0; });
    expect(settled > 0 && runtime::detail::settled_teams() <= settled + 1, "a second team settles again");
    expect(std::set<int>(found.begin(), found.end()).size() == found.size(), "two workers share an isolated CPU");
    expect(static_cast<int>(found.size()) >= std::min(width - 1 - others, held), "a worker holds no isolated CPU");
    std::printf("%d workers, %zu on isolated CPUs\n", width, found.size());
}
#endif

#elif defined(__APPLE__)
// What sysctl reports: a physical count, two kinds of cores that make it up or neither, the same fingerprint at every
// reading, and an L2 share, without which the automatic choice of a kernel declines every shape.
void darwin(const runtime::CpuBudget& opening) {
    const auto& topology = runtime::darwin::cpu_topology();
    expect(topology.active_cpus >= 1 && topology.physical_cores >= 1 && opening.physical_cores >= 1, "the count of cores");
    expect(opening.process_id == static_cast<std::uint64_t>(getpid()) && opening.affinity_fingerprint != 0, "the process");
    const auto again = runtime::cpu_budget();
    expect(again.logical_cpus == opening.logical_cpus && again.physical_cores == opening.physical_cores &&
               again.affinity_fingerprint == opening.affinity_fingerprint, "a second reading differs");
    const int kinds = topology.performance_cores + topology.efficiency_cores;
    expect(kinds == 0 || kinds == topology.physical_cores, "the two kinds of cores");
    const std::size_t l2 = runtime::darwin::per_core_l2_share_bytes();
    expect(l2 != 0 && l2 <= topology.l2_bytes && ldpc::ensemble_simd::horizontal_reported_l2_cache_bytes() == l2, "the L2 share");
    expect(ldpc::ensemble_simd::horizontal_reported_l3_cache_bytes() == topology.l3_bytes, "the L3");
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
#if defined(__linux__) && defined(_OPENMP)
        return std::strcmp(argv[1], "--bound") == 0 ? bound_leader() : bound_places();
#else
        return skipped("no OpenMP that binds");
#endif
    }
    const auto opening = runtime::cpu_budget();
    expect(opening.recommended_workers >= 1 && opening.recommended_workers <= opening.logical_cpus && opening.physical_cores >= 0 &&
               opening.physical_cores <= opening.logical_cpus, "the budget of the process");
    seeded_scopes(opening);
#if defined(__linux__)
    const Cpus all = mask_of_process();
    if (all.empty() || !move_to(all)) return skipped("the CPU mask cannot be read or set");
    quota_files();
    cache_files();
    shared_cache_files(all);
    isolated_files();
    cache_of_a_worker();
    moving_masks(all, opening);
    cpus_of_a_team(all);
#if defined(_OPENMP)
    teams_on_isolated_cpus(all);
#endif
#elif defined(__APPLE__)
    darwin(opening);
#endif
    return finish();
}
