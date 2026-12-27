// spin_barrier_liveness.cpp: the barrier, pace and team of decoders/core/detail/spin_wait.hpp and persistent_team.hpp.
//
// The barrier: six threads on one CPU meet 2,000 times, each released only after all have arrived and with all their
// writes visible. Then the last one arrives 64 times only after all others sleep, and must wake them.
//
// MemberPace, six members on one CPU: in complete_round no member starts round i while a running one has not finished
// round i - 1, a stopped member holds nobody, and nobody runs past the K-th smallest proven round; in arrival at most
// K proofs are admitted and then all stop.
//
// The persistent team on one CPU:
//   * 2,000 jobs of changing widths, each once on every member below its width, with writes visible on both sides, and
// 64 jobs published to sleepers;
//   * an exception reaches the caller and the team runs on;
//   * places without a CPU number pin nobody, valid ones pin member m to entry m;
//   * open jobs run at most once a worker, leave out a worker held back, and send a lost wake again;
//   * narrow jobs leave the workers above their width asleep.
//
// TeamParts (team_parts.hpp), an owner and three helpers: every part of every job runs once, part 0 on the owner, with its
// writes visible as run() returns, and a part's exception reaches the owner, whose next job runs whole.
//
// After a fork the child destroys the parent's team without touching its threads and runs one of its own.
//
// --wake-latency (Linux): in one of three rounds, four of five sleepers wake within 5 ms.
//
// --placement (Linux, three cores of one L3 domain): the caller keeps its core, members 1 and 2 have the others. A
// caller that has moved onto a member's core sends that member to the free one, and a refused pin, a core outside the
// mask or in another domain, a narrower job and an exception leave a table that still works. Exit 77 without such
// cores.

#define LDPC_PERSISTENT_TEAM_TESTING 1
#include "ldpc/decoders/core/detail/persistent_team.hpp"
#include "ldpc/decoders/core/detail/spin_wait.hpp"
#include "ldpc/decoders/core/detail/team_parts.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

constexpr int kTeam = 6;

int this_cpu() {
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

// The calling thread runs on `cpu` alone from here on.
void share_cpu([[maybe_unused]] int cpu) {
#if defined(__linux__)
    if (cpu < 0) return;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(static_cast<std::size_t>(cpu), &one);
    (void)sched_setaffinity(0, sizeof(one), &one);
#endif
}

int oversubscribed() {
    constexpr int generations = 2000;
    ldpc::detail::SpinBarrier barrier;
    barrier.count = kTeam;
    std::atomic<int> arrivals{0};
    std::atomic<int> errors{0};
    const int cpu = this_cpu();
    std::vector<std::thread> team;
    for (int thread = 0; thread < kTeam; ++thread) {
        team.emplace_back([&] {
            share_cpu(cpu);
            for (int generation = 0; generation < generations; ++generation) {
                arrivals.fetch_add(1, std::memory_order_relaxed);
                barrier.wait();
                // Every arrival of this generation, and none of the next generation's beyond the other threads' own.
                const int seen = arrivals.load(std::memory_order_relaxed);
                if (seen < kTeam * (generation + 1) || seen > kTeam * (generation + 2) - 1) errors.fetch_add(1);
            }
        });
    }
    for (auto& thread : team) {
        thread.join();
    }
    if (errors.load() != 0 || barrier.generation.load() != generations) {
        std::fprintf(stderr, "spin barrier oversubscribed: %d errors, generation %d of %d\n", errors.load(),
                     barrier.generation.load(), generations);
        return 1;
    }
    return 0;
}

int every_waiter_asleep() {
    if constexpr (!ldpc::detail::kSpinWaitBlocks) {
        std::puts("spin barrier: every-waiter-asleep SKIP (no blocking phase)");
        return 0;
    }
    constexpr int rounds = 64;
    ldpc::detail::SpinBarrier barrier;
    barrier.count = kTeam;
    int payload = 0;  // plain: ordered by the barrier alone
    std::atomic<int> errors{0};
    std::vector<std::thread> team;
    // Thread 0 is the last arrival of every round.
    team.emplace_back([&] {
        for (int round = 0; round < rounds; ++round) {
            // Every other thread has arrived at this generation, so each has
            // left the previous one's wait (and its sleeper count) behind:
            // the sleepers counted now are this generation's.
            while (barrier.arrived.load(std::memory_order_acquire) != kTeam - 1 ||
                   barrier.sleepers.load(std::memory_order_acquire) != kTeam - 1) std::this_thread::yield();
            payload = round + 1;
            barrier.wait();
        }
    });
    for (int thread = 1; thread < kTeam; ++thread) {
        team.emplace_back([&] {
            for (int round = 0; round < rounds; ++round) {
                barrier.wait();
                if (payload != round + 1) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& thread : team) {
        thread.join();
    }
    if (errors.load() != 0 || barrier.generation.load() != rounds ||
        barrier.sleepers.load() != 0) {
        std::fprintf(stderr, "spin barrier every-waiter-asleep: %d errors, generation %d of %d, %d sleepers left\n",
                     errors.load(), barrier.generation.load(), rounds, barrier.sleepers.load());
        return 1;
    }
    return 0;
}

// One team of kTeam members, one thread each, all on one CPU. Member m
// proves at round prove[m] (never when negative); member 5 fails in round 3
// when `fail` is set. Returns the error count.
int member_pace(bool arrival, bool fail) {
    constexpr int kRounds = 12;
    constexpr int kLimit = 2;
    const std::array<int, kTeam> prove{4, 7, -1, 6, -1, 9};
    ldpc::detail::MemberPace<kTeam> pace(kTeam, kLimit, arrival);
    // One thread a member: the team's granted width, before any thread runs.
    pace.join(kTeam);
    std::array<std::atomic<int>, kTeam> last_round{};
    std::atomic<int> errors{0};
    const int cpu = this_cpu();
    std::vector<std::thread> team;
    for (int member = 0; member < kTeam; ++member) {
        team.emplace_back([&, member] {
            share_cpu(cpu);
            const auto id = static_cast<std::size_t>(member);
            last_round[id].store(-1, std::memory_order_relaxed);
            for (int round = 0; round < kRounds; ++round) {
                if (pace.cutoff_reached(round) || !pace.await_round(round)) {
                    break;
                }
                if (!arrival) {
                    // The pace: every member still running has finished the
                    // previous round.
                    for (std::size_t other = 0; other < kTeam; ++other) {
                        if (pace.completed[other].load(std::memory_order_acquire) <
                            round) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
                last_round[id].store(round, std::memory_order_relaxed);
                std::this_thread::yield();
                if (fail && member == 5 && round == 3) {
                    pace.failed.store(true, std::memory_order_release);
                    break;
                }
                if (round == prove[id]) {
                    pace.publish_proof(id, round);
                    break;
                }
                pace.finished(id, round + 1);
            }
            pace.finished(id, std::numeric_limits<int>::max());
        });
    }
    for (auto& thread : team) {
        thread.join();
    }
    int admitted = 0;
    for (const auto flag : pace.admitted) admitted += flag != 0U ? 1 : 0;
    int last = -1;
    for (const auto& round : last_round) last = std::max(last, round.load());
    if (fail) {
        // Paced, no member starts the round after the failing one; racing,
        // every member stops at its next test (joining is the check).
        if (!arrival && last > 3) errors.fetch_add(1, std::memory_order_relaxed);
    } else if (arrival) {
        if (admitted != kLimit || pace.arrivals.load() < kLimit) {
            errors.fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        // The canonical cutoff is the second smallest proven round, 6: no
        // member runs a round past it, and the members that run on reach it.
        if (admitted != 0 || last != 6) {
            errors.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (errors.load() != 0) {
        std::fprintf(stderr, "member pace (%s%s): %d errors, last round %d, %d admitted\n",
                     arrival ? "arrival" : "complete_round", fail ? ", a failure" : "", errors.load(), last, admitted);
    }
    return errors.load();
}

// Whether a member of an open job read another payload than the one published before its job.
bool seen_payload(int read, int published) { return read != published; }

// A stream of narrow jobs on a wide team: the workers above the width fall asleep and stay asleep.
int narrow_jobs() {
    if constexpr (!ldpc::detail::kSpinWaitBlocks) return 0;
    if (std::thread::hardware_concurrency() < 3) return 0;
#if defined(__linux__)
    cpu_set_t own;
    CPU_ZERO(&own);
    if (sched_getaffinity(0, sizeof(own), &own) != 0 || CPU_COUNT(&own) < 3) return 0;
#endif
    ldpc::detail::PersistentTeam team(kTeam);
    std::atomic<int> ran{0};
    const auto narrow = [&] {
        team.run(2, [&](int, int) { ran.fetch_add(1); }, ldpc::detail::TeamJob::EveryMember);
    };
    // Every worker above the width blocks while the stream runs: a narrow job does not restart its wait.
    const auto start = std::chrono::steady_clock::now();
    while (team.sleeping() < kTeam - 2 && std::chrono::steady_clock::now() - start < std::chrono::seconds(20)) narrow();
    // A worker that a wake stirs clears its sleeper bit for an instant before it blocks again, and a wake can reach
    // it after the stream's last job, so the count is polled up to a limit and never read once.
    const auto asleep_within = [&](std::chrono::seconds limit) {
        const auto from = std::chrono::steady_clock::now();
        while (team.sleeping() < kTeam - 2) {
            if (std::chrono::steady_clock::now() - from >= limit) return false;
            std::this_thread::yield();
        }
        return true;
    };
    int errors = !asleep_within(std::chrono::seconds(5));
    // ... and the stream that follows runs on its two members only and leaves the others blocked (a wake meant for
    // member 1 may stir them; they block again at once).
    const int before = ran.load();
    for (int n = 0; n < 20000; ++n) narrow();
    errors += ran.load() - before != 40000;
    errors += !asleep_within(std::chrono::seconds(5));
    // A wider job wakes them all, once each.
    std::atomic<int> wide{0};
    team.run(kTeam, [&](int, int) { wide.fetch_add(1); }, ldpc::detail::TeamJob::EveryMember);
    errors += wide.load() != kTeam;
    if (errors != 0) {
        std::fprintf(stderr, "persistent team narrow jobs: %d errors\n", errors);
        return 1;
    }
    return 0;
}

int persistent_team() {
#if defined(__linux__)
    // The team's workers inherit the constructing thread's single CPU.
    cpu_set_t saved;
    CPU_ZERO(&saved);
    sched_getaffinity(0, sizeof(saved), &saved);
    const int cpu = this_cpu();
    share_cpu(cpu);
#endif
    int errors = 0;
    {
        ldpc::detail::PersistentTeam team(kTeam);
        std::array<int, kTeam> runs{};
        int payload = 0;  // plain: ordered by run() alone
        const auto job = [&](int width) {
            std::array<int, kTeam> seen{}, widths{};
            team.run(width, [&](int member, int members) {
                seen[static_cast<std::size_t>(member)] = payload;
                widths[static_cast<std::size_t>(member)] = members;
                ++runs[static_cast<std::size_t>(member)];
            }, ldpc::detail::TeamJob::EveryMember);
            for (int member = 0; member < kTeam; ++member) {
                const bool ran = member < width;
                errors += seen[static_cast<std::size_t>(member)] != (ran ? payload : 0) ||
                          widths[static_cast<std::size_t>(member)] != (ran ? width : 0);
            }
        };
        int expected[kTeam] = {};
        for (int n = 1; n <= 2000; ++n) {
            payload = n;
            const int width = n % 3 == 0 ? kTeam / 2 : kTeam;
            job(width);
            for (int member = 0; member < width; ++member) ++expected[member];
        }
        if constexpr (ldpc::detail::kSpinWaitBlocks) {
            for (int n = 0; n < 64; ++n) {
                while (team.sleeping() != kTeam - 1) std::this_thread::yield();
                payload = 3000 + n;
                job(kTeam);
                for (int member = 0; member < kTeam; ++member) ++expected[member];
            }
        }
        for (int member = 0; member < kTeam; ++member) errors += runs[static_cast<std::size_t>(member)] != expected[member];
        bool lowest = false;
        try {
            team.run(kTeam, [](int member, int) {
                if (member == 2) throw std::runtime_error("member 2");
                if (member == 4) throw std::runtime_error("member 4");
            }, ldpc::detail::TeamJob::EveryMember);
        } catch (const std::runtime_error& error) {
            lowest = std::string(error.what()) == "member 2";
        }
        errors += !lowest;
        payload = 1;
        job(kTeam);
        // Open jobs: the caller, at most once each worker below the width, nobody else, and nobody still inside.
        std::array<std::atomic<int>, kTeam> entered{};
        std::atomic<int> inside{0}, depth_errors{0};
        for (int n = 1; n <= 2000; ++n) {
            payload = n;
            const int width = n % 3 == 0 ? kTeam / 2 : kTeam;
            for (auto& count : entered) count.store(0);
            team.run(width, [&](int member, int) {
                inside.fetch_add(1);
                depth_errors.fetch_add(ldpc::detail::team_job_depth() != 1 || seen_payload(payload, n));
                entered[static_cast<std::size_t>(member)].fetch_add(1);
                inside.fetch_sub(1);
            });
            errors += inside.load() != 0 || entered[0].load() != 1;
            for (int member = 1; member < kTeam; ++member)
                errors += entered[static_cast<std::size_t>(member)].load() > (member < width ? 1 : 0);
        }
        errors += depth_errors.load() + (ldpc::detail::team_job_depth() != 0);
        // A held worker is left out of every open job and runs the next every-member job once released.
        ldpc::detail::team_testing_held_member.store(2);
        std::atomic<int> held_runs{0};
        for (int n = 0; n < 200; ++n)
            team.run(kTeam, [&](int member, int) { held_runs.fetch_add(member == 2); });
        errors += held_runs.load() != 0;
        ldpc::detail::team_testing_held_member.store(0);
        team.run(kTeam, [&](int member, int) { held_runs.fetch_add(member == 2); },
                 ldpc::detail::TeamJob::EveryMember);
        errors += held_runs.load() != 1;
        payload = 1;
        job(kTeam);
        // A wake that reaches no sleeper (the test seam drops the job's one, as a semaphore permit taken by another
        // worker would be lost): every worker is blocked untimed, so only the close's second wake brings them.
        if constexpr (ldpc::detail::kSpinWaitBlocks) {
            while (team.sleeping() != kTeam - 1) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(30));  // past each worker's one timed slice
            while (team.sleeping() != kTeam - 1) std::this_thread::yield();
            ldpc::detail::team_testing_dropped_wakes.store(1);
            payload = 5000;
            job(kTeam);
            errors += ldpc::detail::team_testing_dropped_wakes.load() != 0;
        }
    }
#if defined(__linux__)
    int other = -1;  // a CPU of the original mask outside the caller's narrowed one: a pin there would succeed
    for (int c = 0; c < CPU_SETSIZE && other < 0; ++c)
        if (c != cpu && CPU_ISSET(static_cast<std::size_t>(c), &saved)) other = c;
    if (cpu >= 0 && other >= 0) {
        // Places of which one is no CPU number pin no worker: every member keeps the caller's CPU.
        std::vector<int> cpus(kTeam, other);
        cpus[1] = CPU_SETSIZE;
        ldpc::detail::PersistentTeam team(kTeam, cpus, {}, {}, true);
        std::array<int, kTeam> inside{};
        team.run(kTeam, [&](int member, int) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            sched_getaffinity(0, sizeof(mask), &mask);
            inside[static_cast<std::size_t>(member)] = CPU_COUNT(&mask) == 1 && CPU_ISSET(static_cast<std::size_t>(cpu), &mask);
        }, ldpc::detail::TeamJob::EveryMember);
        errors += static_cast<int>(std::count(inside.begin(), inside.end(), 0));
    }
    sched_setaffinity(0, sizeof(saved), &saved);
    // Unbound, CPUs inside the caller's mask pin no worker either: every member keeps the caller's mask. The same
    // CPUs handed as a binding's places pin member m to entry m.
    std::vector<int> mine;
    for (int c = 0; c < CPU_SETSIZE && static_cast<int>(mine.size()) < kTeam; ++c)
        if (CPU_ISSET(static_cast<std::size_t>(c), &saved)) mine.push_back(c);
    if (mine.size() >= 2) {
        const int width = static_cast<int>(mine.size());
        for (const bool places : {false, true}) {
            ldpc::detail::PersistentTeam team(width, mine, {}, {}, places);
            std::array<int, kTeam> placed{};
            team.run(width, [&](int member, int) {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                sched_getaffinity(0, sizeof(mask), &mask);
                const auto at = static_cast<std::size_t>(member);
                placed[at] = member == 0 || (places ? CPU_COUNT(&mask) == 1 &&
                                                          CPU_ISSET(static_cast<std::size_t>(mine[at]), &mask)
                                                    : CPU_EQUAL(&mask, &saved));
            }, ldpc::detail::TeamJob::EveryMember);
            const int wrong = static_cast<int>(std::count(placed.begin(), placed.begin() + width, 0));
            if (wrong != 0)
                std::fprintf(stderr, "persistent team: %d members misplaced (%s)\n", wrong,
                             places ? "a binding's places pin member m to entry m" : "unbound, no worker pins");
            errors += wrong;
        }
    }
#endif
    if (errors != 0) {
        std::fprintf(stderr, "persistent team: %d errors\n", errors);
        return 1;
    }
    return 0;
}

int persistent_team_fork() {
#if defined(__linux__)
    auto team = std::make_unique<ldpc::detail::PersistentTeam>(4);
    std::atomic<int> ran{0};
    const auto every = ldpc::detail::TeamJob::EveryMember;
    team->run(4, [&](int, int) { ran.fetch_add(1); }, every);
    std::fflush(nullptr);
    const pid_t child = fork();
    if (child < 0) {
        std::fprintf(stderr, "persistent team fork: fork failed\n");
        return 1;
    }
    if (child == 0) {
        bool ok = !team->usable();
        team.reset();  // the copied handles are kept unjoined
        {
            ldpc::detail::PersistentTeam fresh(4);
            std::atomic<int> members{0};
            fresh.run(4, [&](int, int) { members.fetch_add(1); }, every);
            fresh.run(2, [&](int, int) { members.fetch_add(1); }, every);
            ok = ok && fresh.usable() && members.load() == 6;
        }  // joined in the child
        _exit(ok ? 0 : 3);
    }
    int status = 0;
    const bool waited = waitpid(child, &status, 0) == child;
    team->run(4, [&](int, int) { ran.fetch_add(1); }, every);
    if (!waited || !WIFEXITED(status) || WEXITSTATUS(status) != 0 || ran.load() != 8 || !team->usable()) {
        std::fprintf(stderr, "persistent team fork: child status %d, parent members %d\n", status, ran.load());
        return 1;
    }
    // The calling thread's teams: a child that never runs a job exits normally, and exit() destroys the inherited,
    // unusable team in the thread's destructor.
    auto& teams = ldpc::detail::calling_thread_teams();
    teams.push_back(std::make_unique<ldpc::detail::PersistentTeam>(4));
    teams.back()->run(4, [&](int, int) { ran.fetch_add(1); }, every);
    std::fflush(nullptr);
    const pid_t quiet = fork();
    if (quiet < 0) {
        std::fprintf(stderr, "persistent team fork: fork failed\n");
        return 1;
    }
    if (quiet == 0) std::exit(0);
    status = 0;
    if (waitpid(quiet, &status, 0) != quiet || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
        !teams.back()->usable()) {
        std::fprintf(stderr, "persistent team fork: a quiet child exiting normally ended with status %d\n", status);
        return 1;
    }
    teams.clear();
#endif
    return 0;
}

int wake_latency_round() {
#if !defined(__linux__)
    return 77;
#else
    using Clock = std::chrono::steady_clock;
    constexpr int kWakes = 25;
    ldpc::detail::WakeWord word;
    std::atomic<int> armed{-1}, woken{-1};
    std::array<Clock::time_point, kWakes> released{}, returned{};
    std::thread sleeper([&] {
        for (int n = 0; n < kWakes; ++n) {
            const std::uint32_t seen = word.read();
            armed.store(n, std::memory_order_release);
            while (word.read() == seen) (void)word.block(seen, std::chrono::seconds(1));
            returned[static_cast<std::size_t>(n)] = Clock::now();
            woken.store(n, std::memory_order_release);
        }
    });
    for (int n = 0; n < kWakes; ++n) {
        while (armed.load(std::memory_order_acquire) != n) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));  // the stimulus: a block far past any spin
        released[static_cast<std::size_t>(n)] = Clock::now();
        word.wake(1);
        while (woken.load(std::memory_order_acquire) != n) std::this_thread::yield();
    }
    sleeper.join();
    std::array<double, kWakes> late{};
    for (std::size_t n = 0; n < late.size(); ++n)
        late[n] = std::chrono::duration<double, std::micro>(returned[n] - released[n]).count();
    std::sort(late.begin(), late.end());
    const double fifth = late[late.size() * 4 / 5];  // four in five wakes land within it
    std::printf("wake latency: median %.1f us, 80th percentile %.1f us, max %.1f us over %d wakes\n",
                late[late.size() / 2], fifth, late.back(), kWakes);
    return fifth < 5000.0 ? 0 : 1;
#endif
}

int wake_latency() {
    int status = 1;
    for (int round = 0; round < 3 && status == 1; ++round) status = wake_latency_round();
    return status;
}

int placement() {
#if defined(__linux__)
    namespace d = ldpc::detail;
    cpu_set_t saved;
    CPU_ZERO(&saved);
    if (sched_getaffinity(0, sizeof(saved), &saved) != 0) return 77;
    const auto first_of = [](int cpu, const char* leaf) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + leaf;
        std::FILE* handle = std::fopen(path.c_str(), "rb");
        int first = -1;
        if (handle != nullptr) {
            if (std::fscanf(handle, "%d", &first) != 1) first = -1;
            std::fclose(handle);
        }
        return first;
    };
    std::vector<int> core_of, domain_of, cores;  // cores: one allowed CPU of each physical core of the mask
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(static_cast<std::size_t>(cpu), &saved)) continue;
        const int core = first_of(cpu, "topology/thread_siblings_list"), domain = first_of(cpu, "cache/index3/shared_cpu_list");
        if (core < 0 || domain < 0) return 77;
        core_of.resize(static_cast<std::size_t>(cpu) + 1U, -1);
        domain_of.resize(static_cast<std::size_t>(cpu) + 1U, -1);
        core_of[static_cast<std::size_t>(cpu)] = core;
        domain_of[static_cast<std::size_t>(cpu)] = domain;
        if (std::none_of(cores.begin(), cores.end(), [&](int seen) { return core_of[static_cast<std::size_t>(seen)] == core; }))
            cores.push_back(cpu);
    }
    const auto at_core = [&](int cpu) {
        return cpu >= 0 && static_cast<std::size_t>(cpu) < core_of.size() ? core_of[static_cast<std::size_t>(cpu)] : -2;
    };
    std::vector<int> local;  // three cores of one domain
    for (int first : cores) {
        local.clear();
        for (int cpu : cores)
            if (local.size() < 3 && domain_of[static_cast<std::size_t>(cpu)] == domain_of[static_cast<std::size_t>(first)])
                local.push_back(cpu);
        if (local.size() == 3) break;
    }
    if (local.size() < 3) return 77;
    const int a = local[0], b = local[1], c = local[2];
    int errors = 0;
    std::array<int, 3> at{};
    const auto record = [&](int member, int) { at[static_cast<std::size_t>(member)] = sched_getcpu(); };
    const auto expect = [&](int caller_cpu, int one, int two, const char* what) {
        d::team_testing_caller_cpu.store(caller_cpu);
        return [&, one, two, what](d::PersistentTeam& team) {
            at.fill(-1);
            team.run(3, record, d::TeamJob::EveryMember);
            if (at_core(at[1]) != at_core(one) || at_core(at[2]) != at_core(two)) {
                std::fprintf(stderr, "persistent team placement: %s: members on cpus %d, %d\n", what, at[1], at[2]);
                ++errors;
            }
        };
    };
    {
        d::PersistentTeam team(3, {a, b, c}, core_of, domain_of, true);
        expect(a, b, c, "a caller on its own core moves nobody")(team);
        expect(b, a, c, "a caller on member 1's core sends member 1 to the free core")(team);
        expect(b, a, c, "the caller on its new core moves nobody")(team);
        d::team_testing_refuse_pins.store(true);
        expect(c, a, c, "a refused pin keeps member 2 and the table")(team);
        d::team_testing_refuse_pins.store(false);
        expect(c, a, b, "the free core is still b: member 2 moves there, apart from member 1")(team);
        d::team_testing_refuse_pins.store(true);  // free core c: a refused move of member 1, then member 2 moves
        expect(a, a, b, "a refused pin keeps member 1 and the table")(team);
        d::team_testing_refuse_pins.store(false);
        expect(b, a, c, "after that refusal member 2 takes the free core, apart from member 1")(team);
        // Free core b. A narrower job reads no member above its width, so member 2 stays on the caller's core; the
        // next job that includes it moves it.
        d::team_testing_caller_cpu.store(c);
        at.fill(-1);
        team.run(2, record, d::TeamJob::EveryMember);
        expect(c, a, b, "member 2 moves at the first job that includes it and stays apart from member 1")(team);
        // Free core c. A body that throws after a move: the move and the swap stand, and the team runs on.
        d::team_testing_caller_cpu.store(a);
        bool thrown = false;
        try {
            team.run(3, [&](int member, int) {
                at[static_cast<std::size_t>(member)] = sched_getcpu();
                if (member == 0) throw std::runtime_error("placement test body");
            }, d::TeamJob::EveryMember);
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        errors += !thrown;
        expect(a, c, b, "the move before the exception stands, and the reused team keeps it")(team);
        cpu_set_t narrowed = saved;  // the free core is now a's: leave it out of the caller's mask
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (at_core(cpu) == at_core(a)) CPU_CLR(static_cast<std::size_t>(cpu), &narrowed);
        if (sched_setaffinity(0, sizeof(narrowed), &narrowed) == 0) {
            expect(c, c, b, "a free core outside the caller's mask takes nobody")(team);
            sched_setaffinity(0, sizeof(saved), &saved);
        }
    }
    // The caller on member 1's own CPU while member 1 cannot enter (held out of the open job, as a worker that
    // shares its CPU with the caller is): the caller's pin moves it all the same, so a later job whose caller
    // collides with nobody finds member 1 on the core that was the caller's.
    int fourth = -1;
    for (int cpu : cores)
        if (fourth < 0 && cpu != a && cpu != b && cpu != c && domain_of[static_cast<std::size_t>(cpu)] == domain_of[static_cast<std::size_t>(a)])
            fourth = cpu;
    if (fourth >= 0) {
        d::PersistentTeam team(3, {a, b, c}, core_of, domain_of, true);
        expect(a, b, c, "a fresh team: a caller on its own core moves nobody")(team);
        d::team_testing_held_member.store(1);
        d::team_testing_caller_cpu.store(b);
        at.fill(-1);
        team.run(3, record);
        d::team_testing_held_member.store(0);
        if (at[1] != -1) {
            std::fprintf(stderr, "persistent team placement: the held member entered the open job\n");
            ++errors;
        }
        expect(fourth, a, c, "a member left out of the job on the caller's own CPU was moved by the caller")(team);
    }
    // The caller on the SMT sibling of member 1's CPU: the worker can run there, and pins itself as it enters the job.
    int sibling = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE && sibling < 0; ++cpu)
        if (cpu != b && CPU_ISSET(static_cast<std::size_t>(cpu), &saved) && at_core(cpu) == at_core(b)) sibling = cpu;
    if (sibling >= 0) {
        d::PersistentTeam team(3, {a, b, c}, core_of, domain_of, true);
        expect(sibling, a, c, "a caller on the sibling of member 1's CPU sends member 1 to the free core")(team);
        expect(sibling, a, c, "the caller on its new core's sibling moves nobody")(team);
    }
    int other = -1;  // a core of another domain, reserved for the caller of a two-member team
    for (int cpu : cores)
        if (domain_of[static_cast<std::size_t>(cpu)] != domain_of[static_cast<std::size_t>(a)]) {
            other = cpu;
            break;
        }
    if (other >= 0) {
        d::PersistentTeam team(2, {other, a}, core_of, domain_of, true);
        std::array<int, 2> pair{};
        d::team_testing_caller_cpu.store(a);
        team.run(2, [&](int member, int) { pair[static_cast<std::size_t>(member)] = sched_getcpu(); },
                 d::TeamJob::EveryMember);
        if (at_core(pair[1]) != at_core(a)) {
            std::fprintf(stderr, "persistent team placement: a free core in another domain took member 1 (cpu %d)\n", pair[1]);
            ++errors;
        }
    }
    d::team_testing_caller_cpu.store(-1);
    sched_setaffinity(0, sizeof(saved), &saved);
    if (errors != 0) {
        std::fprintf(stderr, "persistent team placement: %d errors\n", errors);
        return 1;
    }
    std::puts("persistent team placement OK");
    return 0;
#else
    return 77;
#endif
}

}  // namespace

int team_parts() {
    ldpc::detail::TeamParts parts;
    std::atomic<bool> stop{false};
    std::atomic<int> taken{0};  // parts the helpers ran
    std::vector<std::thread> helpers;
    for (int t = 1; t < 4; ++t)
        helpers.emplace_back([&, t] {
            while (!stop.load(std::memory_order_relaxed))
                if (parts.help(t)) taken.fetch_add(1, std::memory_order_relaxed);
                else std::this_thread::yield();
        });
    int errors = 0;
    for (int job = 0; job < 4000 || (taken.load(std::memory_order_relaxed) < 100 && job < 1 << 26); ++job) {
        const int count = 1 + job % 9, fails = job % 50 == 49 ? job % 4 : -1;
        std::array<int, 9> ran{};  // plain: ordered by run() alone
        bool thrown = false;
        try {
            parts.run(count, 0, [&](int part, int by) {
                if (part == fails) throw std::runtime_error("part");
                for (int hint = 0; hint < 50; ++hint) ldpc::detail::SpinWait::hint();  // long enough for a helper to come
                ran[static_cast<std::size_t>(part)] += part != 0 || by == 0;
            });
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        errors += thrown != (fails >= 0 && fails < count);
        for (int part = 0; part < 9 && !thrown; ++part) errors += ran[static_cast<std::size_t>(part)] != (part < count);
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& helper : helpers) helper.join();
    errors += taken.load() < 100;
    if (errors != 0) std::fprintf(stderr, "team parts: %d errors\n", errors);
    return errors != 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--wake-latency") return wake_latency();
    if (argc > 1 && std::string(argv[1]) == "--placement") return placement();
    if (oversubscribed() != 0 || every_waiter_asleep() != 0 || persistent_team() != 0 || narrow_jobs() != 0 ||
        persistent_team_fork() != 0 || team_parts() != 0) {
        return 1;
    }
    for (int repeat = 0; repeat < 20; ++repeat) {
        if (member_pace(false, false) != 0 || member_pace(true, false) != 0 ||
            member_pace(false, true) != 0 || member_pace(true, true) != 0) {
            return 1;
        }
    }
    std::puts("spin barrier and member pace liveness OK");
    return 0;
}
