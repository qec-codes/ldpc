// persistent_team.hpp
//
// PersistentTeam: worker threads that a calling thread keeps between batch-one calls, so that a call wakes them instead
// of opening an OpenMP region. Every decoder called on that thread shares them (calling_thread_teams, at the end of
// this file). Owners get a team through calling_thread_team.hpp.
//
// - run(width, body) runs body(member, width) on the caller, which is member 0, and on every worker below `width` that
//   enters before the caller's own body returns. Under TeamJob::Open, the default, a body must therefore claim its work
//   dynamically: it must not assume that every member ran. A body that deals work by member index takes
//   TeamJob::EveryMember.
// - One job runs at a time per team, and run() refuses a second one. Check running() first.
// - After the job has closed, the exception of the lowest member is rethrown on the caller.
// - While a thread runs a job, team_job_depth() is not zero, and an owner forms no team there, as inside an OpenMP
//   region.
// - After a fork the child has no workers: usable() is false there and the owner creates a new team.
//
// Header-only and without OpenMP. The comments below describe the entry and the close of a job, how a worker waits, and
// where it is pinned.

#ifndef LDPC_DECODERS_CORE_DETAIL_PERSISTENT_TEAM_HPP
#define LDPC_DECODERS_CORE_DETAIL_PERSISTENT_TEAM_HPP

#include "spin_wait.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(_WIN32)
// The calls of <windows.h> a team needs, declared as they are there, so that no unit sees the rest.
extern "C" __declspec(dllimport) unsigned long __stdcall WaitForSingleObject(void* handle, unsigned long milliseconds);
extern "C" __declspec(dllimport) int __stdcall WaitOnAddress(volatile void* address, void* seen, std::size_t bytes,
                                                             unsigned long milliseconds);
extern "C" __declspec(dllimport) void __stdcall WakeByAddressAll(void* address);
#endif

namespace ldpc::detail {

// A child of a fork cannot use its parent's workers. A team requires successful fork registration.
inline std::atomic<std::uint64_t> fork_epoch_value{0};
inline int fork_epoch_registration() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    static const int registered = pthread_atfork(nullptr, nullptr, [] {
        fork_epoch_value.fetch_add(1, std::memory_order_relaxed);
    });
    return registered;
#else
    return 0;
#endif
}
#ifdef LDPC_PERSISTENT_TEAM_TESTING
// Test seams (a test binary defines the macro): the caller's CPU as the collision rule reads it (-1: the real one),
// and every pin refused while set.
inline std::atomic<int> team_testing_caller_cpu{-1};
inline std::atomic<bool> team_testing_refuse_pins{false};
// The member held out of every open job while set (0: none; -m: every worker from member m up): a worker that is
// late, on demand. An every-member job releases it for that job.
inline std::atomic<int> team_testing_held_member{0};
inline bool team_testing_holds(int member) noexcept {
    const int held = team_testing_held_member.load();
    return held == member || (held < 0 && member >= -held);
}
// The wakes a caller drops while positive: a wake that reached no sleeper, on demand.
inline std::atomic<int> team_testing_dropped_wakes{0};
#endif
inline std::atomic<std::uint64_t>& team_fork_epoch() noexcept {
    (void)fork_epoch_registration();
    return fork_epoch_value;
}

// The team-job depth: how many team jobs the calling thread is inside, the caller through run(), a worker through its body.
inline int& team_job_depth() noexcept {
    thread_local int depth = 0;
    return depth;
}

// How a job treats a member that has not entered it when the caller's own body returns (PersistentTeam).
enum class TeamJob { Open, EveryMember };

// How a job runs. The caller publishes the job and a generation that carries the job's width. A worker below the width
// enters by a compare-exchange on its own slot, runs the body and marks the slot done. A worker at or above the width
// reads no job and is not woken for it. When the caller's own body returns it closes the job (close): it waits for the
// workers that entered and shuts out the ones that have not, after which none can enter. A worker that is descheduled
// or still asleep therefore never holds a call whose work is done. Under TeamJob::EveryMember the caller waits for
// every member below the width.
//
// How a worker waits. Between jobs it follows the policy of spin_wait.hpp: pause polls, 16 yields, then a block. On
// Linux it blocks on a futex word that the caller moves, first for one slice of 10 ms and then without a limit. On
// other C++20 runtimes it waits without a limit on the published generation, which every blocked worker observes; the
// permits of a semaphore could all go to workers above the width. Without C++20 waits it keeps yielding. One wake
// serves the team, and a woken worker with nothing to run blocks again.
//
// How long it spins. The pause bound follows the rhythm of the calls. It starts at 4,096 polls (tens of microseconds)
// and doubles each time a job wakes the worker from a block, up to 2^18 polls (milliseconds, the reach of OpenMP's own
// spin) on a team no wider than the caller's CPUs; a wider team keeps the start. On Linux it returns to the start once
// a slice expires without a job. Calls a few milliseconds apart therefore find the workers spinning, and an idle team
// costs no CPU. A worker above a job's width keeps its wait as it was.
//
// Where a worker runs. Workers are pinned on Linux alone, and only under an OpenMP binding, each to the CPU of its
// place, as the threads of a bound region are. A refused pin leaves the worker on the constructing thread's affinity.
// Without a binding no worker is pinned, so processes that share a mask share its cores as the scheduler places them;
// such a worker calls `started` once, with the CPU the table gives it (runtime::settle_started_thread, for CPUs
// isolated from the scheduler).
//
// When the caller lands on a worker's core. The caller is never pinned, so the scheduler may move it onto the core of a
// pinned worker. A call that finds itself there sends that worker to the core kept free for the caller, the first of
// the CPU list, if that core is in the caller's L3 domain and inside its affinity at that call. On the SMT sibling the
// worker pins itself at its next job. On the worker's own CPU, where the worker cannot run while the caller does, the
// caller pins it before it publishes the job. Once the pin took, the two reservations swap. A swap never crosses an L3
// domain, so every prefix of the table keeps its domains. Only members below the job's width are considered.
//
// How a team ends. stop() releases the workers and joins them. On Windows a thread's teams end inside the loader's
// lock, which a worker needs to begin and to exit, so stop() waits until every worker that has begun has left the team,
// turns the others away at the gate each one passes before it touches the team, and detaches them all. A waiting worker
// must not need that lock either: std::atomic's wait looks Windows' wait up by name at its first call, for which some
// loaders take the lock, so the team waits through the call itself, which is bound when the module loads.
//
// A team whose fork handler cannot be registered does not start (std::system_error).
class PersistentTeam {
public:
    // `cpus`: where they are an OpenMP binding's places (`places`) at least `width` long, member m >= 1 pins itself
    // to cpus[m] when it starts (member 0 is the caller, never pinned; cpus[0] is the core kept free for it);
    // otherwise no member pins, and every worker keeps the constructing thread's affinity, as OpenMP's unbound threads
    // do. `core_of[cpu]` and `domain_of[cpu]`: the physical core and the L3 domain of each CPU id (runtime::TeamCpus),
    // which the caller-collision rule reads. `places`: `cpus` are an OpenMP binding's places, one CPU a place
    // (runtime::bound_team_cpus), the authority for the team's CPUs as they are for a bound region's threads, so they
    // need not lie inside the constructing thread's affinity (libgomp pins a bound native process's leader to its
    // first place), and a team that holds a place a member counts as no wider than its CPUs. A body run on such a team
    // asks OpenMP nothing about places and opens no region: libgomp binds a thread it did not start to the first place
    // the moment it does. `started`: where `cpus` are not a binding's places, member m >= 1 calls it once as it
    // starts, with cpus[m] (wrapping on a table shorter than the team); it may move the calling thread and nothing
    // else.
    explicit PersistentTeam(int width, std::vector<int> cpus = {}, std::vector<int> core_of = {},
                            std::vector<int> domain_of = {}, [[maybe_unused]] bool places = false,
                            void (*started)(int) noexcept = nullptr)
        : width_(std::clamp(width, 1, static_cast<int>(kEveryMember) - 1)), epoch_(registered_epoch()),
          placed_for_(cpus), cpus_(std::move(cpus)), core_of_(std::move(core_of)), domain_of_(std::move(domain_of)) {
        if (places || placed_for_.empty()) started = nullptr;
        if (static_cast<int>(cpus_.size()) < width_) cpus_.clear();
#if defined(__linux__)
        cpu_set_t own;
        CPU_ZERO(&own);
        const bool mask = sched_getaffinity(0, sizeof(own), &own) == 0;
        if ((mask && CPU_COUNT(&own) >= width_) || (places && !cpus_.empty())) long_bound_ = kLongPausePolls;
        if (!places) cpus_.clear();  // unbound: no member pins (class comment)
        for (const int cpu : cpus_)
            if (cpu < 0 || cpu >= CPU_SETSIZE) {
                cpus_.clear();
                break;
            }
#endif
        slots_ = std::make_unique<Slot[]>(static_cast<std::size_t>(width_));
        asleep_ = std::make_unique<std::atomic<std::uint64_t>[]>(asleep_words());
        for (std::size_t word = 0; word < asleep_words(); ++word) asleep_[word].store(0, std::memory_order_relaxed);
        workers_->reserve(static_cast<std::size_t>(width_ - 1));
        try {
            for (int member = 1; member < width_; ++member) {
                const int cpu = cpus_.empty() ? -1 : cpus_[static_cast<std::size_t>(member)];
                const int offered =
                    placed_for_.empty() ? -1 : placed_for_[static_cast<std::size_t>(member) % placed_for_.size()];
#if defined(_WIN32)
                workers_->emplace_back([this, member, cpu, started, offered, gate = gate_] {
                    int waiting = kWaiting;
                    if (!gate[member].compare_exchange_strong(waiting, kBegun, std::memory_order_acq_rel)) return;
#else
                workers_->emplace_back([this, member, cpu, started, offered] {
#endif
                    if (started != nullptr) started(offered);
                    serve(member, cpu);
#if defined(_WIN32)
                    slots_[static_cast<std::size_t>(member)].state.store(kGone, std::memory_order_release);
#endif
                });
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~PersistentTeam() { stop(); }
    PersistentTeam(const PersistentTeam&) = delete;
    PersistentTeam& operator=(const PersistentTeam&) = delete;

    int width() const noexcept { return width_; }
    // The CPU table the team was created for, as given. An owner reuses the team for a table of the same CPUs in any
    // order (a reading lists the reader's own core first); the team keeps its own order.
    const std::vector<int>& placed_for() const noexcept { return placed_for_; }
    bool placed_for(const std::vector<int>& cpus) const noexcept {
        return cpus.size() == placed_for_.size() &&
               std::is_permutation(cpus.begin(), cpus.end(), placed_for_.begin());
    }
    // Whether a job is running now (read on the caller's thread: a call from inside a job finds its team busy).
    bool running() const noexcept { return running_; }
    // Diagnostic: the workers blocked now.
    int sleeping() const noexcept {
        int count = 0;
        for (std::size_t word = 0; word < asleep_words(); ++word)
            count += std::popcount(asleep_[word].load(std::memory_order_acquire));
        return count;
    }
    // False in a child process of the one that created the team (its workers do not exist there).
    bool usable() const noexcept { return epoch_ == team_fork_epoch().load(std::memory_order_relaxed); }

    // body(member, width) on member 0, the caller, and on every worker below `width` (width <= this->width()) that
    // enters the job before the caller's own body returns; under TeamJob::EveryMember on every member below `width`.
    // Returns once the job has closed, then rethrows the lowest member's exception, if any.
    template <class Body>
    void run(int width, const Body& body, TeamJob mode = TeamJob::Open) {
        if (width < 1 || width > width_) throw std::invalid_argument("persistent team: width out of range");
        if (running_) throw std::logic_error("persistent team: a job is already running");
        running_ = true;
        struct Done {
            bool& flag;
            ~Done() {
                flag = false;
                --team_job_depth();
            }
        } done{running_};
        ++team_job_depth();
        Job job;
        job.call = [](const void* context, int member, int members) {
            (*static_cast<const Body*>(context))(member, members);
        };
        job.context = &body;
        job.width = width;
        bool own_cpu = false;
        job.repin_member = cpus_.empty() ? 0 : collided_member(width, job.repin_cpu, own_cpu);
#if defined(__linux__)
        // On the worker's own CPU the worker cannot run while the caller does, so it would take its pin only once the
        // scheduler had parted the two: the caller pins it, before the job is published, and the reservations swap.
        if (job.repin_member != 0 && own_cpu) {
            const auto member = static_cast<std::size_t>(job.repin_member);
            if (pin(job.repin_cpu, (*workers_)[member - 1U].native_handle())) std::swap(cpus_[0], cpus_[member]);
            job.repin_member = 0;
        }
#endif
        // (written only where it changed: a caller that repeats a call leaves the job in every worker's cache)
        if (job != job_) job_ = job;
        errors_.assign(static_cast<std::size_t>(width), nullptr);
        // (written only where it was set: the workers read the stop flag on this line at every job)
        if (repinned_.load(std::memory_order_relaxed)) repinned_.store(false, std::memory_order_relaxed);
        const std::uint64_t count = ++count_;
        // Sequentially consistent with the sleeper's registration and re-read (serve): either the caller sees the
        // sleeper and releases it, or the sleeper sees the new generation and does not block.
        generation_.store((count << kWidthBits) | (mode == TeamJob::EveryMember ? kEveryMember : 0U) |
                              static_cast<std::uint64_t>(width), std::memory_order_seq_cst);
        wake_sleepers(width);
        try {
            body(0, width);
        } catch (...) {
            errors_[0] = std::current_exception();
        }
        close(width, count, mode);
        // The worker's pin took (its done mark, read by the close, orders the flag): the caller's free core is now
        // its, and the caller's core the free one.
        if (job.repin_member != 0 && repinned_.load(std::memory_order_relaxed))
            std::swap(cpus_[0], cpus_[static_cast<std::size_t>(job.repin_member)]);
        for (const auto& error : errors_)
            if (error) std::rethrow_exception(error);
    }

private:
    struct Job {
        void (*call)(const void*, int, int) = nullptr;
        const void* context = nullptr;
        int width = 0;
        int repin_member = 0;  // a worker the caller found on its core (0: none), sent to repin_cpu
        int repin_cpu = -1;
        bool operator==(const Job&) const = default;
    };
    // A waiting worker's first block: the sequentially consistent handshake leaves no wake-up to miss, so the slice
    // only times the pause bound's return to its start (serve), after which the worker waits untimed.
    static constexpr std::chrono::microseconds kBlockSlice{10000};
    // The longest pause bound a worker grows to: OpenMP's barrier's reach (MemberPace's await_round), milliseconds.
    static constexpr unsigned kLongPausePolls = 1U << 18;
    // The caller's yields between two wakes sent to a member an every-member job waits for (close).
    static constexpr unsigned kRewakeYields = 64;
    // The generation word: the job's count above its width, with one bit for an every-member job.
    static constexpr unsigned kWidthBits = 16;
    static constexpr std::uint64_t kEveryMember = std::uint64_t{1} << (kWidthBits - 1U);
    static int job_width(std::uint64_t generation) noexcept {
        return static_cast<int>(generation & (kEveryMember - 1U));
    }
    // What two threads write apart lies this far apart: the cache line of Apple's cores and two of the others'.
    static constexpr std::size_t kSharedLine = 128;
    // A member's slot, on a line of its own: (the count of the last job it entered or was left out of) above the
    // phase it reached there. Written by its worker (entered, done) and by the caller's close (left out).
    static constexpr std::uint64_t kEntered = 1, kDone = 2, kLeftOut = 3;
#if defined(_WIN32)
    static constexpr std::uint64_t kGone = ~std::uint64_t{0};  // the worker reads the team no more (stop)
    static constexpr int kWaiting = 0, kBegun = 1, kTurnedAway = 2;  // a worker at the gate (stop)
#endif
    struct alignas(kSharedLine) Slot {
        std::atomic<std::uint64_t> state{0};
    };
    std::size_t asleep_words() const noexcept { return (static_cast<std::size_t>(width_) + 63U) / 64U; }

    // Closes job `count`, on the caller after its own body: one visit of the slots below the width.
    void close(int width, std::uint64_t count, TeamJob mode) noexcept {
        const std::uint64_t done = (count << 2) | kDone, left_out = (count << 2) | kLeftOut;
        SpinWait wait;
        unsigned yields = 0;
        for (;;) {
            // One pass reads every slot, so the lines of the members that are done arrive together.
            bool open = false, absent = false;
            for (int member = 1; member < width; ++member) {
                std::atomic<std::uint64_t>& state = slots_[static_cast<std::size_t>(member)].state;
                std::uint64_t seen = state.load(std::memory_order_relaxed);
                if (seen == done || seen == left_out) continue;
                // Not entered: left out, unless the job needs it. A failed exchange is a worker entering now.
                if ((seen >> 2) < count) {
                    if (mode == TeamJob::Open && state.compare_exchange_strong(seen, left_out, std::memory_order_acq_rel,
                                                                               std::memory_order_acquire)) continue;
                    absent = absent || (seen >> 2) < count;
                }
                open = true;
            }
            if (!open) break;
            if (!wait.pause()) {
                // An every-member job waits for a member that has not entered: its wake is sent again every
                // kRewakeYields yields if a notification was dropped.
                if (absent && ++yields % kRewakeYields == 0U) wake_sleepers(width);
                std::this_thread::yield();
            }
        }
        // The members' writes: each done mark once more, in order, now that the lines are here.
        for (int member = 1; member < width; ++member)
            (void)slots_[static_cast<std::size_t>(member)].state.load(std::memory_order_acquire);
    }

    static std::uint64_t registered_epoch() {
        // Without its fork handler a team would read as usable in a child, whose workers do not exist.
        if (const int registered = fork_epoch_registration(); registered != 0)
            throw std::system_error(registered, std::generic_category(), "persistent team: pthread_atfork");
        return team_fork_epoch().load(std::memory_order_relaxed);
    }

    // Workers register as asleep before re-reading the generation. A publication wakes the team
    // when a member below the job's width sleeps. A stop wakes every worker.
    void notify_workers(int sleeping) noexcept {
#if defined(_WIN32)
        (void)sleeping;
        WakeByAddressAll(&generation_);
#elif !defined(__linux__) && defined(__cpp_lib_atomic_wait)
        (void)sleeping;
        generation_.notify_all();
#else
        wake_.wake(sleeping);
#endif
    }

    void wake_sleepers(int width) noexcept {
        int sleeping = 0, members = 0;  // every sleeper, and those below the width
        for (std::size_t word = 0; word < asleep_words(); ++word) {
            std::uint64_t mask = asleep_[word].load(std::memory_order_seq_cst);
            sleeping += std::popcount(mask);
            const std::size_t first = word * 64U;
            if (static_cast<std::size_t>(width) < first + 64U)
                mask &= static_cast<std::size_t>(width) > first
                    ? (std::uint64_t{1} << (static_cast<std::size_t>(width) - first)) - 1U : std::uint64_t{0};
            members += std::popcount(mask);
        }
#ifdef LDPC_PERSISTENT_TEAM_TESTING
        if (members > 0 && team_testing_dropped_wakes.load() > 0) {
            team_testing_dropped_wakes.fetch_sub(1);
            return;
        }
#endif
        if (members > 0) notify_workers(sleeping);
    }

    // Placement only: a refused pin keeps the thread where it was (false).
    static bool pin(int cpu) noexcept {
#if defined(__linux__)
        return pin(cpu, pthread_self());
#else
        (void)cpu;
        return false;
#endif
    }
#if defined(__linux__)
    static bool pin(int cpu, pthread_t thread) noexcept {
#ifdef LDPC_PERSISTENT_TEAM_TESTING
        if (team_testing_refuse_pins.load()) return false;
#endif
        if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(static_cast<std::size_t>(cpu), &one);
        return pthread_setaffinity_np(thread, sizeof(one), &one) == 0;
    }
#endif
    static int lookup(const std::vector<int>& table, int cpu) noexcept {
        return cpu >= 0 && static_cast<std::size_t>(cpu) < table.size() ? table[static_cast<std::size_t>(cpu)] : -1;
    }
    int core_at(int cpu) const noexcept { return lookup(core_of_, cpu); }
    // The caller-collision rule (class comment), on the caller's thread, the only one that reads or writes the table: the
    // member below the job's width pinned to the caller's core, with `destination` the free core's CPU, or 0 where
    // none may move.
    int collided_member(int width, int& destination, bool& own_cpu) const noexcept {
#if defined(__linux__)
        int here = sched_getcpu();
#ifdef LDPC_PERSISTENT_TEAM_TESTING
        if (const int forced = team_testing_caller_cpu.load(); forced >= 0) here = forced;
#endif
        const int core = core_at(here), domain = lookup(domain_of_, here);
        if (core < 0 || domain < 0 || core == core_at(cpus_[0]) || domain != lookup(domain_of_, cpus_[0])) return 0;
        for (int member = 1; member < width; ++member) {
            if (core_at(cpus_[static_cast<std::size_t>(member)]) != core) continue;
            cpu_set_t own;
            CPU_ZERO(&own);
            if (sched_getaffinity(0, sizeof(own), &own) != 0 || !CPU_ISSET(static_cast<std::size_t>(cpus_[0]), &own))
                return 0;
            destination = cpus_[0];
            own_cpu = cpus_[static_cast<std::size_t>(member)] == here;
            return member;
        }
#else
        (void)width;
        (void)destination;
        (void)own_cpu;
#endif
        return 0;
    }

    void serve(int member, int cpu) {
        pin(cpu);
        std::atomic<std::uint64_t>& state = slots_[static_cast<std::size_t>(member)].state;
        std::atomic<std::uint64_t>& asleep = asleep_[static_cast<std::size_t>(member) / 64U];
        const std::uint64_t bit = std::uint64_t{1} << (static_cast<unsigned>(member) % 64U);
        std::uint64_t seen = 0;
        unsigned bound = SpinWait::kPausePolls;  // this worker's pause bound (class comment)
        for (;;) {
            SpinWait wait(bound, SpinWait::kYieldPolls);
            std::uint64_t generation;
            bool blocked = false, expired = false;
            // Until a job whose width covers this member: a narrower one is recorded and the same wait goes on.
            for (;;) {
                generation = generation_.load(std::memory_order_acquire);
                if (generation != seen) {
                    if (stopping_.load(std::memory_order_acquire)) return;
                    if (member < job_width(generation)) break;
                    seen = generation;
                }
                if (!wait.pause()) {
                    asleep.fetch_or(bit, std::memory_order_seq_cst);
#if defined(__linux__) || !defined(__cpp_lib_atomic_wait)
                    const std::uint32_t word = wake_.read();
#endif
                    const std::uint64_t now = generation_.load(std::memory_order_seq_cst);
                    if (now == seen || (member >= job_width(now) && !stopping_.load(std::memory_order_seq_cst))) {
                        seen = now;
                        blocked = true;
                        // A slice that expired with no job ends the timed waits: the worker then waits untimed, so an
                        // idle team costs no CPU (the handshake leaves no wake to miss).
#if defined(_WIN32)
                        static_assert(sizeof(generation_) == sizeof(seen));
                        WaitOnAddress(&generation_, &seen, sizeof(seen), 0xFFFFFFFFUL);  // (no time limit)
#elif !defined(__linux__) && defined(__cpp_lib_atomic_wait)
                        generation_.wait(now, std::memory_order_acquire);
#else
                        if (expired) wake_.wait(word);
                        else expired = !wake_.block(word, kBlockSlice);
#endif
                    }
                    asleep.fetch_and(~bit, std::memory_order_relaxed);
                }
            }
            if (expired) bound = SpinWait::kPausePolls;
            else if (blocked) bound = std::min(2U * bound, long_bound_);
            seen = generation;
#ifdef LDPC_PERSISTENT_TEAM_TESTING
            while (team_testing_holds(member) && !stopping_.load(std::memory_order_acquire) &&
                   (generation_.load(std::memory_order_acquire) & kEveryMember) == 0U)
                std::this_thread::yield();
#endif
            // Enter the job: this slot moves from an older job to (this job, entered), unless the caller's close
            // left it out first.
            const std::uint64_t count = generation >> kWidthBits;
            std::uint64_t held = state.load(std::memory_order_relaxed);
            bool entered = false;
            while ((held >> 2) < count && !entered)
                entered = state.compare_exchange_weak(held, (count << 2) | kEntered, std::memory_order_acq_rel,
                                                      std::memory_order_acquire);
            if (!entered) continue;
            // The job is this worker's until its done mark: the caller's close waits for it.
            const Job job = job_;
            if (job.repin_member == member) repinned_.store(pin(job.repin_cpu), std::memory_order_relaxed);
            ++team_job_depth();
            try {
                job.call(job.context, member, job.width);
            } catch (...) {
                errors_[static_cast<std::size_t>(member)] = std::current_exception();
            }
            --team_job_depth();
            state.store((count << 2) | kDone, std::memory_order_release);
        }
    }

    void stop() noexcept {
        if (!usable()) {
            // A child's copies of its parent's workers name no thread of the child, which may neither join nor
            // detach them: their block is released unowned, allocation-free, and kept for the child's lifetime.
            (void)workers_.release();
            return;
        }
        stopping_.store(true, std::memory_order_seq_cst);
        // A generation every member reads, so every waiting worker meets the stop.
        generation_.store((++count_ << kWidthBits) | kEveryMember | static_cast<std::uint64_t>(width_),
                          std::memory_order_seq_cst);
        notify_workers(static_cast<int>(workers_->size()));
#if defined(_WIN32)
        // (the class comment says why no join; a signalled handle is a worker that the end of the process has stopped)
        for (std::size_t at = 0; at < workers_->size(); ++at) {
            std::thread& worker = (*workers_)[at];
            int waiting = kWaiting;
            if (!gate_[at + 1U].compare_exchange_strong(waiting, kTurnedAway, std::memory_order_acq_rel))
                while (slots_[at + 1U].state.load(std::memory_order_acquire) != kGone &&
                       WaitForSingleObject(worker.native_handle(), 0) != 0)
                    std::this_thread::yield();
            worker.detach();
        }
#else
        for (auto& worker : *workers_)
            if (worker.joinable()) worker.join();
#endif
        workers_->clear();
    }

    int width_;
    std::uint64_t epoch_;
    std::vector<int> placed_for_;  // the table the team was created for (placed_for)
    bool running_ = false;         // a job is running (run, on the caller's thread)
    std::vector<int> cpus_;     // the placement table: written by the constructor, then read and written by run() only
    std::vector<int> core_of_;    // CPU id -> physical core (-1: unknown)
    std::vector<int> domain_of_;  // CPU id -> L3 domain (-1: unknown)
    unsigned long_bound_ = SpinWait::kPausePolls;  // the longest pause bound a worker grows to (kLongPausePolls)
    // The worker handles, in a block of their own so a child abandons them without allocating (stop).
    std::unique_ptr<std::vector<std::thread>> workers_ = std::make_unique<std::vector<std::thread>>();
    std::vector<std::exception_ptr> errors_;
    std::uint64_t count_ = 0;  // the jobs published (run and stop, on the caller's thread)
    std::unique_ptr<Slot[]> slots_;  // [member]; member 0's is unused
#if defined(_WIN32)
    // [member]: the gate, which the workers share, so that one that begins after the team has ended still finds it.
    std::shared_ptr<std::atomic<int>[]> gate_{new std::atomic<int>[static_cast<std::size_t>(width_)]()};
#endif
    // The job, and the generation that publishes it, a line each: the workers wait on the generation's line, and would
    // take a shared one from the caller between its two writes.
    alignas(kSharedLine) Job job_;
    alignas(kSharedLine) std::atomic<std::uint64_t> generation_{0};  // (count << kWidthBits) | the job's width
    alignas(kSharedLine) std::unique_ptr<std::atomic<std::uint64_t>[]> asleep_;  // one bit a member blocked or about to block
    std::atomic<bool> repinned_{false};  // this job's re-pin took (written by that worker before its done mark)
    std::atomic<bool> stopping_{false};
#if defined(__linux__) || !defined(__cpp_lib_atomic_wait)
    WakeWord wake_;
#endif
};

// The calling thread's teams: the teams of one calling thread, which every owner called on that thread runs its
// batch-one team on, at least as wide as the widest team asked of it for the current affinity. Several owners
// called in turn (the sector inners of a window, two decoders of one process) share workers. No idle team's workers
// wait on the cores a working team is pinned to. A new placement after an affinity change and thread exit both
// stop and join the workers. Owners on different threads keep different teams. A call made from inside a running
// job reads the team-job depth and forms no team.
inline std::vector<std::unique_ptr<PersistentTeam>>& calling_thread_teams() noexcept {
    thread_local std::vector<std::unique_ptr<PersistentTeam>> teams;
    return teams;
}

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_DETAIL_PERSISTENT_TEAM_HPP
