// spin_wait.hpp
//
// How a thread waits for another thread of its own team: it spins with the
// CPU's pause hint for a bounded number of polls, yields for a few more, then
// blocks until it is woken. A team on dedicated cores never leaves the first
// phase, and a crowded machine gets its CPU back.
//
// - SpinWait: the back-off of one waiter.
// - WakeWord: the block of the third phase.
// - SpinBarrier: a barrier for a team that meets after every step of a fixed
//   schedule (the layer-split member groups of the ensemble).
// - MemberPace: the cutoff and the pace of a team that runs the members of one
//   shot, with the one stop rule that all member teams share.
//
// The persistent team (persistent_team.hpp) and the asynchronous member cohort
// (ensemble/simd/serial_ensemble_dispatch.cpp) use the pieces directly. The
// parts of team_parts.hpp never block: their owner waits only for a part that
// another thread has begun.
//
// To add a wait, poll the word, call SpinWait::pause() between polls, block on
// the word when pause() returns false, and wake it from the thread that changes
// it. Header-only, without allocation or OpenMP.

#ifndef LDPC_DECODERS_CORE_DETAIL_SPIN_WAIT_HPP
#define LDPC_DECODERS_CORE_DETAIL_SPIN_WAIT_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#if defined(__cpp_lib_atomic_wait) && __has_include(<semaphore>)
#include <semaphore>
#endif
#if defined(__linux__)
#include <cerrno>
#include <climits>
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ldpc::detail {

// Whether the third phase blocks (the standard library's atomic wait and
// semaphores) or keeps yielding.
#if defined(__cpp_lib_atomic_wait) && defined(__cpp_lib_semaphore)
inline constexpr bool kSpinWaitBlocks = true;
#else
inline constexpr bool kSpinWaitBlocks = false;
#endif

// One poll's back-off: the pause hint while the first bound lasts, a yield
// while the second does. False once both are spent, and only where
// kSpinWaitBlocks: the caller then blocks on the word it polls. Without an
// atomic wait every further poll yields.
class SpinWait {
public:
    // Polls that only pause. About 4,096 pause latencies (tens of
    // microseconds) is longer than a team step on dedicated cores and short
    // against a scheduler slice.
    static constexpr unsigned kPausePolls = 4096U;
    // Polls that yield before the waiter blocks.
    static constexpr unsigned kYieldPolls = 16U;

    SpinWait() noexcept = default;
    // A waiter whose waits routinely outlast a team step (the batch-one member
    // team's pace, which waits out whole rounds) pauses longer and yields
    // less, as OpenMP's own barrier spins before it blocks: a yield hands a
    // core that a team thread is about to need to whatever else is runnable.
    SpinWait(unsigned pause_polls, unsigned yield_polls) noexcept
        : pause_polls_(pause_polls), yield_polls_(yield_polls) {}

    // The CPU's pause hint alone (x86 `pause`, AArch64 `isb`). An AArch64
    // `yield` costs nothing on a core without SMT (Apple's among them), so a
    // poll budget counted in hints would pass there in a fraction of the time
    // it takes on x86; an instruction barrier waits for the pipeline to
    // drain, a delay that depends on the core and fixes no wall-clock length.
    static void hint() noexcept {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("isb" ::: "memory");
#endif
    }

    bool pause() noexcept {
        if (polls_ < pause_polls_) {
            ++polls_;
            hint();
            return true;
        }
        if (!kSpinWaitBlocks || polls_ < pause_polls_ + yield_polls_) {
            ++polls_;
            std::this_thread::yield();
            return true;
        }
        return false;
    }

private:
    unsigned pause_polls_ = kPausePolls;
    unsigned yield_polls_ = kYieldPolls;
    unsigned polls_ = 0;
};

// On Linux a sleeper blocks on a 32-bit futex word, so a wake reaches it at
// once. Elsewhere it blocks on a std::counting_semaphore, one permit for each
// sleeper the waker saw. The semaphores of MSVC and of libc++ on Windows wake
// promptly, with slices in whole milliseconds; macOS (libc++) and MinGW with
// libstdc++ time their waits with a back-off that can wake a sleeper
// milliseconds late. Without atomic waits and semaphores the third
// phase keeps yielding.
//
// The third phase's block. A sleeper reads the word, re-reads
// its own condition and, if that has not moved, blocks while the word holds the
// value it read, for at most a slice; a waker publishes its condition first and
// then wakes. block() is false when the slice expired; wait() blocks with no
// slice, for a handshake that cannot miss a wake (the persistent team's). On
// Linux wake() moves the word and wakes every thread blocked on it; elsewhere it
// releases one permit per sleeper (`sleepers`), and a permit left over for a
// sleeper that had already timed out wakes a later sleeper early, which re-reads
// its condition and blocks again.
class WakeWord {
public:
    std::uint32_t read() const noexcept { return word_.load(std::memory_order_seq_cst); }

    bool block(std::uint32_t seen, std::chrono::microseconds slice) noexcept {
#if defined(__linux__)
        timespec wait{static_cast<std::time_t>(slice.count() / 1000000),
                      static_cast<long>(slice.count() % 1000000) * 1000L};
        return syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word_), FUTEX_WAIT_PRIVATE, seen, &wait,
                       nullptr, 0) == 0 || errno != ETIMEDOUT;
#elif defined(__cpp_lib_atomic_wait) && defined(__cpp_lib_semaphore)
        (void)seen;
        return permits_.try_acquire_for(slice);
#else
        (void)seen;
        (void)slice;
        std::this_thread::yield();
        return true;
#endif
    }

    void wait(std::uint32_t seen) noexcept {
#if defined(__linux__)
        (void)syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word_), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
#elif defined(__cpp_lib_atomic_wait) && defined(__cpp_lib_semaphore)
        (void)seen;
        permits_.acquire();
#else
        (void)seen;
        std::this_thread::yield();
#endif
    }

    void wake(int sleepers) noexcept {
#if defined(__linux__)
        (void)sleepers;
        word_.fetch_add(1, std::memory_order_seq_cst);
        (void)syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word_), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr,
                      nullptr, 0);
#elif defined(__cpp_lib_atomic_wait) && defined(__cpp_lib_semaphore)
        if (sleepers > 0) permits_.release(sleepers);
#else
        (void)sleepers;
#endif
    }

private:
    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t), "a futex word is 32 bits");
    std::atomic<std::uint32_t> word_{0};
#if !defined(__linux__) && defined(__cpp_lib_atomic_wait) && defined(__cpp_lib_semaphore)
    std::counting_semaphore<> permits_{0};
#endif
};

// A reusable barrier for a team of `count` threads that meets after every step
// of a fixed schedule. A count and a generation; the last arrival resets the
// count and publishes the next generation, whose release orders every write
// the team made before the barrier ahead of every read after it. Every thread
// of the team must arrive at every wait. The waiting loop is out of line, so a
// profile charges waiting to spin() and not to the caller.
//
// The blocking handshake, free on the quiet path. A waiter in the third phase
// counts itself in `sleepers` and blocks on `wake` (WakeWord) for at most
// kBlockSlice; the last arrival publishes the generation with its ordinary
// release store, reads `sleepers` with a plain load and wakes the sleepers it
// sees. The
// arrival orders nothing between its store and its load, so it can miss a
// sleeper that registered in the same instant; that sleeper then wakes at the
// end of its slice, finds the new generation and leaves. A quiet team pays one
// load and a branch per barrier, and a missed wake-up costs at most one slice.
struct alignas(64) SpinBarrier {
    std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> generation{0};
    std::atomic<int> sleepers{0};
    int count = 1;
    WakeWord wake;
    // The longest a sleeper blocks before it re-reads the generation.
    static constexpr std::chrono::microseconds kBlockSlice{500};

    void wait() noexcept {
        const int seen = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == count - 1) {
            arrived.store(0, std::memory_order_relaxed);
            generation.store(seen + 1, std::memory_order_release);
            if constexpr (kSpinWaitBlocks) {
                const int sleeping = sleepers.load(std::memory_order_relaxed);
                if (sleeping > 0) {
                    release_sleepers(sleeping);
                }
            }
            return;
        }
        spin(seen);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline, cold))
#endif
    void release_sleepers(int sleeping) noexcept { wake.wake(sleeping); }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline, cold))
#endif
    void spin(int seen) noexcept {
        SpinWait wait;
        while (generation.load(std::memory_order_acquire) == seen) {
            if (!wait.pause()) {
                sleepers.fetch_add(1, std::memory_order_relaxed);
                const std::uint32_t word = wake.read();
                if (generation.load(std::memory_order_acquire) == seen) {
                    (void)wake.block(word, kBlockSlice);
                }
                sleepers.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }
};

// The member pace: the cutoff and the pace of a batch-one member team, one
// definition for every team that runs a shot's members at once (the float
// member team, and the node-lane, int8 and int16 member teams). An unsplit
// worker advances its members round by round (run_members); under the layer
// split a group of workers advances one member. No team
// barrier across members: each member runs its rounds on its own and, when it
// converges in round r, publishes r + 1 in `proven_round` (publish_proof,
// release). A member about to run round i stops once K members have published
// a proven round <= i (cutoff_reached): the canonical cutoff (the K-th
// smallest proven round, every member proven in that round admitted) is
// then <= i and can only fall, so nothing the member could still prove would
// be admitted.
//
// The complete-round rule's pace (await_round). Under that rule every member
// must reach the cutoff round, so the slowest member is the critical path, and
// a round run ahead of it can only add a tail (a round past the cutoff still
// in flight when the last member proves, which the join waits for) and
// contend for the shared cache. So a member starts round i only once every member still running
// has finished round i - 1: `completed` holds the rounds a member has finished
// (start() sets where it begins) and INT_MAX
// once it will run no more (finished()). The slowest member never waits; a
// fast one parks with no round in flight. This is a per-round pace
// across members: a member that has stopped never holds the
// others, and no round runs past the cutoff, so the members run exactly the
// rounds a round barrier would give them.
//
// The arrival cutoff (`arrival`, `member_cutoff='arrival'`): a proof takes a
// ticket in the order it reaches the team; the first K tickets are the
// candidates (`admitted`, written by the member's own thread and read after
// the team's join), every member stops once K have arrived, and a member runs
// ahead without waiting. A team races only where the runtime granted it two
// or more threads: every thread of the team calls join() with the width it
// was granted (the same in every thread) before its first pace call, and
// racing() reads it. A team granted one thread, or one that never joins, runs
// the complete-round schedule and takes no ticket, so its finaliser admits the
// first K proofs in (round, member id) order. The arrival candidates can
// therefore change with the team's width; the complete-round candidates (every
// proof up to the round of the K-th) cannot.
//
// The all-member shot (`all_members`, K = M). The K-th smallest proven round,
// like the K-th arrival, needs every member proven, so no cutoff can stop a
// member before its own first proof or its budget: no member tests a cutoff,
// waits for the pace or takes a ticket, and only a parked exception stops it
// early.
//
// `failed` is the team's failure flag: a worker that parks an exception sets
// it (release), and every member stops at its next test. Stack storage for
// `Capacity` members; no allocation. Every member a team runs must call
// finished() with INT_MAX before its worker leaves, or a paced member waiting
// on it blocks.
template <std::size_t Capacity>
struct MemberPace {
    std::array<std::atomic<int>, Capacity> proven_round;
    std::array<std::atomic<int>, Capacity> completed;
    std::atomic<bool> failed{false};
    std::atomic<int> arrivals{0};
    std::array<std::uint8_t, Capacity> admitted{};
    int member_count = 0;
    int correction_limit = 1;
    bool all_members = false;
    bool arrival = false;

    MemberPace(int members, int limit, bool arrival_cutoff) noexcept
        : member_count(members),
          correction_limit(limit),
          all_members(limit == members),
          arrival(arrival_cutoff && limit != members) {
        for (int member = 0; member < member_count; ++member) {
            proven_round[static_cast<std::size_t>(member)].store(
                std::numeric_limits<int>::max(), std::memory_order_relaxed);
            completed[static_cast<std::size_t>(member)].store(
                0, std::memory_order_relaxed);
        }
    }

    // The rounds `member` counts as finished when the team opens.
    void start(std::size_t member, int rounds) noexcept {
        completed[member].store(rounds, std::memory_order_relaxed);
    }

    // The granted width, stored by every thread of the team before its first
    // pace call; equal values, so each thread reads its own width back.
    std::atomic<int> width{0};
    void join(int granted) noexcept {
        width.store(granted, std::memory_order_relaxed);
    }
    // Whether the team races (the arrival cutoff above).
    bool racing() const noexcept {
        return arrival && width.load(std::memory_order_relaxed) > 1;
    }

    void publish_proof(std::size_t member, int iteration) noexcept {
        proven_round[member].store(iteration + 1, std::memory_order_release);
        if (racing() &&
            arrivals.fetch_add(1, std::memory_order_acq_rel) <
                correction_limit) {
            admitted[member] = 1U;
        }
    }

    bool cutoff_reached(int iteration) const noexcept {
        if (failed.load(std::memory_order_acquire)) {
            return true;
        }
        if (all_members) {
            return false;
        }
        if (racing()) {
            return arrivals.load(std::memory_order_acquire) >=
                   correction_limit;
        }
        int proven = 0;
        for (int member = 0; member < member_count; ++member) {
            if (proven_round[static_cast<std::size_t>(member)].load(
                    std::memory_order_acquire) <= iteration &&
                ++proven >= correction_limit) {
                return true;
            }
        }
        return false;
    }

    void finished(std::size_t member, int rounds) noexcept {
        // Nothing paces an all-member shot, so nothing reads its rounds.
        if (all_members) {
            return;
        }
        completed[member].store(rounds, std::memory_order_release);
#if defined(__cpp_lib_atomic_wait)
        completed[member].notify_all();
#endif
    }

    // Whether the round may run: false when the stop arrived while waiting,
    // or with the round just waited for (a member publishes its proof before
    // it publishes its finished round, so the stop test after the wait sees
    // every proof of the rounds it waited for).
    bool await_round(int iteration) noexcept {
        if (racing() || all_members) {
            return true;
        }
        // The team wait policy (SpinWait) with OpenMP's barrier's shape: a
        // long pause-only spin (2^18 polls, milliseconds, a round on the
        // large codes), no yield, then block on the finished-round word of the
        // member waited for, which finished() notifies. A yield loop hands the
        // core to whatever else is runnable, and blocking early lets the core
        // idle and another task take it, both of which a member waking for its
        // next round then waits out. A poll reads one word, as
        // OpenMP's barrier does; the stop test (every member's proven round)
        // runs every 256 polls and before the waiter blocks, so a parked
        // member does not keep the load ports of the core its SMT sibling is
        // decoding on busy.
        SpinWait wait(1U << 18, 0U);
        unsigned polls = 0;
        for (int member = 0; member < member_count; ++member) {
            int seen = 0;
            while ((seen = completed[static_cast<std::size_t>(member)].load(
                        std::memory_order_acquire)) < iteration) {
                if ((polls++ & 255U) == 0U && cutoff_reached(iteration)) {
                    return false;
                }
                if (!wait.pause()) {
                    if (cutoff_reached(iteration)) {
                        return false;
                    }
#if defined(__cpp_lib_atomic_wait)
                    completed[static_cast<std::size_t>(member)].wait(
                        seen, std::memory_order_acquire);
#else
                    std::this_thread::yield();
#endif
                }
            }
        }
        return !cutoff_reached(iteration);
    }

    // The paced member loop of the node-lane, int8 and int16 teams (the float
    // team runs its own): this worker's members (`mine`, `owned` of them),
    // round-major, each tested before every round it would run (stopped once
    // the cutoff is reached or the team failed, paced under the complete-round
    // rule), then run by `round(member, iteration)`, which answers whether that
    // round proved the member. A round that throws parks its exception, sets
    // `failed` and answers false. The worker leaves when none of its members is
    // left; each is finished with INT_MAX.
    template <class Round>
    void run_members(const int* mine, int owned, int max_iterations,
                     Round&& round) {
        std::array<std::uint8_t, Capacity> done{};
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            bool live = false;
            for (int k = 0; k < owned; ++k) {
                const auto slot = static_cast<std::size_t>(k);
                if (done[slot] != 0) {
                    continue;
                }
                const auto id = static_cast<std::size_t>(mine[slot]);
                if (cutoff_reached(iteration) || !await_round(iteration)) {
                    done[slot] = 1U;
                    finished(id, std::numeric_limits<int>::max());
                    continue;
                }
                live = true;
                if (round(mine[slot], iteration)) {
                    done[slot] = 1U;
                    publish_proof(id, iteration);
                    finished(id, std::numeric_limits<int>::max());
                } else {
                    finished(id, iteration + 1);
                }
            }
            if (!live) {
                break;
            }
        }
        for (int k = 0; k < owned; ++k) {
            finished(static_cast<std::size_t>(mine[static_cast<std::size_t>(k)]),
                     std::numeric_limits<int>::max());
        }
    }
};

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_DETAIL_SPIN_WAIT_HPP
