// team_parts.hpp
//
// Work of one team thread in parts that the team's other threads can take.
//
// - The owner calls run(): it opens the parts, runs part 0 and then every part that is left, and returns once every part
//   has ended.
// - A thread with nothing of its own to do calls help(), at any moment. It runs one part where any is left.
// - A part belongs to whoever takes it first (part 0 to the owner), so the owner never waits for a thread that is late,
//   asleep or absent. It waits only for parts that have begun.
// - The body reads the part's number and the number of the thread that runs it (its scratch). Which thread runs which
//   part must decide no result.
// - The first exception of a part is rethrown by run() after every begun part has ended. Parts not yet begun then
//   return at once.
//
// To share another pass: cut it into parts that write to different places, each several times longer than the hand-off
// (about a tenth of a microsecond between two cores of one cache domain). Header-only, without allocation or OpenMP.

#ifndef LDPC_DECODERS_CORE_DETAIL_TEAM_PARTS_HPP
#define LDPC_DECODERS_CORE_DETAIL_TEAM_PARTS_HPP

#include <atomic>
#include <cstdint>
#include <exception>
#include <thread>
#include <utility>

#include "ldpc/decoders/core/detail/spin_wait.hpp"

namespace ldpc::detail {

class alignas(128) TeamParts {
public:
    template <typename Body>
    void run(int parts, int thread, const Body& body) {
        body_ = &body;
        call_ = +[](const void* b, int part, int by) { (*static_cast<const Body*>(b))(part, by); };
        ended_.store(0, std::memory_order_relaxed);
        // Release: a thread that takes a part reads the body and all that the owner wrote before.
        next_.store((++job_ << 32) | (static_cast<std::uint64_t>(parts) << 16) | 1U, std::memory_order_release);
        int own = 1;
        for (int part = 0; part >= 0; part = take(), own += part >= 0) run_part(part, thread);
        SpinWait wait;
        while (ended_.load(std::memory_order_acquire) != parts - own)  // acquire: what the other threads' parts wrote
            if (!wait.pause()) {
                SpinWait::hint();
                std::this_thread::yield();
            }
        if (failed_.exchange(false, std::memory_order_relaxed)) std::rethrow_exception(std::exchange(error_, nullptr));
    }

    // Whether this call ran a part.
    bool help(int thread) {
        if (!open(next_.load(std::memory_order_relaxed))) return false;
        const int part = take();
        if (part < 0) return false;
        run_part(part, thread);
        ended_.fetch_add(1, std::memory_order_release);  // pairs with run()'s wait
        return true;
    }

    // Between two uses of the team: opened() is false until the owner's next job. It orders nothing.
    void reset() noexcept { next_.store(0, std::memory_order_relaxed); }
    bool opened() const noexcept { return next_.load(std::memory_order_relaxed) != 0; }

private:
    static int part_of(std::uint64_t word) noexcept { return static_cast<int>(word & 0xFFFFU); }
    static bool open(std::uint64_t word) noexcept { return part_of(word) < static_cast<int>((word >> 16) & 0xFFFFU); }

    // The word holds the job, its parts and the next part, so a part taken is a part of the job that is open now, and its
    // owner cannot leave run() before it ends: the taker reads body_ after its claim (acquire, from run()'s release).
    int take() noexcept {
        const std::uint64_t word = next_.fetch_add(1, std::memory_order_acquire);
        return open(word) ? part_of(word) : -1;
    }

    // The flag only picks the first exception and lets later parts return: the owner reads the error once every begun
    // part has ended.
    void run_part(int part, int thread) noexcept {
        if (failed_.load(std::memory_order_relaxed)) return;
        try {
            call_(body_, part, thread);
        } catch (...) {
            if (!failed_.exchange(true, std::memory_order_relaxed)) error_ = std::current_exception();
        }
    }

    std::atomic<std::uint64_t> next_{0};  // [job: 32 | parts: 16 | next part: 16]
    const void* body_ = nullptr;
    void (*call_)(const void*, int, int) = nullptr;
    std::uint64_t job_ = 0;
    std::exception_ptr error_;
    std::atomic<bool> failed_{false};
    alignas(128) std::atomic<int> ended_{0};  // the parts other threads have ended
};

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_CORE_DETAIL_TEAM_PARTS_HPP
