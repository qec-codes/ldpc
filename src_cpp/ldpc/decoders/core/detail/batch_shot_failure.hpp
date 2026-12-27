// batch_shot_failure.hpp
//
// Carries the first failure of a per-shot batch loop out of its parallel
// region. BP, LSD and the repair pipelines run every shot through
// run_contained(), because an exception that leaves an `omp parallel for` body
// ends the process.
//
// - The caller gets the failure with the lowest item index, whatever the number
//   of threads: items below a recorded failure always run.
// - The original exception object is rethrown after the join, so a batch raises
//   the type and the message that the single-shot call raises for that shot.
// - A batch checks shapes, strides and syndrome values on the calling thread
//   first. What can still fail inside the region is an allocation, a repair
//   that leaves a shot unsatisfied, and a solver that refuses a non-finite
//   posterior. The last one no input reaches: BP keeps its posteriors finite
//   and the repair hand-off sanitises its row (bp::sanitize_handoff_llr).
// - Give every item its stable index before its body starts.

#ifndef LDPC_DECODERS_CORE_DETAIL_BATCH_SHOT_FAILURE_HPP
#define LDPC_DECODERS_CORE_DETAIL_BATCH_SHOT_FAILURE_HPP

#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>

namespace ldpc {
namespace detail {


// The first per-shot failure of one batch, captured instead of unwound.
class BatchShotFailure {
public:
    // Items above a recorded failure are skipped; items below it always run.
    // The recorded index can therefore only fall, and no item below the final
    // recorded index is ever skipped, so the exception the caller receives
    // is the one from the lowest failing index, whatever order the workers
    // happened to run in.
    //
    // One relaxed load per item on a line that stays read-shared for a batch
    // that does not fail, and the skip turns the tail of a failing batch into
    // a no-op, since its results are about to be discarded; which shots a
    // failing batch still runs does not depend on
    // the thread count.
    bool skip(std::int64_t index) const noexcept {
        return index > first_failed_.load(std::memory_order_relaxed);
    }

    // Called from inside a catch handler, so current_exception() is that
    // item's own exception. Cold path: a batch that does not fail never takes
    // the lock.
    void capture(std::int64_t index) noexcept {
        const std::lock_guard<std::mutex> guard(mutex_);
        if (index < first_failed_.load(std::memory_order_relaxed)) {
            captured_ = std::current_exception();
            first_failed_.store(index, std::memory_order_relaxed);
        }
    }

    // Whether anything was captured, for callers that must publish a counter
    // or restore state before they raise.
    bool failed() const noexcept {
        return static_cast<bool>(captured_);
    }

    // The captured item's index: every item below it ran. On the calling
    // thread, after the join; meaningful only when failed().
    std::int64_t index() const noexcept {
        return first_failed_.load(std::memory_order_relaxed);
    }

    // On the calling thread, after the region's join has synchronised
    // whatever the workers wrote.
    void rethrow_if_failed() const {
        if (captured_) {
            std::rethrow_exception(captured_);
        }
    }

private:
    std::mutex mutex_;
    std::atomic<std::int64_t> first_failed_{
        std::numeric_limits<std::int64_t>::max()};
    std::exception_ptr captured_;
};


// Run one item with the shared skip/catch order; exceptions reach the caller
// only after the enclosing team has joined.
template <typename Body>
inline void run_contained(BatchShotFailure& failure,
                          std::int64_t index,
                          Body&& body) {
    if (failure.skip(index)) {
        return;
    }
    try {
        body();
    } catch (...) {
        failure.capture(index);
    }
}

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_DETAIL_BATCH_SHOT_FAILURE_HPP
