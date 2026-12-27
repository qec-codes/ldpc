// shared/window_live_cursor.hpp
//
// The rules of order for a live stream on the CPU: which round is pushed next, which window decodes next, whether a
// stream is open, and whether a commitment still waits to be taken. Each rule has its error message here.
//
// WindowDecoder holds the residuals, decodes and builds the commitments, and tells the cursor where the current window
// ends. The rounds come from the plan, one at a time.

#ifndef LDPC_DECODERS_WINDOW_SHARED_WINDOW_LIVE_CURSOR_HPP
#define LDPC_DECODERS_WINDOW_SHARED_WINDOW_LIVE_CURSOR_HPP

#include "window_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ldpc::window_detail {

struct LiveCursor {
    std::size_t window = 0;
    bool active = false, ready = false;

    void refuse_open() const { if (active) LDPC_THROW("window stream is already active"); }
    void begin(const WindowPlan& plan) {
        window = run_ = step_ = 0;
        load(plan);
        ready = false;
        active = true;
    }
    void close() noexcept { active = ready = false; }
    void require() const { if (!active) LDPC_THROW("window stream is closed"); }
    void require_unready() const {
        require();
        if (ready) LDPC_THROW("pop the pending window commitment first");
    }
    void require_pending() const {
        require();
        if (!ready) LDPC_THROW("no pending window commitment");
    }
    // The next round's id, or -1 once every round is in; its rows; and its first row's rank.
    int next_round() const { require(); return round_; }
    const std::vector<int>& next_rows() const { require(); return rows_; }
    std::int64_t next_rank() const noexcept { return rank_; }
    // Refuses a push out of order or past the window that must decode first, which ends at `end` (0: every window
    // is decoded).
    void check_push(int round, int end) const {
        require_unready();
        if (round_ < 0 || round != round_)
            LDPC_THROW("window stream requires the next detector round");
        if (round >= end)
            LDPC_THROW("decode and pop the ready window before advancing rounds");
    }
    void advance(const WindowPlan& plan) {
        if (++step_ == plan.round_runs()[run_].count) {
            ++run_;
            step_ = 0;
        }
        load(plan);
    }
    static void check_binary(std::span<const std::uint8_t> values) {
        std::uint8_t high = 0;
        for (const auto value : values) high |= static_cast<std::uint8_t>(value & 0xFEU);
        if (high != 0) LDPC_REFUSE_SYNDROME("syndrome entries must be binary");
    }
    // Whether every round below `end` is in.
    bool rounds_ready(int end) const noexcept { return round_ < 0 || round_ >= end; }
    void acknowledge() { require_pending(); ready = false; ++window; }
    void require_complete(std::size_t windows) const {
        require();
        if (round_ >= 0 || window != windows || ready)
            LDPC_THROW("window stream is incomplete; supply every round and pop every commitment");
    }

private:
    void load(const WindowPlan& plan) {
        rows_.clear();
        round_ = -1;
        if (run_ == plan.round_runs().size()) return;
        const RoundRun& run = plan.round_runs()[run_];
        const auto j = static_cast<std::int64_t>(step_);
        for (std::size_t i = 0; i < run.rows; ++i)
            rows_.push_back(static_cast<int>(run.row_origin[i] + j * run.row_step[i]));
        rank_ = run.rank_origin + j * static_cast<std::int64_t>(run.rows);
        round_ = static_cast<int>(run.first_round + j * run.round_step);
    }

    std::size_t run_ = 0, step_ = 0;  // the next round's run, and its place in the run
    int round_ = -1;
    std::int64_t rank_ = 0;
    std::vector<int> rows_;
};

}  // namespace ldpc::window_detail

#endif
