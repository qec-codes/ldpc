// shared/window_active_rows.hpp
//
// Checks a window plan and finds how many rows are in flight at once. A row is active from the first window that reads
// it until it retires.
//
// The check requires that every row enters and retires exactly once, and that every edge of a committed column meets an
// active row, in both sectors, also the one that the proof does not cover. WindowPlan's constructor runs it once;
// afterwards the decoders need only the capacity it returns, in bytes a shot.

#ifndef LDPC_DECODERS_WINDOW_SHARED_WINDOW_ACTIVE_ROWS_HPP
#define LDPC_DECODERS_WINDOW_SHARED_WINDOW_ACTIVE_ROWS_HPP

#include "window_plan_expanded.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ldpc::window_detail {

inline std::size_t certify_active_rows(const ExpandedWindowPlan& plan) {
    std::size_t capacity = 0, active = 0;
    for (const auto& window : plan.windows()) capacity = std::max(capacity, window.rows.size());
    enum : std::uint8_t { kUnseen, kActive, kRetired };
    const auto& pcm = plan.pcm();
    std::vector<std::uint8_t> state(static_cast<std::size_t>(pcm.check_count), kUnseen);
    for (const auto& window : plan.windows()) {
        for (int row : window.rows) {
            auto& s = state[static_cast<std::size_t>(row)];
            if (s == kRetired) LDPC_THROW("window: an active row re-enters after retirement");
            if (s == kActive) continue;
            if (++active > capacity) LDPC_THROW("window: active-row capacity is exhausted");
            s = kActive;
        }
        for (int local : window.commit_local_columns) {
            const auto col = static_cast<std::size_t>(window.columns[static_cast<std::size_t>(local)]);
            for (int edge = pcm.csc_ptr[col]; edge < pcm.csc_ptr[col + 1]; ++edge)
                if (state[static_cast<std::size_t>(pcm.csc_ind[static_cast<std::size_t>(edge)])] != kActive)
                    LDPC_THROW("window: committed detector edge is outside the active rows");
        }
        for (int local : window.retire_local_rows) {
            auto& s = state[static_cast<std::size_t>(window.rows[static_cast<std::size_t>(local)])];
            if (s != kActive) LDPC_THROW("window: a retiring row is not active");
            s = kRetired;
            --active;
        }
    }
    if (std::any_of(state.begin(), state.end(), [](std::uint8_t s) { return s != kRetired; }))
        LDPC_THROW("window: every detector row must retire exactly once");
    return capacity;
}

}  // namespace ldpc::window_detail
#endif  // LDPC_DECODERS_WINDOW_SHARED_WINDOW_ACTIVE_ROWS_HPP
