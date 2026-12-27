// shared/window_plan_expanded.hpp
//
// The expanded window plan, one slice for each window. The constructor of
// WindowPlan (window_plan.hpp) builds it, derives the compact form and drops
// it; the decoders never see it. A native test builds it from the same
// arguments as the reference for the compact plan.
//
// window_plan.hpp states the rules of slicing; this file implements them. Not
// public.

#ifndef LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_EXPANDED_HPP
#define LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_EXPANDED_HPP

#include "../../../core/pcm.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace ldpc {

struct WindowSlice {
    PCM pcm;
    std::vector<int> rows;
    std::vector<int> columns;
    std::vector<int> commit_local_columns;
    std::vector<int> retire_local_rows;
    int begin = 0;
    int end = 0;
    int commit_end = 0;
};

namespace window_detail {

class ExpandedWindowPlan {
public:
    ExpandedWindowPlan(const PCM& pcm, std::vector<int> detector_rounds,
               int rounds, int window, int commit)
        : pcm_(pcm.check_count, pcm.bit_count, pcm.csr_ptr, pcm.csr_ind),
          detector_rounds_(std::move(detector_rounds)), rounds_(rounds),
          window_(window), commit_(commit) {
        if (rounds <= 0) LDPC_THROW("window: rounds must be positive");
        if (window <= 0) LDPC_THROW("window: window must be positive");
        if (commit <= 0 || commit > window) {
            LDPC_THROW("window: commit must be positive and no larger than window");
        }
        if (detector_rounds_.size() != static_cast<std::size_t>(pcm_.check_count)) {
            LDPC_THROW("window: detector_rounds must have one entry per matrix row");
        }
        for (int round : detector_rounds_) {
            if (round < 0 || round >= rounds_) {
                LDPC_THROW("window: detector round is outside [0, rounds)");
            }
        }
        pcm_.ensure_csc();
        column_rounds_.resize(static_cast<std::size_t>(pcm_.bit_count), rounds_ - 1);
        for (int col = 0; col < pcm_.bit_count; ++col) {
            int first = rounds_;
            int last = -1;
            for (int edge = pcm_.csc_ptr[static_cast<std::size_t>(col)];
                 edge < pcm_.csc_ptr[static_cast<std::size_t>(col + 1)]; ++edge) {
                const int round = detector_rounds_[static_cast<std::size_t>(
                    pcm_.csc_ind[static_cast<std::size_t>(edge)])];
                first = std::min(first, round);
                last = std::max(last, round);
            }
            // Detector-free columns have no temporal constraint. Keeping them
            // in the final slice preserves their identity and prior semantics.
            if (last >= 0) {
                column_rounds_[static_cast<std::size_t>(col)] = first;
                max_column_span_ = std::max(max_column_span_, last - first);
            }
        }
        if (full_window()) {
            WindowSlice slice;
            slice.pcm = pcm_;
            slice.end = rounds_;
            slice.commit_end = rounds_;
            slice.rows.resize(static_cast<std::size_t>(pcm_.check_count));
            slice.columns.resize(static_cast<std::size_t>(pcm_.bit_count));
            std::iota(slice.rows.begin(), slice.rows.end(), 0);
            std::iota(slice.columns.begin(), slice.columns.end(), 0);
            slice.commit_local_columns = slice.columns;
            slice.retire_local_rows = slice.rows;
            windows_.push_back(std::move(slice));
            return;
        }
        if (window_ - commit_ < max_column_span_) {
            const std::string span = std::to_string(max_column_span_ + 1), width = std::to_string(window_);
            LDPC_THROW("window: overlap must cover the maximum column detector-round span: a fault spans " + span +
                       " rounds, so " + (window_ > max_column_span_
                           ? "window=" + width + " takes a commit region of at most " + std::to_string(window_ - max_column_span_)
                           : "window must be at least " + span + ", got " + width));
        }
        // Index temporal membership once. Scanning the full experiment for
        // every slice makes setup quadratic in its duration, even when the
        // window width stays fixed. Local IDs are sorted back into original
        // matrix order before CSR construction, so this index changes no bit
        // ordering and no inner-decoder tie-break.
        std::vector<int> row_order(static_cast<std::size_t>(pcm_.check_count));
        std::vector<int> column_order(static_cast<std::size_t>(pcm_.bit_count));
        std::iota(row_order.begin(), row_order.end(), 0);
        std::iota(column_order.begin(), column_order.end(), 0);
        const auto rows_by_round = [&](int a, int b) {
            return detector_rounds_[static_cast<std::size_t>(a)] <
                   detector_rounds_[static_cast<std::size_t>(b)];
        };
        const auto columns_by_round = [&](int a, int b) {
            return column_rounds_[static_cast<std::size_t>(a)] <
                   column_rounds_[static_cast<std::size_t>(b)];
        };
        std::sort(row_order.begin(), row_order.end(), rows_by_round);
        std::sort(column_order.begin(), column_order.end(), columns_by_round);
        const auto temporal_slice = [](const std::vector<int>& order,
                                       const std::vector<int>& times,
                                       int begin, int end) {
            const auto compare = [&](int index, int round) {
                return times[static_cast<std::size_t>(index)] < round;
            };
            const auto first = std::lower_bound(order.begin(), order.end(), begin, compare);
            const auto last = std::lower_bound(first, order.end(), end, compare);
            std::vector<int> selected(first, last);
            std::sort(selected.begin(), selected.end());
            return selected;
        };
        std::vector<int> local_columns(static_cast<std::size_t>(pcm_.bit_count), -1);
        for (int begin = 0; begin < rounds_;) {
            // Round of the first index starting at or after begin; -1 once
            // that temporal order is exhausted.
            const auto next_round = [&](const std::vector<int>& order,
                                        const std::vector<int>& times) {
                const auto first = std::lower_bound(order.begin(), order.end(), begin,
                    [&](int index, int round) {
                        return times[static_cast<std::size_t>(index)] < round;
                    });
                return first == order.end() ? -1 :
                    times[static_cast<std::size_t>(*first)];
            };
            const int next_row = next_round(row_order, detector_rounds_);
            const int next_column = next_round(column_order, column_rounds_);
            // Earlier slices retired every row and committed every column
            // before begin. With both orders exhausted, a further slice would
            // have no rows and no columns, so explicit rounds beyond the last
            // label add no terminal window.
            if (next_row < 0 && next_column < 0 && !windows_.empty()) break;
            const int next = std::min(next_row < 0 ? rounds_ - 1 : next_row,
                                      next_column < 0 ? rounds_ - 1 : next_column);
            if (rounds_ - begin > window_ && next - begin >= commit_) {
                // With cold priors, a window that retires no row and commits
                // no column has no observable state. Skip all such windows
                // at once while retaining the original grid of commit regions and the
                // first terminal window. Huge gaps in explicit round labels
                // therefore cost no empty decoder construction or loop.
                const int terminal_distance = rounds_ - window_ - begin;
                const int terminal_steps = (terminal_distance - 1) / commit_ + 1;
                const int event_steps = (next - begin) / commit_;
                begin += std::min(event_steps, terminal_steps) * commit_;
            }
            WindowSlice slice;
            slice.begin = begin;
            // Subtraction avoids overflowing begin + window on valid int inputs.
            slice.end = begin + std::min(window_, rounds_ - begin);
            slice.commit_end = slice.end == rounds_ ? rounds_ : begin + commit_;
            slice.columns = temporal_slice(column_order, column_rounds_, begin, slice.end);
            slice.rows = temporal_slice(row_order, detector_rounds_, begin, slice.end);
            for (std::size_t local = 0; local < slice.columns.size(); ++local) {
                const int col = slice.columns[local];
                const int round = column_rounds_[static_cast<std::size_t>(col)];
                local_columns[static_cast<std::size_t>(col)] = static_cast<int>(local);
                if (round < slice.commit_end) {
                    slice.commit_local_columns.push_back(static_cast<int>(local));
                }
            }
            std::vector<int> row_ptr{0};
            std::vector<int> indices;
            for (std::size_t local = 0; local < slice.rows.size(); ++local) {
                const int row = slice.rows[local];
                const int round = detector_rounds_[static_cast<std::size_t>(row)];
                if (round < slice.commit_end) {
                    slice.retire_local_rows.push_back(static_cast<int>(local));
                }
                for (int edge = pcm_.csr_ptr[static_cast<std::size_t>(row)];
                     edge < pcm_.csr_ptr[static_cast<std::size_t>(row + 1)]; ++edge) {
                    const int col = pcm_.csr_ind[static_cast<std::size_t>(edge)];
                    // A column incident on this row cannot start after the
                    // slice end. Earlier columns were already committed.
                    if (column_rounds_[static_cast<std::size_t>(col)] >= begin) {
                        indices.push_back(local_columns[static_cast<std::size_t>(col)]);
                    }
                }
                row_ptr.push_back(static_cast<int>(indices.size()));
            }
            slice.pcm = PCM(static_cast<int>(slice.rows.size()),
                            static_cast<int>(slice.columns.size()), row_ptr, indices);
            slice.pcm.ensure_csc();
            windows_.push_back(std::move(slice));
            begin = windows_.back().commit_end;
        }
    }

    const PCM& pcm() const noexcept { return pcm_; }
    const std::vector<int>& detector_rounds() const noexcept { return detector_rounds_; }
    const std::vector<WindowSlice>& windows() const noexcept { return windows_; }
    int round_count() const noexcept { return rounds_; }
    int window_size() const noexcept { return window_; }
    int commit() const noexcept { return commit_; }
    bool full_window() const noexcept { return window_ >= rounds_; }

private:
    PCM pcm_;
    std::vector<int> detector_rounds_, column_rounds_;
    std::vector<WindowSlice> windows_;
    int rounds_, window_, commit_;
    int max_column_span_ = 0;
};

}  // namespace window_detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_EXPANDED_HPP
