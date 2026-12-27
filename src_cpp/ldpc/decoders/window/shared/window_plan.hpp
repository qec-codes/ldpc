// shared/window_plan.hpp
//
// WindowPlan, how a long experiment is cut into windows, for the CPU and CUDA
// decoders. It is immutable and holds no decoder and no shot.
//
// - The round of each detector is given by the caller, never inferred from the
//   order of the rows.
// - A column belongs to its earliest detector round. Each round's columns are
//   committed in exactly one window, and the overlap covers all their
//   detectors.
// - The overlap holds every edge of a committed column, so
//   its local edges update all the rows it touches.
// - A single window keeps the original matrix and column order.
// - Every window retires a row or commits a column, except the only window of a
//   matrix with neither. Slicing stops when both run out.
//
// The plan is stored compactly, as distinct window shapes and runs of windows
// that repeat them (see WindowTemplate and WindowPlan below).
//
// A plan is a value: a copy does not depend on its source. A reference or span
// from an accessor ends with its plan, also when the plan is assigned, moved
// from or swapped. materialise*() returns copies. The decoders hold
// std::shared_ptr<const WindowPlan>.

#ifndef LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_HPP
#define LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_HPP

#include "window_active_rows.hpp"
#include "window_plan_expanded.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ldpc {

// One distinct shape of a window, in canonical form. A row's rank is its position in (detector round, row id) order;
// the rows of round t have ranks [L(t), L(t + 1)), where L(t) counts the rows with round below t, and a window's rank
// base is L(begin). Two windows share a template only if every member is equal.
struct WindowTemplate {
    PCM pcm;                                  // local CSR, CSC built
    std::vector<int> commit_local_columns, retire_local_rows;
    int span = 0, commit_span = 0;            // end - begin, commit_end - begin
    std::vector<int> relative_ranks;          // rank(rows[i]) - rank base, local row order
    std::vector<int> relative_rounds;         // round(rows[i]) - begin
    int carried = 0;                          // rows an earlier window loaded
    std::vector<int> entering_local_rows;     // local rows with relative rank >= carried
    bool operator==(const WindowTemplate& o) const {
        return pcm.check_count == o.pcm.check_count && pcm.bit_count == o.pcm.bit_count &&
               pcm.csr_ptr == o.pcm.csr_ptr && pcm.csr_ind == o.pcm.csr_ind &&
               commit_local_columns == o.commit_local_columns && retire_local_rows == o.retire_local_rows &&
               span == o.span && commit_span == o.commit_span && relative_ranks == o.relative_ranks &&
               relative_rounds == o.relative_rounds && carried == o.carried;
    }
};

// Consecutive windows of one template on one affine progression: window
// first_window + k has rows[i] = row_origin[i] + k * row_step[i], columns
// likewise, begin = begin_origin + k * begin_step and rank base
// rank_origin + k * rank_step.
struct WindowRun {
    std::size_t first_window = 0, count = 0, template_id = 0;
    std::vector<std::int64_t> row_origin, row_step, column_origin, column_step;
    std::int64_t begin_origin = 0, begin_step = 0, rank_origin = 0, rank_step = 0;
};

// Consecutive non-empty rounds j = 0..count-1: round id first_round + j *
// round_step, rows row_origin[i] + j * row_step[i] in id order, L(round) =
// rank_origin + j * rows.
struct RoundRun {
    std::int64_t first_round = 0, round_step = 0;
    std::size_t count = 0, rows = 0;
    std::vector<std::int64_t> row_origin, row_step;
    std::int64_t rank_origin = 0;
};

// The compact form. The constructor builds the expanded plan
// (window_plan_expanded.hpp, one slice a window), checks it
// (window_active_rows.hpp) and keeps only:
//
// - templates: the distinct canonical forms of the windows (WindowTemplate).
// - runs: maximal stretches of consecutive windows of one template whose rows,
//   columns, begin and rank base are each exactly affine in the offset k of the
//   window in the run (64-bit; a run of one window has zero steps). Every run
//   reproduces its windows exactly.
// - round runs: maximal stretches of consecutive non-empty rounds with one row
//   count, a constant step of the row ids and L advancing by the row count, for
//   iterating forward over the rounds.
//
// A plan without repetition has one template and one run for each window.
// Preparation sorts the indices and holds every window's slice at
// once; the templates, the runs and the round runs are kept.
class WindowPlan {
public:
    WindowPlan(const PCM& pcm, std::vector<int> detector_rounds,
               int rounds, int window, int commit)
        : check_count_(pcm.check_count), bit_count_(pcm.bit_count), rounds_(rounds),
          window_(window), commit_(commit) {
        const window_detail::ExpandedWindowPlan expanded(pcm, detector_rounds, rounds, window, commit);
        capacity_ = window_detail::certify_active_rows(expanded);
        const auto& rounds_of = expanded.detector_rounds();
        const auto D = static_cast<std::size_t>(check_count_);
        // Each row's rank in (round, id) order, and L(t) by search over the sorted rounds (labels may be sparse).
        std::vector<int> order(D);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return rounds_of[static_cast<std::size_t>(a)] < rounds_of[static_cast<std::size_t>(b)];
        });
        std::vector<std::int64_t> rank(D);
        std::vector<int> sorted_rounds(D);
        for (std::size_t i = 0; i < D; ++i) {
            rank[static_cast<std::size_t>(order[i])] = static_cast<std::int64_t>(i);
            sorted_rounds[i] = rounds_of[static_cast<std::size_t>(order[i])];
        }
        const auto L = [&](std::int64_t t) {
            return static_cast<std::int64_t>(std::lower_bound(sorted_rounds.begin(), sorted_rounds.end(), t) -
                                             sorted_rounds.begin());
        };
        // Templates, interned by content (a hash only buckets), and runs.
        std::multimap<std::uint64_t, std::size_t> interned;
        std::int64_t previous_end = 0;
        for (std::size_t w = 0; w < expanded.windows().size(); ++w) {
            const WindowSlice& s = expanded.windows()[w];
            const std::int64_t base = L(s.begin);
            WindowTemplate t;
            t.pcm = s.pcm;
            t.commit_local_columns = s.commit_local_columns;
            t.retire_local_rows = s.retire_local_rows;
            t.span = s.end - s.begin;
            t.commit_span = s.commit_end - s.begin;
            t.carried = static_cast<int>(std::max<std::int64_t>(0, L(previous_end) - base));
            previous_end = s.end;
            for (std::size_t i = 0; i < s.rows.size(); ++i) {
                const auto row = static_cast<std::size_t>(s.rows[i]);
                t.relative_ranks.push_back(static_cast<int>(rank[row] - base));
                t.relative_rounds.push_back(rounds_of[row] - s.begin);
                if (t.relative_ranks.back() >= t.carried) t.entering_local_rows.push_back(static_cast<int>(i));
            }
            const std::uint64_t key = fingerprint(t);
            std::size_t id = templates_.size();
            for (auto [at, end] = interned.equal_range(key); at != end; ++at)
                if (templates_[at->second] == t) id = at->second;
            if (id == templates_.size()) {
                interned.emplace(key, id);
                templates_.push_back(std::move(t));
            }
            extend_run(w, id, s, base);
        }
        window_count_ = expanded.windows().size();
        // Round runs over the non-empty rounds, each round's rows in id order (the stable rank order).
        for (std::size_t i = 0; i < D;) {
            std::size_t end = i;
            while (end < D && sorted_rounds[end] == sorted_rounds[i]) ++end;
            extend_round_run(sorted_rounds[i], std::vector<int>(order.begin() + static_cast<std::ptrdiff_t>(i),
                                                                order.begin() + static_cast<std::ptrdiff_t>(end)),
                             static_cast<std::int64_t>(i));
            i = end;
        }
        for (auto& tpl : templates_) tpl.pcm.ensure_csc();
    }

    int check_count() const noexcept { return check_count_; }
    int bit_count() const noexcept { return bit_count_; }
    int round_count() const noexcept { return rounds_; }
    int window_size() const noexcept { return window_; }
    int commit() const noexcept { return commit_; }
    bool full_window() const noexcept { return window_ >= rounds_; }
    std::size_t window_count() const noexcept { return window_count_; }
    std::size_t active_capacity() const noexcept { return capacity_; }
    std::size_t template_count() const noexcept { return templates_.size(); }
    const WindowTemplate& window_template(std::size_t t) const {
        if (t >= templates_.size()) throw std::out_of_range("window: template index out of range");
        return templates_[t];
    }
    std::span<const WindowRun> runs() const noexcept { return runs_; }
    std::span<const RoundRun> round_runs() const noexcept { return round_runs_; }
    // The run that holds window w < window_count().
    const WindowRun& run_of(std::size_t w) const {
        auto at = std::upper_bound(runs_.begin(), runs_.end(), w,
                                   [](std::size_t value, const WindowRun& run) { return value < run.first_window; });
        return *(at - 1);
    }

    // Materialised slice of window w (its pcm with CSC built).
    WindowSlice materialise(std::size_t w) const {
        if (w >= window_count_) throw std::out_of_range("window: window index out of range");
        const WindowRun& run = run_of(w);
        const WindowTemplate& t = templates_[run.template_id];
        const auto k = static_cast<std::int64_t>(w - run.first_window);
        WindowSlice s;
        s.pcm = t.pcm;
        s.rows.reserve(run.row_origin.size());
        for (std::size_t i = 0; i < run.row_origin.size(); ++i)
            s.rows.push_back(static_cast<int>(run.row_origin[i] + k * run.row_step[i]));
        s.columns.reserve(run.column_origin.size());
        for (std::size_t j = 0; j < run.column_origin.size(); ++j)
            s.columns.push_back(static_cast<int>(run.column_origin[j] + k * run.column_step[j]));
        s.commit_local_columns = t.commit_local_columns;
        s.retire_local_rows = t.retire_local_rows;
        s.begin = static_cast<int>(run.begin_origin + k * run.begin_step);
        s.end = s.begin + t.span;
        s.commit_end = s.begin + t.commit_span;
        return s;
    }

    // The original matrix: every row's edges, in original order, are its local
    // row in the first window that loads it (the window's entering rows).
    PCM materialise_pcm() const {
        std::vector<std::vector<int>> row_columns(static_cast<std::size_t>(check_count_));
        for (const WindowRun& run : runs_) {
            const WindowTemplate& t = templates_[run.template_id];
            for (std::size_t k = 0; k < run.count; ++k) {
                const auto kk = static_cast<std::int64_t>(k);
                for (int i : t.entering_local_rows) {
                    const auto li = static_cast<std::size_t>(i);
                    auto& out = row_columns[static_cast<std::size_t>(run.row_origin[li] + kk * run.row_step[li])];
                    for (int e = t.pcm.csr_ptr[li]; e < t.pcm.csr_ptr[li + 1]; ++e) {
                        const auto j = static_cast<std::size_t>(t.pcm.csr_ind[static_cast<std::size_t>(e)]);
                        out.push_back(static_cast<int>(run.column_origin[j] + kk * run.column_step[j]));
                    }
                }
            }
        }
        std::vector<int> ptr{0}, ind;
        for (const auto& row : row_columns) {
            ind.insert(ind.end(), row.begin(), row.end());
            ptr.push_back(static_cast<int>(ind.size()));
        }
        PCM pcm(check_count_, bit_count_, ptr, ind);
        pcm.ensure_csc();
        return pcm;
    }

    // One detector round per original row.
    std::vector<int> materialise_detector_rounds() const {
        std::vector<int> out(static_cast<std::size_t>(check_count_), 0);
        for (const RoundRun& run : round_runs_)
            for (std::size_t j = 0; j < run.count; ++j) {
                const auto jj = static_cast<std::int64_t>(j);
                for (std::size_t i = 0; i < run.rows; ++i)
                    out[static_cast<std::size_t>(run.row_origin[i] + jj * run.row_step[i])] =
                        static_cast<int>(run.first_round + jj * run.round_step);
            }
        return out;
    }

private:
    static std::uint64_t fingerprint(const WindowTemplate& t) noexcept {
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&h](std::int64_t v) { h = (h ^ static_cast<std::uint64_t>(v)) * 1099511628211ULL; };
        const auto vec = [&](const std::vector<int>& v) {
            mix(static_cast<std::int64_t>(v.size()));
            for (int x : v) mix(x);
        };
        mix(t.pcm.check_count); mix(t.pcm.bit_count); vec(t.pcm.csr_ptr); vec(t.pcm.csr_ind);
        vec(t.commit_local_columns); vec(t.retire_local_rows); mix(t.span); mix(t.commit_span);
        vec(t.relative_ranks); vec(t.relative_rounds); mix(t.carried);
        return h;
    }

    // Window w joins the open run iff it has the run's template and its lanes are the run's prediction.
    void extend_run(std::size_t w, std::size_t id, const WindowSlice& s, std::int64_t base) {
        if (!runs_.empty()) {
            WindowRun& run = runs_.back();
            if (run.template_id == id) {
                const auto k = static_cast<std::int64_t>(run.count);
                if (run.count == 1) {
                    for (std::size_t i = 0; i < s.rows.size(); ++i) run.row_step[i] = s.rows[i] - run.row_origin[i];
                    for (std::size_t j = 0; j < s.columns.size(); ++j)
                        run.column_step[j] = s.columns[j] - run.column_origin[j];
                    run.begin_step = s.begin - run.begin_origin;
                    run.rank_step = base - run.rank_origin;
                    ++run.count;
                    return;
                }
                bool affine = run.begin_origin + k * run.begin_step == s.begin &&
                              run.rank_origin + k * run.rank_step == base;
                for (std::size_t i = 0; affine && i < s.rows.size(); ++i)
                    affine = run.row_origin[i] + k * run.row_step[i] == s.rows[i];
                for (std::size_t j = 0; affine && j < s.columns.size(); ++j)
                    affine = run.column_origin[j] + k * run.column_step[j] == s.columns[j];
                if (affine) {
                    ++run.count;
                    return;
                }
            }
        }
        WindowRun run;
        run.first_window = w;
        run.count = 1;
        run.template_id = id;
        run.row_origin.assign(s.rows.begin(), s.rows.end());
        run.row_step.assign(s.rows.size(), 0);
        run.column_origin.assign(s.columns.begin(), s.columns.end());
        run.column_step.assign(s.columns.size(), 0);
        run.begin_origin = s.begin;
        run.rank_origin = base;
        runs_.push_back(std::move(run));
    }

    void extend_round_run(int t, const std::vector<int>& rows, std::int64_t rank) {
        if (!round_runs_.empty()) {
            RoundRun& run = round_runs_.back();
            if (run.rows == rows.size()) {
                const auto j = static_cast<std::int64_t>(run.count);
                if (run.count == 1) {
                    run.round_step = t - run.first_round;
                    for (std::size_t i = 0; i < rows.size(); ++i) run.row_step[i] = rows[i] - run.row_origin[i];
                    if (run.rank_origin + static_cast<std::int64_t>(run.rows) == rank) {
                        ++run.count;
                        return;
                    }
                } else {
                    bool affine = run.first_round + j * run.round_step == t &&
                                  run.rank_origin + j * static_cast<std::int64_t>(run.rows) == rank;
                    for (std::size_t i = 0; affine && i < rows.size(); ++i)
                        affine = run.row_origin[i] + j * run.row_step[i] == rows[i];
                    if (affine) {
                        ++run.count;
                        return;
                    }
                }
                if (run.count == 1) {  // a one-round run keeps zero steps
                    run.round_step = 0;
                    std::fill(run.row_step.begin(), run.row_step.end(), 0);
                }
            }
        }
        RoundRun run;
        run.first_round = t;
        run.count = 1;
        run.rows = rows.size();
        run.row_origin.assign(rows.begin(), rows.end());
        run.row_step.assign(rows.size(), 0);
        run.rank_origin = rank;
        round_runs_.push_back(std::move(run));
    }

    int check_count_, bit_count_, rounds_, window_, commit_;
    std::size_t window_count_ = 0, capacity_ = 0;
    std::vector<WindowTemplate> templates_;
    std::vector<WindowRun> runs_;
    std::vector<RoundRun> round_runs_;
};

namespace window_detail {
// Every window's slice, materialised (audits and tests; O(R)).
inline std::vector<WindowSlice> slices(const WindowPlan& plan) {
    std::vector<WindowSlice> out;
    out.reserve(plan.window_count());
    for (std::size_t w = 0; w < plan.window_count(); ++w) out.push_back(plan.materialise(w));
    return out;
}
}  // namespace window_detail

}  // namespace ldpc

#endif  // LDPC_DECODERS_WINDOW_SHARED_WINDOW_PLAN_HPP
