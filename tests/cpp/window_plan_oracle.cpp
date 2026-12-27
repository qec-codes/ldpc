// window_plan_oracle.cpp
//
// The compact WindowPlan against the expanded plan it is built from. For every
// window the compact form is re-derived independently here (temporal ranks,
// the window's rank base, relative ranks and rounds, the carried count and the
// entering rows) and compared with its template; materialise(w) is compared
// with the expanded slice (rows, columns, local CSR and CSC, commit and retire
// lists, begin, end and commit end); the original matrix and round labels are
// rebuilt and compared; and each run is checked to reproduce its windows.
// Fixed cases: the empty, INT_MAX-round and unsorted-label plans, PCM(0, 0), a
// no-row plan with columns, a no-column plan with rows, a detectorless
// terminal window, a full window, a counterexample where equal local matrices
// carry different round orders, interleaved row ids that need two lanes
// of steps on two round runs, and unsorted column order within rows. Round
// runs are walked forward and every round's id, ordered rows and L are read
// from the records. A repeating chain keeps its template, run and round-run
// counts flat as the horizon grows. Copies are independent of their source,
// moves construct and assign the source's content, and returned snapshots are
// detached.
#include "support/check.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/window/shared/window_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish, ldpc_test::failures;

namespace {

int compared = 0;
using ldpc::PCM;
using ldpc::WindowPlan;
using ldpc::WindowSlice;
using Expanded = ldpc::window_detail::ExpandedWindowPlan;

bool same_pcm(const PCM& a, const PCM& b) {
    return a.check_count == b.check_count && a.bit_count == b.bit_count && a.csr_ptr == b.csr_ptr &&
           a.csr_ind == b.csr_ind && a.has_csc() == b.has_csc() && a.csc_ptr == b.csc_ptr &&
           a.csc_ind == b.csc_ind && a.csc_edge == b.csc_edge;
}

bool same_slice(const WindowSlice& a, const WindowSlice& b) {
    return same_pcm(a.pcm, b.pcm) && a.rows == b.rows && a.columns == b.columns &&
           a.commit_local_columns == b.commit_local_columns && a.retire_local_rows == b.retire_local_rows &&
           a.begin == b.begin && a.end == b.end && a.commit_end == b.commit_end;
}

// Compare the compact plan with the expanded plan of the same arguments; `label` names the case.
void oracle(const PCM& h, const std::vector<int>& rounds, int count, int window, int stride, const std::string& label) {
    // A geometry the expanded plan refuses is refused alike, with its text.
    std::string refused;
    try {
        (void)Expanded(h, rounds, count, window, stride);
    } catch (const std::exception& error) {
        refused = error.what();
    }
    if (!refused.empty()) {
        std::string what;
        try {
            (void)WindowPlan(h, rounds, count, window, stride);
        } catch (const std::exception& error) {
            what = error.what();
        }
        expect(what == refused, label + ": refusal '" + refused + "', got '" + what + "'");
        return;
    }
    const Expanded expanded(h, rounds, count, window, stride);
    const WindowPlan plan(h, rounds, count, window, stride);
    ++compared;
    const auto& slices = expanded.windows();
    expect(plan.window_count() == slices.size(), label + ": window count");
    expect(plan.check_count() == h.check_count && plan.bit_count() == h.bit_count, label + ": extents");
    // Ranks in (round, id) order and L(t), independently.
    const auto D = static_cast<std::size_t>(h.check_count);
    std::vector<std::int64_t> rank(D);
    for (std::size_t r = 0; r < D; ++r) {
        std::int64_t before = 0;
        for (std::size_t q = 0; q < D; ++q)
            before += rounds[q] < rounds[r] || (rounds[q] == rounds[r] && q < r);
        rank[r] = before;
    }
    const auto L = [&](std::int64_t t) {
        return static_cast<std::int64_t>(std::count_if(rounds.begin(), rounds.end(), [t](int x) { return x < t; }));
    };
    std::size_t capacity = 0;
    for (const auto& s : slices) capacity = std::max(capacity, s.rows.size());
    expect(plan.active_capacity() == capacity, label + ": active capacity");
    // Runs cover the windows in order.
    std::size_t next = 0;
    for (const auto& run : plan.runs()) {
        expect(run.first_window == next && run.count > 0, label + ": runs are contiguous");
        next = run.first_window + run.count;
    }
    expect(next == slices.size(), label + ": runs cover every window");
    std::int64_t previous_end = 0;
    for (std::size_t w = 0; w < slices.size(); ++w) {
        const WindowSlice& s = slices[w];
        expect(same_slice(plan.materialise(w), s), label + ": materialise(" + std::to_string(w) + ")");
        const auto run = std::find_if(plan.runs().begin(), plan.runs().end(), [w](const auto& r) {
            return w >= r.first_window && w < r.first_window + r.count;
        });
        const auto& t = plan.window_template(run->template_id);
        const std::int64_t base = L(s.begin);
        const int carried = static_cast<int>(std::max<std::int64_t>(0, L(previous_end) - base));
        previous_end = s.end;
        std::vector<int> relative_ranks, relative_rounds, entering;
        for (std::size_t i = 0; i < s.rows.size(); ++i) {
            relative_ranks.push_back(static_cast<int>(rank[static_cast<std::size_t>(s.rows[i])] - base));
            relative_rounds.push_back(rounds[static_cast<std::size_t>(s.rows[i])] - s.begin);
            if (relative_ranks.back() >= carried) entering.push_back(static_cast<int>(i));
        }
        expect(t.relative_ranks == relative_ranks && t.relative_rounds == relative_rounds && t.carried == carried &&
                    t.entering_local_rows == entering,
                label + ": template ranks, rounds, carried and entering rows at window " + std::to_string(w));
        expect(t.span == s.end - s.begin && t.commit_span == s.commit_end - s.begin &&
                    t.commit_local_columns == s.commit_local_columns && t.retire_local_rows == s.retire_local_rows,
                label + ": template spans and lists at window " + std::to_string(w));
        const auto k = static_cast<std::int64_t>(w - run->first_window);
        expect(run->rank_origin + k * run->rank_step == base &&
                    run->begin_origin + k * run->begin_step == s.begin,
                label + ": run bases at window " + std::to_string(w));
        // Templates are distinct.
    }
    for (std::size_t a = 0; a < plan.template_count(); ++a)
        for (std::size_t b = a + 1; b < plan.template_count(); ++b)
            expect(!(plan.window_template(a) == plan.window_template(b)), label + ": duplicate templates");
    // Round runs, walked forward: every non-empty round once, in order, with its id, its rows in id order and
    // L(round), each read from the run record (a one-round run keeps zero steps).
    std::vector<int> nonempty(rounds.begin(), rounds.end());
    std::sort(nonempty.begin(), nonempty.end());
    nonempty.erase(std::unique(nonempty.begin(), nonempty.end()), nonempty.end());
    std::size_t walked = 0;
    for (const auto& run : plan.round_runs()) {
        expect(run.count > 0, label + ": an empty round run");
        if (run.count == 1)
            expect(run.round_step == 0 && std::all_of(run.row_step.begin(), run.row_step.end(),
                                                       [](std::int64_t v) { return v == 0; }),
                    label + ": a one-round run with nonzero steps");
        expect(run.row_origin.size() == run.rows && run.row_step.size() == run.rows, label + ": round-run lanes");
        for (std::size_t j = 0; j < run.count; ++j, ++walked) {
            const auto jj = static_cast<std::int64_t>(j);
            const std::int64_t id = run.first_round + jj * run.round_step;
            std::vector<int> expected_rows, got_rows;
            if (walked < nonempty.size())
                for (std::size_t r = 0; r < D; ++r)
                    if (rounds[r] == nonempty[walked]) expected_rows.push_back(static_cast<int>(r));
            for (std::size_t i = 0; i < run.rows; ++i)
                got_rows.push_back(static_cast<int>(run.row_origin[i] + jj * run.row_step[i]));
            expect(walked < nonempty.size() && id == nonempty[walked] && got_rows == expected_rows &&
                        run.rank_origin + jj * static_cast<std::int64_t>(run.rows) == L(id),
                    label + ": round run entry " + std::to_string(walked));
        }
    }
    expect(walked == nonempty.size(), label + ": round runs cover the non-empty rounds");
    expect(same_pcm(plan.materialise_pcm(), expanded.pcm()), label + ": materialise_pcm");
    expect(plan.materialise_detector_rounds() == expanded.detector_rounds(), label + ": detector rounds");
}

// A repetition-code memory: `rounds` rounds of `d` checks, a data fault per qubit a round and a measurement fault
// per check spanning two rounds; columns interleaved by round.
std::pair<PCM, std::vector<int>> chain(int d, int rounds) {
    std::vector<std::vector<int>> entries(static_cast<std::size_t>(d * rounds));
    std::vector<int> labels;
    int column = 0;
    for (int t = 0; t < rounds; ++t) {
        for (int q = 0; q <= d; ++q, ++column) {
            if (q > 0) entries[static_cast<std::size_t>(t * d + q - 1)].push_back(column);
            if (q < d) entries[static_cast<std::size_t>(t * d + q)].push_back(column);
        }
        for (int c = 0; c < d && t + 1 < rounds; ++c, ++column) {
            entries[static_cast<std::size_t>(t * d + c)].push_back(column);
            entries[static_cast<std::size_t>((t + 1) * d + c)].push_back(column);
        }
    }
    for (auto& row : entries) std::sort(row.begin(), row.end());
    for (int r = 0; r < d * rounds; ++r) labels.push_back(r / d);
    return {ldpc_test::pcm_from_rows(column, entries), labels};
}

}  // namespace

int main() {
    // Random sparse matrices with random round labels, every geometry.
    std::mt19937_64 rng(4119);
    for (int trial = 0; trial < 60; ++trial) {
        const int rounds = 1 + static_cast<int>(rng() % 9);
        const int rows = static_cast<int>(rng() % 24), columns = static_cast<int>(rng() % 30);
        std::vector<int> labels(static_cast<std::size_t>(rows));
        for (auto& label : labels) label = static_cast<int>(rng() % static_cast<std::uint64_t>(rounds));
        // A column touches its anchor's round and the next one, so overlap 1 always covers it.
        std::vector<std::vector<int>> entries(static_cast<std::size_t>(rows));
        for (int c = 0; c < columns && rows > 0; ++c) {
            const int anchor = static_cast<int>(rng() % static_cast<std::uint64_t>(rows));
            entries[static_cast<std::size_t>(anchor)].push_back(c);
            for (int r = 0; r < rows; ++r)
                if (r != anchor && rng() % 6 == 0 && labels[static_cast<std::size_t>(r)] -
                                                             labels[static_cast<std::size_t>(anchor)] >= 0 &&
                    labels[static_cast<std::size_t>(r)] - labels[static_cast<std::size_t>(anchor)] <= 1)
                    entries[static_cast<std::size_t>(r)].push_back(c);
        }
        for (auto& row : entries) std::sort(row.begin(), row.end());
        const PCM h = ldpc_test::pcm_from_rows(columns, entries);
        for (const auto& [window, stride] : {std::pair{2, 1}, {3, 1}, {3, 2}, {5, 2}, {rounds, 1}, {rounds + 3, 2}})
            if (stride <= window && (window >= rounds || window - stride >= 1))
                oracle(h, labels, rounds, window, stride, "random " + std::to_string(trial));
    }
    // A repeating chain: exact and compact, with counts flat in the horizon.
    std::vector<std::size_t> counts;
    for (const int rounds : {40, 41, 400, 401}) {
        const auto [h, labels] = chain(5, rounds);
        for (const auto& [window, stride] : {std::pair{3, 1}, {5, 2}, {7, 2}})
            oracle(h, labels, rounds, window, stride, "chain R=" + std::to_string(rounds));
        const WindowPlan plan(h, labels, rounds, 5, 2);
        counts.push_back(plan.template_count() * 10000 + plan.runs().size() * 100 + plan.round_runs().size());
    }
    expect(counts[0] == counts[2] && counts[1] == counts[3], "chain: compact counts grow with the horizon");
    expect(WindowPlan(chain(5, 400).first, chain(5, 400).second, 400, 5, 2).template_count() <= 4,
            "chain: interior windows did not share one template");
    // Fixed cases.
    const int huge = std::numeric_limits<int>::max();
    const PCM empty(0, 0, {0}, {});
    oracle(empty, {}, 1, 1, 1, "PCM(0, 0)");
    oracle(empty, {}, 5, 2, 1, "empty partial");
    const PCM sparse(2, 2, {0, 1, 2}, {0, 1});
    oracle(sparse, {0, huge - 1}, huge, 2, 1, "INT_MAX rounds");
    oracle(sparse, {0, huge - 1}, huge, huge / 2, 1, "INT_MAX wide overlap");
    oracle(empty, {}, huge, 2, 1, "INT_MAX empty");
    oracle(PCM(0, 3, {0}, {}), {}, 4, 2, 1, "no rows, columns");
    oracle(PCM(3, 0, {0, 0, 0, 0}, {}), {0, 1, 2}, 3, 2, 1, "rows, no columns");
    oracle(ldpc_test::pcm_from_rows(4, {{0}, {1}, {2}}), {0, 1, 2}, 3, 2, 1, "detectorless terminal column");
    oracle(ldpc_test::pcm_from_rows(4, {{0, 1}, {1, 2}, {2, 3}, {3}}), {3, 0, 2, 1}, 4, 2, 1, "unsorted labels");
    oracle(ldpc_test::pcm_from_rows(4, {{0, 1}, {1, 2}, {2, 3}, {3}}), {0, 1, 2, 3}, 4, 9, 1, "full window");
    {
        // Equal local identity matrices whose round order differs must not share a template.
        const int n = 12;
        std::vector<std::vector<int>> entries;
        std::vector<int> labels;
        for (int r = 0; r < n; ++r) entries.push_back({r});
        for (int r = 0; r < n; ++r) labels.push_back(r == 2 ? 3 : r == 3 ? 2 : r);
        oracle(ldpc_test::pcm_from_rows(n, entries), labels, n, 4, 2, "permuted rounds counterexample");
    }
    {
        // Two rows a round with ids on two progressions: rows (2t, 2N + 2t) at round t, then rows
        // (2t + 1, 2N + 2t + 1) at round N + t. The two halves' id ranges overlap; each is one round run.
        const int N = 10;
        std::vector<std::vector<int>> entries(4 * static_cast<std::size_t>(N));
        std::vector<int> labels(4 * static_cast<std::size_t>(N));
        for (int t = 0; t < N; ++t)
            for (const auto& [row, round] : {std::pair{2 * t, t}, {2 * N + 2 * t, t}, {2 * t + 1, N + t},
                                             {2 * N + 2 * t + 1, N + t}}) {
                entries[static_cast<std::size_t>(row)] = {row};
                labels[static_cast<std::size_t>(row)] = round;
            }
        const PCM h = ldpc_test::pcm_from_rows(4 * N, entries);
        oracle(h, labels, 2 * N, 3, 1, "two-run interleaved ids");
        const WindowPlan plan(h, labels, 2 * N, 3, 1);
        const auto runs = plan.round_runs();
        expect(runs.size() == 2 && runs[0].count == static_cast<std::size_t>(N) &&
                    runs[1].count == static_cast<std::size_t>(N) && runs[0].first_round == 0 &&
                    runs[1].first_round == N && runs[0].round_step == 1 && runs[1].round_step == 1 &&
                    runs[0].row_origin == std::vector<std::int64_t>{0, 2 * N} &&
                    runs[1].row_origin == std::vector<std::int64_t>{1, 2 * N + 1} &&
                    runs[0].row_step == std::vector<std::int64_t>{2, 2} &&
                    runs[1].row_step == std::vector<std::int64_t>{2, 2} && runs[0].rank_origin == 0 &&
                    runs[1].rank_origin == 2 * N,
                "two-run interleaved ids: round-run structure");
    }
    // Unsorted column order within rows: the validating matrix canonicalises it for both plans.
    oracle(ldpc_test::pcm_from_rows(5, {{3, 0, 1}, {1, 4, 2}, {2, 0, 3}, {4, 3}}), {0, 1, 2, 3}, 4, 3, 1, "unsorted CSR rows");
    // Refusals keep their texts.
    ldpc_test::expect_refusal([&] { WindowPlan(sparse, {0, 1}, 2, 1, 2); }, "commit must be positive and no larger than window");
    ldpc_test::expect_refusal([&] { WindowPlan(sparse, {0, 2}, 2, 1, 1); }, "outside [0, rounds)");
    ldpc_test::expect_refusal([&] { WindowPlan(sparse, {0}, 2, 1, 1); }, "one entry per matrix row");
    ldpc_test::expect_refusal([&] { WindowPlan(ldpc_test::pcm_from_rows(1, {{0}, {0}}), {0, 1}, 2, 1, 1); }, "overlap must cover");
    // Lifetime: a copy is independent of its source; a move constructs or assigns the source's content; returned
    // snapshots are detached. Accessor references are reacquired after every move.
    {
        const auto [h, labels] = chain(3, 20);
        const PCM original = [&] { PCM c = h; c.ensure_csc(); return c; }();
        const auto [other_h, other_labels] = chain(4, 12);
        auto source = std::make_unique<WindowPlan>(h, labels, 20, 5, 2);
        const WindowPlan copy = *source;
        const WindowSlice before = copy.materialise(3);
        const auto count = copy.window_count();
        source.reset();
        expect(same_slice(copy.materialise(3), before) && copy.window_count() == count && count > 3,
                "a copy depends on its source");
        const auto intact = [&](const WindowPlan& plan, const std::string& what) {
            expect(plan.window_count() == count && same_slice(plan.materialise(3), before) &&
                        same_pcm(plan.materialise_pcm(), original) && plan.materialise_detector_rounds() == labels &&
                        plan.runs().size() == copy.runs().size() && plan.round_runs().size() == copy.round_runs().size(),
                    what);
        };
        WindowPlan named(h, labels, 20, 5, 2);
        WindowPlan moved(std::move(named));
        intact(moved, "a move-constructed plan lost its content");
        named = WindowPlan(other_h, other_labels, 12, 5, 2);  // a moved-from plan is assignable again
        WindowPlan assigned(other_h, other_labels, 12, 5, 2);
        assigned = std::move(moved);
        intact(assigned, "a move-assigned plan lost its content");
        expect(named.check_count() == other_h.check_count, "a moved-from plan was not reassigned");
        // A snapshot mutated or with its CSC cleared leaves the plan and later snapshots intact.
        WindowSlice snapshot = assigned.materialise(3);
        snapshot.pcm.csc_ptr.clear();
        snapshot.pcm.csc_edge.clear();
        snapshot.pcm.csc_ind.clear();
        snapshot.rows.assign(snapshot.rows.size(), -1);
        PCM matrix_snapshot = assigned.materialise_pcm();
        matrix_snapshot.csc_ptr.clear();
        matrix_snapshot.csr_ind.assign(matrix_snapshot.csr_ind.size(), 0);
        intact(assigned, "a mutated snapshot reached its plan");
        expect(assigned.materialise_pcm().has_csc() && assigned.materialise(3).pcm.has_csc(),
                "a fresh snapshot lost its CSC");
    }
    expect(compared >= 200, "the oracle compared too few plans: " + std::to_string(compared));
    std::cout << compared << " plans\n";
    return finish();
}
