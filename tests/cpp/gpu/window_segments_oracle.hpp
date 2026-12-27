// Test-only oracle of the segments a CUDA partial logical window call launches
// on the device: segments of `g` consecutive
// windows of the chunk, or, on the per-run fallback, consecutive windows of
// one plan run, one inner and one pair of variants (the logical rows each
// committed column reaches and the retiring rows the proof reads) cut into
// segments of at most `g` windows. It reads the plan's public form only, so it
// checks the owner's grouping independently.
#pragma once
#include "ldpc/decoders/window/shared/window_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace ldpc_test {
// The patterns of a chunk's segments of g consecutive windows: distinct (inners at each position, length, first,
// last) (the executables a warm owner keeps per cohort and slot).
inline std::size_t window_patterns(const std::vector<const void*>& inner_of_window, std::size_t g) {
    using Pattern = std::tuple<std::vector<const void*>, bool, bool>;
    std::vector<Pattern> patterns;
    const std::size_t k = inner_of_window.size(), segments = (k + g - 1) / g;
    for (std::size_t s = 0; s < segments; ++s) {
        Pattern pattern{std::vector<const void*>(inner_of_window.begin() + std::ptrdiff_t(s * g),
                                                 inner_of_window.begin() + std::ptrdiff_t(std::min(k, (s + 1) * g))),
                        s == 0, s + 1 == segments};
        if (std::find(patterns.begin(), patterns.end(), pattern) == patterns.end()) patterns.push_back(pattern);
    }
    return patterns.size();
}
// A chunk's segment count: ceil(K / g) when segments cross runs (`crossing`), else the per-run fallback below.
inline std::size_t window_segments(const ldpc::WindowPlan& plan, const std::vector<const void*>& inner_of_window,
                                   const ldpc::PCM& logical, std::size_t g,
                                   const std::vector<std::uint8_t>* proof_rows = nullptr, bool crossing = true) {
    if (crossing) return (plan.window_count() + g - 1) / g;
    ldpc::PCM csc = logical;
    csc.ensure_csc();
    using Key = std::tuple<std::size_t, const void*, std::vector<std::vector<int>>, std::vector<int>>;
    std::size_t segments = 0, count = 0;
    Key previous{};
    const auto runs = plan.runs();
    for (std::size_t w = 0; w < plan.window_count(); ++w) {
        std::size_t run = 0;
        while (run + 1 < runs.size() && runs[run + 1].first_window <= w) ++run;
        const auto slice = plan.materialise(w);
        std::vector<std::vector<int>> incidence(static_cast<std::size_t>(logical.check_count));
        for (int local : slice.commit_local_columns) {
            const int column = slice.columns[static_cast<std::size_t>(local)];
            for (int e = csc.csc_ptr[column]; e < csc.csc_ptr[column + 1]; ++e)
                incidence[static_cast<std::size_t>(csc.csc_ind[e])].push_back(local);
        }
        std::vector<int> proof;
        for (int local : slice.retire_local_rows)
            if (!proof_rows || (*proof_rows)[static_cast<std::size_t>(slice.rows[static_cast<std::size_t>(local)])])
                proof.push_back(local);
        Key key{run, inner_of_window[w], std::move(incidence), std::move(proof)};
        if (w && key == previous) {
            ++count;
            continue;
        }
        segments += (count + g - 1) / g;
        count = 1;
        previous = std::move(key);
    }
    return segments + (count + g - 1) / g;
}
}  // namespace ldpc_test
