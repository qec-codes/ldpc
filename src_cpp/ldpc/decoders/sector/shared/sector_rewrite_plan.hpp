// shared/sector_rewrite_plan.hpp
//
// An optional rewrite of a sector's graph into one with fewer edges, prepared before decoding. A row XOR changes the
// basis of the syndrome. A biclique rewrite names the XOR of some columns as a new bit u, appends the row that defines
// it with syndrome 0, and gives u no prior.
//
// - The original group columns stay a prefix, so the parents, the costs, the lift and the observables keep one
//   definition. The CSR and CSC of the plan feed the ordinary kernels and repairs.
// - The search keeps scratch linear in the graph, spends a fixed budget of comparisons and accepts only fewer edges.
//   Nothing is searched or allocated during a decode.
// - The rewrite is exact as a model, but it changes the loops of the graph and so the answers of BP. It promises
//   neither the smallest graph nor fewer logical errors.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWRITE_PLAN_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWRITE_PLAN_HPP

#include "../../../core/error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

namespace ldpc {

enum class SectorDecomposition { Compact, Parent };

struct SectorRewriteOptions {
    int max_bicliques = 0;
    int max_row_xors = 0;
    int candidate_budget = 16384;  // candidate visits and intersection comparisons, per sector
    int min_edge_saving = 1;
};

// Original graphs use detector rows and projection-group columns. Rewritten
// graphs append auxiliary rows/columns; their detector map is -1 and their
// group-parent interval is empty. Only original groups cross the interface.
struct SectorGraph {
    int rows = 0;
    int columns = 0;
    int edge_count = 0;
    int max_row_degree = 0;
    int max_col_degree = 0;
    int singleton_groups = 0;
    std::vector<int> detector_of_row;
    std::vector<int> csr_ptr, csr_ind;
    std::vector<int> csc_ptr, csc_row, csc_edge;
    std::vector<int> group_parent_ptr, group_parent_ind;
};

namespace sector_detail {

class SectorRewritePlan {
public:
    struct RowXor { int target; int source; };

    SectorRewritePlan() = default;
    SectorRewritePlan(const SectorGraph& original, const SectorRewriteOptions& options)
        : original_rows_(original.rows), original_columns_(original.columns) {
        if (options.max_bicliques < 0 || options.max_row_xors < 0 ||
            options.candidate_budget < 0 || options.min_edge_saving < 1) {
            LDPC_THROW("sector rewrite: budgets must be non-negative and min_edge_saving positive");
        }
        if ((!options.max_bicliques && !options.max_row_xors) || !options.candidate_budget) return;
        Rows rows(static_cast<std::size_t>(original.rows));
        for (int r = 0; r < original.rows; ++r) {
            rows[static_cast<std::size_t>(r)].assign(
                original.csr_ind.begin() + original.csr_ptr[static_cast<std::size_t>(r)],
                original.csr_ind.begin() + original.csr_ptr[static_cast<std::size_t>(r) + 1]);
        }
        int remaining = options.candidate_budget;
        for (int i = 0; i < options.max_row_xors && remaining; ++i) {
            const Rows columns = transpose(rows, original.columns);
            RowXor best{-1, -1};
            std::int64_t saving = options.min_edge_saving - 1LL;
            scan_pairs(columns, remaining, [&](int a, int b) {
                std::vector<int> common;
                if (!intersect(rows[static_cast<std::size_t>(a)], rows[static_cast<std::size_t>(b)],
                               common, remaining)) return;
                for (const auto [target, source] : {RowXor{a, b}, RowXor{b, a}}) {
                    const std::int64_t gain = 2LL * static_cast<std::int64_t>(common.size()) -
                        static_cast<std::int64_t>(rows[static_cast<std::size_t>(source)].size());
                    if (gain > saving || (gain == saving && best.target >= 0 &&
                        std::pair{target, source} < std::pair{best.target, best.source})) {
                        saving = gain;
                        best = {target, source};
                    }
                }
            });
            if (best.target < 0) break;
            std::vector<int> replaced;
            const auto& target = rows[static_cast<std::size_t>(best.target)];
            const auto& source = rows[static_cast<std::size_t>(best.source)];
            std::set_symmetric_difference(target.begin(), target.end(), source.begin(), source.end(),
                                          std::back_inserter(replaced));
            rows[static_cast<std::size_t>(best.target)] = std::move(replaced);
            row_xors_.push_back(best);
        }
        auxiliary_ptr_.push_back(0);
        for (int i = 0; i < options.max_bicliques && remaining; ++i) {
            const int count = original.columns + auxiliary_count();
            const Rows columns = transpose(rows, count);
            std::vector<int> best_rows, best_columns;
            std::int64_t saving = options.min_edge_saving - 1LL;
            scan_pairs(columns, remaining, [&](int a, int b) {
                std::vector<int> common;
                if (!intersect(rows[static_cast<std::size_t>(a)], rows[static_cast<std::size_t>(b)],
                               common, remaining) || common.size() < 2) return;
                // Closing the row pair to all rows containing its common
                // columns gives one maximal biclique without a global search.
                int seed = common.front();
                for (int c : common) {
                    if (!remaining) return;
                    --remaining;
                    if (columns[static_cast<std::size_t>(c)].size() <
                        columns[static_cast<std::size_t>(seed)].size()) seed = c;
                }
                if (columns[static_cast<std::size_t>(seed)].size() > static_cast<std::size_t>(remaining)) {
                    remaining = 0;
                    return;
                }
                remaining -= static_cast<int>(columns[static_cast<std::size_t>(seed)].size());
                std::vector<int> shared_rows = columns[static_cast<std::size_t>(seed)];
                for (int c : common) {
                    if (c == seed) continue;
                    std::vector<int> next;
                    if (!intersect(shared_rows, columns[static_cast<std::size_t>(c)], next, remaining)) return;
                    shared_rows = std::move(next);
                }
                const std::int64_t r = static_cast<std::int64_t>(shared_rows.size());
                const std::int64_t c = static_cast<std::int64_t>(common.size());
                const std::int64_t gain = r * c - r - c - 1;
                if (gain > saving || (gain == saving && !best_rows.empty() &&
                    (shared_rows < best_rows || (shared_rows == best_rows && common < best_columns)))) {
                    saving = gain;
                    best_rows = std::move(shared_rows);
                    best_columns = std::move(common);
                }
            });
            if (best_rows.empty()) break;
            if (count == std::numeric_limits<int>::max() ||
                rows.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                best_columns.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) - auxiliary_ind_.size()) {
                LDPC_THROW("sector rewrite: augmented graph exceeds index capacity");
            }
            for (int r : best_rows) {
                const auto& source = rows[static_cast<std::size_t>(r)];
                std::vector<int> replaced;
                std::set_difference(source.begin(), source.end(), best_columns.begin(), best_columns.end(),
                                    std::back_inserter(replaced));
                replaced.push_back(count);
                rows[static_cast<std::size_t>(r)] = std::move(replaced);
            }
            auxiliary_ind_.insert(auxiliary_ind_.end(), best_columns.begin(), best_columns.end());
            auxiliary_ptr_.push_back(static_cast<int>(auxiliary_ind_.size()));
            best_columns.push_back(count);
            rows.push_back(std::move(best_columns));  // XOR(inputs, auxiliary) = 0
        }
        candidate_work_ = options.candidate_budget - remaining;
        if (active()) compile_graph(original, rows);
        else auxiliary_ptr_.clear();  // retain no duplicate graph for a declined rewrite
    }

    bool active() const noexcept { return !row_xors_.empty() || auxiliary_count() != 0; }
    int original_columns() const noexcept { return original_columns_; }
    int auxiliary_count() const noexcept {
        return auxiliary_ptr_.empty() ? 0 : static_cast<int>(auxiliary_ptr_.size()) - 1;
    }
    int biclique_count() const noexcept { return auxiliary_count(); }
    int row_xor_count() const noexcept { return static_cast<int>(row_xors_.size()); }
    int candidate_work() const noexcept { return candidate_work_; }
    const SectorGraph& graph() const noexcept { return graph_; }
    const std::vector<RowXor>& row_xors() const noexcept { return row_xors_; }
    const std::vector<int>& auxiliary_ind() const noexcept { return auxiliary_ind_; }

    // Works for byte syndromes and packed SIMD lane masks, including an
    // in-place call. The caller supplies original_rows + auxiliary_count
    // destination entries. The auxiliary definitions have zero syndrome.
    template <typename Word>
    void transform_syndrome(const Word* source, Word* destination) const noexcept {
        for (int r = 0; r < original_rows_; ++r) destination[r] = source[r];
        for (int r = original_rows_; r < original_rows_ + auxiliary_count(); ++r) destination[r] = Word(0);
        for (const RowXor step : row_xors_) destination[step.target] ^= destination[step.source];
    }

    // Each original assignment has exactly one augmented assignment. These
    // values are checks' deterministic auxiliaries, never independent faults.
    template <typename Word>
    void extend_bits(const Word* source, Word* destination) const noexcept {
        for (int c = 0; c < original_columns_; ++c) destination[c] = source[c];
        for (int i = 0; i < auxiliary_count(); ++i) {
            Word parity = 0;
            for (int k = auxiliary_ptr_[static_cast<std::size_t>(i)];
                 k < auxiliary_ptr_[static_cast<std::size_t>(i) + 1]; ++k) {
                parity ^= destination[auxiliary_ind_[static_cast<std::size_t>(k)]];
            }
            destination[original_columns_ + i] = parity;
        }
    }

private:
    using Rows = std::vector<std::vector<int>>;

    static Rows transpose(const Rows& rows, int count) {
        Rows columns(static_cast<std::size_t>(count));
        for (std::size_t r = 0; r < rows.size(); ++r) {
            for (int c : rows[r]) columns[static_cast<std::size_t>(c)].push_back(static_cast<int>(r));
        }
        return columns;
    }

    // Both lists are canonical. The budget includes
    // comparisons inside wide intersections.
    static bool intersect(const std::vector<int>& a, const std::vector<int>& b,
                          std::vector<int>& out, int& remaining) {
        std::size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (!remaining) return false;
            --remaining;
            if (a[i] == b[j]) { out.push_back(a[i]); ++i; ++j; }
            else if (a[i] < b[j]) ++i;
            else ++j;
        }
        return true;
    }

    template <typename Visit>
    static void scan_pairs(const Rows& columns, int& remaining, Visit visit) {
        for (const auto& incident : columns) {
            for (std::size_t i = 0; i < incident.size(); ++i) {
                for (std::size_t j = i + 1; j < incident.size(); ++j) {
                    if (!remaining) return;
                    --remaining;
                    visit(incident[i], incident[j]);
                }
            }
        }
    }

    void compile_graph(const SectorGraph& original, const Rows& rows) {
        graph_.rows = static_cast<int>(rows.size());
        graph_.columns = original_columns_ + auxiliary_count();
        graph_.singleton_groups = original.singleton_groups;
        graph_.detector_of_row = original.detector_of_row;
        graph_.detector_of_row.resize(rows.size(), -1);
        graph_.group_parent_ind = original.group_parent_ind;
        graph_.group_parent_ptr = original.group_parent_ptr;
        graph_.group_parent_ptr.resize(static_cast<std::size_t>(graph_.columns) + 1,
                                       original.group_parent_ptr.back());
        graph_.csr_ptr.push_back(0);
        for (const auto& row : rows) {
            graph_.csr_ind.insert(graph_.csr_ind.end(), row.begin(), row.end());
            graph_.csr_ptr.push_back(static_cast<int>(graph_.csr_ind.size()));
            graph_.max_row_degree = std::max(graph_.max_row_degree, static_cast<int>(row.size()));
        }
        graph_.edge_count = static_cast<int>(graph_.csr_ind.size());
        graph_.csc_ptr.assign(static_cast<std::size_t>(graph_.columns) + 1, 0);
        for (int c : graph_.csr_ind) ++graph_.csc_ptr[static_cast<std::size_t>(c) + 1];
        for (int c = 0; c < graph_.columns; ++c) {
            graph_.max_col_degree = std::max(graph_.max_col_degree, graph_.csc_ptr[static_cast<std::size_t>(c) + 1]);
            graph_.csc_ptr[static_cast<std::size_t>(c) + 1] += graph_.csc_ptr[static_cast<std::size_t>(c)];
        }
        graph_.csc_row.resize(graph_.csr_ind.size());
        graph_.csc_edge.resize(graph_.csr_ind.size());
        std::vector<int> fill = graph_.csc_ptr;
        for (int r = 0; r < graph_.rows; ++r) {
            for (int e = graph_.csr_ptr[static_cast<std::size_t>(r)];
                 e < graph_.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
                const int c = graph_.csr_ind[static_cast<std::size_t>(e)];
                const auto slot = static_cast<std::size_t>(fill[static_cast<std::size_t>(c)]++);
                graph_.csc_row[slot] = r;
                graph_.csc_edge[slot] = e;
            }
        }
    }

    int original_rows_ = 0;
    int original_columns_ = 0;
    int candidate_work_ = 0;
    std::vector<RowXor> row_xors_;
    std::vector<int> auxiliary_ptr_, auxiliary_ind_;
    SectorGraph graph_;
};

}  // namespace sector_detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_REWRITE_PLAN_HPP
