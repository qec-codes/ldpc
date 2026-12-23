#ifndef LDPC_BP_MIN_SUM_H
#define LDPC_BP_MIN_SUM_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace ldpc::bp {

    /**
     * Flat (array-based) copy of the structure of a parity check matrix, with the message arrays of
     * minimum-sum belief propagation.
     *
     * Edges are numbered row by row, in increasing column order within a row (the order of
     * `iterate_row`). The edges of a column are listed in increasing row order (the order of
     * `iterate_column`). The kernels in BpDecoder that use this layout perform the same
     * floating-point operations, in the same order, as the loops over the linked-list matrix, so
     * their results are identical; only the memory layout and the bookkeeping differ.
     */
    class MinSumLayout {
    public:
        int m = -1;
        int n = -1;
        int num_edges = -1;
        uint64_t structure_edits = 0; // pcm.structure_edits when the layout was built
        bool built = false;
        std::vector<int> row_begin;    // edges of row r: [row_begin[r], row_begin[r + 1])
        std::vector<int> col_begin;    // column c: col_edges[col_begin[c], col_begin[c + 1])
        std::vector<int> col_edges;    // edge ids, column by column
        std::vector<int> col_rows;     // row of col_edges[k]
        std::vector<double> bit_to_check;
        std::vector<double> check_to_bit;

        /**
         * Serial schedule, long rows: for every row the two smallest magnitudes of its
         * bit-to-check messages (and the edges that carry them) and the number of nonpositive
         * messages plus the syndrome bit. Only the parity of `negatives` is used.
         */
        struct RowSummary {
            double smallest, second;
            int smallest_edge, second_edge;
            int negatives;
        };
        bool cached_rows = false;
        std::vector<RowSummary> summaries;
        std::vector<double> incoming;   // scratch: one entry per edge of a column
        std::vector<double> before;     // scratch: one entry per edge of a column

        // Average row weight from which row summaries are cheaper than rescanning the row.
        static constexpr int CACHED_ROW_WEIGHT = 12;

        /**
         * Parallel schedule, iteration 1: the bit-to-check messages are the initial log-likelihood
         * ratios, so before the multiplication by message_sign * alpha each check-to-bit message
         * depends on the syndrome only through the parity of its sign. Recorded per edge for the
         * ratios in `first_llrs`; reset whenever the layout is rebuilt.
         */
        bool first_cached = false;
        std::vector<double> first_llrs;       // initial log-likelihood ratios of the cache
        std::vector<double> first_magnitude;  // check_to_bit before the multiplication
        std::vector<uint8_t> first_parity;    // parity of sgn for a zero syndrome bit
        std::vector<uint8_t> zero_syndrome;

        template<typename SPARSE>
        bool matches(SPARSE &pcm) const {
            return this->built && this->structure_edits == pcm.structure_edits;
        }

        template<typename SPARSE>
        void build(SPARSE &pcm) {
            this->built = true;
            this->structure_edits = pcm.structure_edits;
            this->m = pcm.m;
            this->n = pcm.n;
            this->num_edges = pcm.entry_count();
            this->row_begin.assign(this->m + 1, 0);
            this->col_begin.assign(this->n + 1, 0);
            std::vector<int> edge_cols;
            edge_cols.reserve(this->num_edges);
            for (int r = 0; r < this->m; r++) {
                this->row_begin[r] = static_cast<int>(edge_cols.size());
                for (auto &e: pcm.iterate_row(r)) {
                    edge_cols.push_back(e.col_index);
                    this->col_begin[e.col_index + 1]++;
                }
            }
            this->row_begin[this->m] = static_cast<int>(edge_cols.size());
            this->num_edges = static_cast<int>(edge_cols.size());
            for (int c = 0; c < this->n; c++) {
                this->col_begin[c + 1] += this->col_begin[c];
            }
            // rows are visited in increasing order, so each column receives its edges in increasing row order
            this->col_edges.resize(this->num_edges);
            this->col_rows.resize(this->num_edges);
            std::vector<int> next(this->col_begin.begin(), this->col_begin.end() - 1);
            for (int r = 0; r < this->m; r++) {
                for (int edge = this->row_begin[r]; edge < this->row_begin[r + 1]; edge++) {
                    int k = next[edge_cols[edge]]++;
                    this->col_edges[k] = edge;
                    this->col_rows[k] = r;
                }
            }
            this->bit_to_check.assign(this->num_edges, 0.0);
            this->check_to_bit.assign(this->num_edges, 0.0);

            int max_degree = 0;
            for (int c = 0; c < this->n; c++) {
                max_degree = std::max(max_degree, this->col_begin[c + 1] - this->col_begin[c]);
            }
            this->incoming.assign(max_degree, 0.0);
            this->before.assign(max_degree, 0.0);
            this->cached_rows = this->m > 0 && this->num_edges >= CACHED_ROW_WEIGHT * this->m;
            this->summaries.assign(this->cached_rows ? this->m : 0, RowSummary{});
            this->first_cached = false;
            this->first_magnitude.assign(this->num_edges, 0.0);
            this->first_parity.assign(this->num_edges, 0);
            this->zero_syndrome.assign(this->m, 0);
        }

        /** Recomputes the two smallest magnitudes of row r. */
        void rescan_minima(int r) {
            RowSummary &s = this->summaries[r];
            s.smallest = s.second = std::numeric_limits<double>::max();
            s.smallest_edge = s.second_edge = -1;
            for (int edge = this->row_begin[r]; edge < this->row_begin[r + 1]; edge++) {
                double x = std::abs(this->bit_to_check[edge]);
                if (x < s.smallest) {
                    s.second = s.smallest;
                    s.second_edge = s.smallest_edge;
                    s.smallest = x;
                    s.smallest_edge = edge;
                } else if (x < s.second) {
                    s.second = x;
                    s.second_edge = edge;
                }
            }
        }

        void summarize_row(int r, int syndrome_bit) {
            this->rescan_minima(r);
            int negatives = syndrome_bit;
            for (int edge = this->row_begin[r]; edge < this->row_begin[r + 1]; edge++) {
                if (this->bit_to_check[edge] <= 0) {
                    negatives += 1;
                }
            }
            this->summaries[r].negatives = negatives;
        }

        /** The bit-to-check message of `edge` (in row r) changed from `old_msg` to `new_msg`. */
        void update_summary(int r, int edge, double old_msg, double new_msg) {
            RowSummary &s = this->summaries[r];
            s.negatives += static_cast<int>(new_msg <= 0) - static_cast<int>(old_msg <= 0);
            double x = std::abs(new_msg);
            if (edge == s.smallest_edge) {
                if (x <= s.second) {
                    s.smallest = x;
                } else {
                    this->rescan_minima(r);
                }
            } else if (x < s.smallest) {
                s.second = s.smallest;
                s.second_edge = s.smallest_edge;
                s.smallest = x;
                s.smallest_edge = edge;
            } else if (edge == s.second_edge) {
                if (x <= s.second) {
                    s.second = x;
                } else {
                    this->rescan_minima(r);
                }
            } else if (x < s.second) {
                s.second = x;
                s.second_edge = edge;
            }
        }
    };

} // namespace ldpc::bp

#endif
