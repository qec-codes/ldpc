// pcm.hpp
//
// PCM, the sparse binary parity-check matrix that every decoder is built from.
// It is stored as CSR, and the CSR edge order numbers the entries of every
// message buffer. ensure_csc() derives the column view.
//
// - A row holds a column at most once, and the constructor refuses a duplicate:
//   BP would read it as two parallel edges, while the proof and the repair
//   would cancel it over GF(2). The Python boundary reduces repeated entries
//   modulo two before it builds a PCM.
// - The fields are public, mutable and without a lock. Change them, or call
//   ensure_csc() or clear_csc(), only while nothing else reads this PCM.
// - A decoder takes its own copy (core/pcm_graph.hpp), so the caller may change
//   or destroy the PCM once the decoder is constructed.

#ifndef LDPC_CORE_PCM_HPP
#define LDPC_CORE_PCM_HPP

#include "error.hpp"

#include <algorithm>
#include <vector>

namespace ldpc {

class PCM {
public:
    // Matrix dimensions: columns (bits / error mechanisms), rows (parity
    // checks), and non-zero entries (Tanner-graph edges).
    int bit_count;
    int check_count;
    int edge_count;
    // CSR storage - the canonical form.
    std::vector<int> csr_ptr;
    std::vector<int> csr_ind;
    // Derived CSC view - empty until ensure_csc() builds it. csc_edge maps a
    // column entry to its CSR edge, so a column scan addresses the same message
    // buffers as a row scan; csc_ind maps it to its row.
    std::vector<int> csc_ptr;
    std::vector<int> csc_edge;
    std::vector<int> csc_ind;

    // Empty matrix; used for "no logical observables configured" states.
    PCM() : bit_count(0), check_count(0), edge_count(0), csc_built(false) {}

    // Construct from CSR arrays. The arrays are validated eagerly so that
    // decoders can assume a well-formed matrix and skip per-decode checks.
    PCM(int check_count_,
        int bit_count_,
        const std::vector<int>& csr_ptr_,
        const std::vector<int>& csr_ind_)
        : bit_count(bit_count_),
          check_count(check_count_),
          edge_count(static_cast<int>(csr_ind_.size())),
          csr_ptr(csr_ptr_),
          csr_ind(csr_ind_),
          csc_built(false) {
        validate_csr();
    }

    // Build the CSC view if it does not exist yet (idempotent).
    void ensure_csc() {
        if (!csc_built) {
            build_csc();
        }
    }

    // True when the complete three-vector view is valid. For edge_count == 0
    // that is still the bit_count + 1 pointer vector plus two empty vectors.
    bool has_csc() const {
        return csc_built;
    }

    // Drop the whole CSC view. No maintained decoder path calls this. It is
    // exclusive-owner maintenance: no other thread may access this PCM
    // while it runs.
    void clear_csc() {
        csc_ptr.clear();
        csc_edge.clear();
        csc_ind.clear();
        csc_ptr.shrink_to_fit();
        csc_edge.shrink_to_fit();
        csc_ind.shrink_to_fit();
        csc_built = false;
    }

private:
    bool csc_built;

    // Reject malformed CSR input at construction time: monotone row
    // pointers starting at zero, a final pointer matching the index array
    // length, every column index inside [0, bit_count), and no repeated
    // coordinate inside a row. Row order and the caller's within-row column
    // order are retained exactly for already-canonical input.
    //
    // Each occurrence splits the matrix reading:
    // gf2_dense.hpp XORs each occurrence into the packed row, so the
    // column leaves that row over GF(2), while BP gives each occurrence its
    // own Tanner edge and its own message. The two readings disagree, so the
    // array names no decoding problem; tests/cpp/pcm_graph.cpp
    // holds the refusal.
    void validate_csr() const {
        if (check_count < 0 || bit_count < 0) {
            LDPC_THROW("PCM dimensions must be non-negative");
        }
        if (csr_ptr.size() != static_cast<size_t>(check_count) + 1U) {
            LDPC_THROW("csr_ptr length does not match check_count");
        }
        if (csr_ptr.empty() || csr_ptr.front() != 0) {
            LDPC_THROW("csr_ptr must start at zero");
        }
        for (int r = 0; r < check_count; ++r) {
            const int start = csr_ptr[static_cast<size_t>(r)];
            const int end = csr_ptr[static_cast<size_t>(r + 1)];
            if (start < 0 || end < start) {
                LDPC_THROW("csr_ptr must be monotonic");
            }
        }
        if (csr_ptr.back() != static_cast<int>(csr_ind.size())) {
            LDPC_THROW("csr_ptr final entry must equal csr_ind length");
        }
        for (int col : csr_ind) {
            if (col < 0 || col >= bit_count) {
                LDPC_THROW("csr_ind contains column outside PCM bit_count");
            }
        }
        std::vector<int> row_columns;
        for (int row = 0; row < check_count; ++row) {
            const int begin = csr_ptr[static_cast<size_t>(row)];
            const int end = csr_ptr[static_cast<size_t>(row + 1)];
            row_columns.assign(csr_ind.begin() + begin,
                               csr_ind.begin() + end);
            std::sort(row_columns.begin(), row_columns.end());
            if (std::adjacent_find(row_columns.begin(), row_columns.end()) !=
                row_columns.end()) {
                LDPC_THROW(
                    "csr_ind contains a duplicate column within one PCM row");
            }
        }
    }

    // Standard two-pass CSR -> CSC transposition:
    //   1. histogram column occupancies into csc_ptr and prefix-sum them
    //      into column start offsets;
    //   2. walk the CSR edges in order, scattering each edge id (and its
    //      row) into the next free slot of its column via a cursor copy.
    // Within each column, entries end up sorted by row as a consequence of
    // the in-order CSR walk.
    void build_csc() {
        csc_ptr.assign(static_cast<size_t>(bit_count) + 1, 0);
        csc_edge.resize(static_cast<size_t>(edge_count));
        csc_ind.resize(static_cast<size_t>(edge_count));
        for (int k = 0; k < edge_count; ++k) {
            int col = csr_ind[static_cast<size_t>(k)];
            csc_ptr[static_cast<size_t>(col + 1)]++;
        }
        for (int j = 0; j < bit_count; ++j) {
            csc_ptr[static_cast<size_t>(j + 1)] += csc_ptr[static_cast<size_t>(j)];
        }
        std::vector<int> cursor = csc_ptr;
        for (int r = 0; r < check_count; ++r) {
            const int start = csr_ptr[static_cast<size_t>(r)];
            const int end = csr_ptr[static_cast<size_t>(r + 1)];
            for (int k = start; k < end; ++k) {
                const int col = csr_ind[static_cast<size_t>(k)];
                const int idx = cursor[static_cast<size_t>(col)]++;
                csc_edge[static_cast<size_t>(idx)] = k;
                csc_ind[static_cast<size_t>(idx)] = r;
            }
        }
        csc_built = true;
    }
};

}  // namespace ldpc

#endif  // LDPC_CORE_PCM_HPP
