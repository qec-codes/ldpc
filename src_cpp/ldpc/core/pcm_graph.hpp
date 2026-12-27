// pcm_graph.hpp
//
// The immutable copy of a parity-check matrix that a decoder owns. BP, the
// ensembles and the pipelines read this graph; OSD and LSD build their own rows
// and columns from the matrix.
//
// capture_pcm_graph() rebuilds the matrix from the public CSR fields, which
// checks any change the caller made to them, builds the complete column view
// and publishes the result as shared_ptr<const PcmGraph>. A decoder never keeps
// a reference to the caller's PCM, whose fields stay mutable (core/pcm.hpp).

#ifndef LDPC_CORE_PCM_GRAPH_HPP
#define LDPC_CORE_PCM_GRAPH_HPP

#include "pcm.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace ldpc::detail {

class PcmGraph final {
public:
    explicit PcmGraph(const PCM& source)
        // Reconstruct from the public source-of-truth fields. This both
        // revalidates caller mutations to public fields and ignores any stale or
        // partially cleared derived CSC carried by the source object.
        : pcm_(source.check_count,
               source.bit_count,
               source.csr_ptr,
               source.csr_ind) {
        pcm_.ensure_csc();
        build_geometry();
    }

    const PCM& pcm() const noexcept { return pcm_; }

    int bit_count() const noexcept { return pcm_.bit_count; }
    int check_count() const noexcept { return pcm_.check_count; }
    int edge_count() const noexcept { return pcm_.edge_count; }
    int max_row_degree() const noexcept { return max_row_degree_; }
    int max_col_degree() const noexcept { return max_col_degree_; }

private:
    void build_geometry() {
        for (int row = 0; row < pcm_.check_count; ++row) {
            const std::size_t row_index = static_cast<std::size_t>(row);
            const int begin = pcm_.csr_ptr[row_index];
            const int end = pcm_.csr_ptr[row_index + 1U];
            max_row_degree_ = std::max(max_row_degree_, end - begin);
        }
        for (int bit = 0; bit < pcm_.bit_count; ++bit) {
            max_col_degree_ = std::max(
                max_col_degree_,
                pcm_.csc_ptr[static_cast<std::size_t>(bit) + 1U] -
                    pcm_.csc_ptr[static_cast<std::size_t>(bit)]);
        }
    }

    PCM pcm_;
    int max_row_degree_ = 0;
    int max_col_degree_ = 0;
};

using PcmGraphPtr = std::shared_ptr<const PcmGraph>;

inline PcmGraphPtr capture_pcm_graph(const PCM& source) {
    return std::make_shared<const PcmGraph>(source);
}

}  // namespace ldpc::detail

#endif  // LDPC_CORE_PCM_GRAPH_HPP
