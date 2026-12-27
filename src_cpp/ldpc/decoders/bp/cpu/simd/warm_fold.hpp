// warm_fold.hpp
//
// warm_fold recomputes the posteriors of a kept serial min-sum state from its
// messages: P[c] = prior[c] + c2b[e_0] + c2b[e_1] + ..., over the edges of
// column c in CSC order, rounding after each addition in that order. The sector
// decoder calls it for every lane type when it installs a new prior.
//
// Item i of lane l is at base[i * stride + l]. The prior and the posterior use
// `stride`, the messages `message_stride`; both default to the number of lanes.
// The lane type `V` provides v, W, load, store and add, with one rounding for
// each addition; it is one of sector/simd/sector_lanes.hpp.
//
// Everything is in an anonymous namespace. The units that include this file are
// compiled for different instruction sets, and the linker would otherwise keep
// one copy of the template for all of them.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_WARM_FOLD_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_WARM_FOLD_HPP

#include <cstddef>
#include <cstdint>

namespace ldpc {
namespace bp {
namespace lanes {
namespace {

// P = prior + the CSC-ordered fold of the stored check-to-bit messages, for
// `columns` columns.
template <typename V, typename T>
inline void warm_fold(
    int columns,
    const T* prior,
    const T* messages,
    const int* csc_ptr,
    const int* csc_edge,
    T* posterior,
    std::size_t stride = static_cast<std::size_t>(V::W),
    std::size_t message_stride = static_cast<std::size_t>(V::W)) {
    for (int c = 0; c < columns; ++c) {
        const std::size_t o = static_cast<std::size_t>(c) * stride;
        typename V::v belief = V::load(prior + o);
        for (int k = csc_ptr[c]; k < csc_ptr[c + 1]; ++k) {
            belief = V::add(
                belief,
                V::load(messages + static_cast<std::size_t>(csc_edge[k]) *
                                       message_stride));
        }
        V::store(posterior + o, belief);
    }
}

}  // namespace
}  // namespace lanes
}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_WARM_FOLD_HPP
