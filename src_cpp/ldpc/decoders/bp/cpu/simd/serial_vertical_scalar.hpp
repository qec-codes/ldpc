// serial_vertical_scalar.hpp
//
// Serial-vertical min-sum of bp_simd_engine.hpp, one shot after the other, for
// float and integer messages. A single BpSimdDecoder<T>::decode() uses it,
// LDPC_SIMD_BACKEND=scalar runs it, the engine falls back to it, and an int8
// ensemble steps its vertical members with its parts. The iteration is
// vertical_sweeps.hpp, so every backend gives the same rows.
//
// - Integer sums saturate at +-mag_max and the normalisation is a rounding
//   Q0.15 multiply. A row of one edge sends LaneTraits<T>::degree_one_mag(),
//   which is 100 LLR in the configured format.
// - With EngineArgs::history_out every iteration of an integer decoder folds
//   the posterior into the shot's round-minimum plane, and a shot that ends
//   without converging sets its written flag, as in a batch.
//
// Included from bp_simd_engine.hpp. Never instantiate it in a unit that is
// compiled for a vector instruction set.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_SERIAL_VERTICAL_SCALAR_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_SERIAL_VERTICAL_SCALAR_HPP

#include "../../../../core/error.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ldpc {
namespace bpsimd {

// The arrays of one decode, kept between calls. Copies arrive empty, so a
// decoder stays cheap to clone.
template <typename T>
struct VerticalWorkspace {
    std::vector<T> slots;    // one an edge, in the order of the visit
    std::vector<T> dl;       // posteriors
    std::vector<T> running;  // one a row
    std::vector<T> partial;  // of one column
    std::vector<T> sent;     // of one column
    std::vector<uint8_t> synd_expand;

    void ensure(int bit_count, int check_count, int edge_count, int max_col_degree,
                bool packed) {
        // Reject a malformed raw-engine shape before converting sizes to unsigned.
        if (bit_count < 0 || check_count < 0 || edge_count < 0 || max_col_degree < 0) {
            LDPC_THROW("vertical workspace dimensions must be nonnegative");
        }
        slots.resize(static_cast<size_t>(edge_count));
        dl.resize(static_cast<size_t>(bit_count));
        running.resize(static_cast<size_t>(check_count));
        partial.resize(static_cast<size_t>(max_col_degree));
        sent.resize(static_cast<size_t>(max_col_degree));
        if (packed) {
            synd_expand.resize(static_cast<size_t>(check_count));
        }
    }

    VerticalWorkspace() = default;
    VerticalWorkspace(const VerticalWorkspace&) noexcept {}
    VerticalWorkspace& operator=(const VerticalWorkspace&) noexcept {
        *this = VerticalWorkspace();
        return *this;
    }
    VerticalWorkspace(VerticalWorkspace&&) = default;
    VerticalWorkspace& operator=(VerticalWorkspace&&) = default;
};

template <typename T>
void serial_vertical_seed(const EngineArgs<T>& a, VerticalWorkspace<T>& ws) {
    vertical_seed(column_visit(a), a.llr_q, ws.slots.data());
}

// One iteration, then the strict decision test (v <= 0) row by row.
template <typename T>
void serial_vertical_round(const EngineArgs<T>& a, VerticalWorkspace<T>& ws,
                           const uint8_t* synd) {
    const VerticalState<T, OneLane<T>> state{
        column_visit(a),   a.csr_ptr,         a.llr_q,           synd,          ws.slots.data(),
        ws.dl.data(),      ws.running.data(), ws.partial.data(), ws.sent.data()};
    vertical_iteration(state, vertical_rule(a), a.sticky_posterior);
}

template <typename T>
bool serial_vertical_converged(const EngineArgs<T>& a, const VerticalWorkspace<T>& ws,
                               const uint8_t* synd) noexcept {
    for (int r = 0; r < a.check_count; ++r) {
        bool parity = synd[r] != 0;
        for (int k = a.csr_ptr[r]; k < a.csr_ptr[r + 1]; ++k) {
            parity ^= bp::negative_sign(ws.dl[static_cast<size_t>(a.csr_ind[k])]);
        }
        if (parity) {
            return false;
        }
    }
    return true;
}

template <typename T>
void serial_vertical_minsum_scalar(const EngineArgs<T>& a,
                                   VerticalWorkspace<T>* ws_in = nullptr) {
    VerticalWorkspace<T> local;
    VerticalWorkspace<T>& ws = ws_in != nullptr ? *ws_in : local;
    const int nb = a.bit_count;
    const int nc = a.check_count;
    ws.ensure(nb, nc, a.edge_count, resolved_max_col_degree(a), a.syndromes_packed);
    T* const dl = ws.dl.data();
    const bool allow_zero = allows_zero_syndrome_shortcut(a);
    const auto publish_posterior = [&](const T* row, int shot) {
        std::copy(row, row + nb,
                  a.posteriors_out + static_cast<size_t>(shot) * a.posterior_stride);
    };

    for (int s = 0; s < a.shot_count; ++s) {
        const int shot = a.shot_ids[s];
        const uint8_t* const synd = shot_syndrome_row(a, ws.synd_expand, shot);
        clear_exceptional(a, shot);

        // publish_zero_syndrome_state: the zero correction, the priors as
        // posteriors, no iteration.
        if (allow_zero && std::all_of(synd, synd + nc, [](uint8_t bit) { return bit == 0; })) {
            publish_zero_decisions(a, shot);
            publish_decode_status(a, shot, true, 0);
            if (a.posteriors_out && !a.posteriors_only_failed) {
                publish_posterior(a.llr_q, shot);
            }
            continue;
        }

        serial_vertical_seed(a, ws);
        int result_iters = 0;
        bool converged = false;
        T* const held = history_row(a, shot);
        while (!converged && result_iters < a.max_iterations) {
            serial_vertical_round(a, ws, synd);
            if (held != nullptr) {
                history_fold_row(held, dl, nb, result_iters == 0);
            }
            ++result_iters;
            const bool due = result_iters == a.max_iterations || a.check_interval <= 1 ||
                             result_iters % a.check_interval == 0;
            converged = a.check_syndrome && due && serial_vertical_converged(a, ws, synd);
        }

        publish_decisions(a, shot, converged, [&](int b) {
            return bp::negative_sign(dl[static_cast<size_t>(b)]);
        });
        publish_decode_status(a, shot, converged, result_iters);
        history_retire(a, shot, converged, result_iters);
        if (a.posteriors_out && !(a.posteriors_only_failed && converged)) {
            publish_posterior(dl, shot);
        }
    }
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_SERIAL_VERTICAL_SCALAR_HPP
