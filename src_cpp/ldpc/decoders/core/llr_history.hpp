// llr_history.hpp
//
// The round-minimum history of a BP shot: for each bit j the signed minimum h_j
// = min over the completed rounds t >= 1 of its posterior P_j(t). A failed shot
// hands this row to its repair in place of the final posterior, so that a bit
// which was strongly flipped at any round is tried early. The CPU and the CUDA
// decoders fold the rounds in with the helpers below.
//
// - One rule, history_min: `P < h ? P : h`. A tie keeps the earlier value,
//   which only signed zeros can show.
// - The first completed round copies, so a reset does not fill the row and a
//   row without a round is never read. Round 0, the prior, does not count.
// - A vector form must give the same bits. On x86, `_mm256_min_ps(P, h)` with
//   the posterior first does. fminf and fmin of CUDA leave the sign of equal
//   zeros open, so a device loop calls history_fold for each bit.
// - A shot that fails with no completed round hands over its final or prior
//   row, as without a history. A converged shot never reads the history.
// - One row describes one problem under one prior. Call history_reset at every
//   new shot, at every new prior (each sector visit installs one), at every
//   restart, at every inner call of a window, and after an exception.
// - A row may hold quantised codes only where dequantising never decreases with
//   the code, so that it commutes with the minimum. The owner proves that. The
//   integer BP lanes qualify: `code * step` is non-decreasing and the residual
//   of the prior is constant in a column.
//
// This header owns no storage. The caller sizes `row` when it configures the
// history.

#ifndef LDPC_DECODERS_CORE_LLR_HISTORY_HPP
#define LDPC_DECODERS_CORE_LLR_HISTORY_HPP

#include <cstddef>
#include <cstdint>

#include "../../core/platform.hpp"

namespace ldpc {

// Which row a failed shot hands to repair: the final round's posterior (the
// default) or the round-minimum plane below. The native value of an owner's
// history option; it maps one to one onto the keyword values 'final' and
// 'round_minimum'.
enum class LlrHistoryMode : std::uint8_t {
    Final = 0,
    RoundMinimum = 1,
};

template <typename T>
struct LlrHistory {
    // The plane: `length` signed minima, read only while completed_rounds > 0.
    T* row = nullptr;
    std::size_t length = 0;
    // Completed rounds folded in since the last reset; zero = no valid row.
    int completed_rounds = 0;
    // Resets of this row so far, so a consumer can tell whether a captured row still describes its problem.
    std::uint64_t generation = 0;
};

// Start a new problem of `n` bits: no completed round yet. O(1); the plane's
// values are not touched, because the first update copies.
template <typename T>
LDPC_HOST_DEVICE inline void history_reset(LlrHistory<T>& h, std::size_t n) noexcept {
    h.length = n;
    h.completed_rounds = 0;
    ++h.generation;
}

// The one rule: the signed minimum, the held (earlier) value winning ties.
template <typename T>
LDPC_HOST_DEVICE inline T history_min(T held, T posterior) noexcept {
    return posterior < held ? posterior : held;
}

// One bit of a completed round, for a fused or strided site that owns its own
// round loop: read `first = h.completed_rounds == 0` before the pass, fold
// every bit, then `++h.completed_rounds` once. `held` is not read when first.
template <typename T>
LDPC_HOST_DEVICE inline void history_fold(T& held, T posterior, bool first) noexcept {
    held = first ? posterior : history_min(held, posterior);
}

// One completed round over the whole plane (`posterior` holds h.length values).
template <typename T>
LDPC_HOST_DEVICE inline void history_update(LlrHistory<T>& h, const T* posterior) noexcept {
    T* const row = h.row;
    const std::size_t n = h.length;
    if (h.completed_rounds == 0) {
        for (std::size_t j = 0; j < n; ++j) {
            row[j] = posterior[j];
        }
    } else {
        for (std::size_t j = 0; j < n; ++j) {
            row[j] = history_min(row[j], posterior[j]);
        }
    }
    ++h.completed_rounds;
}

// The row a failed shot hands to repair: the plane once a round has completed,
// the caller's existing final/prior row otherwise.
template <typename T>
LDPC_HOST_DEVICE inline const T* history_handoff(const LlrHistory<T>& h,
                                                 const T* final_row) noexcept {
    return h.completed_rounds > 0 ? h.row : final_row;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_LLR_HISTORY_HPP
