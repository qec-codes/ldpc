// bp_row_cache.hpp
//
// RowSummary, what a min-sum check row needs to answer each of its edges in
// O(1): the three smallest incoming magnitudes with the edges that hold them,
// the parity of the signs and the degree. The serial-vertical schedule keeps
// one a row and updates it as messages change.
//
// The scalar vertical members of an ensemble call the functions here, and their
// vector kernels do the same steps in lanes. The CUDA BP rounds keep the same
// three slots.
//
// - An equal magnitude goes to the later edge in CSR order
//   (row_cache_key_less). The summary is then a function of the current
//   messages alone, which is why an update in place matches a rebuild exactly.
// - The sign test is the strict v <= 0 (negative_sign), never the tolerance
//   band of the flooding kernels.
// - The sign of a zero can be observed, so magnitudes go through row_cache_abs,
//   not std::fabs.
// - Bounds, offset, normalisation and clamp come from bp_numerics.hpp.

#ifndef LDPC_DECODERS_BP_SHARED_BP_ROW_CACHE_HPP
#define LDPC_DECODERS_BP_SHARED_BP_ROW_CACHE_HPP

#include "../../../core/platform.hpp"
#include "bp_numerics.hpp"

#include <cstdint>
#include <limits>

namespace ldpc {
namespace bp {

// Strict "treat this LLR as bit=1 evidence" test for the serial schedules.
// Strict (v <= 0, no epsilon band): this is the rule required
// for the serial-kernel sign policy in this implementation. The flooding
// and single-scan kernels keep using the tolerance-banded llr_is_nonpositive in
// bp_numerics.hpp; this strict rule is confined to the serial kernels and the
// RowCache helpers below.
template <typename T>
LDPC_HOST_DEVICE inline bool negative_sign(T value) {
    return value <= static_cast<T>(0);
}

// The magnitude the RowCache folds. Not std::fabs: the sign of a
// zero is observable downstream (a stored -0.0 stays -0.0 through the
// offset/normalisation transform), so the fold keeps this exact expression.
template <typename T>
LDPC_HOST_DEVICE inline T row_cache_abs(T value) {
    return (value < static_cast<T>(0)) ? -value : value;
}

// The RowCache's strict total order: smaller magnitude first, and on an exact
// magnitude tie the later edge (larger CSR id) first. This is the comparison
// build_row_summary_min3()'s `<=` fold performs against every already-folded
// edge, because during that fold every stored edge id is smaller than the
// incoming one. Against the empty sentinel (max(), -1) it is true for every
// comparable magnitude, matching `abs <= numeric_limits<T>::max()`. Any NaN
// operand makes it false in both directions, which is how NaN stays out of the
// summary.
template <typename T>
LDPC_HOST_DEVICE inline bool row_cache_key_less(T lhs_abs,
                                                int lhs_edge,
                                                T rhs_abs,
                                                int rhs_edge) {
    return (lhs_abs < rhs_abs) || ((lhs_abs == rhs_abs) && (lhs_edge > rhs_edge));
}

// Per-row min-sum sufficient statistics. Default-constructible (every field has
// an initialiser) so the decoder can size a std::vector<RowSummary<T>> once and
// fill it per decode without a copy. min*_abs start at +max so the first folded
// magnitudes always settle into them.
//
// min3 exists only to repair the min1/min2 prefix in O(1) when an update
// evicts a cached minimum; it is never read by message_from_summary(). `known`
// counts the leading slots that satisfy the prefix invariant below (0..3);
// slots at or after it hold the empty sentinel.
//
// The prefix invariant. build_row_summary_min3() folds a row with `<=` in CSR
// order, which takes the smallest edges under the strict total order of
// row_cache_key_less: smaller magnitude first and, on an exact tie, the later
// edge first. If known == j, slots 0..j-1 hold the j smallest comparable edges
// of the row in that order, and every comparable edge outside them has a
// greater key than slot j-1. Slots from j on are empty (max(), -1). With j < 2
// the summary cannot serve min2 and the row must be rebuilt.
//
// A NaN never enters a summary, because every comparison with it is false. The
// invariant is about the other edges.
template <typename T>
struct RowSummary {
    // Smallest, second- and third-smallest incoming |message| on the row.
    T min1_abs = std::numeric_limits<T>::max();
    T min2_abs = std::numeric_limits<T>::max();
    T min3_abs = std::numeric_limits<T>::max();
    // Global edge id that contributed min1_abs / min2_abs / min3_abs
    // (-1 = none yet). The exclude-self magnitude on the min1 edge is
    // min2_abs, elsewhere min1_abs.
    int min1_edge = -1;
    int min2_edge = -1;
    int min3_edge = -1;
    // XOR of every incoming sign bit, seeded with the row's syndrome bit. A
    // set parity means the row wants an overall sign flip on its outputs.
    bool sign_parity = false;
    // Number of edges incident on the row (its degree).
    int degree = 0;
    // Length of the trusted minima prefix (see the invariant above).
    int known = 0;
};

// Fold a row's incoming messages into a fresh three-minimum RowSummary.
//
// The third slot and `known` let the incremental update repair the prefix
// without rescanning the row.
template <typename T>
LDPC_HOST_DEVICE inline RowSummary<T> build_row_summary_min3(const T* row_messages,
                                                             const int* row_edges,
                                                             int degree,
                                                             bool syndrome_bit = false) {
    RowSummary<T> summary;
    summary.sign_parity = syndrome_bit;
    summary.degree = degree;
    for (int local = 0; local < degree; ++local) {
        const int edge = (row_edges == nullptr) ? local : row_edges[local];
        const T msg = row_messages[local];
        const T abs_msg = row_cache_abs<T>(msg);
        if (abs_msg <= summary.min1_abs) {
            summary.min3_abs = summary.min2_abs;
            summary.min3_edge = summary.min2_edge;
            summary.min2_abs = summary.min1_abs;
            summary.min2_edge = summary.min1_edge;
            summary.min1_abs = abs_msg;
            summary.min1_edge = edge;
        } else if (abs_msg <= summary.min2_abs) {
            summary.min3_abs = summary.min2_abs;
            summary.min3_edge = summary.min2_edge;
            summary.min2_abs = abs_msg;
            summary.min2_edge = edge;
        } else if (abs_msg <= summary.min3_abs) {
            summary.min3_abs = abs_msg;
            summary.min3_edge = edge;
        }
        summary.sign_parity ^= negative_sign(msg);
    }
    summary.known = (summary.min1_edge < 0)
                        ? 0
                        : ((summary.min2_edge < 0) ? 1 : ((summary.min3_edge < 0) ? 2 : 3));
    return summary;
}

// Refresh only the minima prefix of an existing summary, from the row's
// current messages and with the row's global edge base folded in.
//
// sign_parity and degree are left alone on purpose: the incremental update
// below keeps the parity exact in O(1) before it ever asks for a rescan, and
// the parity is a pure XOR fold, so re-folding it here would spend a
// comparison and an XOR per edge to arrive at the identical bit. This is the
// rescan the hot path uses; build_row_summary_min3() remains the from-scratch
// builder for the start of a shot, where the syndrome seeds the parity.
template <typename T>
LDPC_HOST_DEVICE inline void refresh_row_summary_minima_min3(RowSummary<T>& summary,
                                                             const T* row_messages,
                                                             int degree,
                                                             int edge_base) {
    T min1_abs = std::numeric_limits<T>::max();
    T min2_abs = std::numeric_limits<T>::max();
    T min3_abs = std::numeric_limits<T>::max();
    int min1_edge = -1;
    int min2_edge = -1;
    int min3_edge = -1;
    for (int local = 0; local < degree; ++local) {
        const T abs_msg = row_cache_abs<T>(row_messages[local]);
        // Same `<=` ladder as the builders, so the same latest-equal edge wins.
        if (abs_msg <= min1_abs) {
            min3_abs = min2_abs;
            min3_edge = min2_edge;
            min2_abs = min1_abs;
            min2_edge = min1_edge;
            min1_abs = abs_msg;
            min1_edge = edge_base + local;
        } else if (abs_msg <= min2_abs) {
            min3_abs = min2_abs;
            min3_edge = min2_edge;
            min2_abs = abs_msg;
            min2_edge = edge_base + local;
        } else if (abs_msg <= min3_abs) {
            min3_abs = abs_msg;
            min3_edge = edge_base + local;
        }
    }
    summary.min1_abs = min1_abs;
    summary.min2_abs = min2_abs;
    summary.min3_abs = min3_abs;
    summary.min1_edge = min1_edge;
    summary.min2_edge = min2_edge;
    summary.min3_edge = min3_edge;
    summary.known = (min1_edge < 0) ? 0 : ((min2_edge < 0) ? 1 : ((min3_edge < 0) ? 2 : 3));
}

// Incremental top-3 maintenance for one edge update. Returns true when the
// summary could not be repaired in O(1) and the caller must rebuild the row
// with build_row_summary_min3() over the (already updated) row messages.
//
// Preconditions: `edge` is one of the row's global edge ids, old_value is the
// value the summary was built with, and the caller has already stored
// new_value in the row's message array (or will do so before the rebuild).
//
// Exactness argument, using the prefix invariant of RowSummary.
// Let P be the trusted prefix (j = known slots) and B the key of its last
// slot; every comparable edge outside P has key > B.
//   * edge outside P, new key > B: the set of edges with key <= B is unchanged,
//     so P is still the j smallest: nothing to do.
//   * edge outside P, new key < B: the j+1 edges of P u {edge} all have key
//     <= B while every other comparable edge has key > B, so the sorted merge
//     is the true (j+1)-prefix; truncating it to three slots keeps a true
//     prefix (the dropped element is larger than every kept one).
//   * edge inside P, new key < B: removing the edge leaves a true prefix of the
//     rest (all its keys are <= B), and re-inserting at key < B lands the edge
//     ahead of every unknown edge: again a true prefix, same length.
//   * edge inside P, new key > B: the remaining j-1 slots are still a true
//     prefix, but the edge's new position among the unknown edges is not
//     decidable from the summary alone, so the prefix shortens by one. At
//     j-1 >= 2 min1/min2 are still exact and no rescan is needed; below that
//     the row must be rebuilt.
// A no-op update (new_value == old_value) is rejected up front, so an edge is
// never compared against its own unchanged key.
template <typename T>
LDPC_HOST_DEVICE inline bool update_row_summary_min3(RowSummary<T>& summary,
                                                     int edge,
                                                     T old_value,
                                                     T new_value) {
    if (new_value == old_value) {
        return false;
    }
    // Sign parity is a pure XOR fold, so it is always O(1), independent of
    // whatever happens to the minima below (a rebuild recomputes it anyway).
    if (negative_sign(old_value) != negative_sign(new_value)) {
        summary.sign_parity = !summary.sign_parity;
    }
    const int known = summary.known;
    if (known < 2) {
        // No trusted min2 to serve: only a rescan can restore the invariant.
        return true;
    }

    const T abs_new = row_cache_abs<T>(new_value);
    const bool at_three = (known == 3);
    // The prefix bound B: every comparable edge outside the prefix has a key
    // strictly greater than this one.
    const bool fits = at_three
                          ? row_cache_key_less<T>(abs_new, edge, summary.min3_abs, summary.min3_edge)
                          : row_cache_key_less<T>(abs_new, edge, summary.min2_abs, summary.min2_edge);

    T slot0_abs = summary.min1_abs;
    T slot1_abs = summary.min2_abs;
    T slot2_abs = summary.min3_abs;
    int slot0_edge = summary.min1_edge;
    int slot1_edge = summary.min2_edge;
    int slot2_edge = summary.min3_edge;

    int length = known;
    if (edge == slot0_edge) {
        slot0_abs = slot1_abs;
        slot0_edge = slot1_edge;
        slot1_abs = slot2_abs;
        slot1_edge = slot2_edge;
        slot2_abs = std::numeric_limits<T>::max();
        slot2_edge = -1;
        --length;
    } else if (edge == slot1_edge) {
        slot1_abs = slot2_abs;
        slot1_edge = slot2_edge;
        slot2_abs = std::numeric_limits<T>::max();
        slot2_edge = -1;
        --length;
    } else if (at_three && edge == slot2_edge) {
        slot2_abs = std::numeric_limits<T>::max();
        slot2_edge = -1;
        --length;
    } else if (!fits) {
        // Outside the prefix and staying outside: nothing observable moved.
        return false;
    }

    if (fits) {
        // Sorted insert into the (sentinel-padded) slots, dropping the largest.
        if (row_cache_key_less<T>(abs_new, edge, slot0_abs, slot0_edge)) {
            slot2_abs = slot1_abs;
            slot2_edge = slot1_edge;
            slot1_abs = slot0_abs;
            slot1_edge = slot0_edge;
            slot0_abs = abs_new;
            slot0_edge = edge;
        } else if (row_cache_key_less<T>(abs_new, edge, slot1_abs, slot1_edge)) {
            slot2_abs = slot1_abs;
            slot2_edge = slot1_edge;
            slot1_abs = abs_new;
            slot1_edge = edge;
        } else {
            slot2_abs = abs_new;
            slot2_edge = edge;
        }
        length = (length < 3) ? (length + 1) : 3;
    } else if (length < 2) {
        // The eviction left no trusted min2 behind.
        return true;
    }

    summary.min1_abs = slot0_abs;
    summary.min2_abs = slot1_abs;
    summary.min3_abs = slot2_abs;
    summary.min1_edge = slot0_edge;
    summary.min2_edge = slot1_edge;
    summary.min3_edge = slot2_edge;
    summary.known = length;
    return false;
}

// Read the exclude-self min-sum message for target_edge out of summary.
//
// Magnitude: min2_abs on the edge that produced min1, otherwise min1_abs (the
// classic "minimum over the other edges"), clipped at the message bound
// `bound` (bp::message_bound). The configurable offset/normalisation transform
// and the configured clamp (skipped at 0) are taken straight from
// bp_numerics.hpp (no duplicated arithmetic). Sign: the row parity with this
// edge's own contribution removed (sign_parity XOR
// negative_sign(incoming), where `incoming` is the edge's current bit-to-check
// message) flips the magnitude negative when the excluded parity is odd.
template <typename T>
LDPC_HOST_DEVICE inline T message_from_summary(const RowSummary<T>& summary,
                                               int target_edge,
                                               T incoming,
                                               T min_sum_offset,
                                               T min_sum_normalization,
                                               T min_sum_clamp,
                                               T bound) {
    T magnitude = (target_edge == summary.min1_edge) ? summary.min2_abs : summary.min1_abs;
    if (summary.degree <= 1 && target_edge == summary.min1_edge) {
        magnitude = degree_one_min_sum_magnitude<T>();
    }
    return finish_signed_message<T>(clip_minimum<T>(magnitude, bound),
                                    summary.sign_parity != negative_sign(incoming),
                                    min_sum_offset, min_sum_normalization, min_sum_clamp);
}

}  // namespace bp
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_ROW_CACHE_HPP
