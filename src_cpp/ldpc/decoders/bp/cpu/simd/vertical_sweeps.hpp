// vertical_sweeps.hpp
//
// One iteration of serial-vertical min-sum, for every message type and for any number of lanes, one shot a lane. The
// decoder of one shot, the inter-frame engine (bp_simd_kernels.inc) and the vertical members of the ensembles that run
// one of the two share this text.
//
// The columns are visited one after the other, and a column publishes its messages before the next one is visited. Take
// a row's edges in the order of the visit. The check-to-bit message of an edge is the signed minimum of the new messages
// of the edges before it and the old messages of the edges after it. An iteration is two sweeps over the columns, with
// one running value a row and one slot an edge:
//
// 1. Backward: a slot takes the running value of its row and its old message joins that value. A slot then holds the
//    signed minimum of the old messages after it.
// 2. Forward: the running values start again, with the sign of the syndrome. A column forms its check-to-bit messages
//    from the running values and its slots, adds them to its posterior, and stores its new bit-to-check messages in
//    its slots; each joins the running value of its row.
//
// An edge costs two loads and stores of each kind, whatever the length of its row.
//
// - The signed minimum of two values is the smaller magnitude with the product of the signs. A message of zero makes
//   every later magnitude of its row zero, so its own sign reaches no sum.
// - A new bit-to-check message is the prior and the messages before the edge, plus the sum of the messages after it
//   from the last one back. This order of the additions is part of the result.
// - Slots lie in the order of the visit. A custom order brings its own row of each slot (ColumnVisitPlan), so both
//   sweeps read the slots as one stream.
// - Integer sums saturate at +-top. With STICKY (int8) a posterior that has reached the end of the range keeps its
//   value for the rest of its column.
//
// To add an instruction set, add its lane type (simd_lanes.hpp). vertical_sweeps(), VerticalRule and
// ColumnVisitPlan::view() are always inlined, so a unit of any instruction set may use them. OneLane, vertical_seed()
// and the constructor of ColumnVisitPlan belong to units of the baseline instruction set.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_SWEEPS_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_SWEEPS_HPP

#include "../../../../core/platform.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc {
namespace bpsimd {

// The columns in the order of their visit. Step s updates column order[s], or s where order is null; its edges are the
// slots ptr[s] to ptr[s + 1], and row[i] is the row of slot i.
struct ColumnVisit {
    const int* order = nullptr;
    const int* ptr = nullptr;
    const int* row = nullptr;
    int columns = 0;
    int rows = 0;
};

// The slots of a custom order, built once from the compressed columns of the matrix and shared by a decoder's clones.
struct ColumnVisitPlan {
    std::vector<int> order;
    std::vector<int> ptr;
    std::vector<int> row;

    ColumnVisitPlan(std::vector<int> visit, const int* csc_ptr, const int* csc_row)
        : order(std::move(visit)), ptr(order.size() + 1, 0) {
        row.reserve(static_cast<std::size_t>(csc_ptr[order.size()]));
        for (std::size_t step = 0; step < order.size(); ++step) {
            row.insert(row.end(), csc_row + csc_ptr[order[step]], csc_row + csc_ptr[order[step] + 1]);
            ptr[step + 1] = static_cast<int>(row.size());
        }
    }
    LDPC_ALWAYS_INLINE ColumnVisit view(int rows) const {
        return {order.data(), ptr.data(), row.data(), static_cast<int>(order.size()), rows};
    }
};

// The lane type of one shot. An integer lane computes in int.
template <typename T>
struct OneLane {
    static constexpr int W = 1;
    using v = std::conditional_t<std::is_integral_v<T>, int, T>;
    using mask = std::uint8_t;
    static v load(const T* p) { return *p; }
    static void store(T* p, v x) { *p = static_cast<T>(x); }
    static v bcast(T x) { return x; }
    static v zero() { return v(0); }
    static v vmin(v a, v b) { return b < a ? b : a; }
    static v vmax(v a, v b) { return a < b ? b : a; }
    static v sub(v a, v b, T) { return a - b; }
    static v negate_where(mask m, v a) { return m != 0 ? -a : a; }
    static bool gt_p(v a, v b) { return a > b; }
    static v blend_p(bool p, v a, v b) { return p ? b : a; }
    static v abs(v a) {
        if constexpr (std::is_integral_v<T>) {
            return a < 0 ? -a : a;
        } else {
            return std::fabs(a);
        }
    }
    static v addsat(v a, v b, T hi) {
        if constexpr (std::is_integral_v<T>) {
            return std::max<int>(std::min<int>(a + b, hi), -hi);
        } else {
            (void)hi;
            return a + b;
        }
    }
    static v scale(v a, std::int32_t q15, double f) {
        if constexpr (std::is_integral_v<T>) {
            return q15 == 0 ? a : (a * q15 + (1 << 14)) >> 15;
        } else {
            return a * static_cast<T>(f);
        }
    }
    // `mag` >= 0 with the product of the signs of `a` and `b`.
    static v signed_by(v mag, v a, v b) {
        if constexpr (std::is_integral_v<T>) {
            const int flip = (a ^ b) >> 31;
            return (mag ^ flip) - flip;
        } else {
            using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
            constexpr U sign = U(1) << (8 * sizeof(T) - 1);
            return std::bit_cast<T>(static_cast<U>(
                std::bit_cast<U>(mag) | ((std::bit_cast<U>(a) ^ std::bit_cast<U>(b)) & sign)));
        }
    }
};

// The numbers of the min-sum rule. A running value starts at `top`, the bound of every message (bp_numerics.hpp) or the
// end of the integer range, and in a row of one edge at `lone`. A clamp without offset or scale bounds both.
template <typename T>
struct VerticalRule {
    T top;
    T lone;
    T offset;
    T clamp;
    std::int32_t norm_q15;
    double norm_f;
    bool transform;

    LDPC_ALWAYS_INLINE VerticalRule(T bound, T degree_one, T offset_in, T clamp_in, std::int32_t q15,
                                    double normalization)
        : offset(offset_in),
          clamp(clamp_in > T(0) ? clamp_in : std::numeric_limits<T>::max()),
          norm_q15(q15),
          norm_f(normalization),
          transform(offset_in > T(0) || (std::is_integral_v<T> ? q15 != 0 : normalization != 1.0)) {
        top = transform ? bound : std::min(bound, clamp);
        lone = std::min(degree_one, top);
    }
};

// What an iteration reads and writes, by lane, [index * W + lane].
template <typename T, typename V>
struct VerticalState {
    ColumnVisit visit;
    const int* row_ptr;                // row r has row_ptr[r + 1] - row_ptr[r] edges
    const T* priors;                   // [columns], one value for every lane
    const typename V::mask* syndrome;  // [rows], one bit a lane
    T* slots;                          // [edges * W], in the order of the visit
    T* posteriors;                     // [columns * W]
    T* running;                        // [rows * W]
    T* partial;                        // [largest column * W]
    T* sent;                           // [largest column * W]
};

// One iteration. `visited(step, column)` follows each column and ends the iteration where it returns true; the function
// then returns true.
template <bool TRANSFORM, bool STICKY, typename T, typename V, typename Visited>
LDPC_ALWAYS_INLINE bool vertical_sweeps(const VerticalState<T, V>& s, const VerticalRule<T>& rule, Visited&& visited) {
    using v = typename V::v;
    constexpr std::size_t W = static_cast<std::size_t>(V::W);
    static_assert(!STICKY || std::is_integral_v<T>, "the posterior freeze is an integer option");

    const int* const order = s.visit.order;
    const int* const ptr = s.visit.ptr;
    const int* const row = s.visit.row;
    const int columns = s.visit.columns;
    const int rows = s.visit.rows;
    T* LDPC_RESTRICT const slots = s.slots;
    T* LDPC_RESTRICT const running = s.running;
    T* LDPC_RESTRICT const partial = s.partial;
    T* LDPC_RESTRICT const sent = s.sent;
    const T hi = rule.top;
    const auto at = [](T* base, int index) { return base + static_cast<std::size_t>(index) * W; };
    const auto join = [](v a, v b) { return V::signed_by(V::vmin(V::abs(a), V::abs(b)), a, b); };

    const v top = V::bcast(rule.top);
    const v lone = V::bcast(rule.lone);
    for (int r = 0; r < rows; ++r) {
        V::store(at(running, r), top);
    }
    for (int slot = ptr[columns]; slot-- > 0;) {
        T* const own = at(slots, slot);
        T* const value = at(running, row[slot]);
        const v after = V::load(value);
        const v old = V::load(own);
        V::store(own, after);
        V::store(value, join(after, old));
    }

    for (int r = 0; r < rows; ++r) {
        V::store(at(running, r),
                 V::negate_where(s.syndrome[r], s.row_ptr[r + 1] - s.row_ptr[r] <= 1 ? lone : top));
    }
    [[maybe_unused]] const v offset = V::bcast(rule.offset);
    [[maybe_unused]] const v clamp = V::bcast(rule.clamp);
    [[maybe_unused]] const v below_top = V::bcast(static_cast<T>(rule.top - T(1)));
    for (int step = 0; step < columns; ++step) {
        const int column = order != nullptr ? order[step] : step;
        const int degree = ptr[step + 1] - ptr[step];
        const int* const rows_of = row + ptr[step];
        T* const own = at(slots, ptr[step]);
        v posterior = V::bcast(s.priors[column]);
        for (int j = 0; j < degree; ++j) {
            const v before = V::load(at(running, rows_of[j]));
            const v after = V::load(at(own, j));
            v magnitude = V::vmin(V::abs(before), V::abs(after));
            if constexpr (TRANSFORM) {
                magnitude = V::vmax(V::sub(magnitude, offset, hi), V::zero());
                magnitude = V::scale(magnitude, rule.norm_q15, rule.norm_f);
                if constexpr (std::is_floating_point_v<T>) {
                    magnitude = V::vmin(magnitude, clamp);
                }
            }
            const v message = V::signed_by(magnitude, before, after);
            V::store(at(sent, j), message);
            V::store(at(partial, j), posterior);
            const v sum = V::addsat(posterior, message, hi);
            if constexpr (STICKY) {
                posterior = V::blend_p(V::gt_p(V::abs(posterior), below_top), sum, posterior);
            } else {
                posterior = sum;
            }
        }
        V::store(at(s.posteriors, column), posterior);
        v suffix = V::zero();
        for (int j = degree; j-- > 0;) {
            const v message = V::addsat(V::load(at(partial, j)), suffix, hi);
            suffix = V::addsat(suffix, V::load(at(sent, j)), hi);
            V::store(at(own, j), message);
            T* const value = at(running, rows_of[j]);
            V::store(value, join(V::load(value), message));
        }
        if (visited(step, column)) {
            return true;
        }
    }
    return false;
}

// Follows each column of an iteration of one shot; the iteration ends where it returns true.
struct ColumnHook {
    bool (*call)(void* context, int step, int column) = nullptr;
    void* context = nullptr;
};

// One iteration of one shot, compiled once for the baseline instruction set (scalar_executor.cpp).
template <typename T>
bool vertical_iteration(const VerticalState<T, OneLane<T>>& state, const VerticalRule<T>& rule, bool sticky = false,
                        ColumnHook hook = {});

// The messages a shot starts from: every edge of a column sends its prior.
template <typename T>
inline void vertical_seed(const ColumnVisit& visit, const T* priors, T* slots) {
    for (int step = 0; step < visit.columns; ++step) {
        std::fill(slots + visit.ptr[step], slots + visit.ptr[step + 1],
                  priors[visit.order != nullptr ? visit.order[step] : step]);
    }
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_VERTICAL_SWEEPS_HPP
