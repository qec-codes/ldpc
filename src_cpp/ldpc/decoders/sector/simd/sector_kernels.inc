// simd/sector_kernels.inc
//
// SectorBody, the kernels of the sector decoder on the CPU, written once as templates over a vector vocabulary V:
//
// - one horizontal, vertical or flooding min-sum iteration of a sector, and the visit around it;
// - installing priors, exporting evidence, checking hard decisions;
// - the messages between the sectors, by the min-sum and the exact rule, in float and on integer codes, with shots or
//   groups in the lanes;
// - the scans of lane masks and bytes that the candidate proof uses.
//
// Each instruction set includes this file in exactly one translation unit, inside an anonymous namespace. Each object
// then keeps its own copy, and the linker cannot give the baseline code a function built for AVX-512. Only the table
// constructors at the end of a unit have external linkage (sector_simd_internal.hpp).
//
// What every instantiation must keep, held to the scalar one by the parity tests:
//
// - A message is negative when it is <= 0. The exact rule uses < 0, and there a zero member or zero evidence publishes
//   zero.
// - An edge whose magnitude equals the row minimum gets the second minimum. Under a tie the two are equal, so no edge
//   index is kept.
// - A row of degree one sends the ceiling `cap`, which bounds every message (`transform` ends in min(., cap)).
// - A posterior adds stored, rounded deltas: P += new - old with the stored new message.
// - An iteration leaves a lane that is not active as it is: the old value is blended in.

#ifndef LDPC_SECTOR_KERNELS_INC_LANES
#error "sector_kernels.inc needs LDPC_SECTOR_KERNELS_INC_LANES(T) defined by its TU"
#endif

#include "sector_simd.hpp"
#include "sector_lanes.hpp"
#include "../../bp/cpu/support/decision_parity.hpp"
#include "../../bp/cpu/simd/warm_fold.hpp"
#include "../shared/sector_numerics.hpp"
#include "../shared/sector_phi.hpp"
#include "../shared/sector_quantization.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace ldpc {
namespace sector_simd {
namespace {

#include "sector_phi.inc"

// `Lanes` defaults to the TU's vocabulary for T; a flagged TU also
// instantiates SectorBody<float, ScalarLanesFma<float, Tag>> for its
// width-1 table (sector_lanes.hpp).
//
// The vocabularies: ScalarLanes<T>, V128<float>, V256<float> and V512<float>; ScalarLanesFma<float, Tag> for the
// single-shot table of a vector object; QuantizedLanes over int32 for the int16 and int8 tables. The AVX2 and AVX-512
// int16 vocabularies may also carry `Pair`, whose horizontal iteration runs in 16-bit lanes
// (horizontal_iteration_pairs).
//
// Selects, signs and negations go through PredicateOps (sector_lanes.hpp). A predicate stays a compare vector where the
// vocabulary has one (AVX2 float and int32, NEON). hard_check and export_hard expand a column's lane mask to bytes, eight
// lanes a word.
//
// The flooding iteration forms its messages as the horizontal one does, from a copy of the posteriors taken at the start
// of the iteration, and adds the deltas to the live posterior with rows in natural order and edges in CSR order;
// saturation and rounding follow that order.
template <typename T, typename Lanes = LDPC_SECTOR_KERNELS_INC_LANES(T)>
struct SectorBody {
    using V = Lanes;
    using v = typename V::v;
    using mask = typename V::mask;
    using Pred = PredicateOps<V>;
    using predicate = typename Pred::p;
    static constexpr int W = V::W;

    static mask lanes(std::uint32_t bits) noexcept {
        return static_cast<mask>(bits & static_cast<std::uint32_t>(V::kAll));
    }
    static std::uint32_t bits(mask m) noexcept {
        return static_cast<std::uint32_t>(m) & static_cast<std::uint32_t>(V::kAll);
    }
    static v big() noexcept { return V::bcast(std::numeric_limits<T>::max()); }

    static v transform(v mag, const Transform<T>& tf, bool degree_one = false) noexcept {
        if constexpr (std::is_integral_v<T>) {
            // One scalar, from the shared rule, broadcast: the lanes of a
            // degree-one row all carry the same sentinel.
            if (degree_one)
                return V::bcast(sector_detail::min_sum_degree_one_magnitude<T>(
                    tf.storage_cap, tf.clamp, tf.cap));
        }
        if (tf.default_transform) {
            return V::vmin(mag, V::bcast(tf.cap));
        }
        v m = mag;
        if (tf.offset > T(0)) {
            m = V::vmax(V::sub(m, V::bcast(tf.offset), std::is_integral_v<T> ? tf.storage_cap : tf.cap), V::zero());
        }
        if constexpr (std::is_integral_v<T>) {
            if (tf.normalization_q15 != 0) m = V::scale(m, tf.normalization_q15, 0.0);
        } else if (tf.normalization != T(1)) {
            m = V::scale(m, 0, static_cast<double>(tf.normalization));
        }
        if (tf.clamp > T(0)) {
            m = V::vmin(m, V::bcast(tf.clamp));
        }
        return V::vmin(m, V::bcast(tf.cap));
    }

    // ---- horizontal (layered checkwise) iteration ---------------------------
    // False: a one-lane visit's settled test held inside the iteration. It is read every kSettledTestRows rows, as
    // vertical_iteration reads it every 64 columns: a path team's path runs at one lane, and an iteration over a large
    // sector lasts microseconds that a decided call would wait for. The wider tables compile no test: a tile's
    // lanes are shots and it has none.
    static bool horizontal_iteration(const LocalVisitArgs<T>& args, mask active) noexcept {
        if constexpr (requires { typename V::Pair; }) return horizontal_iteration_pairs(args, active);
        const LocalVisitArgs<T> a = args;  // a local copy: see minsum_aggregate
        const Geometry& g = a.geo;
        T* LDPC_RESTRICT P = a.tile.posterior;
        T* LDPC_RESTRICT R = a.tile.messages;
        const int* LDPC_RESTRICT ci = g.csr_ind;
        const bool all = active == V::kAll;
        const predicate active_pred = Pred::unpack(active);
        const Transform<T> tf = a.tf;
        const T cap = std::is_integral_v<T> ? tf.storage_cap : tf.cap;
        for (int idx = 0; idx < g.rows; ++idx) {
            if constexpr (W == 1) {
                if (a.stop && (idx & (kSettledTestRows - 1)) == kSettledTestRows - 1 && a.stop(a.stop_context))
                    return false;
            }
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r];
            const int e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
#if defined(LDPC_SIMD_ISA_NEON)
            // A lane vocabulary with an edge row (the NEON int16 width-1 edge
            // table, sector_simd_neon.cpp) runs the rows that row admits on it.
            if constexpr (requires { V::edge_row(P, R, ci, e1 - e0, false, tf); }) {
                if (V::edge_row(P, R + e0, ci + e0, e1 - e0, (a.tile.syndrome[r] & 1U) != 0U, tf))
                    continue;
            }
#endif
            v min1 = big();
            v min2 = big();
            predicate parity = Pred::unpack(static_cast<mask>(a.tile.syndrome[r]));
            for (int e = e0; e < e1; ++e) {
                const v q = V::sub(V::load(P + static_cast<std::size_t>(ci[e]) * W),
                                   V::load(R + static_cast<std::size_t>(e) * W), cap);
                const v ab = V::abs(q);
                min2 = V::vmin(V::vmax(ab, min1), min2);
                min1 = V::vmin(ab, min1);
                parity = Pred::parity(parity, Pred::nonpos(q));
            }
            const v t1 = transform(min1, tf, e1 - e0 == 1);
            const v t2 = transform(min2, tf, e1 - e0 == 1);
            for (int e = e0; e < e1; ++e) {
                T* pp = P + static_cast<std::size_t>(ci[e]) * W;
                T* rp = R + static_cast<std::size_t>(e) * W;
                const v pv = V::load(pp);
                const v rv = V::load(rp);
                const v q = V::sub(pv, rv, cap);
                const v ab = V::abs(q);
                v msg = Pred::blend(Pred::equal(ab, min1), t1, t2);
                msg = Pred::negate(Pred::parity(parity, Pred::nonpos(q)), msg);
                v pn = V::adddelta(pv, msg, rv, cap);
                if (!all) {
                    pn = Pred::blend(active_pred, pv, pn);
                    msg = Pred::blend(active_pred, rv, msg);
                }
                V::store(pp, pn);
                V::store(rp, msg);
            }
        }
        return true;
    }

    // ---- the int16 pair iteration ---------------------------------------------
    // AVX2 and AVX-512 int16 tiles keep the same two passes in row order. Each register holds two consecutive
    // edges of a row (edge e's shots low, e + 1's high). A row keeps two minima and a parity a half
    // (the syndrome enters the low half only) and merges them by value at its end, so the transform runs once a
    // row on (min1 | min2); an odd row's last edge runs in the low half against +max in the high half, which
    // moves no minimum and no parity. Byte-identical to horizontal_iteration under the admission the decoder takes
    // when it binds this body (SectorDecoder::pair_iteration_admitted): the storage cap 32767, no row naming a column
    // twice (two edges of a register would read one posterior before either writes it) and every stored message
    // within C_max with 2 C_max <= 32767, so `new - old` is exact in the lane.
    template <typename L>
    static typename L::v transform_pairs(typename L::v m, const Transform<T>& tf, bool degree_one) noexcept {
        if (degree_one)
            return L::bcast(sector_detail::min_sum_degree_one_magnitude<T>(tf.storage_cap, tf.clamp, tf.cap));
        if (!tf.default_transform) {
            if (tf.offset > T(0)) m = L::vmax(L::sub(m, L::bcast(tf.offset)), L::zero());
            if (tf.normalization_q15 != 0) m = L::scale(m, tf.normalization_q15);
            if (tf.clamp > T(0)) m = L::vmin(m, L::bcast(tf.clamp));
        }
        return L::vmin(m, L::bcast(tf.cap));
    }
    // A pair vocabulary's predicate as a vector of -1 / 0 words: itself where predicates are compare vectors, and
    // the mask register expanded (L::vector) where they are masks (the AVX-512 pair lanes).
    template <typename L, typename Pred_>
    static typename L::v pair_vector(Pred_ x) noexcept {
        if constexpr (std::is_same_v<Pred_, typename L::v>) return x;
        else return L::vector(x);
    }

    static bool horizontal_iteration_pairs(const LocalVisitArgs<T>& args, mask active) noexcept {
        // Unwritten messages (LocalVisitArgs::messages_zero) are read as the zeros they stand for; every edge of
        // the order's rows is then written below, the inactive lanes with that zero.
        if (args.messages_zero) [[unlikely]] return horizontal_iteration_pairs_body<true>(args, active);
        return horizontal_iteration_pairs_body<false>(args, active);
    }
    template <bool kZero>
    static bool horizontal_iteration_pairs_body(const LocalVisitArgs<T>& args, mask active) noexcept {
        using L = typename V::Pair;
        using pv = typename L::v;
        const LocalVisitArgs<T> a = args;
        const Geometry& g = a.geo;
        T* LDPC_RESTRICT P = a.tile.posterior;
        T* LDPC_RESTRICT R = a.tile.messages;
        const int* LDPC_RESTRICT ci = g.csr_ind;
        const Transform<T> tf = a.tf;
        const bool all = active == V::kAll;
        // (a predicate is the vocabulary's own type: a compare vector, or a mask register in the AVX-512 pair lanes)
        const auto active_pred = L::lanes(active);
        const pv big = L::bcast(std::numeric_limits<T>::max());
        const auto at = [](T* base, int i) { return base + static_cast<std::size_t>(i) * W; };
        // the stored messages of edges e, e + 1; of edge e low (zero high); of edge e in both halves
        const auto r_pair = [&](int e) { if constexpr (kZero) return L::zero(); else return L::load(at(R, e)); };
        const auto r_low = [&](int e) { if constexpr (kZero) return L::zero(); else return L::low(at(R, e), T(0)); };
        const auto r_twice = [&](int e) { if constexpr (kZero) return L::zero(); else return L::twice(at(R, e)); };
        for (int idx = 0; idx < g.rows; ++idx) {
            const int r = a.order ? a.order[idx] : idx;
            const int e0 = g.csr_ptr[r];
            const int e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            pv min1 = big;
            pv min2 = big;
            // A parity is kept in the lanes' sign bits (the syndrome's lanes enter as -1 words; negate() reads only
            // the sign of what it is given). It is a vector in every vocabulary (pair_vector: a mask-register
            // predicate is expanded into its words).
            pv parity = pair_vector<L>(L::low_only(L::lanes(a.tile.syndrome[r])));
            // The incoming value is read before its repair (L::sub_raw): its sign and zero are the repaired
            // value's, and its magnitude differs only where the repaired one is the format's maximum, 32767, which
            // the unsigned minima, seeded at that maximum, keep as 32767 either way. The values themselves are
            // XORed into the parity: the parity of the negative ones, which is the rule's parity (of the
            // nonpositive ones) in a row without a zero value.
            const auto fold = [&](pv q) {
                const pv ab = L::abs(q);
                min2 = L::vminu(L::vmaxu(ab, min1), min2);
                min1 = L::vminu(ab, min1);
                parity = L::pxor(parity, q);
            };
            int e = e0;
            // Not unrolled: a row is a handful of pairs long, and an unrolled loop tests the parity of its trip
            // count on every row, a data-dependent branch beside the loop's own exit.
#pragma GCC unroll 1
            for (; e + 1 < e1; e += 2) fold(L::sub_raw(L::pair(at(P, ci[e]), at(P, ci[e + 1])), r_pair(e)));
            if (e < e1) fold(L::sub_raw(L::low(at(P, ci[e]), std::numeric_limits<T>::max()), r_low(e)));
            // A row with a zero value in some lane (a zero first minimum there) is rare: its parity is counted
            // again by the rule's own predicate, and its messages take their signs from that predicate.
            const bool zeros = L::any_zero(min1);
            if (zeros) [[unlikely]] {
                parity = pair_vector<L>(L::low_only(L::lanes(a.tile.syndrome[r])));
                for (e = e0; e + 1 < e1; e += 2)
                    parity = L::pxor(parity, pair_vector<L>(L::nonpos(L::sub_raw(L::pair(at(P, ci[e]), at(P, ci[e + 1])),
                                                                                  r_pair(e)))));
                if (e < e1)
                    parity = L::pxor(parity, pair_vector<L>(L::nonpos(L::sub_raw(
                                                 L::low(at(P, ci[e]), std::numeric_limits<T>::max()), r_low(e)))));
            }
            const pv minima = L::minima(min1, min2);
            const pv t = transform_pairs<L>(minima, tf, e1 - e0 == 1);
            const pv m1 = L::low_both(minima);
            // The row's parity is given to the two magnitudes once: an edge's message is then t1 or t2 negated
            // where its own incoming value is nonpositive. t2 is taken where the edge's magnitude is the first
            // minimum, as t1 ^ ((t1 ^ t2) & equal); an unrepaired magnitude (32768 as a word) equals no minimum,
            // and where the repaired one would (a minimum of 32767) both minima are 32767 and t1 is t2. A
            // vocabulary whose predicates are mask registers (it names L::p; row_parity is then a mask) selects t2
            // by the mask in one instruction instead.
            constexpr bool mask_predicates = requires { typename L::p; };
            const auto row_parity = L::parity(parity);
            const pv t1 = L::negate(row_parity, L::low_both(t));
            const pv t2 = L::negate(row_parity, L::high_both(t));
            const pv t12 = L::pxor(t1, t2);
            // (`with_zeros`: the row's two forms of one loop, chosen once a row)
            const auto second_pass = [&](auto with_zeros) {
                const auto update = [&](pv pv_, pv rv, pv& pn, pv& msg) {
                    const pv q = L::sub_raw(pv_, rv);
                    pv magnitude;
                    if constexpr (mask_predicates) magnitude = L::blend(L::eq(L::abs(q), m1), t1, t2);
                    else magnitude = L::pxor(t1, L::pand(t12, L::eq(L::abs(q), m1)));
                    // without a zero value, nonpositive is negative: the value's own sign negates
                    if constexpr (decltype(with_zeros)::value) msg = L::negate(L::nonpos(q), magnitude);
                    else msg = L::sign(magnitude, q);
                    // An inactive lane's message is its old one, blended in before the add: its delta is then 0
                    // and adddelta returns max(pv, -32767) = pv (every stored code is within +-32767), so the
                    // posterior needs no blend of its own.
                    if (!all) msg = L::blend(active_pred, rv, msg);
                    pn = L::adddelta(pv_, msg, rv);
                };
                int k = e0;
#pragma GCC unroll 1
                for (; k + 1 < e1; k += 2) {
                    pv pn, msg;
                    update(L::pair(at(P, ci[k]), at(P, ci[k + 1])), r_pair(k), pn, msg);
                    L::store_pair(at(P, ci[k]), at(P, ci[k + 1]), pn);
                    L::store(at(R, k), msg);
                }
                if (k < e1) {
                    pv pn, msg;
                    update(L::twice(at(P, ci[k])), r_twice(k), pn, msg);
                    L::store_low(at(P, ci[k]), pn);
                    L::store_low(at(R, k), msg);
                }
            };
            if (zeros) [[unlikely]] second_pass(std::true_type{});
            else second_pass(std::false_type{});
        }
        return true;
    }

    // ---- vertical (serial bitwise) iteration --------------------------------
    // Two sweeps over the columns, as in bp/cpu/simd/vertical_sweeps.hpp, with one running value a row and one slot an
    // edge in LocalVisitArgs::scratch. Backward: a slot takes the running value of its row and the edge's incoming value
    // joins that value, so a slot holds the signed minimum of the incoming values after it. Forward: the running values
    // start again with the sign of the syndrome, a column forms its messages from the running values and its slots, and
    // its new incoming values join their rows.
    // False: the settled test held inside the iteration. It is read every 64 columns of the forward sweep, so a settled
    // team path abandons its visit within the iteration, unread (local_visit).
    static v join(v a, v b) noexcept {
        return Pred::negate(Pred::parity(Pred::nonpos(a), Pred::nonpos(b)), V::vmin(V::abs(a), V::abs(b)));
    }
    static bool vertical_iteration(const LocalVisitArgs<T>& args, mask active) noexcept {
        const LocalVisitArgs<T> a = args;  // a local copy: see minsum_aggregate
        const Geometry& g = a.geo;
        T* LDPC_RESTRICT P = a.tile.posterior;
        T* LDPC_RESTRICT R = a.tile.messages;
        T* LDPC_RESTRICT row_value = a.scratch;
        T* LDPC_RESTRICT slot = a.scratch + static_cast<std::size_t>(g.rows) * W;
        const bool all = active == V::kAll;
        const predicate active_pred = Pred::unpack(active);
        const Transform<T> tf = a.tf;
        const T cap = std::is_integral_v<T> ? tf.storage_cap : tf.cap;
        const auto at = [](T* base, int i) { return base + static_cast<std::size_t>(i) * W; };
        for (int r = 0; r < g.rows; ++r) V::store(at(row_value, r), big());
        for (int idx = g.columns; idx-- > 0;) {
            const int c = a.order ? a.order[idx] : idx;
            const v pv = V::load(at(P, c));
            for (int k = g.csc_ptr[c]; k < g.csc_ptr[c + 1]; ++k) {
                T* const value = at(row_value, g.csc_row[k]);
                const v after = V::load(value);
                V::store(at(slot, k), after);
                V::store(value, join(after, V::sub(pv, V::load(at(R, g.csc_edge[k])), cap)));
            }
        }
        for (int r = 0; r < g.rows; ++r)
            V::store(at(row_value, r), Pred::negate(Pred::unpack(static_cast<mask>(a.tile.syndrome[r])), big()));
        for (int idx = 0; idx < g.columns; ++idx) {
            if (a.stop && (idx & 63) == 63 && a.stop(a.stop_context)) return false;
            const int c = a.order ? a.order[idx] : idx;
            const int k0 = g.csc_ptr[c];
            const int k1 = g.csc_ptr[c + 1];
            if (k0 == k1) continue;
            v pv = V::load(at(P, c));
            for (int k = k0; k < k1; ++k) {
                const int r = g.csc_row[k];
                T* const rp = at(R, g.csc_edge[k]);
                const v rv = V::load(rp);
                const v before = V::load(at(row_value, r));
                const v after = V::load(at(slot, k));
                v msg = transform(V::vmin(V::abs(before), V::abs(after)), tf, g.csr_ptr[r + 1] - g.csr_ptr[r] == 1);
                msg = Pred::negate(Pred::parity(Pred::nonpos(before), Pred::nonpos(after)), msg);
                v pn = V::adddelta(pv, msg, rv, cap);
                if (!all) {
                    pn = Pred::blend(active_pred, pv, pn);
                    msg = Pred::blend(active_pred, rv, msg);
                }
                pv = pn;
                V::store(rp, msg);
            }
            V::store(at(P, c), pv);
            for (int k = k0; k < k1; ++k) {
                T* const value = at(row_value, g.csc_row[k]);
                V::store(value, join(V::load(value), V::sub(pv, V::load(at(R, g.csc_edge[k])), cap)));
            }
        }
        return true;
    }

    // ---- flooding iteration -------------------------------------------------------
    // SectorAxis::Flooding: every check updates from the posteriors as they stood at the iteration's start. The iteration
    // copies the posterior plane into LocalVisitArgs::scratch, [columns][W]; each row forms its incoming
    // values q = copy - R and its messages exactly as horizontal_iteration forms them (the strict sign rule, the tie
    // rule's exclude-self minimum, the transform, the degree-one ceiling and the saturating subtraction), and adds
    // each new message's change into the live posterior with the same saturating add, rows in natural order and a
    // row's edges in CSR order. The posterior stays the one plane every later stage reads (the history fold, the
    // local check, the evidence export, the repair). No order is read: a flooding iteration has none. The iteration is the
    // sector family's own, with its numeric rules and its warm posterior (prior plus stored messages); its bytes can
    // differ from those of the central classes' SingleScanFlooding. False: a one-lane visit's settled
    // test held inside the iteration (read every kSettledTestRows rows, as horizontal_iteration reads it); the abandoned
    // path is never read.
    static bool flooding_iteration(const LocalVisitArgs<T>& args, mask active) noexcept {
        const LocalVisitArgs<T> a = args;  // a local copy: see minsum_aggregate
        const Geometry& g = a.geo;
        T* LDPC_RESTRICT P = a.tile.posterior;
        T* LDPC_RESTRICT R = a.tile.messages;
        T* LDPC_RESTRICT S = a.scratch;
        const int* LDPC_RESTRICT ci = g.csr_ind;
        const bool all = active == V::kAll;
        const predicate active_pred = Pred::unpack(active);
        const Transform<T> tf = a.tf;
        const T cap = std::is_integral_v<T> ? tf.storage_cap : tf.cap;
        // An empty sector has no columns and no posterior plane: copying nothing from a null plane is still
        // undefined behaviour for memcpy, so the copy runs only for a sector with columns.
        if (const std::size_t plane = static_cast<std::size_t>(g.columns) * static_cast<std::size_t>(W); plane != 0)
            std::memcpy(S, P, sizeof(T) * plane);
        for (int r = 0; r < g.rows; ++r) {
            if constexpr (W == 1) {
                if (a.stop && (r & (kSettledTestRows - 1)) == kSettledTestRows - 1 && a.stop(a.stop_context))
                    return false;
            }
            const int e0 = g.csr_ptr[r];
            const int e1 = g.csr_ptr[r + 1];
            if (e0 == e1) continue;
            v min1 = big();
            v min2 = big();
            predicate parity = Pred::unpack(static_cast<mask>(a.tile.syndrome[r]));
            for (int e = e0; e < e1; ++e) {
                const v q = V::sub(V::load(S + static_cast<std::size_t>(ci[e]) * W),
                                   V::load(R + static_cast<std::size_t>(e) * W), cap);
                const v ab = V::abs(q);
                min2 = V::vmin(V::vmax(ab, min1), min2);
                min1 = V::vmin(ab, min1);
                parity = Pred::parity(parity, Pred::nonpos(q));
            }
            const v t1 = transform(min1, tf, e1 - e0 == 1);
            const v t2 = transform(min2, tf, e1 - e0 == 1);
            for (int e = e0; e < e1; ++e) {
                T* pp = P + static_cast<std::size_t>(ci[e]) * W;
                T* rp = R + static_cast<std::size_t>(e) * W;
                const v rv = V::load(rp);
                const v q = V::sub(V::load(S + static_cast<std::size_t>(ci[e]) * W), rv, cap);
                const v ab = V::abs(q);
                v msg = Pred::blend(Pred::equal(ab, min1), t1, t2);
                msg = Pred::negate(Pred::parity(parity, Pred::nonpos(q)), msg);
                const v pv = V::load(pp);
                v pn = V::adddelta(pv, msg, rv, cap);
                if (!all) {
                    pn = Pred::blend(active_pred, pv, pn);
                    msg = Pred::blend(active_pred, rv, msg);
                }
                V::store(pp, pn);
                V::store(rp, msg);
            }
        }
        return true;
    }

    // ---- local syndrome check (hard decisions) ---------------------------
    // Exact in the `required` lanes only: the scan stops once every one of
    // them holds an unsatisfied row.
    static mask unsatisfied_lanes(const Geometry& g, const T* P,
                                  const std::uint16_t* syndrome, mask required) noexcept {
        if constexpr (requires { typename V::Pair; }) {
            return unsatisfied_pairs<typename V::Pair>(g, P, syndrome, required);
        } else if constexpr (requires { typename V::CodeBodies::ReadPair; }) {
            return unsatisfied_pairs<typename V::CodeBodies::ReadPair>(g, P, syndrome, required);
        } else {
            mask unsat = 0;
            for (int r = 0; r < g.rows; ++r) {
                mask acc = static_cast<mask>(syndrome[r]);
                for (int e = g.csr_ptr[r]; e < g.csr_ptr[r + 1]; ++e) {
                    acc = static_cast<mask>(acc ^ V::nonpos(V::load(P + static_cast<std::size_t>(g.csr_ind[e]) * W)));
                }
                unsat = static_cast<mask>(unsat | acc);
                if ((unsat & required) == required) break;
            }
            return static_cast<mask>(unsat & V::kAll);
        }
    }

    // The same check over a 16-bit pair vocabulary L: two edges a register, the row's decisions folded as compare
    // vectors and read as lane bits once a row (an odd row's last edge against +max).
    template <typename L>
    static mask unsatisfied_pairs(const Geometry& g, const T* P, const std::uint16_t* syndrome, mask required) noexcept {
        mask unsat = 0;
        const int* LDPC_RESTRICT ci = g.csr_ind;
        for (int r = 0; r < g.rows; ++r) {
            decltype(L::nonpos(L::zero())) acc{};  // no lane set, in the vocabulary's predicate type
            int e = g.csr_ptr[r];
            const int e1 = g.csr_ptr[r + 1];
            for (; e + 1 < e1; e += 2)
                acc = L::pxor(acc, L::nonpos(L::pair(P + static_cast<std::size_t>(ci[e]) * W,
                                                     P + static_cast<std::size_t>(ci[e + 1]) * W)));
            if (e < e1)
                acc = L::pxor(acc, L::nonpos(L::low(P + static_cast<std::size_t>(ci[e]) * W, std::numeric_limits<T>::max())));
            unsat = static_cast<mask>(unsat | static_cast<mask>(static_cast<mask>(syndrome[r]) ^ static_cast<mask>(L::parity_bits(acc))));
            if ((unsat & required) == required) break;
        }
        return static_cast<mask>(unsat & V::kAll);
    }

    // The width-1 check, the predicate of unsatisfied_lanes at one lane (v <= 0): the columns decided one flip their
    // rows in a copy of the targets, and a satisfied sector leaves none set. A visit decides a handful of a sector's
    // columns, so the check is one scan of the posterior.
    template <typename P>
    static bool local_satisfied(const Geometry& g, const P* posterior, const std::uint8_t* target) noexcept {
        const auto each_one = [&](const auto& flip_column) noexcept {
            constexpr int kBlock = 1024;
            int one[kBlock];
            for (int c = 0; c < g.columns; c += kBlock) {
                const int count = list_positions(std::min(kBlock, g.columns - c), one,
                    [&](int at, int n) noexcept { return nonpositive_word(posterior + c + at, n); });
                for (int i = 0; i < count; ++i) flip_column(g.column_at ? int{g.column_at[c + one[i]]} : c + one[i]);
            }
        };
        if constexpr (std::is_same_v<T, std::int16_t> && W == 1) {
            // With at most 64 rows, H times the hard decision is the XOR
            // of the selected column masks, including ties at zero.
            if (g.packed_columns) {
                auto residual = g.packed_syndrome;
                each_one([&](int c) noexcept { residual ^= g.packed_columns[c]; });
                return residual == 0;
            }
        }
        if (!g.csc_ptr || g.rows > bp_detail::kProbeFoldRowsMax)
            return bp_detail::gathered_rows_match(g.csr_ptr, g.csr_ind, g.rows, target, posterior);
        std::uint8_t residual[bp_detail::kProbeFoldRowsMax];
        std::memcpy(residual, target, static_cast<std::size_t>(g.rows));
        each_one([&](int c) noexcept {
            for (int k = g.csc_ptr[c]; k < g.csc_ptr[c + 1]; ++k) residual[g.csc_row[k]] ^= 1U;
        });
        std::uint8_t open = 0;
        for (int r = 0; r < g.rows; ++r) open = static_cast<std::uint8_t>(open | residual[r]);
        return open == 0;
    }

    // The round-minimum plane (decoders/core/llr_history.hpp): the first completed iteration copies the posterior,
    // every later one keeps `posterior < held ? posterior : held` per lane (a tie keeps the held value).
    static void fold_history(const LocalVisitArgs<T>& a, bool first) noexcept {
        if constexpr (requires { typename V::Pair; }) {
            // The pair vocabulary's planes are contiguous 16-bit lanes: the kept value is the lanes' minimum.
            const std::size_t n = static_cast<std::size_t>(a.geo.columns) * W;
            const T* LDPC_RESTRICT p = a.tile.posterior;
            T* LDPC_RESTRICT h = a.history;
            if (first) {
                std::memcpy(h, p, n * sizeof(T));
            } else {
                for (std::size_t i = 0; i < n; ++i) h[i] = p[i] < h[i] ? p[i] : h[i];
            }
            return;
        }
        for (int c = 0; c < a.geo.columns; ++c) {
            const std::size_t o = static_cast<std::size_t>(c) * W;
            const v p = V::load(a.tile.posterior + o);
            V::store(a.history + o, first ? p : V::blend(V::lt(p, V::load(a.history + o)), V::load(a.history + o), p));
        }
    }

    // ---- exported entry points ------------------------------------------
    template <bool Vertical>
    static void local_visit(LocalVisitArgs<T>& a) noexcept {
        mask active = lanes(a.active_mask);
        a.satisfied_mask = 0;
        a.iterations_executed = 0;
        a.active_lane_iterations = 0;
        if (a.messages_zero) {
            // Only the pair iteration reads unwritten messages as zero, and only in an iteration it runs.
            constexpr bool pairs = !Vertical && requires { typename V::Pair; };
            if (!pairs || !active || a.iterations < 1) {
                std::fill_n(a.tile.messages, static_cast<std::size_t>(a.geo.edges) * W, T(0));
                a.messages_zero = false;
            }
        }
        a.history_on_posterior = false;
        if (!active) return;
        for (int iteration = 0; next_iteration(iteration, a.iterations);) {
            if (a.history_on_posterior) {
                // the first iteration's plane, before this iteration changes the posterior
                fold_history(a, true);
                a.history_on_posterior = false;
            }
            a.active_lane_iterations += static_cast<std::uint64_t>(std::popcount(bits(active)));
            bool complete;
            if constexpr (Vertical) complete = vertical_iteration(a, active);
            else complete = horizontal_iteration(a, active);
            if (!complete) {
                a.stopped = true;
                break;
            }
            a.messages_zero = false;  // the pair iteration wrote every message
            a.iterations_executed = iteration;
            if (a.history) {
                if (iteration == 1 && a.defer_history_copy) a.history_on_posterior = true;
                else fold_history(a, iteration == 1);
            }
            if (iteration < a.iterations && a.stop && a.stop(a.stop_context)) {
                a.stopped = true;
                break;
            }
            if (a.check_interval > 0 && (iteration % a.check_interval) == 0) {
                const mask unsat = W == 1 && a.tile.syndrome_bytes ? (local_satisfied(a.geo, a.tile.posterior, a.tile.syndrome_bytes) ? mask(0) : active)
                                                                    : unsatisfied_lanes(a.geo, a.tile.posterior, a.tile.syndrome, active);
                const mask satisfied = static_cast<mask>(active & static_cast<mask>(~unsat));
                a.satisfied_mask |= bits(satisfied);
                active = static_cast<mask>(active & unsat);
                if (!active) break;
            }
        }
    }

    // The flooding visit (Kernels::local_visit_f_minsum): local_visit's loop (the counters, the history fold after
    // each completed iteration, the settled test between iterations and the local check every check_interval iterations, which
    // retires a satisfied lane from the visit's later iterations) around flooding_iteration.
    static void local_visit_flooding(LocalVisitArgs<T>& a) noexcept {
        mask active = lanes(a.active_mask);
        a.satisfied_mask = 0;
        a.iterations_executed = 0;
        a.active_lane_iterations = 0;
        if (!active) return;
        for (int iteration = 0; next_iteration(iteration, a.iterations);) {
            a.active_lane_iterations += static_cast<std::uint64_t>(std::popcount(bits(active)));
            if (!flooding_iteration(a, active)) {
                a.stopped = true;
                break;
            }
            a.iterations_executed = iteration;
            if (a.history) fold_history(a, iteration == 1);
            if (iteration < a.iterations && a.stop && a.stop(a.stop_context)) {
                a.stopped = true;
                break;
            }
            if (a.check_interval > 0 && (iteration % a.check_interval) == 0) {
                const mask unsat = W == 1 && a.tile.syndrome_bytes ? (local_satisfied(a.geo, a.tile.posterior, a.tile.syndrome_bytes) ? mask(0) : active)
                                                                    : unsatisfied_lanes(a.geo, a.tile.posterior, a.tile.syndrome, active);
                const mask satisfied = static_cast<mask>(active & static_cast<mask>(~unsat));
                a.satisfied_mask |= bits(satisfied);
                active = static_cast<mask>(active & unsat);
                if (!active) break;
            }
        }
    }

    // Flush-to-zero (x86 MXCSR.FZ) for the duration of one exact-factor call
    // of the lane exact math (its cycle-0 publication included), restored on
    // exit; DAZ stays off, so a subnormal input keeps its compare and zero
    // semantics. The Estrin powers inside the phi polynomials (e^4, e^8,
    // u^8, t^8) fall below the normal range for ordinary message magnitudes
    // and each such result costs a microcode assist, yet every one of them
    // is added to a term near one, so Phi::phi returns the same bits with or
    // without the flush (the sector decoder probe compares the kernels' phis
    // with the unflushed scalar polynomial on a strided scan of every
    // non-negative float, and on all of them with
    // LDPC_SECTOR_PHI_EXHAUSTIVE=1). Every other operation of these kernels
    // is exact or stays in the normal range. Other ISAs run unflushed.
    struct FlushSubnormalResults {
#if defined(__SSE2__) || defined(_M_X64)
        unsigned int saved = _mm_getcsr();
        FlushSubnormalResults() noexcept { _mm_setcsr(saved | _MM_FLUSH_ZERO_ON); }
        ~FlushSubnormalResults() { _mm_setcsr(saved); }
        FlushSubnormalResults(const FlushSubnormalResults&) = delete;
        FlushSubnormalResults& operator=(const FlushSubnormalResults&) = delete;
#endif
    };

    static void exact_extrinsic_initial(const ExactInitialArgs<T>& a) noexcept {
        const T cap = a.cap;
        if constexpr (std::is_same_v<T, float>) {
            std::optional<FlushSubnormalResults> flush;
            if (a.flush_subnormals) flush.emplace();
            const mask active = lanes(a.active_mask);
            const bool all = active == V::kAll;
            const v vcap = V::bcast(cap);
            const v ncap = V::bcast(-cap);
            const int groups = a.group_list ? a.group_list_count : a.columns;
            for (int listed = 0; listed < groups; ++listed) {
                const int g = a.group_list ? a.group_list[listed] : listed;
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                const v ev = V::vmin(V::vmax(V::load(a.evidence + static_cast<std::size_t>(g) * W), ncap), vcap);
                if (k1 - k0 == 1) {
                    V::store(a.out + static_cast<std::size_t>(a.group_parent_ind[k0]) * W, ev);
                    continue;
                }
                const mask zero = V::eq(ev, V::zero());
                // Zero evidence on every active lane: every member publishes
                // +0 there, so no phi is evaluated.
                if (static_cast<mask>(zero & active) == active) {
                    for (int k = k0; k < k1; ++k) {
                        T* dst = a.out + static_cast<std::size_t>(a.group_parent_ind[k]) * W;
                        V::store(dst, all ? V::zero() : V::blend(active, V::load(dst), V::zero()));
                    }
                    continue;
                }
                const mask eneg = V::lt(ev, V::zero());
                const v ephi = phi_uniform(V::abs(ev));
                // one member's publication from its capped outer magnitude
                const auto publish = [&](int j, v mag) {
                    T* dst = a.out + static_cast<std::size_t>(j) * W;
                    // branchless sign: the exclusion's sign bit spread over the lanes
                    const mask xneg = static_cast<mask>(static_cast<mask>(0U - static_cast<std::uint32_t>(a.excl_neg[j] & 1U)) & V::kAll);
                    mag = V::negate_where(static_cast<mask>(eneg ^ xneg), mag);
                    mag = V::blend(zero, mag, V::zero());
                    if (!all) mag = V::blend(active, V::load(dst), mag);
                    V::store(dst, mag);
                };
                if (a.class_count && a.class_count[g] != 0) {
                    // a classed group: one outer phi per bit-equal coefficient,
                    // the same expression on the same operands as each member's;
                    // one pass over the members, the magnitude renewed at each
                    // class boundary
                    int c = k0;
                    v mag = V::vmin(phi_uniform(V::add(ephi, V::bcast(a.class_phi[c]))), vcap);
                    for (int m = k0; m < k1; ++m) {
                        if (m == a.class_end[c]) {
                            ++c;
                            mag = V::vmin(phi_uniform(V::add(ephi, V::bcast(a.class_phi[c]))), vcap);
                        }
                        publish(a.class_member[m], mag);
                    }
                    continue;
                }
                for (int k = k0; k < k1; ++k) {
                    const int j = a.group_parent_ind[k];
                    publish(j, V::vmin(phi_uniform(V::add(ephi, V::bcast(a.excl_phi[j]))), vcap));
                }
            }
        } else {
            // Double evaluates libm phi separately for each active lane.
            const int groups = a.group_list ? a.group_list_count : a.columns;
            for (int listed = 0; listed < groups; ++listed) {
                const int g = a.group_list ? a.group_list[listed] : listed;
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                for (int l = 0; l < W; ++l) {
                    const T ev = std::min(std::max(a.evidence[static_cast<std::size_t>(g) * W + static_cast<std::size_t>(l)], -cap), cap);
                    if (k1 - k0 == 1) {
                        a.out[static_cast<std::size_t>(a.group_parent_ind[k0]) * W + static_cast<std::size_t>(l)] = ev;
                        continue;
                    }
                    if (!((a.active_mask >> l) & 1U)) continue;
                    if (ev == T(0)) {
                        for (int k = k0; k < k1; ++k) {
                            a.out[static_cast<std::size_t>(a.group_parent_ind[k]) * W + static_cast<std::size_t>(l)] = T(0);
                        }
                        continue;
                    }
                    const double ephi = sector_detail::phi_of<double>(std::fabs(static_cast<double>(ev)));
                    const std::uint8_t eneg = ev < T(0) ? 1U : 0U;
                    for (int k = k0; k < k1; ++k) {
                        const int j = a.group_parent_ind[k];
                        const T mag = std::min(static_cast<T>(sector_detail::phi_of<double>(ephi + static_cast<double>(a.excl_phi[j]))), cap);
                        a.out[static_cast<std::size_t>(j) * W + static_cast<std::size_t>(l)] = (eneg ^ a.excl_neg[j]) ? -mag : mag;
                    }
                }
            }
        }
    }

    // ---- exact projection factor in float lanes (SectorExactMath::Lane) --
    // The double route's per-lane arithmetic (sector_decoder.tpp's
    // exact_aggregate, sector_interface.hpp's parity_extrinsic) evaluated
    // with the lane phi: a zero member caches phi 0 (so every sum below adds
    // only positive phis, in member order), the zero count is two lane masks
    // (at least one, at least two) and the parity XORs strict signs. Each
    // group writes whole vectors; the value-dependent branches are the
    // whole-vector one below and the extrinsic's skip of a group whose
    // evidence is zero on every active lane, and neither changes a bit.

    // Phi::phi with its branch chosen per vector: when every lane lies on one
    // side of 1, only that side is evaluated, on the same floored argument
    // phi selects it from, so the bits equal Phi::phi's in every lane (the
    // W = 1 body always takes one side).
    template <typename L>
    static typename L::v phi_uniform_lanes(typename L::v x0) noexcept {
        using Phi = PhiLanes<L>;
        const typename L::v x = Phi::floored(x0);
        const typename L::mask small = L::lt(x, L::bcast(T(1)));
        if (small == 0) return Phi::phi_exp(x);
        if (small == L::kAll) return Phi::phi_log(x);
        return Phi::phi(x0);
    }
    static v phi_uniform(v x0) noexcept { return phi_uniform_lanes<V>(x0); }

    static void exact_aggregate(const ExactLaneArgs<T>& a) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            const mask active = lanes(a.active_mask);
            const bool all = active == V::kAll;
            const v vcap = V::bcast(a.cap);
            // First, outside the flush (a subnormal sum keeps its value, as
            // the decoder's parent pass formed it): each member's cavity
            // clip(lambda_j + n_{other -> j}) and its zero and sign lane masks,
            // in member order; a singleton's alpha is its cavity.
            for (int g = 0; g < a.columns; ++g) {
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                for (int k = k0; k < k1; ++k) {
                    const int j = a.group_parent_ind[k];
                    const v m = clip(V::add(V::bcast(a.lambda[j]), V::load(a.other + static_cast<std::size_t>(j) * W)), a.cap);
                    if (k1 - k0 == 1) {
                        V::store(a.alpha + static_cast<std::size_t>(g) * W, m);
                        continue;
                    }
                    V::store(a.member_phi + static_cast<std::size_t>(k) * W, m);
                    a.member_mask[k] = static_cast<std::uint32_t>(V::eq(m, V::zero())) |
                                       (static_cast<std::uint32_t>(V::lt(m, V::zero())) << 16U);
                }
            }
            // Then, under the flush, each member's phi in place of its cavity
            // and the group's alpha.
            FlushSubnormalResults flush;
            (void)flush;
            for (int g = 0; g < a.columns; ++g) {
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                if (k1 - k0 == 1) continue;
                T* dst = a.alpha + static_cast<std::size_t>(g) * W;
                v sum = V::zero();
                mask parity = 0;
                mask zeros = 0;
                for (int k = k0; k < k1; ++k) {
                    T* slot = a.member_phi + static_cast<std::size_t>(k) * W;
                    const v m = V::load(slot);
                    const mask zero = static_cast<mask>(a.member_mask[k] & 0xFFFFU);
                    const v p = V::blend(zero, phi_uniform(V::abs(m)), V::zero());
                    V::store(slot, p);
                    sum = V::add(sum, p);
                    parity = static_cast<mask>(parity ^ static_cast<mask>(a.member_mask[k] >> 16U));
                    zeros = static_cast<mask>(zeros | zero);
                }
                v alpha = V::negate_where(parity, V::vmin(phi_uniform(sum), vcap));
                alpha = V::blend(zeros, alpha, V::zero());
                if (!all) alpha = V::blend(active, V::load(dst), alpha);
                V::store(dst, alpha);
            }
        } else {
            (void)a;
        }
    }

    static void exact_extrinsic(const ExactLaneArgs<T>& a) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            FlushSubnormalResults flush;
            (void)flush;
            const mask active = lanes(a.active_mask);
            const bool all = active == V::kAll;
            const v vcap = V::bcast(a.cap);
            const v ncap = V::bcast(-a.cap);
            for (int g = 0; g < a.columns; ++g) {
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                const v ev = V::vmin(V::vmax(V::load(a.evidence + static_cast<std::size_t>(g) * W), ncap), vcap);
                if (k1 - k0 == 1) {
                    V::store(a.out + static_cast<std::size_t>(a.group_parent_ind[k0]) * W, ev);
                    continue;
                }
                // Zero evidence on every active lane blocks every member's
                // message there (+0): no prefix and no phi.
                const mask silent = V::eq(ev, V::zero());
                if (static_cast<mask>(silent & active) == active) {
                    for (int k = k0; k < k1; ++k) {
                        const std::size_t o = static_cast<std::size_t>(a.group_parent_ind[k]) * W;
                        V::store(a.out + o, all ? V::zero() : V::blend(active, V::load(a.out + o), V::zero()));
                    }
                    continue;
                }
                // forward: exclusive prefix sums, the sign parity (evidence
                // included) and the zero-count masks
                v run = V::zero();
                mask parity = V::lt(ev, V::zero());
                mask one = 0;
                mask two = 0;
                // (the aggregate's member-order phis and lane masks)
                const auto zero_of = [&](int k) { return static_cast<mask>(a.member_mask[k] & 0xFFFFU); };
                const auto negative_of = [&](int k) { return static_cast<mask>(a.member_mask[k] >> 16U); };
                for (int k = k0; k < k1; ++k) {
                    const mask zero = zero_of(k);
                    V::store(a.prefix + static_cast<std::size_t>(k - k0) * W, run);
                    run = V::add(run, V::load(a.member_phi + static_cast<std::size_t>(k) * W));
                    parity = static_cast<mask>(parity ^ negative_of(k));
                    two = static_cast<mask>(two | (one & zero));
                    one = static_cast<mask>(one | zero);
                }
                // backward: the suffix starts at the evidence phi
                v suffix = phi_uniform(V::abs(ev));
                for (int k = k1; k-- > k0;) {
                    const std::size_t o = static_cast<std::size_t>(a.group_parent_ind[k]) * W;
                    const v rest = V::add(V::load(a.prefix + static_cast<std::size_t>(k - k0) * W), suffix);
                    suffix = V::add(suffix, V::load(a.member_phi + static_cast<std::size_t>(k) * W));
                    // zero evidence, or a zero among the other members
                    const mask self = zero_of(k);
                    const mask blocked = static_cast<mask>(
                        (silent | two | (one & static_cast<mask>(~self))) & V::kAll);
                    v msg = V::negate_where(static_cast<mask>(parity ^ negative_of(k)),
                                            V::vmin(phi_uniform(rest), vcap));
                    msg = V::blend(blocked, msg, V::zero());
                    if (!all) msg = V::blend(active, V::load(a.out + o), msg);
                    V::store(a.out + o, msg);
                }
            }
        } else {
            (void)a;
        }
    }

    // The warm branch is the shared warm fold (bp/cpu/simd/warm_fold.hpp).
    static void install_prior(const InstallArgs<T>& a) noexcept {
        if (a.warm) {
            bp::lanes::warm_fold<V>(a.columns, a.new_prior, a.messages, a.csc_ptr, a.csc_edge,
                                    a.posterior);
        } else {
            for (int c = 0; c < a.columns; ++c) {
                const std::size_t o = static_cast<std::size_t>(c) * W;
                const v nv = V::load(a.new_prior + o);
                V::store(a.posterior + o, nv);
            }
            for (int e = 0; e < a.edges; ++e) {
                V::store(a.messages + static_cast<std::size_t>(e) * W, V::zero());
            }
        }
    }

    static void export_evidence(EvidenceArgs<T>& a) noexcept {
        const auto column = [&a](int c) {
            v evidence = V::zero();
            for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) {
                evidence = V::add(evidence, V::load(a.messages + static_cast<std::size_t>(a.csc_edge[k]) * W));
            }
            V::store(a.evidence + static_cast<std::size_t>(c) * W, evidence);
        };
        if (a.posterior == nullptr) {  // state finite by construction: the evidence alone
            for (int c = 0; c < a.columns; ++c) column(c);
            a.nonfinite = 0U;
            return;
        }
        mask finite = V::kAll;  // |posterior| <= max: false for an infinity and a NaN
        for (int c = 0; c < a.columns; ++c) {
            column(c);
            finite = static_cast<mask>(finite & V::le(V::abs(V::load(a.posterior + static_cast<std::size_t>(c) * W)), big()));
        }
        for (int c = a.columns; c < a.posterior_columns; ++c)
            finite = static_cast<mask>(finite & V::le(V::abs(V::load(a.posterior + static_cast<std::size_t>(c) * W)), big()));
        a.nonfinite = bits(static_cast<mask>(~finite)) & a.active_mask;
    }

    // ---- integer local state: prior install and evidence export ----------
    // Quantisation and dequantisation are the QuantizedLanes members
    // (sector_quantized_lanes.hpp), whose scalar definitions are
    // Quantization::quantize / dequantize; the warm fold is adddelta against
    // zero, i.e. Quantization::add_message (one saturation per stored
    // addition, in CSC order); the evidence adds in CSC order from +0. The
    // width-1 table therefore reproduces the element loops lane for lane.
    // With previous_prior the warm install is posterior + new - previous,
    // one adddelta, which equals that fold under the caller's headroom.
    template <typename P>
    static v quantize_prior(const P* p, const sector_detail::Quantization<T>& q) noexcept {
        if constexpr (std::is_same_v<P, float>) {
            return V::quantize(p, q);
        } else {
            alignas(64) T codes[std::size_t{W}];
            for (int l = 0; l < W; ++l) codes[l] = q.quantize(static_cast<double>(p[l]));
            return V::load(codes);
        }
    }

    template <typename P>
    static void install_quantized(const QuantizedInstallArgs<T, P>& args) noexcept {
        const QuantizedInstallArgs<T, P> a = args;
        const auto& q = *a.quantization;
        const T cap = q.storage_cap;
        if (!a.warm) {
            // A cold install: zero messages, and under cycle-0 codes each column's lanes are its one code (the
            // narrow store of a broadcast code is the code).
            if (!a.defer_message_zero) std::fill_n(a.messages, static_cast<std::size_t>(a.edges) * W, T(0));
            if (a.initial_prior) {
                for (int c = 0; c < a.columns; ++c)
                    std::fill_n(a.posterior + static_cast<std::size_t>(c) * W, std::size_t{W}, a.initial_prior[c]);
                return;
            }
        }
        for (int c = 0; c < a.columns; ++c) {
            const std::size_t o = static_cast<std::size_t>(c) * W;
            v value = a.initial_prior ? V::bcast(a.initial_prior[c])
                : a.code_prior ? V::load(a.code_prior + o) : quantize_prior(a.new_prior + o, q);
            if (a.warm && a.previous_prior) {
                value = V::adddelta(V::load(a.posterior + o), value, V::bcast(a.previous_prior[c]), cap);
            } else if (a.warm) {
                for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) {
                    value = V::adddelta(value, V::load(a.messages + static_cast<std::size_t>(a.csc_edge[k]) * W),
                                        V::zero(), cap);
                }
            }
            V::store(a.posterior + o, value);
        }
    }

    template <typename P>
    static void export_dequantized(const DequantizedEvidenceArgs<T, P>& a) noexcept {
        if constexpr (std::is_same_v<P, float>) {
            using F = typename V::F;
            if (a.integer_sum) {
                for (int c = 0; c < a.columns; ++c) {
                    v sum = V::zero();
                    for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) {
                        sum = V::add(sum, V::load(a.messages + static_cast<std::size_t>(a.csc_edge[k]) * W));
                    }
                    F::store(a.evidence + static_cast<std::size_t>(c) * W, V::dequantize(sum, a.scale));
                }
                return;
            }
            for (int c = 0; c < a.columns; ++c) {
                typename F::v evidence = F::zero();
                for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) {
                    evidence = F::add(evidence, V::dequantize(
                        V::load(a.messages + static_cast<std::size_t>(a.csc_edge[k]) * W), a.scale));
                }
                F::store(a.evidence + static_cast<std::size_t>(c) * W, evidence);
            }
        } else {
            for (int c = 0; c < a.columns; ++c) {
                for (int l = 0; l < W; ++l) {
                    const auto code = [&](int k) {
                        return a.messages[static_cast<std::size_t>(a.csc_edge[k]) * W + static_cast<std::size_t>(l)];
                    };
                    P value = P(0);
                    if (a.integer_sum) {
                        std::int32_t sum = 0;
                        for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) sum += code(k);
                        value = static_cast<P>(sum) * a.scale;
                    } else {
                        for (int k = a.csc_ptr[c]; k < a.csc_ptr[c + 1]; ++k) value += static_cast<P>(code(k)) * a.scale;
                    }
                    a.evidence[static_cast<std::size_t>(c) * W + static_cast<std::size_t>(l)] = value;
                }
            }
        }
    }

    // ---- the settled test's slices (GroupArgs::stop) ---------------------
    // A code pass that is given a test runs in slices of about `stop_members` group members and reads the test
    // between two of them: its loop over a slice is the loop of a pass without a test, which
    // runs as one slice. `first` and the answer count the pass's own loop (group ids, or the listed groups).
    static int group_slice(const GroupArgs<T>& a, int first, int groups) noexcept {
        if (!a.stop) return groups;
        int members = 0, end = first;
        while (end < groups && members <= a.stop_members) {
            const int g = a.group_list ? a.group_list[end] : end;
            members += a.group_parent_ptr[g + 1] - a.group_parent_ptr[g];
            ++end;
        }
        return end;
    }

    // ---- the code interface (integer tables) ----------------------------
    // The i8 interface, and an int16 path's (the int16 table).
    // Integer arithmetic only: Phi and Inv are table reads (V::phi, V::inv),
    // the sums are int32 (int64 in each lane for a column past
    // code_sum_fits_int32) and every stored code lies in [-cap, cap].
    static void export_codes(const CodeEvidenceArgs<T>& args) noexcept {
        const CodeEvidenceArgs<T> a = args;
        if constexpr (std::is_integral_v<T>) {
            if (a.posterior) {
                if constexpr (requires { V::CodeBodies::evidence(a.posterior, a.prior, a.prior_lanes, a.columns, a.cap, a.evidence); }) {
                    V::CodeBodies::evidence(a.posterior, a.prior, a.prior_lanes, a.columns, a.cap, a.evidence);
                    return;
                }
                for (int c = 0; c < a.columns; ++c) {
                    const std::size_t o = static_cast<std::size_t>(c) * W;
                    const v prior = a.prior_lanes ? V::load(a.prior + o) : V::bcast(a.prior[c]);
                    V::store(a.evidence + o, clip(V::sub(V::load(a.posterior + o), prior, std::numeric_limits<T>::max()), a.cap));
                }
                return;
            }
            for (int c = 0; c < a.columns; ++c) {
                const int k0 = a.csc_ptr[c], k1 = a.csc_ptr[c + 1];
                if (!code_sum_fits_int32(k1 - k0, a.cap)) {  // the same sum and clip in int64, lane by lane
                    const std::int64_t cap = a.cap;
                    for (int l = 0; l < W; ++l) {
                        std::int64_t sum = 0;
                        for (int k = k0; k < k1; ++k)
                            sum += a.messages[static_cast<std::size_t>(a.csc_edge[k]) * W + static_cast<std::size_t>(l)];
                        a.evidence[static_cast<std::size_t>(c) * W + static_cast<std::size_t>(l)] =
                            static_cast<T>(sum < -cap ? -cap : sum > cap ? cap : sum);
                    }
                    continue;
                }
                v sum = V::zero();
                for (int k = k0; k < k1; ++k)
                    sum = V::add(sum, V::load(a.messages + static_cast<std::size_t>(a.csc_edge[k]) * W));
                V::store(a.evidence + static_cast<std::size_t>(c) * W, clip(sum, a.cap));
            }
        } else {
            (void)a;
        }
    }

    static void code_aggregate(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if constexpr (std::is_integral_v<T>) {
            const auto& t = *a.table;
            const bool packed = t.packed;
            for (int g = 0; g < a.columns;) {
                const int end = group_slice(a, g, a.columns);
                for (; g < end; ++g) {
                    const int k0 = a.group_parent_ptr[g];
                    const int k1 = a.group_parent_ptr[g + 1];
                    if constexpr (requires { typename V::CodeBodies; V::CodeBodies::aggregate(a.group_parent_ind, k0, k1, a.lambda, a.other, a.cap, t, packed, a.cavity, a.cavity_phi, a.group_min); }) {
                        V::store(a.alpha + static_cast<std::size_t>(g) * W,
                                 V::CodeBodies::aggregate(a.group_parent_ind, k0, k1, a.lambda, a.other, a.cap, t, packed, a.cavity, a.cavity_phi,
                                                          a.group_min ? a.group_min + static_cast<std::size_t>(g) * W : nullptr));
                        continue;
                    }
                    v sum = V::zero(), m = V::zero(), least = big();
                    mask parity = 0, zeros = 0;
                    for (int k = k0; k < k1; ++k) {
                        const int j = a.group_parent_ind[k];
                        const std::size_t o = static_cast<std::size_t>(j) * W;
                        m = clip(V::add(V::bcast(a.lambda[j]), V::load(a.other + o)), a.cap);
                        const v p = V::phi(V::abs(m), t);
                        V::store(a.cavity + o, m);
                        V::B::store(a.cavity_phi + o, p);
                        sum = V::add(sum, p);
                        least = V::vmin(least, m);
                        parity = static_cast<mask>(parity ^ V::lt(m, V::zero()));
                        zeros = static_cast<mask>(zeros | V::eq(m, V::zero()));
                    }
                    if (a.group_min && k1 > k0) V::B::store(a.group_min + static_cast<std::size_t>(g) * W, least);
                    const v alpha = k1 - k0 == 1 ? m : V::blend(zeros, V::negate_where(parity, V::inv(sum, t, packed)), V::zero());
                    V::store(a.alpha + static_cast<std::size_t>(g) * W, alpha);
                }
                // A settled path leaves the pass between two slices (GroupArgs::stop).
                if (g < a.columns && a.stop(a.stop_context)) return;
            }
        } else {
            (void)a;
        }
    }

    static void code_extrinsic(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if constexpr (std::is_integral_v<T>) {
            const auto& t = *a.table;
            const bool packed = t.packed;
            const int groups = a.group_list ? a.group_list_count : a.columns;
            for (int listed = 0; listed < groups; ++listed) {
                const int g = a.group_list ? a.group_list[listed] : listed;
                const int k0 = a.group_parent_ptr[g];
                const int k1 = a.group_parent_ptr[g + 1];
                const v ev = V::load(a.evidence + static_cast<std::size_t>(g) * W);
                if (k1 - k0 == 1) {
                    V::store(a.out + static_cast<std::size_t>(a.group_parent_ind[k0]) * W, ev);
                    continue;
                }
                // forward: exclusive prefix sums (of the aggregate's Phi),
                // the parity (evidence included) and the zero-count masks
                v run = V::zero();
                mask parity = V::lt(ev, V::zero()), one = 0, two = 0;
                for (int k = k0; k < k1; ++k) {
                    const std::size_t o = static_cast<std::size_t>(a.group_parent_ind[k]) * W;
                    const v m = V::load(a.cavity + o);
                    const mask zero = V::eq(m, V::zero());
                    V::B::store(a.prefix + static_cast<std::size_t>(k - k0) * W, run);
                    run = V::add(run, V::B::load(a.cavity_phi + o));
                    parity = static_cast<mask>(parity ^ V::lt(m, V::zero()));
                    two = static_cast<mask>(two | (one & zero));
                    one = static_cast<mask>(one | zero);
                }
                // backward: the suffix starts at the evidence's Phi
                const mask silent = V::eq(ev, V::zero());
                v suffix = V::phi(V::abs(ev), t);
                for (int k = k1; k-- > k0;) {
                    const std::size_t o = static_cast<std::size_t>(a.group_parent_ind[k]) * W;
                    const v m = V::load(a.cavity + o);
                    const v rest = V::add(V::B::load(a.prefix + static_cast<std::size_t>(k - k0) * W), suffix);
                    suffix = V::add(suffix, V::B::load(a.cavity_phi + o));
                    const mask blocked = static_cast<mask>(
                        (silent | two | (one & static_cast<mask>(~V::eq(m, V::zero())))) & V::kAll);
                    const v msg = V::negate_where(static_cast<mask>(parity ^ V::lt(m, V::zero())), V::inv(rest, t, packed));
                    V::store(a.out + o, V::blend(blocked, msg, V::zero()));
                }
            }
        } else {
            (void)a;
        }
    }

    static void code_threshold_initial(ThresholdArgs<T>& a) noexcept {
        if constexpr (std::is_integral_v<T>) {
            if constexpr (requires { V::CodeBodies::threshold_initial(a); }) {
                // the vocabulary's whole pass where it runs (the same marks in the same order)
                if (V::CodeBodies::threshold_initial(a)) return;
            }
            // the lane bounds of every group: bound[max(-E, 0)] (bound[0] for a non-negative lane)
            for (int s = 0; s < 2; ++s) {
                const T* evidence = a.evidence[s];
                std::int32_t* nb = a.scratch[s];
                if constexpr (requires { V::Io::threshold_bounds(evidence, a.columns[s], a.bound, nb); }) {
                    V::Io::threshold_bounds(evidence, a.columns[s], a.bound, nb);
                    continue;
                }
                for (int g = 0; g < a.columns[s]; ++g) {
                    const std::size_t o = static_cast<std::size_t>(g) * W;
                    for (int l = 0; l < W; ++l) {
                        const int e = evidence[o + static_cast<std::size_t>(l)];
                        nb[o + static_cast<std::size_t>(l)] = a.bound[e < 0 ? -e : 0];
                    }
                }
            }
            const auto mark = [&](int s, int g) {
                if (a.marked[s][g]) return;
                a.marked[s][g] = 1U;
                a.list[s][a.count[s]++] = g;
            };
            for (int s = 0; s < 2; ++s) {
                const int* ptr = a.group_parent_ptr[s];
                const int* ind = a.group_parent_ind[s];
                const int* other = a.other_group[s];
                const std::int32_t* mine = a.scratch[s];
                const std::int32_t* theirs = a.scratch[1 - s];
                for (int g = 0; g < a.columns[s]; ++g) {
                    const std::size_t o = static_cast<std::size_t>(g) * W;
                    const mask negative = V::lt(V::load(a.evidence[s] + o), V::zero());
                    if (!bits(negative)) continue;
                    const v limit = V::B::load(mine + o);
                    for (int k = ptr[g]; k < ptr[g + 1]; ++k) {
                        const int j = ind[k], b = other[j];
                        const v sum = b >= 0 ? V::add(limit, V::B::load(theirs + static_cast<std::size_t>(b) * W)) : limit;
                        if (!bits(static_cast<mask>(negative & V::lt(V::bcast(a.lambda[j]), sum)))) continue;
                        mark(s, g);
                        if (b >= 0) mark(1 - s, b);
                    }
                }
            }
        } else {
            (void)a;
        }
    }

    static void code_extrinsic_initial(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if constexpr (std::is_integral_v<T>) {
            const auto& t = *a.table;
            const bool packed = t.packed;
            const int groups = a.group_list ? a.group_list_count : a.columns;
            for (int listed = 0; listed < groups;) {
                const int end = group_slice(a, listed, groups);
                for (; listed < end; ++listed) {
                    const int g = a.group_list ? a.group_list[listed] : listed;
                    const int k0 = a.group_parent_ptr[g];
                    const int k1 = a.group_parent_ptr[g + 1];
                    if constexpr (requires { V::CodeBodies::kInitialRuns; }) {
                        // The vocabulary's run body, on the interface's runs: the group's rows once a run, one
                        // copied a member (a singleton's row is its evidence, as below).
                        if (a.initial_run_ptr && k1 - k0 != 1) {
                            const int r0 = a.initial_run_ptr[g], runs = a.initial_run_ptr[g + 1] - r0;
                            if (runs <= V::CodeBodies::kInitialRuns) {
                                V::CodeBodies::initial_runs(a.evidence + static_cast<std::size_t>(g) * W, a.group_parent_ind + k0,
                                                            a.initial_row + k0, k1 - k0, a.initial_run_phi + r0,
                                                            a.initial_run_inv + r0, runs, t, packed, a.out);
                                continue;
                            }
                        }
                    }
                    const v ev = V::load(a.evidence + static_cast<std::size_t>(g) * W);
                    if (k1 - k0 == 1) {
                        V::store(a.out + static_cast<std::size_t>(a.group_parent_ind[k0]) * W, ev);
                        continue;
                    }
                    const mask silent = V::eq(ev, V::zero());
#if defined(LDPC_SIMD_ISA_NEON)
                    // The NEON int16 width-1 edge table: silent evidence publishes zero directly.
                    if constexpr (requires { V::reuse_initial_exclusions; }) {
                        if (silent == V::kAll) {
                            for (int k = k0; k < k1; ++k) a.out[a.group_parent_ind[k]] = T(0);
                            continue;
                        }
                    }
#endif
                    const mask eneg = V::lt(ev, V::zero());
                    const v ephi = V::phi(V::abs(ev), t);
                    // the evidence's Phi 0 in every lane (saturated or silent):
                    // each member's Inv is its exclusion's alone, one per member
                    const bool flat = V::eq(ephi, V::zero()) == V::kAll;
                    // Equal consecutive exclusions have the same inverse in every shot lane. Signs and zero
                    // flags stay per member; the width-one per-group body remains the direct table oracle.
                    // A member's message is one of three rows of its exclusion: the inverse under the evidence's
                    // sign (zero in a silent lane), its negative where the others' parity is odd (excl_neg bit 0),
                    // or zero where one of the others is zero (bit 1). The rows are stored once an exclusion, as
                    // codes, and a member copies its own.
                    std::int32_t previous = -1;
                    alignas(64) T rows[4][std::size_t{W}];
                    V::store(rows[2], V::zero());
                    V::store(rows[3], V::zero());
                    for (int k = k0; k < k1; ++k) {
                        const int j = a.group_parent_ind[k];
                        const std::int32_t exclusion = a.excl_phi[j];
#if defined(LDPC_SIMD_ISA_NEON)
                        // The same table keeps the inverse of an equal consecutive exclusion.
                        if ((W == 1 && !requires { V::reuse_initial_exclusions; }) || exclusion != previous) {
#else
                        if (W == 1 || exclusion != previous) {
#endif
                            const v inverse = flat ? V::bcast(t.inv(exclusion)) : V::inv(V::add(ephi, V::bcast(exclusion)), t, packed);
                            const v signed_inverse = V::blend(silent, V::negate_where(eneg, inverse), V::zero());
                            V::store(rows[0], signed_inverse);
                            V::store(rows[1], V::sub(V::zero(), signed_inverse, std::numeric_limits<T>::max()));
                            previous = exclusion;
                        }
                        std::memcpy(a.out + static_cast<std::size_t>(j) * W, rows[a.excl_neg[j] & 3U], sizeof(T) * std::size_t{W});
                    }
                }
                // A settled path leaves the pass between two slices (GroupArgs::stop).
                if (listed < groups && a.stop(a.stop_context)) return;
            }
        } else {
            (void)a;
        }
    }

    // The lane bits of `m` as W bytes (lane l at byte l, 0 or 1): eight lanes
    // per 64-bit word (the byte replicated to every byte of the word, bit i
    // isolated in byte i, then + 0x7F per byte carries a set bit into that
    // byte's top bit without crossing bytes) stored little-endian.
    static void store_mask_bytes(std::uint8_t* dst, std::uint32_t m) noexcept {
        if constexpr (W == 1) {
            *dst = static_cast<std::uint8_t>(m & 1U);
        } else {
            for (int base = 0; base < W; base += 8) {
                const int n = W - base < 8 ? W - base : 8;
                std::uint64_t x = static_cast<std::uint64_t>((m >> base) & 0xFFU) * 0x0101010101010101ULL;
                x &= 0x8040201008040201ULL;
                x = ((x + 0x7F7F7F7F7F7F7F7FULL) >> 7) & 0x0101010101010101ULL;
                if constexpr (std::endian::native == std::endian::little) {
                    std::memcpy(dst + base, &x, static_cast<std::size_t>(n));
                } else {
                    for (int l = 0; l < n; ++l) dst[base + l] = static_cast<std::uint8_t>((m >> (base + l)) & 1U);
                }
            }
        }
    }

    static void export_hard(HardCheckArgs<T>& args) noexcept {
        const HardCheckArgs<T> a = args;
        if constexpr (requires { V::CodeBodies::hard(a.posterior, a.geo.columns, a.hard); }) {
            V::CodeBodies::hard(a.posterior, a.geo.columns, a.hard);
            return;
        }
        for (int c = 0; c < a.geo.columns; ++c) {
            const mask h = V::nonpos(V::load(a.posterior + static_cast<std::size_t>(c) * W));
            store_mask_bytes(a.hard + static_cast<std::size_t>(c) * W, bits(h));
        }
    }

    static void hard_check(HardCheckArgs<T>& a) noexcept {
        export_hard(a);
        const mask unsat = unsatisfied_lanes(a.geo, a.posterior, a.syndrome, V::kAll);
        a.satisfied_mask = bits(static_cast<mask>(~unsat));
    }

    // The argument blocks are read from local copies in every body that stores
    // through T* (or the hard bytes): an int8 store is a character-type store,
    // which may alias any object the compiler cannot see is private, so a
    // block read through the reference is reloaded after every store (every
    // pointer and bound, per element) and the loop is never unrolled. A
    // local copy whose address never escapes cannot be aliased. The values
    // read are the same, so every table's output is unchanged.
    static void minsum_aggregate(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        InstallArgs<T> ia{};
        if (a.install) ia = *a.install;
        for (int g = 0; g < a.columns; ++g) {
            v min1 = big();
            mask parity = 0;
            // the bounds as locals: an int8 cavity store would reload them
            const int k0 = a.group_parent_ptr[g];
            const int k1 = a.group_parent_ptr[g + 1];
            for (int k = k0; k < k1; ++k) {
                const int j = a.group_parent_ind[k];
                const std::size_t o = static_cast<std::size_t>(j) * W;
                const v mv = clip(V::add(V::bcast(a.lambda[j]), V::load(a.other + o)), a.cap);
                V::store(a.cavity + o, mv);
                min1 = V::vmin(V::abs(mv), min1);
                parity = static_cast<mask>(parity ^ V::nonpos(mv));
            }
            const std::size_t o = static_cast<std::size_t>(g) * W;
            const v alpha = V::negate_where(parity, V::vmin(min1, V::bcast(a.cap)));
            V::store(a.alpha + o, alpha);
            if (a.install) {
                // the warm install of column g: float adds; the integer
                // state folds with install_quantized's per-addition
                // saturation at the storage limit
                v belief = alpha;
                const int e0 = ia.csc_ptr[g];
                const int e1 = ia.csc_ptr[g + 1];
                for (int k = e0; k < e1; ++k) {
                    const v m = V::load(ia.messages + static_cast<std::size_t>(ia.csc_edge[k]) * W);
                    if constexpr (std::is_integral_v<T>) belief = V::adddelta(belief, m, V::zero(), ia.storage_cap);
                    else belief = V::add(belief, m);
                }
                V::store(ia.posterior + o, belief);
            }
        }
    }

    static void minsum_extrinsic(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        for (int g = 0; g < a.columns; ++g) {
            v min1 = big();
            v min2 = big();
            mask parity = 0;
            const int k0 = a.group_parent_ptr[g];
            const int k1 = a.group_parent_ptr[g + 1];
            for (int k = k0; k < k1; ++k) {
                const v mv = V::load(a.cavity + static_cast<std::size_t>(a.group_parent_ind[k]) * W);
                const v ab = V::abs(mv);
                min2 = V::vmin(V::vmax(ab, min1), min2);
                min1 = V::vmin(ab, min1);
                parity = static_cast<mask>(parity ^ V::nonpos(mv));
            }
            const v ev = V::load(a.evidence + static_cast<std::size_t>(g) * W);
            const v eabs = V::abs(ev);
            const mask esgn = V::nonpos(ev);
            for (int k = k0; k < k1; ++k) {
                const std::size_t j = static_cast<std::size_t>(a.group_parent_ind[k]);
                const v mv = V::load(a.cavity + j * W);
                const v ab = V::abs(mv);
                v mag = V::vmin(eabs, V::blend(V::eq(ab, min1), min1, min2));
                mag = V::vmin(mag, V::bcast(a.cap));
                const mask neg = static_cast<mask>(parity ^ V::nonpos(mv) ^ esgn);
                V::store(a.out + j * W, V::negate_where(neg, mag));
            }
        }
    }

    static v clip(v x, T cap) noexcept {
        return V::vmin(V::vmax(x, V::bcast(-cap)), V::bcast(cap));
    }

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
    // ---- the all-groups lanes of the width-1 tables ----------------------
    // Shared by every all-groups body: this object's float (or, for the
    // integer codes, int32) lanes over the chunks of shared/sector_group_lanes.hpp
    // (kChunk = its kGroupBucketLanes, which the owner checks against
    // Kernels::group_bucket_lanes; one AVX-512 vector, two AVX2 halves or
    // four NEON quarters per chunk), parents gathered and scattered by index,
    // padding lanes never stored.
    using GV = ::ldpc::bpsimd::VLanes<float>;
    using gv = typename GV::v;
    using gmask = typename GV::mask;
    static constexpr int kChunk = 16;
    static constexpr int kHalves = kChunk / GV::W;

#if defined(LDPC_SIMD_ISA_AVX512)
#include "sector_group_lanes_avx512.inc"
#elif defined(LDPC_SIMD_ISA_NEON)
#include "sector_group_lanes_neon.inc"
#else
#include "sector_group_lanes_avx2.inc"
#endif
    // the live lanes of half h of a chunk with `live` live groups
    static int half_live(int live, int h) noexcept {
        const int n = live - h * GV::W;
        return n < 0 ? 0 : n > GV::W ? GV::W : n;
    }
#endif

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
    // ---- the all-groups width-1 route of the group rules -----------------
    // The width-1 float table of a gather object, with GroupArgs::bucket_*
    // set: groups in the lanes, member by member. Each lane runs the
    // per-group body's operations on its group in member order (the cavity
    // clip, the min1 / min2 / parity folds, the exclude-self tie rule, the
    // cap and the sign rule), so every stored bit is the per-group body's; a
    // parent belongs to one group of the sector, so no two lanes store one
    // address. The fused warm install runs after the groups, column by
    // column, with the per-group body's additions. Without the layout the
    // per-group body runs.

    static void bucket_aggregate(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk) {
            minsum_aggregate(a);
            return;
        }
        const gv vcap = GV::bcast(a.cap), ncap = GV::bcast(-a.cap);
        for (int c = 0; c < a.bucket_chunks; ++c) {
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                gv min1 = GV::bcast(std::numeric_limits<T>::max());
                gmask parity = 0;
                for (int k = 0; k < d; ++k) {
                    const std::size_t o = static_cast<std::size_t>(base + k * kChunk + h * GV::W);
                    const int* idx = a.bucket_parent + o;
                    const gv mv = GV::vmin(GV::vmax(GV::add(GV::load(a.bucket_lambda + o), gather(a.other, idx)), ncap), vcap);
                    scatter(a.cavity, idx, mv, n);
                    min1 = GV::vmin(GV::abs(mv), min1);
                    parity = static_cast<gmask>(parity ^ GV::nonpos(mv));
                }
                scatter(a.alpha, a.bucket_group + c * kChunk + h * GV::W, GV::negate_where(parity, GV::vmin(min1, vcap)), n);
            }
        }
        if (a.install) {
            const InstallArgs<T> ia = *a.install;
            for (int g = 0; g < a.columns; ++g) {
                T belief = a.alpha[g];
                for (int e = ia.csc_ptr[g]; e < ia.csc_ptr[g + 1]; ++e) belief = belief + ia.messages[ia.csc_edge[e]];
                ia.posterior[g] = belief;
            }
        }
    }

    static void bucket_extrinsic(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk) {
            minsum_extrinsic(a);
            return;
        }
        const gv vcap = GV::bcast(a.cap);
        for (int c = 0; c < a.bucket_chunks; ++c) {
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                gv min1 = GV::bcast(std::numeric_limits<T>::max()), min2 = min1;
                gmask parity = 0;
                for (int k = 0; k < d; ++k) {
                    const gv mv = gather(a.cavity, a.bucket_parent + base + k * kChunk + h * GV::W);
                    const gv ab = GV::abs(mv);
                    min2 = GV::vmin(GV::vmax(ab, min1), min2);
                    min1 = GV::vmin(ab, min1);
                    parity = static_cast<gmask>(parity ^ GV::nonpos(mv));
                }
                const gv ev = gather(a.evidence, a.bucket_group + c * kChunk + h * GV::W);
                const gv eabs = GV::abs(ev);
                const gmask esgn = GV::nonpos(ev);
                for (int k = 0; k < d; ++k) {
                    const int* idx = a.bucket_parent + base + k * kChunk + h * GV::W;
                    const gv mv = gather(a.cavity, idx);
                    const gv ab = GV::abs(mv);
                    const gv mag = GV::vmin(GV::vmin(eabs, GV::blend(GV::eq(ab, min1), min1, min2)), vcap);
                    const gmask neg = static_cast<gmask>(parity ^ GV::nonpos(mv) ^ esgn);
                    scatter(a.out, idx, GV::negate_where(neg, mag), n);
                }
            }
        }
    }

    static void bucket_extrinsic_initial(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk) {
            minsum_extrinsic_initial(a);
            return;
        }
        const gv vcap = GV::bcast(a.cap);
        for (int c = 0; c < a.bucket_chunks; ++c) {
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            const int row = (base / kChunk);
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                const gv ev = gather(a.evidence, a.bucket_group + c * kChunk + h * GV::W);
                const gv eabs = GV::abs(ev);
                const gmask esgn = GV::nonpos(ev);
                for (int k = 0; k < d; ++k) {
                    const std::size_t o = static_cast<std::size_t>(base + k * kChunk + h * GV::W);
                    const gv mag = GV::vmin(GV::vmin(eabs, GV::load(a.bucket_excl_mag + o)), vcap);
                    const auto bits = static_cast<gmask>((a.bucket_excl_neg[row + k] >> (h * GV::W)) & GV::kAll);
                    scatter(a.out, a.bucket_parent + o, GV::negate_where(static_cast<gmask>(esgn ^ bits), mag), n);
                }
            }
        }
    }
#endif

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
    // ---- the all-groups width-1 route of the exact rule ------------------
    // The shared lanes over the exact rule's all-groups layout
    // (ExactInitialArgs / ExactLaneArgs::bucket_*), inside the per-group
    // bodies' flush scopes.
    // Every lane runs the per-group body's operations on its group with the
    // exact rule's strict signs and zero masks: the cycle-0 publication's
    // evidence phi and one outer phi per class of the chunk's class block
    // (ExactGroupLanes; a lane past its last class repeats it), gathered back
    // by each member's slot; the aggregate's member phis summed in member
    // order; the extrinsic's prefix rows and evidence-first suffix. So every
    // stored bit is the per-group body's. A degree-1 chunk copies, as the
    // singleton branch does. With an inactive lane, a group list or without
    // the layout the per-group body runs.
    static void bucket_exact_extrinsic_initial(const ExactInitialArgs<T>& args) noexcept {
        // a local copy, so the scatters below do not force a reload of every
        // field (the per-group bodies copy their arguments the same way)
        const ExactInitialArgs<T> a = args;
        if (!a.bucket_chunk || a.active_mask != 1U || a.group_list) {
            exact_extrinsic_initial(a);
            return;
        }
        std::optional<FlushSubnormalResults> flush;
        if (a.flush_subnormals) flush.emplace();
        const gv vcap = GV::bcast(a.cap), ncap = GV::bcast(-a.cap);
        for (int c = 0; c < a.bucket_chunks; ++c) {
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            const int classes = a.lane_class_chunk[2 * c], block = a.lane_class_chunk[2 * c + 1];
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                const int lane = h * GV::W;
                const gv ev = GV::vmin(GV::vmax(gather(a.evidence, a.bucket_group + c * kChunk + lane), ncap), vcap);
                if (d == 1) {
                    scatter(a.out, a.bucket_parent + base + lane, ev, n);
                    continue;
                }
                const gmask zero = GV::eq(ev, GV::zero());
                const gmask eneg = GV::lt(ev, GV::zero());
                const gv ephi = phi_uniform_lanes<GV>(GV::abs(ev));
                for (int k = 0; k < classes; ++k)
                    GV::store(a.lane_scratch + k * kChunk + lane, GV::vmin(phi_uniform_lanes<GV>(
                        GV::add(ephi, GV::load(a.lane_class_phi + block + k * kChunk + lane))), vcap));
                for (int k = 0; k < d; ++k) {
                    const std::size_t o = static_cast<std::size_t>(base + k * kChunk + lane);
                    const auto xneg = static_cast<gmask>((a.lane_class_negative[base / kChunk + k] >> lane) & GV::kAll);
                    gv mag = GV::negate_where(static_cast<gmask>(eneg ^ xneg), gather(a.lane_scratch, a.lane_class_slot + o));
                    mag = GV::blend(zero, mag, GV::zero());
                    scatter(a.out, a.bucket_parent + o, mag, n);
                }
            }
        }
    }

    static void bucket_exact_aggregate(const ExactLaneArgs<T>& args) noexcept {
        // a local copy, so the scatters below do not force a reload of every
        // field (the per-group bodies copy their arguments the same way)
        const ExactLaneArgs<T> a = args;
        if (!a.bucket_chunk || a.active_mask != 1U) {
            exact_aggregate(a);
            return;
        }
        FlushSubnormalResults flush;
        (void)flush;
        const gv vcap = GV::bcast(a.cap);
        for (int c = 0; c < a.bucket_chunks; ++c) {
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                const int lane = h * GV::W;
                const int* group = a.bucket_group + c * kChunk + lane;
                if (d == 1) {
                    const gv m = gather(a.cavity, a.bucket_parent + base + lane);
                    if (a.bucket_cavity_min) GV::store(a.bucket_cavity_min + c * kChunk + lane, m);
                    scatter(a.alpha, group, m, n);
                    continue;
                }
                gv sum = GV::zero(), least = vcap;
                gmask parity = 0, zeros = 0;
                for (int k = 0; k < d; ++k) {
                    const int* idx = a.bucket_parent + base + k * kChunk + lane;
                    const gv m = gather(a.cavity, idx);
                    const gmask zero = GV::eq(m, GV::zero());
                    const gv p = GV::blend(zero, phi_uniform_lanes<GV>(GV::abs(m)), GV::zero());
                    GV::store(a.cavity_phi + base + k * kChunk + lane, p);
                    sum = GV::add(sum, p);
                    least = GV::vmin(least, m);
                    parity = static_cast<gmask>(parity ^ GV::lt(m, GV::zero()));
                    zeros = static_cast<gmask>(zeros | zero);
                }
                if (a.bucket_cavity_min) GV::store(a.bucket_cavity_min + c * kChunk + lane, least);
                const gv alpha = GV::negate_where(parity, GV::vmin(phi_uniform_lanes<GV>(sum), vcap));
                scatter(a.alpha, group, GV::blend(zeros, alpha, GV::zero()), n);
            }
        }
    }

    static void bucket_exact_extrinsic(const ExactLaneArgs<T>& args) noexcept {
        // a local copy, so the scatters below do not force a reload of every
        // field (the per-group bodies copy their arguments the same way)
        const ExactLaneArgs<T> a = args;
        if (!a.bucket_chunk || a.active_mask != 1U) {
            exact_extrinsic(a);
            return;
        }
        FlushSubnormalResults flush;
        (void)flush;
        const gv vcap = GV::bcast(a.cap), ncap = GV::bcast(-a.cap);
        const int chunks = a.bucket_list ? a.bucket_list_count : a.bucket_chunks;
        for (int listed = 0; listed < chunks; ++listed) {
            const int c = a.bucket_list ? a.bucket_list[listed] : listed;
            const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
            for (int h = 0; h < kHalves; ++h) {
                const int n = half_live(live, h);
                if (n == 0) break;
                const int lane = h * GV::W;
                const gv ev = GV::vmin(GV::vmax(gather(a.evidence, a.bucket_group + c * kChunk + lane), ncap), vcap);
                if (d == 1) {
                    scatter(a.out, a.bucket_parent + base + lane, ev, n);
                    continue;
                }
                // forward: exclusive prefix rows, the parity and the zero masks
                gv run = GV::zero();
                gmask parity = GV::lt(ev, GV::zero()), one = 0, two = 0;
                for (int k = 0; k < d; ++k) {
                    const int* idx = a.bucket_parent + base + k * kChunk + lane;
                    const gv m = gather(a.cavity, idx);
                    const gmask zero = GV::eq(m, GV::zero());
                    GV::store(a.prefix + k * kChunk + lane, run);
                    run = GV::add(run, GV::load(a.cavity_phi + base + k * kChunk + lane));
                    parity = static_cast<gmask>(parity ^ GV::lt(m, GV::zero()));
                    two = static_cast<gmask>(two | (one & zero));
                    one = static_cast<gmask>(one | zero);
                }
                // backward: the suffix starts at the evidence phi
                const gmask silent = GV::eq(ev, GV::zero());
                gv suffix = phi_uniform_lanes<GV>(GV::abs(ev));
                for (int k = d; k-- > 0;) {
                    const int* idx = a.bucket_parent + base + k * kChunk + lane;
                    const gv m = gather(a.cavity, idx);
                    const gv rest = GV::add(GV::load(a.prefix + k * kChunk + lane), suffix);
                    suffix = GV::add(suffix, GV::load(a.cavity_phi + base + k * kChunk + lane));
                    const gmask blocked = static_cast<gmask>(
                        (silent | two | (one & static_cast<gmask>(~GV::eq(m, GV::zero())))) & GV::kAll);
                    gv msg = GV::negate_where(static_cast<gmask>(parity ^ GV::lt(m, GV::zero())),
                                              GV::vmin(phi_uniform_lanes<GV>(rest), vcap));
                    scatter(a.out, idx, GV::blend(blocked, msg, GV::zero()), n);
                }
            }
        }
    }
#endif

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
    // ---- the all-groups width-1 route of the code exact rule -------------
    // The width-1 integer table of a gather object with GroupArgs::bucket_*
    // set (CodeGroupLanes; the i8 interface, or the int16 one): the chunks
    // in this object's int32 lanes, each lane running the per-group code
    // body's integer operations on its group
    // (the cavity clip, Phi of each member, the int32 sums, the strict parity,
    // the zero masks, the evidence-first suffix and Inv through this object's
    // CodeTables), so every stored code is the body's (an int32 sum is
    // exact, so its order is free). The code inputs read by parent or group
    // (`other`, `evidence`) are widened once per call into bucket_stage and
    // gathered there; the aggregate keeps the cavities and their Phi in
    // member order (bucket_cavity, bucket_cavity_phi), which the extrinsic
    // loads, and takes a chunk's constant rows (the members `other` holds no
    // message for) from the layout's prepared Phi instead of the gather and
    // the table; codes go out a byte per live lane. A degree-1 chunk copies,
    // as the singleton branch does. Where the other sector's publication is
    // in class form (below) the aggregate reads each member's message from
    // that row through the layout's pull index and widens nothing. Without
    // the layout the per-group body runs.
    using IV = ::ldpc::bpsimd::VLanes<std::int32_t>;
    using iv = typename IV::v;
    using imask = typename IV::mask;
    using Codes = CodeTables<IV>;
    using Bytes = NarrowIo<T, IV, GV>;

    // One class row as a whole body, where the instruction set has one.
    using ClassBodies = NarrowCodeBodies<T, IV>;
    static constexpr bool kClassMessages = requires { &ClassBodies::class_messages; };

    static const std::int32_t* widen(const T* x, int n, std::int32_t* row) noexcept {
        int i = 0;
        for (; i + IV::W <= n; i += IV::W) IV::store(row + i, Bytes::load(x + i));
        for (; i < n; ++i) row[i] = x[i];
        return row;
    }
    static void scatter_codes(T* base, const int* idx, iv x, int live) noexcept {
        alignas(64) std::int32_t t[IV::W];
        IV::store(t, x);
        for (int l = 0; l < live; ++l) base[idx[l]] = static_cast<T>(t[l]);
    }
    static imask row_lanes(const std::uint16_t* rows, int row, int lane) noexcept {
        return static_cast<imask>((rows[row] >> lane) & IV::kAll);
    }
    // Whether every one of a half's `n` live lanes is set in `m` (padding lanes are ignored).
    static bool all_live(imask m, int n) noexcept {
        const auto live = n >= IV::W ? static_cast<unsigned>(IV::kAll) : (1U << n) - 1U;
        return (static_cast<unsigned>(m) & live) == live;
    }

    // The slices of an all-groups route (group_slice's rule), counted in chunks, or in the listed chunks.
    static int chunk_slice(const GroupArgs<T>& a, int first, int chunks) noexcept {
        if (!a.stop) return chunks;
        int members = 0, end = first;
        while (end < chunks && members <= a.stop_members) {
            const int c = a.bucket_list ? a.bucket_list[end] : end;
            members += a.bucket_chunk[3 * c] * a.bucket_chunk[3 * c + 1];
            ++end;
        }
        return end;
    }

    static void bucket_code_extrinsic_initial(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk || a.group_list) {
            code_extrinsic_initial(a);
            return;
        }
        const auto& t = *a.table;
        const bool packed = t.packed;
        const std::int32_t* evidence = widen(a.evidence, a.columns, a.bucket_stage);
        for (int c = 0; c < a.bucket_chunks;) {
            const int end = chunk_slice(a, c, a.bucket_chunks);
            for (; c < end; ++c) {
                const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
                for (int h = 0; h < kHalves; ++h) {
                    const int n = half_live(live, h);
                    if (n == 0) break;
                    const int lane = h * IV::W;
                    const iv ev = igather(evidence, a.bucket_group + c * kChunk + lane);
                    if (d == 1) {
                        scatter_codes(a.out, a.bucket_parent + base + lane, ev, n);
                        continue;
                    }
                    const imask silent = IV::eq(ev, IV::zero());
                    if (all_live(silent, n)) {  // zero evidence on every live lane: every outgoing code is zero
                        for (int k = 0; k < d; ++k) scatter_codes(a.out, a.bucket_parent + base + k * kChunk + lane, IV::zero(), n);
                        continue;
                    }
                    const imask eneg = IV::lt(ev, IV::zero());
                    const iv ephi = Codes::phi(IV::abs(ev), t);
                    iv previous = IV::bcast(-1), inverse = IV::zero();
                    for (int k = 0; k < d; ++k) {
                        const std::size_t o = static_cast<std::size_t>(base + k * kChunk + lane);
                        const int row = base / kChunk + k;
                        const imask flag0 = row_lanes(a.bucket_excl_neg, row, lane);
                        const imask flag1 = row_lanes(a.bucket_excl_zero, row, lane);
                        const iv exclusion = IV::load(a.bucket_excl_phi + o);
                        // Only live lanes publish: equality there reuses their identical table inputs.
                        if (!all_live(IV::eq(exclusion, previous), n)) {
                            inverse = Codes::inv(IV::add(ephi, exclusion), t, packed);
                            previous = exclusion;
                        }
                        const iv mag = IV::negate_where(static_cast<imask>(eneg ^ flag0), inverse);
                        scatter_codes(a.out, a.bucket_parent + o, IV::blend(static_cast<imask>(silent | flag1), mag, IV::zero()), n);
                    }
                }
            }
            // A settled path leaves the pass between two slices (GroupArgs::stop).
            if (c < a.bucket_chunks && a.stop(a.stop_context)) return;
        }
    }

    static void bucket_code_aggregate(const GroupArgs<T>& args) noexcept {
        using CodePred = PredicateOps<QuantizedPredicates<IV>>;
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk) {
            code_aggregate(a);
            return;
        }
        const auto& t = *a.table;
        const bool packed = t.packed;
        const iv vcap = IV::bcast(a.cap), ncap = IV::bcast(-a.cap);
        const auto pass = [&](const auto& message) {
            for (int c = 0; c < a.bucket_chunks;) {
                const int end = chunk_slice(a, c, a.bucket_chunks);
                for (; c < end; ++c) {
                    const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
                    // The chunk's constant rows: the other sector holds no message for them, so the cavity is
                    // lambda_q (within the cap) and its Phi is prepared; neither the gather nor the table read runs.
                    const int constant = a.bucket_constant ? a.bucket_constant[c + 1] - a.bucket_constant[c] : 0;
                    const std::int32_t* const constant_phi =
                        constant ? a.bucket_constant_phi + static_cast<std::size_t>(a.bucket_constant[c]) * kChunk : nullptr;
                    for (int h = 0; h < kHalves; ++h) {
                        const int n = half_live(live, h);
                        if (n == 0) break;
                        const int lane = h * IV::W;
                        const auto cavity = [&](std::size_t o) {
                            return IV::vmin(IV::vmax(IV::add(Bytes::load(a.bucket_lambda + o), message(o)), ncap), vcap);
                        };
                        if (d == 1) {  // a singleton's alpha is its clipped cavity; no extrinsic reads its Phi
                            const std::size_t o = static_cast<std::size_t>(base + lane);
                            const iv m = constant ? Bytes::load(a.bucket_lambda + o) : cavity(o);
                            if (a.bucket_cavity_min) IV::store(a.bucket_cavity_min + c * kChunk + lane, m);
                            scatter_codes(a.alpha, a.bucket_group + c * kChunk + lane, m, n);
                            continue;
                        }
                        iv sum = IV::zero(), m = IV::zero(), least = vcap;
                        typename CodePred::p parity{}, zeros{};
                        for (int k = 0; k < d; ++k) {
                            const std::size_t o = static_cast<std::size_t>(base + k * kChunk + lane);
                            iv p;
                            if (k < constant) {
                                m = Bytes::load(a.bucket_lambda + o);
                                p = IV::load(constant_phi + k * kChunk + lane);
                            } else {
                                m = cavity(o);
                                p = Codes::phi(IV::abs(m), t);
                            }
                            IV::store(a.bucket_cavity + o, m);
                            IV::store(a.bucket_cavity_phi + o, p);
                            sum = IV::add(sum, p);
                            least = IV::vmin(least, m);
                            parity = CodePred::parity(parity, IV::lt_p(m, IV::zero()));
                            zeros = CodePred::either(zeros, CodePred::equal(m, IV::zero()));
                        }
                        if (a.bucket_cavity_min) IV::store(a.bucket_cavity_min + c * kChunk + lane, least);
                        const iv value = CodePred::negate(parity, Codes::inv(sum, t, packed));
                        const iv alpha = CodePred::blend(zeros, value, IV::zero());
                        scatter_codes(a.alpha, a.bucket_group + c * kChunk + lane, alpha, n);
                    }
                }
                // A settled path leaves the pass between two slices (GroupArgs::stop).
                if (c < a.bucket_chunks && a.stop(a.stop_context)) return;
            }
        };
        if (a.bucket_pull) {
            // the other sector's publication in class form: each member's message through its class slot
            pass([&](std::size_t o) { return igather(a.pull_row, a.bucket_pull + o); });
        } else {
            const std::int32_t* other = widen(a.other, a.parents, a.bucket_stage);
            pass([&](std::size_t o) { return igather(other, a.bucket_parent + o); });
        }
    }

    static void bucket_code_extrinsic(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        if (!a.bucket_chunk) {
            code_extrinsic(a);
            return;
        }
        const auto& t = *a.table;
        const bool packed = t.packed;
        const std::int32_t* evidence = widen(a.evidence, a.columns, a.bucket_stage);
        const int chunks = a.bucket_list ? a.bucket_list_count : a.bucket_chunks;
        const auto publish = [&](std::size_t o, iv message, int n) {
            scatter_codes(a.out, a.bucket_parent + o, message, n);
        };
        for (int listed = 0; listed < chunks;) {
            const int end = chunk_slice(a, listed, chunks);
            for (; listed < end; ++listed) {
                const int c = a.bucket_list ? a.bucket_list[listed] : listed;
                const int d = a.bucket_chunk[3 * c], live = a.bucket_chunk[3 * c + 1], base = a.bucket_chunk[3 * c + 2];
                for (int h = 0; h < kHalves; ++h) {
                    const int n = half_live(live, h);
                    if (n == 0) break;
                    const int lane = h * IV::W;
                    const iv ev = igather(evidence, a.bucket_group + c * kChunk + lane);
                    if (d == 1) {
                        publish(static_cast<std::size_t>(base + lane), ev, n);
                        continue;
                    }
                    if (all_live(IV::eq(ev, IV::zero()), n)) {  // zero evidence on every live lane blocks every code
                        for (int k = 0; k < d; ++k) publish(static_cast<std::size_t>(base + k * kChunk + lane), IV::zero(), n);
                        continue;
                    }
                    // the members' Phi total, the parity (evidence included) and the zero-count masks
                    iv total = IV::zero();
                    imask parity = IV::lt(ev, IV::zero()), one = 0, two = 0;
                    for (int k = 0; k < d; ++k) {
                        const std::size_t o = static_cast<std::size_t>(base + k * kChunk + lane);
                        const iv m = IV::load(a.bucket_cavity + o);
                        const imask zero = IV::eq(m, IV::zero());
                        total = IV::add(total, IV::load(a.bucket_cavity_phi + o));
                        parity = static_cast<imask>(parity ^ IV::lt(m, IV::zero()));
                        two = static_cast<imask>(two | (one & zero));
                        one = static_cast<imask>(one | zero);
                    }
                    // each member's exclusion: the total less its own Phi, plus the evidence's Phi (an exact int32 sum,
                    // so its order is free)
                    const imask silent = IV::eq(ev, IV::zero());
                    const iv others = IV::add(total, Codes::phi(IV::abs(ev), t));
                    for (int k = d; k-- > 0;) {
                        const std::size_t o = static_cast<std::size_t>(base + k * kChunk + lane);
                        const iv m = IV::load(a.bucket_cavity + o);
                        const iv rest = IV::sub(others, IV::load(a.bucket_cavity_phi + o), 0x7FFFFFFF);
                        const imask blocked = static_cast<imask>(
                            (silent | two | (one & static_cast<imask>(~IV::eq(m, IV::zero())))) & IV::kAll);
                        const iv msg = IV::negate_where(static_cast<imask>(parity ^ IV::lt(m, IV::zero())), Codes::inv(rest, t, packed));
                        publish(o, IV::blend(blocked, msg, IV::zero()), n);
                    }
                }
            }
            // A settled path leaves the pass between two slices (GroupArgs::stop).
            if (listed < chunks && a.stop(a.stop_context)) return;
        }
    }

    // ---- the class form of the code exact rule's cycle-0 publication -----
    // (GroupArgs::class_*, sector_code_lanes.hpp's CodeClassLanes.) One message per class slot, groups in
    // the lanes: a chunk's evidence and its Phi are read once, and each of its class rows runs the operations of
    // bucket_code_extrinsic_initial on that evidence and the row's exclusions and flags, so a slot holds the code
    // that body stores for every member of the class; a singleton's slot holds its evidence.
    static void bucket_code_class_initial(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        const auto& t = *a.table;
        const bool packed = t.packed;
        const std::int32_t* evidence = widen(a.evidence, a.columns, a.bucket_stage);
        int members = 0;
        for (int c = 0; c < a.class_chunks; ++c) {
            const int rows = a.class_chunk[2 * c], first = a.class_chunk[2 * c + 1];
            // the chunk's evidence, once: its sign, its Phi, and whether every lane of a vector is silent
            iv ephi[kHalves];
            imask silent[kHalves], eneg[kHalves];
            bool quiet[kHalves];
            for (int h = 0; h < kHalves; ++h) {
                const iv ev = igather(evidence, a.class_group + c * kChunk + h * IV::W);
                silent[h] = IV::eq(ev, IV::zero());
                eneg[h] = IV::lt(ev, IV::zero());
                quiet[h] = all_live(silent[h], IV::W);  // zero evidence on every lane: every class message is zero
                ephi[h] = quiet[h] ? IV::zero() : Codes::phi(IV::abs(ev), t);
            }
            unsigned negative = 0, zero = 0;  // the same flags as one bit a lane
            for (int h = 0; kClassMessages && h < kHalves; ++h) {
                negative |= static_cast<unsigned>(eneg[h]) << (h * IV::W);
                zero |= static_cast<unsigned>(silent[h]) << (h * IV::W);
            }
            for (int k = 0; k < rows; ++k) {
                const int row = first / kChunk + k;
                if constexpr (kClassMessages)
                    ClassBodies::class_messages(ephi, a.class_excl_phi + row * kChunk, negative ^ a.class_parity[row],
                                                zero | a.class_zero[row], t, a.class_row + row * kChunk);
                else for (int h = 0; h < kHalves; ++h) {
                    const int lane = h * IV::W, slot = row * kChunk + lane;
                    if (quiet[h]) {
                        IV::store(a.class_row + slot, IV::zero());
                        continue;
                    }
                    const imask flag0 = row_lanes(a.class_parity, row, lane);
                    const imask flag1 = row_lanes(a.class_zero, row, lane);
                    const iv inverse = Codes::inv(IV::add(ephi[h], IV::load(a.class_excl_phi + slot)), t, packed);
                    const iv mag = IV::negate_where(static_cast<imask>(eneg[h] ^ flag0), inverse);
                    IV::store(a.class_row + slot, IV::blend(static_cast<imask>(silent[h] | flag1), mag, IV::zero()));
                }
                // A settled path leaves the pass between two slices (GroupArgs::stop).
                members += a.class_members[row];
                if (a.stop && members > a.stop_members && (k + 1 < rows || c + 1 < a.class_chunks)) {
                    if (a.stop(a.stop_context)) {
                        if (a.class_cut) *a.class_cut = true;  // the row is unfinished: its caller does not mark it
                        return;
                    }
                    members = 0;
                }
            }
        }
        for (int i = a.class_inverses; i < a.class_slots; i += IV::W)
            IV::store(a.class_row + i, igather(evidence, a.class_single + (i - a.class_inverses)));
        a.class_row[a.class_slots] = 0;
    }

    // The class row in parent order: each member's class message at its parent.
    static void bucket_code_class_expand(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        for (int i = 0; i < a.class_member_count; i += IV::W) {
            const int n = a.class_member_count - i < IV::W ? a.class_member_count - i : IV::W;
            scatter_codes(a.out, a.class_parent + i, igather(a.class_row, a.class_slot + i), n);
        }
    }
#endif

    static void parent_cavity(const ParentArgs<T>& args) noexcept {
        const ParentArgs<T> a = args;
        const int count = a.index ? a.index_count : a.parents;
        for (int i = 0; i < count; ++i) {
            const int j = a.index ? a.index[i] : i;
            const std::size_t o = static_cast<std::size_t>(j) * W;
            const v x = V::add(V::bcast(a.lambda[j]), V::load(a.other + o));
            V::store(a.out + o, clip(x, a.cap));
        }
    }

    static void belief_hard(const ParentArgs<T>& args) noexcept {
        const ParentArgs<T> a = args;
        if constexpr (requires { V::Io::belief_negative(a.lambda, a.n_x, a.n_z, a.parents, a.mask); }) {
            V::Io::belief_negative(a.lambda, a.n_x, a.n_z, a.parents, a.mask);
            return;
        }
        for (int j = 0; j < a.parents; ++j) {
            const std::size_t o = static_cast<std::size_t>(j) * W;
            const v b = V::add(V::add(V::bcast(a.lambda[j]), V::load(a.n_x + o)),
                               V::load(a.n_z + o));
            // The parent tie prefers 0 (strictly negative beliefs set a bit): an
            // exactly-zero belief is the cheaper branch under J(f). One lane
            // bitmask per parent is what every consumer reads.
            a.mask[j] = static_cast<std::uint16_t>(bits(V::lt(b, V::zero())));
        }
    }

    // Cycle 0 of the min-sum rule: every cavity is the physical prior, so the
    // exclusion of the other members is a prepared per-parent table and the
    // message is one min and one sign per parent.
    static void minsum_extrinsic_initial(const GroupArgs<T>& args) noexcept {
        const GroupArgs<T> a = args;
        for (int g = 0; g < a.columns; ++g) {
            const v ev = V::load(a.evidence + static_cast<std::size_t>(g) * W);
            const v eabs = V::abs(ev);
            const mask esgn = V::nonpos(ev);
            const int k0 = a.group_parent_ptr[g];
            const int k1 = a.group_parent_ptr[g + 1];
            for (int k = k0; k < k1; ++k) {
                const std::size_t j = static_cast<std::size_t>(a.group_parent_ind[k]);
                const v mag = V::vmin(V::vmin(eabs, V::bcast(a.excl_mag[j])), V::bcast(a.cap));
                const mask neg = static_cast<mask>(esgn ^ (a.excl_neg[j] ? V::kAll : 0));
                V::store(a.out + j * W, V::negate_where(neg, mag));
            }
        }
    }

    static Kernels<T> table(const char* name, runtime::CpuSimdBackend isa) noexcept {
        Kernels<T> k;
        k.width = W;
        k.name = name;
        k.isa = isa;
        k.local_visit_h_minsum = &local_visit<false>;
        k.local_visit_v_minsum = &local_visit<true>;
        k.local_visit_f_minsum = &local_visit_flooding;
        if constexpr (!std::is_integral_v<T>) {
        k.install_prior = &install_prior;
        k.export_evidence = &export_evidence;
        k.minsum_aggregate = &minsum_aggregate;
        k.minsum_extrinsic = &minsum_extrinsic;
        k.minsum_extrinsic_initial = &minsum_extrinsic_initial;
        k.exact_extrinsic_initial = &exact_extrinsic_initial;
        if constexpr (std::is_same_v<T, float>) {
            k.exact_aggregate = &exact_aggregate;
            k.exact_extrinsic = &exact_extrinsic;
#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
            if constexpr (W == 1) {
                k.minsum_aggregate = &bucket_aggregate;
                k.minsum_extrinsic = &bucket_extrinsic;
                k.minsum_extrinsic_initial = &bucket_extrinsic_initial;
                k.exact_extrinsic_initial = &bucket_exact_extrinsic_initial;
                k.exact_aggregate = &bucket_exact_aggregate;
                k.exact_extrinsic = &bucket_exact_extrinsic;
                k.group_bucket_lanes = kChunk;
            }
#endif
        }
        k.parent_cavity = &parent_cavity;
        k.belief_hard = &belief_hard;
        k.nonzero_masks = &nonzero_masks;
        k.set_bytes = &set_bytes;
        } else {
        k.install_quantized_f32 = &install_quantized<float>;
        k.install_quantized_f64 = &install_quantized<double>;
        k.export_dequantized_f32 = &export_dequantized<float>;
        k.export_dequantized_f64 = &export_dequantized<double>;
        k.export_codes = &export_codes;
        k.code_aggregate = &code_aggregate;
        k.code_extrinsic = &code_extrinsic;
        k.code_extrinsic_initial = &code_extrinsic_initial;
        if constexpr (W > 1) k.code_threshold_initial = &code_threshold_initial;
#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)
        if constexpr (W == 1) {
            k.code_aggregate = &bucket_code_aggregate;
            k.code_extrinsic = &bucket_code_extrinsic;
            k.code_extrinsic_initial = &bucket_code_extrinsic_initial;
            k.group_bucket_lanes = kChunk;
            k.code_class_initial = &bucket_code_class_initial;
            k.code_class_expand = &bucket_code_class_expand;
        }
#endif
        k.minsum_aggregate = &minsum_aggregate;
        k.minsum_extrinsic = &minsum_extrinsic;
        k.minsum_extrinsic_initial = &minsum_extrinsic_initial;
        k.belief_hard = &belief_hard;
        if constexpr (W == 1) {
            k.local_satisfied_i16 = &local_satisfied<std::int16_t>;
            k.local_satisfied_i32 = &local_satisfied<std::int32_t>;
        }
        }
        k.hard_check = &hard_check;
        k.export_hard = &export_hard;
        return k;
    }
};

}  // namespace
}  // namespace sector_simd
}  // namespace ldpc
