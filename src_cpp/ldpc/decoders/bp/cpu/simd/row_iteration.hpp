// row_iteration.hpp
//
// One round of min-sum in the order of the check rows, one shot a lane: serial-horizontal and the fused flooding round,
// for run_row_stream in bp_simd_kernels.inc. It names no instruction set (simd_lanes.hpp gives the vector type), and
// each vector unit includes it once.
//
// A row takes two passes over its edges. The first forms each incoming message, which is the posterior without the
// message that the row sent last, and folds the two least magnitudes and the parity. The second sends the new messages.
// Serial-horizontal puts each at once in place of the old one in the posterior. Flooding reads the posteriors of the
// last round (`before`) and adds its messages to sums that start from the priors.
//
// What the row sent last is kept in one of two forms, which send the same bits (row_stream_keeps_messages):
//
// - kMessages: the messages, one vector an edge. It takes the fewest operations.
// - A record: two magnitudes a row and two bits an edge, which of the two it was and its sign. It takes an eighth of
//   the memory or less.
//
// With FRESH, the lanes in `seeded` start a shot: their old messages count as +0, whatever the last shot left there.
//
// Integer lanes must saturate as the scalar code does, which clamps one wide sum. An incoming message saturates only at
// the range of the type. A magnitude above the ceiling moves neither minimum, as both start at the ceiling, and where
// every edge reaches it, the two magnitudes that the row sends are equal. Magnitudes are unsigned, as that of the least
// value is.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_ROW_ITERATION_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_ROW_ITERATION_HPP

#if defined(LDPC_SIMD_ISA_AVX512) || defined(LDPC_SIMD_ISA_AVX2) || defined(LDPC_SIMD_ISA_NEON)

#include "min_sum_row_pair.hpp"
#include "simd_lanes.hpp"

#include <cstdint>
#include <type_traits>

namespace ldpc {
namespace bpsimd {
// Internal linkage: each unit is compiled for its own instruction set.
namespace {

// The operations of min_sum_row_pair.hpp over the float lanes of this unit.
template <typename T>
struct DirectRowLanes {
    using V = VLanes<T>;
    using v = typename V::v;
    using mask = typename V::pred;
    static v zero() { return V::zero(); }
    static v sub(v a, v b) { return V::incoming(a, b); }
    static v mul(v a, v b) { return V::mul(a, b); }
    static mask lt(v a, v b) { return V::lt_p(a, b); }
    static v select(mask m, v on_true, v on_false) { return V::blend_p(m, on_false, on_true); }
};

template <typename T>
inline bp::lanes::MinSumRowTransform<DirectRowLanes<T>> direct_row_transform(const EngineArgs<T>& a) {
    using V = VLanes<T>;
    return {V::bcast(a.offset_q),
            V::bcast(static_cast<T>(a.norm_f)),
            V::bcast(static_cast<T>(-a.min_sum_clamp)),
            V::bcast(a.min_sum_clamp),
            engine_has_offset_or_normalization(a),
            true,
            a.min_sum_clamp > T(0)};
}

// The state of a stream, [index * W + lane].
template <typename T>
struct RowState {
    using V = VLanes<T>;
    const T* before = nullptr;                    // flooding: the posteriors of the last round
    T* sums = nullptr;                            // the posteriors; flooding: the priors, to which the round adds
    T* messages = nullptr;                        // messages: [edges]
    T* on_least = nullptr;                        // record: [rows], the magnitude sent to an edge of the least one
    T* otherwise = nullptr;                       // record: [rows], the magnitude sent to every other edge
    typename V::bitpair* bits = nullptr;          // record: [edges]
    T* kept = nullptr;                            // record: [longest row], what the first pass hands to the second
    const typename V::mask* syndrome = nullptr;   // [rows], one bit a lane
};

template <typename T, bool kFlooding, bool kMessages, bool TRANSFORM, bool FULL, bool STICKY, bool FRESH>
void row_iteration(const EngineArgs<T>& a, const RowState<T>& s, typename VLanes<T>::mask seeded) {
    using V = VLanes<T>;
    using v = typename V::v;
    using mask = typename V::mask;
    using pred = typename V::pred;
    constexpr size_t W = V::W;
    constexpr bool kInt = LaneTraits<T>::is_int;
    static_assert(kInt || (!FULL && !STICKY), "saturation is an integer matter");
    // Where a predicate is a mask register, the record of flooding keeps the sign of an incoming message in the edge's
    // own bits between the passes, and its magnitude beside it.
    constexpr bool kKeepsSigns = kFlooding && !kMessages && sizeof(pred) == sizeof(mask);

    const int* const ptr = a.csr_ptr;
    const int* const ind = a.csr_ind;
    const int* const order = kFlooding ? nullptr : a.row_order;
    const int rows = a.check_count;
    const T* const __restrict before = s.before;
    T* const __restrict sums = s.sums;
    T* const __restrict messages = s.messages;
    T* const __restrict on_least = s.on_least;
    T* const __restrict otherwise = s.otherwise;
    typename V::bitpair* const __restrict bits = s.bits;
    T* const __restrict scratch = s.kept;
    const mask* const __restrict syndrome = s.syndrome;

    const T ceiling = kFlooding || a.posterior_mag_max == T(0) ? a.mag_max : a.posterior_mag_max;
    [[maybe_unused]] const v high = V::bcast(ceiling);
    [[maybe_unused]] const v low = V::bcast(static_cast<T>(-ceiling));
    const v start_magnitude = V::bcast(LaneTraits<T>::min_init(a.mag_max));
    const v lone = V::bcast(engine_degree_one_magnitude<TRANSFORM>(a));
    [[maybe_unused]] const v bound = V::bcast(LaneTraits<T>::message_bound(rows));
    [[maybe_unused]] const v offset = V::bcast(a.offset_q);
    [[maybe_unused]] const v band = V::bcast(bp::llr_zero_tolerance<T>());
    [[maybe_unused]] const pred seeded_p = V::bits_to_pred(seeded);
    [[maybe_unused]] const std::int32_t norm_q15 = a.norm_q15;
    [[maybe_unused]] bp::lanes::MinSumRowTransform<DirectRowLanes<T>> transform{};
    if constexpr (TRANSFORM && !kInt) {
        transform = direct_row_transform<T>(a);
    }

    // The magnitude of an incoming message, `in` = now - old, and whether it counts as negative: where it is not
    // positive, with a tolerance in flooding on floating lanes. The horizontal order reads both from the two terms on
    // those lanes.
    const auto magnitude_of = [&](v now, v old, v in) {
        if constexpr (kInt || kFlooding) {
            return V::abs(in);
        } else {
            return V::distance(now, old);
        }
    };
    const auto negative = [&](v now, v old, v in) {
        if constexpr (kInt) {
            return V::nonpos_p(in);
        } else if constexpr (kFlooding) {
            return V::le_p(in, band);
        } else {
            return V::le_p(now, old);
        }
    };
    const auto capped = [&](v x) {
        if constexpr (!kInt) {
            return x;
        } else if constexpr (FULL) {
            return V::vmax(x, low);
        } else {
            return V::vmax(V::vmin(x, high), low);
        }
    };
    // The posterior `now` with `sent` in place of `old`; `in` is now - old.
    const auto replaced = [&](v now, v old, [[maybe_unused]] v in, v sent) {
        if constexpr (!kInt) {
            return V::sum(now, V::incoming(sent, old));
        } else {
            // What the saturation of `in` cut off joins the message, so that one sum saturates.
            const v cut = V::wrapping_sub(V::wrapping_sub(now, old), in);
            const v next = capped(V::sum(in, V::sum(sent, cut)));
            if constexpr (STICKY) {
                return V::blend_p(V::gt_p(high, V::abs(now)), now, next);
            } else {
                return next;
            }
        }
    };
    const auto column = [](auto* base, int index) { return base + static_cast<size_t>(index) * W; };

    for (int step = 0; step < rows; ++step) {
        const int r = order != nullptr ? order[step] : step;
        const int first = ptr[r];
        const int end = ptr[r + 1];
        v old_on_least = V::zero();
        v old_otherwise = V::zero();
        if constexpr (!kMessages) {
            old_on_least = V::load(column(on_least, r));
            old_otherwise = V::load(column(otherwise, r));
            // A message of -0 in place of +0 changes neither the magnitude nor the sign that flooding reads.
            if constexpr (kFlooding && FRESH) {
                old_on_least = V::zero_where_p(seeded_p, old_on_least);
                old_otherwise = V::zero_where_p(seeded_p, old_otherwise);
            }
        }
        const auto last_sent = [&](int k) {
            v old;
            if constexpr (kMessages) {
                old = V::load(column(messages, k));
            } else {
                old = V::reconstruct_pair(bits + k, old_on_least, old_otherwise);
            }
            return FRESH && (kMessages || !kFlooding) ? V::zero_where_p(seeded_p, old) : old;
        };
        if (end - first == 1) {
            const v sent = V::negate_where(syndrome[r], lone);
            T* const sum = column(sums, ind[first]);
            const v now = V::load(sum);
            if constexpr (kFlooding) {
                V::store(sum, capped(V::sum(now, sent)));
            } else {
                const v old = last_sent(first);
                V::store(sum, replaced(now, old, V::incoming(now, old), sent));
            }
            if constexpr (kMessages) {
                V::store(column(messages, first), sent);
            } else {
                V::store(column(on_least, r), lone);
                V::store(column(otherwise, r), lone);
                V::store_pair(bits + first, mask(0), syndrome[r]);
            }
            continue;
        }

        // What the first pass hands to the second: the incoming messages of flooding, or the last messages sent, which
        // stand in their own place where the state is messages.
        T* const kept = kMessages ? column(messages, first) : scratch;
        v least = start_magnitude;
        v second = start_magnitude;
        pred parity = V::bits_to_pred(syndrome[r]);
        for (int k = first; k < end; ++k) {
            const v old = last_sent(k);
            const v now = V::load(column(kFlooding ? before : sums, ind[k]));
            const v in = V::incoming(now, old);
            const v magnitude = magnitude_of(now, old, in);
            const pred below = negative(now, old, in);
            if constexpr (kKeepsSigns) {
                V::store(column(kept, k - first), magnitude);
                bits[k].sgn = below;
            } else if constexpr (kFlooding) {
                V::store(column(kept, k - first), in);
            } else if constexpr (!kMessages || FRESH) {
                V::store(column(kept, k - first), old);
            }
            parity = V::pred_xor(parity, below);
            second = V::least_magnitude(second, V::greatest_magnitude(magnitude, least));
            least = V::least_magnitude(least, magnitude);
        }

        // The magnitudes that the row sends. A floating row clips its minima at the message bound first.
        v send_on_least = second;
        v send_otherwise = least;
        if constexpr (!kInt) {
            send_on_least = V::vmin(bound, second);
            send_otherwise = V::vmin(bound, least);
        }
        if constexpr (TRANSFORM && kInt) {
            const auto scaled = [&](v m) {
                return V::scale(V::vmax(V::wrapping_sub(m, offset), V::zero()), norm_q15, 1.0);
            };
            send_on_least = scaled(send_on_least);
            send_otherwise = scaled(send_otherwise);
        } else if constexpr (TRANSFORM) {
            const auto pair = bp::lanes::min_sum_row_pair<DirectRowLanes<T>>(send_otherwise, send_on_least, end - first,
                                                                             lone, transform);
            send_on_least = pair.on_min1;
            send_otherwise = pair.otherwise;
        }

        for (int k = first; k < end; ++k) {
            T* const sum = column(sums, ind[k]);
            const v now = V::load(sum);
            const v held = V::load(column(kept, k - first));
            const v in = kFlooding ? held : V::incoming(now, held);
            const pred at_least = V::eq_p(kKeepsSigns ? held : magnitude_of(now, held, in), least);
            pred below;
            if constexpr (kKeepsSigns) {
                below = bits[k].sgn;
            } else {
                below = negative(now, held, in);
            }
            const pred flip = V::pred_xor(parity, below);
            const v sent = V::with_sign_p(flip, V::pick_p(at_least, send_otherwise, send_on_least));
            if constexpr (kMessages) {
                V::store(column(messages, k), sent);
            } else {
                V::store_pair_p(bits + k, at_least, flip);
            }
            if constexpr (kFlooding) {
                V::store(sum, capped(V::sum(now, sent)));
            } else {
                V::store(sum, replaced(now, held, in, sent));
            }
        }
        if constexpr (!kMessages) {
            V::store(column(on_least, r), send_on_least);
            V::store(column(otherwise, r), send_otherwise);
        }
    }
}

}  // namespace
}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_SIMD_ISA_*
#endif  // LDPC_DECODERS_BP_CPU_SIMD_ROW_ITERATION_HPP
