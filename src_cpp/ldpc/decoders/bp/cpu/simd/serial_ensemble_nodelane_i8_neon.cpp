// serial_ensemble_nodelane_i8_neon.cpp
//
// The int8 node lane (node_lane_backend.hpp) with NEON:
// serial_ensemble_nodelane_i8_avx512.cpp with four check rows of a wave in the
// lanes, each held as int32. The steps and clamps come in the same order.
//
// - The result must equal that of the member's own iteration on this
//   architecture, layered_single_i8_neon.hpp, which in turn equals
//   layered_iteration_dense<int8_t>.
// - NEON has neither gather nor scatter: posteriors are loaded and stored lane
//   by lane under the slot's active mask. The int8 round trip of the transform
//   is a pair of shifts.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON)

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ldpc::ensemble_simd::detail {
namespace {

constexpr size_t kWidth = kHorizontalVectorWidthNeon;
static_assert(kWidth == 4, "four int32-staged lanes per register");

using v = int32x4_t;
using m = uint32x4_t;

inline m expand(std::uint32_t bits) {
    const uint32x4_t weights = {1U, 2U, 4U, 8U};
    return vceqq_u32(vandq_u32(vdupq_n_u32(bits), weights), weights);
}

inline v blend(m mask, v a, v b) { return vbslq_s32(mask, b, a); }

inline v gather(v fallback, std::uint32_t live, const int* columns,
                const std::int32_t* base) {
    v g = fallback;
    if (live & 1U) g = vld1q_lane_s32(base + columns[0], g, 0);
    if (live & 2U) g = vld1q_lane_s32(base + columns[1], g, 1);
    if (live & 4U) g = vld1q_lane_s32(base + columns[2], g, 2);
    if (live & 8U) g = vld1q_lane_s32(base + columns[3], g, 3);
    return g;
}

inline void scatter(std::int32_t* base, std::uint32_t live,
                    const int* columns, v value) {
    if (live & 1U) vst1q_lane_s32(base + columns[0], value, 0);
    if (live & 2U) vst1q_lane_s32(base + columns[1], value, 1);
    if (live & 4U) vst1q_lane_s32(base + columns[2], value, 2);
    if (live & 8U) vst1q_lane_s32(base + columns[3], value, 3);
}

inline v load_i8x4(const std::int8_t* p) {
    std::int32_t word = 0;
    std::memcpy(&word, p, sizeof(word));
    const int8x8_t bytes = vreinterpret_s8_s32(vdup_n_s32(word));
    return vmovl_s16(vget_low_s16(vmovl_s8(bytes)));
}

inline void store_i8x4(std::int8_t* p, std::uint32_t live, v value) {
    const int8x8_t bytes =
        vmovn_s16(vcombine_s16(vmovn_s32(value), vdup_n_s16(0)));
    if (live & 1U) vst1_lane_s8(p + 0, bytes, 0);
    if (live & 2U) vst1_lane_s8(p + 1, bytes, 1);
    if (live & 4U) vst1_lane_s8(p + 2, bytes, 2);
    if (live & 8U) vst1_lane_s8(p + 3, bytes, 3);
}

inline v i8_narrow_round_trip(v value) {
    return vshrq_n_s32(vshlq_n_s32(value, 24), 24);
}

inline v i8_scale_mag(v magnitude, v norm_q15, v rounding) {
    const v product = vmulq_s32(magnitude, norm_q15);
    return i8_narrow_round_trip(vshrq_n_s32(vaddq_s32(product, rounding), 15));
}

inline v clamp(v value, v floor_value, v ceiling) {
    return vminq_s32(vmaxq_s32(value, floor_value), ceiling);
}

template <bool kTransform, bool kSticky>
void node_lane_iteration_body_i8(const NodeLaneI8Round& args) {
    const NodeLaneLayout& layout = *args.layout;
    const int magnitude_max = args.mag_max;
    const int posterior_max =
        args.post_max == 0 ? magnitude_max : args.post_max;
    const v zero = vdupq_n_s32(0);
    const v one = vdupq_n_s32(1);
    const v ceiling = vdupq_n_s32(magnitude_max);
    const v floor_value = vdupq_n_s32(-magnitude_max);
    const v posterior_ceiling = vdupq_n_s32(posterior_max);
    const v posterior_floor = vdupq_n_s32(-posterior_max);
    const v offset = vdupq_n_s32(args.offset_q);
    const v normalization = vdupq_n_s32(args.norm_q15);
    const v rounding = vdupq_n_s32(1 << 14);
    const v degree_one_magnitude = vdupq_n_s32(args.degree_one_mag);
    const bool has_normalization = args.norm_q15 != 0;
    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<size_t>(tile)];
        const int last_slot = tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first_slot == last_slot) {
            continue;
        }
        const v degrees = vld1q_s32(layout.tile_degree.data() +
                                    static_cast<size_t>(tile) * kWidth);
        const m degree_one_lanes = vcleq_s32(degrees, one);
        v min1 = ceiling;
        v min2 = ceiling;
        m parity = vdupq_n_u32(0);

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const m active = expand(active_bits);
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            const v gathered = gather(zero, active_bits, columns, args.posterior);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            vst1q_s32(args.pass_one + inside, gathered);
            const v old_c2b =
                load_i8x4(args.c2b + static_cast<size_t>(slot) * kWidth);
            v message = vsubq_s32(gathered, old_c2b);
            message = clamp(message, floor_value, ceiling);
            message = blend(active, ceiling, message);
            const v magnitude = vabsq_s32(message);
            min2 = vminq_s32(min2, vmaxq_s32(magnitude, min1));
            min1 = vminq_s32(min1, magnitude);
            parity = veorq_u32(parity, vcleq_s32(message, zero));
        }
        const m syndrome = expand(args.tile_syndrome[static_cast<size_t>(tile)]);
        parity = veorq_u32(parity, syndrome);
        v first = min2;
        v second = min1;
        first = blend(degree_one_lanes, first, degree_one_magnitude);
        second = blend(degree_one_lanes, second, degree_one_magnitude);
        if constexpr (kTransform) {
            first = vmaxq_s32(i8_narrow_round_trip(vsubq_s32(first, offset)),
                              zero);
            second = vmaxq_s32(
                i8_narrow_round_trip(vsubq_s32(second, offset)), zero);
            if (has_normalization) {
                first = i8_scale_mag(first, normalization, rounding);
                second = i8_scale_mag(second, normalization, rounding);
            }
        }

        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<size_t>(slot)];
            const m active = expand(active_bits);
            const int* const columns =
                slot_col + static_cast<size_t>(slot) * kWidth;
            std::int8_t* const c2b_ptr =
                args.c2b + static_cast<size_t>(slot) * kWidth;
            const v old_c2b = load_i8x4(c2b_ptr);
            const size_t inside =
                static_cast<size_t>(slot - first_slot) * kWidth;
            const v gathered = vld1q_s32(args.pass_one + inside);
            const v raw = vsubq_s32(gathered, old_c2b);
            const v incoming = clamp(raw, floor_value, ceiling);
            const v magnitude = vabsq_s32(incoming);
            v outgoing = blend(vceqq_s32(magnitude, min1), second, first);
            const m nonpositive = vcleq_s32(incoming, zero);
            const m negative = vorrq_u32(
                vbicq_u32(veorq_u32(parity, nonpositive), degree_one_lanes),
                vandq_u32(syndrome, degree_one_lanes));
            outgoing = i8_narrow_round_trip(
                blend(negative, outgoing, vsubq_s32(zero, outgoing)));
            store_i8x4(c2b_ptr, active_bits, outgoing);
            v updated = vaddq_s32(raw, outgoing);
            updated = clamp(updated, posterior_floor, posterior_ceiling);
            m store = active;
            if constexpr (kSticky) {
                const m frozen =
                    vcgeq_s32(vabsq_s32(gathered), posterior_ceiling);
                store = vbicq_u32(active, frozen);
            }
            const uint32x4_t weights = {1U, 2U, 4U, 8U};
            scatter(args.posterior, vaddvq_u32(vandq_u32(store, weights)),
                    columns, updated);
        }
    }
}

}  // namespace

void node_lane_iteration_neon_i8(const NodeLaneI8Round& args, bool transform,
                             bool sticky) {
    if (transform) {
        if (sticky) {
            node_lane_iteration_body_i8<true, true>(args);
        } else {
            node_lane_iteration_body_i8<true, false>(args);
        }
    } else if (sticky) {
        node_lane_iteration_body_i8<false, true>(args);
    } else {
        node_lane_iteration_body_i8<false, false>(args);
    }
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON
