// serial_ensemble_nodelane_neon.cpp
//
// The float32 and float64 node lanes (node_lane_backend.hpp) with NEON: one
// iteration of one shot of one member, with four or two check rows of a wave in
// the lanes.
//
// - The published bytes must equal those of the scalar iteration, for the
//   reasons given in serial_ensemble_nodelane_avx2.cpp. This kernel keeps the
//   slot of the smallest magnitude, with the last edge winning a tie, as the
//   scalar code does. This unit is compiled without contraction.
// - NEON has neither gather nor scatter: posteriors are loaded and stored lane
//   by lane under the slot's active mask. The rows of a tile share no column,
//   so the stores do not conflict.
// - The initial round takes +0.0 for the unread `c2b` and writes every active
//   lane, so the array needs no clearing.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON)

#include "../../shared/bp_numerics.hpp"

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ldpc::ensemble_simd::detail {

namespace {

struct LanesF32 {
    using Float = float;
    using v = float32x4_t;
    using m = uint32x4_t;
    using u = uint32x4_t;
    static constexpr int W = 4;
    static v zero() { return vdupq_n_f32(0.0F); }
    static v set1(float x) { return vdupq_n_f32(x); }
    static u set1u(std::uint32_t x) { return vdupq_n_u32(x); }
    static v load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, v a) { vst1q_f32(p, a); }
    static u cast_u(v a) { return vreinterpretq_u32_f32(a); }
    static v cast_v(u a) { return vreinterpretq_f32_u32(a); }
    static m expand(std::uint32_t bits) {
        const uint32x4_t select = {1U, 2U, 4U, 8U};
        return vceqq_u32(vandq_u32(vdupq_n_u32(bits), select), select);
    }
    static v blend(m mask, v a, v b) { return vbslq_f32(mask, b, a); }
    static u blendu(m mask, u a, u b) { return vbslq_u32(mask, b, a); }
    static m le(v a, v b) { return vcleq_f32(a, b); }
    static m lt(v a, v b) { return vcltq_f32(a, b); }
    static m gt(v a, v b) { return vcgtq_f32(a, b); }
    static m equ(u a, u b) { return vceqq_u32(a, b); }
    static m m_and(m a, m b) { return vandq_u32(a, b); }
    static m m_xor(m a, m b) { return veorq_u32(a, b); }
    static m m_andnot(m a, m b) { return vbicq_u32(b, a); }  // ~a & b
    static v add(v a, v b) { return vaddq_f32(a, b); }
    static v sub(v a, v b) { return vsubq_f32(a, b); }
    static v mul(v a, v b) { return vmulq_f32(a, b); }
    static v abs(v a) { return vabsq_f32(a); }
    static v xor_where(m mask, v a, v pattern) {
        return vbslq_f32(mask, cast_v(veorq_u32(cast_u(a), cast_u(pattern))),
                         a);
    }
};

struct LanesF64 {
    using Float = double;
    using v = float64x2_t;
    using m = uint64x2_t;
    using u = uint64x2_t;
    static constexpr int W = 2;
    static v zero() { return vdupq_n_f64(0.0); }
    static v set1(double x) { return vdupq_n_f64(x); }
    static u set1u(std::uint32_t x) { return vdupq_n_u64(x); }
    static v load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, v a) { vst1q_f64(p, a); }
    static u cast_u(v a) { return vreinterpretq_u64_f64(a); }
    static v cast_v(u a) { return vreinterpretq_f64_u64(a); }
    static m expand(std::uint32_t bits) {
        const uint64x2_t select = {1U, 2U};
        return vceqq_u64(vandq_u64(vdupq_n_u64(bits), select), select);
    }
    static v blend(m mask, v a, v b) { return vbslq_f64(mask, b, a); }
    static u blendu(m mask, u a, u b) { return vbslq_u64(mask, b, a); }
    static m le(v a, v b) { return vcleq_f64(a, b); }
    static m lt(v a, v b) { return vcltq_f64(a, b); }
    static m gt(v a, v b) { return vcgtq_f64(a, b); }
    static m equ(u a, u b) { return vceqq_u64(a, b); }
    static m m_and(m a, m b) { return vandq_u64(a, b); }
    static m m_xor(m a, m b) { return veorq_u64(a, b); }
    static m m_andnot(m a, m b) { return vbicq_u64(b, a); }
    static v add(v a, v b) { return vaddq_f64(a, b); }
    static v sub(v a, v b) { return vsubq_f64(a, b); }
    static v mul(v a, v b) { return vmulq_f64(a, b); }
    static v abs(v a) { return vabsq_f64(a); }
    static v xor_where(m mask, v a, v pattern) {
        return vbslq_f64(mask, cast_v(veorq_u64(cast_u(a), cast_u(pattern))),
                         a);
    }
};

// Lane loads avoid a stack staging round trip. Inactive lanes keep the
// fallback; scatters are conditional so their placeholder column is untouched.
inline float32x4_t gather_lanes(float32x4_t fallback, std::uint32_t live,
                                const int* columns, const float* base) {
    float32x4_t g = fallback;
    if (live == 0xFU) {
        g = vld1q_lane_f32(base + columns[0], g, 0);
        g = vld1q_lane_f32(base + columns[1], g, 1);
        g = vld1q_lane_f32(base + columns[2], g, 2);
        g = vld1q_lane_f32(base + columns[3], g, 3);
        return g;
    }
    if (live & 1U) g = vld1q_lane_f32(base + columns[0], g, 0);
    if (live & 2U) g = vld1q_lane_f32(base + columns[1], g, 1);
    if (live & 4U) g = vld1q_lane_f32(base + columns[2], g, 2);
    if (live & 8U) g = vld1q_lane_f32(base + columns[3], g, 3);
    return g;
}

inline float64x2_t gather_lanes(float64x2_t fallback, std::uint32_t live,
                                const int* columns, const double* base) {
    float64x2_t g = fallback;
    if (live & 1U) g = vld1q_lane_f64(base + columns[0], g, 0);
    if (live & 2U) g = vld1q_lane_f64(base + columns[1], g, 1);
    return g;
}

inline void scatter_lanes(float* base, std::uint32_t live,
                          const int* columns, float32x4_t value) {
    if (live == 0xFU) {
        vst1q_lane_f32(base + columns[0], value, 0);
        vst1q_lane_f32(base + columns[1], value, 1);
        vst1q_lane_f32(base + columns[2], value, 2);
        vst1q_lane_f32(base + columns[3], value, 3);
        return;
    }
    if (live & 1U) vst1q_lane_f32(base + columns[0], value, 0);
    if (live & 2U) vst1q_lane_f32(base + columns[1], value, 1);
    if (live & 4U) vst1q_lane_f32(base + columns[2], value, 2);
    if (live & 8U) vst1q_lane_f32(base + columns[3], value, 3);
}

inline void scatter_lanes(double* base, std::uint32_t live,
                          const int* columns, float64x2_t value) {
    if (live & 1U) vst1q_lane_f64(base + columns[0], value, 0);
    if (live & 2U) vst1q_lane_f64(base + columns[1], value, 1);
}

template <typename L>
inline typename L::v gather(typename L::v fallback, std::uint32_t live,
                            const int* columns,
                            const typename L::Float* base) {
    return gather_lanes(fallback, live, columns, base);
}

template <typename L>
inline void scatter(typename L::Float* base, std::uint32_t live,
                    const int* columns, typename L::v value) {
    scatter_lanes(base, live, columns, value);
}

template <typename L, bool kInitialRound, typename Input>
void iteration_body(const Input& input, const NodeLaneLayout& layout,
                const uint32_t* tile_syndrome, typename L::Float* posterior,
                typename L::Float* c2b,
                typename L::Float* pass_one_posterior) {
    using Float = typename L::Float;
    using v = typename L::v;
    using m = typename L::m;
    using u = typename L::u;
    constexpr std::size_t kWidth = static_cast<std::size_t>(L::W);

    const v zero = L::zero();
    const v sign_bit = L::set1(static_cast<Float>(-0.0));
    const v big = L::set1(std::numeric_limits<Float>::max());
    const v degree_one = L::set1(bp::degree_one_min_sum_magnitude<Float>());
    const v offset = L::set1(input.min_sum_offset);
    const v normalization = L::set1(input.min_sum_normalization);
    const v lower_clamp = L::set1(-input.min_sum_clamp);
    const v upper_clamp = L::set1(input.min_sum_clamp);
    const v bound = L::set1(bp::message_bound<Float>(input.check_count));
    const u none = L::set1u(0xFFFFFFFFU);

    const bool default_transform =
        input.min_sum_offset == static_cast<Float>(0) &&
        input.min_sum_normalization == static_cast<Float>(1) &&
        input.min_sum_clamp == static_cast<Float>(0);

    const int* const slot_col = layout.slot_col.data();
    const uint32_t* const slot_active = layout.slot_active.data();
    const int* const tile_slot_begin = layout.tile_slot_begin.data();
    const int* const tile_degree = layout.tile_degree.data();

    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first_slot = tile_slot_begin[static_cast<std::size_t>(tile)];
        const int last_slot =
            tile_slot_begin[static_cast<std::size_t>(tile) + 1];
        if (first_slot == last_slot) {
            continue;
        }
        std::uint32_t degree_one_bits = 0;
        for (std::size_t lane = 0; lane < kWidth; ++lane) {
            if (tile_degree[static_cast<std::size_t>(tile) * kWidth + lane] <=
                1) {
                degree_one_bits |= std::uint32_t{1} << lane;
            }
        }
        const m degree_one_lanes = L::expand(degree_one_bits);
        v min1 = big;
        v min2 = big;
        u min1_slot = none;
        m parity = L::expand(0U);

        // Pass 1: min1/min2/argmin/parity along the row's edge slots.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<std::size_t>(slot)];
            const m active = L::expand(active_bits);
            const int* const columns =
                slot_col + static_cast<std::size_t>(slot) * kWidth;
            const v gathered =
                gather<L>(zero, active_bits, columns, posterior);
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            L::store(pass_one_posterior + inside, gathered);
            const v old_c2b =
                kInitialRound
                    ? zero
                    : L::load(c2b + static_cast<std::size_t>(slot) * kWidth);
            const v message = L::sub(gathered, old_c2b);
            const v magnitude = L::blend(active, big, L::abs(message));
            const m sign = L::m_and(L::le(message, zero), active);
            const m take_min1 = L::m_and(L::le(magnitude, min1), active);
            const m take_min2 = L::m_andnot(
                take_min1, L::m_and(L::le(magnitude, min2), active));
            const v old_min1 = min1;
            min2 = L::blend(take_min1, min2, old_min1);
            min2 = L::blend(take_min2, min2, magnitude);
            min1 = L::blend(take_min1, min1, magnitude);
            min1_slot = L::blendu(take_min1, min1_slot,
                                  L::set1u(static_cast<std::uint32_t>(slot)));
            parity = L::m_xor(parity, sign);
        }

        parity = L::m_xor(
            parity, L::expand(tile_syndrome[static_cast<std::size_t>(tile)]));
        // Index-recognised argmin: the minima clip in place at the message
        // bound (a NaN passes).
        min1 = L::blend(L::gt(min1, bound), min1, bound);
        min2 = L::blend(L::gt(min2, bound), min2, bound);

        // Pass 2: emit each edge's outgoing message and fold it into the
        // posterior, exactly where the scalar iteration does.
        for (int slot = first_slot; slot < last_slot; ++slot) {
            const std::uint32_t active_bits =
                slot_active[static_cast<std::size_t>(slot)];
            const m active = L::expand(active_bits);
            const int* const columns =
                slot_col + static_cast<std::size_t>(slot) * kWidth;
            Float* const c2b_ptr = c2b + static_cast<std::size_t>(slot) * kWidth;
            const v old_c2b = kInitialRound ? zero : L::load(c2b_ptr);
            const std::size_t inside =
                static_cast<std::size_t>(slot - first_slot) * kWidth;
            const v gathered = L::load(pass_one_posterior + inside);

            const m is_argmin =
                L::equ(min1_slot, L::set1u(static_cast<std::uint32_t>(slot)));
            v magnitude = L::blend(is_argmin, min1, min2);
            magnitude = L::blend(L::m_and(is_argmin, degree_one_lanes),
                                 magnitude, degree_one);
            if (!default_transform) {
                if (input.min_sum_offset > static_cast<Float>(0)) {
                    magnitude = L::sub(magnitude, offset);
                    const m below_zero = L::lt(magnitude, zero);
                    magnitude = L::blend(below_zero, magnitude, zero);
                }
                magnitude = L::mul(magnitude, normalization);
            }

            const v incoming = L::sub(gathered, old_c2b);
            const m incoming_sign = L::le(incoming, zero);
            const m negative = L::m_xor(parity, incoming_sign);
            v new_c2b = L::xor_where(negative, magnitude, sign_bit);
            if (input.min_sum_clamp > static_cast<Float>(0)) {
                const m below = L::lt(new_c2b, lower_clamp);
                new_c2b = L::blend(below, new_c2b, lower_clamp);
                const m above = L::gt(new_c2b, upper_clamp);
                new_c2b = L::blend(above, new_c2b, upper_clamp);
            }
            // Stored under `active`: inactive lanes keep the slab's bits.
            L::store(c2b_ptr, L::blend(active, L::load(c2b_ptr), new_c2b));
            const v updated = L::add(gathered, L::sub(new_c2b, old_c2b));
            scatter<L>(posterior, active_bits, columns, updated);
        }
    }
}

}  // namespace

void node_lane_iteration_neon_f32(const HorizontalBatchInputF32& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome, float* posterior,
                              float* c2b, float* pass_one_posterior) {
    iteration_body<LanesF32, false>(input, layout, tile_syndrome, posterior, c2b,
                                pass_one_posterior);
}

void node_lane_iteration_initial_neon_f32(const HorizontalBatchInputF32& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      float* posterior, float* c2b,
                                      float* pass_one_posterior) {
    iteration_body<LanesF32, true>(input, layout, tile_syndrome, posterior, c2b,
                               pass_one_posterior);
}

void node_lane_iteration_neon_f64(const HorizontalBatchInputF64& input,
                              const NodeLaneLayout& layout,
                              const uint32_t* tile_syndrome, double* posterior,
                              double* c2b, double* pass_one_posterior) {
    iteration_body<LanesF64, false>(input, layout, tile_syndrome, posterior, c2b,
                                pass_one_posterior);
}

void node_lane_iteration_initial_neon_f64(const HorizontalBatchInputF64& input,
                                      const NodeLaneLayout& layout,
                                      const uint32_t* tile_syndrome,
                                      double* posterior, double* c2b,
                                      double* pass_one_posterior) {
    iteration_body<LanesF64, true>(input, layout, tile_syndrome, posterior, c2b,
                               pass_one_posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON
