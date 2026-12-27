// horizontal_wave.hpp
//
// The horizontal wave: one shot of BpDecoder with a layered serial-horizontal
// schedule, with several check rows of one commuting wave in the vector lanes.
// It is the driver that lets a single decoder use the node lane
// (node_lane_backend.hpp), whose tiler, policy and kernels it shares with the
// ensemble.
//
// - The trace is that of the scalar schedule. Two rows of a wave share no bit
//   (utils/axis_layer_plan.hpp proves it), so they touch different posteriors
//   and messages, and their updates commute exactly. The order of the waves
//   does not change.
// - The tiler may move a row forward into the last tile of the wave before, if
//   it shares no column with that tile. Every row of that wave that it
//   conflicts with comes earlier in the order and so sits in an earlier tile.
// - The wave owns the messages, stored by slot and lane, and the syndrome masks
//   of the tiles. It reads and writes the decoder's own posterior in place. The
//   decoder's check_to_bit_msgs is not kept while it runs;
//   horizontal_wave_export_messages_f32 fills it.
// - Two functions decide whether to use it, in this order: the route table
//   (runtime/backend_registry.hpp), whose refusal is final, and then
//   ensemble_simd::horizontal_node_lane_policy, which prices the layout.
//
// Terms: a lane is a check row, not a shot; a wave is one level of the update
// order, whose rows commute; a tile holds up to `width` rows without a common
// column; slot j is the j-th edge of each row of a tile; c2b is the message
// from check to bit; in a shot's first round every c2b is +0, so it is not
// loaded.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_WAVE_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_WAVE_HPP

#include "../../../../runtime/backend_registry.hpp"
#include "node_lane_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ldpc {

class PCM;

namespace axis_layering {
struct WaveDecomposition;
}

namespace bp_simd {

// The width this device executes on x86: sixteen check rows of one layer at a
// time, in one zmm or in two ymm halves.
//
// Two objects run it. The zmm object runs wherever it may; elsewhere (an
// AVX2-only CPU, an `avx2` process cap) its two-halves AVX2 sibling runs the
// same sixteen-lane layout. Both stay under one row-length ceiling
// of mean row degree. The route table prices a layer
// against the lane count of the object that would
// run it, so the width is an answer.
inline constexpr int kHorizontalWaveWidthAvx512 = 16;
// The AArch64 object: four f32 check rows per 128-bit NEON register.
inline constexpr int kHorizontalWaveWidthNeon = 4;
// The width this build's objects tile at (one of the two constants above).
int horizontal_wave_object_width() noexcept;

// The adoption ceiling this device prices against: the ensemble's float32
// 13/10 (kNodeLanePaddingCeilingNumerator, node_lane_policy.hpp). The
// alternative on the single path is the edge-as-lane round
// (simd/horizontal_edge.hpp), so less padding is worth paying for than in the
// ensemble. The x86 objects add a row-length ceiling
// (kNodeLaneAvx2MeanRowDegreeCeiling in node_lane_policy.hpp), priced against
// the same round.
inline constexpr std::size_t kHorizontalWavePaddingCeilingNumerator = 13;
inline constexpr std::size_t kHorizontalWavePaddingCeilingDenominator = 10;

// Stable decline reasons. Reported: a declined route runs the
// edge-as-lane / paired / scalar round and produces the same bytes.
inline constexpr const char* kHorizontalWaveDisabledReason =
    "the horizontal node-lane device is disabled by configuration";
inline constexpr const char* kHorizontalWaveShapeReason =
    "the horizontal node-lane graph or schedule shape is ineligible";
inline constexpr const char* kHorizontalWaveNotLayeredReason =
    "the horizontal node-lane device needs a layered update order";
inline constexpr const char* kHorizontalWaveFamilyReason =
    "the route table did not select the node-lane family for this shape";
// The 128-bit object's decline under automatic selection; an explicit
// neon backend may still select it.
inline constexpr const char* kHorizontalWaveNeonMeasuredReason =
    "the 128-bit NEON node lane measured no faster than the edge-as-lane "
    "round it would replace (0.87-1.06x) and is not adopted unforced; "
    "backend='neon' runs it";
// One order's wave decomposition, tiled `width` check rows at a time. It
// holds an `ensemble_simd::detail::NodeLaneLayout`
// (node_lane_backend_internal.hpp). Held by `std::shared_ptr<const ...>`,
// which a header may name for an incomplete type because the deleter is
// captured where the object is made (horizontal_wave.cpp).
struct HorizontalWaveLayout;

// What the round reads about the graph and the min-sum transform. A view of
// caller-owned arrays; the kernel allocates nothing.
struct HorizontalWaveGraphF32 {
    int check_count = 0;
    int bit_count = 0;
    int edge_count = 0;
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    const float* channel_llrs = nullptr;
    float min_sum_offset = 0.0F;
    float min_sum_normalization = 1.0F;
    float min_sum_clamp = 0.0F;
};

// Per-decoder state that lives across the rounds of one shot: the slot-major
// c2b slab, the tile-local pass-one posterior cache and the per-tile syndrome
// lane masks. Never shared between decoders or workers.
//
// The slab is never cleared, and that is a property of
// the schedule: round one of every shot runs the
// load-elided kernel, which substitutes +0.0 for `old_c2b` instead of reading
// it, and writes every active lane of every slot before round two reads one.
// An inactive lane is blended out of the minimum, masked out of the parity and
// never stored or scattered, so what the slab holds there is not observable.
class HorizontalWaveStateF32 {
public:
    HorizontalWaveStateF32();
    ~HorizontalWaveStateF32();
    HorizontalWaveStateF32(HorizontalWaveStateF32&&) noexcept;
    HorizontalWaveStateF32& operator=(HorizontalWaveStateF32&&) noexcept;
    HorizontalWaveStateF32(const HorizontalWaveStateF32&) = delete;
    HorizontalWaveStateF32& operator=(const HorizontalWaveStateF32&) = delete;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;

    friend void horizontal_wave_begin_shot_f32(const HorizontalWaveGraphF32&,
                                               const HorizontalWaveLayout&,
                                               const std::uint8_t*,
                                               HorizontalWaveStateF32&,
                                               float*);
    friend void horizontal_wave_round_f32(const HorizontalWaveGraphF32&,
                                          const HorizontalWaveLayout&,
                                          HorizontalWaveStateF32&,
                                          float*, bool);
    friend void horizontal_wave_export_messages_f32(
        const HorizontalWaveGraphF32&, const HorizontalWaveLayout&,
        const HorizontalWaveStateF32&, float*);
    friend void horizontal_wave_prepare_state_f32(
        const HorizontalWaveLayout&, HorizontalWaveStateF32&);
};

// What the device reports about the decision it made. `width` is the executed
// lane count and zero when nothing was adopted; the two ratios are the cost
// model's own, reported for provenance exactly as the ensemble reports them.
struct HorizontalWaveDecision {
    bool adopt = false;
    int width = 0;
    runtime::SimdKernel kernel = runtime::SimdKernel::Scalar;
    double mean_wave_size = 0.0;
    double lane_padding = 0.0;
    const char* decline_reason = "";
};

// True when a node-lane object exists in this build / is usable on this CPU,
// at the given width. Both answers are process-stable; the runtime one reuses
// the node-lane boundary's cached CPUID + XCR0 probes.
bool horizontal_wave_compiled(int width) noexcept;
bool horizontal_wave_runtime_available(int width) noexcept;

// What the kernel policy (runtime/backend_registry.cpp) answers for
// this decoder's shape. `family_selected` says whether it chose
// the node-lane family and `width` is the executed lane count of
// the kernel it named (sixteen for both x86 objects: the AVX2 one
// runs the sixteen-lane layout as two halves). The policy prices
// the median layer against the object that would run it.
struct HorizontalWaveRoute {
    bool family_selected = false;
    runtime::SimdKernel kernel = runtime::SimdKernel::Scalar;
    int width = 0;
    const char* evidence = "";
};

// The width answer (precision-scaled lane packing). Asks
// the route table once, with this decoder's real layer geometry, its own
// `backend=` cap and the set of node-lane objects that exist in this build and
// on this CPU, and returns the family verdict together with the width of the
// kernel the table named. Pure apart from the cached capability probes above;
// no allocation, and called at configuration time only.
HorizontalWaveRoute horizontal_wave_route(std::size_t layer_count,
                                          std::size_t median_layer_size,
                                          runtime::CpuSimdBackend cap,
                                          bool cap_forced) noexcept;

// The wave count of one order on the horizontal axis: the shared layer plan's
// level pass and nothing else, O(edge_count). Exposed separately because it is
// the cheap half of the tiler and it alone decides the mean-wave clause: an
// order whose waves are too small can be refused before any tile array is
// allocated, which is the common case on every non-layered order.
int horizontal_wave_count(const PCM& pcm, const int* member_order);
// Retain levels for an admitted order's later layout; no buckets or tiles are
// built by this screen. The caller owns them only during this configuration.
int horizontal_wave_count(const PCM& pcm, const int* member_order,
                          std::vector<int>& row_levels);

// ISA-neutral. Tiles one order at `width` through the ensemble's one tiler, so
// the policy and the kernel can never disagree about the shape being priced.
// Consumes a prepared decomposition of this PCM and the same validated order.
// Degree sorting changes only the transferred buckets, never the caller order.
std::shared_ptr<const HorizontalWaveLayout> build_horizontal_wave_layout(
    const PCM& pcm, axis_layering::WaveDecomposition waves, int width);

// The measured shape of a built layout, in the units the adoption cost model
// prices: commuting waves, lane slots, real edges and visited units.
ensemble_simd::HorizontalNodeLaneShape horizontal_wave_shape(
    const HorizontalWaveLayout& layout, int check_count, int edge_count);

// The cost model, applied to a built layout. `family_selected` is the route
// table's answer and is binding: false declines without pricing anything.
HorizontalWaveDecision horizontal_wave_policy(
    const ensemble_simd::HorizontalNodeLaneShape& shape,
    int width,
    runtime::SimdKernel kernel,
    bool family_selected) noexcept;

// Sizes the state's slabs for one layout. Grow-only: a steady decoder
// allocates here once and every later shot is allocation-free. It takes no
// bit count because the device does not own the posterior: that is the
// decoder's own `decoding_llrs`, already sized.
void horizontal_wave_prepare_state_f32(const HorizontalWaveLayout& layout,
                                       HorizontalWaveStateF32& state);

// Seeds `state` and `posterior` for one shot: the posterior from the channel
// priors and the per-tile syndrome lane masks from this shot's syndrome. Byte
// for byte `initialize_checkwise_messages()`'s starting state, in this
// object's storage; like it, the c2b slab is left to the load-elided first
// round.
void horizontal_wave_begin_shot_f32(const HorizontalWaveGraphF32& graph,
                                    const HorizontalWaveLayout& layout,
                                    const std::uint8_t* syndrome,
                                    HorizontalWaveStateF32& state,
                                    float* posterior);

// One complete round over every row of the order, in wave-major tiled form.
// Reads and writes `posterior` in place, exactly as the scalar horizontal iteration does
// over `decoding_llrs`. The first round after `begin_shot` takes the
// load-elided body; every later one reads the slab. `use_avx2` names the
// width-16 object the route chose under the decoder's cap (the two-halves
// AVX2 one where the route's kernel is SimdKernel::Avx2_256).
void horizontal_wave_round_f32(const HorizontalWaveGraphF32& graph,
                               const HorizontalWaveLayout& layout,
                               HorizontalWaveStateF32& state,
                               float* posterior,
                               bool use_avx2);

// Materialises the slot-major c2b slab back into CSR edge order. Nothing in
// the schedule needs it: the messages are consumed inside the horizontal iteration that
// produces them. The decoder's message readback and the parity suite use it
// to access the same CSR basis as the scalar decoder's `check_to_bit_msgs`.
void horizontal_wave_export_messages_f32(const HorizontalWaveGraphF32& graph,
                                         const HorizontalWaveLayout& layout,
                                         const HorizontalWaveStateF32& state,
                                         float* out_edge_major);

}  // namespace bp_simd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_HORIZONTAL_WAVE_HPP
