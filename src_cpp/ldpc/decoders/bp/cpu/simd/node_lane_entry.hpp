// node_lane_entry.hpp
//
// Which float32 and int16 node-lane kernels this build has and
// this process may run, the width and backend of the float32
// one, and the entry points that run one round, at float32 and
// at int16, on the kernel that fits the layout's width.
//
// A part of node_lane_backend.hpp; the ensemble's serial_ensemble_backend.hpp
// includes it directly. The definitions are in
// serial_ensemble_nodelane_driver.inc.
//
// A new float32 kernel adds its width to
// horizontal_node_lane_width_available(), or a check of its own at an existing
// width, and a branch to the round entry.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ENTRY_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ENTRY_HPP

#include "node_lane_batch_input.hpp"
#include "../../../../runtime/backend_registry.hpp"

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd {

// True when an f32 node-lane object exists in this build / is usable here
// (the zmm object or its AVX2 sibling on x86, the NEON object on AArch64).
// The runtime answer reuses the cached CPUID+XCR0 probes and is
// process-stable.
bool horizontal_node_lane_compiled() noexcept;
bool horizontal_node_lane_runtime_available() noexcept;

// Per-object capability of the two x86 f32 objects, which tile at one width
// (sixteen rows): the zmm object and its two-halves AVX2 sibling. The pair
// above is their union (and the NEON object's). `uses_avx2` names the object
// a width-16 layout runs: the zmm one wherever it may run and the caller's
// own `backend=` cap admits it (`avx512_permitted`), the AVX2 one otherwise.
bool horizontal_node_lane_avx512_usable() noexcept;
bool horizontal_node_lane_avx2_compiled() noexcept;
bool horizontal_node_lane_avx2_usable() noexcept;
bool horizontal_node_lane_uses_avx2(bool avx512_permitted) noexcept;

// The same two questions for the int16 node-lane object. Separate
// functions because its zmm object needs AVX512BW
// (word-granular masked forms) and AVX512VL (their 256-bit encodings) on top
// of the F+DQ the f32 kernel needs: the answers genuinely differ on a machine
// or a toolchain that has one and not the other, and the adoption policy is
// shared, so the capability half has to be asked at the precision that will
// run. Also process-stable: one CPUID+XCR0 probe, cached.
bool horizontal_node_lane_i16_compiled() noexcept;
bool horizontal_node_lane_i16_runtime_available() noexcept;

// Per-object capability, because the int16 node lane ships two objects at one
// width (AVX-512BW/VL and plain AVX2) and a process may hold either, both
// or neither. The unqualified pair above is their union, so a caller that only
// asks "is there an int16 node lane here" keeps reading correctly.
bool horizontal_node_lane_i16_avx512_compiled() noexcept;
bool horizontal_node_lane_i16_avx512_runtime_available() noexcept;
bool horizontal_node_lane_i16_avx2_compiled() noexcept;
bool horizontal_node_lane_i16_avx2_runtime_available() noexcept;
bool horizontal_node_lane_i16_avx512_usable() noexcept;
bool horizontal_node_lane_i16_avx2_usable() noexcept;
// The AArch64 int16 object: eight lanes per 128-bit register, and the lane
// count this build's int16 node lane tiles at (sixteen on x86, eight here).
bool horizontal_node_lane_i16_neon_usable() noexcept;
size_t horizontal_node_lane_i16_vector_width() noexcept;

// Which of the two a call would enter, given the decoder's own `backend=` cap
// (the process cap is already inside the probes above). The AVX-512 object is
// preferred wherever it may run.
bool horizontal_node_lane_i16_uses_avx2(bool avx512_permitted) noexcept;

// Is there an f32 node-lane object for this lane count, in this build and on
// this CPU? The probes above answer per object; this answers the question a
// prepared layout asks, and it is what makes "tiled at a width some kernel
// executes" a single rule.
//
// On x86 both f32 objects stride by sixteen, so the answer is "the zmm object
// or its AVX2 sibling may run here".
bool horizontal_node_lane_width_available(int width) noexcept;

// The reason the route table gives where it declines the 128-bit
// node lane (runtime::simd_kernel_node_lane_adopts_unforced):
// at four lanes it gains nothing over the edge-as-lane
// round, whose bytes are the same, so it runs only for a
// decoder that names the `neon` backend.
inline constexpr const char* kNodeLaneNeonMeasuredReason =
    "the 128-bit NEON node lane measured no faster than the edge-as-lane "
    "round it would replace (0.87-1.06x) and is not adopted unforced; "
    "backend='neon' runs it";

// The lane count of this build's f32 node-lane objects (sixteen on x86, in a
// zmm or in two ymm halves; four in a NEON register), and the build's primary
// f32 object's backend (the zmm one where it is compiled; the object that
// runs is horizontal_node_lane_uses_avx2's answer). Every layout this build
// tiles is tiled at this width; the route table prices the geometry at the
// resolved kernel's lane count, which is this number.
size_t horizontal_node_lane_vector_width() noexcept;
runtime::CpuSimdBackend horizontal_node_lane_backend() noexcept;

// The tiler's output, named here only so the round entry below can take it by
// reference. It is defined in node_lane_layout.hpp, which every caller that
// builds one already includes.
namespace detail {
struct NodeLaneLayout;
}  // namespace detail

// One node-lane iteration at whatever width the layout was tiled at,
// dispatched to the object that executes that width (at sixteen on x86, the
// zmm object or, where it may not run, its AVX2 sibling). The one place a
// width picks a kernel, so a layout tiled at eight and a kernel striding by
// sixteen cannot meet. `initial_round` selects the load-elided body, which substitutes
// +0.0 for `old_c2b` instead of reading it and is valid for a pass's first
// round and only its first (see the kernels' banners). `use_avx2` is the
// caller's choice between the two width-16 objects, made once per call
// (horizontal_node_lane_uses_avx2 under its cap). Throws the layout's own
// decline reason if no object executes that width, which is a caller error:
// the width answer is resolved before any layout is built.
void run_horizontal_node_lane_round_f32(
    const HorizontalBatchInputF32& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    float* posterior,
    float* c2b,
    float* pass_one_posterior,
    bool initial_round,
    bool use_avx2);

// The same round at int16 (the AVX-512 object or, under `use_avx2`, its AVX2
// twin at the same width; eight lanes on NEON): `posterior` is the int32
// staging, `c2b` and `pass_one_posterior` the int16 slot blocks.
void run_horizontal_node_lane_round_i16(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round,
    bool use_avx2);

// The AVX2 width-16 int16 round over a padded slot map (node_lane_iteration_padded_avx2_i16:
// inactive lanes on a spare posterior word past the columns, their c2b words undefined).
// Returns false, running nothing, where the AVX2 object is not compiled at this width.
bool run_horizontal_node_lane_round_i16_padded(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const int* padded_col,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round);

#if defined(__aarch64__)
// The eight-lane NEON round on the row method (node_lane_iteration_neon_i16_row),
// for a layout of that width; false, with nothing run, where this build or
// process has no NEON int16 node lane or the layout is another width.
bool run_horizontal_node_lane_round_i16_neon_row(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round);
#endif

// The int16 round on NodeLaneLayout::reads: `words` begins with the columns, as
// the reads number them, and a register of the largest word, and holds the
// scratch behind them. The caller has checked that the object of the layout's
// width (at sixteen lanes the AVX-512 one or, under `use_avx2`, the AVX2 one)
// runs. The final posteriors go to `posterior`, in column order, or, where it is
// null, to the numbered columns.
void run_horizontal_node_lane_round_i16_linked(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    std::int16_t* words,
    std::int16_t* c2b,
    std::int16_t* pass_one,
    bool initial_round,
    bool use_avx2,
    std::int16_t* posterior = nullptr);

// Between the numbered columns of NodeLaneLayout::reads and the columns' own
// order: to[i] = from[at[i]], or `ceiling`[i] where that is smaller.
void gather_node_lane_words(std::int16_t* to,
                            const std::int16_t* from,
                            const std::uint16_t* at,
                            std::size_t count,
                            bool use_avx2,
                            const std::int16_t* ceiling = nullptr);

}  // namespace ldpc::ensemble_simd

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ENTRY_HPP
