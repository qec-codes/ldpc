// serial_ensemble_nodelane_driver.inc
//
// The node lane of the ensemble: one shot of one member with the check rows of
// a layer in the vector lanes. This file holds the scratch, the checks of what
// the CPU can run, the choice whether to use it, the preparation, and the
// entries that run the members one after another or on a team.
//
// float32, float64 and int16 share one template over a format record
// (detail::NodeLaneF32, NodeLaneF64, NodeLaneI16), which holds only what
// differs: the types, the check of the prepared width, the capability question,
// the name in reports and the entry of a round. int8 has no batch driver; its
// store calls it round by round (serial_ensemble_nodelane_i8_driver.inc,
// included at the end).
//
// A fragment of serial_ensemble_dispatch.cpp, included once at its end. Keep it
// there: in a unit of its own, the compiler would inline differently and take
// shared templates from other objects, and the code of both halves would
// change. Baseline instructions only; every kernel is entered after its own
// run-time check.
//
// A new kernel joins the predicate below and the round entry of its precision,
// a new format is a new record. Count every vector that a scratch owns in its
// retained bytes, also those of idle members.

#include "../../../runtime/memory/retained_bytes.hpp"

namespace ldpc::ensemble_simd {

namespace {

void count_node_lane_layout(runtime::memory::RetainedBytes& bytes,
                            const detail::NodeLaneLayout& layout) noexcept {
    bytes.vector(layout.slot_col);
    bytes.vector(layout.slot_active);
    bytes.vector(layout.tile_slot_begin);
    bytes.vector(layout.tile_row);
    bytes.vector(layout.tile_degree);
    bytes.vector(layout.wave_units);
}

template <typename Slab>
void count_node_lane_slab(runtime::memory::RetainedBytes& bytes,
                          const Slab& slab) noexcept {
    bytes.vector(slab.posterior);
    bytes.vector(slab.c2b);
    bytes.vector(slab.pass_one_posterior);
    bytes.vector(slab.tile_syndrome);
}

void count_node_lane_slab(runtime::memory::RetainedBytes& bytes,
                          const detail::NodeLaneScratchI8& slab) noexcept {
    bytes.vector(slab.c2b);
    bytes.vector(slab.pass_one);
    bytes.vector(slab.tile_syndrome);
}

template <typename State>
runtime::memory::RetainedBytes count_node_lane_members(const State& state) noexcept {
    runtime::memory::RetainedBytes bytes(sizeof(State));
    bytes.vector(state.layouts);
    for (const auto& layout : state.layouts) count_node_lane_layout(bytes, layout);
    bytes.vector(state.member_buffers);
    for (const auto& slab : state.member_buffers) count_node_lane_slab(bytes, slab);
    return bytes;
}

template <typename State>
std::size_t node_lane_retained_bytes(const State& state) noexcept {
    auto bytes = count_node_lane_members(state);
    count_node_lane_slab(bytes, state.buffers);
    bytes.vector(state.member_converged);
    bytes.vector(state.member_rounds);
    bytes.vector(state.worker_exceptions);
    return bytes.bytes();
}

}  // namespace

// Whether an f32 node-lane object exists in this
// build, asked by every guard in this section: the zmm
// object, its two-halves AVX2 sibling at the same sixteen lanes, or the
// 128-bit NEON object (see run_horizontal_node_lane_round_f32).
#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
#define LDPC_NODELANE_F32_OBJECT 1
#endif

// The f64 object is the zmm one or the NEON one; there is no AVX2 f64 object
// (see the f64 probes).
#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
#define LDPC_NODELANE_F64_OBJECT 1
#endif

// The int16 node lane: the AVX-512 object, its AVX2 sibling at the same
// sixteen lanes, or the NEON object. An AVX2-only reduced build (a toolchain
// whose `-mavx512f` probe fails) is a supported configuration, which is why
// this is the union and not the AVX-512 object alone.
#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) ||  \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) ||    \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
#define LDPC_NODELANE_I16_OBJECT 1
#endif

// The int8 node lane uses native AVX-512/NEON or the 256-bit AVX2 sibling.
// Keep this union beside the f32 one:
// their layout and syndrome-mask helpers are shared below.
#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
#define LDPC_NODELANE_I8_OBJECT 1
#endif

namespace detail {

// The scratch record of the f32, f64 and int16 node lanes: each public
// scratch class's Impl is this record at its format (the format records follow
// the probes, below). The format supplies the lane type, the per-member
// working set `Slab` and the prepared-width check; nothing else here depends
// on the precision.
template <typename Format>
struct NodeLaneScratchImpl {
    // One layout per member, in member order. Built by the same tiler at every
    // precision: the layout is a function of the graph, the orders and the
    // width, and no lane value enters it.
    std::vector<NodeLaneLayout> layouts;
    // The layouts' summed lane occupancy, computed once as they are built.
    // It is immutable from that point (the kernel issues one full register
    // per tile per edge slot every round, so the answer is a function of the
    // layouts alone) and a decode under
    // `collect_statistics` reads it.
    NodeLaneOccupancy occupancy;
    // The member-sequential entry point's single pair, reseeded per member.
    typename Format::Slab buffers;
    // The member-parallel entry point's slabs: one per member (a worker that
    // owns two members holds both rounds open). Allocated on
    // the first member-parallel call and never before.
    std::vector<typename Format::Slab> member_buffers;
    // Member-pace bookkeeping, sized with the slabs; no round allocates.
    std::vector<uint8_t> member_converged;
    std::vector<int> member_rounds;
    std::vector<std::exception_ptr> worker_exceptions;
    // Shape the layouts were built for; a mismatch
    // at run time is a caller error.
    int width = 0;
    int check_count = -1;
    int bit_count = -1;
    int edge_count = -1;
    int member_count = 0;
    HorizontalNodeLaneShape shape;

    // The scratch half of the shared run-time guards, called by both node-lane
    // entry points after the call's shape.
    void require_prepared_for(
        const HorizontalBatchInput<typename Format::Value>& input) const {
        if (check_count != input.check_count ||
            bit_count != input.bit_count ||
            edge_count != input.edge_count ||
            member_count != input.member_count ||
            layouts.size() !=
                static_cast<size_t>(input.member_count)) {
            LDPC_THROW(
                "the node-lane scratch was prepared for a different shape");
        }
        // The width half of "prepared for this exact graph, member set and
        // width": each kernel strides by its own compiled width while the
        // layout strides by the width it was prepared at, so a mismatched
        // scratch would read out of bounds from slot 1 on. Which widths a
        // compiled kernel strides by, and the refusal, are the format's;
        // `NodeLaneLayout::width` is the second half of the check.
        if (!Format::width_executes(width)) {
            LDPC_THROW(Format::kWidthReason);
        }
        for (const auto& layout : layouts) {
            if (layout.width != width) {
                LDPC_THROW(
                    "a node-lane layout was built for a different vector "
                    "width than its scratch");
            }
        }
    }

    // The pool rule, applied to the member-parallel slabs: grow to what this
    // call needs and keep it. Sized off the prepared shape and the worker
    // request, so a steady decoder allocates here once; a wider request grows
    // the exception array. Never called by the sequential entry point.
    void ensure_member_buffers(int worker_count) {
        const size_t members = static_cast<size_t>(member_count);
        const size_t lanes = static_cast<size_t>(width);
        const size_t bits = static_cast<size_t>(bit_count);
        if (member_buffers.size() < members) {
            member_buffers.resize(members);
        }
        for (size_t member = 0; member < members; ++member) {
            auto& slab = member_buffers[member];
            // Each slab is sized by its own member's layout.
            const auto& layout = layouts[member];
            const size_t slots = static_cast<size_t>(layout.slot_count);
            const size_t tile_slots = static_cast<size_t>(layout.max_tile_slots);
            const size_t tiles = static_cast<size_t>(layout.tile_count);
            if (slab.posterior.size() != bits) {
                slab.posterior.assign(bits, {});
            }
            if (slab.c2b.size() != slots * lanes) {
                slab.c2b.assign(slots * lanes, {});
            }
            if (slab.pass_one_posterior.size() != tile_slots * lanes) {
                slab.pass_one_posterior.assign(tile_slots * lanes, {});
            }
            if (slab.tile_syndrome.size() != tiles) {
                slab.tile_syndrome.assign(tiles, 0U);
            }
        }
        if (member_converged.size() != members) {
            member_converged.assign(members, uint8_t{0});
        }
        if (member_rounds.size() != members) {
            member_rounds.assign(members, 0);
        }
        const size_t workers = static_cast<size_t>(worker_count);
        if (worker_exceptions.size() < workers) {
            worker_exceptions.resize(workers);
        }
    }
};

// One layout's per-round lane occupancy (NodeLaneOccupancy's contract): a
// tile with no edge slot is skipped as the kernel skips it; every other
// tile issues `width` lanes per slot, of which `slot_active`'s bits are
// live, `width - rows` are padding lanes at every slot, and the rest are
// real rows whose degree ended before the slot.
NodeLaneOccupancy node_lane_layout_occupancy(const NodeLaneLayout& layout) {
    NodeLaneOccupancy total;
    const auto width = static_cast<uint64_t>(layout.width);
    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const int first = layout.tile_slot_begin[static_cast<size_t>(tile)];
        const int last = layout.tile_slot_begin[static_cast<size_t>(tile) + 1];
        if (first == last) {
            continue;
        }
        uint64_t rows = 0;
        for (int lane = 0; lane < layout.width; ++lane) {
            rows += layout.tile_row[static_cast<size_t>(tile) * width +
                                    static_cast<size_t>(lane)] >= 0
                        ? 1U
                        : 0U;
        }
        const auto slots = static_cast<uint64_t>(last - first);
        total.issued += slots * width;
        total.padding += slots * (width - rows);
        for (int slot = first; slot < last; ++slot) {
            total.live += static_cast<uint64_t>(std::popcount(
                layout.slot_active[static_cast<size_t>(slot)]));
        }
    }
    total.degree_tail = total.issued - total.padding - total.live;
    return total;
}

}  // namespace detail

bool horizontal_node_lane_compiled() noexcept {
#if defined(LDPC_NODELANE_F32_OBJECT)
    return true;
#else
    return false;
#endif
}

// Per-object capability of the two x86 f32 objects, which tile at one width:
// the zmm object and its two-halves AVX2 sibling. The unqualified pair around
// them is their union (and NEON's), so a caller that only asks "is there an
// f32 node lane here" keeps reading correctly.
bool horizontal_node_lane_avx512_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    // Same CPUID + XCR0 probe as the cross-shot width-16 object: AVX512F for
    // the arithmetic and opmasks, AVX512DQ for the _ps bitwise/mask-blend
    // forms. Cached, and executed in this baseline-ISA TU.
    static const bool available = detail::runtime_has_avx512();
    return available;
#else
    return false;
#endif
}

bool horizontal_node_lane_avx2_compiled() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return false;
#endif
}

bool horizontal_node_lane_avx2_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    // Plain AVX2 (vgatherdps and the ymm arithmetic) and the process cap,
    // which `runtime_has_avx2()` already folds in. Cached in this baseline TU.
    static const bool available = detail::runtime_has_avx2();
    return available;
#else
    return false;
#endif
}

// Which x86 object a width-16 f32 layout runs: the zmm one wherever it may
// run and the caller's cap admits it, the two-halves AVX2 sibling otherwise.
bool horizontal_node_lane_uses_avx2(bool avx512_permitted) noexcept {
    return !(avx512_permitted && horizontal_node_lane_avx512_usable()) &&
           horizontal_node_lane_avx2_usable();
}

bool horizontal_node_lane_runtime_available() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    // NEON is baseline on AArch64; the only runtime question is the process
    // cap (LDPC_SIMD_BACKEND), asked once.
    static const bool available =
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon);
    return available;
#else
    return horizontal_node_lane_avx512_usable() ||
           horizontal_node_lane_avx2_usable();
#endif
}

size_t horizontal_node_lane_vector_width() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return kHorizontalVectorWidthNeon;
#else
    return kHorizontalVectorWidthAvx512;
#endif
}

runtime::CpuSimdBackend horizontal_node_lane_backend() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Neon;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Avx512;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Avx2;
#else
    return runtime::CpuSimdBackend::Scalar;
#endif
}

// The kind the batch-one f32 node-lane reports name: the 128-bit object on
// AArch64; on x86 the zmm object, or its two-halves AVX2 sibling where the
// zmm one may not run (NodeLaneF32::kind). The f64 reports keep the zmm kind
// (no AVX2 f64 object).
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
constexpr HorizontalBackendKind kNodeLaneKind =
    HorizontalBackendKind::NeonNodeLane;
#else
constexpr HorizontalBackendKind kNodeLaneKind =
    HorizontalBackendKind::Avx512NodeLane;
#endif

// Is there an f32 node-lane object for this width, here, now? The probes above
// answer per object; this answers the question a prepared layout asks, and it
// is what makes "tiled at a width some
// kernel executes" one rule.
bool horizontal_node_lane_width_available(int width) noexcept {
    if (width == static_cast<int>(horizontal_node_lane_vector_width())) {
        return horizontal_node_lane_compiled() &&
               horizontal_node_lane_runtime_available();
    }
    return false;
}

// The one place a width picks a kernel. The layout carries the width it was
// tiled at; this function maps that width to the object that strides by it, so
// a layout tiled at one width and a kernel striding by another can never meet.
//
// Two x86 objects answer width sixteen, and which one runs is a capability
// question, as it is for the int16 pair: the zmm object wherever it may run,
// otherwise its two-halves AVX2 sibling (serial_ensemble_nodelane_avx2.cpp),
// which executes the same layout, the same two passes and the same per-lane
// arithmetic and publishes the same bytes. The caller makes the choice once
// per call (`use_avx2`, horizontal_node_lane_uses_avx2: the CPU, the
// LDPC_SIMD_BACKEND process cap and the decoder's own `backend=` cap), so a
// decoder named `avx2` on a host whose zmm object may run enters the AVX2
// object, exactly as an `avx2` process cap does.
//
// Sixteen lanes on AVX2 too: an eight-lane layout doubles the slots
// of a kernel bound by its memory operations. The two-halves object
// is the faster one where check rows are short and the edge-as-lane
// round where they are long, which is what its row-length ceiling
// (kNodeLaneAvx2MeanRowDegreeCeiling) prices.
//
// The objects are priced through the route table, against the lane count of
// the object that would run a layer (runtime::simd_kernel_lane_count),
// sixteen for both x86 objects.
void run_horizontal_node_lane_round_f32(
    const HorizontalBatchInputF32& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    float* posterior,
    float* c2b,
    float* pass_one_posterior,
    bool initial_round,
    bool use_avx2) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthNeon)) {
        if (initial_round) {
            detail::node_lane_iteration_initial_neon_f32(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_neon_f32(input, layout, tile_syndrome,
                                             posterior, c2b,
                                             pass_one_posterior);
        }
        return;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthAvx512) &&
        use_avx2) {
        if (initial_round) {
            detail::node_lane_iteration_initial_avx2_f32(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_avx2_f32(input, layout, tile_syndrome,
                                             posterior, c2b,
                                             pass_one_posterior);
        }
        return;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthAvx512) &&
        !use_avx2 && horizontal_node_lane_avx512_usable()) {
        if (initial_round) {
            detail::node_lane_iteration_initial_avx512_f32(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_avx512_f32(input, layout, tile_syndrome,
                                               posterior, c2b,
                                               pass_one_posterior);
        }
        return;
    }
#endif
    (void)input;
    // `layout` is read only by the guarded body above, so a build without the
    // f32 node-lane object has to discard it here with the rest.
    (void)layout;
    (void)tile_syndrome;
    (void)posterior;
    (void)c2b;
    (void)pass_one_posterior;
    (void)initial_round;
    (void)use_avx2;
    LDPC_THROW(kNodeLaneNotCompiledReason);
}

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
namespace detail {
void edge_row_i16_avx512(const EdgeRowI16& row) noexcept;
}  // namespace detail
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
namespace detail {
void edge_row_i16_avx2(const EdgeRowI16& row) noexcept;
}  // namespace detail
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
namespace detail {
void edge_row_i16_neon(const EdgeRowI16& row) noexcept;
}  // namespace detail
#endif

// The int16 edge-as-lane row objects (serial_ensemble_edge_i16.hpp), each
// built beside the int16 node lane of its instruction set: the widest this
// CPU supports that the process cap and `cap` both admit. The NEON object,
// like its x86 twins, runs wherever `cap` admits it.
runtime::CpuSimdBackend edge_row_i16_tier(runtime::CpuSimdBackend cap) noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    static const bool avx512 =
        detail::runtime_has_avx512bw_vl() &&
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Avx512);
    if (avx512 && runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx512)) {
        return runtime::CpuSimdBackend::Avx512;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    static const bool avx2 =
        detail::runtime_has_avx2() &&
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Avx2);
    if (avx2 && runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Avx2)) {
        return runtime::CpuSimdBackend::Avx2;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (runtime::backend_cap_allows(cap, runtime::CpuSimdBackend::Neon) &&
        horizontal_node_lane_i16_neon_usable()) {
        return runtime::CpuSimdBackend::Neon;
    }
#endif
    (void)cap;
    return runtime::CpuSimdBackend::Scalar;
}

void edge_row_i16(const EdgeRowI16& row, runtime::CpuSimdBackend tier) noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    if (tier == runtime::CpuSimdBackend::Avx512) {
        detail::edge_row_i16_avx512(row);
        return;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    if (tier == runtime::CpuSimdBackend::Avx2) {
        detail::edge_row_i16_avx2(row);
        return;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (tier == runtime::CpuSimdBackend::Neon) {
        detail::edge_row_i16_neon(row);
        return;
    }
#endif
    (void)row;
    (void)tier;
}

// Two int16 node-lane objects, one width. The AVX-512 object and the AVX2
// object tile identically at sixteen lanes and publish identical bytes; they
// differ only in the instruction set they need, so which one a call may enter
// is a capability question with two independent answers and the pair below is
// asked per object. The unqualified predicates that follow are the union, so
// every existing caller's `compiled() && runtime_available()` still reads
// "this process has an int16 node lane".
bool horizontal_node_lane_i16_avx512_compiled() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return false;
#endif
}

bool horizontal_node_lane_i16_avx512_runtime_available() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    // The wider probe: everything the f32 node lane asks for, plus AVX512BW
    // for the saturating word arithmetic and its 16-bit opmasks and AVX512VL
    // for their 256-bit encodings. Cached, and executed in this baseline-ISA
    // TU exactly as its narrower sibling is.
    static const bool available = detail::runtime_has_avx512bw_vl();
    return available;
#else
    return false;
#endif
}

bool horizontal_node_lane_i16_avx2_compiled() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return false;
#endif
}

bool horizontal_node_lane_i16_avx2_runtime_available() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    // Plain AVX2 (vpgatherdd and the word arithmetic) and the process cap,
    // which `runtime_has_avx2()` already folds in. Cached in this baseline TU.
    static const bool available = detail::runtime_has_avx2();
    return available;
#else
    return false;
#endif
}

// Is a given object usable here and now: compiled into this build and admitted
// by this CPU and this process cap. The two questions are asked together
// because separately they can each be true of a different object.
bool horizontal_node_lane_i16_neon_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    static const bool available =
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon);
    return available;
#else
    return false;
#endif
}

size_t horizontal_node_lane_i16_vector_width() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return kHorizontalVectorWidthNeonI16;
#else
    return kHorizontalVectorWidthAvx512;
#endif
}

bool horizontal_node_lane_i16_avx512_usable() noexcept {
    return horizontal_node_lane_i16_avx512_compiled() &&
           horizontal_node_lane_i16_avx512_runtime_available();
}

bool horizontal_node_lane_i16_avx2_usable() noexcept {
    return horizontal_node_lane_i16_avx2_compiled() &&
           horizontal_node_lane_i16_avx2_runtime_available();
}

bool horizontal_node_lane_i16_compiled() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return horizontal_node_lane_i16_avx512_compiled() ||
           horizontal_node_lane_i16_avx2_compiled();
#endif
}

bool horizontal_node_lane_i16_runtime_available() noexcept {
    // It says that at least one object is usable, so a caller that
    // ANDs this with compiled() cannot pair one object's
    // build with another object's CPU.
    return horizontal_node_lane_i16_avx512_usable() ||
           horizontal_node_lane_i16_avx2_usable() ||
           horizontal_node_lane_i16_neon_usable();
}

// The one place an ISA picks an int16 node-lane kernel, the int16
// counterpart of run_horizontal_node_lane_round_f32's width map.
//
// Both objects stride by the same sixteen lanes, so this checks the
// decoder's own `backend=` cap meeting the process cap the probes
// already carry. The AVX-512 object is preferred wherever it may run,
// and the AVX2 object is what a process capped below it gets.
bool horizontal_node_lane_i16_uses_avx2(bool avx512_permitted) noexcept {
    return !(avx512_permitted && horizontal_node_lane_i16_avx512_usable());
}

void run_horizontal_node_lane_round_i16(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round,
    bool use_avx2) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthNeonI16)) {
        if (initial_round) {
            detail::node_lane_iteration_initial_neon_i16(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_neon_i16(input, layout, tile_syndrome,
                                             posterior, c2b,
                                             pass_one_posterior);
        }
        return;
    }
#endif
    if (layout.width == static_cast<int>(kHorizontalVectorWidthAvx512)) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
        if (use_avx2) {
            if (initial_round) {
                detail::node_lane_iteration_initial_avx2_i16(
                    input, layout, tile_syndrome, posterior, c2b,
                    pass_one_posterior);
            } else {
                detail::node_lane_iteration_avx2_i16(input, layout, tile_syndrome,
                                                 posterior, c2b,
                                                 pass_one_posterior);
            }
            return;
        }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
        if (!use_avx2) {
            if (initial_round) {
                detail::node_lane_iteration_initial_avx512_i16(
                    input, layout, tile_syndrome, posterior, c2b,
                    pass_one_posterior);
            } else {
                detail::node_lane_iteration_avx512_i16(input, layout,
                                                   tile_syndrome, posterior,
                                                   c2b, pass_one_posterior);
            }
            return;
        }
#endif
    }
    (void)input;
    (void)tile_syndrome;
    (void)posterior;
    (void)c2b;
    (void)pass_one_posterior;
    (void)initial_round;
    (void)use_avx2;
    LDPC_THROW(kNodeLaneI16NotCompiledReason);
}

bool run_horizontal_node_lane_round_i16_padded(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const int* padded_col,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthAvx512)) {
        detail::node_lane_iteration_padded_avx2_i16(input, layout, padded_col, tile_syndrome, posterior, c2b,
                                                pass_one_posterior, initial_round);
        return true;
    }
#endif
    (void)input;
    (void)layout;
    (void)padded_col;
    (void)tile_syndrome;
    (void)posterior;
    (void)c2b;
    (void)pass_one_posterior;
    (void)initial_round;
    return false;
}

#if defined(__aarch64__)
bool run_horizontal_node_lane_round_i16_neon_row(
    const HorizontalBatchInputI16& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    std::int32_t* posterior,
    std::int16_t* c2b,
    std::int16_t* pass_one_posterior,
    bool initial_round) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthNeonI16) &&
        horizontal_node_lane_i16_neon_usable()) {
        if (initial_round) {
            detail::node_lane_iteration_initial_neon_i16_row(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_neon_i16_row(input, layout, tile_syndrome,
                                                 posterior, c2b,
                                                 pass_one_posterior);
        }
        return true;
    }
#endif
    (void)input;
    (void)layout;
    (void)tile_syndrome;
    (void)posterior;
    (void)c2b;
    (void)pass_one_posterior;
    (void)initial_round;
    return false;
}
#endif

void run_horizontal_node_lane_round_i16_linked(
    [[maybe_unused]] const HorizontalBatchInputI16& input,
    [[maybe_unused]] const detail::NodeLaneLayout& layout,
    [[maybe_unused]] const uint32_t* tile_syndrome,
    [[maybe_unused]] std::int16_t* words,
    [[maybe_unused]] std::int16_t* c2b,
    [[maybe_unused]] std::int16_t* pass_one,
    [[maybe_unused]] bool initial_round,
    [[maybe_unused]] bool use_avx2,
    [[maybe_unused]] std::int16_t* posterior) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthNeonI16))
        return detail::node_lane_iteration_linked_neon_i16(input, layout, tile_syndrome, words, c2b, pass_one,
                                                           initial_round, posterior);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    if (use_avx2 && layout.width == static_cast<int>(kHorizontalVectorWidthAvx512))
        return detail::node_lane_iteration_linked_avx2_i16(input, layout, tile_syndrome, words, c2b, pass_one,
                                                           initial_round, posterior);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    if (!use_avx2 && layout.width == static_cast<int>(kHorizontalVectorWidthAvx512))
        return detail::node_lane_iteration_linked_avx512_i16(input, layout, tile_syndrome, words, c2b, pass_one,
                                                             initial_round, posterior);
    if (!use_avx2 && layout.width == static_cast<int>(kHorizontalVectorWidthAvx512I16))
        return detail::node_lane_iteration_linked_avx512_i16_w32(input, layout, tile_syndrome, words, c2b, pass_one,
                                                                 initial_round, posterior);
#endif
    LDPC_THROW(kNodeLaneI16NotCompiledReason);
}

void gather_node_lane_words([[maybe_unused]] std::int16_t* to,
                            [[maybe_unused]] const std::int16_t* from,
                            [[maybe_unused]] const std::uint16_t* at,
                            [[maybe_unused]] std::size_t count,
                            [[maybe_unused]] bool use_avx2,
                            [[maybe_unused]] const std::int16_t* ceiling) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return detail::node_lane_gather_neon_i16(to, from, at, count, ceiling);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    if (use_avx2) return detail::node_lane_gather_avx2_i16(to, from, at, count, ceiling);
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    if (!use_avx2) return detail::node_lane_gather_avx512_i16(to, from, at, count, ceiling);
#endif
    LDPC_THROW(kNodeLaneI16NotCompiledReason);
}

HorizontalNodeLanePolicyDecision horizontal_node_lane_policy(
    const HorizontalNodeLanePolicyInput& input) noexcept {
    HorizontalNodeLanePolicyDecision decision;
    if (!input.enabled) {
        decision.decline_reason = kNodeLaneDisabledReason;
        return decision;
    }
    if (!input.compiled) {
        decision.decline_reason = kNodeLaneNotCompiledReason;
        return decision;
    }
    if (!input.runtime_available) {
        decision.decline_reason = kNodeLaneNoRuntimeReason;
        return decision;
    }
    if (input.shot_count != 1) {
        decision.decline_reason = kNodeLaneNotBatchOneReason;
        return decision;
    }
    if (input.member_count == 0 || input.check_count == 0 ||
        input.vector_width < 2 || input.shape.total_waves == 0 ||
        input.shape.total_edges == 0) {
        decision.decline_reason = kNodeLaneShapeReason;
        return decision;
    }

    // Mean commuting wave, aggregated over members: total rows visited divided
    // by total waves. Below twice the vector width a wave cannot fill two
    // tiles and the ragged tail dominates; this is the clause that keeps
    // random-permutation member families off this path.
    decision.mean_wave_size =
        static_cast<double>(input.shape.total_units) /
        static_cast<double>(input.shape.total_waves);
    // Integer form of `mean_wave >= (multiple / denominator) * width`. A zero
    // denominator waives the clause outright: the int16 gate prices the same
    // geometry against a different alternative kernel and carries the whole
    // decision in the padding ceiling below.
    if (input.mean_wave_denominator != 0 &&
        saturating_multiply(input.shape.total_units,
                            input.mean_wave_denominator) <
            saturating_multiply(
                saturating_multiply(input.mean_wave_width_multiple,
                                    input.vector_width),
                input.shape.total_waves)) {
        decision.decline_reason = kNodeLaneMeanWaveReason;
        return decision;
    }

    // The 256-bit f32 object's row-length ceiling (kNodeLaneAvx2MeanRowDegree
    // Ceiling): past it an eight-row half no longer keeps its posterior lines
    // in L1 between the two passes, and the edge-as-lane row wins.
    if (input.mean_row_degree_ceiling != 0 &&
        input.shape.total_edges >
            saturating_multiply(input.mean_row_degree_ceiling,
                                input.shape.total_units)) {
        decision.decline_reason = kNodeLaneRowDegreeReason;
        return decision;
    }

    // Post-degree-sort lane padding: padded lane slots per real edge. This is
    // the cost model: a round touches every slot, padded or real.
    decision.lane_padding =
        static_cast<double>(input.shape.total_padded_lanes) /
        static_cast<double>(input.shape.total_edges);
    // Integer form of `padding <= numerator / denominator`.
    if (input.padding_ceiling_denominator != 0 &&
        saturating_multiply(input.shape.total_padded_lanes,
                            input.padding_ceiling_denominator) >
            saturating_multiply(input.shape.total_edges,
                                input.padding_ceiling_numerator)) {
        decision.decline_reason = kNodeLanePaddingReason;
        return decision;
    }

    decision.adopt = true;
    return decision;
}

// ---------------------------------------------------------------------------
// The FLOAT64 batch-one node-as-lane object (the width-8 twin)
// ---------------------------------------------------------------------------
//
// The f32 object's driver family at width 8, member for member: the layouts
// come from the same precision-independent tiler, the schedules (sequential
// shrinking-cutoff and member-parallel member pace) are the same schedules,
// and the kernel is the vocabulary port in
// serial_ensemble_nodelane_avx512_f64.cpp. One object answers this route;
// there is no AVX2 sibling: at four lanes a layout has twice the slots, and
// a round is bound by its memory operations, so the AVX2 f64 batch-one route
// is the f64 edge-as-lane row.

bool horizontal_node_lane_f64_compiled() noexcept {
#if defined(LDPC_NODELANE_F64_OBJECT)
    return true;
#else
    return false;
#endif
}

bool horizontal_node_lane_f64_runtime_available() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    static const bool available =
        runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon);
    return available;
#elif defined(LDPC_NODELANE_F64_OBJECT)
    // The identical CPUID + XCR0 probe as the f32 object: AVX512F for the
    // arithmetic and opmasks, AVX512DQ for the _pd bitwise/mask forms.
    static const bool available = detail::runtime_has_avx512();
    return available;
#else
    return false;
#endif
}

size_t horizontal_node_lane_f64_vector_width() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return kHorizontalVectorWidthNeonF64;
#else
    return kHorizontalVectorWidthAvx512F64;
#endif
}

bool horizontal_node_lane_f64_width_available(int width) noexcept {
    if (width == static_cast<int>(horizontal_node_lane_f64_vector_width())) {
        return horizontal_node_lane_f64_compiled() &&
               horizontal_node_lane_f64_runtime_available();
    }
    return false;
}

// The one place a width picks the f64 kernel; one width answers.
void run_horizontal_node_lane_round_f64(
    const HorizontalBatchInputF64& input,
    const detail::NodeLaneLayout& layout,
    const uint32_t* tile_syndrome,
    double* posterior,
    double* c2b,
    double* pass_one_posterior,
    bool initial_round) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width == static_cast<int>(kHorizontalVectorWidthNeonF64)) {
        if (initial_round) {
            detail::node_lane_iteration_initial_neon_f64(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_neon_f64(input, layout, tile_syndrome,
                                             posterior, c2b,
                                             pass_one_posterior);
        }
        return;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    if (layout.width ==
        static_cast<int>(kHorizontalVectorWidthAvx512F64)) {
        if (initial_round) {
            detail::node_lane_iteration_initial_avx512_f64(
                input, layout, tile_syndrome, posterior, c2b,
                pass_one_posterior);
        } else {
            detail::node_lane_iteration_avx512_f64(input, layout, tile_syndrome,
                                               posterior, c2b,
                                               pass_one_posterior);
        }
        return;
    }
#else
    (void)input;
    (void)layout;
    (void)tile_syndrome;
    (void)posterior;
    (void)c2b;
    (void)pass_one_posterior;
    (void)initial_round;
#endif
    LDPC_THROW(kNodeLaneNotCompiledReason);
}

// ---------------------------------------------------------------------------
// The three formats of one driver family
// ---------------------------------------------------------------------------
//
// What the f32, f64 and int16 node lanes do not share, and nothing more: the
// lane type `Value` of the caller's rows, the per-member working set `Slab`,
// which prepared width a compiled kernel strides by (and the refusal that
// names a mismatch), the capability question asked at that width, the object
// a report names (`kind`) and the round entry that runs it (`round`). Beside
// the record the drivers take `object...`, what the caller chose for this
// call: nothing for f64, whose round entry picks its object itself, and the
// cap's `use_avx2` for f32 and int16.

namespace detail {

struct NodeLaneF32 {
    using Value = float;
    using Slab = NodeLaneScratchF32;
    // Two x86 objects carry the family at this
    // precision, so the check is whether an object
    // strides by this width.
    static bool width_executes(int width) noexcept {
        return horizontal_node_lane_width_available(width);
    }
    static constexpr const char* kWidthReason =
        "the node-lane scratch was prepared for a vector width no compiled "
        "node-lane kernel executes";
    // The capability question is asked at the prepared width, because the two
    // f32 objects need different instruction sets and a machine can carry one
    // and not the other.
    static void require_runtime(int width) {
        if (!horizontal_node_lane_width_available(width)) {
            LDPC_THROW(kNodeLaneNoRuntimeReason);
        }
    }
    // Which object, decided once per call as at int16: the decoder's own
    // `backend=` cap meets the process cap the probes already carry.
    static bool select_object(bool avx512_permitted) noexcept {
        return horizontal_node_lane_uses_avx2(avx512_permitted);
    }
    // Two x86 objects answer this route, as at int16, so the report names
    // the one that ran.
    static HorizontalBackendKind kind(bool use_avx2) noexcept {
        return use_avx2 ? HorizontalBackendKind::Avx2NodeLane
                        : kNodeLaneKind;
    }
    // The width the layout was tiled at picks the kernel, in the one place
    // that mapping lives.
    static constexpr auto round = &run_horizontal_node_lane_round_f32;
};

// One object and one width answer at f64 (the zmm object, or NEON's), so its
// report keeps that object's kind; the refusal text is the f32 one.
struct NodeLaneF64 {
    using Value = double;
    using Slab = NodeLaneScratchF64;
    static bool width_executes(int width) noexcept {
        return horizontal_node_lane_f64_width_available(width);
    }
    static constexpr const char* kWidthReason = NodeLaneF32::kWidthReason;
    static void require_runtime(int width) {
        if (!horizontal_node_lane_f64_width_available(width)) {
            LDPC_THROW(kNodeLaneNoRuntimeReason);
        }
    }
    static HorizontalBackendKind kind() noexcept { return kNodeLaneKind; }
    static constexpr auto round = &run_horizontal_node_lane_round_f64;
};

// The INT16 batch-one node-as-lane object. Its posterior is staged as int32
// while c2b stays int16 (NodeLaneScratchI16), and the caller's own `backend=`
// cap picks between its two x86 objects, per call.
struct NodeLaneI16 {
    using Value = std::int16_t;
    using Slab = NodeLaneScratchI16;
    // One width answers at int16, and this checks it: the kernel's cost
    // is its memory work for each element, which a wider layout does not lower.
    // The width is the one this build's int16
    // objects stride by: sixteen on x86 (both ISAs' objects), eight on
    // AArch64.
    static bool width_executes(int width) noexcept {
        return width ==
               static_cast<int>(horizontal_node_lane_i16_vector_width());
    }
    static constexpr const char* kWidthReason =
        "the node-lane scratch was prepared for a different vector "
        "width than the compiled kernel";
    // Asked before the input instead, per object: select_object.
    static void require_runtime(int) noexcept {}
    // Which object, decided once per call and never inside the round loop.
    // `avx512_permitted` is the decoder's own `backend=` cap; the process cap
    // is already inside the probes.
    static bool select_object(bool avx512_permitted) {
        if (!horizontal_node_lane_i16_runtime_available()) {
            LDPC_THROW(kNodeLaneI16NoRuntimeReason);
        }
        const bool use_avx2 =
            horizontal_node_lane_i16_uses_avx2(avx512_permitted);
        if (use_avx2 && !horizontal_node_lane_i16_avx2_usable() &&
            !horizontal_node_lane_i16_neon_usable()) {
            LDPC_THROW(kNodeLaneI16NoRuntimeReason);
        }
        return use_avx2;
    }
    // The witness names the object that ran: a capped process
    // running the 256-bit int16 node lane must not report AVX-512. The
    // 128-bit object on AArch64.
    static HorizontalBackendKind kind(bool use_avx2) noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)
        (void)use_avx2;
        return HorizontalBackendKind::NeonNodeLane;
#else
        return use_avx2 ? HorizontalBackendKind::Avx2NodeLane
                        : HorizontalBackendKind::Avx512NodeLane;
#endif
    }
    static constexpr auto round = &run_horizontal_node_lane_round_i16;
};

}  // namespace detail

struct HorizontalNodeLaneScratchF32::Impl
    : detail::NodeLaneScratchImpl<detail::NodeLaneF32> {};

struct HorizontalNodeLaneScratchF64::Impl
    : detail::NodeLaneScratchImpl<detail::NodeLaneF64> {};

struct HorizontalNodeLaneScratchI16::Impl
    : detail::NodeLaneScratchImpl<detail::NodeLaneI16> {};

HorizontalNodeLaneScratchF32::HorizontalNodeLaneScratchF32()
    : impl_(std::make_unique<Impl>()) {}

HorizontalNodeLaneScratchF32::~HorizontalNodeLaneScratchF32() = default;

HorizontalNodeLaneScratchF32::HorizontalNodeLaneScratchF32(
    HorizontalNodeLaneScratchF32&&) noexcept = default;

HorizontalNodeLaneScratchF32& HorizontalNodeLaneScratchF32::operator=(
    HorizontalNodeLaneScratchF32&&) noexcept = default;

bool HorizontalNodeLaneScratchF32::prepared() const noexcept {
    return impl_ != nullptr && impl_->width != 0;
}

std::size_t HorizontalNodeLaneScratchF32::retained_bytes() const noexcept {
    return impl_ == nullptr ? 0 : node_lane_retained_bytes(*impl_);
}

NodeLaneOccupancy HorizontalNodeLaneScratchF32::occupancy() const noexcept {
    return impl_ == nullptr ? NodeLaneOccupancy{} : impl_->occupancy;
}

HorizontalNodeLaneScratchF64::HorizontalNodeLaneScratchF64()
    : impl_(std::make_unique<Impl>()) {}

HorizontalNodeLaneScratchF64::~HorizontalNodeLaneScratchF64() = default;

HorizontalNodeLaneScratchF64::HorizontalNodeLaneScratchF64(
    HorizontalNodeLaneScratchF64&&) noexcept = default;

HorizontalNodeLaneScratchF64& HorizontalNodeLaneScratchF64::operator=(
    HorizontalNodeLaneScratchF64&&) noexcept = default;

bool HorizontalNodeLaneScratchF64::prepared() const noexcept {
    return impl_ != nullptr && impl_->width != 0;
}

std::size_t HorizontalNodeLaneScratchF64::retained_bytes() const noexcept {
    return impl_ == nullptr ? 0 : node_lane_retained_bytes(*impl_);
}

NodeLaneOccupancy HorizontalNodeLaneScratchF64::occupancy() const noexcept {
    return impl_ == nullptr ? NodeLaneOccupancy{} : impl_->occupancy;
}

HorizontalNodeLaneScratchI16::HorizontalNodeLaneScratchI16()
    : impl_(std::make_unique<Impl>()) {}

HorizontalNodeLaneScratchI16::~HorizontalNodeLaneScratchI16() = default;

HorizontalNodeLaneScratchI16::HorizontalNodeLaneScratchI16(
    HorizontalNodeLaneScratchI16&&) noexcept = default;

HorizontalNodeLaneScratchI16& HorizontalNodeLaneScratchI16::operator=(
    HorizontalNodeLaneScratchI16&&) noexcept = default;

bool HorizontalNodeLaneScratchI16::prepared() const noexcept {
    return impl_ != nullptr && impl_->width != 0;
}

std::size_t HorizontalNodeLaneScratchI16::retained_bytes() const noexcept {
    return impl_ == nullptr ? 0 : node_lane_retained_bytes(*impl_);
}

NodeLaneOccupancy HorizontalNodeLaneScratchI16::occupancy() const noexcept {
    return impl_ == nullptr ? NodeLaneOccupancy{} : impl_->occupancy;
}

namespace {

// The helpers below are templates, instantiated only by the entry
// points of a format whose object this build compiles, so a build
// without any node-lane object (LDPC_DISABLE_SIMD, or a target
// without AVX and NEON objects: MSVC, clang-cl, non-AVX x86-64)
// defines nothing it then leaves unreferenced. The one plain
// function, the syndrome folder, is shared with the int8 entry
// point and is `[[maybe_unused]]` for the same builds.

// Every member's layout, the cohort's pooled wave shape and the sequential
// pair, sized off the largest layout. `scratch` is the public scratch's
// record, handed over by the entry point that may name it.
template <typename Value, typename Impl>
HorizontalNodeLaneShape prepare_node_lane_scratch(
    const HorizontalBatchInput<Value>& input,
    size_t vector_width,
    std::unique_ptr<Impl>& scratch) {
    if (vector_width < 1 || vector_width > 32) {
        LDPC_THROW("node-lane vector width must be in [1, 32]");
    }
    if (!scratch) {
        scratch = std::make_unique<Impl>();
    }
    auto& impl = *scratch;
    impl.width = static_cast<int>(vector_width);
    impl.check_count = input.check_count;
    impl.bit_count = input.bit_count;
    impl.edge_count = input.edge_count;
    impl.member_count = input.member_count;
    impl.layouts.resize(static_cast<size_t>(input.member_count));
    impl.shape = HorizontalNodeLaneShape{};
    impl.occupancy = NodeLaneOccupancy{};
    // A re-prepare changes the shape, so the member-parallel slabs built for
    // the previous one are dropped.
    impl.member_buffers.clear();
    impl.member_converged.clear();
    impl.member_rounds.clear();

    size_t max_slots = 0;
    size_t max_tile_slots = 0;
    // Every wave of every member, pooled, so the minimum and the median are
    // those of the whole cohort.
    std::vector<int> pooled_wave_units;
    for (int member = 0; member < input.member_count; ++member) {
        const int* order =
            input.check_count == 0
                ? nullptr
                : input.member_orders +
                      static_cast<size_t>(member) *
                          input.member_order_stride;
        auto& layout = impl.layouts[static_cast<size_t>(member)];
        detail::build_node_lane_layout(
            input, order, static_cast<int>(vector_width), layout);
        impl.occupancy.add(detail::node_lane_layout_occupancy(layout));
        impl.shape.total_waves +=
            static_cast<size_t>(layout.wave_count);
        impl.shape.total_padded_lanes +=
            static_cast<size_t>(layout.slot_count) * vector_width;
        impl.shape.total_edges +=
            static_cast<size_t>(input.edge_count);
        impl.shape.total_units +=
            static_cast<size_t>(input.check_count);
        pooled_wave_units.insert(pooled_wave_units.end(),
                                 layout.wave_units.begin(),
                                 layout.wave_units.end());
        max_slots = std::max(
            max_slots, static_cast<size_t>(layout.slot_count));
        max_tile_slots = std::max(
            max_tile_slots, static_cast<size_t>(layout.max_tile_slots));
    }
    detail::summarise_wave_units(pooled_wave_units, impl.shape);
    impl.buffers.posterior.assign(
        static_cast<size_t>(input.bit_count), {});
    impl.buffers.c2b.assign(max_slots * vector_width, {});
    impl.buffers.pass_one_posterior.assign(
        max_tile_slots * vector_width, {});
    size_t max_tiles = 0;
    for (const auto& layout : impl.layouts) {
        max_tiles =
            std::max(max_tiles, static_cast<size_t>(layout.tile_count));
    }
    impl.buffers.tile_syndrome.assign(max_tiles, 0U);
    return impl.shape;
}

// The input half of the shared run-time guards: the call's shape. The owner
// (SerialScheduleEnsemble) checked everything else where it entered: the
// options, the graph, the channel and the member orders at construction, the
// syndrome at its public entry.
template <typename Value>
void check_node_lane_run_input(const HorizontalBatchInput<Value>& input) {
    if (input.shot_count != 1) {
        LDPC_THROW(kNodeLaneNotBatchOneReason);
    }
}

// One member's tile-major syndrome lane masks. stage_node_lane_prior
// puts the channel prior into the posterior, at the call site, before the
// zero-syndrome answer.
//
// Shared by every node lane, the int8 one included: the fold reads the layout
// and the syndrome and writes lane masks, none of which carries a message
// type, so every object calls this
// one definition.
//
// The c2b slab is not cleared here, and clearing it is not needed anywhere:
// the first iteration (`node_lane_iteration_initial_avx512_f32` and
// its siblings) substitutes zero for every slot, and writes every
// active lane of every slot of every tile it visits before
// the next iteration reads any of them. An inactive lane is blended out of the minimum,
// masked out of the parity, and never stored or scattered, so whatever the
// slab holds there (a previous member's message, or the allocation's zero)
// is not observable.
[[maybe_unused]] void seed_node_lane_tile_syndrome(const detail::NodeLaneLayout& layout,
                                  const uint8_t* syndrome,
                                  size_t width,
                                  uint32_t* tile_syndrome) {
    for (int tile = 0; tile < layout.tile_count; ++tile) {
        uint32_t mask = 0;
        for (size_t lane = 0; lane < width; ++lane) {
            const int row = layout.tile_row[
                static_cast<size_t>(tile) * width + lane];
            if (row >= 0 && syndrome[static_cast<size_t>(row)] != 0) {
                mask |= uint32_t{1} << lane;
            }
        }
        tile_syndrome[static_cast<size_t>(tile)] = mask;
    }
}

// The prior enters a member's posterior as a copy where the posterior is the
// lane type (f32, f64), and through the staging widen at int16: the quantised
// prior is int16 and the iteration addresses the posterior with a dword gather, so
// this copy is the one place the two widths meet outside the kernel.
template <typename Value, typename Posterior>
void stage_node_lane_prior(const HorizontalBatchInput<Value>& input,
                           Posterior* posterior) {
    if constexpr (std::is_same_v<Value, Posterior>) {
        if (input.bit_count != 0) {
            std::copy_n(input.channel_llrs, input.bit_count, posterior);
        }
    } else {
        // The bound and the source are read once: a store through the int32
        // posterior may alias `input`'s int fields, so a loop reading them
        // through the reference reloads them per element and never vectorises.
        const int bit_count = input.bit_count;
        const Value* const llrs = input.channel_llrs;
        for (int bit = 0; bit < bit_count; ++bit) {
            posterior[static_cast<size_t>(bit)] =
                static_cast<Posterior>(llrs[static_cast<size_t>(bit)]);
        }
    }
}

// ...and leaves it as a copy, or through the narrowing export at int16, which
// is exact: every staged value went through the symmetric repair and is inside
// the int16 range. The row is in the message format either way.
template <typename Posterior, typename Value>
void publish_node_lane_posterior(const Posterior* posterior,
                                 int bit_count,
                                 Value* row) {
    if constexpr (std::is_same_v<Value, Posterior>) {
        std::copy_n(posterior, bit_count, row);
    } else {
        for (int bit = 0; bit < bit_count; ++bit) {
            row[static_cast<size_t>(bit)] =
                static_cast<Value>(posterior[static_cast<size_t>(bit)]);
        }
    }
}

// The round-minimum fold (HorizontalBatchOutput::history_rows): member 0 or
// 1's plane takes round `round`'s posterior, which the member did not
// converge in; round one copies, every later round keeps `P < h ? P : h`
// (core/llr_history.hpp's rule, the held value winning a tie and an
// unordered pair). The int16 lane stages its posterior int32-valued inside
// the int16 range, so the value narrows exactly (as the publication does)
// and the plane holds codes.
template <typename Posterior, typename Value>
void fold_node_lane_history(const HorizontalBatchOutput<Value>& output,
                            int member,
                            int round,
                            const Posterior* posterior,
                            int bit_count) {
    if constexpr (std::is_floating_point_v<Value> ||
                  std::is_same_v<Value, std::int16_t>) {
        if (output.history_rows == nullptr || member > 1) {
            return;
        }
        detail::fold_history_row(
            output.history_rows +
                static_cast<size_t>(member) * static_cast<size_t>(bit_count),
            posterior, static_cast<size_t>(bit_count), round == 1);
    }
}

// A zero-syndrome shot's per-member publication, shared by both node-lane
// entry points: no round runs, every member publishes the channel prior and
// converges at iteration zero. The dense row is live output here (unlike the
// cross-shot backends' zero rule) because a node-lane decode never ran the
// scalar member decoders and last_posterior_llrs() is republished from it. At
// int16 it is the quantised prior, which is what "the member's posterior at
// iteration zero" means in that format.
template <typename Value>
void publish_zero_syndrome_member(const HorizontalBatchInput<Value>& input,
                                  HorizontalBatchOutput<Value>& output,
                                  int member) {
    const size_t state = output.state_index(0, member, input.member_count);
    const size_t bit_base =
        output.bit_index(0, member, input.member_count, input.bit_count);
    if (input.bit_count != 0) {
        std::copy_n(input.channel_llrs, input.bit_count,
                    output.posterior_llrs.begin() +
                        static_cast<std::ptrdiff_t>(bit_base));
    }
    output.iterations[state] = 0;
    output.converged[state] = 1;
}

// The batch-one member-sequential entry of every format: member-major, with a
// running complete-round cutoff (the public declarations hold the contract).
template <typename Format, typename Impl, typename... Object>
HorizontalBatchReport run_node_lane_sequential(
    const HorizontalBatchInput<typename Format::Value>& input,
    HorizontalBatchOutput<typename Format::Value>& output,
    std::unique_ptr<Impl>& scratch,
    Object... object) {
    check_node_lane_run_input(input);
    if (!scratch || scratch->width == 0) {
        LDPC_THROW("the node-lane scratch was not prepared");
    }
    auto& impl = *scratch;
    impl.require_prepared_for(input);
    Format::require_runtime(impl.width);
    const size_t width = static_cast<size_t>(impl.width);

    output.resize(1, input.member_count, input.bit_count);

    HorizontalBatchReport report;
    report.selected_backend = Format::kind(object...);
    report.selected_vector_width = impl.width;
    // The node-lane object is a batch-one latency path with no worker
    // partition at all; the answer is one worker.
    report.effective_workers = 1;

    const uint8_t* const syndrome =
        input.check_count == 0 ? nullptr : input.syndromes;
    // The shared predicate, at the only shot this batch-one path
    // has: shot 0's `syndromes + 0 * stride` is exactly the pointer above.
    // It reads the caller's classification when there is one, so a composed
    // ensemble call classifies its shot once.
    const bool zero = detail::shot_uses_zero_shortcut(input, 0);
    if (input.collect_statistics) {
        if (zero) {
            ++report.zero_syndrome_fastpath_shots;
        } else {
            ++report.adopted_shots;
        }
    }

    auto* const posterior = impl.buffers.posterior.data();
    auto* const c2b = impl.buffers.c2b.data();
    uint32_t* const tile_syndrome = impl.buffers.tile_syndrome.data();

    std::vector<int> earliest_rounds;
    earliest_rounds.reserve(
        static_cast<size_t>(input.correction_limit));
    int cutoff_round = input.max_iterations;

    // Member processing order, exactly as the scalar backend and the span
    // stream walk it: `member_slot` walks positions, `member` is the true id
    // (every output index stays keyed by the member). nullptr is identity. Not
    // inert here: `cutoff_round` shrinks as members converge, so visit order
    // decides which member sees which budget (held by
    // tests/cpp/member_visit_order.cpp).
    for (int member_slot = 0; member_slot < input.member_count;
         ++member_slot) {
        const int member =
            input.member_processing_order == nullptr
                ? member_slot
                : input.member_processing_order[
                      static_cast<size_t>(member_slot)];
        const size_t state =
            output.state_index(0, member, input.member_count);
        const size_t bit_base =
            output.bit_index(0, member, input.member_count,
                             input.bit_count);
        stage_node_lane_prior(input, posterior);

        if (zero) {
            publish_zero_syndrome_member(input, output, member);
            continue;
        }

        const auto& layout = impl.layouts[static_cast<size_t>(member)];
        seed_node_lane_tile_syndrome(layout, syndrome, width, tile_syndrome);

        bool converged = false;
        int iterations = 0;
        for (int iteration = 0; iteration < cutoff_round; ++iteration) {
            // Round one is the member's first visit of every edge, so
            // it substitutes the c2b block; every later
            // round reads what round one wrote. Two call sites, each with a
            // constant `initial_round`, so the compiler may specialise the
            // round entry at each one.
            if (iteration == 0) {
                Format::round(input, layout, tile_syndrome, posterior, c2b,
                              impl.buffers.pass_one_posterior.data(), true,
                              object...);
            } else {
                Format::round(input, layout, tile_syndrome, posterior, c2b,
                              impl.buffers.pass_one_posterior.data(), false,
                              object...);
            }
            iterations = iteration + 1;
            if (input.collect_statistics) {
                ++report.active_lane_iterations;
                report.tile_iterations +=
                    static_cast<uint64_t>(layout.tile_count);
            }
            // An int16 posterior is staged int32-valued in the int16 range,
            // and `value <= 0` is the same decision at both widths.
            if (detail::syndrome_satisfied(
                    input, syndrome, posterior)) {
                converged = true;
                detail::admit_convergence_round(
                    iterations, input.correction_limit,
                    earliest_rounds);
                if (earliest_rounds.size() ==
                    static_cast<size_t>(input.correction_limit)) {
                    cutoff_round = earliest_rounds.back();
                }
                break;
            }
            if (output.secs_posteriors &&
                iterations == ensemble_detail::secs_round(input.max_iterations)) {
                ensemble_detail::secs_snapshot(
                    output.secs_posteriors + size_t(member) * size_t(input.bit_count), posterior,
                    size_t(input.bit_count));
            }
            fold_node_lane_history(output, member, iterations, posterior,
                                   input.bit_count);
        }
        if (input.collect_statistics) {
            report.dense_tiles +=
                static_cast<uint64_t>(layout.tile_count);
        }

        publish_node_lane_posterior(
            posterior, input.bit_count,
            output.posterior_llrs.data() + bit_base);
        output.iterations[state] = iterations;
        output.converged[state] = converged ? 1U : 0U;
    }
    return report;
}

// The member-parallel node-as-lane sibling: same kernel, layouts and
// per-member arithmetic; the whole difference is the schedule. The sequential
// entry is member-major with a shrinking `cutoff_round`, which needs a total
// order over members and one posterior/c2b pair (exactly what concurrent
// members cannot have), so this one runs the member pace of the float member
// team (ldpc::detail::MemberPace, no team barrier): a member starts round i
// once every running member has finished round i - 1 and stops once K
// members have proved by round i, so every member runs exactly the rounds of
// a complete-round team. Under kScheduleArrival on a team of two or more the
// members race instead: the first K proofs are the candidates, returned in
// `arrival_admitted`. Each member's posterior row is published by the worker
// that ran it, before the join, once the team's one barrier has settled
// whether any member failed. The canonical cutoff is an order statistic, so
// the ensemble's published answer is identical under both schedules; the raw
// per-member state is not (a member the sequential schedule ran to its own
// convergence stops at the team's round here, publishing fewer `iterations`
// and `converged = 0`), so a raw comparison needs a complete-round reference
// (tests/cpp/serial_ensemble_kernels.cpp, at every
// precision).
// `input.member_processing_order` is inert; `input.thread_count` is this entry's
// worker request, capped at the member count; a team the cap narrowed runs under
// runtime::TeamCorePlacement.
template <typename Format, typename Impl, typename... Object>
HorizontalBatchReport run_node_lane_parallel(
    const HorizontalBatchInput<typename Format::Value>& input,
    HorizontalBatchOutput<typename Format::Value>& output,
    std::unique_ptr<Impl>& scratch,
    Object... object) {
    check_node_lane_run_input(input);
    if (!scratch || scratch->width == 0) {
        LDPC_THROW("the node-lane scratch was not prepared");
    }
    auto& impl = *scratch;
    impl.require_prepared_for(input);
    Format::require_runtime(impl.width);
    const size_t width = static_cast<size_t>(impl.width);
    const int member_count = input.member_count;
#ifdef _OPENMP
    // Zero means one worker, exactly as it does on every sibling ABI.
    const int worker_count =
        std::min(input.thread_count <= 0 ? 1 : input.thread_count,
                 member_count);
#else
    // A build with no OpenMP has no team to give: one worker runs every
    // member on the member pace, which does not race at that width, and the
    // report says so.
    const int worker_count = 1;
#endif

    output.resize(1, member_count, input.bit_count);

    HorizontalBatchReport report;
    report.selected_backend = Format::kind(object...);
    report.selected_vector_width = impl.width;
    // The partition record, and the field that distinguishes this route from
    // the single-worker one. The resolved request, `min(requested threads,
    // member_count)`, is the answer for a shot that enters no region at all
    // (the zero syndrome below); every shot that runs a round overwrites it
    // with the width the runtime actually granted: see granted_workers.
    report.effective_workers = worker_count;

    const uint8_t* const syndrome =
        input.check_count == 0 ? nullptr : input.syndromes;
    const bool zero = detail::shot_uses_zero_shortcut(input, 0);
    if (input.collect_statistics) {
        if (zero) {
            ++report.zero_syndrome_fastpath_shots;
        } else {
            ++report.adopted_shots;
        }
    }

    impl.ensure_member_buffers(worker_count);

    if (zero) {
        // Serial: M copies of one bit_count row.
        for (int member = 0; member < member_count; ++member) {
            publish_zero_syndrome_member(input, output, member);
        }
        return report;
    }

    uint8_t* const member_converged = impl.member_converged.data();
    int* const member_rounds = impl.member_rounds.data();
    std::fill_n(member_converged, static_cast<size_t>(member_count),
                uint8_t{0});
    std::fill_n(member_rounds, static_cast<size_t>(member_count), 0);
    // Every slot: worker_exceptions is grow-only
    // across team sizes, so a T = 8 call that parked an exception would leave
    // that exception object alive (unreachable by the rethrow loop below,
    // which only walks this call's workers) until some later call happened
    // to be at least that wide. Releasing all of them is one pass over at
    // most `member_count` slots, per call and not per shot.
    for (auto& parked : impl.worker_exceptions) {
        parked = nullptr;
    }
    const int max_iterations = input.max_iterations;
    // The member pace, on the stack: the cohort is at most the member cap, and
    // no shot allocates.
    constexpr size_t kPaceSlots = ensemble_detail::MemberMask128::kCapacity;
    if (static_cast<size_t>(member_count) > kPaceSlots) {
        LDPC_THROW("the node-lane member team is wider than the member cap");
    }
    const bool arrival =
        (input.schedule_flags & kScheduleArrival) != 0U && worker_count > 1;
    ldpc::detail::MemberPace<kPaceSlots> pace(member_count,
                                              input.correction_limit, arrival);
    // The width the runtime granted. `num_threads` is a request: with
    // OMP_DYNAMIC on, or under an OMP_THREAD_LIMIT the request
    // exceeds, libgomp staffs the region more narrowly. The schedule is
    // correct either way (each worker takes its slice of the members by
    // the width that arrives, and every per-worker slot the runtime did not
    // staff keeps its identity value), but a report that published the
    // request would overstate the partition on exactly the runs where a reader
    // needs the truth. Written by worker zero and read after the join, which
    // is the region's own synchronisation point. The verification build below
    // creates its team by hand, so it is granted what it asked for.
    int granted_workers = worker_count;

    // One member's seed and one member's round, as lambdas so the OpenMP team
    // and the LDPC_TSAN_STD_THREADS evidence team run the identical body. A
    // member round can throw, and an exception escaping an OpenMP structured
    // block terminates the process, so each worker parks its own and keeps
    // reaching every collective construct.
    const auto seed_member = [&](size_t worker, int member) {
        const size_t id = static_cast<size_t>(member);
        try {
            auto& slab = impl.member_buffers[id];
            stage_node_lane_prior(input, slab.posterior.data());
            seed_node_lane_tile_syndrome(impl.layouts[id], syndrome, width,
                                         slab.tile_syndrome.data());
        } catch (...) {
            impl.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
    };
    // Returns whether this round converged the member.
    const auto run_member_iteration = [&](size_t worker, int member, int round) {
        const size_t id = static_cast<size_t>(member);
        if (impl.worker_exceptions[worker]) {
            return false;
        }
        try {
            auto& slab = impl.member_buffers[id];
            // Every member starts at the team's round one, so `round == 1` is
            // exactly the member's first visit of every edge: the round
            // that substitutes the c2b block. Each member
            // owns its own slab here, so the branch is on the team's round.
            Format::round(input, impl.layouts[id], slab.tile_syndrome.data(),
                          slab.posterior.data(), slab.c2b.data(),
                          slab.pass_one_posterior.data(), round == 1,
                          object...);
            member_rounds[id] = round;
            if (detail::syndrome_satisfied(
                    input, syndrome, slab.posterior.data())) {
                member_converged[id] = 1;
                return true;
            }
            if (output.secs_posteriors &&
                       round == ensemble_detail::secs_round(input.max_iterations)) {
                ensemble_detail::secs_snapshot(
                    output.secs_posteriors + id * size_t(input.bit_count), slab.posterior.data(),
                    size_t(input.bit_count));
            }
            // The member's own worker: no other writer touches its plane.
            fold_node_lane_history(output, member, round,
                                   slab.posterior.data(), input.bit_count);
        } catch (...) {
            impl.worker_exceptions[worker] = std::current_exception();
            pace.failed.store(true, std::memory_order_release);
        }
        return false;
    };
    // Each member's row is published by the worker that ran it, inside the
    // team, from its own cache: the same rows and bytes the serial publication
    // after the join would write. A team that parked an exception publishes
    // none (the rethrow below leaves the block as it was).
    const auto publish_member = [&](int member) {
        const size_t id = static_cast<size_t>(member);
        publish_node_lane_posterior(
            impl.member_buffers[id].posterior.data(), input.bit_count,
            output.posterior_llrs.data() +
                output.bit_index(0, member, member_count, input.bit_count));
    };

#if defined(LDPC_TSAN_STD_THREADS)
    // Verification-only build: uninstrumented libgomp exposes neither its
    // barrier nor its join semantics to ThreadSanitizer, so the identical
    // member body runs through std::thread and std::barrier. The one
    // difference is the partition (contiguous worker ranges),
    // immaterial to what is probed and published. Never
    // defined in production.
    {
        std::barrier end_barrier(worker_count);
        const auto run_worker = [&](int worker_id) {
            const size_t worker = static_cast<size_t>(worker_id);
            const int begin = member_count * worker_id / worker_count;
            const int end = member_count * (worker_id + 1) / worker_count;
            std::array<int, kPaceSlots> mine;
            int owned = 0;
            for (int member = begin; member < end; ++member) {
                mine[static_cast<size_t>(owned++)] = member;
                seed_member(worker, member);
            }
            pace.run_members(mine.data(), owned, max_iterations,
                             [&](int member, int iteration) {
                                 return run_member_iteration(worker, member,
                                                     iteration + 1);
                             });
            end_barrier.arrive_and_wait();
            const bool failed = pace.failed.load(std::memory_order_acquire);
            for (int member = begin; member < end && !failed; ++member) {
                publish_member(member);
            }
        };
        // This hand-built team is granted what it asked for.
        pace.join(worker_count);
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(worker_count));
        for (int worker_id = 0; worker_id < worker_count; ++worker_id) {
            threads.emplace_back([&, worker_id] { run_worker(worker_id); });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
    }
#else
    // Each worker seeds and advances its own contiguous slice of members.
    const auto team_body = [&](int id, const ensemble_detail::TeamSync& team) {
        const auto worker = static_cast<size_t>(id);
        if (worker == 0) granted_workers = team.width;
        pace.join(team.width);
        std::array<int, kPaceSlots> mine;
        int owned = 0;
        const auto [first, last] = team.slice(member_count, id);
        for (int member = first; member < last; ++member) {
            mine[static_cast<size_t>(owned++)] = member;
            seed_member(worker, member);
        }
        pace.run_members(mine.data(), owned, max_iterations,
                         [&](int member, int iteration) {
                             return run_member_iteration(worker, member,
                                                 iteration + 1);
                         });
        // The one barrier of the shot: every member has stopped, so the
        // failure flag is final and the team publishes every row or none.
        team.barrier();
        if (!pace.failed.load(std::memory_order_acquire)) {
            for (int k = 0; k < owned; ++k) {
                publish_member(mine[static_cast<size_t>(k)]);
            }
        }
    };
    ensemble_detail::run_member_team(worker_count, input.thread_count, team_body);
#endif  // LDPC_TSAN_STD_THREADS

    // The partition record is the partition that ran, published before the
    // rethrow so a shot that threw still says how wide the team was.
    report.effective_workers = granted_workers;

    for (int index = 0; index < worker_count; ++index) {
        if (impl.worker_exceptions[static_cast<size_t>(index)]) {
            std::rethrow_exception(
                impl.worker_exceptions[static_cast<size_t>(index)]);
        }
    }

    // The race's candidates, for the owner's finaliser.
    report.arrival_raced = pace.racing();
    for (int member = 0; report.arrival_raced && member < member_count;
         ++member) {
        if (pace.admitted[static_cast<size_t>(member)] != 0U) {
            report.arrival_admitted.set(static_cast<size_t>(member));
        }
    }

    // The rows were published inside the team; the states and the counters
    // are serial and in member order, so the dense block, the counters and
    // the service-second sum are the same bytes for every team size.
    for (int member = 0; member < member_count; ++member) {
        const size_t id = static_cast<size_t>(member);
        const size_t state = output.state_index(0, member, member_count);
        output.iterations[state] = member_rounds[id];
        output.converged[state] = member_converged[id];
        if (input.collect_statistics) {
            const uint64_t tiles =
                static_cast<uint64_t>(impl.layouts[id].tile_count);
            report.dense_tiles += tiles;
            report.tile_iterations +=
                tiles * static_cast<uint64_t>(member_rounds[id]);
            report.active_lane_iterations +=
                static_cast<uint64_t>(member_rounds[id]);
        }
    }
    return report;
}

}  // namespace

HorizontalNodeLaneShape horizontal_node_lane_prepare_f32(
    const HorizontalBatchInputF32& input,
    size_t vector_width,
    HorizontalNodeLaneScratchF32& scratch) {
    return prepare_node_lane_scratch(input, vector_width, scratch.impl_);
}

HorizontalNodeLaneShape horizontal_node_lane_prepare_f64(
    const HorizontalBatchInputF64& input,
    size_t vector_width,
    HorizontalNodeLaneScratchF64& scratch) {
    return prepare_node_lane_scratch(input, vector_width, scratch.impl_);
}

HorizontalNodeLaneShape horizontal_node_lane_prepare_i16(
    const HorizontalBatchInputI16& input,
    size_t vector_width,
    HorizontalNodeLaneScratchI16& scratch) {
    return prepare_node_lane_scratch(input, vector_width, scratch.impl_);
}

// The six batch entries: each resolves the zero-syndrome shortcut, refuses by
// its own reason where this build compiles none of its format's objects, and
// otherwise runs the family's body at its format. f32 and int16 choose their
// object first.
HorizontalBatchReport run_horizontal_batch_node_lane_f32(
    const HorizontalBatchInputF32& source_input,
    HorizontalBatchOutputF32& output,
    HorizontalNodeLaneScratchF32& scratch,
    bool avx512_permitted) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_F32_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    (void)avx512_permitted;
    LDPC_THROW(kNodeLaneNotCompiledReason);
#else
    return run_node_lane_sequential<detail::NodeLaneF32>(
        input, output, scratch.impl_,
        detail::NodeLaneF32::select_object(avx512_permitted));
#endif
}

HorizontalBatchReport run_horizontal_batch_node_lane_parallel_f32(
    const HorizontalBatchInputF32& source_input,
    HorizontalBatchOutputF32& output,
    HorizontalNodeLaneScratchF32& scratch,
    bool avx512_permitted) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_F32_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    (void)avx512_permitted;
    LDPC_THROW(kNodeLaneNotCompiledReason);
#else
    return run_node_lane_parallel<detail::NodeLaneF32>(
        input, output, scratch.impl_,
        detail::NodeLaneF32::select_object(avx512_permitted));
#endif
}

HorizontalBatchReport run_horizontal_batch_node_lane_f64(
    const HorizontalBatchInputF64& source_input,
    HorizontalBatchOutputF64& output,
    HorizontalNodeLaneScratchF64& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_F64_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW(kNodeLaneNotCompiledReason);
#else
    return run_node_lane_sequential<detail::NodeLaneF64>(input, output,
                                                         scratch.impl_);
#endif
}

HorizontalBatchReport run_horizontal_batch_node_lane_parallel_f64(
    const HorizontalBatchInputF64& source_input,
    HorizontalBatchOutputF64& output,
    HorizontalNodeLaneScratchF64& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_F64_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW(kNodeLaneNotCompiledReason);
#else
    return run_node_lane_parallel<detail::NodeLaneF64>(input, output,
                                                       scratch.impl_);
#endif
}

HorizontalBatchReport run_horizontal_batch_node_lane_i16(
    const HorizontalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    HorizontalNodeLaneScratchI16& scratch,
    bool avx512_permitted) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_I16_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    (void)avx512_permitted;
    LDPC_THROW(kNodeLaneI16NotCompiledReason);
#else
    return run_node_lane_sequential<detail::NodeLaneI16>(
        input, output, scratch.impl_,
        detail::NodeLaneI16::select_object(avx512_permitted));
#endif
}

HorizontalBatchReport run_horizontal_batch_node_lane_parallel_i16(
    const HorizontalBatchInputI16& source_input,
    HorizontalBatchOutputI16& output,
    HorizontalNodeLaneScratchI16& scratch,
    bool avx512_permitted) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if !defined(LDPC_NODELANE_I16_OBJECT)
    (void)input;
    (void)output;
    (void)scratch;
    (void)avx512_permitted;
    LDPC_THROW(kNodeLaneI16NotCompiledReason);
#else
    return run_node_lane_parallel<detail::NodeLaneI16>(
        input, output, scratch.impl_,
        detail::NodeLaneI16::select_object(avx512_permitted));
#endif
}

#include "serial_ensemble_nodelane_i8_driver.inc"

}  // namespace ldpc::ensemble_simd
