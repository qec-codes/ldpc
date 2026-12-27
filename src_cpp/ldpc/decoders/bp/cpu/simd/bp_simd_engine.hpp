// bp_simd_engine.hpp
//
// The engine behind BpSimdDecoder<T>: one call decodes a stream of syndromes of
// one matrix with min-sum BP, one shot in each vector lane. A lane takes the
// next shot as soon as its own has converged or run out of iterations.
//
// This header holds the arguments of a call (EngineArgs), the scalar code and
// the dispatcher. The scalar code defines the result; three vector backends
// reproduce it: simd_executor_avx512.cpp, simd_executor_avx2.cpp (both chosen
// at run time, if the build has them and the CPU can run them) and
// simd_executor_neon.cpp (always present on AArch64).
//
// - All backends must do the same arithmetic, so that a result does not depend
//   on which one ran.
// - A float shot equals BpDecoder<T>'s serial-horizontal min-sum bit for bit at
//   default transform settings. The sign of a message is negative for v <= 0.
// - An integer message is llr * 2^frac_bits, rounded and saturated to
//   +-mag_max. Sums saturate and never wrap, so no headroom for the degree is
//   needed. A mag_max below the type's maximum imitates narrower storage
//   (`quant_mag_bits`).

#ifndef LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_ENGINE_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_ENGINE_HPP

#include "../../../../runtime/backend_registry.hpp"
#include "../../shared/bp_numerics.hpp"
#include "../../shared/bp_row_cache.hpp"
#include "../../shared/bp_row_value_cache.hpp"
#include "../support/decision_parity.hpp"
#include "horizontal_edge.hpp"
#include "vertical_sweeps.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace ldpc {
namespace bpsimd {

// Reusable, ISA-neutral storage for one inter-frame engine invocation.
//
// The vector kernels place their hot streams at deterministic
// 4 KiB-relative offsets (see bp_simd_kernels.inc).  Keeping the owner here,
// outside every ISA translation unit, makes the allocation visible to the
// decoder/worker pool and lets a warm worker reuse it without either a
// thread_local allocation or an ISA-shaped public type.  `ensure()` has the
// strong exception guarantee: a failed growth leaves the previous allocation
// and its accounting untouched.  Copies arrive empty, matching the decoder
// scratch/pool-clone rule; moves transfer ownership.
class InterframeWorkspace {
public:
    InterframeWorkspace() noexcept = default;
    ~InterframeWorkspace();

    InterframeWorkspace(const InterframeWorkspace&) noexcept {}
    InterframeWorkspace& operator=(const InterframeWorkspace&) noexcept;
    InterframeWorkspace(InterframeWorkspace&& other) noexcept;
    InterframeWorkspace& operator=(InterframeWorkspace&& other) noexcept;

    void ensure(std::size_t required_bytes);

    unsigned char* data() noexcept { return data_; }
    const unsigned char* data() const noexcept { return data_; }
    std::size_t retained_bytes() const noexcept { return capacity_; }
    std::uint64_t growth_count() const noexcept { return growth_count_; }

private:
    void release() noexcept;

    unsigned char* data_ = nullptr;
    std::size_t capacity_ = 0;
    std::uint64_t growth_count_ = 0;
};

// Plans the deterministic page-relative stream layout shared by the
// pre-sizing code and the ISA kernels. `offsets` may be null when only the
// total allocation size is needed. The function lives in
// simd_executor_dispatch.cpp so
// an ISA-flagged TU cannot publish a specialised COMDAT under a baseline
// symbol name.
std::size_t interframe_stream_layout(const std::size_t* stream_bytes,
                                     std::size_t stream_count,
                                     std::size_t* offsets) noexcept;

// ---------------------------------------------------------------------------
// Quantisation helpers
// ---------------------------------------------------------------------------

template <typename T>
struct LaneTraits {
    static constexpr bool is_int = std::is_integral_v<T>;
    // Widest intermediate used by the scalar reference for saturating ops.
    using Wide = std::conditional_t<is_int, int64_t, T>;
    // Largest magnitude representable without breaking abs()/negate symmetry.
    // int32 reserves headroom (+-2^24) because it has no saturating vector
    // add; the engine clamps after every plain add/sub instead.
    static constexpr T type_mag_max() {
        if constexpr (std::is_same_v<T, int8_t>) return 127;
        else if constexpr (std::is_same_v<T, int16_t>) return 32767;
        else if constexpr (std::is_same_v<T, int32_t>) return (int32_t{1} << 24);
        else return std::numeric_limits<T>::max();
    }
    // Two-minima initial value. Matches BpDecoder's serial-horizontal kernel
    // (numeric_limits::max()) for float; the saturated bound for integers.
    static constexpr T min_init(T mag_max) {
        if constexpr (is_int) return mag_max;
        else return std::numeric_limits<T>::max();
    }
    // The magnitude fold of the scalar references. Float lanes clear the
    // sign bit (std::fabs: -0 folds to +0), exactly as every vector object's
    // abs() (simd_lanes.hpp) and the maintained serial-horizontal
    // kernel's std::fabs do, so no -0 row minimum reaches a message. Integer
    // lanes have no signed zero, and their symmetric mag_max keeps -m
    // representable.
    static T magnitude(T m) {
        if constexpr (is_int) return m < T(0) ? static_cast<T>(-m) : m;
        else return std::fabs(m);
    }
    // Magnitude emitted on degree-1 rows: bp::degree_one_min_sum_magnitude,
    // which is FloatTraits<T>::max_llr() == 100 LLR, expressed in this lane's
    // format. For float that is the number itself; for an integer lane it is
    // that number quantised at `frac_bits` and saturated at `mag_max`, i.e.
    // exactly what quantize_llr() does to a channel prior of 100.
    //
    // A degree-1 row carries no other evidence than the check itself, so the
    // magnitude it emits is a statement about the code ("this bit is
    // pinned as hard as the min-sum rule ever pins anything");
    // returning the ceiling would make the degree-one posterior a
    // function of the Q-format. At int8 (frac_bits=1) the ceiling is below
    // the quantised bound, so the two rules coincide there.
    //
    // `frac_bits` is ignored for float lanes; the callers thread it from
    // EngineArgs exactly as they thread offset_q and norm_q15. An integer
    // lane's quantisation is a shift, because the bound is a whole number and
    // the fraction is never negative: single-shot kernels read this per
    // degree-one row, inside the iteration loop, where no float may appear.
    static T degree_one_mag(T mag_max, int frac_bits) {
        if constexpr (is_int) {
            constexpr long long bound = static_cast<long long>(bp::degree_one_min_sum_magnitude<double>());
            static_assert(static_cast<double>(bound) == bp::degree_one_min_sum_magnitude<double>());
            return static_cast<T>(std::min<long long>(bound << frac_bits, mag_max));
        } else {
            (void)frac_bits;
            return bp::degree_one_min_sum_magnitude<T>();
        }
    }
    // A float lane clips a row's two minima at the message bound
    // (bp_numerics.hpp) before forming its messages: the serial-vertical
    // sweeps by starting each row's running value from it; an integer lane's
    // format bounds its values already, so its bound is the type maximum and
    // the clip the identity.
    static T message_bound(int check_count) {
        if constexpr (is_int) {
            (void)check_count;
            return std::numeric_limits<T>::max();
        } else {
            return bp::message_bound<T>(check_count);
        }
    }
    static T clip_minimum(T magnitude, T bound) {
        return bp::clip_minimum(magnitude, bound);
    }
};

// Quantise one channel LLR (double) into lane type T with frac_bits
// fractional bits, saturating to +-mag_max. Floats pass through unscaled.
template <typename T>
static inline T quantize_llr(double llr, int frac_bits, T mag_max) {
    if constexpr (LaneTraits<T>::is_int) {
        assert(!std::isnan(llr));  // the channel boundary refuses NaN
        const double scaled = std::ldexp(llr, frac_bits);
        const double rounded = std::nearbyint(scaled);
        const double hi = static_cast<double>(mag_max);
        return static_cast<T>(std::max(-hi, std::min(hi, rounded)));
    } else {
        // A float prior loads under the prior bound (bp_numerics.hpp).
        (void)frac_bits;
        const double hi = std::min(static_cast<double>(mag_max),
                                   static_cast<double>(bp::prior_bound<T>()));
        return static_cast<T>(std::max(-hi, std::min(hi, llr)));
    }
}

// The normalised min-sum factor in this engine's Q0.15 representation, with
// zero as the identity sentinel (see EngineArgs::norm_q15). Adopted from
// ensemble_simd::fixed_point_normalization_q15; the difference is the return
// width (this engine carries an int32_t so the scalar reference can multiply
// without a cast) and that the caller, not this function, decides whether a
// factor that quantises away is fatal: a float lane applies `norm_f`
// directly and is unaffected by the Q0.15 grid.
//
// Returns 0 for the identity and for anything a float lane will handle
// itself; returns a value in [1, 32767] otherwise. `quantises_to_zero` is set
// when a positive factor below one rounds to no
// steps at all, which is the state an integer
// lane must refuse.
inline int32_t normalization_q15(double normalization,
                                 bool* quantises_to_zero = nullptr) {
    if (quantises_to_zero != nullptr) *quantises_to_zero = false;
    if (normalization == 1.0) return 0;
    const double scaled = std::nearbyint(std::ldexp(normalization, 15));
    if (!(scaled >= 1.0)) {  // also a NaN factor: no code
        if (quantises_to_zero != nullptr) *quantises_to_zero = true;
        return 0;
    }
    if (scaled > 32767.0) return 32767;
    return static_cast<int32_t>(scaled);
}

// Map a quantised posterior back to a float LLR (for soft-output handoff).
// Integer lanes multiply by the exact power of two 2^-frac_bits, built from
// its IEEE-754 exponent field: for every frac_bits the decoder admits
// (0..sizeof(T)*8-2) and every lane value (|v| < 2^31) the product is exact,
// so it equals std::ldexp(v, -frac_bits) bit for bit without a libm call on
// the per-column repair hand-off.
template <typename T>
inline double dequantize_llr(T value, int frac_bits) {
    if constexpr (LaneTraits<T>::is_int) {
        return static_cast<double>(value) *
               std::bit_cast<double>(
                   static_cast<std::uint64_t>(1023 - frac_bits) << 52);
    } else {
        (void)frac_bits;
        return static_cast<double>(value);
    }
}

// ---------------------------------------------------------------------------
// Engine arguments
// ---------------------------------------------------------------------------

// The round-level work witness an inter-frame engine can be asked for, and the
// three numbers the ensemble's own cross-shot driver already publishes under
// these names. It is opt-in through a pointer because that is what keeps
// a timed decode unchanged: a caller that wants no witness
// leaves the pointer null and every site below is one
// predictable null-compare per round against a word
// that stays hot in the frame. The ensemble's `collect_statistics` is what
// decides whether the pointer is handed over at all.
struct EngineTileMetrics {
    // Vector rounds executed, one per pass over the occupied lanes.
    uint64_t tile_iterations = 0;
    // Occupied lanes summed over those rounds, so the ratio against
    // `tile_iterations` is the mean occupancy.
    uint64_t active_lane_iterations = 0;
    // Lanes re-seeded with a further shot after one retired. The initial fill
    // starts a pass and is not counted as a refill, which is
    // the same boundary the float driver's own counter draws.
    uint64_t refill_events = 0;
};

template <typename T>
struct EngineArgs {
    // Graph (borrowed CSR views; row r spans csr_ptr[r]..csr_ptr[r+1]).
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    // Column (CSC) view: column c spans csc_ptr[c]..csc_ptr[c+1], with csc_ind
    // giving the row. The serial-vertical schedule walks it, and the streams on
    // rows find the checks of a decided bit by it. The scalar and one-shot
    // kernels on rows do not read it.
    const int* csc_ptr = nullptr;
    const int* csc_ind = nullptr;
    int check_count = 0;
    int bit_count = 0;
    int edge_count = 0;
    // Maximum number of CSR edges in one check row. Decoder owners compute
    // this once at configuration; test/raw callers may leave it at zero, in
    // which case the single-shot adapters derive it before sizing their
    // row-local pass-one/pass-two handoff scratch. This is a row
    // bound, never edge_count: the scratch is reused for every row.
    int max_row_degree = 0;
    // Maximum number of CSC entries in one bit column. Configured vertical
    // decoders compute this once beside the CSC construction; raw engine
    // callers may leave it at zero, in which case the vector adapter derives
    // it before sizing its two column-local streams. Like max_row_degree this
    // is a local bound, never edge_count.
    int max_col_degree = 0;
    // Quantised channel priors, one per bit.
    const T* llr_q = nullptr;
    // Whether a zero syndrome may be answered without a round. Original accepted
    // priors decide before quantisation can erase a weak negative value. A caller
    // that hands over a kernel_plan states it; without one it is read from llr_q.
    bool allow_zero_syndrome_shortcut = true;
    // Syndrome rows, `syndrome_stride` bytes apart; shot s reads row
    // syndromes + shot_ids[s] * syndrome_stride.
    //
    // When `syndromes_packed` is set the rows are little-endian bit-packed
    // (check r lives at byte r>>3, bit r&7, matching numpy's
    // packbits(bitorder='little')) and syndrome_stride counts packed bytes
    // (>= (check_count+7)/8). Layered, both flooding spellings and vertical
    // engines all consume this representation; repair expands only failed
    // rows at the solver boundary.
    const uint8_t* syndromes = nullptr;
    size_t syndrome_stride = 0;
    bool syndromes_packed = false;
    const int* shot_ids = nullptr;
    int shot_count = 0;
    // Optional validation-time zero/nonzero classification, indexed by the
    // original shot id (0 means the syndrome is all zero, 1 means nonzero).
    // Maintained flat batches already walk every byte to validate it, so they
    // hand that answer through and the native retirement prepass does not
    // scan the rows a second time. Direct-native callers may leave this null
    // and are classified on entry.
    const uint8_t* shot_is_nonzero = nullptr;
    // Optional caller-owned storage for compacting away shots retired by the
    // universal all-zero-syndrome shortcut. Production batch owners point
    // this at their existing bounded `shot_ids` vector, so the correctness
    // precheck adds no allocation and no retained data structure. The source
    // and destination may alias: forward compaction is explicitly supported.
    int* shot_id_scratch = nullptr;
    int shot_id_scratch_capacity = 0;
    // Iteration policy.
    int max_iterations = 0;
    int check_interval = 1;
    // A live per-shot round budget shared with concurrent tasks decoding the
    // same shots (the serial ensemble's asynchronous member cohort at the
    // int8 store; null where none is shared). Indexed by shot id like the
    // outputs. A lane whose completed-round count reaches the word retires
    // in that round exactly as it would if `max_iterations` were that value
    // (the same round, the same published count) and a lane that
    // converges reports its round through `publish_convergence`, which may
    // lower the word for the shot's other tasks. The word only ever falls,
    // and a value no round reaches (INT_MAX) means "not yet known".
    const std::atomic<int>* shot_cutoff = nullptr;
    void (*publish_convergence)(void* context, int shot, int round) = nullptr;
    void* cutoff_context = nullptr;
    // Quantised min-sum offset (0 disables; applied to the per-row exclude-
    // self constants exactly like offset min-sum).
    T offset_q = T(0);
    // Normalised min-sum factor in Q0.15 (norm_q15 = round(alpha * 32768)).
    //
    // Zero means identity, no multiply at all, the serial ensemble's
    // convention (bp/shared/bp_fixed_point.hpp's
    // FixedPointPlan::normalization_q15). Q0.15 spans [0, 32767/32768] and
    // cannot represent 1.0, so "no normalisation" is a state of its own;
    // zero is in-band for the int16 cast and out-of-band for the
    // arithmetic (32768 would wrap to -32768 and negate every magnitude). The
    // `scale()` overloads test for the sentinel.
    //
    // Applied to the per-row constants after the offset, via a rounding
    // fixed-point multiply; for float lanes the equivalent float factor
    // norm_f is used instead. Both engines dispatch to a transform-free code
    // path when offset_q == 0 and the factor is identity, so the defaults
    // cost nothing.
    int32_t norm_q15 = 0;
    double norm_f = 1.0;
    // Magnitude saturation bound; LaneTraits<T>::type_mag_max() for the
    // native mode, smaller under `quant_mag_bits` narrowing.
    T mag_max = LaneTraits<T>::type_mag_max();
    // STICKY posterior saturation, the default of an int8 BpSimdDecoder:
    // once |posterior| reaches the posterior ceiling it is frozen
    // there for the rest of the decode. Honoured by the layered and
    // the serial-vertical engine on the int8 lane; every other lane
    // and schedule ignores it. layered_scalar_impl.inc specifies it.
    bool sticky_posterior = false;
    // The wide posterior accumulator, for mixed precision:
    // messages and the check-to-bit store keep the narrow ceiling `mag_max`
    // while the posterior accumulator is clamped at this wider one. Zero means
    // "the same as mag_max", i.e. one ceiling for both. A wider one,
    // such as `mag_max * 8`, needs a container that can hold it, and nothing
    // else changes.
    T posterior_mag_max = T(0);
    // The lane's Q-format: stored value = round(llr * 2^frac_bits). Zero and
    // meaningless for the float lanes. The kernels need it because the
    // degree-one magnitude is an LLR bound that has to be expressed in this
    // format (see LaneTraits<T>::degree_one_mag); it is carried here
    // because every other quantisation constant on this
    // struct (offset_q, mag_max) is already resolved by the decoder.
    int frac_bits = 0;
    // Optional retained owner for the graph-shaped inter-frame vector state.
    // Decoder and pipeline worker pools pass one private workspace per worker;
    // raw callers may leave this null and get a transient per-call owner.
    // The pointed-to type is ISA-neutral: ISA-specific stream types and
    // offsets remain entirely inside their translation units.
    InterframeWorkspace* interframe_workspace = nullptr;
    // Outputs, indexed by shot id (not by position in shot_ids): hard
    // decisions (bit_count bytes per row), per-shot iterations, an optional
    // explicit convergence byte, and, when not null, the final quantised
    // posterior per bit.  The explicit byte is needed at a zero
    // iteration budget: an unconverged shot has run zero iterations, and
    // therefore cannot be represented by the signed-iteration
    // convention (`-0 == 0`).  `iters_out` keeps that convention at
    // positive budgets; owners that make a convergence
    // decision use `converged_out`.
    //
    // In logical-output mode the hard-decision row is projected natively:
    // each logical CSR row XORs the final bit decisions and only
    // logical_count bytes are written. No bit_count-byte correction row is
    // materialised. The logical matrix is a borrowed canonical CSR view over
    // the same bit vocabulary as the decoding PCM; its snapshot boundary has
    // already rejected duplicate coordinates.
    uint8_t* out = nullptr;
    size_t out_stride = 0;
    // False suppresses every hard-decision and logical row: `out` is
    // neither read nor written (leave it null with a zero stride),
    // while posteriors, status and convergence publish as usual. The
    // int8 ensemble reads member posteriors only and clears it.
    bool publish_hard = true;
    // The decoder's resolved kernel plan, borrowed. A configured
    // decoder points this at the plan its executor resolved once, so this
    // call's kernel is a band lookup and the decoder's own `backend=` cap
    // (baked into that plan) reaches the kernel it caps. Null means a raw-ABI
    // caller that configured none; the engine then resolves the request
    // itself.
    const runtime::RouteKernelPlan* kernel_plan = nullptr;
    // Validated immutable update orders, borrowed from configuration.
    // Null means identity. Only the scheduled axis is read: horizontal rows
    // or vertical columns; flooding ignores both. Scalar and cross-shot SIMD
    // share this traversal seam. Every message, syndrome, posterior and
    // logical index remains canonical, so no output remapping is required.
    // The edge rows of one shot use a custom row order too.
    const int* row_order = nullptr;
    const ColumnVisitPlan* col_visit = nullptr;
    // The rows of the matrix for the kernels that hold the edges of a row in
    // the lanes (edge_row_shots.inc), borrowed from the decoder. A call
    // without them builds them.
    const bp_simd::EdgeRows* edge_rows = nullptr;
    bool logical_output = false;
    int logical_count = 0;
    const int* logical_csr_ptr = nullptr;
    const int* logical_csr_ind = nullptr;
    // Composed decoders overwrite every failed BP row with the repair
    // solver's answer. When this is true a failed retirement therefore skips
    // output publication entirely (including the logical CSR fold), while
    // still publishing its iteration count and posterior. Bare BP leaves it
    // false because its unconverged hard decision is part of the public
    // result.
    bool publish_output_only_converged = false;
    int* iters_out = nullptr;
    uint8_t* converged_out = nullptr;
    // Optional exactness guard. A retiring floating shot clears its byte, and
    // run_native_detecting_exceptional sets it for every shot of a claim whose
    // arithmetic raised FE_INVALID or FE_OVERFLOW. Batch owners use
    // a bounded per-claim array: original shot `s` maps to
    // `exceptional_out[s - exceptional_index_base]`. Raw/single-shot callers
    // leave the base at zero. Every public floating native owner reruns a set
    // byte through maintained scalar BP before publishing it.
    uint8_t* exceptional_out = nullptr;
    int exceptional_index_base = 0;
    T* posteriors_out = nullptr;
    size_t posterior_stride = 0;
    // When set, posterior rows are written only for shots that did not
    // converge. The pipelines read posteriors solely for BP failures, so
    // skipping converged rows cuts most of the posterior write traffic
    // without changing anything they observe.
    bool posteriors_only_failed = false;
    // The round-minimum history (decoders/core/llr_history.hpp). When
    // `history_out` is set and `history_lanes` holds at least
    // bit_count x W lanes of T (`history_lanes_capacity` values), the
    // cross-shot streams keep one plane per lane (the first completed round
    // of a shot copies its posterior, every later round keeps the signed
    // minimum, ties keeping the held value) folded into the round's decision
    // pass for every lane (a converging round is folded too and never read).
    // A shot that retires unconverged writes its plane to history_out's row
    // (indexed by shot id, `posterior_stride` apart) and sets
    // `history_written[shot - exceptional_index_base]`. An integer lane's
    // plane holds codes. The one-shot bodies (the edge rows and the scalar
    // references) keep it on the shot's own row instead
    // (history_fold_row), so every route of an integer owner writes it; a
    // floating owner recovers its plane on its scalar stage.
    T* history_out = nullptr;
    uint8_t* history_written = nullptr;
    T* history_lanes = nullptr;
    size_t history_lanes_capacity = 0;
    // Optional round-level work witness; null on every timed call. See
    // EngineTileMetrics above for what the three numbers mean and why the
    // channel is a pointer.
    EngineTileMetrics* tile_metrics = nullptr;
    // The min-sum clamp, float lanes: every emitted check-to-bit message is
    // saturated to [-min_sum_clamp, +min_sum_clamp] (bp::clamp_magnitude,
    // BpDecoder's `min_sum_clamp`); zero disables it. The kernels clamp the
    // row's two transformed magnitudes once per row, before the sign: the
    // clamp is symmetric, so that is the signed clamp bit for bit. A clamp
    // makes engine_has_transform() true, so the default instantiations carry
    // no clamp instruction. Integer lanes take their saturation from
    // `mag_max` and never read this field; their callers leave it zero.
    T min_sum_clamp = T(0);
    // The convergence test, BpDecoder's `check_syndrome`. False reproduces
    // should_check_syndrome() returning false on every iteration: no parity
    // test runs, every lane runs its whole round budget, and every shot that
    // reaches a lane retires unconverged at that budget (converged byte 0,
    // iterations == the budget). The all-zero-syndrome shortcut is the
    // decoder's shot-entry answer and is unaffected.
    bool check_syndrome = true;
};

// A lane's round budget this round: the call's `max_iterations`, lowered to
// the shot's live cutoff where one is shared. Read once per active lane per
// round; the word only falls, so a stale read can only delay a retirement to
// a later read, never retire a lane below the final cutoff.
template <typename T>
inline int lane_budget(const EngineArgs<T>& a, int shot) noexcept {
    if (a.shot_cutoff == nullptr) {
        return a.max_iterations;
    }
    return std::min(a.max_iterations,
                    a.shot_cutoff[shot].load(std::memory_order_acquire));
}

template <typename T>
inline void publish_decode_status(const EngineArgs<T>& a,
                                  int shot,
                                  bool converged,
                                  int iterations) noexcept {
    if (a.iters_out != nullptr) {
        a.iters_out[shot] = converged ? iterations : -iterations;
    }
    if (a.converged_out != nullptr) {
        a.converged_out[shot] = converged ? uint8_t{1} : uint8_t{0};
    }
}

// The round-minimum history on the one-shot bodies of an integer lane (the
// edge rows and the scalar references, which take one shot at a time): the
// shot's own history_out row is the plane. A floating owner keeps
// recovering its plane on its scalar stage, so these bodies keep none for it. Every completed round folds the posterior row
// in (the first copies, a later round keeps `P < h ? P : h`, the held value
// winning ties and unordered pairs as on the streams) and a shot that
// retires unconverged after at least one round sets its written flag; a
// converged shot's row is scratch the owner never reads. A wider working
// posterior (the int16 words of the int8 edge rows) narrows exactly: every
// posterior lies inside the lane's +-mag_max. static: folded
// inside the per-ISA translation units (see syndrome_bit_packed).
template <typename T>
static inline T* history_row(const EngineArgs<T>& a, int shot) noexcept {
    if constexpr (!LaneTraits<T>::is_int) {
        return nullptr;
    } else {
        return a.history_out == nullptr
                   ? nullptr
                   : a.history_out +
                         static_cast<size_t>(shot) * a.posterior_stride;
    }
}

template <typename T, typename P>
static inline void history_fold_row(T* LDPC_RESTRICT held,
                                    const P* LDPC_RESTRICT posterior,
                                    int bits, bool first) noexcept {
    if (first) {
        for (int b = 0; b < bits; ++b) {
            held[b] = static_cast<T>(posterior[b]);
        }
        return;
    }
    for (int b = 0; b < bits; ++b) {
        const T p = static_cast<T>(posterior[b]);
        held[b] = p < held[b] ? p : held[b];
    }
}

template <typename T>
static inline void history_retire(const EngineArgs<T>& a, int shot,
                                  bool converged, int iterations) noexcept {
    if (history_row(a, shot) != nullptr && a.history_written != nullptr &&
        !converged && iterations > 0) {
        a.history_written[shot - a.exceptional_index_base] = 1U;
    }
}

// Maintained flat-batch adoption is allowed to use the native engine only
// while the native floating-point recurrence stayed inside the finite domain
// in which its scalar and ISA implementations are byte-identical to the
// maintained authority. Every floating claim that asks for the byte runs
// under run_native_detecting_exceptional (native_batch_runner.hpp), whose
// FE_INVALID/FE_OVERFLOW probe marks every shot of a claim whose arithmetic
// left that domain. The priors are finite at the boundary, and the min-sum
// recurrence forms an infinity only by an overflow and a NaN only by an
// invalid operation, so a retiring shot publishes its byte clear and reads no
// posterior; the probe owns the verdict. Integer lanes have their own
// saturating arithmetic contract and never participate in maintained
// adoption.
template <typename T>
inline void clear_exceptional(const EngineArgs<T>& a, int shot) noexcept {
    if (a.exceptional_out != nullptr) {
        a.exceptional_out[shot - a.exceptional_index_base] = 0U;
    }
}

template <typename T>
inline void mark_exceptional(const EngineArgs<T>& a, int shot) noexcept {
    if (a.exceptional_out != nullptr) {
        a.exceptional_out[shot - a.exceptional_index_base] = 1U;
    }
}

template <typename T>
inline int output_count(const EngineArgs<T>& a) noexcept {
    return a.logical_output ? a.logical_count : a.bit_count;
}

template <typename T>
inline bool should_publish_output(const EngineArgs<T>& a,
                                  bool converged) noexcept {
    return a.publish_hard && (converged || !a.publish_output_only_converged);
}

// Resolve once outside shot/refill loops. The owner guard preserves the sign
// of pre-quantisation priors; raw ABI calls still inspect their actual channel.
template <typename T>
inline bool allows_zero_syndrome_shortcut(const EngineArgs<T>& args) noexcept {
    return args.allow_zero_syndrome_shortcut &&
        bp::allows_zero_syndrome_shortcut(args.llr_q, args.bit_count);
}

template <typename T>
// TU-local linkage keeps its out-of-line body behind that TU's dispatch.
static inline void publish_zero_decisions(const EngineArgs<T>& a, int shot) {
    if (!a.publish_hard) {
        return;
    }
    const int count = output_count(a);
    if (count == 0) {
        return;
    }
    uint8_t* const row =
        a.out + static_cast<size_t>(shot) * a.out_stride;
    std::fill(row, row + count, uint8_t{0});
}

// Scalar/single-shot publication. The decision callable returns one hard bit
// for a physical column. Keeping projection here, below every schedule, makes
// the no-full-N-output rule one
// engine contract.
template <typename T, typename Decision>
inline void publish_decisions(const EngineArgs<T>& a,
                              int shot,
                              bool converged,
                              Decision decision) {
    if (!should_publish_output(a, converged)) {
        return;
    }
    if (output_count(a) == 0) {
        return;
    }
    uint8_t* const row =
        a.out + static_cast<size_t>(shot) * a.out_stride;
    if (!a.logical_output) {
        for (int b = 0; b < a.bit_count; ++b) {
            row[b] = static_cast<uint8_t>(decision(b));
        }
        return;
    }
    for (int r = 0; r < a.logical_count; ++r) {
        uint8_t acc = 0;
        for (int k = a.logical_csr_ptr[r];
             k < a.logical_csr_ptr[r + 1]; ++k) {
            acc ^= static_cast<uint8_t>(decision(a.logical_csr_ind[k]));
        }
        row[r] = acc;
    }
}

// ---------------------------------------------------------------------------
// Scalar reference backend
// ---------------------------------------------------------------------------
// Semantics-defining implementation: every vector backend must
// match it exactly. Saturating helpers mirror the vector instructions used
// there.

template <typename T>
inline T sat_range(typename LaneTraits<T>::Wide v, T mag_max) {
    const auto hi = static_cast<typename LaneTraits<T>::Wide>(mag_max);
    if (v > hi) return static_cast<T>(hi);
    if (v < -hi) return static_cast<T>(-hi);
    return static_cast<T>(v);
}

// Rounding Q0.15 multiply on the scalar reference, matching AVX-512's
// _mm512_mulhrs_epi16 semantics for integer lanes; float lanes multiply by
// the float factor.
template <typename T>
inline T scale_mag(T mag, int32_t norm_q15, double norm_f) {
    if constexpr (LaneTraits<T>::is_int) {
        // norm_q15 == 0 is the identity sentinel, not a factor of zero. The
        // engine reaches here with the identity whenever an offset alone is
        // configured, because engine_has_transform() fires on either knob.
        if (norm_q15 == 0) return mag;
        const int64_t prod = static_cast<int64_t>(mag) * norm_q15;
        return static_cast<T>((prod + (int64_t{1} << 14)) >> 15);
    } else {
        (void)norm_q15;
        return static_cast<T>(mag * static_cast<T>(norm_f));
    }
}

// Little-endian packed-bit read; see EngineArgs::syndromes_packed.
// static: this helper is compiled into the AVX2 and AVX-512 translation
// units as well as the plain engine header. An ordinary `inline` here is
// one COMDAT symbol folded arbitrarily across per-ISA TUs, so a copy
// compiled for a wider ISA could run on a host without it (SIGILL).
// Internal linkage removes the hazard class.
static inline uint8_t syndrome_bit_packed(const uint8_t* row, int r) noexcept {
    const auto bit = static_cast<unsigned int>(r);
    return static_cast<uint8_t>(
        (static_cast<unsigned int>(row[bit >> 3U]) >> (bit & 7U)) & 1U
    );
}

// Per-shot syndrome pointer, unpacking into `synd_expand` when packed.
// Internal linkage preserves ISA isolation across translation units.
template <typename T>
static inline const uint8_t* shot_syndrome_row(
    const EngineArgs<T>& a, std::vector<uint8_t>& synd_expand,
    int shot) noexcept {
    const uint8_t* row =
        a.syndromes + static_cast<size_t>(shot) * a.syndrome_stride;
    if (!a.syndromes_packed) {
        return row;
    }
    for (int r = 0; r < a.check_count; ++r) {
        synd_expand[static_cast<size_t>(r)] = syndrome_bit_packed(row, r);
    }
    return synd_expand.data();
}

// The words in which edge_row_shots.inc holds a value of lane type T, and its
// arrays: two posteriors that change roles, the messages in the order of
// EdgeRows and one row.
template <typename T>
using EdgeRowWord = std::conditional_t<std::is_same_v<T, std::int8_t>, std::int16_t, T>;

template <typename Word>
struct EdgeRowArrays {
    std::vector<Word> posterior;
    std::vector<Word> previous;
    std::vector<Word> messages;
    std::vector<Word> scratch;
};

// Reusable buffers for the scalar backends. Callers that decode repeatedly
// (single-shot APIs) pass a persistent instance so the kernels allocate
// nothing per call; a null workspace falls back to per-call locals. Copies
// arrive empty so decoder objects that embed one stay cheap to clone.
//
// The scalar kernels keep dense per-edge message storage: the compressed
// row-pair form's per-edge flag reconstruction costs more ALU than the dense
// load it saves once the working set is cache-resident; compression pays for
// vector lanes and multi-worker cache capacity, not for a latency-bound scalar
// loop.
template <typename T>
struct ScalarWorkspace {
    EdgeRowArrays<EdgeRowWord<T>> edge;
    std::vector<T> dl;
    std::vector<T> dl_b;      // flooding's ping-pong partner
    std::vector<T> cb;        // dense per-edge check-to-bit messages
    std::vector<uint8_t> sign_scratch;
    std::vector<uint8_t> synd_expand;

    // Grows the workspace; defined once, in scalar_executor.cpp (see the note
    // after the class).
    void ensure(int bit_count, int check_count, int edge_count, bool packed);

    std::size_t retained_bytes() const noexcept {
        const auto of = [](const auto& v) noexcept {
            return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
        };
        return of(dl) + of(dl_b) + of(cb) + of(sign_scratch) + of(synd_expand) +
               of(edge.posterior) + of(edge.previous) + of(edge.messages) +
               of(edge.scratch);
    }
    // What a workspace can retain on a graph of this shape, whatever it ran.
    static std::size_t retained_byte_ceiling(std::size_t bits, std::size_t checks,
                                             std::size_t edges,
                                             std::size_t max_row) noexcept {
        // A row pads its edges with fewer than sixteen lanes.
        return 2 * (sizeof(EdgeRowWord<T>) * (2 * bits + edges + 15 * checks + max_row + 15) +
                    sizeof(T) * (2 * bits + edges) + edges + checks);
    }

    ScalarWorkspace() = default;
    ScalarWorkspace(const ScalarWorkspace&) noexcept {}
    ScalarWorkspace& operator=(const ScalarWorkspace&) noexcept {
        edge = {};
        dl.clear(); dl_b.clear(); cb.clear();
        sign_scratch.clear(); synd_expand.clear();
        return *this;
    }
    ScalarWorkspace(ScalarWorkspace&&) = default;
    ScalarWorkspace& operator=(ScalarWorkspace&&) = default;
};

// The one definition of `ensure` lives in scalar_executor.cpp, explicitly
// instantiated for every lane type, so that no object built for a wider
// instruction set emits a weak copy of it under a neutral name, which the linker
// could then keep for all (tools/lint/run_isa_comdat_gate.sh guards this).
// `degree_one_mag`, `scale_mag` and the wave folds are inlined into their callers
// even at -O1, so they need no pin.

template <typename T>
static inline int resolved_max_col_degree(const EngineArgs<T>& a) noexcept {
    if (a.max_col_degree > 0 || a.bit_count <= 0 || a.csc_ptr == nullptr) {
        return std::max(a.max_col_degree, 0);
    }
    int maximum = 0;
    for (int column = 0; column < a.bit_count; ++column) {
        maximum = std::max(
            maximum, a.csc_ptr[column + 1] - a.csc_ptr[column]);
    }
    return maximum;
}

template <typename T>
static inline int resolved_max_row_degree(const EngineArgs<T>& a) noexcept {
    int longest = std::max(a.max_row_degree, 0);
    for (int r = 0; a.max_row_degree <= 0 && r < a.check_count; ++r) {
        longest = std::max(longest, a.csr_ptr[r + 1] - a.csr_ptr[r]);
    }
    return longest;
}

// The serial-vertical iteration's view of a call (vertical_sweeps.hpp).
template <typename T>
static inline ColumnVisit column_visit(const EngineArgs<T>& a) noexcept {
    if (a.col_visit != nullptr) {
        return a.col_visit->view(a.check_count);
    }
    return {nullptr, a.csc_ptr, a.csc_ind, a.bit_count, a.check_count};
}

template <typename T>
static inline VerticalRule<T> vertical_rule(const EngineArgs<T>& a) noexcept {
    if constexpr (LaneTraits<T>::is_int) {
        return {a.mag_max, LaneTraits<T>::degree_one_mag(a.mag_max, a.frac_bits), a.offset_q, T(0),
                a.norm_q15, a.norm_f};
    } else {
        return {LaneTraits<T>::message_bound(a.check_count), LaneTraits<T>::degree_one_mag(a.mag_max, 0),
                a.offset_q, a.min_sum_clamp, 0, a.norm_f};
    }
}

#include "layered_scalar_impl.inc"

// ---------------------------------------------------------------------------
// Vector backends (simd_executor_avx2.cpp, _avx512.cpp and _neon.cpp) and dispatcher
// ---------------------------------------------------------------------------

// Public scalar entry point: transform-free instructions at the defaults.
// The offset/normalisation half selects the serial-vertical iteration's
// TRANSFORM instantiation: that iteration applies its clamp bound in both
// instantiations (the type maximum when no clamp is configured).
template <typename T>
inline bool engine_has_offset_or_normalization(const EngineArgs<T>& a) {
    if constexpr (LaneTraits<T>::is_int) {
        return a.offset_q > T(0) || a.norm_q15 != 0;
    } else {
        return a.offset_q > T(0) || a.norm_f != 1.0;
    }
}

// The horizontal and flooding engines' selector: a float clamp also selects
// their TRANSFORM instantiations, which form the row pair through the
// transform and the clamp; the default instantiations carry neither.
template <typename T>
inline bool engine_has_transform(const EngineArgs<T>& a) {
    if constexpr (LaneTraits<T>::is_int) {
        return engine_has_offset_or_normalization(a);
    } else {
        return engine_has_offset_or_normalization(a) ||
               a.min_sum_clamp > T(0);
    }
}

// The magnitude a degree-one row emits, in the lane's format: the stand-in
// (LaneTraits::degree_one_mag), transformed under TRANSFORM. Float lanes form
// it as the row method's degree-one half (bp::min_sum_row_pair in the direct
// transform order, clamp included), exactly as the scalar references do;
// integer lanes floor the offset and scale with the rounding Q0.15 multiply.
// static: evaluated inside the per-ISA translation units (see
// syndrome_bit_packed for the linkage reason).
template <bool TRANSFORM, typename T>
static inline T engine_degree_one_magnitude(const EngineArgs<T>& a) {
    T magnitude = LaneTraits<T>::degree_one_mag(a.mag_max, a.frac_bits);
    if constexpr (TRANSFORM) {
        if constexpr (LaneTraits<T>::is_int) {
            magnitude = std::max(static_cast<T>(magnitude - a.offset_q), T(0));
            magnitude = scale_mag<T>(magnitude, a.norm_q15, a.norm_f);
        } else {
            magnitude = bp::min_sum_row_pair<T, true>(
                            T(0), T(0), 1, a.offset_q,
                            static_cast<T>(a.norm_f), a.min_sum_clamp)
                            .on_min1;
        }
    }
    return magnitude;
}

template <typename T>
void layered_minsum_scalar(const EngineArgs<T>& a, ScalarWorkspace<T>* ws = nullptr) {
    ScalarWorkspace<T> local;
    ScalarWorkspace<T>& w = ws ? *ws : local;
    if (engine_has_transform(a)) {
        layered_minsum_scalar_impl<T, true>(a, w);
    } else {
        layered_minsum_scalar_impl<T, false>(a, w);
    }
}

#include "flooding_scalar_impl.inc"
#include "edge_row_shots.inc"

// ---------------------------------------------------------------------------
// Serial-vertical ("bitwise") inter-frame engine (all lane types)
// ---------------------------------------------------------------------------
// One iteration is vertical_sweeps.hpp, for one shot (scalar_executor.cpp) and
// for a lane a shot (bp_simd_kernels.inc). The decoder of one shot is
// serial_vertical_scalar.hpp, included below.

// Runtime backend selection. Which backends exist is a build-time question
// (CMake compiles a TU per ISA the compiler supports); which one runs is a
// property of the executing CPU, tested here. Both checks live in
// simd_executor_dispatch.cpp, which is compiled without ISA flags so it is safe to
// call on any host. Order is widest-first: AVX-512, then AVX2 (NEON on
// AArch64), then the portable scalar kernel. All decode identically; only
// how many shots are in flight differs.
bool avx512_runtime_available();
bool avx2_runtime_available();
bool neon_runtime_available();
// "avx512" | "avx2" | "neon" | "scalar": the widest direct-BP ISA object this build,
// this CPU and LDPC_SIMD_BACKEND admit. It is the ceiling, which is what the
// retained workspaces and the resident-byte pricing are sized against; which
// kernel a given call runs is the route-aware question below and can be
// narrower. Never wider: direct_engine_kernel() is resolved against the same
// availability, so a workspace sized here always covers the kernel that runs.
const char* active_simd_backend();

// The direct route's resolved plan. A decoder asks this once, at
// configuration, with everything the table reads except the shot count; the
// three shot bands come back resolved and call time is a band branch. Defined
// in simd_executor_dispatch.cpp beside the capability probes, so the shapes
// this build compiled for the direct route are stated once.
runtime::RouteKernelPlan direct_route_plan(
    const runtime::KernelRequest& request) noexcept;

// The unplanned fallback: a raw-ABI caller that configured no plan. Every use
// is counted, and the count is what the zero-per-call-policy gate reads:
// a configured decoder must never reach this function, so in production the
// counter is never even incremented.
runtime::SimdKernel direct_engine_kernel(
    const runtime::KernelRequest& request) noexcept;
std::uint64_t direct_engine_policy_invocations() noexcept;
// Vector register width in bytes of the backend active_simd_backend() names
// (64 for avx512, 32 for avx2, 16 for neon, 0 for scalar, whose engines keep one
// shot in flight). The batch driver derives W = bytes / sizeof(T)
// from this when sizing its shot blocks against the cache budget below.
size_t active_vector_bytes();

// The most bytes of messages, one vector an edge, that a stream of the row schedules keeps (row_iteration.hpp). With
// more it keeps a record of a few bits an edge. Messages take the fewest operations, but a round sweeps all of them, so
// they must stay close to a core. Vectors of 64 bytes read a record at little cost, through mask registers, and change
// to it sooner, first in flooding, which also sweeps two copies of the posteriors. Vectors of 16 bytes always keep
// messages.
static constexpr size_t row_message_limit(bool flooding, size_t vector_bytes) noexcept {
    if (vector_bytes == 64) {
        return size_t{flooding ? 1U : 4U} << 19;
    }
    return vector_bytes == 32 ? size_t{4} << 20 : std::numeric_limits<size_t>::max();
}
static constexpr bool row_stream_keeps_messages(bool flooding, int edge_count, size_t vector_bytes) noexcept {
    return static_cast<size_t>(std::max(edge_count, 0)) <= row_message_limit(flooding, vector_bytes) / vector_bytes;
}

// The streams of serial-horizontal and flooding (RowState and run_row_stream).
enum RowStream : size_t {
    kRowSums = 0,
    kRowBefore,
    kRowOnLeast,
    kRowOtherwise,
    kRowMessages,
    kRowKept,
    kRowSyndrome,
    kRowOdd,
    kRowDecisions,
    kRowStreamCount,
};

// Their bytes in vectors of `vector_bytes`, and where each starts. The arena of a worker is priced by the same call: at
// the width of the process, or at that of a narrower call (the int8 ensemble's). A scalar process holds no streams.
template <typename T>
static inline size_t row_stream_layout(int check_count, int bit_count, int edge_count, int max_row_degree,
                                       bool flooding, size_t vector_bytes = active_vector_bytes(),
                                       size_t* offsets = nullptr) noexcept {
    const size_t width = vector_bytes / sizeof(T);
    if (width == 0) {
        return 0;
    }
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const auto mul = [](size_t left, size_t right) noexcept {
        return left != 0 && right > kMax / left ? kMax : left * right;
    };
    const size_t checks = static_cast<size_t>(std::max(check_count, 0));
    const size_t bits = static_cast<size_t>(std::max(bit_count, 0));
    const size_t edges = static_cast<size_t>(std::max(edge_count, 0));
    const size_t mask_bytes = std::max<size_t>(1, (width + 7) / 8);
    const bool messages = row_stream_keeps_messages(flooding, edge_count, vector_bytes);
    const size_t record = messages ? 0 : vector_bytes;
    const size_t stream_bytes[kRowStreamCount] = {
        mul(bits, vector_bytes),
        flooding ? mul(bits, vector_bytes) : 0,
        mul(checks, record),
        mul(checks, record),
        mul(edges, messages ? vector_bytes : 2 * mask_bytes),
        mul(static_cast<size_t>(std::max(max_row_degree, 0)), record),
        mul(checks, mask_bytes),
        mul(checks, mask_bytes),
        mul(bits, mask_bytes),
    };
    return interframe_stream_layout(stream_bytes, kRowStreamCount, offsets);
}

// The streams of the serial-vertical engine (VerticalState): one slot an edge,
// one running value a row, and two spans of the largest column that every
// column reuses.
enum VerticalInterframeStream : size_t {
    kVerticalSlots = 0,
    kVerticalPosterior,
    kVerticalRunning,
    kVerticalSyndrome,
    kVerticalPartial,
    kVerticalSent,
    kVerticalDecision,
    kVerticalInterframeStreamCount,
};

template <typename T>
static inline size_t vertical_interframe_stream_layout(
    int check_count, int bit_count, int edge_count, int max_col_degree,
    size_t vector_bytes, size_t mask_bytes, size_t* offsets) noexcept {
    if (vector_bytes == 0 || mask_bytes == 0) {
        return 0;
    }
    const size_t width = vector_bytes / sizeof(T);
    if (width == 0) {
        return 0;
    }
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const auto mul = [](size_t left, size_t right) noexcept {
        return left != 0 && right > kMax / left ? kMax : left * right;
    };
    const size_t checks = static_cast<size_t>(std::max(check_count, 0));
    const size_t bits = static_cast<size_t>(std::max(bit_count, 0));
    const size_t edges = static_cast<size_t>(std::max(edge_count, 0));
    const size_t max_col =
        static_cast<size_t>(std::max(max_col_degree, 0));
    const size_t stream_bytes[kVerticalInterframeStreamCount] = {
        mul(edges, vector_bytes),          // slots[edge][lane]
        mul(bits, vector_bytes),           // posterior[bit][lane]
        mul(checks, vector_bytes),         // running[row][lane]
        mul(checks, mask_bytes),           // syndrome mask per row
        mul(max_col, vector_bytes),        // partial[column edge][lane]
        mul(max_col, vector_bytes),        // sent[column edge][lane]
        mul(bits, sizeof(std::uint64_t)),  // decision mask per bit
    };
    return interframe_stream_layout(
        stream_bytes, kVerticalInterframeStreamCount, offsets);
}

// Exact allocation request for the retained vertical engine on the backend
// this process will run. Scalar fallback is an owner decision: this
// calculator only prices the vector layout; `vector_bytes` as above.
template <typename T>
inline size_t vertical_interframe_workspace_bytes(
    int check_count, int bit_count, int edge_count, int max_col_degree,
    size_t vector_bytes = active_vector_bytes()) noexcept {
    if (vector_bytes == 0) {
        return 0;
    }
    const size_t width = vector_bytes / sizeof(T);
    if (width == 0) {
        return 0;
    }
    const size_t mask_bytes = std::max<size_t>(1, (width + 7) / 8);
    return vertical_interframe_stream_layout<T>(
        check_count, bit_count, edge_count, max_col_degree, vector_bytes,
        mask_bytes, nullptr);
}

}  // namespace bpsimd
}  // namespace ldpc

// EngineArgs and the publication helpers are in scope by now.
#include "serial_vertical_scalar.hpp"

namespace ldpc {
namespace bpsimd {

#if defined(LDPC_BP_SIMD_AVX512)
void serial_vertical_minsum_avx512(const EngineArgs<float>& a);
void serial_vertical_minsum_avx512(const EngineArgs<double>& a);
void serial_vertical_minsum_avx512(const EngineArgs<int16_t>& a);
void serial_vertical_minsum_avx512(const EngineArgs<int8_t>& a);
#endif
#if defined(LDPC_BP_SIMD_AVX2)
void serial_vertical_minsum_avx2(const EngineArgs<float>& a);
void serial_vertical_minsum_avx2(const EngineArgs<double>& a);
void serial_vertical_minsum_avx2(const EngineArgs<int16_t>& a);
void serial_vertical_minsum_avx2(const EngineArgs<int8_t>& a);
#endif
#if defined(LDPC_BP_SIMD_NEON)
void serial_vertical_minsum_neon(const EngineArgs<float>& a);
void serial_vertical_minsum_neon(const EngineArgs<double>& a);
void serial_vertical_minsum_neon(const EngineArgs<int16_t>& a);
void serial_vertical_minsum_neon(const EngineArgs<int8_t>& a);
#endif

// True when a compiled serial-vertical vector backend is runtime-available
// (see vertical_vector_path_active(const EngineArgs<T>&) below).
inline bool vertical_vector_backend_available() {
#if defined(LDPC_BP_SIMD_AVX512)
    if (avx512_runtime_available()) return true;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
    if (avx2_runtime_available()) return true;
#endif
#if defined(LDPC_BP_SIMD_NEON)
    if (neon_runtime_available()) return true;
#endif
    return false;
}

// The message store this engine instantiation carries, in the policy's
// vocabulary. A store is an input to selection and is never changed by it.
template <typename T>
constexpr runtime::KernelPrecision kernel_precision() noexcept {
    if constexpr (std::is_same_v<T, double>) {
        return runtime::KernelPrecision::F64;
    } else if constexpr (std::is_same_v<T, std::int16_t>) {
        return runtime::KernelPrecision::I16;
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        return runtime::KernelPrecision::I8;
    } else {
        return runtime::KernelPrecision::F32;
    }
}

// One engine call's shape. `threads`
// is 1 because an engine call is one worker's block: the batch driver has
// already divided the batch, so the supply question this block asks is its own
// shots against its own lane groups.
template <typename T>
inline runtime::KernelRequest engine_kernel_request(
    const EngineArgs<T>& a, runtime::KernelSchedule schedule) noexcept {
    runtime::KernelRequest request;
    request.precision = kernel_precision<T>();
    request.schedule = schedule;
    request.objective = a.shot_count == 1
                            ? runtime::KernelObjective::Latency
                            : runtime::KernelObjective::Throughput;
    request.shots = static_cast<size_t>(std::max(a.shot_count, 0));
    request.members = 1;
    request.max_check_degree =
        static_cast<size_t>(std::max(a.max_row_degree, 0));
    // A direct engine call uses a free permutation, never a colouring's
    // layers; the layered routes are the ensemble's and carry their own
    // geometry. Left at the struct's "not layered" default.
    return request;
}

// The whole of call-time selection. A configured decoder resolved
// the table once and left its three shot bands here, so this is two integer
// comparisons: no table walk, no CPUID, nothing per shot. The unplanned arm
// exists for raw-ABI callers only and is counted, so a gate can prove the
// configured routes never take it.
template <typename T>
inline runtime::SimdKernel engine_kernel(
    const EngineArgs<T>& a, runtime::KernelSchedule schedule) noexcept {
    if (a.kernel_plan != nullptr) {
        return a.kernel_plan
            ->for_shots(static_cast<size_t>(std::max(a.shot_count, 0)))
            .kernel;
    }
    return direct_engine_kernel(engine_kernel_request(a, schedule));
}

// Capability, not policy. Callers ask this of a shape template whose
// shot_count is not yet known (the retained-workspace pricing and the batch
// witness both do), so it answers "could the vector vertical object run at
// all": it can on every graph (no row degree limits a lane type) wherever a
// vector backend is available.
// Which kernel a call with a stated shot count actually enters is
// engine_kernel()'s question, and serial_vertical_minsum asks it.
template <typename T>
inline bool vertical_vector_path_active(const EngineArgs<T>&) {
    return vertical_vector_backend_available();
}

template <typename T>
inline void serial_vertical_minsum(const EngineArgs<T>& a) {
    if (a.shot_count <= 0) {
        return;
    }
    switch (engine_kernel(a, runtime::KernelSchedule::Vertical)) {
#if defined(LDPC_BP_SIMD_AVX512)
        case runtime::SimdKernel::Avx512_512:
        case runtime::SimdKernel::Avx512Vl_256:
            serial_vertical_minsum_avx512(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
        case runtime::SimdKernel::Avx2_256:
            serial_vertical_minsum_avx2(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_NEON)
        case runtime::SimdKernel::Neon_128:
            serial_vertical_minsum_neon(a);
            return;
#endif
        default:
            break;
    }
    serial_vertical_minsum_scalar(a);
}

// One serial-horizontal round of an int8 member of the ensemble, which owns the
// loop of the rounds: its K-th-convergence admission is an order statistic of one
// round across the members. The member has its own row-permuted graph. The
// posterior is int32 (`dl32`, one dword per bit, as neither x86 instruction set
// has an 8-bit gather), `cb` is int8 in memory, and `row_dl` caches the
// posteriors of one row, at least the widest row's degree rounded up to 16
// dwords. The two bools pick the compile-time arm. The result is that of
// layered_iteration_dense<int8_t, ...>.
struct RoundArgsI8 {
    const int* csr_ptr = nullptr;
    const int* csr_ind = nullptr;
    int check_count = 0;
    const uint8_t* synd = nullptr;  // one byte per check, 0/1
    int32_t* dl32 = nullptr;        // posterior, int32-staged, bit_count
    int8_t* cb = nullptr;           // check-to-bit messages, edge_count
    int8_t offset_q = 0;
    int32_t norm_q15 = 0;
    double norm_f = 1.0;
    int8_t mag_max = 127;
    int frac_bits = 1;
    int8_t post_max = 0;            // 0 = the message ceiling (shipped)
    int32_t* row_dl = nullptr;      // >= max row degree rounded up to 16
    bool transform = false;
    bool sticky = true;
    bool initial = false;           // the member's first round: cb unread
};

#if defined(LDPC_BP_SIMD_AVX512)
void layered_minsum_avx512(const EngineArgs<float>& a);
void layered_minsum_avx512(const EngineArgs<double>& a);
void layered_minsum_avx512(const EngineArgs<int16_t>& a);
void layered_minsum_avx512(const EngineArgs<int8_t>& a);
void single_scan_flooding_avx512(const EngineArgs<float>& a);
void single_scan_flooding_avx512(const EngineArgs<double>& a);
void single_scan_flooding_avx512(const EngineArgs<int16_t>& a);
void single_scan_flooding_avx512(const EngineArgs<int8_t>& a);

// The round of RoundArgsI8 with sixteen edges a register
// (layered_single_i8_avx512.hpp). It returns the number of rows that ran in
// vectors, for the caller's tally.
uint64_t layered_iteration_i8_avx512(const RoundArgsI8& a);
#endif

#if defined(LDPC_BP_SIMD_AVX2)
void layered_minsum_avx2(const EngineArgs<float>& a);
void layered_minsum_avx2(const EngineArgs<double>& a);
void layered_minsum_avx2(const EngineArgs<int16_t>& a);
void layered_minsum_avx2(const EngineArgs<int8_t>& a);
void single_scan_flooding_avx2(const EngineArgs<float>& a);
void single_scan_flooding_avx2(const EngineArgs<double>& a);
void single_scan_flooding_avx2(const EngineArgs<int16_t>& a);
void single_scan_flooding_avx2(const EngineArgs<int8_t>& a);

// The same round with eight edges a register (layered_single_i8_avx2.hpp).
uint64_t layered_iteration_i8_avx2(const RoundArgsI8& a);
#endif

#if defined(LDPC_BP_SIMD_NEON)
// The AArch64 cross-shot engines: the same bodies as the x86 ones at W = 4 x
// float, 2 x double, 8 x int16, 16 x int8 (simd_lanes_neon.hpp).
void layered_minsum_neon(const EngineArgs<float>& a);
void layered_minsum_neon(const EngineArgs<double>& a);
void layered_minsum_neon(const EngineArgs<int16_t>& a);
void layered_minsum_neon(const EngineArgs<int8_t>& a);
void single_scan_flooding_neon(const EngineArgs<float>& a);
void single_scan_flooding_neon(const EngineArgs<double>& a);
void single_scan_flooding_neon(const EngineArgs<int16_t>& a);
void single_scan_flooding_neon(const EngineArgs<int8_t>& a);

// The same round with sixteen edges a register (layered_single_i8_neon.hpp).
uint64_t layered_iteration_i8_neon(const RoundArgsI8& a);
#endif

// The batch-one flooding route (defined below, beside its selection).
template <typename T>
inline void single_scan_flooding_single_shot(const EngineArgs<T>& a,
                                             ScalarWorkspace<T>* ws);

template <typename T>
inline void single_scan_flooding(const EngineArgs<T>& a) {
    if (a.shot_count <= 0) {
        return;
    }
    // One shot runs on the edge rows or on the scalar kernel, never in one
    // lane of a cross-shot kernel, so a claim that compacted to one shot takes
    // that route whichever caller sent it.
    if (a.shot_count == 1) {
        single_scan_flooding_single_shot(
            a, static_cast<ScalarWorkspace<T>*>(nullptr));
        return;
    }
    switch (engine_kernel(a, runtime::KernelSchedule::SingleScan)) {
#if defined(LDPC_BP_SIMD_AVX512)
        case runtime::SimdKernel::Avx512_512:
        case runtime::SimdKernel::Avx512Vl_256:
            single_scan_flooding_avx512(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
        case runtime::SimdKernel::Avx2_256:
            single_scan_flooding_avx2(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_NEON)
        case runtime::SimdKernel::Neon_128:
            single_scan_flooding_neon(a);
            return;
#endif
        default:
            break;
    }
    single_scan_flooding_scalar(a);
}

template <typename T>
inline void layered_minsum(const EngineArgs<T>& a) {
    if (a.shot_count <= 0) {
        return;
    }
    switch (engine_kernel(a, runtime::KernelSchedule::Horizontal)) {
#if defined(LDPC_BP_SIMD_AVX512)
        case runtime::SimdKernel::Avx512_512:
        case runtime::SimdKernel::Avx512Vl_256:
            layered_minsum_avx512(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
        case runtime::SimdKernel::Avx2_256:
            layered_minsum_avx2(a);
            return;
#endif
#if defined(LDPC_BP_SIMD_NEON)
        case runtime::SimdKernel::Neon_128:
            layered_minsum_neon(a);
            return;
#endif
        default:
            break;
    }
    layered_minsum_scalar(a);
}

// The kernel of one shot (BpSimdDecoder::decode, and a batch too small for the
// cross-shot kernels). The direct engine has the AVX2 and the NEON one; the
// int8 members of the ensemble have an AVX-512 one too.
enum class LayeredSingleShotBackend : uint8_t { Scalar, Avx2, Avx512, Neon };

// The edge rows (edge_row_shots.inc) where the plan of the call names a vector
// kernel for one shot and this process may run them, and the scalar body
// otherwise. LDPC_SIMD_BACKEND caps both, so one binary runs the vector arms
// and the scalar arm that they must agree with. The edge rows take every option
// of the scalar body.
template <typename T>
inline LayeredSingleShotBackend select_single_shot_backend(
    const EngineArgs<T>& a, runtime::KernelSchedule schedule) noexcept {
    if (a.shot_count <= 0 || !bp_simd::horizontal_edge_runtime_available()) {
        return LayeredSingleShotBackend::Scalar;
    }
    bool vector;
    if (a.kernel_plan == nullptr) {
        vector = direct_engine_kernel(engine_kernel_request(a, schedule)) != runtime::SimdKernel::Scalar;
    } else if (schedule == runtime::KernelSchedule::SingleScan) {
        vector = a.kernel_plan->batch_one.family == runtime::SimdKernelFamily::FloodingRow;
    } else {
        vector = a.kernel_plan->batch_one.kernel != runtime::SimdKernel::Scalar;
    }
    if (!vector) {
        return LayeredSingleShotBackend::Scalar;
    }
    return bp_simd::horizontal_edge_backend() == runtime::CpuSimdBackend::Neon
               ? LayeredSingleShotBackend::Neon
               : LayeredSingleShotBackend::Avx2;
}

inline const char* layered_single_shot_backend_name(
    LayeredSingleShotBackend backend) noexcept {
    switch (backend) {
        case LayeredSingleShotBackend::Avx512:
            return "avx512";
        case LayeredSingleShotBackend::Avx2:
            return "avx2";
        case LayeredSingleShotBackend::Neon:
            return "neon";
        default:
            return "scalar";
    }
}

template <typename T>
inline void single_scan_flooding_single_shot(const EngineArgs<T>& a,
                                             ScalarWorkspace<T>* ws) {
    if (select_single_shot_backend(a, runtime::KernelSchedule::SingleScan) !=
        LayeredSingleShotBackend::Scalar) {
        ScalarWorkspace<T> local;
        edge_row_shots<T, true>(a, ws ? *ws : local);
        return;
    }
    single_scan_flooding_scalar(a, ws);
}

template <typename T>
inline void layered_minsum_single_shot(const EngineArgs<T>& a,
                                       ScalarWorkspace<T>* ws) {
    if (select_single_shot_backend(a, runtime::KernelSchedule::Horizontal) !=
        LayeredSingleShotBackend::Scalar) {
        ScalarWorkspace<T> local;
        edge_row_shots<T, false>(a, ws ? *ws : local);
        return;
    }
    layered_minsum_scalar(a, ws);
}

}  // namespace bpsimd
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_ENGINE_HPP
