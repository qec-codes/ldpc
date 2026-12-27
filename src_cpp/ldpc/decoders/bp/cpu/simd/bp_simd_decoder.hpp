// bp_simd_decoder.hpp
//
// BpSimdDecoder<T>, min-sum BP that decodes many shots at once, one in each
// vector lane, with int16 or int8 messages. It has all four schedules:
// serial-horizontal (the default), serial-vertical, flooding and single-scan
// flooding. Float messages are BpDecoder<T>'s, whose batches run the same engine.
//
// - The messages are saturating fixed point: value = llr * 2^frac_bits,
//   up to +-32767 or +-127, or a narrower bound with quant_mag_bits. No
//   headroom for the degree is needed.
// - int32_t has the static helpers of the quantisation report only and does not
//   decode.
// - A serial schedule runs in the canonical order unless an order is installed
//   (update_order_ for rows, column_visit_ for columns, for an ensemble of one
//   integer member).
// - decode() uses a kernel whose lanes are the edges of a row
//   (edge_row_shots.inc) where the plan names a vector kernel, and scalar code
//   elsewhere. single_shot_backend() tells which. All routes return
//   the same bytes.
//
// A batch streams shots through the lanes (bp_simd_engine.hpp) and is split
// over OpenMP workers. The definitions are in bp_simd_decoder.tpp.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_HPP

#include "../../../core/detail/canonical_syndrome.hpp"
#include "../../../../core/error.hpp"
#include "../../../../core/pcm.hpp"
#include "../../../core/batch_types.hpp"
#include "../../../core/channel_llr.hpp"
#include "../../../core/decode_request.hpp"
#include "../../../core/detail/batch_shot_failure.hpp"
#include "../../../core/detail/pool_rule.hpp"
#include "../../../core/detail/smt_worker_rule.hpp"
#include "../../bp_executor.hpp"
#include "../../shared/bp_enums.hpp"
#include "../../shared/bp_fixed_point.hpp"
#include "../../shared/bp_numerics.hpp"
#include "../../../../runtime/worker_pool.hpp"
#include "bp_simd_engine.hpp"
#include "native_batch_runner.hpp"
// The rank-preserving prior quantiser. It is engine-neutral (CSR + priors +
// frac_bits + ceiling -> codes), so the fixed-point lanes here use
// the one the serial ensemble's integer store uses.
#include "../../shared/bp_prior_rank.hpp"
// The configuration-time facts about those codes (the `quantization` readback).
#include "../../shared/quantization_report.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <memory>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {

namespace detail { struct WindowMatrixAccess; }

namespace detail {
struct DirectSimdBatchAccess;
// The owner seam of a one-member integer delegate (bp_simd_owner_access.hpp).
struct BpSimdOwnerAccess;
template <typename T, typename RepairPolicy>
class BpRepairPipeline;
}

template <typename T>
class BpSimdDecoder {
    friend struct detail::WindowMatrixAccess;
    // Graph ownership lives once in executor_.plan(): a shared immutable
    // PcmGraph containing the strict canonical CSR and its exact CSC. The
    // public constructor takes a snapshot, so native and Python
    // callers have the same value semantics and no binding-side lifetime hook
    // is part of decoder correctness.

public:
    // The lane's storage type, so binders and traits can discriminate on it
    // without re-deriving it from the class template argument.
    using lane_type = T;
    static_assert(bpsimd::LaneTraits<T>::is_int, "the lanes hold fixed-point values");

    // `schedule` selects the engine kernel: the layered default
    // (SerialHorizontalCheckwise), either flooding spelling, or
    // serial-vertical bitwise; anything else throws. The class
    // itself selects the inter-frame engine, so the plain schedule value is
    // unambiguous here. For integer lanes the flooding sign rule's tolerance
    // band is exactly 0 (integer epsilon), i.e. the v <= 0 rule with
    // saturating arithmetic; SerialVerticalBitwise runs on every lane type.
    BpSimdDecoder(const PCM& pcm,
                  const std::vector<double>& channel,
                  bool channel_is_llrs,
                  int max_iterations,
                  int frac_bits = kFracBitsFromSchedule,
                  double min_sum_offset = 0.0,
                  int syndrome_check_interval = 1,
                  int quant_mag_bits = 0,
                  double min_sum_normalization = 1.0,
                  BpSchedule schedule = kDefaultBpSchedule);

    // "Use the default for this lane and schedule." A
    // sentinel, because the int8 default is per-schedule
    // (see default_frac_bits(schedule) below) and the schedule is not known
    // where a keyword default is evaluated. Every explicit width is >= 0, so
    // the sentinel cannot collide with a caller's choice. It is the shared
    // omitted-fraction sentinel under this family's name.
    static constexpr int kFracBitsFromSchedule =
        ensemble_simd::kFractionalBitsFromContext;
    static constexpr int kMaxFractionalBits = static_cast<int>(sizeof(T)) * 8 - 2;

    // The lane's default Q-format. The fraction width sets two things:
    //   grid    = 2^-frac_bits
    //   ceiling = mag_max / 2^frac_bits, in LLR
    // A finer grid rounds less, a higher ceiling saturates fewer posteriors.
    // The numbers and their reasons are in bp_fixed_point.hpp; this is the
    // lane's default on its layered schedule.
    static constexpr int default_frac_bits() {
        return default_frac_bits(BpSchedule::SerialHorizontalCheckwise);
    }

    // The int8 default is per-schedule: Q6.1 on the layered schedule and Q5.2
    // on the serial-vertical one, each the format that keeps the int8 lane
    // inside its accuracy envelope against float32 on that schedule. The
    // vertical schedule's forward-chain accumulator tolerates the halved
    // ceiling (the chain restarts from the priors every iteration, so the
    // posterior never integrates past it the way the layered in-place store
    // does) and rewards the finer grid. Q6.1 remains one explicit keyword
    // away.
    // The int16 default is Q10.5 (ensemble_simd::kFixedPointInPlaceFracBits):
    // this lane's posterior is updated in place, and Q9.6's 512 LLR ceiling
    // saturates it on the shots BP fails on the BB codes.
    static constexpr int default_frac_bits(BpSchedule schedule) {
        if constexpr (std::is_same_v<T, std::int16_t>) {
            return ensemble_simd::kFixedPointInPlaceFracBits;
        } else {
            return ensemble_simd::default_fractional_bits(
                static_cast<int>(sizeof(T)) * 8, schedule);
        }
    }

    // A repair pipeline's fraction: the named count, else, at int8, the repair
    // lane's (ensemble_simd::FractionRole::RepairLane). The other lanes have
    // one default, which the constructor resolves.
    static constexpr int repair_frac_bits(int frac_bits, BpSchedule schedule) {
        return frac_bits == kFracBitsFromSchedule && std::is_same_v<T, std::int8_t>
                   ? ensemble_simd::default_fractional_bits(
                         8, schedule, ensemble_simd::FractionRole::RepairLane)
                   : frac_bits;
    }

    // -----------------------------------------------------------------------
    // Channel configuration
    // -----------------------------------------------------------------------

    void set_channel_probs(const std::vector<double>& probs) { set_channel(probs, false); }
    void set_channel_llrs(const std::vector<double>& llrs) { set_channel(llrs, true); }
    // As BpDecoder::update_llrs(); the quantiser then reads every prior.
    void update_llrs(std::span<const float> llrs) { set_channel_llrs(updated_llrs(llrs)); }
    void update_llrs(std::span<const double> llrs) { set_channel_llrs(updated_llrs(llrs)); }
    template <typename Source>
    std::vector<double> updated_llrs(std::span<const Source> llrs) const {
        return channel_detail::with_bounded_llrs(llr_master_, llrs, bp::prior_bound<double>());
    }

    // -----------------------------------------------------------------------
    // The configuration rules as free functions. The constructor and
    // set_channel run exactly these, and the bindings' `_quantization_report`
    // runs them without an owner, so a report computed there is the report
    // this lane would hold.
    // -----------------------------------------------------------------------

    // One channel entry as the lane's master prior: an LLR as given, or a
    // probability through the shared clamped conversion; finite or refused.
    static double channel_prior_llr(double channel, bool is_llrs);
    // The Q-format band.
    static void validate_fixed_point_format(int frac_bits, int quant_mag_bits);
    // The min-sum transform's float-side validity.
    static void validate_min_sum_transform(double min_sum_offset,
                                           double min_sum_normalization);
    // The message ceiling: the lane's type ceiling, narrowed by a non-zero
    // quant_mag_bits to +-(2^(quant_mag_bits-1) - 1).
    static T magnitude_ceiling(int quant_mag_bits) noexcept;
    // The offset in codes, refusing an offset that rounds to no step.
    static T offset_code(double min_sum_offset, int frac_bits, T mag_max);
    // The Q0.15 normalisation, refusing a factor that rounds to no step.
    static int32_t normalization_code(double min_sum_normalization);
    // The fixed-point prior path: the rank-preserving quantiser writes
    // `codes` and the report states what it did. The route kind and the
    // posterior ceiling are the caller's (Unmodelled and M here).
    // `rank_preserving = false` codes by nearest value instead (the
    // quantiser's own first pass), which no lane runs; the free
    // `_quantization_report` offers it for comparison.
    static quantization::QuantizationReport quantise_channel_priors(
        const PCM& pcm, const std::vector<double>& llrs, int frac_bits,
        T mag_max, T offset_q, int32_t norm_q15, std::vector<T>& codes,
        bool rank_preserving = true);
    // The route kind this lane's recurrence is: the int8 freeze, the
    // flooding recomputation, or the in-place serial store.
    static quantization::QuantizationRouteKind quantization_route_kind(
        BpSchedule schedule, bool sticky_posterior) noexcept;

    // -----------------------------------------------------------------------
    // Single-shot decode. Eligible shapes use an intra-shot SIMD row object
    // (single_shot_backend()); every other shape uses the scalar backend.
    // Both are identical to the corresponding batch row.
    // -----------------------------------------------------------------------

    const std::vector<uint8_t>& decode(const std::vector<uint8_t>& syndrome);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    // Dequantised posterior LLRs from the most recent decode() call.
    std::vector<double> decoding_llrs() const;

    bool last_converged() const noexcept { return last_converged_; }
    int last_iters() const noexcept { return iterations_run_; }
    int get_frac_bits() const noexcept { return frac_bits_; }
    // The channel priors as the kernel holds them. Exposed because the
    // rank-preserving quantiser's contract is a statement about these codes
    // and nothing else: a test that cannot read them can only infer the
    // rule from a decoding, which is exactly the kind of indirect gate that
    // passes on the empty set.
    const std::vector<T>& quantised_priors() const noexcept { return llr_q_; }
    // The configuration-time quantisation report of the codes above.
    // Recomputed by every set_channel_* and kept current by
    // set_posterior_mag_max (posterior ceiling) and set_sticky_posterior
    // (route kind). Nothing decodes from it.
    const quantization::QuantizationReport* quantization_report() const noexcept {
        return &quantization_report_;
    }

    // The ceiling of the posterior accumulator, at least that of the messages: a
    // wider one keeps the messages narrow while the posterior does not saturate
    // (RCQ, IEEE TCOM 2022; arXiv:2510.21600). Zero, the default, uses the
    // message ceiling. It is for the layered schedule and must fit the lane, so
    // 8-bit messages with a 16-bit posterior are an int16 decoder whose
    // `quant_mag_bits` is 8.
    T posterior_mag_max() const noexcept { return posterior_mag_max_; }
    void set_posterior_mag_max(long long ceiling) {
        if (ceiling != 0) {
            if (get_schedule() != BpSchedule::SerialHorizontalCheckwise) {
                LDPC_THROW(
                    "a wide posterior accumulator is implemented for the "
                    "layered (serial horizontal checkwise) schedule only");
            }
            if (ceiling < static_cast<long long>(mag_max_)) {
                LDPC_THROW(
                    "the posterior ceiling may not be narrower than the "
                    "message ceiling");
            }
            if (ceiling > static_cast<long long>(
                              bpsimd::LaneTraits<T>::type_mag_max())) {
                LDPC_THROW(
                    "the posterior ceiling does not fit this lane; a wider "
                    "accumulator needs a wider lane");
            }
        }
        posterior_mag_max_ = static_cast<T>(ceiling);
        refresh_quantization_route();
    }

    // Sticky posterior saturation: once |posterior| reaches the magnitude
    // ceiling it stays there, whatever later rows add. The int8 lane's default,
    // which brings a fine format's accuracy close to float's at no extra storage
    // and converges in fewer rounds; a caller may turn it off. It changes
    // decisions, so a lane or schedule without it refuses it, and an int8
    // decoder on such a schedule reports `false`.
    bool sticky_posterior() const noexcept { return sticky_posterior_; }
    void set_sticky_posterior(bool enabled) {
        if (enabled) {
            if constexpr (!std::is_same_v<T, std::int8_t>) {
                LDPC_THROW(
                    "sticky posterior saturation is implemented for the int8 "
                    "lane only");
            } else if (get_schedule() != BpSchedule::SerialHorizontalCheckwise &&
                       get_schedule() != BpSchedule::SerialVerticalBitwise) {
                LDPC_THROW(
                    "sticky posterior saturation is implemented for the "
                    "layered (serial horizontal checkwise) and serial-vertical "
                    "(bitwise) schedules only");
            }
        }
        sticky_posterior_ = enabled;
        refresh_quantization_route();
    }
    double get_min_sum_offset() const noexcept { return min_sum_offset_; }
    double get_min_sum_normalization() const noexcept {
        return min_sum_normalization_;
    }
    int get_max_iterations() const noexcept { return max_iterations_; }
    int get_syndrome_check_interval() const noexcept { return check_interval_; }
    int get_bit_count() const noexcept { return pcm_ ? pcm_->bit_count : 0; }
    int get_check_count() const noexcept { return pcm_ ? pcm_->check_count : 0; }
    double get_mag_limit() const noexcept {
        return bpsimd::dequantize_llr<T>(mag_max_, frac_bits_);
    }

    // The direct batch worker pool follows decoders/core/detail/pool_rule.hpp:
    // its hardware cap is frozen at construction, capacity only appends, and
    // each call activates min(cap, requested workers, shots). These witnesses
    // are independent of the SIMD backend/counters; they report
    // allocation lifecycle only and can never influence a decoding.
    int batch_worker_pool_size() const noexcept {
        return batch_workers_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return batch_workers_.active();
    }
    uint64_t batch_worker_pool_growth_count() const noexcept {
        return batch_workers_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept {
        return batch_workers_.cap();
    }
    size_t batch_worker_retained_bytes() const noexcept;
    size_t batch_worker_retained_byte_ceiling() const noexcept;

#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    // Verification-only fault seam: the focused C++ pool test instantiates
    // this header with the macro and proves worker exceptions reappear on the
    // calling thread. No library or Python target defines it.
    void set_batch_test_failure_shot(std::int64_t shot) noexcept {
        batch_test_failure_shot_ = shot;
        batch_test_failure_shots_.clear();
    }
    void set_batch_test_failure_shots(
        std::vector<std::int64_t> shots) noexcept {
        batch_test_failure_shot_ = -1;
        batch_test_failure_shots_ = std::move(shots);
    }
    int configured_max_row_degree() const noexcept {
        return executor_.plan().max_row_degree();
    }
    int configured_max_col_degree() const noexcept {
        return executor_.plan().max_col_degree();
    }
#endif

    // The backend of a batch decode on the serial-vertical
    // schedule: the kernel's ISA word (W lanes), or "scalar" (one
    // shot in flight) where no vector backend is available.
    //
    // They decode identically, so the word matters to a report
    // of throughput only. "n/a" on the other schedules.
    const char* vertical_backend() const;

    // What runs one shot, beside the backend word below: the lanes of a register
    // (zero where the scalar body runs) and why the scalar body runs (empty where
    // it does not). Both are read from the stored plan on demand; no decode path
    // reads or writes them.
    int single_shot_width() const;
    const char* single_shot_decline_reason() const;

    // Backend the most recent/future single-shot decode() route selects for
    // this schedule, lane type and matrix eligibility. Unlike the process-wide
    // capability probe this reports the decoder's actual route.
    const char* single_shot_backend() const;

    // The executor's stored kernel plan: the three shot bands every batch
    // engine call consults, with this decoder's `backend=` cap inside them.
    // Configuration state, read back before any decode.
    const runtime::RouteKernelPlan& prepared_kernel_plan() const noexcept {
        return executor_.kernel_plan();
    }
    // The plan that a batch of `shots` shots called with `num_threads` runs (BpExecutor::batch_plan).
    const runtime::RouteKernelPlan& prepared_batch_plan(std::size_t shots, int num_threads) const {
        const int threads =
            batch_workers_.target(shots, detail::one_worker_a_core(resolve_thread_count(num_threads)));
        return executor_.batch_plan(interframe_workspace_bytes(),
                                    bp_detail::native_batch_workers(
                                        shots, batch_block_size(shots, threads, logical_only_), threads));
    }
    BpSchedule schedule() const noexcept { return executor_.plan().schedule(); }

    // The sub-width route (runtime/call_shape.hpp): a batch that is one
    // claim and compacts to fewer engine shots than this decodes each shot on
    // the object decode() runs (the edge rows where they are
    // selected, the scalar engine otherwise) instead of idling cross-shot
    // lanes. Zero keeps every claim on the engine. Configuration state.
    std::size_t per_shot_crossover() const;
    // Whether a one-claim batch of `shots` engine shots takes that route.
    bool prepared_per_shot_route(std::size_t shots) const {
        return max_iterations_ > 0 &&
               runtime::per_shot_route(shots, per_shot_crossover());
    }
    // Whether a flat batch of `shots` shots called with `num_threads` runs every
    // claim on that route: one claim below the crossover, or one worker's
    // share of a horizontal or flooding call.
    bool prepared_batch_per_shot_route(std::size_t shots, int num_threads) const;

    // -----------------------------------------------------------------------
    // Logical observables
    // -----------------------------------------------------------------------

    // `enable_logical_only` defaults to false here, where the maintained
    // decoder's twin defaults to true, and the difference is this
    // family's documented contract: the direct lanes select
    // physical or logical output through explicitly named methods, so
    // installing a matrix on one of them turns no output mode on. The bit
    // exists because two lanes need the maintained behaviour: the int16 and
    // int8 lanes are precisions of the central `BpDecoder`, so
    // `BpDecoder(precision='i16'|'i8')` has to answer `logical_only` the way
    // `BpDecoder(precision='f32')` does. Those lanes' bindings are the
    // only surfaces that pass `true` or expose the property.
    void set_logical_observables(const PCM& logical_pcm,
                                 bool enable_logical_only = false);

    // The decoder's own ISA cap (`backend=`), applied at configuration: the
    // executor re-resolves its stored route plan, so every subsequent engine
    // call reads a plan the cap is already inside.
    void set_backend_request(const char* request) {
        bool forced = false;
        runtime::CpuSimdBackend cap = runtime::CpuSimdBackend::Avx512;
        if (!runtime::parse_backend_request(request, forced, cap)) {
            LDPC_THROW(
                "backend must be one of: 'auto', 'scalar', 'neon', 'avx2', 'avx512'");
        }
        executor_.set_backend_cap(forced, cap);
    }
    const char* backend_request_name() const noexcept {
        return executor_.plan().backend_forced()
                   ? runtime::backend_name(executor_.plan().backend_cap())
                   : "auto";
    }
    void clear_logical_observables();
    bool has_logical_observables() const noexcept {
        return executor_.plan().has_logical_projection();
    }
    int logical_observable_count() const noexcept {
        return executor_.plan().logical_count();
    }
    // The output mode the mode-sensitive entries follow,
    // spelled as the maintained decoder spells it. Clearing the
    // matrix clears it, and the setter below does not ask for
    // a matrix, so `logical_only && has_logical_observables()`
    // is the one predicate every caller reads.
    bool get_logical_only() const noexcept { return logical_only_; }
    void set_logical_only(bool enabled) noexcept { logical_only_ = enabled; }

    // -----------------------------------------------------------------------
    // Flat batch APIs (bindings decode straight into numpy buffers)
    // -----------------------------------------------------------------------
    // syndromes: shots x check_count row-major bytes. out: shots x bit_count.
    // iters_out (optional): +iters converged / -iters not converged.

    void batch_decode_flat(const uint8_t* syndromes,
                           size_t shots,
                           uint8_t* out,
                           int* iters_out,
                           int num_threads) {
        run_batch(syndromes, static_cast<size_t>(pcm_->check_count), false,
                  shots, out, static_cast<size_t>(pcm_->bit_count), iters_out,
                  nullptr, false, num_threads, false);
    }

    // Bit-packed syndrome rows, little-endian (numpy
    // packbits(bitorder='little'), stim's bit_packed layout);
    // `packed_stride` bytes per row (>= (check_count+7)/8). Bit-identical
    // to batch_decode_flat on the unpacked rows: the engine reads bits at
    // lane refill, only the transport format differs.
    void batch_decode_flat_packed(const uint8_t* syndromes,
                                  size_t packed_stride,
                                  size_t shots,
                                  uint8_t* out,
                                  int* iters_out,
                                  int num_threads) {
        validate_packed_stride(packed_stride);
        run_batch(syndromes, packed_stride, true, shots, out,
                  static_cast<size_t>(pcm_->bit_count), iters_out, nullptr,
                  false, num_threads, false);
    }

    // out_logical: shots x logical_observable_count.
    void batch_decode_logical_flat(const uint8_t* syndromes,
                                   size_t shots,
                                   uint8_t* out_logical,
                                   int* iters_out,
                                   int num_threads);

    void batch_decode_logical_flat_packed(const uint8_t* syndromes,
                                          size_t packed_stride,
                                          size_t shots,
                                          uint8_t* out_logical,
                                          int* iters_out,
                                          int num_threads);

    // Vector-of-rows conveniences (tests / non-numpy callers).
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out,
                      std::vector<int>* iters_out,
                      int num_threads);

    // Batch decode with quantised posterior capture (pipeline handoff): both
    // out and posteriors are indexed by shot. posteriors receives the final
    // quantised posterior for every shot (converged or not) by default; with
    // posteriors_only_failed=true only rows for non-converged shots are
    // written (converged rows keep whatever the buffer held, the
    // bandwidth-saving contract for pipelines that only post-process
    // failures).
    void batch_decode_with_posteriors(const uint8_t* syndromes,
                                      size_t shots,
                                      uint8_t* out,
                                      T* posteriors,
                                      int* iters_out,
                                      int num_threads,
                                      bool posteriors_only_failed = false) {
        run_batch(syndromes, static_cast<size_t>(pcm_->check_count), false,
                  shots, out, static_cast<size_t>(pcm_->bit_count), iters_out,
                  posteriors, posteriors_only_failed, num_threads, false);
    }

    // Quantisation helpers exposed for pipelines.
    double dequantize(T value) const { return bpsimd::dequantize_llr<T>(value, frac_bits_); }

    // Pre-filled engine arguments (graph, priors, iteration policy) for
    // callers that drive the engine directly (the BP+LSD pipeline).
    bpsimd::EngineArgs<T> engine_args() const { return base_args(); }
    bpsimd::EngineArgs<T> logical_engine_args() const;

    // The schedule this decoder was constructed with. Callers that drive the
    // engine themselves should route on it, or, better, call run_engine().
    BpSchedule get_schedule() const noexcept {
        return executor_.plan().schedule();
    }

    // Run the batch engine kernel selected by this decoder's schedule on
    // caller-filled arguments. This is the shared dispatch point for
    // run_batch() and for every caller that drives the engine directly (the
    // BP+LSD / BP+OSD pipelines, the CPU ensemble members), so a configured
    // schedule can never be silently dropped by a hard-coded kernel call.
    void run_engine(const bpsimd::EngineArgs<T>& args) const {
        run_engine_observed(args, nullptr);
    }

protected:
    friend struct detail::DirectSimdBatchAccess;
    friend struct detail::BpSimdOwnerAccess;
    template <typename U, typename RepairPolicy>
    friend class detail::BpRepairPipeline;

    // A repair pipeline owns a richer worker scratch shape but executes the
    // same native BP claim. Record it through this dispatch point so its
    // benchmark-only provenance describes the kernel that actually ran.
    //
    // A caller may lend single-shot workspaces (`per_shot_scalar`,
    // `per_shot_vertical`): a claim that then compacts below
    // per_shot_crossover() runs shot by shot on them, exactly as run_batch()
    // does. A caller whose claims cannot overlap (one claim, or one worker)
    // lends the owner's. Concurrent claims lend a scalar workspace each; the
    // vertical one is used on a serial-vertical schedule alone, whose
    // concurrent claims lend none.
    void run_engine_observed(
        const bpsimd::EngineArgs<T>& args,
        bp_detail::NativeBatchWorkerDiagnostics* diagnostics,
        bpsimd::ScalarWorkspace<T>* per_shot_scalar = nullptr,
        bpsimd::VerticalWorkspace<T>* per_shot_vertical = nullptr) const {
        bpsimd::EngineArgs<T> active;
        std::vector<int> fallback_ids;
        if (prepare_nontrivial_shots(args, active, fallback_ids)) {
            return;
        }
        if (per_shot_scalar != nullptr && per_shot_vertical != nullptr &&
            runtime::per_shot_route(
                static_cast<std::size_t>(active.shot_count),
                per_shot_crossover())) {
            if (diagnostics != nullptr) {
                diagnostics->nontrivial_shots +=
                    static_cast<std::size_t>(active.shot_count);
                diagnostics->native_vector_bytes =
                    std::max(diagnostics->native_vector_bytes,
                             per_shot_vector_bytes());
            }
            for (int index = 0; index < active.shot_count; ++index) {
                run_one_claim_shot(active, active.shot_ids[index],
                                   *per_shot_scalar, *per_shot_vertical);
            }
            return;
        }
        if (diagnostics != nullptr) {
            bp_detail::record_native_claim(
                executor_.plan(), active, *diagnostics);
        }
        executor_.run(active);
    }

    // One active shot of a compacted claim on the single-shot route, with
    // the claim's own output and posterior destinations.
    void run_one_claim_shot(const bpsimd::EngineArgs<T>& active,
                            int shot,
                            bpsimd::ScalarWorkspace<T>& scalar_ws,
                            bpsimd::VerticalWorkspace<T>& vertical_ws) const {
        bpsimd::EngineArgs<T> one = active;
        one.shot_ids = &shot;
        one.shot_count = 1;
        executor_.run_single_shot(one, scalar_ws, vertical_ws);
    }

    // Register bytes of the per-shot object (0 for the scalar engine).
    std::size_t per_shot_vector_bytes() const;

public:
    // Channel views for pipelines: the exact (double) priors and their
    // quantised form. The difference is the known per-bit quantisation error,
    // which the BP+LSD pipeline adds back when dequantising posteriors so
    // downstream reliability ordering keeps sub-LSB distinctions.
    const std::vector<double>& channel_llrs_master() const noexcept { return llr_master_; }
    const std::vector<T>& channel_llrs_quantized() const noexcept { return llr_q_; }

protected:
    const PCM& immutable_pcm() const noexcept {
        return executor_.plan().pcm();
    }
    const detail::PcmGraphPtr& immutable_graph() const noexcept {
        return executor_.plan().graph();
    }

    void set_channel(const std::vector<double>& channel, bool is_llrs);
    // Route kind and posterior ceiling of the stored report, after a setter.
    void refresh_quantization_route() noexcept;
    void decoding_llrs_into(double* out) const noexcept;

    // Publish the schedule-independent all-zero-syndrome shortcut, compacting
    // only the remaining shots for the selected engine. A graph with no
    // Tanner edges is resolved completely here because its empty message
    // buffers cannot safely enter pointer-based kernels. Returns true when no
    // engine work remains; otherwise `active` names the compacted batch.
    bool prepare_nontrivial_shots(const bpsimd::EngineArgs<T>& args,
                                  bpsimd::EngineArgs<T>& active,
                                  std::vector<int>& fallback_ids) const;

    void validate_syndrome(const std::vector<uint8_t>& syndrome) const {
        syndrome_detail::validate(syndrome, pcm_->check_count);
    }

    bpsimd::EngineArgs<T> base_args() const;
    // `history_row`/`history_written`: the round-minimum plane row of the
    // one shot and its written flag (EngineArgs::history_out), for the
    // integer BP + repair pipelines; null everywhere else.
    const std::vector<uint8_t>& decode_impl(
        const std::vector<uint8_t>& syndrome,
        std::vector<uint8_t>& out,
        bool logical,
        bool publish_output_only_converged,
        const syndrome_detail::PreparedRow* prepared_input = nullptr,
        T* history_row = nullptr,
        std::uint8_t* history_written = nullptr);

    int resolve_thread_count(int num_threads) const;

    void validate_packed_stride(size_t packed_stride) const {
        if (packed_stride <
            (static_cast<size_t>(pcm_->check_count) + 7) / 8) {
            LDPC_THROW("packed syndrome stride < (check_count+7)/8");
        }
    }

    // Shared batch driver. In logical mode the engine projects its scalar or
    // bit-sliced final decisions straight into `out` (out_width = logical
    // count); no block-local physical correction is created. `posteriors`
    // (optional, physical mode only) receives every shot's final quantised posterior
    // (failed shots only when posteriors_only_failed). `syndrome_stride`
    // counts bytes per row; with `packed` set the rows are little-endian
    // bit-packed and the stride counts packed bytes. `converged_out`
    // (optional) receives each shot's convergence byte, BP's own verdict on
    // every route: a nonzero syndrome at a zero budget reads 0, an all-zero
    // syndrome 1 (the signed iteration count cannot tell those two apart).
    void run_batch(const uint8_t* syndromes,
                   size_t syndrome_stride,
                   bool packed,
                   size_t shots,
                   uint8_t* out,
                   size_t out_width,
                   int* iters_out,
                   T* posteriors,
                   bool posteriors_only_failed,
                   int num_threads,
                   bool logical,
                   const syndrome_detail::ZeroSyndromeClassification* classification = nullptr,
                   uint8_t* converged_out = nullptr);

    // Persistent per-worker batch scratch. Logical and physical output both
    // stream into caller storage, so only the bounded shot-id list remains.
    // A worker's slot, and the single-shot workspace a multi-worker per-shot
    // claim runs on: every shot of the worker's share, never two at once.
    struct BatchScratch : bp_detail::NativeBatchScratch {
        bpsimd::ScalarWorkspace<T> shot_ws;
        std::size_t retained_bytes() const noexcept {
            return bp_detail::NativeBatchScratch::retained_bytes() +
                   shot_ws.retained_bytes();
        }
    };

    // The dynamic work block and every retained shot-id vector share this cap,
    // so retention is a function of the worker cap.
    static constexpr size_t kBatchScratchBlockCeiling =
        bp_detail::kNativeBatchScratchBlockCeiling;

    int prepare_batch_scratch(int thread_count,
                              size_t shots,
                              size_t id_block);

    // Exact retained allocation of the configured layered, flooding or
    // vertical vector engine on the runtime backend.
    // Scalar fallbacks report zero.
    size_t interframe_workspace_bytes() const noexcept;

    // Pure work partitioning: both physical and logical rows stream into the
    // caller's output. Logical mode floors a multi-worker claim at 128 shots
    // unless one wave of claims gives each worker at least half a tile.
    size_t batch_block_size(size_t shots, int threads, bool logical) const;
    bool worker_share_per_shot(size_t shots, int threads) const;

    // The rows of the graph for the shots that run with the edges of a row in
    // the lanes, and null where no shot does. Copies share them.
    std::shared_ptr<const bp_simd::EdgeRows> edge_rows_;
    runtime::WorkerPool<BatchScratch, detail::PoolRule> batch_workers_;
    // Persistent scalar-engine workspace for single-shot decode()
    // (copies arrive empty; see bpsimd::ScalarWorkspace).
    bpsimd::ScalarWorkspace<T> scalar_ws_;
    // Same, for the serial-vertical schedule, whose state is a slot an edge
    // and a running value a row.
    bpsimd::VerticalWorkspace<T> vertical_ws_;

    bp_detail::BpExecutor<T> executor_;
    // Non-owning convenience pointer into executor_.plan().graph(); the plan
    // owns the immutable snapshot and therefore fixes both source lifetime and
    // post-construction PCM mutation without another graph copy.
    friend struct detail::FlatBatchAccess;
    const PCM* pcm_;

    int max_iterations_;
    int frac_bits_;
    int check_interval_;
    double min_sum_offset_;
    double min_sum_normalization_ = 1.0;
    int32_t norm_q15_ = 0;  // zero == identity; see EngineArgs::norm_q15
    T offset_q_ = T(0);
    T mag_max_ = bpsimd::LaneTraits<T>::type_mag_max();
    // See set_sticky_posterior. The int8 lane's shipped semantics are on and
    // the constructor sets that where the schedule implements the freeze;
    // every other lane's are off and no setter can move them.
    bool sticky_posterior_ = false;
    // See set_posterior_mag_max; zero is the shipped single-ceiling semantics.
    T posterior_mag_max_ = T(0);

    std::vector<double> llr_master_;
    bool allow_zero_syndrome_shortcut_ = true;
    std::vector<T> llr_q_;
    quantization::QuantizationReport quantization_report_;
    std::vector<uint8_t> decoding_;
    std::vector<uint8_t> logical_output_;
    // See get_logical_only(): off until a caller asks for the mode, and off again
    // when the observables are cleared.
    bool logical_only_ = false;
    std::vector<T> posterior_q_;
    int iterations_run_ = 0;
    bool last_converged_ = false;
    std::size_t last_batch_nontrivial_shots_ = 0;
    std::size_t last_batch_native_vector_bytes_ = 0;
    // The update order, where one was installed: a permutation of the check rows
    // on the serial-horizontal schedule, and the columns with their slots on
    // the serial-vertical one, handed to every engine by base_args() as
    // EngineArgs::row_order and col_visit. Empty is the canonical order,
    // which is every decoder of this family but the ensembles' one-member
    // integer delegate: the public constructors take no order, and
    // BpSimdOwnerAccess::install_update_order is the writer. Every message,
    // syndrome, posterior and output index stays canonical, so nothing is
    // remapped. It follows the iteration state so no preceding member moves.
    std::vector<int> update_order_;
    std::shared_ptr<const bpsimd::ColumnVisitPlan> column_visit_;
#ifdef LDPC_DIRECT_SIMD_POOL_TESTING
    std::int64_t batch_test_failure_shot_ = -1;
    std::vector<std::int64_t> batch_test_failure_shots_;
#endif

    // Scoped borrows and the call-scoped batch classification (released on
    // every exit, so nothing here scales with the shot count).
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    syndrome_detail::ValidatedRowMarker prevalidated_row_;
    syndrome_detail::RetainedClassification batch_classification_;

};

}  // namespace ldpc

#include "bp_simd_decoder.tpp"

#endif  // LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_DECODER_HPP
