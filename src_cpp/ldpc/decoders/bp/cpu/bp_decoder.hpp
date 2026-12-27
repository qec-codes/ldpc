// bp_decoder.hpp
//
// BpDecoder<T>, belief propagation on the CPU: the class behind the float32 and
// float64 precisions of Python's `BpDecoder`. Given a PCM H and a prior for
// every bit, decode(syndrome) passes soft messages between checks (rows of H)
// and bits (columns) until the hard decision e satisfies H*e = syndrome (mod 2)
// or max_iterations is reached.
//
// The implementation is included at the bottom of this file: bp_decoder.tpp
// (construction, configuration, dispatch), support/ (transforms, observables,
// the syndrome check, batches, worker clones) and schedules/ (the dispatch
// table and one file of kernels for each schedule).
//
// - The kernel is chosen once, at configuration
//   (schedules/schedule_dispatch.tpp), so no hot loop branches on the
//   configuration.
// - The first decode() sizes the scratch of its schedule. Later calls with the
//   same configuration allocate nothing.
// - Every numeric rule comes from ../shared/bp_numerics.hpp.
//
// To add a schedule, mirror the dispatch of an existing one. A new check update
// adds one kernel for each schedule and its dispatch entries.

#ifndef LDPC_DECODERS_BP_CPU_BP_DECODER_HPP
#define LDPC_DECODERS_BP_CPU_BP_DECODER_HPP

#include "../../../core/error.hpp"
#include "../../../core/pcm_graph.hpp"
#include "../../../core/platform.hpp"
#include "../../../runtime/backend_registry.hpp"
#include "../../../runtime/worker_pool.hpp"
#include "../../core/batch_types.hpp"
#include "../../core/decode_request.hpp"
#include "../../core/detail/batch_shot_failure.hpp"
#include "../../core/detail/flat_batch_boundary.hpp"
#include "../../core/detail/pool_rule.hpp"
#include "../../core/detail/scope_exit.hpp"
#include "../../core/detail/canonical_syndrome.hpp"
#include "../../core/llr_history.hpp"
#include "../../core/logical_observables.hpp"
#include "../shared/bp_channel_adapter.hpp"
#include "../shared/bp_enums.hpp"
#include "../../core/channel_llr.hpp"
#include "../shared/bp_numerics.hpp"
#include "../shared/bp_options.hpp"
#include "../shared/bp_serial_order.hpp"
#include "../shared/bp_row_cache.hpp"
#include "bp_row_pair_plan.hpp"
#include "../shared/bp_traits.hpp"
#include "../bp_executor.hpp"
#include "support/decision_parity.hpp"
#include "simd/horizontal_edge.hpp"
#include "simd/native_batch_runner.hpp"
#include "simd/horizontal_wave.hpp"
#include "../../../utils/axis_layer_plan.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {

namespace detail { struct WindowMatrixAccess; }

template <typename T>
class SerialScheduleEnsemble;

template <typename T>
class BpDecoder;

namespace detail {
template <class Family>
class MaintainedPipelineCore;
}

template <typename T>
class BpDecoder {
    friend struct detail::WindowMatrixAccess;
    // Float and double messages only: every route below is written for those
    // two types, and nothing else is instantiated.
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "BpDecoder<T> takes float or double messages");
public:
    // Convenient alias for the accepted constructor-time channel input view.
    using ChannelInput = BpChannelInput<T>;

    // -----------------------------------------------------------------------
    // Public state buffers
    // -----------------------------------------------------------------------
    // Public: the nanobind bindings, tests and debugging workflows read these
    // buffers, and the post-processing stages (OSD/LSD) read the posterior
    // LLRs directly.
    // Sizes are fixed at construction: one entry per edge for the message
    // buffers, one entry per bit for the posterior/decision buffers.

    // Message from a bit node to a neighbouring check node, one per edge,
    // stored in CSR edge order (edge k belongs to row r where
    // csr_ptr[r] <= k < csr_ptr[r+1], and column csr_ind[k]). Serial-vertical
    // min-sum stores them in the order of its visit (column_visit()).
    std::vector<T> bit_to_check_msgs;
private:
    // Per-bit channel prior in log-likelihood-ratio form
    // (llr = log(P(bit=0)/P(bit=1)); positive favours "no error"). Read
    // through get_channel_llrs() and written only by the channel setters,
    // which refresh the facts the batch path reads (refresh_channel_facts());
    // it stays at this position in the layout.
    std::vector<T> channel_llrs;
public:
    // Posterior LLR per bit after the most recent decode. This is the soft
    // output consumed by bindings and by the BP+OSD / BP+LSD pipelines.
    std::vector<T> decoding_llrs;
    // Secondary posterior buffer; single-scan schedules ping-pong between
    // decoding_llrs and this buffer to read iteration i while building i+1.
    std::vector<T> decoding_llrs_old;
    // Per-bit channel prior in ratio form (ratio = P(0)/P(1) = exp(llr)),
    // kept alongside the LLRs because the ratio-domain check update works
    // multiplicatively instead of additively.
    std::vector<T> channel_ratios;
    // Posterior ratios for the most recent ratio-domain decode state.
    std::vector<T> decoding_ratios;
    // Secondary ratio buffer used by single-scan ratio updates (same
    // ping-pong role as decoding_llrs_old).
    std::vector<T> decoding_ratios_old;
    // Hard decision per bit corresponding to the posterior a finished decode
    // published. This is the candidate error pattern e tested against the
    // syndrome. A serial-horizontal or fused flooding min-sum round that fails
    // its probe leaves it as it was (horizontal_round_converged,
    // schedules/single_scan_flooding.tpp); the shot's exit publishes it.
    std::vector<uint8_t> decoding;
    // Optional logical-observable matrix used to project the physical output.
    // Each row defines one logical observable as a parity over decoded bits.
    PCM logical_pcm;
    // Scratch/output buffer holding the latest logical-observable values.
    std::vector<uint8_t> logical_decoding;

    // -----------------------------------------------------------------------
    // Decoder configuration and per-shot status
    // -----------------------------------------------------------------------
    // Configuration changes funnel through the set_* methods further down so
    // that the dispatch binding and clone version counters stay consistent.

private:
    // Hard limit on the number of BP iterations per decode call. Read through
    // get_max_iterations() and written through set_max_iterations(), which
    // rejects a negative budget; it stays at this position in the layout.
    int max_iterations;

public:
    // Number of iterations performed by the most recent decode call.
    int iterations_run;
    // Whether the most recent decode satisfied the requested syndrome.
    bool last_syndrome_satisfied;
    // Whether convergence should be checked during decoding. When false the
    // decoder always runs the full max_iterations.
    bool check_syndrome;
    // Number of iterations between explicit syndrome checks (1 = every
    // iteration). Checking less often trades latency for fewer parity scans.
    int syndrome_check_interval;
    // Optional offset subtracted from outgoing min-sum magnitudes
    // ("offset min-sum"; 0 disables).
    T min_sum_offset;
    // Optional scaling applied to outgoing min-sum magnitudes
    // ("normalised min-sum"; 1 disables).
    T min_sum_normalization;
    // Optional absolute-value clamp for outgoing min-sum messages (0 disables).
    T min_sum_clamp;
    // Optional offset subtracted from outgoing product-sum magnitudes.
    T product_sum_offset;
    // Optional scaling applied to outgoing product-sum magnitudes.
    T product_sum_normalization;
    // Optional absolute-value clamp for outgoing product-sum messages.
    T product_sum_clamp;
    // Schedule variant currently bound for the next decode call.
    BpSchedule schedule;
    // Local check-node update rule currently bound for the next decode call.
    BpCheckUpdate check_update;
    // Bound decode entry point chosen from the schedule + update
    // configuration by bind_decode_func() (schedules/schedule_dispatch.tpp).
    // Member-pointer dispatch keeps decode() free of schedule/update branches.
    using DecodeFunc =
        std::vector<uint8_t>& (BpDecoder::*)(detail::SyndromeView);
    DecodeFunc decode_func;

    // -----------------------------------------------------------------------
    // Optional logical-observable overlay
    // -----------------------------------------------------------------------

    // True once a logical projection matrix has been configured.
    bool logical_enabled = false;
    // When true, output helpers return logical values instead of the full
    // physical correction.
    bool logical_only = false;
    // The checkpoint flags stand with the checkpoint block, after every member
    // the default kernels touch: the vertical bitwise kernel is sensitive to
    // this layout.

    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------
    // Both constructors fully prepare the decoder: they capture an immutable
    // graph snapshot, convert the supplied channel information into LLR and
    // ratio form, size the common buffers and degree-derived scratch, and
    // bind the schedule kernel. Vertical scalar caches are sized at their
    // owning shot entry and then retained. The caller's PCM need not
    // outlive the decoder and later source maintenance cannot alter a decode.

    // Construct a decoder from binary-symmetric-channel crossover
    // probabilities (one P(bit flipped) entry per PCM column).
    explicit BpDecoder(const PCM& pcm_,
                       const std::vector<T>& bsc_crossover_p,
                       int max_iterations_,
                       bool check_syndrome_ = true,
                       T min_sum_offset_ = static_cast<T>(0.0),
                       T min_sum_normalization_ = static_cast<T>(1.0),
                       T min_sum_clamp_ = static_cast<T>(0.0),
                       T product_sum_offset_ = static_cast<T>(0.0),
                       T product_sum_normalization_ = static_cast<T>(1.0),
                       T product_sum_clamp_ = static_cast<T>(0.0),
                       const std::vector<int>* bit_order = nullptr,
                       const std::vector<int>* check_order = nullptr,
                       BpSchedule schedule_ = BpSchedule::SingleScanFlooding,
                       BpCheckUpdate check_update_ = BpCheckUpdate::MinSum,
                       bool layered = false,
                       const std::vector<std::vector<int>>* layers = nullptr);

    // Construct a decoder from an explicit channel-input wrapper, which can
    // carry either crossover probabilities or ready-made LLRs (exactly one);
    // see shared/bp_channel_adapter.hpp.
    explicit BpDecoder(const PCM& pcm_,
                       ChannelInput channel_input,
                       int max_iterations_,
                       bool check_syndrome_ = true,
                       int syndrome_check_interval_ = 1,
                       T min_sum_offset_ = static_cast<T>(0.0),
                       T min_sum_normalization_ = static_cast<T>(1.0),
                       T min_sum_clamp_ = static_cast<T>(0.0),
                       T product_sum_offset_ = static_cast<T>(0.0),
                       T product_sum_normalization_ = static_cast<T>(1.0),
                       T product_sum_clamp_ = static_cast<T>(0.0),
                       const std::vector<int>* bit_order = nullptr,
                       const std::vector<int>* check_order = nullptr,
                       BpSchedule schedule_ = BpSchedule::SingleScanFlooding,
                       BpCheckUpdate check_update_ = BpCheckUpdate::MinSum,
                       bool layered = false,
                       const std::vector<std::vector<int>>* layers = nullptr);

    // -----------------------------------------------------------------------
    // Primary decode entry point
    // -----------------------------------------------------------------------

    // Decode a syndrome into a physical correction estimate. Returns a
    // reference to the internal `decoding` buffer (valid until the next
    // decode call); use decode_into() for value semantics. Convergence and
    // iteration count are reported via last_converged() / last_iters().
    std::vector<uint8_t>& decode(const std::vector<uint8_t>& syndrome);
    // The same decode against one row of a flat batch block. Private: the
    // shipped entry point above is the public one, and the flat batch engine
    // reaches this through decode_prevalidated().
private:
    std::vector<uint8_t>& decode_view(detail::SyndromeView syndrome);

public:

    // -----------------------------------------------------------------------
    // Logical-observable overlay
    // -----------------------------------------------------------------------
    // Logical decoding here is post-processing: BP always runs on the
    // physical PCM, and the resulting correction is then projected through
    // logical_pcm (one parity per row). Implemented in
    // support/logical_observables.tpp.

    // Install or clear an optional logical-observable projection matrix.
    void set_logical_observables(const PCM& logical_pcm_, bool enable_logical_only = true);
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return logical_enabled; }
    int logical_observable_count() const noexcept { return logical_enabled ? logical_pcm.check_count : 0; }
    bool get_logical_only() const noexcept { return logical_only; }
    void set_logical_only(bool enabled);
    // Project a physical decoding through the configured logical matrix.
    void compute_logicals_into(const std::vector<uint8_t>& decoding_in,
                               std::vector<uint8_t>& logical_out) const;
    // The twin that writes one row of a flat output block: the row is already
    // the right size, so there is nothing to resize.
    void compute_logicals_into(detail::SyndromeView decoding_in,
                               detail::MutableRowView logical_out) const;
    std::vector<uint8_t>& compute_logicals(const std::vector<uint8_t>& decoding_in);
    // Decode and return logical values instead of the full physical correction.
    std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);
    void decode_logical_into(const std::vector<uint8_t>& syndrome,
                             std::vector<uint8_t>& logical_out,
                             int* iters_out = nullptr,
                             bool* converged_out = nullptr);
    // Batch entry point for logical output.
    void batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                              std::vector<std::vector<uint8_t>>& out_logicals,
                              std::vector<int>* out_iters = nullptr,
                              int num_threads = 0);
    // -----------------------------------------------------------------------
    // Per-shot status accessors
    // -----------------------------------------------------------------------

    bool last_converged() const noexcept { return last_syndrome_satisfied; }
    int last_iters() const noexcept { return iterations_run; }

    // -----------------------------------------------------------------------
    // Mid-iteration serial-step checkpoints
    // -----------------------------------------------------------------------

    // Turn the EveryLayer checkpoint policy on or off for the two serial
    // min-sum schedules: an incremental tracker tested after each dependency
    // wave of the serial order (its level sets, utils/axis_layering.hpp), with
    // each iteration run wave by wave. Updates within a wave commute, so
    // a full iteration yields the serial order's bytes. An earlier
    // convergence check can change the decoded output. The parity patch
    // borrows the immutable graph's CSC column->row view. Reached only through
    // SerialEnsembleOptions::convergence_check.
    void set_serial_layer_checkpoints(bool enabled);
    // Whether the decoder stopped part-way through its last iteration. Diagnostic.
    bool last_stopped_mid_iteration() const noexcept {
        return last_stop_was_mid_iteration;
    }

    // The message type this decoder was instantiated at, published so a
    // caller holding only the decoder can price
    // a route at its own width.
    using message_type = T;

    // -----------------------------------------------------------------------
    // Horizontal edge-as-lane SIMD (simd/horizontal_edge.hpp)
    // -----------------------------------------------------------------------

    // Output-neutral escape hatch. Normal f32/f64 SerialHorizontalCheckwise
    // min-sum keeps it enabled; the parity and latency probes disable it on an
    // otherwise identical decoder to reach the maintained paired/scalar oracle.
    // It has no Python option.
    void set_serial_horizontal_edge_simd_enabled(bool enabled) {
        if (horizontal_edge_simd_enabled_ == enabled) {
            return;
        }
        horizontal_edge_simd_enabled_ = enabled;
        refresh_horizontal_edge_rows();
        ++config_version;
    }
    // -----------------------------------------------------------------------
    // Horizontal node-as-lane device (simd/horizontal_wave.hpp)
    // -----------------------------------------------------------------------

    // Output-neutral escape hatch. `width` check rows of one commuting wave
    // share a register, and a wave's rows share no bit column, so their updates
    // commute exactly. Off is the oracle the parity gate drives.
    void set_serial_horizontal_wave_enabled(bool enabled) {
        if (horizontal_wave_enabled_ == enabled) {
            return;
        }
        horizontal_wave_enabled_ = enabled;
        refresh_horizontal_wave_plan();
        ++config_version;
    }
    // The caller-side predicate, one cached bool: the decision, and the layout
    // it prices, are resolved at configuration time, never per shot.
    bool serial_horizontal_wave_active() const noexcept {
        return horizontal_wave_decision_.adopt;
    }
    const bp_simd::HorizontalWaveDecision&
    serial_horizontal_wave_decision() const noexcept {
        return horizontal_wave_decision_;
    }
    // The executed lane count, zero when the device declined. A route fact a
    // caller and a gate can both read, exactly as the pair-step count is.
    int serial_horizontal_wave_width() const noexcept {
        return horizontal_wave_decision_.width;
    }
    // The one sanctioned read of the check-to-bit messages. The node-lane
    // device traverses its own slot-major slab and never writes the
    // CSR-edge-major array (horizontal_wave.hpp's ownership note), so on an
    // adopting decoder that array holds whatever the last non-device iteration
    // left there. The member is protected; this accessor puts the device's slab,
    // or the rows of ordered edges, in CSR order in a cache and otherwise returns
    // the member directly. O(E) and only when asked, so the iteration pays
    // nothing for it. Serial-vertical min-sum does not write them.
    const std::vector<T>& check_to_bit_messages() const;

    // Materialise the device's slot-major messages into a caller's buffer.
    // The accessor above is the ordinary read; this exists for a caller that
    // wants its own copy without disturbing the cache.
    void export_serial_horizontal_wave_messages(std::vector<T>& out) const;

    // The edge rows (simd/horizontal_edge.hpp): the min-sum rows of the
    // serial-horizontal schedule, those of a checkpointed round too, and of both
    // flooding schedules run on them where the build has them and the process
    // and the decoder's `backend=` cap admit their instruction set. The bytes
    // are those of the scalar rows. Each accessor of the lanes is zero, and each
    // of the instruction set Scalar, where the scalar rows run.
    bool serial_horizontal_edge_simd_active() const noexcept {
        return schedule == BpSchedule::SerialHorizontalCheckwise &&
               horizontal_edge_simd_enabled_ &&
               max_row_degree >= bp_simd::horizontal_edge_vector_width_for<T>() &&
               edge_rows_admitted();
    }
    int serial_horizontal_edge_simd_width() const noexcept {
        return serial_horizontal_edge_simd_active()
                   ? bp_simd::horizontal_edge_vector_width_for<T>()
                   : 0;
    }
    runtime::CpuSimdBackend serial_horizontal_edge_simd_backend()
        const noexcept {
        return serial_horizontal_edge_simd_active()
                   ? bp_simd::horizontal_edge_backend()
                   : runtime::CpuSimdBackend::Scalar;
    }
    bool flooding_edge_simd_active() const noexcept {
        return (schedule == BpSchedule::Flooding ||
                schedule == BpSchedule::SingleScanFlooding) &&
               edge_rows_admitted();
    }
    int flooding_edge_simd_width() const noexcept {
        return flooding_edge_simd_active()
                   ? bp_simd::horizontal_edge_vector_width_for<T>()
                   : 0;
    }
    runtime::CpuSimdBackend flooding_edge_simd_backend() const noexcept {
        return flooding_edge_simd_active()
                   ? bp_simd::horizontal_edge_backend()
                   : runtime::CpuSimdBackend::Scalar;
    }

    // Prepared batch route readback: whether a flat batch enters the native
    // direct executor (the admission batch_decode_flat reads) and that
    // executor's stored kernel plan (the three shot bands every engine call
    // consults). Both are configuration state; nothing is resolved here.
    bool prepared_native_batch() const noexcept {
        return executor_.admits_native_adoption(native_adoption_policy());
    }
    const runtime::RouteKernelPlan& prepared_kernel_plan() const noexcept {
        return executor_.kernel_plan();
    }
    // The plan that a flat batch of `shots` shots called with `num_threads` runs (BpExecutor::batch_plan).
    const runtime::RouteKernelPlan& prepared_batch_plan(std::size_t shots, int num_threads) const {
        const int threads = tls_pool_.target(shots, resolve_thread_count(num_threads));
        const std::size_t block = bp_detail::native_batch_block_size<T>(
            executor_.plan(), shots, threads, logical_only, per_shot_crossover());
        return executor_.batch_plan(
            bp_detail::native_interframe_workspace_bytes<T>(executor_.plan(), native_batch_args(false)),
            bp_detail::native_batch_workers(shots, block, threads));
    }
    // The sub-width route (runtime/call_shape.hpp): a native flat batch, or a
    // claim of one, with fewer engine shots than this decodes shot by shot on
    // the maintained single-shot route (the edge row or node-lane device
    // where one is adopted) instead of idling cross-shot lanes. Zero keeps
    // every batch on the engine. Configuration state, like the plan above.
    std::size_t per_shot_crossover() const noexcept {
        const auto& plan = executor_.plan();
        const runtime::KernelSchedule axis =
            plan.is_vertical() ? runtime::KernelSchedule::Vertical
            : plan.uses_flooding_recurrence()
                ? runtime::KernelSchedule::SingleScan
                : runtime::KernelSchedule::Horizontal;
        return runtime::per_shot_crossover(
            axis, bpsimd::kernel_precision<T>(),
            executor_.kernel_plan().batch_one.kernel,
            executor_.kernel_plan().cross_shot.kernel,
            serial_horizontal_edge_simd_active() ||
                    serial_horizontal_wave_active() ||
                    flooding_edge_simd_active()
                ? runtime::PerShotObject::WithinShotVector
                : runtime::PerShotObject::Scalar);
    }
    // Whether a native flat batch of `shots` engine shots takes that route.
    bool prepared_per_shot_route(std::size_t shots) const noexcept {
        return prepared_native_batch() && max_iterations > 0 &&
               runtime::per_shot_route(shots, per_shot_crossover());
    }
    // Whether a flat batch of `shots` engine shots called with `num_threads`
    // runs every claim on that route: the worker resolution and the claim cut
    // batch_decode_flat() applies (bp_detail::native_batch_block_size).
    bool prepared_batch_per_shot_route(std::size_t shots, int num_threads,
                                       bool logical) const {
        if (!prepared_native_batch() || max_iterations <= 0) {
            return false;
        }
        const int target =
            tls_pool_.target(shots, resolve_thread_count(num_threads));
        return bp_detail::native_batch_every_claim_per_shot(
            shots,
            bp_detail::native_batch_block_size<T>(executor_.plan(), shots,
                                                  target, logical,
                                                  per_shot_crossover()),
            per_shot_crossover());
    }
    // The register bytes a native flat batch of `shots` nonzero shots enters
    // (the plan band the engine reads for that block size; 0 for scalar):
    // the figure the flat batch's width witness records, including its
    // serial-vertical rule that a process without a vector backend runs the
    // scalar kernel. Zero when the flat batch is not admitted.
    std::size_t prepared_flat_batch_vector_bytes(std::size_t shots) const {
        if (!prepared_native_batch()) {
            return 0;
        }
        if (executor_.plan().is_vertical() &&
            !bpsimd::vertical_vector_path_active(native_batch_args(false))) {
            return 0;
        }
        return runtime::simd_kernel_vector_bytes(
            executor_.kernel_plan().for_shots(shots).kernel);
    }

    // -----------------------------------------------------------------------
    // The decoder's own ISA cap (`backend=`)
    // -----------------------------------------------------------------------

    // Configuration time, exactly like the two route levers above: it
    // re-resolves the executor's stored kernel plan and the horizontal wave's
    // cached decision, so no route has to remember to consult it per call.
    // `text` is the validated vocabulary {"auto","scalar","neon","avx2","avx512"};
    // anything else is refused before a decoder exists.
    void set_backend_request(const char* text) {
        bool forced = false;
        runtime::CpuSimdBackend cap = runtime::CpuSimdBackend::Avx512;
        if (!runtime::parse_backend_request(text, forced, cap)) {
            LDPC_THROW(
                "backend must be one of: 'auto', 'scalar', 'neon', 'avx2', 'avx512'");
        }
        if (forced == backend_forced_ && cap == backend_cap_) {
            return;
        }
        backend_forced_ = forced;
        backend_cap_ = cap;
        executor_.set_backend_cap(forced, cap);
        refresh_horizontal_wave_plan();
        ++config_version;
    }
    // Does this decoder's cap admit an ISA? `auto` admits everything and lets
    // the route policy choose.
    bool backend_allows(runtime::CpuSimdBackend wanted) const noexcept {
        return !backend_forced_ ||
               runtime::backend_cap_allows(backend_cap_, wanted);
    }
    bool edge_rows_admitted() const noexcept {
        return check_update == BpCheckUpdate::MinSum &&
               bp_simd::horizontal_edge_runtime_available() &&
               backend_allows(bp_simd::horizontal_edge_backend());
    }
    const char* backend_request_name() const noexcept {
        return backend_forced_ ? runtime::backend_name(backend_cap_) : "auto";
    }

    // Rebuild the degree caches and degree-sized scratch buffers. The graph is
    // captured at construction, so there is no borrowed matrix for a caller to
    // mutate underneath; this exists for the configuration changes that resize
    // degree-derived scratch.
    void rebuild_caches();

    // -----------------------------------------------------------------------
    // Value-semantics decode and batch decode
    // -----------------------------------------------------------------------
    // Copying output into user-provided buffers avoids exposing internal
    // decoder storage when callers want value semantics (the batch path also
    // relies on this to write directly into per-shot output rows).

    void decode_into(const std::vector<uint8_t>& syndrome,
                     std::vector<uint8_t>& decoding_out,
                     int* iters_out = nullptr);
    void decode_into(const std::vector<uint8_t>& syndrome,
                     std::vector<uint8_t>& decoding_out,
                     int* iters_out,
                     bool* converged_out);
    // Decode many syndromes in parallel using one cached decoder clone per
    // OpenMP worker. num_threads <= 0 means "use the OpenMP default".
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                     std::vector<std::vector<uint8_t>>& out_decodings,
                     std::vector<int>* out_iters = nullptr,
                     int num_threads = 0);

    // -----------------------------------------------------------------------
    // Configuration setters
    // -----------------------------------------------------------------------
    // These re-bind the dispatch pointer and bump config_version so cached
    // thread-local clones pick up the change before the next batch.

    // Switch the message-passing schedule (validated against
    // is_supported_schedule()).
    void set_schedule(BpSchedule s);
    // Switch the local check-node update rule.
    void set_check_update(BpCheckUpdate update);

    // Replace the channel priors after construction (sizes must match the
    // PCM bit count). Both LLR and ratio forms are refreshed together.
    void update_channels(const std::vector<T>& channel_probs);
    // Replace the first min(llrs.size(), bit_count) channel LLRs. The values
    // are not checked: one pass stores each within the prior bound, and NaN as
    // the bound (channel_detail::load_bounded_llrs). Nothing is allocated. The
    // ratio form follows where the update rule reads it.
    void update_llrs(std::span<const float> llrs) { load_llrs(llrs); }
    void update_llrs(std::span<const double> llrs) { load_llrs(llrs); }
    // The priors of `peer`, a decoder of the same matrix, taken as they stand.
    void copy_channel(const BpDecoder& peer) noexcept;

    // -----------------------------------------------------------------------
    // Schedule-specific decode implementations
    // -----------------------------------------------------------------------
    // A method for each pair of schedule and check update, selected once by
    // bind_decode_func(); the two flooding schedules share those of min-sum and
    // product-sum. Implementations live in schedules/*.tpp. These are
    // public so the dispatch table can form member pointers to them, but
    // callers should always go through decode(). The min-sum and product-sum
    // drivers are templates on kHistory: the dispatch binds the `true`
    // instantiation only to a decoder that keeps the round-minimum history
    // plane (set_round_minimum_history), so the default instantiation is the
    // driver exactly as it runs without one.

    std::vector<uint8_t>& decode_flooding_probability_ratios(
        detail::SyndromeView syndrome);

    template <bool kHistory = false>
    std::vector<uint8_t>& decode_single_scan_flooding_min_sum(
        detail::SyndromeView syndrome);
    template <bool kHistory = false>
    std::vector<uint8_t>& decode_single_scan_flooding_product_sum(
        detail::SyndromeView syndrome);
    std::vector<uint8_t>& decode_single_scan_flooding_probability_ratios(
        detail::SyndromeView syndrome);

    // Serial-vertical ("bitwise") schedule, min-sum plus product-sum.
    template <bool kHistory = false>
    std::vector<uint8_t>& decode_serial_vertical_bitwise_min_sum(
        detail::SyndromeView syndrome);
    template <bool kHistory = false>
    std::vector<uint8_t>& decode_serial_vertical_bitwise_product_sum(
        detail::SyndromeView syndrome);
    // Serial-horizontal ("checkwise") schedule, min-sum and product-sum.
    template <bool kHistory = false>
    std::vector<uint8_t>& decode_serial_horizontal_checkwise_min_sum(
        detail::SyndromeView syndrome);
    template <bool kHistory = false>
    std::vector<uint8_t>& decode_serial_horizontal_checkwise_product_sum(
        detail::SyndromeView syndrome);

    // -----------------------------------------------------------------------
    // Parameter accessors
    // -----------------------------------------------------------------------
    // A getter for each check-update parameter; the bindings read these and
    // construct a decoder with the values. The two setters (the min-sum clamp
    // and the syndrome check interval) bump config_version so cached batch
    // clones resynchronise lazily.

    T get_min_sum_offset() const { return min_sum_offset; }
    T get_min_sum_normalization() const { return min_sum_normalization; }
    T get_min_sum_clamp() const { return min_sum_clamp; }
    void set_min_sum_clamp(T value) {
        check_min_sum(check_update, min_sum_offset, min_sum_normalization, value);
        min_sum_clamp = normalize_min_sum_clamp(value);
        ++config_version;
    }
    T get_product_sum_offset() const { return product_sum_offset; }
    T get_product_sum_normalization() const { return product_sum_normalization; }
    T get_product_sum_clamp() const { return product_sum_clamp; }
    int get_syndrome_check_interval() const { return syndrome_check_interval; }
    void set_syndrome_check_interval(int interval) {
        syndrome_check_interval = checked_interval(interval);
        ++config_version;
    }
    // Written through update_channels() / update_llrs().
    const std::vector<T>& get_channel_llrs() const noexcept { return channel_llrs; }
    int get_max_iterations() const { return max_iterations; }
    // Zero is the BP-disabled route; a negative budget is rejected.
    void set_max_iterations(int iterations) {
        if (iterations < 0) {
            LDPC_THROW("max_iterations must be non-negative");
        }
        max_iterations = iterations;
        ++config_version;
    }
    bool get_check_syndrome() const { return check_syndrome; }
    BpSchedule get_schedule() const { return schedule; }
    BpCheckUpdate get_check_update() const { return check_update; }
    int get_bit_count() const { return pcm ? pcm->bit_count : 0; }
    int get_check_count() const { return pcm ? pcm->check_count : 0; }
    int get_edge_count() const { return pcm ? pcm->edge_count : 0; }

    // Stored serial update orders. Always a full permutation (identity by
    // default). Only the serial schedules consult these (bitwise -> bit_order
    // for columns, checkwise -> check_order for rows); flooding/single-scan
    // ignore them.
    const std::vector<int>& bit_order() const { return serial_bit_order_; }
    const std::vector<int>& check_order() const { return serial_check_order_; }

    // -----------------------------------------------------------------------
    // The layered serial schedule
    // -----------------------------------------------------------------------
    // With `layered` the two serial schedules visit the units of one layer
    // partition, layer by layer: check rows for `SerialHorizontalCheckwise`,
    // bit columns for `SerialVerticalBitwise`. The wave kernels take units that
    // share no message in the lanes of one register, and a layered order gives
    // them wide waves. The bytes are the same on every backend and thread
    // count. A layered order decodes to other bytes than the natural order
    // (utils/axis_layer_plan.hpp).
    bool layered() const noexcept { return layered_; }
    // Layer geometry of the layered order actually installed (zero when this
    // decoder is not layered): the block count and the median block size, the
    // layer-geometry fields on `KernelRequest`, so a route policy can price
    // lane packing without re-tiling the graph.
    int layer_count() const noexcept { return layer_count_; }
    std::size_t median_layer_size() const noexcept {
        return median_layer_size_;
    }

    int batch_worker_pool_size() const noexcept {
        return tls_pool_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return tls_pool_.active();
    }
    uint64_t batch_worker_pool_growth_count() const noexcept {
        return tls_pool_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept { return tls_pool_.cap(); }

#ifdef LDPC_MAINTAINED_NATIVE_BATCH_TESTING
    bool last_flat_batch_used_native_for_test() const noexcept {
        return last_flat_batch_used_native_;
    }
    size_t last_flat_batch_exceptional_reruns_for_test() const noexcept {
        return last_flat_batch_exceptional_reruns_;
    }
    size_t last_flat_batch_native_vector_bytes_for_test() const noexcept {
        return last_flat_batch_native_vector_bytes_;
    }
    size_t native_batch_scratch_capacity_for_test() const noexcept {
        size_t capacity = 0;
        for (int slot = 0; slot < tls_pool_.constructed(); ++slot) {
            capacity += tls_pool_[static_cast<size_t>(slot)]
                            .native_batch_scratch_.ids.capacity();
        }
        return capacity;
    }
#endif

    // Whether this decoder's serial-horizontal rounds take the fused kernel.
    // The one predicate every caller of the two round siblings branches on.
    bool serial_check_row_pairs_enabled() const noexcept {
        return !serial_check_pair_plan_.empty();
    }
    // The steps of the row-pair plan: fused pairs of commuting
    // rows and lone rows. Zero when the plan declined (see
    // bp_row_pair_plan.hpp for both gates). The plan is a function
    // of the order: a layered order's adjacent rows are in one
    // layer and therefore commute, so the layered binding fuses
    // them. The count is a route fact that a caller and a test
    // can read.
    int serial_check_row_pair_steps() const noexcept {
        return static_cast<int>(serial_check_pair_plan_.size() / 2U);
    }

protected:
    // The maintained dispatcher and the native executor share the same
    // immutable execution boundary. Worker clones copy this cheap executor;
    // `pcm` is a non-owning convenience pointer into its stable plan graph so
    // the schedule kernels retain their compact existing reads.
    bp_detail::BpExecutor<T> executor_;
    // `backend=`: the decoder's own ISA upper bound. `forced == false` is
    // `auto`, which caps nothing and lets the route policy choose.
    runtime::CpuSimdBackend backend_cap_ = runtime::CpuSimdBackend::Avx512;
    bool backend_forced_ = false;
    const PCM* pcm;
    const PCM& immutable_pcm() const noexcept { return *pcm; }
    const detail::PcmGraphPtr& immutable_graph() const noexcept {
        return executor_.plan().graph();
    }
    // -----------------------------------------------------------------------
    // Serial update orders (configuration, not per-shot scratch)
    // -----------------------------------------------------------------------
    // Permutations of [0, bit_count) / [0, check_count) walked by the serial
    // schedules. Always full permutations: identity by default or a validated
    // copy of a supplied order. Copied into worker clones
    // (CloneTag ctor + sync_thread_local_decoder). Retrievable via
    // bit_order()/check_order().
    std::vector<int> serial_bit_order_;
    std::vector<int> serial_check_order_;
    // R = 2 commuting-row pair plan of serial_check_order_, two ints per
    // executed step (see bp_row_pair_plan.hpp for the encoding and the
    // byte-neutrality argument). Derived state: it is a function of the
    // PCM and the order alone, is rebuilt whenever either can
    // have moved, and is copied into worker clones.
    // Empty means "no adjacent pair commutes" and the round keeps the plain
    // row-at-a-time loop; it is also empty on every non-checkwise schedule,
    // which is the only reason a flooding decoder pays nothing for it.
    std::vector<int> serial_check_pair_plan_;

    // The layered schedule's configuration; see `layered()`.
    // `layer_groups_` is the caller's own `layers=` list, empty when the
    // partition is the canonical colouring's. It is retained because
    // `set_schedule()` can move the layered order to the
    // other axis, and the caller's groups are the only thing that can
    // reproduce it there. The two geometry fields describe the partition
    // that is installed on the current axis and are zero when this decoder is
    // not layered.
    bool layered_ = false;
    // Whether the caller supplied `layer_groups_` at all. Not `!empty()`: an
    // empty supplied list is a cover of nothing and must reach the plan to be
    // refused by name, which it could not if the empty value were the
    // sentinel for "unsupplied".
    bool layers_supplied_ = false;
    std::vector<std::vector<int>> layer_groups_;
    int layer_count_ = 0;
    std::size_t median_layer_size_ = 0;

    // Materialise one stored order: validated copy when `supplied` is non-null,
    // identity otherwise.
    static void build_serial_order(std::vector<int>& order_out,
                                   const std::vector<int>* supplied,
                                   int n,
                                   const char* name);
    // Rebuild serial_check_pair_plan_ from the current PCM and check order.
    // Cheap (one O(edge_count) pass) and called only where one of those two
    // can have changed: construction and set_schedule().
    void refresh_serial_check_pair_plan();
    void refresh_serial_order_identity() noexcept;
    // The layered order in two halves.
    //
    // `build_layered_plan(s)` is pure: it resolves the axis `s` visits, builds
    // the shared layer plan for that axis (utils/axis_layer_plan.hpp) and
    // therefore validates a caller-supplied cover against it, and touches
    // nothing this decoder owns. Every way the layered request can fail (a
    // non-serial schedule, a cover that is not a cover of the new axis)
    // fails here. `adopt_layered_plan` then commits, and cannot fail.
    //
    // Why: `set_schedule` promises that a rejected transition is a pure
    // rejection, and a supplied cover on a non-square matrix is exactly a
    // transition that can be legal on one axis and malformed on the other.
    // Validating after the commit would leave the decoder reporting the new
    // schedule with the old order and geometry: the state that contract
    // exists to make unreachable.
    std::shared_ptr<const axis_layering::AxisLayerPlan> build_layered_plan(
        BpSchedule requested) const;
    // Install a plan built for `horizontal`: the layered order on that axis,
    // identity on the other (a layered decoder visits one axis, and a stale
    // layered permutation on the other would make `bit_order()` /
    // `check_order()` report a partition it is not running), the three
    // geometry fields, and the route table asked once with the real geometry.
    void adopt_layered_plan(
        const std::shared_ptr<const axis_layering::AxisLayerPlan>& plan,
        bool horizontal);
    // Rebuild the node-lane layout and re-price its adoption from the current
    // PCM, check order, schedule, layer geometry and backend cap.
    // Configuration, not per-shot scratch: the callers that read the answer
    // sit inside parallel regions.
    void refresh_horizontal_wave_plan();

    // -----------------------------------------------------------------------
    // Schedule dispatch (schedules/schedule_dispatch.tpp)
    // -----------------------------------------------------------------------
    // All knowledge about which schedules exist is centralised there; the
    // rest of the decoder only asks these three questions.

    // Resolve a (schedule, check_update) pair to its kernel, or throw if the
    // pair is unsupported. Pure: touches no member state, which is what lets
    // the public setters validate a transition before committing to it.
    // `round_minimum_history` selects the history instantiation of the
    // driver; ProductSumProbabilityRatios has none and refuses it by name.
    static DecodeFunc resolve_decode_func(BpSchedule schedule,
                                          BpCheckUpdate check_update,
                                          bool round_minimum_history = false);
    // Bind decode_func to the kernel matching schedule + check_update (and
    // this decoder's own history flag).
    void bind_decode_func();
    // Whether this CPU decoder can execute the given schedule at all.
    static bool is_supported_schedule(BpSchedule s);

    // -----------------------------------------------------------------------
    // Flooding kernels
    // -----------------------------------------------------------------------

    // The ratio domain's start, and its kernels of one row and of one bit
    // (schedules/flooding.tpp).
    void initialize_flooding_probability_ratio_messages();
    void update_flooding_check_node_probability_ratios(int r, detail::SyndromeView syndrome);
    void update_flooding_bit_node_probability_ratios(int c);
    // One check of product-sum, on the row in check_tanh_scratch, for flooding
    // and the horizontal order (schedules/single_scan_flooding.tpp).
    template <bool (*Negative)(T)>
    void update_product_sum_row(int row_len, bool parity);
    // The fused min-sum flooding body (schedules/single_scan_flooding.tpp).
    // Without EdgeRows it is the scalar body; EdgeRows processes each round on
    // the flooding edge object (flooding_edge_simd_active()).
    // kHistory folds each completed round's posterior into the history plane.
    template <bool EdgeRows, bool kHistory = false>
    std::vector<uint8_t>& decode_fused_flooding_min_sum(
        detail::SyndromeView syndrome);

    // -----------------------------------------------------------------------
    // Serial-vertical helpers (schedules/serial_vertical_bitwise.tpp)
    // -----------------------------------------------------------------------
    // The order of the columns as the sweeps read it. column_visit() is the
    // EveryLayer policy's order where that policy tests convergence.
    void refresh_column_visit();
    bpsimd::ColumnVisit column_visit() const;
    // One min-sum iteration; true where `hook` ended it.
    bool run_vertical_sweeps(detail::SyndromeView syndrome,
                             bpsimd::ColumnHook hook = {});
    // Product-sum bitwise helpers. The shipped kernel keeps each edge's
    // current phi/sign contribution alongside the per-row accumulators so the
    // hot path can remove old contributions without recomputing phi(old_b2c).
    void rebuild_vertical_product_sum_cache();

    // -----------------------------------------------------------------------
    // Serial-horizontal helpers (schedules/serial_horizontal_checkwise.tpp)
    // -----------------------------------------------------------------------
    // Seed the posterior from the channel priors before a checkwise iteration
    // run (no bit-to-check buffer). The check-to-bit messages are not
    // cleared: the first iteration of each shot reads them as +0 without loading.
    void initialize_checkwise_messages();

    // -----------------------------------------------------------------------
    // Convergence helpers shared by all schedules (support/syndrome_check.tpp)
    // -----------------------------------------------------------------------

    // Does the current hard decision reproduce the requested syndrome?
    bool syndrome_satisfied(detail::SyndromeView syndrome) const;
    // Resolve from live public channel state; classification remains literal.
    bool allows_zero_syndrome_shortcut() const noexcept;
    // Zero-budget decode target used by decode() before schedule dispatch.
    // Publishes fresh channel-prior hard/soft state for post-processors
    // without broadening the public schedule-driver surface.
    std::vector<uint8_t>& decode_no_iterations(
        detail::SyndromeView syndrome);
    // Publish the trivial all-zero decode without running any iterations.
    void publish_zero_syndrome_state();
    // The status half of publish_zero_syndrome_state() alone (converged at
    // iteration zero, no mid-iteration stop) with the three prior copies left
    // unpublished. For an owner that reads no copy of this decoder's after a
    // zero-syndrome shot: the serial ensemble publishes member zero in full
    // and every other member through this.
    void publish_zero_syndrome_status() noexcept;
    // Refresh the full `decoding` bit vector from `decoding_llrs` using the
    // strict (v <= 0) sign rule the serial schedules require for byte-identity
    // with reference serial baselines. Shared by both serial-horizontal
    // (checkwise) kernels, which call it once after each row scan.
    void publish_strict_hard_decision();

    // -----------------------------------------------------------------------
    // Mid-iteration checkpoint tracker (support/serial_step_checkpoint.tpp)
    // -----------------------------------------------------------------------
    // Only reached when serial_step_checkpoints is set. The tracker keeps
    // `decoding` equal to the strict sign of `decoding_llrs` at every serial
    // step boundary and keeps a per-row parity of that decision, so "does the
    // current hard decision satisfy the syndrome" is an integer comparison.

    // Seed the tracker for one shot: publish the channel-prior posterior and
    // its hard decision, copy the shot-independent parity template, and count
    // the rows that disagree with this syndrome. O(bit_count + check_count)
    // per shot after the first, which builds the template in O(edge_count).
    void begin_serial_step_checkpoints(detail::SyndromeView syndrome);
    // Drop the shot-independent prior-decision/parity template. Called
    // wherever the channel priors or the PCM-derived caches move.
    void invalidate_serial_step_prior() { step_prior_valid = false; }
    // Rebuild the EveryLayer wave plan (serial_layer_order_ and
    // serial_layer_ends_) from the current schedule and serial order, or
    // clear it when the policy is off. O(edge_count); configuration only.
    void refresh_serial_layer_checkpoint_plan();
    // Re-read decoding_llrs[c], patch decoding[c] and the affected rows'
    // mismatch bits if the strict sign moved. O(1) when it did not; inlined
    // into the (cold) checkpointed iterations, which call it once per edge.
    LDPC_ALWAYS_INLINE void serial_step_publish_bit(int c);
    // Clear the check-to-bit slots of order[from..] left unwritten
    // when the first iteration stops early.
    void serial_step_clear_unvisited(const std::vector<int>& order, size_t from);
    // The patch alone, for a bit whose strict sign is known to have moved:
    // flip decoding[c] and the mismatch bits of its rows. O(column degree).
    LDPC_ALWAYS_INLINE void serial_step_flip_bit(int c);
    // The tracker's O(1) convergence answer.
    bool serial_step_satisfied() const noexcept {
        return step_unsatisfied_rows == 0;
    }

    // -----------------------------------------------------------------------
    // Channel state (bp_decoder.tpp)
    // -----------------------------------------------------------------------
    // Channel priors are stored in both LLR and ratio form because the
    // decoder supports both message domains. update_llrs() alone leaves the
    // ratios stale, under a rule that does not read them; set_check_update()
    // refreshes them for the rule that does.

    void set_channel_llrs_from_probs(const std::vector<T>& channel_probs);
    void set_channel_llrs_from_llrs(const std::vector<T>& llrs);
    template <typename Source>
    void load_llrs(std::span<const Source> llrs);
    // The LLR fact a batch call reads, computed once per channel write.
    void refresh_channel_facts() noexcept;
    void set_channel_ratios_from_probs(const std::vector<T>& channel_probs);
    void set_channel_ratios_from_llrs(const std::vector<T>& llrs);
    void follow_channel_llrs();
    // Decide whether the current iteration should trigger a convergence check.
    bool should_check_syndrome(int iter) const;
    // The serial-horizontal min-sum round's convergence test. Where a round
    // defers its hard row it tests the posterior itself and publishes
    // `decoding` only on success; the bytes a shot ends with are unchanged,
    // and a caller stepping rounds itself publishes what it reads
    // (publish_deferred_hard_row).
    bool horizontal_round_defers_hard_row() const noexcept;
    bool horizontal_round_converged(detail::SyndromeView syndrome);
    void publish_deferred_hard_row() {
        if (horizontal_round_defers_hard_row()) {
            publish_strict_hard_decision();
        }
    }
    // Copy the active posterior view into the public decoding_llrs buffer.
    void publish_decoding_llrs(const T* active_llrs);
    // Publish an active probability-ratio posterior and its exact signed-LLR
    // representation. The conversion runs once at decode exit, never in the
    // row/edge hot loops, so post-processors always receive current soft data.
    void publish_decoding_ratios(const T* active_ratios);

    // -----------------------------------------------------------------------
    // Numeric helpers (support/message_transforms.tpp)
    // -----------------------------------------------------------------------
    // These wrap the shared, backend-agnostic primitives in
    // shared/bp_numerics.hpp - the configured-transform members bind decoder
    // state, the static members forward to them for short call sites inside
    // the kernels. All of them inline away to nothing.

    T apply_min_sum_clamp(T value) const;
    T finish_product_sum_llr_message(T magnitude, bool negative) const;
    T apply_product_sum_signed_transform(T value) const;
    bool has_product_sum_transform() const;
    T apply_product_sum_ratio_transform(T ratio) const;

    static int checked_interval(int interval);
    static void check_min_sum(BpCheckUpdate update, T offset, T normalization, T clamp);
    static void check_product_sum(BpCheckUpdate update, T offset, T normalization, T clamp);
    static T normalize_min_sum_clamp(T value);
    static T normalize_product_sum_clamp(T value);
    static T prob1_to_ratio(T p);
    static T llr_to_ratio(T llr);
    static T ratio_to_E(T ratio);
    static T E_to_ratio(T e_value);
    static T clamp_ratio(T ratio);
    static T clamp_tanh_arg(T value);
    static T product_sum_phi(T magnitude);
    static T product_sum_phi_inverse(T phi_value);
    static T clamp_value(T value, T lo, T hi);
    static bool llr_is_nonpositive(T value);
    static uint8_t hard_decision_from_llr(T value);
    static uint8_t hard_decision_from_ratio(T ratio);

    // -----------------------------------------------------------------------
    // Batch validation and thread-count helpers (bp_decoder.tpp,
    // support/thread_local_clone.tpp)
    // -----------------------------------------------------------------------

    void validate_syndrome(detail::SyndromeView syndrome) const;
    void validate_syndrome_batch(const std::vector<std::vector<uint8_t>>& syndromes) const;
    void validate_syndrome_batch(detail::SyndromeRowsView syndromes) const;
    // The engine, over row sources: it reads
    // `syndromes.row(shot)` and writes `out.row(shot)`, and never addresses
    // the batch as a whole, so the flat views and the nested ones (the direct
    // row path) both satisfy it. Input validated, output allocated and
    // initialised by the
    // caller: this body writes every byte of every row it is given (see
    // batch_decode_flat() and the nested entries for the two providers).
    template <typename InRows, typename OutRows>
    void run_batch_rows(InRows syndromes,
                        OutRows out,
                        std::vector<int>* out_iters,
                        int num_threads,
                        bool logical_output,
                        const syndrome_detail::ZeroSyndromeClassification* classification,
                        std::vector<uint8_t>* out_converged = nullptr);
    int resolve_thread_count(int num_threads) const;
    // Activate one synchronised decoder clone per worker under the shared
    // frozen, grow-only pool rule; returns the active prefix for this call.
    int prepare_tls_decoders(int thread_count, size_t shots);
    int prepare_native_tls_decoders(int thread_count,
                                    size_t shots,
                                    size_t id_block,
                                    size_t workspace_bytes);
    bp_detail::BpNativeAdoptionPolicy<T> native_adoption_policy()
        const noexcept;
    bpsimd::EngineArgs<T> native_batch_args(bool logical_output) const;

    // -----------------------------------------------------------------------
    // Degree-derived scratch space
    // -----------------------------------------------------------------------
    // Sized once from the maximum row/column degree in rebuild_caches() and
    // reused by every iteration, so the kernels never allocate. The
    // prefix/suffix product buffers let check updates compute all
    // "product excluding edge i" terms in O(degree) rather than O(degree^2).

    // One row of the product-sum check update: its incoming messages, then
    // tanh(|message| / 2), then its outgoing messages.
    std::vector<T> check_tanh_scratch;
    // Running prefix products for the exclude-one-edge product trick.
    std::vector<T> check_prefix_prod_scratch;
    // Per-row E-domain values for the ratio check update.
    std::vector<T> check_E_scratch;
    // Prefix products for the ratio-domain bit-node update (column-sized).
    std::vector<T> bit_prefix_prod_scratch;
    // Per-row message signs for the product-sum check update.
    std::vector<uint8_t> check_sign_scratch;
    // Serial-vertical min-sum: the running value of each row. Sized by the
    // shot, so a decoder that never runs the schedule allocates none.
    std::vector<T> vertical_running_;
    // Per-check phi sums and sign parity for serial-vertical product-sum.
    // Sized at the owning product-sum cache rebuild and retained. The shipped
    // kernel also fills the per-edge phi/sign arrays so removing an old edge
    // contribution avoids recomputing its phi value.
    std::vector<T> vertical_product_phi_sums;
    std::vector<T> vertical_product_edge_phi;
    std::vector<uint8_t> vertical_product_sign_parity;
    std::vector<uint8_t> vertical_product_edge_sign;

#ifndef NDEBUG
    // Debug-build spot check that the degree caches match the PCM.
    void debug_validate_degree_cache() const;
#endif

    // Row/column degrees cached from the PCM so kernels avoid recomputing
    // csr_ptr differences, plus the maxima used to size the scratch buffers.
    std::vector<int> row_degree;
    std::vector<int> col_degree;
    int max_row_degree = 0;
    int max_col_degree = 0;
    // Per-row message signs for the min-sum check update.
    std::vector<uint8_t> row_sign_scratch;

    // -----------------------------------------------------------------------
    // Serial-vertical additions - placed after every member the
    // horizontal and flooding kernels touch, so a horizontal-only decoder's
    // hot degree caches and scratch buffers keep their offsets.
    // -----------------------------------------------------------------------

    // Serial-vertical min-sum: of the column being updated, the partial
    // posteriors and then the check-to-bit messages, max_col_degree of each.
    // Sized by the shot.
    std::vector<T> vertical_partial_scratch;

    // -----------------------------------------------------------------------
    // Mid-iteration checkpoint tracker - placed after every member the
    // default kernels touch, for the same reason the parking block above is: a
    // decoder that never enables the policy must not have the hot degree
    // caches pushed along by state it never reads.
    // -----------------------------------------------------------------------

    // Per check row, the parity of the current hard decision XOR this shot's
    // syndrome bit (1 = the row is unsatisfied), maintained incrementally
    // across an iteration, so a flip reads no syndrome. Empty until the policy is
    // enabled.
    std::vector<uint8_t> step_row_mismatch;
    // Number of rows whose mismatch bit is set. The hard decision satisfies
    // the syndrome exactly when this is zero.
    int step_unsatisfied_rows = 0;
    // Shot-independent start state. Every serial min-sum shot starts from
    // decoding_llrs == channel_llrs, so the prior hard decision and its row
    // parities are a function of (PCM, channel) alone: building them once and
    // copying turns an O(edge_count) per-shot seed into O(bit + check count).
    std::vector<uint8_t> step_prior_decision;
    std::vector<uint8_t> step_prior_parity;
    bool step_prior_valid = false;
    // The tracker is on; see set_serial_layer_checkpoints(). Opt-in and not
    // output-neutral: support/serial_step_checkpoint.tpp.
    bool serial_step_checkpoints = false;
    // EveryLayer (set_serial_layer_checkpoints): the tracker above is tested
    // only at the wave ends below. `serial_layer_order_` is the serial order
    // sorted stably by dependency wave (axis_layering's level sets, the
    // sequence the CUDA member loop runs) and `serial_layer_ends_[w]` the
    // exclusive end of wave w in it. Derived state, rebuilt with the order.
    bool serial_layer_checkpoints = false;
    std::vector<int> serial_layer_order_;
    std::vector<int> serial_layer_ends_;
    // True when a checkpoint ends the last iteration before the final wave.
    // The ensemble counts these stops. The flag never affects a decision.
    bool last_stop_was_mid_iteration = false;

    // The slots of the custom bit order and of serial_layer_order_ on the
    // serial-vertical schedule (simd/vertical_sweeps.hpp); null for the natural
    // order. Clones share them.
    std::shared_ptr<const bpsimd::ColumnVisitPlan> column_visit_;
    std::shared_ptr<const bpsimd::ColumnVisitPlan> column_layer_visit_;

    // -----------------------------------------------------------------------
    // Horizontal node-as-lane device state (simd/horizontal_wave.hpp)
    // -----------------------------------------------------------------------

    // Shared with every worker clone: a clone copies the parent's check order
    // and shares its PCM, so the tiling is the same tiling and
    // re-deriving it per worker would be an identical answer at full price.
    std::shared_ptr<const bp_simd::HorizontalWaveLayout>
        horizontal_wave_layout_;
    // Per-decoder mutable state (the slot-major messages and the per-tile
    // syndrome masks); never shared, allocated only where the route adopts.
    std::unique_ptr<bp_simd::HorizontalWaveStateF32> horizontal_wave_state_;
    bp_simd::HorizontalWaveDecision horizontal_wave_decision_;
    bool horizontal_wave_enabled_ = true;
    // Public BP owners maintain this array row by row, in CSR order, or in the
    // order of horizontal_edge_rows_ where those run. The node lane exports its
    // own slab through check_to_bit_messages(). Serial-vertical min-sum does not
    // write it.
    std::vector<T> check_to_bit_msgs;
    // Where check_to_bit_messages() puts the device's slab, or the rows of
    // ordered edges, in CSR order. Mutable because the accessor is const and
    // this is a cache fill: the value it publishes is a pure function of
    // what the last round wrote.
    mutable std::vector<T> horizontal_wave_edge_major_;

    // -----------------------------------------------------------------------
    // Horizontal edge-as-lane SIMD (simd/horizontal_edge.hpp).
    // -----------------------------------------------------------------------

    bool horizontal_edge_simd_enabled_ = true;

    // The rows of the graph in whole registers, where the edge object runs on
    // either family of schedules, and null elsewhere. They follow from the graph
    // alone, so clones share them.
    std::shared_ptr<const bp_simd::EdgeRows> horizontal_edge_rows_;
    void refresh_horizontal_edge_rows();
    // Sizes the messages and the row scratch for horizontal_edge_rows_.
    void size_horizontal_edge_buffers();
    // The part of a round's request that no round changes.
    bp_simd::EdgeRound<T> edge_round_request(detail::SyndromeView syndrome);

    // -----------------------------------------------------------------------
    // Thread-local clone machinery (support/thread_local_clone.tpp)
    // -----------------------------------------------------------------------

    // Private constructor tag used when building thread-local clones.
    struct CloneTag {};

    // Batch decode uses one decoder clone per worker so message buffers stay
    // thread-local while immutable PCM storage is shared.
    BpDecoder make_thread_local_clone_fast() const;
    void sync_thread_local_decoder(BpDecoder& dst) const;

    // Cached worker-local decoders used by OpenMP batch decode. The runtime
    // owner keeps the constructed prefix between batches while the version
    // counters below refresh each retained slot lazily.
    bp_detail::NativeBatchScratch native_batch_scratch_;
    runtime::WorkerPool<BpDecoder, detail::PoolRule> tls_pool_;
    // Version counters avoid copying unchanged config/channel state into
    // clones: sync_thread_local_decoder() only copies the blocks whose
    // counter moved since the clone last synchronised.
    uint64_t channel_version = 0;
    uint64_t config_version = 0;
    uint64_t last_channel_version = 0;
    uint64_t last_config_version = 0;

    bool last_flat_batch_used_native_ = false;
    // The last native-eligible flat batch ran every live shot on the
    // maintained single-shot route (per_shot_crossover()): it was sub-width,
    // or every one of its claims compacted below the crossover.
    bool last_flat_batch_per_shot_ = false;
    size_t last_flat_batch_exceptional_reruns_ = 0;
    size_t last_flat_batch_native_vector_bytes_ = 0;

private:
    // The horizontal device's shot start and round. The callers dispatch, for
    // the reason the checkpoint policy's do: a second exit inside the default
    // round changes its inlining on a path that never takes it.
    void begin_serial_horizontal_checkwise_min_sum_shot_wave(
        detail::SyndromeView syndrome);
    bool run_serial_horizontal_checkwise_min_sum_round_wave(
        detail::SyndromeView syndrome, int zero_based_iteration);
    // The graph view the horizontal device reads; assembled per shot, never
    // stored, so a channel or transform change cannot leave a stale view.
    bp_simd::HorizontalWaveGraphF32 horizontal_wave_graph() const;
    template <typename U>
    friend class SerialScheduleEnsemble;
    // The one body of BpLsdDecoder and BpOsdDecoder.
    template <class Family>
    friend class detail::MaintainedPipelineCore;
#ifdef LDPC_PCM_GRAPH_TESTING
    friend struct PcmGraphOwnershipTestAccess;
#endif
#ifdef LDPC_ROUND_HISTORY_TESTING
    // tests/cpp/bp_round_minimum_history.cpp reads the plane against its
    // replay reference (a friend declaration emits no code).
    friend struct RoundHistoryTestAccess;
#endif

    // Complete mutable heap ceiling for one maintained pipeline clone. Fixed
    // BP buffers are measured from their already-sized capacities; the tail
    // adds every lazy schedule allocation at its matrix-shape maximum. The
    // immutable PcmGraph, predecessor indices and wave layouts are shared
    // by the clones. The pool budget includes each worker's private
    // posterior slots and wave state. An immutable
    // integer ensemble may omit absent future float-wave state; any live
    // opaque state keeps the complete wave envelope, as do general callers.
    size_t retained_byte_ceiling(bool include_future_wave_state = true) const noexcept {
        size_t bytes = 0;
        const auto add = [&bytes](size_t value) noexcept {
            bytes = detail::retained_ceiling_add(bytes, value);
        };
        const auto add_t = [&add](const auto& values) noexcept {
            using Element = typename std::decay_t<decltype(values)>::value_type;
            add(detail::retained_ceiling_mul(values.capacity(),
                                             sizeof(Element)));
        };
        add_t(bit_to_check_msgs);
        add_t(check_to_bit_msgs);
        add_t(channel_llrs);
        add_t(decoding_llrs);
        add_t(decoding_llrs_old);
        add_t(channel_ratios);
        add_t(decoding_ratios);
        add_t(decoding_ratios_old);
        add_t(decoding);
        add_t(logical_decoding);
        add_t(decision_row_parity_);
        add_t(logical_pack_scratch_);
        add_t(serial_bit_order_);
        add_t(serial_check_order_);
        add_t(serial_check_pair_plan_);
        add_t(check_tanh_scratch);
        add_t(check_prefix_prod_scratch);
        add_t(check_E_scratch);
        add_t(bit_prefix_prod_scratch);
        add_t(check_sign_scratch);
        add_t(vertical_running_);
        add_t(vertical_product_phi_sums);
        add_t(vertical_product_edge_phi);
        add_t(vertical_product_sign_parity);
        add_t(vertical_product_edge_sign);
        add_t(row_degree);
        add_t(col_degree);
        add_t(row_sign_scratch);
        add_t(vertical_partial_scratch);
        add_t(step_row_mismatch);
        add_t(step_prior_decision);
        add_t(step_prior_parity);
        add_t(serial_layer_order_);
        add_t(serial_layer_ends_);
        add_t(horizontal_wave_edge_major_);
        add_t(round_minimum_llrs_);
        add(detail::retained_ceiling_mul(
            logical_pcm.csr_ptr.capacity() + logical_pcm.csr_ind.capacity() +
                logical_pcm.csc_ptr.capacity() +
                logical_pcm.csc_edge.capacity() +
                logical_pcm.csc_ind.capacity(),
            sizeof(int)));

        const size_t bits = static_cast<size_t>(std::max(0, pcm->bit_count));
        const size_t checks =
            static_cast<size_t>(std::max(0, pcm->check_count));
        const size_t edges = static_cast<size_t>(std::max(0, pcm->edge_count));
        // The running values of vertical min-sum and the row and edge phi and
        // sign arrays of product-sum are sized when that update first runs.
        // Price them even on a cold H owner: this general ceiling still covers
        // later public schedule changes.
        size_t lazy = detail::retained_ceiling_mul(checks, sizeof(T));
        lazy = detail::retained_ceiling_add(
            lazy, detail::retained_ceiling_mul(
                      detail::retained_ceiling_add(checks, edges),
                      sizeof(T) + sizeof(uint8_t)));
        lazy = detail::retained_ceiling_add(
            lazy, detail::retained_ceiling_mul(bits, 3U));
        // The logical pack scratch: one byte per eight bits, in whole words.
        lazy = detail::retained_ceiling_add(
            lazy, detail::retained_ceiling_mul(
                      static_cast<size_t>(gf2_words(pcm->bit_count)), 8U));
        lazy = detail::retained_ceiling_add(
            lazy, detail::retained_ceiling_mul(
                      static_cast<size_t>(std::max(0, max_col_degree)),
                      2U * sizeof(T)));
        if (include_future_wave_state || horizontal_wave_state_) {
            // Width-16 horizontal node-lane state, a per-worker allocation
            // bounded by its own adoption rule: the slot-major message slab is
            // (lane slots) floats and the padding ceiling is exactly the
            // statement that lane slots stay under 1.3 per real edge, so two
            // edge images is an envelope with room. The tile-local pass-one
            // cache is one image of the widest tile (max row degree x 16 floats)
            // and the per-tile syndrome masks are one dword per tile, at most
            // one tile per check row.
            lazy = detail::retained_ceiling_add(
                lazy, detail::retained_ceiling_mul(edges, 2U * sizeof(float)));
            lazy = detail::retained_ceiling_add(
                lazy, detail::retained_ceiling_mul(
                          static_cast<size_t>(std::max(0, max_row_degree)),
                          16U * sizeof(float)));
            lazy = detail::retained_ceiling_add(
                lazy, detail::retained_ceiling_mul(checks, sizeof(uint32_t)));
        }
        lazy = detail::retained_ceiling_add(lazy, 1024U);
        // Geometric capacity allowance for all lazy vectors.
        return detail::retained_ceiling_add(
            bytes, detail::retained_ceiling_mul(2U, lazy));
    }

    // Composed owners that already captured a graph use this constructor so
    // every member/worker aliases the same immutable
    // storage. Public callers keep the PCM overload.
    explicit BpDecoder(detail::PcmGraphPtr graph,
                       ChannelInput channel_input,
                       int max_iterations_,
                       bool check_syndrome_,
                       int syndrome_check_interval_,
                       T min_sum_offset_,
                       T min_sum_normalization_,
                       T min_sum_clamp_,
                       T product_sum_offset_,
                       T product_sum_normalization_,
                       T product_sum_clamp_,
                       const std::vector<int>* bit_order,
                       const std::vector<int>* check_order,
                       BpSchedule schedule_,
                       BpCheckUpdate check_update_,
                       bool layered = false,
                       const std::vector<std::vector<int>>* layers = nullptr);
    // The language binding's route to batch_decode_flat() below, so a caller's
    // NumPy block reaches the engine without any public batch signature
    // gaining a flat overload. See decoders/core/detail/flat_rows.hpp.
    friend struct detail::FlatBatchAccess;

    // Batch preflight has already validated every input row. This exact-row
    // entry point suppresses only the schedule driver's otherwise redundant
    // validation scan; public single-shot entry points still validate.
    std::vector<uint8_t>& decode_prevalidated(
        detail::SyndromeView syndrome, bool nonzero);
    syndrome_detail::PreparedRow prepare_syndrome(
        detail::SyndromeView syndrome) const;
    // Precondition: allows_zero_syndrome_shortcut() is true.
    // The row the caller has already classified as all-zero. Every schedule
    // answers such a row the same way (`publish_zero_syndrome_state()` and
    // return, before any message state is touched), but each finds out by
    // walking the row itself. The ensemble walks every row once, in the pass
    // that validates the batch, and its multi-member routes answer a zero
    // shot from that answer alone. This entry point is the maintained M = 1
    // bypass's: the driver's own shot-boundary work followed by that same
    // publication, so the bypass pays one walk like every other route and
    // publishes the identical state.
    std::vector<uint8_t>& decode_prevalidated_zero_syndrome();
    // The flat batch entry point. Private, like every other flat entry in
    // this tree: the ensemble's one-member bypass (the production route for
    // M = 1) and the bindings (detail::FlatBatchAccess) call it with a block
    // they already hold, so nothing is packed. The nested entry points hand
    // their rows to run_batch_rows() directly. `out` must already address
    // `syndromes.shots` rows of the route's width; every byte is written, and
    // the block is zeroed if the call raises.
    void batch_decode_flat(detail::SyndromeRowsView syndromes,
                           detail::MutableRowsView out,
                           std::vector<int>* out_iters,
                           int num_threads,
                           bool logical_output,
                           std::vector<uint8_t>* out_converged = nullptr,
                           const syndrome_detail::ZeroSyndromeClassification*
                               prevalidated_classification = nullptr,
                           bool allow_native = true);

    // Friend-only serial min-sum stepping surface. The maintained complete
    // decode drivers and SerialScheduleEnsemble's batch-one persistent team
    // both delegate to these exact begin/round helpers, keeping iteration
    // arithmetic and convergence publication in one implementation per axis.
    void begin_serial_horizontal_checkwise_min_sum_shot();
    bool run_serial_horizontal_checkwise_min_sum_round(
        detail::SyndromeView syndrome, int zero_based_iteration);
    // The edge-as-lane round of the maintained driver and of the ensemble's
    // member loops (its batch-one route where the node-lane device declines).
    // It walks the same serial_check_order_ on the edge object (AVX2 or
    // NEON). Where serial_horizontal_edge_simd_active() is false it delegates
    // to the paired or scalar round.
    bool run_serial_horizontal_checkwise_min_sum_round_edge_simd(
        detail::SyndromeView syndrome, int zero_based_iteration);
    // The edge round's row body over a caller's span of rows, with no
    // convergence test. The edge round passes serial_check_order_ and
    // check_tanh_scratch; the ensemble's layer-split member team passes one
    // sub-thread's rows of one commuting wave and that sub-thread's own pass-1
    // posterior cache (EdgeRows::widest), so the threads of one member never
    // share a cache. `initial_round` is the shot's first round.
    // Precondition: serial_horizontal_edge_simd_active().
    void run_serial_horizontal_checkwise_min_sum_rows_edge_simd(
        detail::SyndromeView syndrome, std::span<const int> rows,
        bool initial_round, T* posterior_scratch);
    // The edge round's boundary: the iteration count and, on a round that
    // checks, the strict hard decision and the syndrome test. Returns whether
    // the round converged.
    bool finish_serial_horizontal_checkwise_min_sum_round(
        detail::SyndromeView syndrome, int zero_based_iteration);
    // The shot start and the round boundary above, split by bit range for
    // that team, one range a thread:
    //   * begin_..._shot_bits: the posterior of bits [first, last) starts at
    //     the channel prior; the one call per shot that passes `round_state`
    //     also resets the round state;
    //   * fold_strict_hard_decision: the strict hard decision of bits
    //     [first, last), its nonzero decisions folded into `parity`
    //     (check_count bytes, cleared here) through the CSC;
    //   * finish_..._round_folded: finish_..._round with the syndrome test
    //     answered by the XOR of `count` such rows, `stride` bytes apart and
    //     accumulated into the first, which is the whole fold. Called by one
    //     thread after every range is folded, and only on a round that checks
    //     (should_check_syndrome).
    void begin_serial_horizontal_checkwise_min_sum_shot_bits(
        int first, int last, bool round_state);
    void fold_strict_hard_decision(int first, int last,
                                   std::uint8_t* parity);
    bool finish_serial_horizontal_checkwise_min_sum_round_folded(
        detail::SyndromeView syndrome, int zero_based_iteration,
        std::uint8_t* parities, int count, std::size_t stride);
    // R = 2 fused sibling of the horizontal round above: the
    // callers choose, on serial_check_row_pairs_enabled(). It
    // executes the same iteration in the same order with the adjacent commuting
    // pairs of the compiled plan fused; see
    // schedules/serial_horizontal_row_pair_kernel.tpp for why it is a separate
    // function and bp_row_pair_plan.hpp for why it changes no byte.
    // Reached only when a plan was adopted, which is also the only state in
    // which it is correct.
    bool run_serial_horizontal_checkwise_min_sum_round_paired(
        detail::SyndromeView syndrome, int zero_based_iteration);
    void begin_serial_vertical_bitwise_min_sum_shot();
    bool run_serial_vertical_bitwise_min_sum_round(
        detail::SyndromeView syndrome, int zero_based_iteration);

    // The two round drivers above dispatch to these EveryLayer rounds, which are
    // functions of their own on both axes:
    //
    //  * horizontal: the row loop with a checkpoint after each complete wave;
    //  * vertical: the default round's sweeps with a hook after each column.
    //
    // tests/ensembles/test_serial_ensemble_step_policy.py compares both with a reference
    // of the wave order.
    //
    // The callers choose between a default round and its checkpointed
    // sibling. Each carries LDPC_NOINLINE (a single-call-site
    // inline would otherwise pull an opt-in body into a hot
    // caller); they are defined in the unit bp_decoder.hpp
    // includes last, after the kernels of the default rounds. Not
    // LDPC_COLD: that also compiles a body for size, and these
    // bodies are a checkpointed member's whole round.
    LDPC_NOINLINE bool
    run_serial_horizontal_checkwise_min_sum_round_checkpointed(
        detail::SyndromeView syndrome, int zero_based_iteration);
    LDPC_NOINLINE bool serial_vertical_bitwise_min_sum_checkpointed_round(
        detail::SyndromeView syndrome, int zero_based_iteration);
    // The checkpointed horizontal round on the edge object: the rows of a wave
    // of serial_layer_order_ run one at a time, each row's columns are patched
    // into the tracker, and the tracker is tested at the end of the wave.
    // Entered by the checkpointed round above when
    // serial_horizontal_edge_simd_active().
    LDPC_NOINLINE bool run_serial_horizontal_checkwise_min_sum_round_checkpointed_edge(
        detail::SyndromeView syndrome, int zero_based_iteration);

    // Configuration-only identity sentinels, kept after the hot state so
    // adopting an ordered batch does not shift maintained kernel members.
    // Clones copy them; native calls never rescan or copy either order.
    bool serial_bit_order_identity_ = true;
    bool serial_check_order_identity_ = true;
    // The channel fact kept here for the same reason: no channel LLR is
    // negative (the LLR half of the zero-syndrome shortcut).
    // refresh_channel_facts() sets it on each channel write; clones copy it
    // with the channel.
    bool channel_llr_shortcut_ = true;
    // Whether channel_llrs is newer than channel_ratios.
    bool channel_ratios_stale_ = false;

    // Row-parity scratch of the plain convergence test (one byte per row),
    // sized at its first use and reused. At the end of the class for the
    // reason the checkpoint flags are: a field added mid-class shifts every
    // member the serial-vertical kernel reads.
    mutable std::vector<uint8_t> decision_row_parity_;
    // The packed hard decision of the word-plan logical publication (eight
    // bytes per plan word), sized at its first use and reused; at the end of
    // the class for the same reason.
    mutable std::vector<uint8_t> logical_pack_scratch_;
    void project_logicals(const detail::PackedLogicalProjectionPlan& projection,
                          detail::SyndromeView decoding_in,
                          detail::MutableRowView logical_out) const;

    // BP and ensemble workers share the PCM and own their mutable buffers.
    BpDecoder(const BpDecoder& src, CloneTag);

    // Scoped borrows and the call-scoped batch classification (released on
    // every exit, so nothing here scales with the shot count).
    syndrome_detail::ValidatedRowMarker prepared_row_marker_;
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    syndrome_detail::RetainedClassification batch_classification_;

    // -----------------------------------------------------------------------
    // The round-minimum history plane (decoders/core/llr_history.hpp)
    // -----------------------------------------------------------------------
    // Kept only when an owner asks for it (the maintained BP+OSD/BP+LSD
    // core, or the serial ensemble's one-member bypass on its direct decoder,
    // both friends) and never by the bare decoder. The bound
    // driver is then the kHistory instantiation: it resets the plane at the
    // shot boundary and folds each completed, unconverged round's posterior
    // in. decoding_llrs stays the final posterior either way.

    // Turn the plane on (sized to the bit count, kHistory drivers bound) or
    // off (released, default drivers bound). Validate before mutate: a
    // ratio-domain decoder refuses it and nothing moves.
    void set_round_minimum_history(bool enabled);
    bool round_minimum_history() const noexcept {
        return round_minimum_history_;
    }
    // The shot boundary of a kHistory driver. The span is re-taken here, so a
    // copied or moved decoder never reads another object's plane.
    void reset_round_history() noexcept {
        round_history_.row = round_minimum_llrs_.data();
        history_reset(round_history_, round_minimum_llrs_.size());
    }
    // One completed, unconverged round: `posterior` is the round's row.
    void fold_round_history(const T* posterior) noexcept {
        history_update(round_history_, posterior);
    }
    // The row a failed shot hands to repair: the plane once this shot
    // completed a round, its final/prior posterior otherwise. The
    // zero-budget prior route runs no driver, so it never resets the plane;
    // `iterations_run` is that shot's own zero and keeps a previous shot's
    // plane from being read.
    std::span<T> round_history_handoff() noexcept {
        const T* row = iterations_run > 0
                           ? history_handoff(round_history_,
                                             decoding_llrs.data())
                           : decoding_llrs.data();
        return row == decoding_llrs.data() ? std::span<T>(decoding_llrs)
                                           : std::span<T>(round_minimum_llrs_);
    }

    // At the end of the class for the layout reason above.
    bool round_minimum_history_ = false;
    std::vector<T> round_minimum_llrs_;
    LlrHistory<T> round_history_{};
};

}  // namespace ldpc

// ---------------------------------------------------------------------------
// Implementation units
// ---------------------------------------------------------------------------
// BpDecoder is header-only, so its implementation is pulled in here. Each
// unit defines member functions of the class declared above; the grouping
// mirrors the section comments in the declaration. When adding a new
// schedule, include its .tpp at the end of this list (order between the
// units does not matter for correctness - they are all template member
// definitions - but keeping setup, support, dispatch, then schedules makes
// the assembly easy to follow).
#include "bp_decoder.tpp"
#include "support/message_transforms.tpp"
#include "support/logical_observables.tpp"
#include "support/syndrome_check.tpp"
#include "support/serial_step_checkpoint.tpp"
#include "support/batch_decode.tpp"
#include "support/thread_local_clone.tpp"
#include "schedules/schedule_dispatch.tpp"
#include "schedules/flooding.tpp"
#include "schedules/single_scan_flooding.tpp"
#include "schedules/serial_vertical_bitwise.tpp"
#include "schedules/serial_horizontal_checkwise.tpp"
#include "schedules/serial_horizontal_row_pair_kernel.tpp"
// The checkpoint kernels last. An opt-in kernel emitted among the shipped ones moves their code layout and the
// vertical bitwise iteration measurably notices.
#include "schedules/serial_step_checkpoint_kernels.tpp"

#endif  // LDPC_DECODERS_BP_CPU_BP_DECODER_HPP
