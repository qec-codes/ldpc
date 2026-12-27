// bp_executor.hpp
//
// BpExecutor, the one way in which BpDecoder, BpSimdDecoder and the BP+repair
// pipelines run BP. It owns a cheap copy of an immutable BpPlan and offers
// either the complete table of scalar kernels or the subset of min-sum routes
// that have vector kernels.
//
// ldpc.hpp does not include it: how a decoder executes is internal to the
// public classes.

#ifndef LDPC_DECODERS_BP_BP_EXECUTOR_HPP
#define LDPC_DECODERS_BP_BP_EXECUTOR_HPP

#include "bp_plan.hpp"
#include "cpu/simd/bp_simd_engine.hpp"
#include "../../runtime/cpu_topology.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::bp_detail {

// The same executor boundary owns both semantic backends.  MaintainedScalar
// admits the complete schedule/update table and invokes the decoder's bound
// scalar member; NativeDirect admits only the exact min-sum subset backed by
// the inter-frame/intra-shot kernels below.  Keeping the role explicit stops
// backend selection from silently narrowing the accepted public semantics.
enum class BpExecutorRole : std::uint8_t {
    MaintainedScalar,
    NativeDirect,
};

// Mutable maintained-decoder semantics stay outside BpPlan:
// max_iterations and the transforms have setters, and serial
// checkpoint/order state is clone-synchronised. Adoption
// therefore carries one explicit snapshot to
// the executor. BpPlan remains the
// authority for graph/schedule/update/logical projection; this record is the
// authority for the mutable subset the native backend must not narrow.
template <typename T>
struct BpNativeAdoptionPolicy final {
    int max_iterations = 0;
    int syndrome_check_interval = 1;
    bool check_syndrome = true;
    T min_sum_offset = T(0);
    T min_sum_normalization = T(1);
    T min_sum_clamp = T(0);
    bool serial_step_checkpoints = false;
    // Borrowed validated configuration orders; null means identity.
    const int* row_order = nullptr;
    const bpsimd::ColumnVisitPlan* col_visit = nullptr;
};

template <typename T>
class BpExecutor final {
public:
    explicit BpExecutor(
        BpPlan plan,
        BpExecutorRole role = BpExecutorRole::NativeDirect)
        : plan_(validate_at_construction(std::move(plan), role)), role_(role) {
        resolve_kernel_plan();
    }

    const BpPlan& plan() const noexcept { return plan_; }
    BpExecutorRole role() const noexcept { return role_; }

    // The decoder's resolved kernel plan, walked once. Everything the route
    // table reads except the shot count is settled here (graph shape, max
    // degrees, precision T, schedule, logical output, and this decoder's own
    // `backend=` cap), so the table is walked once, at configuration, and a
    // call is a band lookup. Handing this pointer to EngineArgs is also how
    // the per-decoder cap reaches the kernels: it is inside these answers.
    const runtime::RouteKernelPlan& kernel_plan() const noexcept {
        return kernel_plan_;
    }

    // The plan of a batch whose `workers` each sweep a block of lanes of `block_bytes` at the plan's own width: kernel_plan()
    // while these blocks fit the L3 cache that the workers share (runtime::wide_lanes_fit), else the same plan with half the
    // lanes. Both stand since configuration, so EngineArgs::kernel_plan may point at either.
    const runtime::RouteKernelPlan& batch_plan(std::size_t block_bytes, int workers) const noexcept {
        const bool wide = narrow_plan_.cross_shot.kernel == kernel_plan_.cross_shot.kernel ||
                          runtime::wide_lanes_fit(
                              block_bytes, runtime::worker_l3_bytes(static_cast<std::size_t>(workers)));
        return wide ? kernel_plan_ : narrow_plan_;
    }

    BpExecutor with_execution(BpSchedule schedule,
                              BpCheckUpdate update) const {
        BpExecutor next(plan_.with_execution(schedule, update), role_);
        // The layer geometry travels with the transition. It describes the
        // decoder's installed update order, which a schedule change does not by
        // itself invalidate: `BpDecoder::set_schedule` re-installs the layered
        // order for the new axis and states the new geometry immediately
        // after, and `set_check_update` does not move the order at all. What
        // must never happen is a transition silently dropping it, which would
        // make a layered decoder's stored plan revert to the free-permutation
        // rows without anything saying so.
        next.set_layer_geometry(layered_, layer_count_, median_layer_size_);
        return next;
    }

    // The layer geometry, stated once and baked into the stored
    // plan exactly as the backend cap is. It is not BpPlan state because it is
    // a property of the decoder's mutable update order (which is
    // clone-synchronised and can move with `set_schedule`), not of the
    // immutable graph/schedule/update triple BpPlan owns: the same line
    // `BpNativeAdoptionPolicy` is drawn along. Re-resolving is the whole of
    // applying it, so no route has to remember to ask.
    void set_layer_geometry(bool layered, std::size_t layer_count,
                            std::size_t median_layer_size) {
        layered_ = layered;
        layer_count_ = layer_count;
        median_layer_size_ = median_layer_size;
        resolve_kernel_plan();
    }
    bool layered() const noexcept { return layered_; }

    void validate_maintained_admission() const {
        if (role_ != BpExecutorRole::MaintainedScalar ||
            !BpExecutorCapabilities::maintained_scalar(
                plan_.schedule(), plan_.check_update())) {
            LDPC_THROW("unsupported BP schedule/check-update pair");
        }
    }

    void install_logical_projection(const PCM& logical_pcm) {
        plan_ = plan_.with_logical_projection(logical_pcm);
        resolve_kernel_plan();
    }
    void clear_logical_projection() noexcept {
        plan_ = plan_.without_logical_projection();
        resolve_kernel_plan();
    }

    // `backend=` arrives here. Re-resolving the stored plan is
    // the whole of applying it, which is why no route has to remember to ask.
    void set_backend_cap(bool forced, runtime::CpuSimdBackend cap) {
        plan_ = plan_.with_backend_cap(forced, cap);
        resolve_kernel_plan();
    }

    // Maintained scalar execution is the schedule/update member-pointer
    // table.  The executor owns admission and
    // verifies that the bound decoder still describes this immutable plan;
    // the pointer is therefore a backend
    // implementation detail.
    template <typename Decoder, typename DecodeFunc>
    std::vector<std::uint8_t>& run_maintained(
        Decoder& decoder, DecodeFunc decode_func,
        detail::SyndromeView syndrome) const {
        if (role_ != BpExecutorRole::MaintainedScalar) {
            LDPC_THROW("native BP executor cannot run maintained dispatch");
        }
        if (!BpExecutorCapabilities::maintained_scalar(
                plan_.schedule(), plan_.check_update()) ||
            decode_func == nullptr || decoder.schedule != plan_.schedule() ||
            decoder.check_update != plan_.check_update()) {
            LDPC_THROW("maintained BP executor plan is not bound");
        }
        return (decoder.*decode_func)(syndrome);
    }

    // Cross-shot path used by direct batch decode and failed-shot repair
    // staging. BpPlan owns a strict canonical PCM, so every eligible graph is
    // safe to hand to the vector kernels.
    void run(const bpsimd::EngineArgs<T>& args) const {
        if (role_ != BpExecutorRole::NativeDirect ||
            !BpExecutorCapabilities::native_direct(
                plan_.schedule(), plan_.check_update())) {
            LDPC_THROW("BP executor is not admitted for direct native execution");
        }
        run_native_unchecked(args);
    }

    bool admits_native_adoption(
        const BpNativeAdoptionPolicy<T>& policy) const noexcept {
        if (role_ != BpExecutorRole::MaintainedScalar ||
            !BpExecutorCapabilities::native_direct(
                plan_.schedule(), plan_.check_update()) ||
            policy.max_iterations < 0 ||
            policy.syndrome_check_interval < 1 ||
            !std::isfinite(policy.min_sum_offset) ||
            policy.min_sum_offset < T(0) ||
            !std::isfinite(policy.min_sum_normalization) ||
            !(policy.min_sum_normalization > T(0)) ||
            policy.min_sum_normalization > T(1) ||
            !std::isfinite(policy.min_sum_clamp) ||
            policy.min_sum_clamp < T(0)) {
            return false;
        }
        // Serial-step checkpoints stop mid-iteration only where the syndrome is
        // tested; with check_syndrome=False the maintained round ignores them
        // (serial_step_checkpoints && check_syndrome), and so may the engine.
        if (plan_.is_vertical() || plan_.is_layered()) {
            return !(policy.serial_step_checkpoints && policy.check_syndrome);
        }
        return true;
    }

    // The maintained owner is not allowed through run(): it must prove the
    // complete mutable-policy subset here on every adopted call. The argument
    // agreement checks prevent an eligibility predicate from approving one
    // configuration while another executes.
    void run_native_adopted(
        const bpsimd::EngineArgs<T>& args,
        const BpNativeAdoptionPolicy<T>& policy) const {
        if (!admits_native_adoption(policy)) {
            LDPC_THROW("maintained BP native adoption is not eligible");
        }
        if (args.max_iterations != policy.max_iterations ||
            args.check_interval != policy.syndrome_check_interval ||
            args.offset_q != policy.min_sum_offset ||
            args.norm_f !=
                static_cast<double>(policy.min_sum_normalization) ||
            args.row_order != policy.row_order ||
            args.col_visit != policy.col_visit ||
            args.min_sum_clamp != policy.min_sum_clamp ||
            args.check_syndrome != policy.check_syndrome ||
            args.norm_q15 != 0 ||
            args.mag_max != std::numeric_limits<T>::max() ||
            args.frac_bits != 0 || args.exceptional_out == nullptr ||
            (args.shot_count > 0 && args.shot_is_nonzero == nullptr) ||
            args.csr_ptr != plan_.csr_ptr() ||
            args.csr_ind != plan_.csr_ind() ||
            args.check_count != plan_.check_count() ||
            args.bit_count != plan_.bit_count() ||
            args.edge_count != plan_.edge_count()) {
            LDPC_THROW("maintained BP native adoption arguments do not match policy");
        }
        if (plan_.is_vertical() &&
            (args.csc_ptr != plan_.csc_ptr() ||
             args.csc_ind != plan_.csc_ind())) {
            LDPC_THROW("maintained BP native adoption CSC does not match plan");
        }
        if (args.logical_output) {
            const auto* projection = plan_.logical_projection();
            if (projection == nullptr ||
                args.logical_count != projection->logical_count() ||
                args.logical_csr_ptr !=
                    projection->csr_ptr_storage().data() ||
                args.logical_csr_ind !=
                    projection->csr_ind_storage().data()) {
                LDPC_THROW(
                    "maintained BP native adoption logical projection does not match plan");
            }
        }
        run_native_unchecked(args);
    }

    // One shot. The horizontal and the flooding schedules run the edge rows
    // where the route plan names a vector kernel; vertical runs its scalar body.
    void run_single_shot(
        const bpsimd::EngineArgs<T>& args,
        bpsimd::ScalarWorkspace<T>& scalar_workspace,
        bpsimd::VerticalWorkspace<T>& vertical_workspace) const {
        if (plan_.is_vertical()) {
            bpsimd::serial_vertical_minsum_scalar(args, &vertical_workspace);
        } else if (plan_.uses_flooding_recurrence()) {
            bpsimd::single_scan_flooding_single_shot(args, &scalar_workspace);
        } else {
            bpsimd::layered_minsum_single_shot(args, &scalar_workspace);
        }
    }

    // The ISA of the serial-vertical cross-shot band: the stored plan's
    // cross-shot kernel, which carries this decoder's own cap, or "scalar"
    // where no vector backend is available. A batch below the
    // per-shot crossover (runtime/call_shape.hpp) runs shot by shot instead,
    // and `explain()` names that route.
    const char* vertical_backend(const bpsimd::EngineArgs<T>& args) const {
        if (!plan_.is_vertical()) {
            return "n/a";
        }
        return bpsimd::vertical_vector_path_active(args)
                   ? runtime::backend_name(runtime::simd_kernel_isa(
                         kernel_plan_.cross_shot.kernel))
                   : "scalar";
    }

    // What runs one shot (select_single_shot_backend). The words, the lanes and
    // the reason below read this one selection. The lanes are zero where the
    // scalar body runs. The vertical schedule has no vector kernel for one shot.
    bpsimd::LayeredSingleShotBackend single_shot_backend_kind(
        const bpsimd::EngineArgs<T>& args) const noexcept {
        if (plan_.is_vertical()) {
            return bpsimd::LayeredSingleShotBackend::Scalar;
        }
        return bpsimd::select_single_shot_backend(
            args, plan_.uses_flooding_recurrence()
                      ? runtime::KernelSchedule::SingleScan
                      : runtime::KernelSchedule::Horizontal);
    }
    int single_shot_width(const bpsimd::EngineArgs<T>& args) const noexcept {
        return single_shot_backend_kind(args) ==
                       bpsimd::LayeredSingleShotBackend::Scalar
                   ? 0
                   : bp_simd::horizontal_edge_vector_width_for<T>();
    }
    const char* single_shot_backend(
        const bpsimd::EngineArgs<T>& args) const noexcept {
        return bpsimd::layered_single_shot_backend_name(
            single_shot_backend_kind(args));
    }
    // A stable sentence, or empty where a vector kernel runs.
    const char* single_shot_decline_reason(
        const bpsimd::EngineArgs<T>& args) const noexcept {
        if (plan_.is_vertical()) {
            return "the vector rows of one shot are those of the horizontal "
                   "and the flooding schedules; the vertical schedule runs "
                   "its scalar round";
        }
        return single_shot_backend_kind(args) ==
                       bpsimd::LayeredSingleShotBackend::Scalar
                   ? "this build, CPU or backend cap provides no vector rows "
                     "for one shot; the scalar body runs every row"
                   : "";
    }

private:
    void run_native_unchecked(const bpsimd::EngineArgs<T>& args) const {
        if (plan_.is_vertical()) {
            bpsimd::serial_vertical_minsum(args);
            return;
        }
        if (plan_.uses_flooding_recurrence()) {
            bpsimd::single_scan_flooding(args);
            return;
        }
        bpsimd::layered_minsum(args);
    }

    static BpPlan validate_at_construction(BpPlan plan,
                                           BpExecutorRole role) {
        // The process cap is read here, in the mem-initialiser, and not by
        // resolve_kernel_plan() below: that runs through two noexcept frames,
        // so a malformed LDPC_SIMD_BACKEND reaching the registry's throw from
        // there would terminate the process instead of raising the diagnostic
        // the owning constructor promises. Validating first means the cap is
        // already known good by the time any noexcept frame asks for a plan.
        runtime::validate_process_simd_backend_cap();
        if (role == BpExecutorRole::MaintainedScalar) {
            // BpDecoder keeps its constructor/setter error
            // ordering through resolve_decode_func(), then calls
            // validate_maintained_admission(). NativeDirect has no broader
            // public oracle and therefore validates immediately below.
            return plan;
        }
        if (!BpExecutorCapabilities::native_direct(plan.schedule(),
                                                   plan.check_update())) {
            if (plan.check_update() != BpCheckUpdate::MinSum) {
                LDPC_THROW("native BP executor supports MinSum only");
            }
            LDPC_THROW(
                "BpSimdDecoder supports classic flooding, single-scan "
                "flooding, serial-horizontal and serial-vertical schedules "
                "with MinSum");
        }
        return plan;
    }

    // Every table input this decoder knows, stated once. `shots` is left at
    // zero: plan_simd_kernels() supplies the three band
    // representatives itself, which is what makes the stored answers exactly
    // the table's for any shot count.
    void resolve_kernel_plan() noexcept {
        runtime::KernelRequest request;
        request.precision = bpsimd::kernel_precision<T>();
        request.schedule =
            plan_.is_vertical() ? runtime::KernelSchedule::Vertical
            : plan_.uses_flooding_recurrence()
                ? runtime::KernelSchedule::SingleScan
                : runtime::KernelSchedule::Horizontal;
        // The call shape is what the shot band encodes, so every band of this
        // plan asks Throughput; the batch-one node lane states its own
        // Latency request (horizontal_wave.cpp).
        request.objective = runtime::KernelObjective::Throughput;
        request.members = 1;
        request.max_check_degree = static_cast<std::size_t>(
            std::max(plan_.max_row_degree(), 0));
        // The layer geometry. A single-path BP decoder uses a
        // free permutation by default and these three fields say so; a
        // `layered=True` one uses a layer partition and states its true
        // block count and its true median block size, which is what lets the
        // route table price the intra-layer node-parallel routes for the
        // single path on the same terms as the ensemble's.
        // Zero-cost when it is false: three stores at configuration.
        request.layered = layered_;
        request.layer_count = layer_count_;
        request.median_layer_size = median_layer_size_;
        request.forced = plan_.backend_forced();
        request.forced_backend = plan_.backend_cap();
        kernel_plan_ = bpsimd::direct_route_plan(request);
        // Half the lanes of AVX-512 are the AVX2 object: these routes have no 256-bit AVX-512 one. A named `backend=`
        // keeps its width.
        narrow_plan_ = kernel_plan_;
        if (!request.forced && bpsimd::avx2_runtime_available() &&
            kernel_plan_.cross_shot.kernel == runtime::SimdKernel::Avx512_512) {
            narrow_plan_.cross_shot = {runtime::SimdKernel::Avx2_256, "cross-shot-block-beyond-l3"};
        }
    }

    BpPlan plan_;
    BpExecutorRole role_ = BpExecutorRole::NativeDirect;
    // See set_layer_geometry(). Default false / zero is "a free permutation",
    // which is what every non-layered decoder in the tree uses.
    bool layered_ = false;
    std::size_t layer_count_ = 0;
    std::size_t median_layer_size_ = 0;
    runtime::RouteKernelPlan kernel_plan_{};
    runtime::RouteKernelPlan narrow_plan_{};
};

}  // namespace ldpc::bp_detail

#endif  // LDPC_DECODERS_BP_BP_EXECUTOR_HPP
