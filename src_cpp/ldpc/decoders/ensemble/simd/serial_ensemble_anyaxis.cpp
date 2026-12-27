// serial_ensemble_anyaxis.cpp
//
// Runs ensembles that mix horizontal and vertical members, with many shots in
// one vector: the scratch and the driver. SerialScheduleEnsemble chooses the
// width and calls it here.
//
// Compile this file for the baseline instruction set only. Every vector
// instruction it reaches is behind the SpanMemberKernel interface, in a unit of
// its own.
//
// All members run through one span stream, because the cutoff of a shot (the
// round in which its K-th member converged) belongs to the whole member set and
// tightens as members converge. Two passes, one for each axis, would need two
// cutoffs and would publish other iteration counts. The axis is therefore
// resolved once for each member, in `begin_member`; a round then costs one
// virtual call. Ensembles with horizontal members only do not come here: they
// use their own inlined instance of run_span_stream().
//
// The symbols are explained in serial_ensemble_backend.hpp.

#include "serial_ensemble_span_stream.hpp"

#include "../../bp/shared/bp_row_cache.hpp"
#include "../../../core/error.hpp"
#include "../../../runtime/backend_registry.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace ldpc::ensemble_simd {

template <typename Scalar>
struct AnyAxisBatchScratch<Scalar>::Impl {
    std::vector<detail::WorkerScratch<Scalar>> workers;
    std::vector<size_t> nonzero_shots;
    std::vector<detail::TileMetrics> tile_metrics;
    // The asynchronous member cohort's one shared per-shot cutoff table; see
    // the horizontal scratch, which owns the same object for the all-H route.
    detail::AsyncCohortCutoffState async_cutoff;
    // One kernel pair per worker, built outside the parallel region so no
    // allocation and no exception can occur inside it. Retained across calls
    // and rebuilt whenever the call's shape or worker count changes; the
    // kernels borrow the worker scratch and the call's
    // input/output, so they are rebuilt on every call.
    std::vector<std::unique_ptr<detail::SpanMemberKernel>> horizontal_kernels;
    std::vector<std::unique_ptr<detail::SpanMemberKernel>> vertical_kernels;
};

template <typename Scalar>
AnyAxisBatchScratch<Scalar>::AnyAxisBatchScratch()
    : impl_(std::make_unique<Impl>()) {}

template <typename Scalar>
AnyAxisBatchScratch<Scalar>::~AnyAxisBatchScratch() = default;

template <typename Scalar>
AnyAxisBatchScratch<Scalar>::AnyAxisBatchScratch(
    AnyAxisBatchScratch&&) noexcept = default;

template <typename Scalar>
AnyAxisBatchScratch<Scalar>& AnyAxisBatchScratch<Scalar>::operator=(
    AnyAxisBatchScratch&&) noexcept = default;

template class AnyAxisBatchScratch<float>;
template class AnyAxisBatchScratch<double>;

namespace detail {

// The key function. Emitting it here keeps the vtable and
// typeinfo out of every -m-flagged ISA object (ISA linkage discipline).
SpanMemberKernel::~SpanMemberKernel() = default;

// ---------------------------------------------------------------------------
// Worker scratch (ISA linkage: one copy of every growth body, baseline flags)
// ---------------------------------------------------------------------------

template <typename Scalar>
void prepare_any_axis_worker_scratch_team(
    const AnyAxisBatchInput<Scalar>& input,
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    int thread_count,
    int width,
    bool exact_fit) {
    const HorizontalBatchInput<Scalar>& graph = input.horizontal;
    if (!any_axis_has_vertical(input)) {
        return;
    }
    const std::size_t lanes = static_cast<std::size_t>(width);
    const std::size_t rows = static_cast<std::size_t>(graph.check_count);
    const std::size_t row_lanes = rows * lanes;
    const std::size_t column_lanes =
        static_cast<std::size_t>(std::max(input.max_column_degree, 0)) * lanes;

    // Under a priced gate the surplus workers' vertical arrays go back: a
    // stream's per-worker state is admitted at this call's shape, and a team
    // that shrank would otherwise keep the wider one's eighteen arrays
    // resident behind it. The
    // horizontal half of the same records is released by
    // prepare_worker_scratch_team(); this is the
    // vertical half of one transition.
    if (exact_fit) {
        for (std::size_t index = static_cast<std::size_t>(thread_count);
             index < worker_scratch.size(); ++index) {
            release_any_axis_worker_storage(worker_scratch[index]);
        }
    }
    for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
        WorkerScratch<Scalar>& worker =
            worker_scratch[static_cast<std::size_t>(worker_id)];
        size_any_axis_worker_storage(worker, row_lanes, column_lanes, rows, exact_fit);

        // Fold the shot-independent start summary with the maintained
        // builder, so the template is produced by the very code the scalar
        // decoder runs. Every vertical shot starts from
        // b2c[k] == channel[column(k)], so this is a pure function of the
        // graph and the channel; only the parity moves per shot, by exactly
        // the row's syndrome bit, and that XOR happens at seed time.
        //
        // Per worker: it is O(check_count) of storage and
        // O(edge_count) to fold, both negligible against one call's decode
        // work, and a private copy keeps the broadcast reading this worker's
        // own cache lines.
        std::vector<Scalar> row_messages;
        for (int row = 0; row < graph.check_count; ++row) {
            const int start = graph.csr_ptr[static_cast<std::size_t>(row)];
            const int degree =
                graph.csr_ptr[static_cast<std::size_t>(row + 1)] - start;
            row_messages.assign(static_cast<std::size_t>(degree), Scalar{0});
            for (int local = 0; local < degree; ++local) {
                const int column =
                    graph.csr_ind[static_cast<std::size_t>(start + local)];
                row_messages[static_cast<std::size_t>(local)] =
                    graph.channel_llrs[static_cast<std::size_t>(column)];
            }
            bp::RowSummary<Scalar> summary = bp::build_row_summary_min3<Scalar>(
                row_messages.data(), nullptr, degree, false);
            if (summary.min1_edge >= 0) {
                summary.min1_edge += start;
            }
            if (summary.min2_edge >= 0) {
                summary.min2_edge += start;
            }
            if (summary.min3_edge >= 0) {
                summary.min3_edge += start;
            }
            const std::size_t index = static_cast<std::size_t>(row);
            worker.template_min1[index] = summary.min1_abs;
            worker.template_min2[index] = summary.min2_abs;
            worker.template_min3[index] = summary.min3_abs;
            worker.template_min1_edge[index] = summary.min1_edge;
            worker.template_min2_edge[index] = summary.min2_edge;
            worker.template_min3_edge[index] = summary.min3_edge;
            worker.template_known[index] = summary.known;
            // Stored as an all-lanes mask (0 or -1) so the per-shot seed is
            // one XOR against the row's syndrome lane mask.
            worker.template_parity[index] = summary.sign_parity ? -1 : 0;
        }
    }
}


template void prepare_any_axis_worker_scratch_team<float>(
    const AnyAxisBatchInputF32&, std::vector<WorkerScratchF32>&, int, int,
    bool);
template void prepare_any_axis_worker_scratch_team<double>(
    const AnyAxisBatchInputF64&, std::vector<WorkerScratchF64>&, int, int,
    bool);

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)

namespace {

// The span-stream traits for a mixed member set: one axis branch, at
// `begin_member`, and nothing else. Every other entry point forwards to the
// kernel the current member selected.
//
// The lane count is the only parameter. Both axis kernels are reached through
// the virtual SpanMemberKernel boundary, so this object holds no vector state
// of its own and the widen is a lane-count change here plus the pair of
// factories the driver hands it: shots are the lanes, and both members'
// per-shot state is already lane-major. `kBackend` travels with the width so
// the report's provenance and the object that ran cannot disagree.
template <int kLaneWidth, HorizontalBackendKind kBackendKind,
          typename LaneScalar>
struct AnyAxisSpanTraitsT {
    static constexpr int kWidth = kLaneWidth;
    // The lane value type this object streams; the shared span stream and
    // the driver take every view type from it.
    using Scalar = LaneScalar;
    static constexpr HorizontalBackendKind kBackend = kBackendKind;

    const uint8_t* member_axes;
    SpanMemberKernel* horizontal;
    SpanMemberKernel* vertical;
    SpanMemberKernel* current = nullptr;

    void begin_span(const std::size_t* span_shots,
                    int span_size,
                    uint32_t occupied_bits) {
        // Both kernels see the span: each owns per-span state (the horizontal
        // object's occupied/initial vectors, the vertical object's tail
        // poison) and the shared syndrome seed is idempotent.
        horizontal->begin_span(span_shots, span_size, occupied_bits);
        if (vertical != nullptr) {
            vertical->begin_span(span_shots, span_size, occupied_bits);
        }
    }

    void begin_member(int member, uint32_t occupied_bits) {
        const bool is_vertical =
            member_axes != nullptr &&
            member_axes[static_cast<std::size_t>(member)] ==
                static_cast<uint8_t>(BatchMemberAxis::VerticalBits);
        current = is_vertical ? vertical : horizontal;
        current->begin_member(member, occupied_bits);
    }

    void restore_syndrome_bits() { current->restore_syndrome_bits(); }
    void write_syndrome_bits(const std::size_t* lane_shot,
                             uint32_t write_bits) {
        current->write_syndrome_bits(lane_shot, write_bits);
    }
    void run_round(uint32_t active_bits,
                   uint32_t fresh_bits,
                   C2bSource source) {
        current->run_round(active_bits, fresh_bits, source);
    }
    uint32_t convergence_bits(uint32_t active_bits) {
        return current->convergence_bits(active_bits);
    }
    void seed_posterior(uint32_t fresh_bits) {
        current->seed_posterior(fresh_bits);
    }
    void secs_lane(int lane, std::size_t shot) {
        current->secs_lane(lane, shot);
    }
    void export_lanes(const std::size_t* lane_shot,
                      uint32_t lane_bits,
                      int member) {
        current->export_lanes(lane_shot, lane_bits, member);
    }
    void verify_retained_lanes(uint32_t occupied_bits) {
        current->verify_retained_lanes(occupied_bits);
    }
};

// One body for both widths: everything except the two per-width factories is
// the same driver call, so the width-16 route cannot acquire a schedule, a
// seeding order or a set of gates the width-8 route does not have.
// `MakeHorizontal` / `MakeVertical` are the two per-ISA factories; they are
// passed in because naming an AVX-512 symbol here would put it in a
// baseline-ISA TU's link edge on a build that did not compile it.
template <typename Traits, typename MakeHorizontal, typename MakeVertical,
          typename Scalar = typename Traits::Scalar>
HorizontalBatchReport run_any_axis_batch_at_width(
    const AnyAxisBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output,
    std::vector<WorkerScratch<Scalar>>& worker_scratch,
    std::vector<size_t>& nonzero_shots,
    std::vector<TileMetrics>& tile_metrics,
    AsyncCohortCutoffState& async_cutoff,
    std::vector<std::unique_ptr<SpanMemberKernel>>& horizontal_kernels,
    std::vector<std::unique_ptr<SpanMemberKernel>>& vertical_kernels,
    MakeHorizontal make_horizontal,
    MakeVertical make_vertical) {
    const HorizontalBatchInput<Scalar>& graph = input.horizontal;
    const bool has_vertical = any_axis_has_vertical(input);
    const bool reference_summary =
        (graph.schedule_flags & kScheduleVerticalReferenceSummary) != 0U;
    const bool default_transform = graph.min_sum_offset == 0.0F &&
                                   graph.min_sum_normalization == 1.0F &&
                                   graph.min_sum_clamp == 0.0F;

    return run_horizontal_batch_cross_shot<Traits>(
        graph, output, worker_scratch, nonzero_shots, tile_metrics,
        async_cutoff,
        [&](WorkerScratch<Scalar>& scratch, bool /*default_transform*/) {
            // `scratch` is an element of `worker_scratch`, so its index is its
            // worker id. The shared driver does not pass one, and deriving it
            // here keeps the horizontal objects' factory signature untouched.
            const std::size_t worker_id = static_cast<std::size_t>(
                &scratch - worker_scratch.data());
            return Traits{
                input.member_axes,
                horizontal_kernels[worker_id].get(),
                has_vertical ? vertical_kernels[worker_id].get() : nullptr,
            };
        },
        has_vertical,
        static_cast<size_t>(std::max(input.max_column_degree, 0)),
        [&](int thread_count, int width, bool exact_fit) {
            prepare_any_axis_worker_scratch_team<Scalar>(
                input, worker_scratch, thread_count, width, exact_fit);
            // Kernels are built here, outside the parallel region, for the
            // team this call resolved to.
            horizontal_kernels.clear();
            vertical_kernels.clear();
            horizontal_kernels.reserve(
                static_cast<std::size_t>(thread_count));
            vertical_kernels.reserve(static_cast<std::size_t>(thread_count));
            for (int worker_id = 0; worker_id < thread_count; ++worker_id) {
                WorkerScratch<Scalar>& scratch =
                    worker_scratch[static_cast<std::size_t>(worker_id)];
                horizontal_kernels.push_back(
                    make_horizontal(graph, output, scratch,
                                    default_transform));
                vertical_kernels.push_back(
                    has_vertical ? make_vertical(input, output, scratch,
                                                 reference_summary)
                                 : nullptr);
            }
        });
}

}  // namespace
#endif  // any vertical cross-shot object

}  // namespace detail

// ---------------------------------------------------------------------------
// Capability and entry points
// ---------------------------------------------------------------------------

namespace {

// The two objects' capability answers, each guarded by its own compile-time
// macro and its own runtime probe. Both probes are the cached ones the
// horizontal dispatch owns and both are read in this baseline translation
// unit, so neither a YMM nor a ZMM instruction runs before they answer.
bool any_axis_vertical_avx2_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
    return horizontal_backend_capabilities().avx2_runtime;
#else
    return false;
#endif
}

bool any_axis_vertical_neon_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return horizontal_backend_capabilities().neon_runtime;
#else
    return false;
#endif
}

bool any_axis_vertical_avx512_usable() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    // horizontal_backend_capabilities() already applies the typed,
    // process-wide LDPC_SIMD_BACKEND cap.
    return horizontal_backend_capabilities().avx512_runtime;
#else
    return false;
#endif
}

}  // namespace

bool any_axis_vertical_compiled() noexcept {
#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2) ||   \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
    return true;
#else
    return false;
#endif
}

bool any_axis_vertical_runtime_available() noexcept {
    // Exactly the horizontal probes: CPUID leaf 1 XSAVE/OSXSAVE/AVX and XGETBV
    // XCR0 bits 1 and 2 then CPUID leaf 7 AVX2 for the width-8 object, plus
    // XCR0 opmask/ZMM state and AVX512F+DQ for the width-16 one. Either object
    // being usable makes the route usable.
    return any_axis_vertical_avx2_usable() ||
           any_axis_vertical_avx512_usable() ||
           any_axis_vertical_neon_usable();
}

HorizontalBackendKind any_axis_selected_backend_kind() noexcept {
    // Its own policy query, separate from horizontal_selected_backend_kind(),
    // which answers the all-horizontal width question; the two routes' default
    // widths are separate decisions, so both ask the same policy with a
    // different schedule. The width-8 vertical object is the process default wherever it
    // is usable (the policy's process-default row); a call reaches width 16
    // only by pricing itself into it through any_axis_resolve_vector_width().
    // An AVX-512-only build has no width-8 object, so there the wider one is
    // selected.
    //
    // Cached like the two capability probes it reads: neither the compiled
    // objects nor the process cap can move, so the
    // process-level answer is resolved once.
    static const HorizontalBackendKind selected = []() noexcept {
        runtime::SimdKernelAvailability built;
        built.avx2_256 = any_axis_vertical_avx2_usable();
        built.avx512_512 = any_axis_vertical_avx512_usable();
        built.neon_128 = any_axis_vertical_neon_usable();
        runtime::KernelRequest request;
        request.schedule = runtime::KernelSchedule::Vertical;
        switch (runtime::select_simd_kernel(
                    request, runtime::resolve_kernel_availability(built))
                    .kernel) {
            case runtime::SimdKernel::Avx2_256:
                return HorizontalBackendKind::Avx2;
            case runtime::SimdKernel::Avx512_512:
            case runtime::SimdKernel::Avx512Vl_256:
                return HorizontalBackendKind::Avx512;
            case runtime::SimdKernel::Neon_128:
                return HorizontalBackendKind::Neon;
            case runtime::SimdKernel::Scalar:
                break;
        }
        return HorizontalBackendKind::Scalar;
    }();
    return selected;
}

size_t any_axis_selected_vector_width() noexcept {
    switch (any_axis_selected_backend_kind()) {
        case HorizontalBackendKind::Avx2:
            return kHorizontalVectorWidthAvx2;
        case HorizontalBackendKind::Avx512:
            return kHorizontalVectorWidthAvx512;
        case HorizontalBackendKind::Neon:
            return kHorizontalVectorWidthNeon;
        case HorizontalBackendKind::Avx512NodeLane:
        case HorizontalBackendKind::Avx2NodeLane:
        case HorizontalBackendKind::NeonNodeLane:
        case HorizontalBackendKind::Scalar:
            break;
    }
    return size_t{1};
}

size_t any_axis_widest_vector_width() noexcept {
    if (!any_axis_vertical_avx512_usable()) {
        return any_axis_selected_vector_width();
    }
    // any_axis_vertical_avx512_usable() already applied the same rollback
    // lever the horizontal widest answer reads.
    return kHorizontalVectorWidthAvx512;
}

size_t any_axis_resolve_vector_width(
    const AnyAxisWidthPolicyInput& input) noexcept {
    using chunk_sizing_detail::saturating_add;
    using chunk_sizing_detail::saturating_multiply;
    const size_t narrow = input.narrow_width == 0
                              ? horizontal_narrow_vector_width(sizeof(float))
                              : input.narrow_width;
    if (input.widest_width <= narrow) {
        return narrow;
    }
    if (input.worker_count == 0) {
        return narrow;
    }
    // Supply: kWidenLaneGroupsPerWorker complete lane groups per worker at the
    // wider width; the horizontal rule, saturating for the same
    // reason (a caller may price an enormous batch and the product must not
    // wrap into a small number that passes).
    const size_t groups = saturating_multiply(
        saturating_multiply(input.widest_width, input.worker_count),
        kWidenLaneGroupsPerWorker);
    if (input.nonzero_shots < groups) {
        return narrow;
    }
    // Members: the horizontal rule's M bound (kWidenMaxMembers).
    if (input.member_clause && input.member_count > kWidenMaxMembers) {
        return narrow;
    }
    // Cache: one worker's hot lane state at the wider width, inside
    // kWidenCacheL2Multiple reported L2s, or every hot state of one L3
    // domain inside half the reported L3. An unreported L2 cannot be shown
    // to pass.
    if (input.reported_l2_bytes == 0) {
        return narrow;
    }
    // This axis's lane words, the same expression horizontal_auto_policy()
    // charges a vertical member: the shared posterior and message columns,
    // plus eight [check][lane] row-summary fields and two [D][lane] column
    // temporaries, at the lane's own byte count, which is four at float32
    // and eight at float64.
    const size_t lane_words = saturating_add(
        saturating_add(input.bit_count, input.edge_count),
        saturating_add(saturating_multiply(input.check_count, size_t{8}),
                       saturating_multiply(input.max_column_degree,
                                           size_t{2})));
    const size_t hot = saturating_multiply(
        saturating_multiply(input.widest_width,
                            input.scalar_bytes == 0 ? sizeof(float)
                                                    : input.scalar_bytes),
        lane_words);
    if (!widen_cache_fits(hot, input.reported_l2_bytes,
                          input.reported_l3_bytes,
                          input.cache_worker_count == 0
                              ? input.worker_count
                              : input.cache_worker_count)) {
        return narrow;
    }
    return input.widest_width;
}

namespace {


#if (defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2) ||     \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512) || \
     defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)) && \
    !defined(LDPC_DISABLE_SIMD)
// The width a call runs at, and the object that runs it. The twin of
// run_selected_simd_backend(): a caller that priced its own call states the
// width it priced in `horizontal.vector_width`; zero (what every raw-ABI
// caller passes) means the process-selected width and its object.
// A width this build did not compile, or that this
// runtime does not provide, falls through to the one it did: width is a speed
// choice and never a capability decline.
template <typename Scalar>
size_t any_axis_requested_width(
    const AnyAxisBatchInput<Scalar>& input) noexcept {
    const size_t stated = input.horizontal.vector_width;
    // The process default, at this lane's width: the probes answer at
    // float32's lane counts because the two precisions' objects are compiled
    // and probed together, and a double occupies two of those lanes.
    constexpr size_t kDivisor = std::is_same_v<Scalar, double> ? 2 : 1;
    return stated != 0 ? stated
                       : any_axis_selected_vector_width() / kDivisor;
}

// `Impl` is deduced: the scratch's body type is private to
// AnyAxisBatchScratchF32 and only its friends may spell it.
template <typename Scalar, typename Impl>
HorizontalBatchReport run_any_axis_selected_object(
    const AnyAxisBatchInput<Scalar>& input,
    HorizontalBatchOutput<Scalar>& output,
    Impl& impl) {
    [[maybe_unused]] const size_t requested =
        any_axis_requested_width<Scalar>(input);
    // One selection rule, two lanes. The float64 objects are chosen by exactly
    // the rule the float32 ones are: a width is a request, so the wider
    // object runs only where the runtime really provides it and a
    // narrower request runs the only object an AVX-512-only build has. The two
    // lanes differ in the widths the rule compares (8/16 at float32, 4/8 at
    // float64) because a lane is a shot and a double is twice a float.
    constexpr bool kF64 = std::is_same_v<Scalar, double>;
    [[maybe_unused]] constexpr size_t kWideWidth =
        kF64 ? kHorizontalVectorWidthAvx512 / 2 : kHorizontalVectorWidthAvx512;
    const auto run = [&]<int kWidth, HorizontalBackendKind kKind>(auto make_horizontal, auto make_vertical) {
        return detail::run_any_axis_batch_at_width<detail::AnyAxisSpanTraitsT<kWidth, kKind, Scalar>>(
            input, output, impl.workers, impl.nonzero_shots, impl.tile_metrics, impl.async_cutoff,
            impl.horizontal_kernels, impl.vertical_kernels, make_horizontal, make_vertical);
    };
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512)
    const auto run_avx512 = [&] {
        if constexpr (kF64) {
            return run.template operator()<8, HorizontalBackendKind::Avx512>(
                detail::make_horizontal_span_kernel_avx512_f64, detail::make_vertical_span_kernel_avx512_f64);
        } else {
            return run.template operator()<16, HorizontalBackendKind::Avx512>(
                detail::make_horizontal_span_kernel_avx512_f32, detail::make_vertical_span_kernel_avx512_f32);
        }
    };
    if (requested >= kWideWidth &&
        any_axis_widest_vector_width() == kHorizontalVectorWidthAvx512) {
        return run_avx512();
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2)
    if constexpr (kF64) {
        return run.template operator()<4, HorizontalBackendKind::Avx2>(
            detail::make_horizontal_span_kernel_avx2_f64, detail::make_vertical_span_kernel_avx2_f64);
    } else {
        return run.template operator()<8, HorizontalBackendKind::Avx2>(
            detail::make_horizontal_span_kernel_avx2_f32, detail::make_vertical_span_kernel_avx2_f32);
    }
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)
    if constexpr (kF64) {
        return run.template operator()<2, HorizontalBackendKind::Neon>(
            detail::make_horizontal_span_kernel_neon_f64, detail::make_vertical_span_kernel_neon_f64);
    } else {
        return run.template operator()<4, HorizontalBackendKind::Neon>(
            detail::make_horizontal_span_kernel_neon_f32, detail::make_vertical_span_kernel_neon_f32);
    }
#else
    // An AVX-512-only build: the wider object is the only one
    // there is, and a narrower request runs it.
    return run_avx512();
#endif
}
#endif

}  // namespace

template <typename Scalar>
HorizontalBatchReport run_any_axis_batch_prevalidated_force(
    const AnyAxisBatchInput<Scalar>& source_input,
    HorizontalBatchOutput<Scalar>& output,
    AnyAxisBatchScratch<Scalar>& scratch) {
    const auto input = detail::resolve_zero_shortcut_input(source_input);
#if defined(LDPC_DISABLE_SIMD)
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW("serial-ensemble SIMD was disabled at compile time");
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2) ||  \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512) ||  \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)
    if (any_axis_selected_backend_kind() == HorizontalBackendKind::Scalar) {
        LDPC_THROW(
            "forced serial-ensemble vertical SIMD is unavailable on this "
            "CPU");
    }
    if (!scratch.impl_) {
        scratch.impl_ =
            std::make_unique<typename AnyAxisBatchScratch<Scalar>::Impl>();
    }
    return run_any_axis_selected_object<Scalar>(input, output,
                                                *scratch.impl_);
#else
    (void)input;
    (void)output;
    (void)scratch;
    LDPC_THROW(
        "no serial-ensemble SIMD backend was compiled for this architecture");
#endif
}

template HorizontalBatchReport run_any_axis_batch_prevalidated_force<float>(
    const AnyAxisBatchInputF32&, HorizontalBatchOutputF32&,
    AnyAxisBatchScratchF32&);
template HorizontalBatchReport run_any_axis_batch_prevalidated_force<double>(
    const AnyAxisBatchInputF64&, HorizontalBatchOutputF64&,
    AnyAxisBatchScratchF64&);

}  // namespace ldpc::ensemble_simd
