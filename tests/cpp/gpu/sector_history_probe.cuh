// Typed visit-history qualification, compiled only with the native test probes.
// The host folds recorded saturated posteriors independently; the device trace
// observes the shared trajectory at completed-iteration boundaries. Adversarial
// generations also exercise the common repair selector with unwritten planes.
template <typename Code, int Width>
__global__ void history_generation_probe(VisitHistoryView<Code> view, Code *post,
        Code *saved, Code *reads, int *counts)
#ifdef LDPC_HISTORY_PROBE_DEFINITIONS
 {
    using Group = SectorTaskGroup<Width>;
    constexpr int columns = 35;
    const int lane = Group::rank();
    view.template reset_all<Group>(0);
    // The history allocations remain unwritten: selecting them is an initcheck error.
    for (int c = lane; c < columns; c += Width) post[c] = Code(c % 7 - 3);
    if constexpr (std::is_floating_point_v<Code>) if (lane == 0) post[3] = -Code(0);
    Group::sync();
    const auto *no_iteration = repair_codes(view, 0, 0, 0, columns, post);
    for (int c = lane; c < columns; c += Width) reads[c] = no_iteration[c];
    view.template fold<Group>(0, 0, 0, columns, post, 0, 1);
    if (lane == 0) post[3] = Code(0);
    if constexpr (std::is_floating_point_v<Code>) if (lane == 0) post[10] = -Code(0);
    Group::sync();
    view.template fold<Group>(0, 0, 0, columns, post, 0, 2);
    const auto *first = repair_codes(view, 0, 0, 0, columns, post);
    for (int c = lane; c < columns; c += Width) saved[c] = first[c];
    Group::sync();
    // A second installation owns a fresh generation, even with a larger posterior.
    view.template reset<Group>(0, 0);
    for (int c = lane; c < columns; c += Width) post[c] = Code(c % 7 + 10);
    Group::sync();
    const auto *installed = repair_codes(view, 0, 0, 0, columns, post);
    for (int c = lane; c < columns; c += Width) reads[columns + c] = installed[c];
    view.template fold<Group>(0, 0, 0, columns, post, 1, 1);
    // Signed minimum includes both saturation endpoints and zero; ties retain their bits.
    for (int c = lane; c < columns; c += Width)
        post[c] = c % 4 == 0 ? Code(-std::numeric_limits<Code>::max())
                : c % 4 == 1 ? Code(std::numeric_limits<Code>::max())
                : c % 4 == 2 ? Code(0) : Code(c % 7 + 10);
    Group::sync();
    view.template fold<Group>(0, 0, 0, columns, post, 1, 2);
    const auto *held = repair_codes(view, 0, 0, 0, columns, post);
    for (int c = lane; c < columns; c += Width) reads[2 * columns + c] = held[c];
    if (lane == 0) { counts[0] = view.completed_x[0]; counts[1] = view.completed_z[0]; }
}
#else
;
#endif

template <typename Code> struct HistoryTraceView : VisitHistoryView<Code> {
    Code *post_trace{}, *fold_trace{};
    int *completed_trace{}, *fold_counts{};
    int visit_count{}, max_iterations{}, stride{};
    template <class Group>
    __device__ void fold(int sector, std::size_t code_slot, std::size_t path_slot,
            int columns, const Code *post, std::size_t visit, int iteration) const {
        VisitHistoryView<Code>::template fold<Group>(sector, code_slot, path_slot, columns, post, visit, iteration);
        const auto record = (path_slot * visit_count + visit % visit_count) * max_iterations + iteration - 1;
        const auto *held = repair_codes<Code>(*this, sector, code_slot, path_slot, columns, post);
        for (int c = Group::rank(); c < columns; c += Group::width) {
            post_trace[record * stride + c] = post[c];
            fold_trace[record * stride + c] = held[c];
        }
        if (Group::rank() == 0) {
            ++completed_trace[path_slot * visit_count + visit % visit_count];
            if (fold_counts) fold_counts[record] = (sector ? this->completed_z : this->completed_x)[path_slot];
        }
        Group::sync();
    }
};

template <typename Real, SectorInterfaceRule Interface, typename Code, int Width>
__global__ void history_trajectory_trace(Plan<Real> p, Storage<Real> storage,
        HistoryTraceView<Code> history, const std::uint8_t *input, int *error)
#ifdef LDPC_HISTORY_PROBE_DEFINITIONS
 {
    const auto slot = std::size_t(blockIdx.x);
    if (slot % p.paths == 0 && threadIdx.x == 0) storage.repair_count[slot / p.paths] = 0;
    history_trajectory_body<SectorTaskGroup<Width>, Interface, Interface != SectorInterfaceRule::MinSum, false, Code, true,
                    false, UniformExchange, false>(
        p, storage, input, slot, slot, slot, slot, error, {}, {}, history);
}
#else
;
#endif


#ifdef LDPC_HISTORY_PROBE_DEFINITIONS
#define LDPC_HISTORY_PROBE_INSTANTIATE template
#else
#define LDPC_HISTORY_PROBE_INSTANTIATE extern template
#endif
#define LDPC_HISTORY_GENERATION(C, W) \
    LDPC_HISTORY_PROBE_INSTANTIATE __global__ void history_generation_probe<C, W>( \
        VisitHistoryView<C>, C*, C*, C*, int*);
LDPC_HISTORY_GENERATION(std::int8_t, 32)
LDPC_HISTORY_GENERATION(std::int16_t, 128)
LDPC_HISTORY_GENERATION(float, 32)
#define LDPC_HISTORY_TRACE(R, I, C, W) \
    LDPC_HISTORY_PROBE_INSTANTIATE __global__ void history_trajectory_trace<R, I, C, W>( \
        Plan<R>, Storage<R>, HistoryTraceView<C>, const std::uint8_t*, int*);
#define LDPC_HISTORY_TRACE_WIDTHS(R, I, C) \
    LDPC_HISTORY_TRACE(R, I, C, 32)  \
    LDPC_HISTORY_TRACE(R, I, C, 64)  \
    LDPC_HISTORY_TRACE(R, I, C, 128)
#define LDPC_HISTORY_TRACE_TYPES(R, I) \
    LDPC_HISTORY_TRACE_WIDTHS(R, I, std::int8_t) \
    LDPC_HISTORY_TRACE_WIDTHS(R, I, std::int16_t)
LDPC_HISTORY_TRACE_TYPES(float, SectorInterfaceRule::MinSum)
LDPC_HISTORY_TRACE_TYPES(double, SectorInterfaceRule::MinSum)
LDPC_HISTORY_TRACE_TYPES(float, ExactLaneInterface)
LDPC_HISTORY_TRACE_TYPES(float, SectorInterfaceRule::Exact)
LDPC_HISTORY_TRACE_TYPES(double, SectorInterfaceRule::Exact)
#undef LDPC_HISTORY_TRACE_TYPES
#undef LDPC_HISTORY_TRACE_WIDTHS
#undef LDPC_HISTORY_TRACE
#undef LDPC_HISTORY_GENERATION
#undef LDPC_HISTORY_PROBE_INSTANTIATE
