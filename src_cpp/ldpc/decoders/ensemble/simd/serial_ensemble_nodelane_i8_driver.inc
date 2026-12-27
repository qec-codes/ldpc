// serial_ensemble_nodelane_i8_driver.inc
//
// The int8 node lane of the ensemble: its scratch, the checks for its three
// kernels, the choice and the preparation, and the round of one member, which
// the int8 member store calls. A fragment of
// serial_ensemble_nodelane_driver.inc, included at its end inside namespace
// ldpc::ensemble_simd.
//
// Baseline instructions only; every kernel is entered after its own run-time
// check. A new int8 kernel adds its check and its case in the selection here.

// ---------------------------------------------------------------------------
// The int8 node lane: scratch, adoption and the per-member round
// ---------------------------------------------------------------------------

struct HorizontalNodeLaneScratchI8::Impl {
    // One layout per member, in member order, built by the same tiler every
    // other lane uses: the layout is a function of the graph, the orders and
    // the width, and no lane value enters it.
    std::vector<detail::NodeLaneLayout> layouts;
    // Summed as the layouts are built; immutable from that point.
    NodeLaneOccupancy occupancy;
    // One slab per member: on the member pace a worker that
    // owns two members holds both rounds open.
    std::vector<detail::NodeLaneScratchI8> member_buffers;
    int width = 0;
    HorizontalBackendKind backend = HorizontalBackendKind::Scalar;
    void (*round)(const detail::NodeLaneI8Round&, bool, bool) = nullptr;
    int check_count = -1;
    int bit_count = -1;
    int edge_count = -1;
    int member_count = 0;
    HorizontalNodeLaneShape shape;
    HorizontalNodeLanePolicyDecision decision;
};

HorizontalNodeLaneScratchI8::HorizontalNodeLaneScratchI8() = default;
HorizontalNodeLaneScratchI8::~HorizontalNodeLaneScratchI8() = default;
HorizontalNodeLaneScratchI8::HorizontalNodeLaneScratchI8(
    HorizontalNodeLaneScratchI8&&) noexcept = default;
HorizontalNodeLaneScratchI8& HorizontalNodeLaneScratchI8::operator=(
    HorizontalNodeLaneScratchI8&&) noexcept = default;

bool HorizontalNodeLaneScratchI8::prepared() const noexcept {
    return impl_ != nullptr && impl_->width != 0;
}

std::size_t HorizontalNodeLaneScratchI8::retained_bytes() const noexcept {
    return impl_ == nullptr ? 0 : count_node_lane_members(*impl_).bytes();
}

HorizontalBackendKind HorizontalNodeLaneScratchI8::backend() const noexcept {
    return impl_ == nullptr ? HorizontalBackendKind::Scalar : impl_->backend;
}

NodeLaneOccupancy HorizontalNodeLaneScratchI8::occupancy() const noexcept {
    return impl_ == nullptr ? NodeLaneOccupancy{} : impl_->occupancy;
}

void HorizontalNodeLaneScratchI8::export_messages(
    int member, const int* csr_ptr, std::int8_t* output) const {
    const auto& layout = impl_->layouts[static_cast<std::size_t>(member)];
    const auto& messages = impl_->member_buffers[static_cast<std::size_t>(member)].c2b;
    const auto width = static_cast<std::size_t>(layout.width);
    for (int tile = 0; tile < layout.tile_count; ++tile) {
        const auto tile_id = static_cast<std::size_t>(tile);
        const auto begin = static_cast<std::size_t>(layout.tile_slot_begin[tile_id]);
        for (std::size_t lane = 0; lane < width; ++lane) {
            const int row = layout.tile_row[tile_id * width + lane];
            if (row < 0) continue;
            for (int local = 0; local < layout.tile_degree[tile_id * width + lane]; ++local)
                output[csr_ptr[row] + local] = messages[(begin + static_cast<std::size_t>(local)) * width + lane];
        }
    }
}

bool node_lane_i8_avx2_available() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2) && !defined(LDPC_DISABLE_SIMD)
    return detail::runtime_has_avx2();
#else
    return false;
#endif
}

runtime::CpuSimdBackend node_lane_i8_backend() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Avx512;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return runtime::CpuSimdBackend::Neon;
#else
    return runtime::CpuSimdBackend::Scalar;
#endif
}

size_t node_lane_i8_vector_width() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON) && \
    !defined(LDPC_DISABLE_SIMD)
    return kHorizontalVectorWidthNeon;
#else
    return kHorizontalVectorWidthAvx512;
#endif
}

bool node_lane_i8_available(bool avx2_permitted) noexcept {
#if defined(LDPC_NODELANE_I8_OBJECT)
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512)
    if (detail::runtime_has_avx512bw_vl()) return true;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2)
    if (avx2_permitted && detail::runtime_has_avx2()) return true;
#endif
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON) && !defined(LDPC_DISABLE_SIMD)
    if (runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon)) return true;
#endif
    (void)avx2_permitted;
    return false;
}

HorizontalNodeLanePolicyDecision node_lane_i8_prepare(
    const NodeLaneI8Graph& graph,
    bool primary_permitted,
    HorizontalNodeLaneScratchI8& scratch,
    bool avx2_permitted) {
    HorizontalNodeLanePolicyDecision decision;
    if (!scratch.impl_) {
        scratch.impl_ = std::make_unique<HorizontalNodeLaneScratchI8::Impl>();
    }
    auto& impl = *scratch.impl_;
    impl = HorizontalNodeLaneScratchI8::Impl{};

#if defined(LDPC_NODELANE_I8_OBJECT)
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512)
    if (primary_permitted && detail::runtime_has_avx512bw_vl()) {
        impl.backend = HorizontalBackendKind::Avx512;
        impl.round = detail::node_lane_iteration_avx512_i8;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON)
    if (primary_permitted && runtime::process_simd_backend_allows(runtime::CpuSimdBackend::Neon)) {
        impl.backend = HorizontalBackendKind::Neon;
        impl.round = detail::node_lane_iteration_neon_i8;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2)
    if (impl.round == nullptr && avx2_permitted && detail::runtime_has_avx2()) {
        impl.backend = HorizontalBackendKind::Avx2;
        impl.round = detail::node_lane_iteration_avx2_i8;
    }
#endif
    if (impl.round == nullptr) {
        decision.decline_reason = kNodeLaneI8NoRuntimeReason;
        return decision;
    }
#else
    decision.decline_reason = kNodeLaneI8NotCompiledReason;
    return decision;
#endif
    (void)primary_permitted;
    (void)avx2_permitted;

    const size_t width = node_lane_i8_vector_width();
    impl.width = static_cast<int>(width);
    impl.check_count = graph.check_count;
    impl.bit_count = graph.bit_count;
    impl.edge_count = graph.edge_count;
    impl.member_count = graph.member_count;
    impl.layouts.resize(static_cast<size_t>(graph.member_count));
    impl.member_buffers.resize(static_cast<size_t>(graph.member_count));

    std::vector<int> pooled_wave_units;
    for (int member = 0; member < graph.member_count; ++member) {
        const int* order =
            graph.check_count == 0
                ? nullptr
                : graph.member_orders +
                      static_cast<size_t>(member) * graph.member_order_stride;
        auto& layout = impl.layouts[static_cast<size_t>(member)];
        detail::build_node_lane_layout(graph.check_count, graph.bit_count,
                                       graph.csr_ptr, graph.csr_ind, order,
                                       static_cast<int>(width), layout);
        impl.occupancy.add(detail::node_lane_layout_occupancy(layout));
        impl.shape.total_waves += static_cast<size_t>(layout.wave_count);
        impl.shape.total_padded_lanes +=
            static_cast<size_t>(layout.slot_count) * width;
        impl.shape.total_edges += static_cast<size_t>(graph.edge_count);
        impl.shape.total_units += static_cast<size_t>(graph.check_count);
        pooled_wave_units.insert(pooled_wave_units.end(),
                                 layout.wave_units.begin(),
                                 layout.wave_units.end());
        auto& buffers = impl.member_buffers[static_cast<size_t>(member)];
        buffers.c2b.assign(
            static_cast<size_t>(layout.slot_count) * width, std::int8_t{0});
        buffers.pass_one.assign(
            static_cast<size_t>(std::max(layout.max_tile_slots, 1)) * width,
            0);
        buffers.tile_syndrome.assign(
            static_cast<size_t>(layout.tile_count), 0U);
    }
    detail::summarise_wave_units(pooled_wave_units, impl.shape);

    HorizontalNodeLanePolicyInput policy;
    policy.compiled = true;
    policy.runtime_available = true;
    policy.enabled = true;
    policy.shot_count = 1;
    policy.member_count = static_cast<size_t>(graph.member_count);
    policy.check_count = static_cast<size_t>(graph.check_count);
    policy.vector_width = width;
    policy.shape = impl.shape;
    // The padding ceiling is the int16 one and the mean-wave clause is waived.
    // This decides only whether the kernel can tile the matrix; the store then
    // times both routes on it.
    policy.mean_wave_width_multiple = 0;
    policy.mean_wave_denominator = 0;
    policy.padding_ceiling_numerator = kNodeLaneI8PaddingCeilingNumerator;
    policy.padding_ceiling_denominator = kNodeLaneI8PaddingCeilingDenominator;
    decision = horizontal_node_lane_policy(policy);
    impl.decision = decision;
    // The scratch stays filled after a decline, so a caller can still run the
    // rounds; the store releases it.
    return decision;
}

void node_lane_i8_begin_shot(HorizontalNodeLaneScratchI8& scratch,
                             int member,
                             const std::uint8_t* syndrome) {
#if defined(LDPC_NODELANE_I8_OBJECT)
    auto& impl = *scratch.impl_;
    const auto& layout = impl.layouts[static_cast<size_t>(member)];
    auto& buffers = impl.member_buffers[static_cast<size_t>(member)];
    std::fill(buffers.c2b.begin(), buffers.c2b.end(), std::int8_t{0});
    // The syndrome lane masks are a function of this shot and
    // this layout, so they are folded once per shot.
    seed_node_lane_tile_syndrome(layout, syndrome,
                                 static_cast<size_t>(impl.width),
                                 buffers.tile_syndrome.data());
#else
    (void)scratch; (void)member; (void)syndrome;
    LDPC_THROW(kNodeLaneI8NotCompiledReason);
#endif
}

void node_lane_i8_round(HorizontalNodeLaneScratchI8& scratch,
                        int member,
                        std::int32_t* posterior,
                        const NodeLaneI8Transform& transform) {
#if defined(LDPC_NODELANE_I8_OBJECT)
    auto& impl = *scratch.impl_;
    const auto& layout = impl.layouts[static_cast<size_t>(member)];
    // The kernel strides by its compiled width while the layout strides by
    // the width it was prepared at; one width answers at int8 and a
    // disagreement would read past a tile.
    if (layout.width != static_cast<int>(node_lane_i8_vector_width())) {
        LDPC_THROW(
            "an int8 node-lane layout was built for a different vector width "
            "than the compiled kernel");
    }
    auto& buffers = impl.member_buffers[static_cast<size_t>(member)];
    detail::NodeLaneI8Round args;
    args.layout = &layout;
    args.tile_syndrome = buffers.tile_syndrome.data();
    args.posterior = posterior;
    args.c2b = buffers.c2b.data();
    args.pass_one = buffers.pass_one.data();
    args.offset_q = transform.offset_q;
    args.norm_q15 = transform.norm_q15;
    args.mag_max = transform.mag_max;
    args.degree_one_mag = transform.degree_one_mag;
    args.post_max = transform.post_max;
    impl.round(args, transform.transform, transform.sticky);
#else
    (void)scratch; (void)member; (void)posterior; (void)transform;
    LDPC_THROW(kNodeLaneI8NotCompiledReason);
#endif
}
