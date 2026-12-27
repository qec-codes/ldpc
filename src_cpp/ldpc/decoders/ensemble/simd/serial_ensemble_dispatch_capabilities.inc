// serial_ensemble_dispatch_capabilities.inc
//
// What this build and this CPU can run: the kernels over many shots, the backend and width that a call gets, the
// narrowest and widest width for each scalar type and for vertical int16, and the read-back of these choices. A
// fragment of serial_ensemble_dispatch.cpp, included inside namespace ldpc::ensemble_simd after
// serial_ensemble_dispatch_policy.inc.
//
// The CPU and the operating system are asked once in a process, and every answer honours the process's backend cap.
// Baseline instructions only.
//
// A new kernel adds its answer here, compiled and usable, and its width to the narrowest or widest.

HorizontalBackendCapabilities horizontal_backend_capabilities() noexcept {
    // Compiled features and the OS-enabled CPU vector state cannot change
    // during a process. Cache CPUID/XGETBV so Auto scalar fallbacks do not pay
    // the dispatch-probe cost on every small batch.
    static const HorizontalBackendCapabilities capabilities = []() noexcept {
        HorizontalBackendCapabilities detected;
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2) && \
    !defined(LDPC_DISABLE_SIMD)
        detected.avx2_compiled = true;
        detected.avx2_runtime = detail::runtime_has_avx2();
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512) && \
    !defined(LDPC_DISABLE_SIMD)
        detected.avx512_compiled = true;
        detected.avx512_runtime = detail::runtime_has_avx512();
#endif
        // The NEON objects are byte-identical to the scalar oracle and
        // selected on AArch64.
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON) && !defined(LDPC_DISABLE_SIMD)
        // NEON is baseline on AArch64; the process cap is the runtime question.
        detected.neon_compiled = true;
        detected.neon_runtime = runtime::process_simd_backend_allows(
            runtime::CpuSimdBackend::Neon);
#else
        detected.neon_compiled = false;
        detected.neon_runtime = false;
#endif
        return detected;
    }();
    return capabilities;
}

HorizontalBackendKind horizontal_selected_backend_kind() noexcept {
    // Cache the typed process-cap resolution.
    static const HorizontalBackendKind selected = []() noexcept {
        const auto capabilities = horizontal_backend_capabilities();
        runtime::SimdKernelAvailability built;
        built.avx2_256 = capabilities.avx2_compiled &&
                         capabilities.avx2_runtime;
        built.avx512_512 = capabilities.avx512_compiled &&
                           capabilities.avx512_runtime;
        built.neon_128 = capabilities.neon_compiled &&
                         capabilities.neon_runtime;
        // The process-level question, asked of the one route policy in
        // runtime/backend_registry. No call has stated a shape yet, so the
        // request states none (shots == 0) and the policy's process default
        // answers it with the narrow object. A call that prices
        // itself is a different question and
        // horizontal_resolve_vector_width() still answers that one, where its
        // measured supply and cache inputs live.
        runtime::KernelRequest request;
        request.schedule = runtime::KernelSchedule::Horizontal;
        const runtime::SimdKernelAvailability available =
            runtime::resolve_kernel_availability(built);
        // An AVX-512-only build with no AVX2 object still uses
        // AVX-512: the policy's nearest-available resolution
        // declines to Scalar only when no vector object
        // remains.
        switch (runtime::select_simd_kernel(request, available).kernel) {
            case runtime::SimdKernel::Avx512_512:
            case runtime::SimdKernel::Avx512Vl_256:
                return HorizontalBackendKind::Avx512;
            case runtime::SimdKernel::Avx2_256:
                return HorizontalBackendKind::Avx2;
            case runtime::SimdKernel::Neon_128:
                return HorizontalBackendKind::Neon;
            case runtime::SimdKernel::Scalar:
                break;
        }
        return HorizontalBackendKind::Scalar;
    }();
    return selected;
}

size_t horizontal_selected_vector_width() noexcept {
    switch (horizontal_selected_backend_kind()) {
        case HorizontalBackendKind::Avx512:
            return kHorizontalVectorWidthAvx512;
        case HorizontalBackendKind::Neon:
            return kHorizontalVectorWidthNeon;
        case HorizontalBackendKind::Avx2:
        // Never returned by horizontal_selected_backend_kind(): the node-lane
        // object answers a different question (batch-one lane mapping) and has
        // its own policy and its own width constant.
        case HorizontalBackendKind::Avx512NodeLane:
        case HorizontalBackendKind::Avx2NodeLane:
        case HorizontalBackendKind::NeonNodeLane:
        case HorizontalBackendKind::Scalar:
            break;
    }
    return kHorizontalVectorWidthAvx2;
}

bool serial_ensemble_avx2_objects_compiled() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return false;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
    return true;
#else
    return false;
#endif
}

size_t horizontal_narrow_vector_width(size_t scalar_bytes) noexcept {
    const bool i16 = scalar_bytes == sizeof(std::int16_t);
    const bool f64 = scalar_bytes == sizeof(double);
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON) || \
    defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
    return i16 ? kHorizontalVectorWidthNeonI16
               : (f64 ? kHorizontalVectorWidthNeonF64
                      : kHorizontalVectorWidthNeon);
#else
    return i16 ? kHorizontalVectorWidthAvx2I16
               : (f64 ? kHorizontalVectorWidthAvx2F64
                      : kHorizontalVectorWidthAvx2);
#endif
}

size_t vertical_cross_shot_i16_narrow_vector_width() noexcept {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
    return kVerticalCrossShotVectorWidthNeonI16;
#else
    return kVerticalCrossShotVectorWidthAvx2I16;
#endif
}

bool serial_ensemble_neon_cross_shot_compiled(size_t scalar_bytes,
                                              bool vertical) noexcept {
#if defined(LDPC_DISABLE_SIMD)
    (void)scalar_bytes;
    (void)vertical;
    return false;
#else
    if (scalar_bytes == sizeof(std::int16_t)) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
        if (vertical) {
            return true;
        }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
        return !vertical;
#else
        return false;
#endif
    }
    // On NEON, f32 and f64 share one file on each axis.
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)
    if (vertical) {
        return true;
    }
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON)
    return !vertical;
#else
    (void)vertical;
    return false;
#endif
#endif
}

size_t horizontal_widest_vector_width(size_t scalar_bytes) noexcept {
    const size_t narrow = horizontal_narrow_vector_width(scalar_bytes);
#if defined(LDPC_DISABLE_SIMD)
    return narrow;
#else
    const bool i16 = scalar_bytes == sizeof(std::int16_t);
    const bool f64 = scalar_bytes == sizeof(double);
    if (i16) {
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
        static const bool i16_avx512_usable =
            detail::runtime_has_avx512bw();
        return i16_avx512_usable ? kHorizontalVectorWidthAvx512I16 : narrow;
#else
        return narrow;
#endif
    }
    // Declared here because a build without the vector objects does not use it.
    const size_t wide = f64 ? kHorizontalVectorWidthAvx512F64
                            : kHorizontalVectorWidthAvx512;
    // Detected once, like every other capability answer here.
    static const bool avx512_usable = []() noexcept {
        const auto capabilities = horizontal_backend_capabilities();
        return capabilities.avx512_compiled && capabilities.avx512_runtime;
    }();
    return avx512_usable ? wide : narrow;
#endif
}

size_t vertical_cross_shot_i16_widest_vector_width() noexcept {
    const size_t narrow = vertical_cross_shot_i16_narrow_vector_width();
#if defined(LDPC_DISABLE_SIMD)
    return narrow;
#elif defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512)
    static const bool avx512_usable = detail::runtime_has_avx512bw();
    return avx512_usable ? kVerticalCrossShotVectorWidthAvx512I16 : narrow;
#else
    return narrow;
#endif
}

size_t horizontal_resolve_vector_width(
    const HorizontalWidthPolicyInput& input) noexcept {
    const size_t narrow = input.narrow_width == 0
                              ? horizontal_narrow_vector_width(sizeof(float))
                              : input.narrow_width;
    if (input.widest_width <= narrow) {
        return narrow;
    }
    if (input.worker_count == 0) {
        return narrow;
    }
    // Supply: kWidenLaneGroupsPerWorker complete lane groups per worker at
    // the wider width. Saturating, because a caller may price an enormous
    // batch and the product must not wrap into a small number that passes.
    const size_t groups = saturating_multiply(
        saturating_multiply(input.widest_width, input.worker_count),
        kWidenLaneGroupsPerWorker);
    if (input.nonzero_shots < groups) {
        return narrow;
    }
    // Members: a short member pass over a deep per-chunk refill pool.
    if (input.member_clause &&
        (input.member_count > kWidenMaxMembers ||
         input.min_chunk_nonzero_shots <
             saturating_multiply(
                 saturating_multiply(input.widest_width, input.worker_count),
                 kWidenChunkTilesPerWorker))) {
        return narrow;
    }
    // Cache: one worker's hot lane state at the wider width, inside
    // kWidenCacheL2Multiple reported L2s, or every hot state of one L3
    // domain inside half the reported L3. An unreported L2 cannot be shown
    // to pass.
    if (input.reported_l2_bytes == 0) {
        return narrow;
    }
    const size_t hot = saturating_multiply(
        saturating_multiply(input.widest_width, input.scalar_bytes),
        saturating_add(input.bit_count, input.edge_count));
    if (!widen_cache_fits(hot, input.reported_l2_bytes,
                          input.reported_l3_bytes,
                          input.cache_worker_count == 0
                              ? input.worker_count
                              : input.cache_worker_count)) {
        return narrow;
    }
    return input.widest_width;
}

size_t horizontal_selected_vector_width_f64() noexcept {
    switch (horizontal_selected_backend_kind()) {
        case HorizontalBackendKind::Avx512:
            return kHorizontalVectorWidthAvx512F64;
        case HorizontalBackendKind::Neon:
            return kHorizontalVectorWidthNeonF64;
        case HorizontalBackendKind::Avx2:
        case HorizontalBackendKind::Avx512NodeLane:
        case HorizontalBackendKind::Avx2NodeLane:
        case HorizontalBackendKind::NeonNodeLane:
        case HorizontalBackendKind::Scalar:
            break;
    }
    return kHorizontalVectorWidthAvx2F64;
}

// The f64 objects are built under the compile-time guards of the f32 ones and
// are selected by the same process-stable rule, so the
// f64 kind is the f32 kind wherever an f64 object exists at all.
HorizontalBackendKind horizontal_selected_backend_kind_f64() noexcept {
#if defined(LDPC_DISABLE_SIMD)
    return HorizontalBackendKind::Scalar;
#elif defined(LDPC_HAVE_ANY_HORIZONTAL_SIMD)
    return horizontal_selected_backend_kind();
#else
    return HorizontalBackendKind::Scalar;
#endif
}

bool horizontal_f64_available() noexcept {
    return horizontal_selected_backend_kind_f64() !=
           HorizontalBackendKind::Scalar;
}

HorizontalRuntimeLevers horizontal_runtime_levers() noexcept {
    HorizontalRuntimeLevers levers;
    levers.selected_backend = horizontal_selected_backend_kind();
    levers.selected_vector_width = horizontal_selected_vector_width();
    levers.capabilities = horizontal_backend_capabilities();
    return levers;
}
