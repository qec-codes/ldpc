// serial_ensemble_int8.tpp
//
// The int8 members of SerialScheduleEnsemble<T>: each member's permuted view
// (rows or columns) of the int8 lane of direct BP, the choice of its kernel with the
// calibration behind it, the member round, and the executors for one shot. The
// batch route is in serial_ensemble_int8_batch.inc, included at its own place.
// Included only by serial_schedule_ensemble.hpp, whose symbols it uses.
//
// The integers end at the member posterior: selection, norms, aggregation and
// repair run the float code of serial_ensemble_selection.tpp. The section below
// states the rest of the contract.
//
// A new int8 kernel is chosen in select_int8_member_backend() and stepped
// through int8_member_round().

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT8_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT8_TPP

namespace ldpc {

// ---------------------------------------------------------------------------
// The int8 member store
// ---------------------------------------------------------------------------
//
// Member diversity as data. The direct family's int8 lane (sticky
// posterior saturation, rank-preserving priors, the per-schedule Q-format)
// exists as one scalar iteration, bpsimd::layered_iteration_dense,
// which walks rows 0..check_count in canonical order and takes no order
// argument. An ensemble member is exactly an order. So each member gets
// a row-permuted copy of the matrix, built once here: row i of member
// m's view is original row order[i], and its edge ids are renumbered
// member-privately (the message array `cb` is member-private, so the
// renumbering is invisible). Posteriors and priors are bit-indexed and
// untouched. The unchanged iteration then walks the member's order
// by walking its own canonical one, and an int8 member with order
// pi decodes as BpDecoder(precision='i8') decodes the row-permuted
// problem (tests/ensembles/test_serial_ensemble_int8_store.py).
//
// The integer domain ends at the member-posterior boundary, exactly as the
// int16 store's does: the dense posterior block is dequantised lazily through
// the same memo (install_int8_dense_view / materialise_dense_posteriors) and
// prior-NLL selection, the norms, the aggregate and the repair tail are the
// float tail unchanged. Nothing is accumulated across members in int8.
//
// Why the rounds are stepped here. The ensemble's
// K-th-convergence admission is a same-round order statistic across members
// (run_multi_member); the direct family's whole-decode int8 objects run the
// iteration loop inside themselves, so the store steps the round body they
// are built from instead: the exported per-round entries
// `bpsimd::layered_iteration_i8_avx512/avx2/neon` where the direct
// lane's own selection admits a vector object at this shape and cap, the
// scalar iteration otherwise. Either composes with
// the sequential loop and the paced member team, and the
// vector entry is bit-exact against the scalar iteration by the whole-decode
// kernel's own argument, which the pi-identity gate re-proves against the
// direct lane.

template <typename T>
void SerialScheduleEnsemble<T>::prepare_int8(bool keep_calibration) {
    ++preparations_;
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t edges = pcm_->csr_ind.size();
    const size_t member_count = members_.size();
    // Resolved at construction (resolved_message_frac_bits).
    int8_frac_bits_ = options_.message_frac_bits;
    int8_mag_max_ = bpsimd::LaneTraits<std::int8_t>::type_mag_max();
    // The transform constants, derived exactly as BpSimdDecoder<int8_t>
    // derives them, refusals included: a normalisation that rounds to no
    // Q0.15 step, or an offset that rounds to no grid step, would make the
    // run compute something its configuration does not say.
    bool degenerate = false;
    int8_norm_q15_ = bpsimd::normalization_q15(
        static_cast<double>(options_.bp.min_sum_normalization), &degenerate);
    if (degenerate) {
        LDPC_THROW(
            "min_sum_normalization quantises to zero in the Q0.15 message "
            "scale; raise it or use a float lane");
    }
    int8_norm_f_ = static_cast<double>(options_.bp.min_sum_normalization);
    int8_offset_q_ = bpsimd::quantize_llr<std::int8_t>(
        static_cast<double>(options_.bp.min_sum_offset), int8_frac_bits_,
        int8_mag_max_);
    if (int8_offset_q_ < 0) {
        int8_offset_q_ = 0;
    }
    if (options_.bp.min_sum_offset > static_cast<T>(0) &&
        int8_offset_q_ == 0) {
        LDPC_THROW(
            "min_sum_offset quantises to zero at this frac_bits; raise "
            "frac_bits or the offset");
    }
    // The permuted member graphs. The validator admits a single-axis set, so
    // the first member's axis is every member's.
    int8_vertical_ = !members_.empty() &&
                     members_.front().axis == SerialEnsembleAxis::VerticalBits;
    // The immutable geometry (Int8Geometry) is built here once, by the owner;
    // a worker clone arrives holding the owner's and builds none of it.
    if (!int8_geometry_) {
        // The prior, through the lane's own rank-preserving quantiser at the
        // lane's own ceiling (the direct family's quantiser).
        const auto priors = quantise_priors<std::int8_t>(channel_llrs_);
        auto geometry = std::make_shared<Int8Geometry>();
        geometry->graphs.resize(member_count);
        for (size_t member_id = 0; member_id < member_count; ++member_id) {
            const std::vector<int>& order = members_[member_id].order;
            if (int8_vertical_) {
                prepare_int8_vertical_member(geometry->graphs[member_id], order);
                continue;
            }
            if (order.size() != checks) {
                LDPC_THROW(
                    "an int8 horizontal member's order must be a permutation of "
                    "the check rows");
            }
            Int8MemberGraph& graph = geometry->graphs[member_id];
            graph.csr_ptr.assign(checks + 1, 0);
            graph.csr_ind.reserve(edges);
            for (size_t slot = 0; slot < checks; ++slot) {
                const int row = order[slot];
                if (row < 0 || static_cast<size_t>(row) >= checks) {
                    LDPC_THROW("an int8 member's order names a check out of range");
                }
                const int start = pcm_->csr_ptr[static_cast<size_t>(row)];
                const int end = pcm_->csr_ptr[static_cast<size_t>(row) + 1];
                graph.csr_ind.insert(graph.csr_ind.end(),
                                     pcm_->csr_ind.begin() + start,
                                     pcm_->csr_ind.begin() + end);
                graph.csr_ptr[slot + 1] = static_cast<int>(graph.csr_ind.size());
            }
        }
        int8_geometry_ = std::move(geometry);
        store_priors(priors);
        if (int8_vertical_) place_int8_vertical_priors();
    }
    int8_member_graphs_ = int8_geometry_->graphs;
    channel_llrs_i8_ = int8_geometry_->prior;
    // Each object's own vertical workspaces.
    int8_vertical_workspaces_.clear();
    if (int8_vertical_) {
        int8_vertical_workspaces_.resize(member_count);
        for (size_t member_id = 0; member_id < member_count; ++member_id) {
            const bpsimd::EngineArgs<std::int8_t>& view =
                int8_member_graphs_[member_id].view;
            auto& workspace = int8_vertical_workspaces_[member_id];
            workspace.ensure(pcm_->bit_count, pcm_->check_count,
                             static_cast<int>(edges), view.max_col_degree,
                             false);
        }
    }
    int8_posteriors_.assign(member_count * bits, 0);
    int8_messages_.assign(member_count * edges, 0);
    int8_syndromes_.assign(member_count * checks, 0);
    int8_iterations_.assign(member_count, 0);
    int8_converged_.assign(member_count, 0);
    select_int8_member_backend(keep_calibration);
}

// The codes in each vertical member's own numbering.
template <typename T>
void SerialScheduleEnsemble<T>::place_int8_vertical_priors() {
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        const std::vector<int>& order = members_[member_id].order;
        Int8MemberGraph& graph = int8_geometry_->graphs[member_id];
        for (size_t slot = 0; slot < order.size(); ++slot) {
            graph.llr_q[slot] = int8_geometry_->prior[static_cast<size_t>(order[slot])];
        }
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::prepare_int8_vertical_member(
    Int8MemberGraph& graph, const std::vector<int>& order) {
    // A vertical member's order is a bit permutation, so it enters as data on
    // the column side: this builds exactly the CSR and CSC the direct
    // vertical lane builds for pcm[:, order] (rows canonical, column i the
    // original column order[i], each row's edges in ascending permuted column
    // order) plus the prior in that numbering. The direct family's exported
    // vertical pieces then walk the member's order by walking their own
    // canonical one, and an int8 vertical member decodes as
    // BpDecoder(precision='i8', schedule=SerialVerticalBitwise) decodes the
    // column-permuted problem: the parity gate, against the direct lane.
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t edges = pcm_->csr_ind.size();
    if (order.size() != bits) {
        LDPC_THROW(
            "an int8 vertical member's order must be a permutation of the "
            "bit columns");
    }
    std::vector<int> slot_of(bits, -1);
    for (size_t slot = 0; slot < bits; ++slot) {
        const int column = order[slot];
        if (column < 0 || static_cast<size_t>(column) >= bits ||
            slot_of[static_cast<size_t>(column)] != -1) {
            LDPC_THROW(
                "an int8 member's order names a bit out of range or twice");
        }
        slot_of[static_cast<size_t>(column)] = static_cast<int>(slot);
    }
    // Rows keep their extents; within a row the edges are re-sorted by the
    // permuted column, which is the order pcm[:, order]'s own CSR lists them.
    graph.csr_ind.resize(edges);
    std::vector<int> row_slots;
    for (size_t row = 0; row < checks; ++row) {
        const int start = pcm_->csr_ptr[row];
        const int end = pcm_->csr_ptr[row + 1];
        row_slots.clear();
        for (int edge = start; edge < end; ++edge) {
            row_slots.push_back(
                slot_of[static_cast<size_t>(pcm_->csr_ind[static_cast<size_t>(edge)])]);
        }
        std::sort(row_slots.begin(), row_slots.end());
        std::copy(row_slots.begin(), row_slots.end(),
                  graph.csr_ind.begin() + start);
    }
    // One CSC over the permuted columns, rows ascending within a column: the
    // same construction PCM::ensure_csc performs on pcm[:, order].
    graph.csc_ptr.assign(bits + 1, 0);
    for (size_t edge = 0; edge < edges; ++edge) {
        ++graph.csc_ptr[static_cast<size_t>(graph.csr_ind[edge]) + 1];
    }
    for (size_t slot = 0; slot < bits; ++slot) {
        graph.csc_ptr[slot + 1] += graph.csc_ptr[slot];
    }
    graph.csc_ind.resize(edges);
    std::vector<int> fill(graph.csc_ptr.begin(), graph.csc_ptr.end() - 1);
    for (size_t row = 0; row < checks; ++row) {
        for (int edge = pcm_->csr_ptr[row]; edge < pcm_->csr_ptr[row + 1];
             ++edge) {
            const size_t slot = static_cast<size_t>(graph.csr_ind[static_cast<size_t>(edge)]);
            const int at = fill[slot]++;
            graph.csc_ind[static_cast<size_t>(at)] = static_cast<int>(row);
        }
    }
    graph.llr_q.resize(bits);  // place_int8_vertical_priors() fills it
    // The view the direct family's vertical pieces read: the same fields
    // BpSimdDecoder<int8_t>::base_args() fills for a one-shot call.
    bpsimd::EngineArgs<std::int8_t>& view = graph.view;
    view = bpsimd::EngineArgs<std::int8_t>{};
    view.csr_ptr = pcm_->csr_ptr.data();
    view.csr_ind = graph.csr_ind.data();
    view.csc_ptr = graph.csc_ptr.data();
    view.csc_ind = graph.csc_ind.data();
    view.check_count = pcm_->check_count;
    view.bit_count = pcm_->bit_count;
    view.edge_count = static_cast<int>(edges);
    // The column permutation keeps the widest column and the widest row.
    view.max_col_degree = graph_storage_->max_col_degree();
    view.max_row_degree = graph_storage_->max_row_degree();
    view.llr_q = graph.llr_q.data();
    view.max_iterations = options_.bp.max_iterations;
    view.check_interval = 1;
    view.offset_q = int8_offset_q_;
    view.norm_q15 = int8_norm_q15_;
    view.norm_f = int8_norm_f_;
    view.mag_max = int8_mag_max_;
    view.frac_bits = int8_frac_bits_;
    view.sticky_posterior = options_.sticky_posterior;
    view.shot_count = 1;
}

// No cache term on the route. The float cross-shot policy declines a tile
// whose per-worker hot lane state exceeds a multiple of the reported L2; this
// route keeps the large codes it serves, where it outruns the float store
// forced past that decline. Its lane state is not the float tile's: the
// horizontal engine stores two magnitudes per row and two bits per edge, a
// fraction of the float width-16 tile's 64 (N + E) bytes, and only the
// vertical engine is dense. Where a call's workers crowd the L3, the call
// narrows its width instead (int8_call_kernel()).
template <typename T>
bool SerialScheduleEnsemble<T>::int8_batch_route(size_t shots,
                                                 int workers) const noexcept {
    // Both axes, because both have an inter-frame engine and the store owns
    // the numbering each of them needs: a horizontal member rides the layered
    // engine on the canonical graph with its row order as data, a vertical
    // member rides the vertical engine on its own column-permuted graph. The
    // kernel field is what says whether one is reachable at all: Scalar
    // there means this build, this cap or this graph's row width refused it.
    //
    // `Auto` takes the same route as `Force`. The engine's
    // one call-shape term is the store's measured per-shot crossover
    // (runtime/call_shape.hpp): a call of fewer active shots than that runs the
    // per-shot route (run_single_shot_int8, or the member team where it serves)
    // over T workers, because a thinly filled thirty-two-lane tile costs more
    // per shot than the per-shot route. The bytes are the per-shot loop's
    // either way, so the crossover is a speed choice only. The count is the
    // call's own classification (shot_class_, set by every caller before it
    // asks). The two modes differ only where no engine is reachable: `Force`
    // refuses by name while `Auto` runs the per-shot loop. The crossover (at
    // least eight) subsumes the `shots >= 2` term, which stays only as the
    // cheap exit a one-shot call takes before its classification is read.
    // secs keeps this route: the engine has no round-s hook, so the chunk's
    // failed shots re-run s rounds through it (batch_decode_int8_member_major).
    return int8_messages() && shots >= 2 &&
           int8_cross_shot_kernel_ != runtime::SimdKernel::Scalar &&
           options_.simd_mode != SerialEnsembleSimdMode::Off &&
           active_shot_count(shot_class_) >= integer_per_shot_crossover(workers);
}

template <typename T>
void SerialScheduleEnsemble<T>::require_int8_cross_shot_reachable() const {
    // What the request says first, what the machine has second, in the int16
    // store's voice: Force names the cross-shot route, and a route this
    // build, CPU, cap or member
    // axis cannot reach is
    // refused.
    if (options_.simd_mode == SerialEnsembleSimdMode::Force &&
        int8_cross_shot_kernel_ == runtime::SimdKernel::Scalar) {
        LDPC_THROW(ensemble_simd::kInt8StoreForceUnavailableReason);
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::select_int8_member_backend(
    bool keep_calibration) {
    if (int8_vertical_) {
        // The cross-shot band of the same route table, asked on the vertical
        // schedule. The direct family's vertical vector kernels are exactly
        // what a member-major batch wants: cross-shot, lane-per-shot,
        // whole-decode objects. The store's own numbering is what lets it reach
        // them: a vertical member's `Int8MemberGraph` is the column-permuted
        // problem `pcm[:, order]`, CSR, CSC and prior, built at preparation for
        // the per-shot route. So a member-major task runs the engine on that
        // graph, in the member's own numbering, and the posterior is read back
        // through the inverse permutation exactly where the per-shot route
        // reads it back.
        //
        // What the engine itself decides and this must agree with: whether a
        // vector backend serves the vertical engine at all (its value record
        // carries no edge identity, so no row degree limits the int8 lane).
        // And the band is a throughput band: a one-shot request answers the
        // batch question only because the table's multi-shot row is
        // objective-independent.
        int8_cross_shot_kernel_ = runtime::SimdKernel::Scalar;
        int8_cross_shot_width_ = 1;
        if (!members_.empty() && !int8_member_graphs_.empty()) {
            const bpsimd::EngineArgs<std::int8_t>& view =
                int8_member_graphs_.front().view;
            if (bpsimd::vertical_vector_path_active(view)) {
                bpsimd::EngineArgs<std::int8_t> shape;
                shape.shot_count = 2;
                shape.bit_count = view.bit_count;
                shape.check_count = view.check_count;
                shape.edge_count = view.edge_count;
                shape.max_row_degree = view.max_row_degree;
                shape.max_col_degree = view.max_col_degree;
                runtime::KernelRequest request = bpsimd::engine_kernel_request(
                    shape, runtime::KernelSchedule::Vertical);
                request.forced = options_.backend_forced;
                request.forced_backend = options_.backend_cap;
                const runtime::RouteKernelPlan plan =
                    bpsimd::direct_route_plan(request);
                switch (plan.cross_shot.kernel) {
#if defined(LDPC_BP_SIMD_AVX512)
                    case runtime::SimdKernel::Avx512_512:
                    case runtime::SimdKernel::Avx512Vl_256:
                        int8_cross_shot_kernel_ = plan.cross_shot.kernel;
                        break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
                    case runtime::SimdKernel::Avx2_256:
                        int8_cross_shot_kernel_ = plan.cross_shot.kernel;
                        break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
                    case runtime::SimdKernel::Neon_128:
                        int8_cross_shot_kernel_ = plan.cross_shot.kernel;
                        break;
#endif
                    default:
                        break;
                }
                int8_cross_shot_width_ =
                    int8_cross_shot_kernel_ == runtime::SimdKernel::Scalar
                        ? 1
                        : static_cast<int>(runtime::simd_kernel_lane_count(
                              int8_cross_shot_kernel_,
                              runtime::KernelPrecision::I8));
            }
        }
        require_int8_cross_shot_reachable();
        // One shot runs the two sweeps of vertical_sweeps.hpp, one member
        // round at a time: the member team's K-th-convergence admission is a
        // same-round order statistic, and the vertical vector kernels own
        // their whole decode.
        int8_member_backend_ = bpsimd::LayeredSingleShotBackend::Scalar;
        int8_posteriors32_.clear();
        int8_row_dl_.clear();
        int8_rows_vectorized_.clear();
        int8_row_words_ = 0;
        return;
    }
    // The round of a member, one row at a time: a one-shot layered request at
    // this store's shape, under this decoder's `backend=` cap, is resolved
    // through the route plan (once, here). A 512-bit selection runs the zmm
    // object, a 256-bit one the ymm object (AVX-512VL implies AVX2), a 128-bit
    // one the NEON object, and every other the scalar iteration. The process
    // bound (LDPC_SIMD_BACKEND) and the CPU probe are inside the plan's
    // availability, so `scalar` keeps the scalar iteration.
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t member_count = members_.size();
    bpsimd::EngineArgs<std::int8_t> shape;
    shape.shot_count = 1;
    shape.bit_count = pcm_->bit_count;
    shape.check_count = pcm_->check_count;
    shape.edge_count = static_cast<int>(pcm_->csr_ind.size());
    shape.max_row_degree = graph_storage_->max_row_degree();
    runtime::KernelRequest request = bpsimd::engine_kernel_request(
        shape, runtime::KernelSchedule::Horizontal);
    request.forced = options_.backend_forced;
    request.forced_backend = options_.backend_cap;
    const runtime::RouteKernelPlan plan = bpsimd::direct_route_plan(request);
    // The cross-shot band of the same plan is the store's batch route: the
    // direct family's inter-frame int8 engine, W shots in
    // the lanes, run member-major on each member's row order. The table's
    // multi-shot row is precision- and objective-independent, so the plan
    // built from this one-shot shape answers the batch question too.
    int8_cross_shot_kernel_ = plan.cross_shot.kernel;
    switch (int8_cross_shot_kernel_) {
#if defined(LDPC_BP_SIMD_AVX512)
        case runtime::SimdKernel::Avx512_512:
            break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
        case runtime::SimdKernel::Avx512Vl_256:
        case runtime::SimdKernel::Avx2_256:
            break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
        case runtime::SimdKernel::Neon_128:
            break;
#endif
        default:
            int8_cross_shot_kernel_ = runtime::SimdKernel::Scalar;
            break;
    }
    int8_cross_shot_width_ =
        int8_cross_shot_kernel_ == runtime::SimdKernel::Scalar
            ? 1
            : static_cast<int>(runtime::simd_kernel_lane_count(
                  int8_cross_shot_kernel_, runtime::KernelPrecision::I8));
    require_int8_cross_shot_reachable();
    int8_member_backend_ = bpsimd::LayeredSingleShotBackend::Scalar;
    switch (plan.batch_one.kernel) {
#if defined(LDPC_BP_SIMD_AVX512)
        case runtime::SimdKernel::Avx512_512:
            int8_member_backend_ = bpsimd::LayeredSingleShotBackend::Avx512;
            break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
        case runtime::SimdKernel::Avx512Vl_256:
        case runtime::SimdKernel::Avx2_256:
            int8_member_backend_ = bpsimd::LayeredSingleShotBackend::Avx2;
            break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
        case runtime::SimdKernel::Neon_128:
            // The AArch64 object: sixteen edges per register, underfilled
            // final blocks, on the same int32-staged member posterior.
            int8_member_backend_ = bpsimd::LayeredSingleShotBackend::Neon;
            break;
#endif
        default:
            break;
    }
    if (int8_member_backend_ == bpsimd::LayeredSingleShotBackend::Scalar) {
        int8_posteriors32_.clear();
        int8_row_dl_.clear();
        int8_rows_vectorized_.clear();
        int8_row_words_ = 0;
        // A backend cap can replace an adopted node lane with this iteration.
        // Resolve its flag and scratch against the newly selected store.
        select_int8_node_lane();
        return;
    }
    // The staged posterior per member and the pass-one row cache per member,
    // the widest row rounded up to whole 16-dword vectors (covers both
    // widths; the AVX2 iteration writes full 8-blocks).
    // A re-resolve re-measures, and a clone does not. `set_backend_cap`
    // re-enters this function, and a calibration taken under the previous cap
    // priced routes that may no longer be the ones on offer, so the answer
    // is cleared and taken again. A worker clone re-enters it too, for its own
    // per-shot blocks, and there the parent's answer is exactly what must
    // survive: the clone assigned it before calling in, and clearing it here
    // would re-time both routes once per worker and let two workers of one
    // call publish different routes.
    if (!keep_calibration) {
        int8_node_lane_calibration_ = Int8NodeLaneCalibration{};
    }
    int8_row_words_ = bp_simd::row_scratch_elements(std::max(graph_storage_->max_row_degree(), 1), 16);
    int8_posteriors32_.assign(member_count * bits, 0);
    int8_row_dl_.assign(member_count * int8_row_words_, 0);
    int8_rows_vectorized_.assign(member_count * kInt8RowsVectorizedStride, 0);
    select_int8_node_lane();
}

// The node lane's own adoption, asked once, here, where the member kernel is
// resolved. It gathers and scatters the vector kernel's int32 staging and it
// tiles check rows, so it is asked only after that kernel is settled and only
// on a horizontal member set.
template <typename T>
void SerialScheduleEnsemble<T>::select_int8_node_lane() {
    int8_node_lane_ = false;
    int8_node_lane_scratch_.reset();
    // The caller's own lever, read first. Every other precision routes its node
    // lane through the shared decision that consults `node_lane_mode`; the int8
    // store answers here instead, so it reads the lever itself, and the lever
    // wins over everything below it: a caller who turned the lane off gets the
    // per-member iteration and the reason says which of the two it was.
    if (options_.node_lane_mode == SerialEnsembleNodeLaneMode::Off) {
        int8_node_lane_reason_ = ensemble_simd::kNodeLaneDisabledReason;
        return;
    }
    // The lane pairs with the member iteration of its own ISA: the primary
    // object (AVX-512 or NEON) with that ISA's iteration, the 256-bit sibling with
    // the AVX2 iteration (the one a capped decoder or an AVX2-only CPU selects).
    // The pairing is what the calibration below times, and what the lane
    // stages its posterior in.
    const bool primary_pair =
        int8_member_backend_ == int8_node_lane_member_backend();
    const bool avx2_pair =
        ensemble_simd::node_lane_i8_avx2_available() &&
        int8_member_backend_ == bpsimd::LayeredSingleShotBackend::Avx2;
    if (int8_vertical_ || (!primary_pair && !avx2_pair) ||
        int8_posteriors32_.empty() || members_.empty()) {
        int8_node_lane_reason_ = ensemble_simd::kNodeLaneInt8StoreReason;
        return;
    }

    // The tiler takes the shared graph and the member orders; a member's row
    // permutation lives inside the layout, exactly as it does for every other
    // lane, so no permuted graph is built for it.
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    std::vector<int> orders(members_.size() * checks);
    for (size_t member = 0; member < members_.size(); ++member) {
        std::copy(members_[member].order.begin(), members_[member].order.end(),
                  orders.begin() +
                      static_cast<std::ptrdiff_t>(member * checks));
    }
    // The geometry is prepared here and it is not what decides: no layout
    // property predicts whether this object wins, so this preparation answers
    // whether the object can tile the shape, and the calibration below answers
    // whether it should; both routes are timed on the caller's own matrix
    // before its first decode. The preparation runs on a declining shape too,
    // which is what lets the parity suite hold the kernel to its oracle there.
    ensemble_simd::NodeLaneI8Graph graph;
    graph.check_count = pcm_->check_count;
    graph.bit_count = pcm_->bit_count;
    graph.edge_count = static_cast<int>(pcm_->csr_ind.size());
    graph.member_count = static_cast<int>(members_.size());
    graph.csr_ptr = pcm_->csr_ptr.data();
    graph.csr_ind = pcm_->csr_ind.data();
    graph.member_orders = orders.data();
    graph.member_order_stride = checks;
    int8_node_lane_scratch_ =
        std::make_unique<ensemble_simd::HorizontalNodeLaneScratchI8>();
    const ensemble_simd::HorizontalNodeLanePolicyDecision decision =
        ensemble_simd::node_lane_i8_prepare(
            graph,
            primary_pair &&
                ensemble_simd::node_lane_i8_backend() != runtime::CpuSimdBackend::Scalar &&
                backend_allows(ensemble_simd::node_lane_i8_backend()),
            *int8_node_lane_scratch_,
            avx2_pair && backend_allows(runtime::CpuSimdBackend::Avx2));
    // The geometry decides whether the lane *can* run; the calibration below
    // decides whether it *does*. `decision.adopt` is the shared policy's
    // answer about the layout: it refuses a shape the object cannot tile.
    // An engaged lane runs inside the working set `node_lane_i8_prepare` just
    // built, so that scratch is released only where the lane is not taken.
    if (!decision.adopt) {
        int8_node_lane_ = false;
        int8_node_lane_reason_ = decision.decline_reason;
        int8_node_lane_scratch_.reset();
        return;
    }
    // Every object, the AVX2 sibling included, is adopted by the same
    // calibration against the member iteration it pairs with.
    if (!int8_node_lane_calibration_.measured &&
        !int8_node_lane_calibration_.noisy) {
        calibrate_int8_node_lane();
    }
    const Int8NodeLaneCalibration& calibration = int8_node_lane_calibration_;
    if (!calibration.measured || calibration.noisy) {
        // One sentence for one outcome. "It could not run" and "it ran and did
        // not resolve the two routes" are the same answer to the only question
        // a caller is asking (was the choice measured), and the member
        // iteration runs either way.
        int8_node_lane_ = false;
        int8_node_lane_reason_ =
            ensemble_simd::kNodeLaneI8CalibrationNoisyReason;
        int8_node_lane_scratch_.reset();
        return;
    }
    int8_node_lane_ =
        static_cast<double>(calibration.lane_ns) *
            ensemble_simd::kNodeLaneI8CalibrationAdoptMargin <
        static_cast<double>(calibration.iteration_ns);
    int8_node_lane_reason_ =
        int8_node_lane_ ? "" : ensemble_simd::kNodeLaneI8CalibrationIterationReason;
    if (!int8_node_lane_) {
        int8_node_lane_scratch_.reset();
    }
}

// Measured adoption at construction: no layout property predicts whether this
// object beats the member iteration, so the store times both routes on the caller's
// own matrix, once, at construction (outside any decode).
//
// What is timed, exactly: `kNodeLaneI8CalibrationRounds` rounds of each route
// on one member, seeded as a real shot seeds it, on a deterministic nonzero
// synthetic syndrome, repeated `kNodeLaneI8CalibrationReps` times with the two
// routes' order alternating so neither pays the other's cache warming twice.
// The medians are what the caller compares and both are published.
//
// One member on one thread is the proxy.
// The member team runs each member's rounds on one thread, so a
// member's own per-round cost is what the two routes differ by. This runs
// single-threaded at construction, on one member: the team
// width the call will use can differ. Timing all M
// members on M threads would multiply the construction cost by M and re-measure
// the same ratio.
//
// The output is unaffected whichever way this goes. The two routes are
// bit-identical per round against the direct family's own row body, so a
// calibration that chose differently on two hosts publishes the same bytes;
// only the route witness moves. That is what makes a timing-keyed choice
// admissible here at all.
template <typename T>
void SerialScheduleEnsemble<T>::calibrate_int8_node_lane() {
    int8_node_lane_calibration_ = Int8NodeLaneCalibration{};
    // The two routes timed here are the node-lane object the preparation
    // selected and the store's member iteration of the same ISA: AVX-512 or AVX2
    // on x86, NEON on AArch64.
#if defined(LDPC_BP_SIMD_AVX512) || defined(LDPC_BP_SIMD_AVX2) || \
    defined(LDPC_BP_SIMD_NEON)
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t edges = pcm_->csr_ind.size();
    if (checks == 0 || bits == 0 || edges == 0 || members_.empty() ||
        int8_posteriors32_.empty() || !int8_node_lane_scratch_) {
        return;
    }
    const ensemble_simd::HorizontalBackendKind lane_isa =
        int8_node_lane_scratch_->backend();
    const bool paired =
        (lane_isa == ensemble_simd::HorizontalBackendKind::Avx512 &&
         int8_member_backend_ == bpsimd::LayeredSingleShotBackend::Avx512) ||
        (lane_isa == ensemble_simd::HorizontalBackendKind::Avx2 &&
         int8_member_backend_ == bpsimd::LayeredSingleShotBackend::Avx2) ||
        (lane_isa == ensemble_simd::HorizontalBackendKind::Neon &&
         int8_member_backend_ == bpsimd::LayeredSingleShotBackend::Neon);
    if (!paired) {
        return;
    }
    // Counted where the measurement actually
    // starts, so the published number is how many
    // times this store timed its two routes.
    ++int8_node_lane_calibrations_;
    // A deterministic nonzero syndrome. It is not a shot anyone decodes and it
    // does not need to be: both routes visit every row of every wave whatever
    // the syndrome is, and what differs between them is the arrangement of
    // that work. A zero syndrome would be wrong for a different reason: the
    // store answers it algebraically and neither kernel would run.
    std::vector<uint8_t> syndrome(checks, 0);
    for (size_t row = 0; row < checks; row += 3) {
        syndrome[row] = 1;
    }
    const std::vector<int>& order = members_.front().order;
    std::vector<uint8_t> permuted(checks, 0);
    for (size_t slot = 0; slot < checks; ++slot) {
        permuted[slot] = syndrome[static_cast<size_t>(order[slot])];
    }
    const Int8MemberGraph& graph = int8_member_graphs_.front();
    std::int32_t* const dl32 = int8_posteriors32_.data();
    std::int8_t* const cb = int8_messages_.data();
    const bool transform = int8_offset_q_ > 0 || int8_norm_q15_ != 0;
    const std::int8_t post_max = 0;

    ensemble_simd::NodeLaneI8Transform lane_transform;
    lane_transform.offset_q = static_cast<int>(int8_offset_q_);
    lane_transform.norm_q15 = int8_norm_q15_;
    lane_transform.mag_max = static_cast<int>(int8_mag_max_);
    lane_transform.degree_one_mag = static_cast<int>(
        bpsimd::LaneTraits<std::int8_t>::degree_one_mag(int8_mag_max_,
                                                        int8_frac_bits_));
    lane_transform.post_max = static_cast<int>(post_max);
    lane_transform.transform = transform;
    lane_transform.sticky = options_.sticky_posterior;

    bpsimd::RoundArgsI8 iteration;
    iteration.csr_ptr = graph.csr_ptr.data();
    iteration.csr_ind = graph.csr_ind.data();
    iteration.check_count = static_cast<int>(checks);
    iteration.synd = permuted.data();
    iteration.dl32 = dl32;
    iteration.cb = cb;
    iteration.offset_q = int8_offset_q_;
    iteration.norm_q15 = int8_norm_q15_;
    iteration.norm_f = int8_norm_f_;
    iteration.mag_max = int8_mag_max_;
    iteration.frac_bits = int8_frac_bits_;
    iteration.post_max = post_max;
    iteration.row_dl = int8_row_dl_.data();
    iteration.transform = transform;
    iteration.sticky = options_.sticky_posterior;

    using Clock = std::chrono::steady_clock;
    const Clock::time_point deadline =
        Clock::now() + std::chrono::nanoseconds(
                           ensemble_simd::kNodeLaneI8CalibrationBudgetNs);
    const auto seed_posterior = [&]() {
        for (size_t bit = 0; bit < bits; ++bit) {
            dl32[bit] = static_cast<std::int32_t>(channel_llrs_i8_[bit]);
        }
    };
    const auto time_lane = [&]() -> uint64_t {
        seed_posterior();
        ensemble_simd::node_lane_i8_begin_shot(*int8_node_lane_scratch_, 0,
                                               syndrome.data());
        const Clock::time_point start = Clock::now();
        for (int round = 0;
             round < ensemble_simd::kNodeLaneI8CalibrationRounds; ++round) {
            ensemble_simd::node_lane_i8_round(*int8_node_lane_scratch_, 0,
                                              dl32, lane_transform);
        }
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count());
    };
    const auto time_iteration = [&]() -> uint64_t {
        seed_posterior();
        std::fill_n(cb, edges, std::int8_t{0});
        const Clock::time_point start = Clock::now();
        for (int round = 0;
             round < ensemble_simd::kNodeLaneI8CalibrationRounds; ++round) {
            // The paired member iteration, named by the same switch the member
            // round dispatches through.
            switch (int8_member_backend_) {
#if defined(LDPC_BP_SIMD_AVX512)
                case bpsimd::LayeredSingleShotBackend::Avx512:
                    bpsimd::layered_iteration_i8_avx512(iteration);
                    break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
                case bpsimd::LayeredSingleShotBackend::Avx2:
                    bpsimd::layered_iteration_i8_avx2(iteration);
                    break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
                case bpsimd::LayeredSingleShotBackend::Neon:
                    bpsimd::layered_iteration_i8_neon(iteration);
                    break;
#endif
                default:
                    break;
            }
        }
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count());
    };

    std::vector<uint64_t> lane_times;
    std::vector<uint64_t> iteration_times;
    // The budget is checked between routes: on a
    // large matrix one repetition of one route can be most of the budget, so
    // a per-repetition check would overshoot it by an entire route. Two
    // repetitions of each is the floor a spread can be computed from, and the
    // budget may cut anything past that and nothing before it.
    bool budget_spent = false;
    for (int rep = 0; rep < ensemble_simd::kNodeLaneI8CalibrationReps &&
                      !budget_spent; ++rep) {
        const bool lane_first = (rep % 2) == 0;
        for (int route = 0; route < 2; ++route) {
            if ((route == 0) == lane_first) {
                lane_times.push_back(time_lane());
            } else {
                iteration_times.push_back(time_iteration());
            }
            if (Clock::now() > deadline && lane_times.size() >= 2U &&
                iteration_times.size() >= 2U) {
                budget_spent = true;
                break;
            }
        }
    }
    const auto median_of = [](std::vector<uint64_t> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2U];
    };
    const auto spread_of = [](const std::vector<uint64_t>& values) {
        const auto bounds = std::minmax_element(values.begin(), values.end());
        return *bounds.first == 0
                   ? 0.0
                   : static_cast<double>(*bounds.second) /
                         static_cast<double>(*bounds.first);
    };
    if (lane_times.size() < 2U || iteration_times.size() < 2U) {
        int8_node_lane_calibration_.noisy = true;
        return;
    }
    int8_node_lane_calibration_.lane_ns = median_of(lane_times);
    int8_node_lane_calibration_.iteration_ns = median_of(iteration_times);
    int8_node_lane_calibration_.measured = true;
    // The guard: the margin between the routes must exceed the scatter within
    // them. A busy machine widens the scatter; a graph too small for the two
    // routes to differ narrows the margin; a clock too coarse for the work
    // does both. All three are the same answer (the measurement did not
    // resolve the two routes) and the member iteration runs.
    const double lane_spread = spread_of(lane_times);
    const double iteration_spread = spread_of(iteration_times);
    const double scatter = std::max(lane_spread, iteration_spread) - 1.0;
    const double faster = static_cast<double>(
        std::min(int8_node_lane_calibration_.lane_ns,
                 int8_node_lane_calibration_.iteration_ns));
    const double margin =
        faster == 0.0
            ? 0.0
            : (static_cast<double>(
                   std::max(int8_node_lane_calibration_.lane_ns,
                            int8_node_lane_calibration_.iteration_ns)) -
               faster) /
                  faster;
    int8_node_lane_calibration_.noisy =
        scatter > ensemble_simd::kNodeLaneI8CalibrationSpreadCeiling - 1.0 ||
        margin <= scatter ||
        int8_node_lane_calibration_.lane_ns <
            ensemble_simd::kNodeLaneI8CalibrationFloorNs ||
        int8_node_lane_calibration_.iteration_ns <
            ensemble_simd::kNodeLaneI8CalibrationFloorNs;
    // Whatever the calibration touched is re-seeded by the first real shot:
    // `int8_begin_shot` refills the staged posterior from the channel, clears
    // the message block on whichever route runs, and refolds the per-tile
    // syndrome masks. Nothing here survives into a decode.
#endif
}

template <typename T>
void SerialScheduleEnsemble<T>::publish_int8_member_backend() {
    // Named as the member kernel that ran, at its lane width: a reader of
    // `selected_backend` on this surface sees the executed route, and
    // `effective_workers` is what tells it whether a team ran it.
    //
    // How many times the decoders that served this call timed the two routes.
    // Published outside the statistics gate, because it belongs to the route
    // witness, and summed by the worker reducer.
    // A single-shot call is served by the store itself and reads one: the
    // measurement it took at construction. A batch is served by worker clones,
    // which inherit that measurement, and therefore
    // reads zero however wide the team is. A batch that reads N has had
    // N workers time their own routes, free to disagree about which one
    // they take.
    counters_.node_lane_calibrations = int8_node_lane_calibrations_;
    if (options_.collect_statistics && int8_node_lane_calibration_.measured) {
        // Published whichever route won, with the margin that the choice was
        // made by.
        counters_.node_lane_calibration_lane_ns =
            int8_node_lane_calibration_.lane_ns;
        counters_.node_lane_calibration_iteration_ns =
            int8_node_lane_calibration_.iteration_ns;
    }
    const ensemble_detail::BackendWitness witness = int8_prepared_witness();
    counters_.selected_backend = witness.backend;
    counters_.selected_vector_width = witness.width;
    if (int8_node_lane_ && node_lane_allowed_) {
        if (options_.collect_statistics && int8_node_lane_scratch_) {
            const ensemble_simd::NodeLaneOccupancy occupancy =
                int8_node_lane_scratch_->occupancy();
            counters_.node_lane_lanes_issued = occupancy.issued;
            counters_.node_lane_lanes_live = occupancy.live;
            counters_.node_lane_lanes_padding = occupancy.padding;
            counters_.node_lane_lanes_degree_tail = occupancy.degree_tail;
        }
    }
}

template <typename T>
ensemble_detail::BackendWitness
SerialScheduleEnsemble<T>::int8_prepared_witness() const noexcept {
    ensemble_detail::BackendWitness witness;
    if (int8_node_lane_ && node_lane_allowed_ && int8_node_lane_scratch_) {
        // The enumerator whose contract is "a lane is a check row" (which is
        // what this object's lanes are) at the width it tiles; the 256-bit
        // sibling is `Avx2NodeLane`, the int16 AVX2 node lane's name.
        const auto node_backend = int8_node_lane_scratch_->backend();
        witness.backend =
            node_backend == ensemble_simd::HorizontalBackendKind::Neon
                ? SerialEnsembleBackend::NeonNodeLane
            : node_backend == ensemble_simd::HorizontalBackendKind::Avx2
                ? SerialEnsembleBackend::Avx2NodeLane
                : SerialEnsembleBackend::Avx512NodeLane;
        witness.width =
            static_cast<int>(ensemble_simd::node_lane_i8_vector_width());
        return witness;
    }
    switch (int8_member_backend_) {
        case bpsimd::LayeredSingleShotBackend::Avx512:
            witness.backend = SerialEnsembleBackend::Avx512;
            witness.width = 16;
            break;
        case bpsimd::LayeredSingleShotBackend::Avx2:
            witness.backend = SerialEnsembleBackend::Avx2;
            witness.width = 8;
            break;
        case bpsimd::LayeredSingleShotBackend::Neon:
            witness.backend = SerialEnsembleBackend::Neon;
            witness.width = 16;
            break;
        default:
            break;
    }
    return witness;
}

template <typename T>
void SerialScheduleEnsemble<T>::int8_begin_shot(detail::SyndromeView syndrome) {
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        int8_begin_member_shot(member_id, syndrome);
    }
}

// One member's seed. Every write is to the member's own slices, so the member
// team seeds each member on the worker that runs its rounds.
template <typename T>
void SerialScheduleEnsemble<T>::int8_begin_member_shot(
    size_t member_id, detail::SyndromeView syndrome) {
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    if (int8_vertical_) {
        // A vertical member reads the syndrome in canonical row order;
        // the store keeps its own copy so the team's rounds read stable
        // memory, and seeds the member from the direct family's template.
        uint8_t* rows = int8_syndromes_.data() + member_id * checks;
        for (size_t row = 0; row < checks; ++row) {
            rows[row] = syndrome[row] != 0 ? 1U : 0U;
        }
        bpsimd::serial_vertical_seed(int8_member_graphs_[member_id].view,
                                     int8_vertical_workspaces_[member_id]);
        int8_iterations_[member_id] = 0;
        int8_converged_[member_id] = 0;
        return;
    }
    if (int8_posteriors32_.empty()) {
        std::copy(channel_llrs_i8_.begin(), channel_llrs_i8_.end(),
                  int8_posteriors_.begin() +
                      static_cast<std::ptrdiff_t>(member_id * bits));
    } else {
        // The vector member kernel works in the int32-staged posterior;
        // the quantised prior widens into it exactly as the direct
        // wrapper widens `llr_q`.
        std::int32_t* const dl32 = int8_posteriors32_.data() + member_id * bits;
        const std::int8_t* const prior = channel_llrs_i8_.data();
        for (size_t bit = 0; bit < bits; ++bit) {
            dl32[bit] = static_cast<std::int32_t>(prior[bit]);
        }
    }
    if (int8_node_lane_ && node_lane_allowed_) {
        // The lane's messages are slot-major, and its
        // per-tile syndrome masks are a function of this shot, so both are
        // seeded here, once per shot per member, off the hot round.
        ensemble_simd::node_lane_i8_begin_shot(
            *int8_node_lane_scratch_, static_cast<int>(member_id),
            syndrome.data());
    }
    // The edge-major messages are left as they are: the member's first
    // round (int8_iterations_ == 0) takes every old message as 0 without
    // loading it and writes them all.
    const std::vector<int>& order = members_[member_id].order;
    uint8_t* permuted =
        int8_syndromes_.data() + member_id * checks;
    for (size_t slot = 0; slot < checks; ++slot) {
        permuted[slot] =
            syndrome[static_cast<size_t>(order[slot])] != 0 ? 1U : 0U;
    }
    int8_iterations_[member_id] = 0;
    int8_converged_[member_id] = 0;
}

template <typename T>
bool SerialScheduleEnsemble<T>::int8_member_round(size_t member_id) {
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const size_t edges = pcm_->csr_ind.size();
    const Int8MemberGraph& graph = int8_member_graphs_[member_id];
    const int* csr_ptr = graph.csr_ptr.data();
    const int* csr_ind = graph.csr_ind.data();
    std::int8_t* dl = int8_posteriors_.data() + member_id * bits;
    std::int8_t* cb = int8_messages_.data() + member_id * edges;
    const uint8_t* synd = int8_syndromes_.data() + member_id * checks;
    const int check_count = static_cast<int>(checks);
    // The direct family's own dispatch: the transform arm is a compile-time
    // body, and so is the sticky one, selected exactly as
    // layered_minsum_scalar_impl selects them for BpSimdDecoder<int8_t>.
    const bool transform = int8_offset_q_ > 0 || int8_norm_q15_ != 0;
    const std::int8_t post_max = 0;
    // The member's first round since int8_begin_shot(): its edge-major
    // messages are unread, every old message is 0 (the row kernels' initial).
    const bool initial = int8_iterations_[member_id] == 0;
    if (int8_vertical_) {
        // The vertical member kernel: one round of the direct family
        // (serial_vertical_scalar.hpp) on this member's column-permuted view,
        // then that family's convergence test.
        auto& workspace = int8_vertical_workspaces_[member_id];
        bpsimd::serial_vertical_round(graph.view, workspace, synd);
        return bpsimd::serial_vertical_converged(graph.view, workspace, synd);
    }
    if (int8_node_lane_ && node_lane_allowed_) {
        // The node lane: one round of a register of rows of one commuting wave at a
        // time, on this member's own layout and its own int32-staged
        // posterior, then the same convergence test every other arm runs. The
        // layout carries the member's row permutation, so the update order is
        // the one the direct kernel would have taken, re-ordered only within a
        // wave, which the colouring licenses.
        std::int32_t* dl32 = int8_posteriors32_.data() + member_id * bits;
        ensemble_simd::NodeLaneI8Transform lane_transform;
        lane_transform.offset_q = static_cast<int>(int8_offset_q_);
        lane_transform.norm_q15 = int8_norm_q15_;
        lane_transform.mag_max = static_cast<int>(int8_mag_max_);
        lane_transform.degree_one_mag = static_cast<int>(
            bpsimd::LaneTraits<std::int8_t>::degree_one_mag(
                int8_mag_max_, int8_frac_bits_));
        lane_transform.post_max = static_cast<int>(post_max);
        lane_transform.transform = transform;
        lane_transform.sticky = options_.sticky_posterior;
        ensemble_simd::node_lane_i8_round(
            *int8_node_lane_scratch_, static_cast<int>(member_id), dl32,
            lane_transform);
        return bp_detail::probe_fold_rows_match(
            csr_ptr, csr_ind, check_count, static_cast<int>(bits), synd, dl32,
            pcm_->csc_ptr.data(), pcm_->csc_ind.data(),
            members_[member_id].order.data());
    }
    if (int8_member_backend_ != bpsimd::LayeredSingleShotBackend::Scalar) {
        // The vector member kernel: the direct lane's per-round
        // entry on this member's permuted graph and int32-staged posterior,
        // then the same convergence test the scalar arm below runs.
        std::int32_t* dl32 = int8_posteriors32_.data() + member_id * bits;
        bpsimd::RoundArgsI8 args;
        args.csr_ptr = csr_ptr;
        args.csr_ind = csr_ind;
        args.check_count = check_count;
        args.synd = synd;
        args.dl32 = dl32;
        args.cb = cb;
        args.offset_q = int8_offset_q_;
        args.norm_q15 = int8_norm_q15_;
        args.norm_f = int8_norm_f_;
        args.mag_max = int8_mag_max_;
        args.frac_bits = int8_frac_bits_;
        args.post_max = post_max;
        args.row_dl = int8_row_dl_.data() + member_id * int8_row_words_;
        args.transform = transform;
        args.sticky = options_.sticky_posterior;
        args.initial = initial;
        uint64_t rows = 0;
        switch (int8_member_backend_) {
#if defined(LDPC_BP_SIMD_AVX512)
            case bpsimd::LayeredSingleShotBackend::Avx512:
                rows = bpsimd::layered_iteration_i8_avx512(args);
                break;
#endif
#if defined(LDPC_BP_SIMD_AVX2)
            case bpsimd::LayeredSingleShotBackend::Avx2:
                rows = bpsimd::layered_iteration_i8_avx2(args);
                break;
#endif
#if defined(LDPC_BP_SIMD_NEON)
            case bpsimd::LayeredSingleShotBackend::Neon:
                rows = bpsimd::layered_iteration_i8_neon(args);
                break;
#endif
            default:
                // Unreachable: select_int8_member_backend() names only the
                // objects this build compiled.
                LDPC_THROW(
                    "the int8 member store selected a vector kernel this "
                    "build does not carry");
        }
        int8_rows_vectorized_[member_id * kInt8RowsVectorizedStride] += rows;
        return bp_detail::probe_fold_rows_match(
            csr_ptr, csr_ind, check_count, static_cast<int>(bits), synd, dl32,
            pcm_->csc_ptr.data(), pcm_->csc_ind.data(),
            members_[member_id].order.data());
    }
    const auto dense = [&](auto first) {
        constexpr bool kInitial = decltype(first)::value;
        if (options_.sticky_posterior) {
            if (transform) {
                bpsimd::layered_iteration_dense<std::int8_t, true, true, kInitial>(
                    csr_ptr, csr_ind, check_count, synd, dl, cb,
                    int8_offset_q_, int8_norm_q15_, int8_norm_f_,
                    int8_mag_max_, int8_frac_bits_, post_max);
            } else {
                bpsimd::layered_iteration_dense<std::int8_t, false, true,
                                            kInitial>(
                    csr_ptr, csr_ind, check_count, synd, dl, cb,
                    int8_offset_q_, int8_norm_q15_, int8_norm_f_,
                    int8_mag_max_, int8_frac_bits_, post_max);
            }
        } else if (transform) {
            bpsimd::layered_iteration_dense<std::int8_t, true, false, kInitial>(
                csr_ptr, csr_ind, check_count, synd, dl, cb, int8_offset_q_,
                int8_norm_q15_, int8_norm_f_, int8_mag_max_, int8_frac_bits_,
                post_max);
        } else {
            bpsimd::layered_iteration_dense<std::int8_t, false, false, kInitial>(
                csr_ptr, csr_ind, check_count, synd, dl, cb, int8_offset_q_,
                int8_norm_q15_, int8_norm_f_, int8_mag_max_, int8_frac_bits_,
                post_max);
        }
    };
    if (initial) {
        dense(std::true_type{});
    } else {
        dense(std::false_type{});
    }
    // The convergence test, every round (the direct family's default check
    // interval is one, and the ensemble's K admission needs the answer every
    // round anyway): the member's rows and syndrome are its own permutation,
    // which `order` maps onto the matrix rows the CSC names.
    return bp_detail::probe_fold_rows_match(
        csr_ptr, csr_ind, check_count, static_cast<int>(bits), synd, dl,
        pcm_->csc_ptr.data(), pcm_->csc_ind.data(),
        members_[member_id].order.data());
}

template <typename T>
void SerialScheduleEnsemble<T>::int8_secs_snapshot(size_t member_id,
                                                    std::int8_t* row) const {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const std::vector<int>& order = members_[member_id].order;
    const bool staged = !int8_posteriors32_.empty();
    const std::int32_t* dl32 =
        staged ? int8_posteriors32_.data() + member_id * bits : nullptr;
    const std::int8_t* dl = int8_vertical_
        ? int8_vertical_workspaces_[member_id].dl.data()
        : int8_posteriors_.data() + member_id * bits;
    for (size_t slot = 0; slot < bits; ++slot) {
        const size_t bit = int8_vertical_ ? static_cast<size_t>(order[slot]) : slot;
        // A staged posterior lies inside the lane's +-mag_max, so it narrows
        // to its code exactly.
        row[bit] = staged ? static_cast<std::int8_t>(dl32[slot]) : dl[slot];
    }
}

// The int8 store's round-minimum history. The fold reads a member's
// posterior where int8_secs_snapshot reads it (the staged int32 row of the
// vector and node-lane arms, the int8 row otherwise; a vertical member
// through its inverse permutation) and keeps its codes in bit
// order: every staged value lies inside +-mag_max, so it narrows exactly, and
// dequantisation (code x step) is monotone, so the minimum of the codes is
// the code of the minimum.
template <typename T>
void SerialScheduleEnsemble<T>::int8_fold_history(size_t member_id,
                                                  bool first) noexcept {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const std::vector<int>& order = members_[member_id].order;
    const bool staged = !int8_posteriors32_.empty();
    const std::int32_t* dl32 =
        staged ? int8_posteriors32_.data() + member_id * bits : nullptr;
    const std::int8_t* dl = int8_vertical_
        ? int8_vertical_workspaces_[member_id].dl.data()
        : int8_posteriors_.data() + member_id * bits;
    std::int8_t* const plane = history_codes8_.data() + member_id * bits;
    // One branch-free loop per arm, so the horizontal arms (bit = slot) run as
    // contiguous vector min loops.
    const auto fold = [&](auto code_of, auto bit_of) {
        if (first) {
            for (size_t slot = 0; slot < bits; ++slot) plane[bit_of(slot)] = code_of(slot);
        } else {
            for (size_t slot = 0; slot < bits; ++slot) {
                std::int8_t& held = plane[bit_of(slot)];
                held = std::min(code_of(slot), held);
            }
        }
    };
    const auto narrow = [dl32](size_t slot) { return static_cast<std::int8_t>(dl32[slot]); };
    const auto codes = [dl](size_t slot) { return dl[slot]; };
    const auto same = [](size_t slot) { return slot; };
    const auto permuted = [&order](size_t slot) { return static_cast<size_t>(order[slot]); };
    if (int8_vertical_) {
        fold(codes, permuted);
    } else {
        staged ? fold(narrow, same) : fold(codes, same);
    }
}

// A failed shot's planes at the batch-one hand-off: on a shot no member
// proved, member 0's and 1's codes dequantised into the float planes
// failure_posterior_data() hands over, beside the member rows.
template <typename T>
void SerialScheduleEnsemble<T>::adopt_int8_history() {
    // Only a shot no member proved hands rows to the repair.
    if (history_codes8_.empty() ||
        std::any_of(int8_converged_.begin(),
                    int8_converged_.begin() +
                        static_cast<std::ptrdiff_t>(members_.size()),
                    [](uint8_t converged) { return converged != 0U; })) {
        return;
    }
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const T step =
        static_cast<T>(ensemble_simd::fixed_point_step(int8_frac_bits_));
    for (size_t member = 0; member < std::min<size_t>(members_.size(), 2U);
         ++member) {
        if (int8_converged_[member] != 0 || int8_iterations_[member] <= 0) {
            continue;
        }
        const std::int8_t* const codes = history_codes8_.data() + member * bits;
        T* const row = history_rows_.data() + member * bits;
        for (size_t bit = 0; bit < bits; ++bit) {
            row[bit] = static_cast<T>(codes[bit]) * step;
        }
        history_[member].completed_rounds = int8_iterations_[member];
        if (options_.collect_statistics) {
            counters_.saturated_history_codes += int8_saturated_codes(codes);
        }
    }
}

// The census of one handed-over plane row: codes at the ceiling (+-mag_max).
template <typename T>
uint64_t SerialScheduleEnsemble<T>::int8_saturated_codes(
    const std::int8_t* row) const noexcept {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    uint64_t count = 0;
    for (size_t bit = 0; bit < bits; ++bit) {
        count += (row[bit] >= int8_mag_max_ || row[bit] <= -int8_mag_max_) ? 1U : 0U;
    }
    return count;
}

template <typename T>
void SerialScheduleEnsemble<T>::run_single_shot_int8(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
    if (int8_member_graphs_.size() != members_.size()) {
        LDPC_THROW("the int8 member store was not prepared");
    }
    reset_first_two_history();
    const bool zero = (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero);
    if (zero) {
        // Every member converges at iteration zero on the zero syndrome; the
        // dense finaliser answers the shot algebraically from that record.
        std::fill(int8_iterations_.begin(), int8_iterations_.end(), 0);
        std::fill(int8_converged_.begin(), int8_converged_.end(), uint8_t{1});
    } else {
        int8_begin_shot(syndrome);
        std::int8_t* const secs = secs_snapshot_rows<std::int8_t>();
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        int proven_count = 0;
        for (int iteration = 0; iteration < options_.bp.max_iterations;
             ++iteration) {
            // Complete every member's current round before applying K: the
            // same deterministic same-round admission run_multi_member()
            // applies, in ascending member id.
            for (size_t member_id = 0; member_id < members_.size();
                 ++member_id) {
                if (int8_converged_[member_id] != 0) {
                    continue;
                }
                const bool converged = int8_member_round(member_id);
                int8_iterations_[member_id] = iteration + 1;
                if (member_id < 2 && !history_codes8_.empty()) {
                    int8_fold_history(member_id, iteration == 0);
                }
                if (converged) {
                    int8_converged_[member_id] = 1;
                    ++proven_count;
                } else if (secs && iteration + 1 == secs_round()) {
                    int8_secs_snapshot(member_id, secs + member_id * bits);
                }
            }
            if (proven_count >= options_.correction_limit) {
                break;
            }
        }
    }
    if (options_.collect_statistics) {
        if (zero) {
            ++counters_.zero_syndrome_fastpath_shots;
        } else {
            ++counters_.scalar_fallback_shots;
        }
        publish_fixed_point_configuration_counters();
    }
    publish_int8_member_backend();
    if (zero) {  // no kernel ran on the zero shot
        counters_.selected_backend = SerialEnsembleBackend::Scalar;
        counters_.selected_vector_width = 1;
    }
    adopt_int8_history();
    finalise_int8_dense_shot(syndrome, output_policy, state, 1, false);
}

template <typename T>
void SerialScheduleEnsemble<T>::run_member_team_int8(
    detail::SyndromeView syndrome,
    int num_threads,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state) {
#ifndef _OPENMP
    (void)num_threads;
    run_single_shot_int8(syndrome, output_policy, state);
#else
    if (int8_member_graphs_.size() != members_.size()) {
        LDPC_THROW("the int8 member store was not prepared");
    }
    reset_first_two_history();
    const bool zero = (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero);
    const int workers = std::max(
        1, std::min(resolve_member_team_threads(num_threads),
                    static_cast<int>(members_.size())));
    // Seeded with the resolved width. The team's width is a
    // property of the call: `resolve_member_team_threads()` and the
    // observable it feeds are documented that way, and both the float and the
    // int16 member teams publish it on a zero shot too. The parallel region
    // below overwrites this with the width the runtime granted; a zero
    // syndrome enters no region, so an initialiser of one would publish a
    // one-worker team for a call that resolved `workers` of them.
    int actual_workers = workers;
    // Whether the team narrowed every staged row itself, and the first
    // exception a worker parked; both are read after the join.
    bool narrowed = false;
    std::exception_ptr team_error;
    if (zero) {
        std::fill(int8_iterations_.begin(), int8_iterations_.end(), 0);
        std::fill(int8_converged_.begin(), int8_converged_.end(), uint8_t{1});
    } else {
        std::int8_t* const secs = secs_snapshot_rows<std::int8_t>();
        const int secs_at = secs_round();
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        const int member_count = static_cast<int>(members_.size());
        const int max_iterations = options_.bp.max_iterations;
        const bool narrow = !int8_vertical_ && !int8_posteriors32_.empty();
        // A seed or a round can throw, and an exception that escapes an
        // OpenMP structured block terminates the process: each worker parks
        // its own here and keeps reaching every collective construct, so the
        // team joins and the exception is rethrown below, as the float32
        // member team does.
        worker_exceptions_.assign(static_cast<size_t>(workers), nullptr);
        // One member per thread on the member pace (detail::MemberPace, the
        // float32 member team's, no team barrier). Each member is seeded,
        // stepped and narrowed by the worker the static schedule gives it; a
        // member starts round i once every running member has finished round
        // i - 1 and stops once K members have proved by round i, so every
        // member runs the sequential route's rounds and the admission is its
        // own. Under `member_cutoff='arrival'` on two or more workers the
        // members race: the first K proofs are the candidates. The team runs
        // one thread a physical core under active binding, as the float32
        // member team does: with a `proc_bind(spread)` clause where the places
        // pair SMT siblings and it fits on distinct cores
        // (runtime::TeamCorePlacement::spreads, no syscall), with the bind-var
        // elsewhere, and, narrower than its request, under
        // runtime::TeamCorePlacement for what the places leave. The body is
        // one lambda entered by either construct.
        detail::MemberPace<ensemble_detail::MemberMask128::kCapacity> pace(
            member_count, options_.correction_limit,
            options_.arrival_cutoff && workers > 1);
        const auto team_body = [&](int id, const ensemble_detail::TeamSync& team) {
            const size_t worker = static_cast<size_t>(id);
            if (worker == 0) actual_workers = team.width;
            pace.join(team.width);
            std::array<int, ensemble_detail::MemberMask128::kCapacity> mine;
            int owned = 0;
            const auto [first, last] = team.slice(member_count, id);
            for (int member_id = first; member_id < last; ++member_id) {
                mine[static_cast<size_t>(owned++)] = member_id;
                try {
                    int8_begin_member_shot(static_cast<size_t>(member_id),
                                           syndrome);
                } catch (...) {
                    worker_exceptions_[worker] = std::current_exception();
                    pace.failed.store(true, std::memory_order_release);
                }
            }
            pace.run_members(
                mine.data(), owned, max_iterations,
                [&](int member_id, int iteration) {
                    const size_t member = static_cast<size_t>(member_id);
                    if (worker_exceptions_[worker]) {
                        return false;
                    }
                    try {
                        const bool converged = int8_member_round(member);
                        int8_iterations_[member] = iteration + 1;
                        // The member's own thread folds its own plane.
                        if (member < 2 && !history_codes8_.empty()) {
                            int8_fold_history(member, iteration == 0);
                        }
                        if (converged) {
                            int8_converged_[member] = 1;
                            return true;
                        }
                        if (secs && iteration + 1 == secs_at) {
                            int8_secs_snapshot(member, secs + member * bits);
                        }
                    } catch (...) {
                        worker_exceptions_[worker] = std::current_exception();
                        pace.failed.store(true, std::memory_order_release);
                    }
                    return false;
                });
            // A failed team is rethrown below, so what it narrowed is never
            // read.
            if (narrow && !pace.failed.load(std::memory_order_acquire)) {
                for (int k = 0; k < owned; ++k) {
                    int8_narrow_member_posterior(
                        static_cast<size_t>(mine[static_cast<size_t>(k)]));
                }
            }
        };
        ensemble_detail::run_member_team(workers, resolve_thread_count(num_threads), team_body);
        narrowed = narrow;
        for (const auto& error : worker_exceptions_) {
            if (error) {
                team_error = error;
                break;
            }
        }
        // Under the arrival cutoff, the members whose proofs arrived first,
        // to which the finaliser restricts its candidates. Handed over only
        // by a team that did not throw, so a failed shot never leaves its
        // mask for the next one.
        if (pace.racing() && !team_error) {
            arrival_admitted_ = {};
            for (int member = 0; member < member_count; ++member) {
                if (pace.admitted[static_cast<size_t>(member)] != 0U) {
                    arrival_admitted_.set(static_cast<size_t>(member));
                }
            }
            arrival_admitted_active_ = true;
        }
    }
    member_team_granted_ = actual_workers;
    if (options_.collect_statistics) {
        if (zero) {
            ++counters_.zero_syndrome_fastpath_shots;
        } else {
            ++counters_.scalar_fallback_shots;
        }
        counters_.effective_workers = actual_workers;
        counters_.effective_workers_min = actual_workers;
        publish_fixed_point_configuration_counters();
    }
    // The per-member kernel that ran, at its width; `effective_workers` is
    // what tells a reader it ran under a team.
    publish_int8_member_backend();
    if (zero) {  // no kernel ran on the zero shot
        counters_.selected_backend = SerialEnsembleBackend::Scalar;
        counters_.selected_vector_width = 1;
    }
    // The partition record and the route are published before the rethrow,
    // so a shot that threw still says how wide its team was.
    if (team_error) {
        std::rethrow_exception(team_error);
    }
    adopt_int8_history();
    finalise_int8_dense_shot(syndrome, output_policy, state, actual_workers,
                             narrowed);
#endif
}

template <typename T>
const T* SerialScheduleEnsemble<T>::install_int8_dense_view(
    const std::int8_t* rows,
    size_t member_stride) {
    if (pcm_->bit_count == 0) {
        dense_posterior_i8_ = nullptr;
        return nullptr;
    }
    const size_t values =
        members_.size() * static_cast<size_t>(pcm_->bit_count);
    if (dequantised_posteriors_.size() != values) {
        dequantised_posteriors_.assign(values, static_cast<T>(0));
    }
    if (dequantised_valid_.size() != members_.size()) {
        dequantised_valid_.assign(members_.size(), 0U);
    } else {
        std::fill(dequantised_valid_.begin(), dequantised_valid_.end(), 0U);
    }
    if (options_.collect_statistics) {
        const size_t bits = static_cast<size_t>(pcm_->bit_count);
        uint64_t saturated = 0;
        for (size_t member = 0; member < members_.size(); ++member) {
            const std::int8_t* row = rows + member * member_stride;
            for (size_t bit = 0; bit < bits; ++bit) {
                if (row[bit] == int8_mag_max_ || row[bit] == -int8_mag_max_) {
                    ++saturated;
                }
            }
        }
        counters_.saturated_member_posteriors += saturated;
    }
    dense_posterior_i16_ = nullptr;
    dense_posterior_i8_ = rows;
    dense_posterior_i8_stride_ = member_stride;
    return dequantised_posteriors_.data();
}

// The vector member kernels' staged posterior narrows exactly into the int8
// block: every value was clamped within +-pmax <= 127 on the way in and on
// every update (the direct wrapper narrows the same way before it publishes).
// Local pointers, so the byte stores alias neither bound and the loop
// vectorises; one member's slices only.
template <typename T>
void SerialScheduleEnsemble<T>::int8_narrow_member_posterior(
    size_t member_id) noexcept {
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    const std::int32_t* const source =
        int8_posteriors32_.data() + member_id * bits;
    std::int8_t* const target = int8_posteriors_.data() + member_id * bits;
    for (size_t bit = 0; bit < bits; ++bit) {
        target[bit] = static_cast<std::int8_t>(source[bit]);
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::finalise_int8_dense_shot(
    detail::SyndromeView syndrome,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    ensemble_detail::ShotSyndromeState state,
    int score_workers,
    bool narrowed) {
    const T* posterior_view = nullptr;
    const bool zero = (allow_zero_syndrome_shortcut_ && state == ensemble_detail::ShotSyndromeState::Zero);
    if (!zero && pcm_->bit_count != 0) {
        if (int8_vertical_) {
            // The member-posterior boundary reads a vertical member back
            // through the inverse permutation: slot i of its view is original
            // bit order[i]. One indexed copy per member per shot.
            const size_t bits = static_cast<size_t>(pcm_->bit_count);
            for (size_t member_id = 0; member_id < members_.size();
                 ++member_id) {
                const std::vector<int>& order = members_[member_id].order;
                std::int8_t* row = int8_posteriors_.data() + member_id * bits;
                const std::int8_t* dl =
                    int8_vertical_workspaces_[member_id].dl.data();
                for (size_t slot = 0; slot < bits; ++slot) {
                    row[static_cast<size_t>(order[slot])] = dl[slot];
                }
            }
        } else if (!int8_posteriors32_.empty() && !narrowed) {
            for (size_t member_id = 0; member_id < members_.size();
                 ++member_id) {
                int8_narrow_member_posterior(member_id);
            }
        }
        posterior_view = install_int8_dense_view(
            int8_posteriors_.data(), static_cast<size_t>(pcm_->bit_count));
    }
    finalise_dense_member_states(
        syndrome, posterior_view, int8_iterations_.data(),
        int8_converged_.data(), output_policy, state, score_workers);
    publish_int8_selected_posterior(zero);
}

template <typename T>
void SerialScheduleEnsemble<T>::publish_int8_selected_posterior(
    bool zero_syndrome) {
    if (last_selected_member_ < 0) return;
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    node_lane_selected_posterior_.resize(bits);
    // The scalar floating members did not run. Publish the selected byte
    // store, or fresh quantised priors for the algebraic zero route.
    const std::int8_t* selected = zero_syndrome ? channel_llrs_i8_.data()
        : (bits ? int8_posteriors_.data() +
                      static_cast<size_t>(last_selected_member_) * bits
                : int8_posteriors_.data());
    ensemble_simd::fixed_point_dequantise(
        selected, node_lane_selected_posterior_.data(), bits,
        static_cast<T>(ensemble_simd::fixed_point_step(int8_frac_bits_)),
        options_.backend_forced, options_.backend_cap);
    node_lane_posterior_published_ = true;
}

template <typename T>
void SerialScheduleEnsemble<T>::finalise_int8_external_shot(
    detail::SyndromeView syndrome,
    const std::int8_t* rows,
    size_t member_stride,
    const int* iterations,
    const uint8_t* converged,
    ensemble_detail::ShotSyndromeState state,
    bool logical_output,
    ensemble_detail::PhysicalOutputMaterialisation output_policy,
    bool publish_failed_logical_output) {
    // The logical route's own publication scope, so the finaliser's
    // projection bookkeeping is decode_logical_prevalidated()'s.
    const LogicalPublicationScope logical_scope(*this, logical_output);
    const T* view =
        pcm_->bit_count == 0 ? nullptr
                             : install_int8_dense_view(rows, member_stride);
    finalise_dense_member_states(
        syndrome, view, iterations, converged,
        logical_output ? ensemble_detail::PhysicalOutputMaterialisation::None
                       : output_policy,
        state);
    if (logical_output && (publish_failed_logical_output || last_converged_)) {
        const size_t projected_member =
            last_selected_member_ >= 0
                ? static_cast<size_t>(last_selected_member_)
                : size_t{0};
        logical_output_.assign(
            static_cast<size_t>(logical_pcm_.check_count), 0);
        publish_selected_logical(projected_member,
                                 detail::MutableRowView(logical_output_));
    }
}

#include "serial_ensemble_int8_batch.inc"

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INT8_TPP
