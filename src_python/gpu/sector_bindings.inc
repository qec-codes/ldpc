// gpu/sector_bindings.inc
//
// Bind the CUDA sector decoder class (bind_gpu_sector) with its docstring,
// constructor and read-back properties under the CPU decoder's method names.
//
// ldpc_sector_bindings.cpp includes this fragment inside its anonymous
// namespace under LDPC_HAS_CUDA. It is not a self-contained header.

template <class Decoder, bool Logical>
ByteVector decode_cuda_sector_row(Decoder& self, nb::object syndrome, int threads) {
    ldpc_py::CudaCallGuard guard(self.call_state.get());
    if (threads < 0) value_error("num_threads must be non-negative");
    const auto input = read_syndromes(syndrome, 1, std::size_t(self.model().detector_count()));
    const auto width = std::size_t(Logical ? self.model().observable_count() : self.model().input_parent_count());
    auto output = ldpc_py::alloc_output<std::uint8_t>(width);
    {
        ldpc_py::GilRelease release;
        self.batch_decode_binary({input.data, input.detectors}, 1, {output.get(), width}, Logical);
    }
    return ldpc_py::adopt_output<std::uint8_t, ByteVector>(std::move(output), {width});
}

void append_vertical_work(nb::dict& out, const ldpc::gpu::SectorVerticalWork& vertical) {
    out["vertical_tiles"] = vertical.tiles;
    out["vertical_columns"] = vertical.columns;
    out["vertical_build_edges"] = vertical.build_edges;
    out["vertical_rescanned_rows"] = vertical.rescanned_rows;
    out["vertical_rescanned_edges"] = vertical.rescanned_edges;
    out["vertical_avoided_rescan_edges"] = vertical.avoided_rescan_edges;
}

template <typename T>
void bind_gpu_sector(nb::module_ &m, const char* name) {
    using Decoder = ldpc_py::BoundCudaSector<T>;
    static const std::string doc = std::string(R"doc(
Decode a sector model on CUDA with typed local storage and sector repair.

Parameters
----------
model : _SectorModel
    Pass the shared immutable parent model. See docs/sector_passing.md and
    docs/options.md for the pass options, or inspect ``options``.
interface_rule : {'exact', 'minsum'}, optional
    Set the cross-sector update rule (default 'exact'). Local updates use
    horizontal or vertical min-sum. 'exact' requires llr_cap <= 60.
repair : {'sector_lsd', 'sector_osd', 'none'}, optional
    Choose the sector repair (default 'sector_lsd'). First-valid selection
    repairs shots that no path proved (failure_aggregate). Otherwise repair
    runs per path.
)doc") + kSectorFailureRowsDoc + R"doc(device_id : int, optional
    CUDA device, default 0.
chunk_shots : int, optional
    Set the resident shot capacity (at most 65,535). The default 0 picks a
    size at construction and reports it here. It picks the smallest chunk at
    full speed, or the largest that memory_budget admits if that is smaller,
    and under 'auto' never drops below the trajectory tasks the device holds
    at once. SectorDecoder.options reports an automatic chunk as 0, and
    explain(shots)['head.chunk_shots'] reports min(shots, chunk). Larger
    batches are split into chunks. If less memory is free during a call, the
    call uses smaller chunks that fit. Failing at the decoder's chunk size
    keeps the smaller chunk until trim(). Failing at one shot raises
    ValueError and resizes the chunk on the next call.
memory_budget : {'auto'} or int or float, optional
    Limit working device memory (default 'auto'). The default uses free memory
    minus max(256 MiB, 1/20 of card memory), or half of free memory if larger,
    at construction and on the first call after trim() (docs/gpu.md, Chunk
    size), assuming one decoder per card. An int sets a byte limit and a float
    in (0, 1] sets a fraction of free memory. Requires chunk_shots to be
    omitted. Construction rejects a byte limit below one shot, and ``None`` is
    rejected. Processes sharing a card should set a budget and call trim()
    when idle.
repair_workspace_budget_bytes : int, optional
    Set a positive byte cap on scratch and cursor memory for each sector's LSD
    or OSD solver. When omitted, the cap is at least 512 MiB and defaults to a
    quarter of an explicit memory_budget, or of device memory with each growth
    bounded by free memory. ``options`` reports the cap, excluding immutable
    graphs, payloads and CUDA overhead. Smaller pools reuse the repair queue
    without changing inference.
use_cuda_graph : bool, optional
    Cache transfer-inclusive graph shapes, default True.
stream_chunks : bool, optional
    Overlap two bounded transport slots around one ordered compute workspace
    on multi-chunk host calls (default False). Streamed graphs contain only
    compute, and input and result copies run on the transport streams.
cooperative_threads : {32, 64, 128}, optional
    Set the threads per trajectory task, with one task per thread block.
    First-valid selection assigns shots to tasks, and cost selection assigns
    (shot, path) pairs. When omitted, node lanes (default or 'force') use 32
    threads if the larger local sector has fewer than 32 rows and 128
    otherwise. With node lanes off and at least 100 rows in the larger local
    sector, the default is 64 when every path is vertical in both sectors and
    128 on a float32 decoder when every path is horizontal with float local
    storage. All other cases default to 32. A small launch (such as one shot)
    with one local storage format runs wider tasks. On a float32 decoder with
    node lanes at width 32 or 128, it uses 512 threads, or 2,048-lane
    clusters if the device supports clusters, a sector has at least 2,048
    columns, every path is horizontal, and per-path exchange uses the exact
    interface. With node lanes off at a width other than 128, it uses 128
    threads. explain(shots)['cooperative_threads'] reports the width used for
    that batch size, such as 512 (or 2,048 with clusters) for one shot on a
    float32 decoder with default node lanes.
layered : bool, optional
    Use paired colour-block orders. Each pair runs the lead order or a seeded
    block permutation, then the same blocks in reverse. Defaults to True
    unless explicit orders are given. This changes inference, and requested
    paths may coincide.
message_precision : {'float', 'i16', 'i8'}, optional
    Set the local message format. Repair uses the decoder's scalar precision.
    Cross-sector updates use the local codes at i8, and at i16 if
    llr_cap <= 60, as on the CPU. Above 60, i16 uses scalar precision.
message_frac_bits : int, optional
    Set fractional bits for integer messages (5..8 for i16, 0..3 for i8).
    Defaults to 6 for i16 and 1 for i8.
path_message_precisions : sequence of {'float', 'i16', 'i8'}, optional
    Set the local format per path across both sectors and all visits. An
    empty sequence uses message_precision. 'float' uses the decoder's scalar
    precision, which physical interfaces and repair keep on every path.
path_message_frac_bits : sequence of int, optional
    Set fractional bits per path. When empty, paths matching
    message_precision keep its scale and other paths use their format default
    (6 for i16, 1 for i8). Explicit float entries require 0, i16 takes 5..8,
    and i8 takes 0..3.
)doc" + kSectorIntervisitRepairDoc + kSectorIterationsDoc + kSectorPathSelectionDoc + R"doc(proof : {'syndrome', 'logical_sector'}, optional
    Choose what a proof certifies. The default 'syndrome' checks every original
    syndrome row. 'logical_sector' also accepts a proof on the rows of the one
    sector supporting the observables, ranked after proofs of every row as on
    the CPU, and outputs logical predictions. Hard reweighting can still solve
    the other sector to certify decisions for exchange.
path_min_sum_normalizations : sequence of float, optional
    Set the min-sum scale in (0, 1] per path in the decoder's scalar precision,
    fixed across both sectors and all visits. An empty sequence uses
    min_sum_normalization.
)doc" + kSectorExchangeDoc + kSectorPathAxesDoc + R"doc(node_lane_mode : {'off', 'force'}, optional
    'off' processes one row per full warp. When omitted together with
    cooperative_threads, 'force' is used for MinSum local updates with a
    MinSum or Exact interface and float, i16 or i8 local storage if every
    path is horizontal in both sectors, or if axes are mixed and the larger
    local sector has at least 100 rows. That default uses 128-thread tasks
    (or 32 below 32 rows, with the same output). Other cases use 'off'.
    'force' packs independent rows into warp subgroups while preserving dependent row order. Actual parallel
    work is reported by node_wave_tiles and node_wave_rows when statistics are enabled.
    Vertical paths always run cached check-disjoint column waves. This setting
    controls only horizontal row waves and vertical work counters.
collect_statistics : bool, optional
    Collect horizontal node-wave and vertical cache work counts (default
    False). Vertical counters require node_lane_mode='force', while vertical
    paths run the same cached waves uncounted under 'off'. Work fields are
    zero when disabled, and route, proof, cost, repair and entered-path
    metadata remain available. This execution setting does not change decoding.
bits_per_step, candidate_tie_shift : optional
    Configure the shared order-0 LSD solver, with defaults 1 and 0.
    Non-default values require sector_lsd repair because CUDA has no
    whole-matrix fallback.
repair_prior_residual : bool, optional
    Accepted only at its default False. Restoring the integer prior residual
    is rejected on this backend.
refinement : int, optional
    Set the post-LSD-0 refinement limit in [0, 1024] for each sector's LSD
    solves, with the sector constants of the CPU. The default 0 runs only
    LSD-0. Positive values change inference and require bits_per_step=1. A
    sector refines when its compact matrix has at most 22,528 checks and no
    more checks than columns. Other sectors run order 0 and record the
    sectors, solve count and reason in counters['lsd_refine_unrefined'].
    Positive values also populate the seven lsd_refine_* entries in counters.

**kwargs
    Unknown keywords raise ``ValueError`` for ``SectorDecoder``.

Notes
-----
This private binding owns its mutable device workspace. Calls on the same
decoder, including calls from a borrowing window, must not overlap.
num_threads is accepted for compatibility and must be non-negative. One host
thread launches the GPU work, so num_threads does not affect scheduling.
Every accepted result satisfies the original parent syndrome, or its logical
sector under proof='logical_sector'. Unresolved results keep their
best-effort correction and route. Workspace diagnostics exclude
immutable model arrays and published host metadata. Horizontal and vertical
MinSum accept float32, int16 and int8 local storage on a float32 decoder and
float local storage on a float64 decoder (integer storage requires
precision='f32' or the CPU backend). Forced node waves preserve horizontal row
and vertical column order. Local row-XOR/biclique rewrites retain
original-parent proof. Product-sum updates, whole-matrix fallbacks,
repair_prior_residual and CPU SIMD or shot-lane options are rejected. Cost
selection repairs all unproven paths together.
)doc";
    const auto construct = [](Decoder *self, std::shared_ptr<const ldpc::SectorModel> model, nb::object passes,
               int iterations_per_sector, int local_check_interval,
               bool stop_at_first_valid, int min_feedback_visits,
               int paths, bool stop_at_first_valid_path, nb::object seed,
               const std::string &axis, nb::object direction,
               const std::string &interface_rule, bool warm, double llr_cap,
               double min_sum_offset, double min_sum_normalization, double min_sum_clamp,
               const std::string &repair, const std::string &failure_aggregate,
               const std::string &fallback, const std::string &backend, int force_lane_width,
               nb::object node_lane_mode, int device_id,
               std::size_t chunk_shots, bool use_cuda_graph,
               nb::object layered, nb::object layered_colouring,
               bool stream_chunks, const std::string& message_precision,
               std::optional<int> message_frac_bits, const std::string& prior_policy, bool path_refill,
               nb::object cooperative_threads,
               const std::vector<std::vector<int>>& explicit_orders, const std::vector<int>& explicit_axes,
               const std::vector<std::vector<int>>& path_visit_options,
               std::size_t repair_workspace_budget_bytes, int bits_per_step, int candidate_tie_shift,
                bool repair_prior_residual, int lsd_refine,
               const std::vector<std::string>& path_message_precisions,
               const std::vector<int>& path_message_frac_bits,
               const std::vector<T>& path_min_sum_normalizations, bool collect_statistics,
               const std::string& intervisit_repair,
               const std::vector<int>& iterations_per_pass, int correction_limit,
               const std::string& proof,
               double hard_reweight_weight, const std::vector<std::string>& path_prior_policies,
               const std::vector<std::string>& path_interface_rules,
               const std::string& llr_history, const std::optional<std::string>& member_cutoff,
               const std::vector<std::string>& path_axes, nb::object memory_budget, nb::kwargs extra) {
                int task_width = launch_integer(cooperative_threads, "cooperative_threads", 32);
                if (task_width != 32 && task_width != 64 && task_width != 128)
                    value_error("cooperative_threads must be 32, 64 or 128");
                if (!node_lane_mode.is_none() && !nb::isinstance<nb::str>(node_lane_mode))
                    value_error("node_lane_mode must be 'off' or 'force'");
                ldpc::SectorOptions<T> o;
                o.layered = explicit_orders.empty();
                parse_schedule_source(o, passes, seed, layered, layered_colouring, explicit_orders);
                parse_options(o, iterations_per_sector, local_check_interval, stop_at_first_valid, min_feedback_visits, paths,
                              stop_at_first_valid_path, axis, direction_name(direction), interface_rule,
                              warm, llr_cap, min_sum_offset, min_sum_normalization, min_sum_clamp,
                              repair, failure_aggregate, fallback, backend, force_lane_width,
                              node_lane_mode.is_none() ? "off" : nb::cast<std::string>(node_lane_mode));
                parse_local_options(o, message_precision, message_frac_bits, prior_policy, path_refill,
                                    path_message_precisions, path_message_frac_bits, path_min_sum_normalizations);
                parse_visit_options(o, layered_colouring, explicit_orders, explicit_axes, path_visit_options,
                                    iterations_per_pass, correction_limit);
                // On CUDA, default to arrival when correction_limit > 0.
                o.arrival_cutoff = member_cutoff ? ldpc_py::parse_member_cutoff(*member_cutoff)
                                                 : correction_limit > 0;
                parse_proof(o, proof);
                parse_intervisit_options(o, intervisit_repair);
                parse_exchange_options(o, hard_reweight_weight, path_prior_policies, path_interface_rules, llr_history);
                parse_path_axes(o, path_axes);
                parse_sector_repair_options(o, bits_per_step, candidate_tie_shift, repair_prior_residual,
                                            lsd_refine);
                resolve_logical_support(*model, direction, o);
                if (extra.contains("joint_repair")) {
                    o.joint_repair = nb::cast<bool>(extra["joint_repair"]);
                    nb::del(extra["joint_repair"]);
                }
                parse_window_proof_model(o, extra);
                parse_commit_columns(o, extra);
                refuse_unknown_keywords(extra);
                // When node_lane_mode and cooperative_threads are omitted,
                // enable node lanes for float, i16 or i8 local storage (shared
                // or per-path) if all visits are horizontal, or if axes are
                // mixed and the larger local sector has at least
                // kSectorWideVerticalRows rows. Vertical visits keep their
                // cached column waves while lanes count their work. Leave
                // malformed explicit_axes or path_axes unchanged so validation
                // rejects them. From that row count up, lanes speed up
                // mixed-axis batches with the same output. Below it,
                // 32-thread tasks without lanes are faster.
                const bool well_formed = o.paths > 0 &&
                    (o.explicit_axes.empty() || (o.explicit_axes.size() == 2 * std::size_t(o.paths) &&
                                                 o.explicit_orders.size() == 2 * std::size_t(o.paths))) &&
                    (o.path_axes.empty() || o.path_axes.size() == std::size_t(o.paths));
                // Count (path, sector) visits that use `axis`.
                const auto visits_on = [&](ldpc::SectorAxis axis) {
                    int count = 0;
                    for (int path = 0; well_formed && path < o.paths; ++path)
                        for (int sector = 0; sector < 2; ++sector)
                            count += ldpc::sector_path_axis(o, path, sector) == axis;
                    return count;
                };
                const int horizontal_visits = visits_on(ldpc::SectorAxis::Horizontal);
                const bool wide = std::max(model->local_graph(0).rows, model->local_graph(1).rows) >= kSectorWideVerticalRows;
                if (node_lane_mode.is_none() && cooperative_threads.is_none() &&
                    (o.message_precision == ldpc::SerialEnsembleMessagePrecision::Float ||
                     o.message_precision == ldpc::SerialEnsembleMessagePrecision::Int16 ||
                     o.message_precision == ldpc::SerialEnsembleMessagePrecision::Int8) &&
                    (horizontal_visits == 2 * o.paths || (horizontal_visits > 0 && wide)))
                    o.node_lane_mode = ldpc::SectorNodeLaneMode::Force;
                // When cooperative_threads is omitted, node lanes use 32
                // threads below kSectorNarrowLaneRows rows in the larger
                // sector and 128 otherwise. Without lanes, from
                // kSectorWideVerticalRows rows up, all-vertical paths use 64,
                // all-horizontal float paths on float32 use 128, and other
                // cases use 32. Narrow tasks run faster below these thresholds
                // and wide tasks run faster above them.
                if (cooperative_threads.is_none()) {
                    bool float_paths = std::is_same_v<T, float> &&
                        (o.path_message_precisions.empty() || o.path_message_precisions.size() == std::size_t(o.paths));
                    for (int path = 0; float_paths && path < o.paths; ++path)
                        float_paths = ldpc::sector_path_message_precision(o, path) ==
                                      ldpc::SerialEnsembleMessagePrecision::Float;
                    if (o.node_lane_mode == ldpc::SectorNodeLaneMode::Force)
                        task_width = std::max(model->local_graph(0).rows, model->local_graph(1).rows) < kSectorNarrowLaneRows
                            ? 32 : 128;
                    else if (well_formed && visits_on(ldpc::SectorAxis::Vertical) == 2 * o.paths && wide)
                        task_width = 64;
                    else if (well_formed && horizontal_visits == 2 * o.paths && wide && float_paths)
                        task_width = 128;
                }
                ldpc::gpu::SectorExecution execution{device_id, chunk_shots, use_cuda_graph,
                    stream_chunks,
                    task_width, repair_workspace_budget_bytes, collect_statistics};
                parse_memory_budget(memory_budget, execution);
                try {
                    if (!self) {
                        Decoder::validate_preparation(model, o, execution);
                        return;
                    }
                    new (self) Decoder(std::move(model), o, execution);
                } catch (const std::runtime_error &e) {
                    value_error(e.what());
                }
            };
    auto cls = nb::class_<Decoder>(m, name, doc.c_str());
    def_validate_and_init(cls, +construct, doc.c_str(),
            "node_lane_mode"_a = nb::none(), "device_id"_a = 0,
            "chunk_shots"_a = 0, "use_cuda_graph"_a = true,
            "layered"_a = nb::borrow<nb::object>(Py_Ellipsis),
            "layered_colouring"_a = nb::borrow<nb::object>(Py_Ellipsis),
            "stream_chunks"_a = false,
            "message_precision"_a = "float", "message_frac_bits"_a = nb::none(),
            "prior_policy"_a = "feedback", "path_refill"_a = false,
            "cooperative_threads"_a = nb::none(),
            "explicit_orders"_a = std::vector<std::vector<int>>{}, "explicit_axes"_a = std::vector<int>{},
            "path_visit_options"_a = std::vector<std::vector<int>>{},
            "repair_workspace_budget_bytes"_a = ldpc::GpuOptions{}.repair_workspace_budget_bytes,
            "bits_per_step"_a = 1, "candidate_tie_shift"_a = 0,
            "repair_prior_residual"_a = false, "refinement"_a = 0,
            "path_message_precisions"_a = std::vector<std::string>{},
            "path_message_frac_bits"_a = std::vector<int>{},
            "path_min_sum_normalizations"_a = std::vector<T>{}, "collect_statistics"_a = false,
            "intervisit_repair"_a = "off",
            "iterations_per_pass"_a = std::vector<int>{}, "correction_limit"_a = 0,
            "proof"_a = "syndrome", "hard_reweight_weight"_a = 0.75,
            "path_prior_policies"_a = std::vector<std::string>{}, "path_interface_rules"_a = std::vector<std::string>{},
            "llr_history"_a = "final", "member_cutoff"_a = nb::none(),
            "path_axes"_a = std::vector<std::string>{}, "memory_budget"_a.none() = "auto", "kwargs"_a);
    const auto guarded = [](auto getter) {
        return [getter](const Decoder& self) {
            ldpc_py::CudaCallGuard guard(self.call_state.get());
            return (self.*getter)();
        };
    };
    cls
        .def("decode", &decode_cuda_sector_row<Decoder, false>,
            "syndrome"_a.none(), "num_threads"_a = 1, R"doc(
Decode one syndrome and publish last_result.

Parameters
----------
syndrome : array_like, shape (detectors,)
    Binary original detector target.
num_threads : int, optional
    Must be non-negative (default 1). One host thread launches the GPU work,
    so this compatibility argument has no effect.

Returns
-------
numpy.ndarray, shape (input_parents,), dtype uint8
    Owned physical correction, including deterministic parent bits.
)doc")
        .def("decode_logical", &decode_cuda_sector_row<Decoder, true>,
            "syndrome"_a.none(), "num_threads"_a = 1, R"doc(
Decode one syndrome and project its original logical observables.

Parameters
----------
syndrome : array_like, shape (detectors,)
    Binary original detector target.
num_threads : int, optional
    Must be non-negative (default 1). One host thread launches the GPU work,
    so this compatibility argument has no effect.

Returns
-------
numpy.ndarray, shape (observables,), dtype uint8
    Owned logical prediction. last_result reports proof and route.
)doc")
        .def(
            "batch_decode",
            [](Decoder &self, nb::object syndromes, int threads, bool logical, bool bit_packed) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                if (threads < 0)
                    value_error("num_threads must be non-negative");
                const auto detectors = std::size_t(self.model().detector_count());
                const auto width = std::size_t(logical ? self.model().observable_count()
                                                       : self.model().input_parent_count());
                SectorBatch batch;
                batch.read(syndromes, detectors, width, bit_packed);
                {
                    ldpc_py::GilRelease release;
                    const std::size_t shots = batch.in.shots, row = bit_packed ? (detectors + 7) / 8 : detectors;
                    const std::span<const std::uint8_t> rows(
                        batch.in.data, ldpc::detail::checked_rows_extent(batch.in.stride, shots, row));
                    const std::span<std::uint8_t> bits(batch.out.get(), shots * batch.row_bytes);
                    // Stage bool or pre-checked inputs without a second scan.
                    if (bit_packed) self.batch_decode_packed(rows, batch.in.stride, shots, bits, logical);
                    else if (batch.bytes.binary) self.batch_decode_binary(rows, shots, bits, logical);
                    else self.batch_decode_flat(rows, shots, bits, logical);
                    for (std::size_t shot = 0; shot < shots; ++shot)
                        batch.routes.get()[shot] = std::uint8_t(self.results()[shot].route);
                }
                return batch.adopt();
            },
            "syndromes"_a, "num_threads"_a = 0, "logical"_a = false, "bit_packed"_a = false, R"doc(
Decode a batch through bounded resident chunks.

Parameters
----------
syndromes : array_like, shape (shots, detectors)
    Binary original detector targets.
num_threads : int, optional
    Must be non-negative (default 0). One host thread launches the GPU work,
    so this compatibility argument has no effect.
logical : bool, optional
    Return original logical predictions instead of physical bits, default False.
bit_packed : bool, optional
    Pack eight values per byte in inputs and outputs, lowest bit first
    (default False).

Returns
-------
bits : numpy.ndarray, shape (shots, width), dtype uint8
    Decoded bits, with width equal to observables when logical=True and
    input_parents otherwise. Unresolved shots keep their best-effort output.
routes : numpy.ndarray, shape (shots,), dtype uint8
    SectorRoute codes. Unresolved marks shots whose original syndrome (or
    logical sector under proof='logical_sector') was not proved.
)doc")
        .def_prop_ro("repair_form", [](const Decoder &self) { return self.repair_form(); },
                     "Return the repair mode ('none', 'every_path' or 'rows: ...'), matching "
                     "explain()['repair'].")
        .def_prop_ro("joint_repair", [](const Decoder &self) { return self.joint_repair(); },
                     "Whether a shot whose paths disagree is repaired in both sectors together.")
        .def_prop_ro("options",
                     [](const Decoder &self) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                         auto out = options_dict<T>(self.options());
                         const auto &e = self.execution();
                         out["backend"] = "cuda";
                         out["device_id"] = e.device_id;
                         out["chunk_shots"] = e.chunk_shots;
                         out["memory_budget"] = memory_budget_value(e);
                         out["repair_workspace_budget_bytes"] = self.repair_workspace_budget_bytes();
                         out["use_cuda_graph"] = e.use_cuda_graph;
                         out["stream_chunks"] = e.stream_chunks;
                         out["collect_statistics"] = e.collect_statistics;
                         out["cooperative_threads"] = e.cooperative_threads;
                         return out;
                     }, "Resolved inference and CUDA execution options.")
        .def_prop_ro("last_result",
                     [](const Decoder &self) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                         const auto r = self.results().empty() ? ldpc::gpu::SectorResult{}
                                                               : self.results().back();
                         nb::dict out;
                         out["route"] = std::string(route_name(r.route));
                         out["valid"] = r.valid;
                         out["cost"] = r.cost;
                         out["path"] = r.path;
                         out["cycle"] = r.checkpoint;
                         out["sector_repairs"] = r.repairs;
                         out["paths_started"] = r.paths_started;
                         out["node_wave_tiles"] = r.node_wave_tiles;
                         out["node_wave_rows"] = r.node_wave_rows;
                         append_vertical_work(out, r.vertical);

                         return out;
                     }, "Final shot's route, proof, cost, path, checkpoint, repair and entered-path counts.")
        .def_prop_ro("_unrefined_sectors",
                     [](const Decoder &self) {
                         nb::list sectors;
                         for (int s = 0; s < 2; ++s)
                             if ((self.unrefined_sectors() >> s) & 1u) sectors.append(s);
                         return nb::tuple(sectors);
                     },
                     "Return sectors that run order 0 under positive refinement because no CUDA "
                     "refinement solver holds their compact matrix. Empty when all sectors refine.")
        .def_prop_ro("_bounded_exchange_tasks",
                     [](const Decoder &self) { return self.launch_info().bounded_exchange_tasks; },
                     "Return the (shot, path) task capacity of the bounded exchange entry used "
                     "by larger launches, or 0 if unused.")
        .def_prop_ro("counters",
                     [](const Decoder &self) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                         nb::dict out;
                         std::size_t unresolved = 0, repairs = 0, joint = 0, started = 0;
                         std::uint64_t node_tiles = 0, node_rows = 0;
                         ldpc::gpu::SectorVerticalWork vertical;
                         for (const auto &result : self.results()) {
                             unresolved += !result.valid;
                             repairs += std::size_t(result.repairs);
                             joint += result.opened;
                             started += result.paths_started;
                             node_tiles += result.node_wave_tiles;
                             node_rows += result.node_wave_rows;
                             vertical.add(result.vertical);
                         }
                         out["shots"] = self.results().size();
                         out["collect_statistics"] = self.execution().collect_statistics;
                         out["unresolved"] = unresolved;
                         out["sector_repairs"] = repairs;
                         out["joint_repairs"] = joint;
                         out["paths_started"] = started;
                         out["node_wave_tiles"] = node_tiles;
                         out["node_wave_rows"] = node_rows;
                         out["vertical_workspace_bytes"] = self.vertical_workspace_bytes();
                         // Include refinement counters from the last call when
                         // lsd_refine > 0.
                         if (self.options().lsd.lsd_refine > 0) {
                             const auto refine = self.refine_counts();
                             out["lsd_refine_solves"] = refine.solves;
                             out["lsd_refine_shots"] = refine.shots;
                             out["lsd_refine_admissions"] = refine.admissions;
                             out["lsd_refine_witnesses"] = refine.witnesses;
                             out["lsd_refine_moves"] = refine.moves;
                             out["lsd_refine_arena_full"] = refine.arena_full;
                             out["lsd_refine_arena_full_shots"] = refine.arena_full_shots;
                             // Record any sectors that fell back to order 0,
                             // their solve count in the last call, and why.
                             if (const unsigned unrefined = self.unrefined_sectors()) {
                                 nb::dict entry;
                                 nb::list sectors;
                                 for (int s = 0; s < 2; ++s)
                                     if ((unrefined >> s) & 1u) sectors.append(s);
                                 entry["sectors"] = sectors;
                                 entry["solves"] = self.unrefined_solves();
                                 entry["reason"] = std::string(ldpc::gpu::kLsdRefineRefusal);
                                 out["lsd_refine_unrefined"] = entry;
                             }
                         }
                         out["repair_worker_slot_limits"] = std::array{
                             self.repair_worker_slot_limit(0), self.repair_worker_slot_limit(1)};
                         out["repair_worker_slot_bytes"] = std::array{
                             self.repair_worker_slot_bytes(0), self.repair_worker_slot_bytes(1)};
                         out["repair_workspace_bytes"] = std::array{
                             self.repair_workspace_bytes(0), self.repair_workspace_bytes(1)};
                         append_vertical_work(out, vertical);

                         out["paths_skipped"] = self.results().size() * self.options().paths - started;
                         const auto observed_shots = self.last_execution_shape().shots;
                         out["ordered_prefix"] = self.ordered_prefix(observed_shots
                             ? std::min(observed_shots, self.execution().chunk_shots) : self.execution().chunk_shots);
                         out["kernel"] = self.kernel_name();
                         out["lane_width"] = 1;
                         const auto &launch = self.launch_info();
                         out["active_blocks_per_sm"] = launch.active_blocks_per_sm;
                         out["active_warps_per_sm"] = launch.active_blocks_per_sm *
                                                      self.execution().cooperative_threads / 32;
                         out["max_warps_per_sm"] = launch.max_warps_per_sm;
                         out["multiprocessors"] = launch.multiprocessors;
                         out["registers_per_thread"] = launch.registers_per_thread;
                         const std::string entry = self.last_execution_entry();
                         const bool borrowed = entry == "device_preparation" || entry == "device_segmented";
                         auto observed = cuda_execution_descriptor<T>(self, self.last_execution_shape().shots,
                             borrowed ? "device" : "batch");
                         observed["path_capacity"] = ldpc_py::path_capacity_readback::path_capacity_dict(
                             self.path_capacity(self.last_execution_shape().shots));
                         observed["observed_entry"] = self.last_execution_entry();
                         observed["logical"] = self.last_execution_logical();
                         observed["observation_scope"] = borrowed
                             ? "last device-entry preparation only; outer graph replay does not refresh this record"
                             : entry == "none" ? "no call entry has been observed"
                             : "last host batch call entry; work is published separately after completion";
                         out["execution"] = observed;
                         out["graph_captures"] = self.graph_captures();
                         out["graph_launches"] = self.graph_launches();
                         return out;
                     }, "Return call, graph and resource counters. Work counts need collect_statistics=True. "
                        "Occupancy reports capacity rather than utilisation.")
        .def("execution_descriptor", [](const Decoder& self, std::size_t shots, const std::string& entry) {
            ldpc_py::CudaCallGuard guard(self.call_state.get());
            return cuda_execution_descriptor<T>(self, shots, entry);
        }, "shots"_a, "entry_point"_a = "batch",
           "Describe a host batch, single shot or borrowed device entry without allocating work. "
           "When set, path_axes lists one axis per path and path_sector_axes (from explicit_axes) "
           "lists one axis per (path, sector) pair in path-major order.")
        .def_prop_ro("lane_width", [](const Decoder &) { return 1; },
                     "Each path state holds one shot. CUDA cooperation is reported separately.")
        .def_prop_ro("kernel_name", guarded(&Decoder::kernel_name),
                     "Native CUDA axis, local storage and task executor name.")
        .def_prop_ro("path_capacity", [](const Decoder& self) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                         return ldpc_py::path_capacity_readback::path_capacity_dict(self.path_capacity());
                     }, ldpc_py::path_capacity_readback::kPathCapacityDoc)
        .def_prop_ro("workspace_bytes",
                     [](const Decoder &self) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                         return self.device_workspace_bytes() + self.pinned_workspace_bytes();
                     }, "Return mutable device and pinned bytes, including repair, excluding model and host metadata.")
        .def_prop_ro("local_message_storage_bytes", guarded(&Decoder::local_message_storage_bytes),
            "Return retained local posterior and check-message capacity inside the device workspace.")
        .def_prop_ro("device_immutable_bytes", guarded(&Decoder::device_immutable_bytes),
            "Owned immutable device payload capacity, including repair geometry.")
        .def_prop_ro("device_owned_bytes", guarded(&Decoder::device_owned_bytes),
            "Return total owned device buffer capacity, excluding allocator, driver and CUDA graph overhead.")
        .def_prop_ro("device_transport_bytes", guarded(&Decoder::device_transport_bytes),
            "Return owned device transport buffer capacity inside the device workspace.")
        .def_prop_ro("device_workspace_bytes", guarded(&Decoder::device_workspace_bytes),
                     "Retained mutable device bytes, including device repair workspace.")
        .def_prop_ro("pinned_workspace_bytes", guarded(&Decoder::pinned_workspace_bytes),
                     "Retained pinned host staging bytes, bounded by the configured chunk.")
        .def("growth_bytes",
             [](Decoder& self, std::size_t shots, bool host, bool streaming) {
                 ldpc_py::CudaCallGuard guard(self.call_state.get());
                 return self.growth_bytes(shots, host, streaming);
             }, "shots"_a, "host"_a = false, "streaming"_a = false,
             R"doc(Return the extra device bytes needed to reserve ``shots`` shots.

Parameters
----------
shots : int
    Shots to price, up to the resolved chunk (or ``pre_cap`` if automatic).
host : bool, default False
    Include device slots for host batch transport.
streaming : bool, default False
    Count two transport slots, as for a streamed host batch.

Returns
-------
int
    Extra bytes beyond the buffers held now (0 if they fit). Allocates nothing.
)doc")
        .def_prop_ro("automatic_chunk_record",
                     [](const Decoder& self) {
                         ldpc_py::CudaCallGuard guard(self.call_state.get());
                         const auto& r = self.automatic_chunk_record();
                         nb::dict out;
                         out["floor"] = r.floor;
                         out["pre_cap"] = r.pre_cap;
                         out["owner_budget"] = r.owner_budget;
                         out["chunk"] = r.chunk;
                         return out;
                     }, R"doc(Return how an omitted chunk size was chosen.

Returns
-------
dict
    ``floor`` is one resident wave (or ``chunk`` if smaller). ``pre_cap`` is
    the full-speed chunk (or the largest chunk whose trajectory frames fit the
    budget, if smaller). ``owner_budget`` is the byte limit from
    ``memory_budget`` (by default the device allowance). ``chunk`` is the
    larger of ``floor`` and the largest chunk up to ``pre_cap`` whose decoder
    buffers fit ``owner_budget``. All values are zero when ``chunk_shots`` was
    set explicitly. Values come from construction or the first call after
    ``trim()``. A later fallback lowers ``chunk_shots`` without changing this
    record.
)doc")
        .def_prop_ro("memory_budget",
                     [](const Decoder& self) { return memory_budget_value(self.execution()); },
                     "The configured ``memory_budget``: 'auto', bytes (int) or a fraction (float).")
        .def("trim",
             [](Decoder& self) {
                 ldpc_py::CudaCallGuard guard(self.call_state.get());
                 ldpc_py::GilRelease release;
                 self.trim();
             }, R"doc(Release all mutable device buffers and pinned host staging.

Repair scratch, transport buffers and cached CUDA graphs are freed too, while
immutable uploads stay. Waits for this decoder's pending device work. With
automatic chunk sizing, the next call resizes the chunk from free memory, and
``chunk_shots`` keeps the previous value until then.

Raises
------
RuntimeError
    If a CUDA window uses this decoder (trim the window instead) or an open
    window stream borrows it.
)doc")
        .def_prop_ro("worker_cap", [](const Decoder &) { return 0; },
                     "CPU worker compatibility property (always 0 on CUDA).")
        .def_prop_ro("terminal_pool_size", [](const Decoder &) { return 0; },
                     "Additional CPU solver slots (always 0 on CUDA).")
        .def_prop_ro("terminal_slot_byte_ceiling", [](const Decoder &) { return 0; },
                     "CPU solver-slot compatibility property (always 0 on CUDA).")
        .def(
            "path_order",
            [](const Decoder &self, int path, int sector) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                try {
                    return int_vector(self.path_order(path, sector));
                } catch (const std::runtime_error &e) {
                    value_error(e.what());
                }
            },
            "path"_a, "sector"_a, R"doc(
Return a complete path's prepared local order in one sector.

Parameters
----------
path : int
    Path index in [0, paths).
sector : {0, 1}
    The sector's label.

Returns
-------
numpy.ndarray, dtype int32
    Owned permutation of the sector's check rows on a horizontal path, or of
    its columns on a vertical path.
)doc")
        .def(
            "pass_plan",
            [](const Decoder &self, int path) {
                ldpc_py::CudaCallGuard guard(self.call_state.get());
                if (path < 0 || path >= self.options().paths)
                    value_error("path index is out of range");
                return pass_plan_dict(self.pass_plan(), path);
            },
            "path"_a = 0,
            R"doc(
Return the immutable visit schedule for one complete path.

Parameters
----------
path : int, optional
    Path index in [0, paths), default 0.

Returns
-------
dict
    Sector visits, iteration budgets, marginal and initial-state flags, source
    generations, feedback counts, candidate checkpoints and stopping eligibility.
)doc");
    ldpc_py::quantization_readback::bind_quantization_readback(
        cls, [](const Decoder& self) { return self.quantization_report(); });
    bind_path_quantization<T>(cls);
}
