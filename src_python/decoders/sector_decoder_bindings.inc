// decoders/sector_decoder_bindings.inc
//
// Bind the shared methods of sector decoders and two-halves decoders
// (bind_sector_entries), and bind the CPU sector decoder classes
// `_SectorDecoderF32` and `_SectorDecoderF64` over one compiled model
// (bind_sector_decoder).
//
// ldpc_sector_bindings.cpp includes this file inside its anonymous namespace.
// It is not a self-contained header.

// Access the owner's model and run `f` under its lock without the GIL. BoundHalves
// (sector_halves_bindings.inc) defines both for two halves.
template <typename T>
const ldpc::SectorModel& model_of(const ldpc::SectorDecoder<T>& self) { return self.model(); }
template <typename T, class F>
decltype(auto) released_call(const ldpc::SectorDecoder<T>& self, F&& f) {
    return ldpc_py::OwnerCall(&self).released(std::forward<F>(f));
}

// Validate arguments with `read`. If validation fails, clear the last call's counters first, as the decoder does at
// the start of every call.
template <class Owner, class Read>
auto checked_call(Owner& self, int num_threads, Read&& read) {
    try {
        if (num_threads < 0) value_error("num_threads must be non-negative");
        return read(static_cast<std::size_t>(model_of(self).detector_count()));
    } catch (...) {
        released_call(self, [&] { self.reset_call_witness(); });
        throw;
    }
}

// Call f(), converting decoder errors to ValueError.
template <class F>
decltype(auto) refusing(F&& f) {
    try {
        return std::forward<F>(f)();
    } catch (const std::runtime_error& e) {
        value_error(e.what());
    }
}

template <class Owner, bool Logical>
ldpc_py::ByteRow decode_sector_row(Owner& self, nb::object syndrome, int num_threads) {
    const auto given = checked_call(self, num_threads, [&](std::size_t detectors) {
        return read_syndromes(syndrome, 1, detectors);
    });
    const ldpc::detail::SyndromeView row(given.data, given.detectors);
    const auto call = [&](auto&& decode) { released_call(self, decode); };
    return ldpc_py::row_of_call(call, [&]() -> const std::vector<std::uint8_t>& {
        return *refusing([&] {
            // The row is binary. Its zero status is unknown.
            return ldpc::detail::FlatBatchAccess::with_prepared_row(self, row, true, [&] {
                if constexpr (Logical) return &self.decode_logical(row, num_threads);
                else return &self.decode(row, num_threads);
            });
        });
    });
}

// Write the rows and route bytes directly into the returned arrays.
template <class Owner>
auto decode_sector_batch(Owner& self, nb::object syndromes, int num_threads, bool logical, bool bit_packed) {
    const auto width = static_cast<std::size_t>(
        logical ? model_of(self).observable_count() : model_of(self).input_parent_count());
    SectorBatch batch;
    checked_call(self, num_threads, [&](std::size_t detectors) { batch.read(syndromes, detectors, width, bit_packed); });
    released_call(self, [&] {
        refusing([&] {
            // For bool blocks and converted rows, the decoder only classifies zero rows.
            ldpc::detail::FlatBatchAccess::with_binary_rows(self, batch.in, batch.bytes.binary, [&] {
                self.batch_decode(batch.in, batch.view(width), batch.routes.get(), num_threads, logical, bit_packed);
            });
        });
    });
    return batch.adopt();
}

template <class Result>
nb::dict shot_result_dict(const Result& r) {
    nb::dict d;
    d["route"] = std::string(route_name(r.route));
    d["valid"] = r.valid;
    d["cost"] = r.cost;
    d["path"] = r.path;
    d["cycle"] = r.cycle;
    return d;
}

template <class Owner>
void bind_sector_entries(nb::class_<Owner>& cls, const char* batch_doc, const char* llrs_doc) {
    cls.def("decode", &decode_sector_row<Owner, false>, "syndrome"_a.none(), "num_threads"_a = 0,
            "Decode one syndrome and return the correction over the input parents.")
        .def("decode_logical", &decode_sector_row<Owner, true>, "syndrome"_a.none(), "num_threads"_a = 0,
             "Decode one syndrome and return the predicted observable flips.")
        .def("batch_decode", &decode_sector_batch<Owner>, "syndromes"_a, "num_threads"_a = 0, "logical"_a = false,
             "bit_packed"_a = false, batch_doc)
        .def("update_llrs", [](Owner& self, const ldpc_py::ChannelArg<double>& channel_llrs) {
            channel_llrs.visit([&](auto llrs) { released_call(self, [&] { self.update_llrs(llrs); }); });
        }, "channel_llrs"_a, llrs_doc)
        .def("_reset_call_witness", [](Owner& self) { released_call(self, [&] { self.reset_call_witness(); }); },
             "Clear the last-call counters before a wrapper validates its arguments.")
        .def_prop_ro("path_capacity", [](const Owner& self) {
            return ldpc_py::path_capacity_readback::path_capacity_dict(
                released_call(self, [&] { return self.path_capacity(); }));
        }, ldpc_py::path_capacity_readback::kPathCapacityDoc);
}

template <typename T>
void bind_sector_decoder(nb::module_& m, const char* name, const char* doc) {
    using Decoder = ldpc::SectorDecoder<T>;
    const auto construct = [](
            Decoder* self, std::shared_ptr<const ldpc::SectorModel> model,
            nb::object passes, int iterations_per_sector, int local_check_interval, bool stop_at_first_valid,
            int min_feedback_visits, int paths, bool stop_at_first_valid_path, nb::object seed,
            const std::string& axis, nb::object direction, const std::string& interface_rule, bool warm,
            double llr_cap, double min_sum_offset, double min_sum_normalization, double min_sum_clamp,
            const std::string& repair, const std::string& failure_aggregate, const std::string& fallback,
            const std::string& backend, int force_lane_width, nb::object layered, nb::object layered_colouring,
            const std::string& message_precision, std::optional<int> message_frac_bits,
            const std::string& prior_policy, bool path_refill, const std::vector<std::vector<int>>& explicit_orders,
            const std::vector<int>& explicit_axes, const std::vector<std::vector<int>>& path_visit_options,
            int bits_per_step, int candidate_tie_shift, bool repair_prior_residual,
            int lsd_refine, const std::vector<std::string>& path_message_precisions,
            const std::vector<int>& path_message_frac_bits, const std::vector<T>& path_min_sum_normalizations,
            const std::string& intervisit_repair, const std::vector<int>& iterations_per_pass, int correction_limit,
            const std::string& proof, double hard_reweight_weight, const std::vector<std::string>& path_prior_policies,
            const std::vector<std::string>& path_interface_rules, const std::string& llr_history,
            const std::optional<std::string>& member_cutoff, const std::vector<std::string>& path_axes,
            nb::kwargs extra) {
        ldpc::SectorOptions<T> o;
        parse_schedule_source(o, passes, seed, layered, layered_colouring, explicit_orders);
        parse_options(o, iterations_per_sector, local_check_interval, stop_at_first_valid, min_feedback_visits, paths,
                      stop_at_first_valid_path, axis, direction_name(direction), interface_rule,
                      warm, llr_cap, min_sum_offset, min_sum_normalization, min_sum_clamp,
                      repair, failure_aggregate, fallback, backend, force_lane_width, "off");
        parse_local_options(o, message_precision, message_frac_bits, prior_policy, path_refill,
                            path_message_precisions, path_message_frac_bits, path_min_sum_normalizations);
        parse_visit_options(o, layered_colouring, explicit_orders, explicit_axes, path_visit_options,
                            iterations_per_pass, correction_limit);
        // The CPU defaults to the complete round.
        o.arrival_cutoff = member_cutoff && ldpc_py::parse_member_cutoff(*member_cutoff);
        parse_proof(o, proof);
        parse_intervisit_options(o, intervisit_repair);
        parse_exchange_options(o, hard_reweight_weight, path_prior_policies, path_interface_rules, llr_history);
        parse_path_axes(o, path_axes);
        parse_sector_repair_options(o, bits_per_step, candidate_tie_shift, repair_prior_residual,
                                    lsd_refine, ldpc::kSectorLsdRefineMax);
        resolve_logical_support(*model, direction, o);
        // The CPU twin of the CUDA owner's repair rules is private to tests.
        if (extra.contains("cuda_twin")) {
            o.cuda_twin = nb::cast<bool>(extra["cuda_twin"]);
            nb::del(extra["cuda_twin"]);
        }
        if (extra.contains("joint_repair")) {
            o.joint_repair = nb::cast<bool>(extra["joint_repair"]);
            nb::del(extra["joint_repair"]);
        }
        parse_window_proof_model(o, extra);
        parse_commit_columns(o, extra);
        refuse_unknown_keywords(extra);
        refusing([&] {
            if (!self) {
                Decoder::validate_preparation(model, o);
                if (ValidatedOptionsCapture<T>::target) *ValidatedOptionsCapture<T>::target = o;
                return;
            }
            new (self) Decoder(std::move(model), o);
        });
    };
    auto cls = nb::class_<Decoder>(m, name, doc);
    def_validate_and_init(cls, +construct, doc,
            "layered"_a = nb::borrow<nb::object>(Py_Ellipsis),
            "layered_colouring"_a = nb::borrow<nb::object>(Py_Ellipsis),
            "message_precision"_a = "float", "message_frac_bits"_a = nb::none(),
            "prior_policy"_a = "feedback", "path_refill"_a = false,
            "explicit_orders"_a = std::vector<std::vector<int>>{}, "explicit_axes"_a = std::vector<int>{},
            "path_visit_options"_a = std::vector<std::vector<int>>{},
            "bits_per_step"_a = 1, "candidate_tie_shift"_a = 0,
            "repair_prior_residual"_a = false, "refinement"_a = 0,
            "path_message_precisions"_a = std::vector<std::string>{},
            "path_message_frac_bits"_a = std::vector<int>{},
            "path_min_sum_normalizations"_a = std::vector<T>{},
            "intervisit_repair"_a = "off", "iterations_per_pass"_a = std::vector<int>{}, "correction_limit"_a = 0,
            "proof"_a = "syndrome", "hard_reweight_weight"_a = 0.75,
            "path_prior_policies"_a = std::vector<std::string>{}, "path_interface_rules"_a = std::vector<std::string>{},
            "llr_history"_a = "final", "member_cutoff"_a = nb::none(),
            "path_axes"_a = std::vector<std::string>{}, "kwargs"_a);
    bind_sector_entries(cls,
        "Decode a (shots, detectors) batch and return (rows, route bytes). With bit_packed, syndromes and\n"
        "rows hold eight values per byte, lowest bit first.",
        "Update the decoder's parent priors from log-likelihood ratios log((1 - p) / p).");
    cls
        .def_prop_ro("last_result",
                     [](const Decoder& self) {
                         return shot_result_dict(ldpc_py::OwnerCall(&self).released([&] { return self.last_result(); }));
                     })
        .def_prop_ro("counters", [](const Decoder& self) {
            return counters_dict<T>(ldpc_py::OwnerCall(&self).released([&] { return self.counters(); }),
                                    self.options().lsd.lsd_refine > 0);
        })
        .def_prop_ro("repair_form", [](const Decoder& self) { return self.repair_form(); },
                     "Return the repair mode: 'none', 'every_path' or 'rows: ...' "
                     "(explain()['repair']).")
        .def_prop_ro("joint_repair", [](const Decoder& self) { return self.joint_repair(); },
                     "Whether a shot whose paths disagree is repaired in both sectors together.")
        .def_prop_ro("options", [](const Decoder& self) { return options_dict<T>(self.options()); },
                     "Return the resolved options. Construction of a marked owner certifies its pass plan against "
                     "window_proof_model and consumes that model, so rebuilding requires passing it again.")
        .def("execution_descriptor", [](const Decoder& self, std::size_t shots, const std::string& entry) {
            if (entry != "batch" && entry != "single") value_error("CPU entry_point must be batch or single");
            if (entry == "single" && shots != 1) value_error("single entry_point requires shots=1");
            auto out = execution_descriptor(self.model(), self.options(),
                std::string(self.kernel_name()), shots, 0, -1, 0,
                ldpc::sector_detail::sector_uses_ordered_prefix(
                    self.options().paths, self.options().stop_at_first_valid_path));
            // Querying the prepared route reads the owner's budget (sampling it on first use), so acquire the owner's
            // call lock as every call does.
            struct Prepared { bool single; int width; std::string kernel; ldpc::PathCapacity paths; };
            const Prepared prepared = ldpc_py::OwnerCall(&self).released([&] {
                const bool single = entry == "single" || self.batch_uses_single_route(shots);
                return Prepared{single, entry == "single" ? 1 : self.prepared_batch_lane_width(shots),
                                entry == "single" ? self.single_kernel_name() : self.prepared_batch_kernel_name(shots),
                                self.path_capacity()};
            });
            const bool single = prepared.single;
            const int width = prepared.width;
            out["entry_point"] = entry;
            out["path_capacity"] = ldpc_py::path_capacity_readback::path_capacity_dict(prepared.paths);
            out["effective_executor"] = prepared.kernel;
            out["batch_route"] = shots == 0 ? "empty" : single
                ? "single_shot_path_route" : "tiled_batch_route";
            out["lane_width"] = width;
            out["wave_layout"] = shots == 0 ? "empty" : width == 1 ? "serial_axis_updates" : "shot_lane_axis_updates";
            out["effective_executor_reason"] = shots != 0 && single
                ? "a lane is a shot, so one shot runs the width-1 table and no vector lane idles (float32 local "
                  "state: the widest admitted flagged object's width-1 FMA table, else the scalar body; integer "
                  "local state: the width-1 integer table of the same object, else the scalar body; float64: the "
                  "scalar body); zero-prior bypass and worker work remain data-dependent"
                : "prepared batch shape uses the same native gate as dispatch; zero-prior bypass and worker work remain data-dependent";
            return out;
        }, "shots"_a, "entry_point"_a = "batch",
           "Describe a prepared native entry and its shape. Counters record runtime work. path_axes (keyword) "
            "lists one axis per path, and path_sector_axes (explicit_axes) lists one axis per (path, sector) "
            "pair in path-major order.")
        .def_prop_ro("lane_width", &Decoder::lane_width)
        .def_prop_ro("kernel_name", [](const Decoder& self) { return std::string(self.kernel_name()); })
        .def_prop_ro("workspace_bytes", ldpc_py::locked_copy<Decoder>(&Decoder::workspace_bytes),
                     "First worker's selected BP array bytes, without terminal solvers or extra workers.")
        .def_prop_ro("worker_cap", &Decoder::worker_cap, "Fixed maximum worker count. Live budgets may narrow it.")
        .def_prop_ro("terminal_pool_size", ldpc_py::locked_copy<Decoder>(&Decoder::terminal_pool_size),
                     "Additional retained terminal solver slots shared by scalar and SIMD calls.")
        .def_prop_ro("terminal_slot_byte_ceiling", &Decoder::terminal_slot_byte_ceiling,
                     "Total retained-byte ceiling for admitting extra terminal-pool slots.")
        .def_prop_ro("_terminal_retained_bytes", ldpc_py::locked_copy<Decoder>(&Decoder::terminal_retained_bytes),
                     "Heap bytes per terminal slot, starting with the configured owner (for verification).")
        .def_prop_ro("model", ldpc_py::locked_copy<Decoder>(&Decoder::model))
        .def("path_order", [](const Decoder& self, int path, int sector) {
            return refusing([&] { return int_vector(self.path_order(path, sector)); });
        }, "path"_a, "sector"_a)
        .def("pass_plan", [](const Decoder& self, int path) {
            if (path < 0 || path >= self.options().paths) value_error("path index is out of range");
            return pass_plan_dict(self.pass_plan(), path);
        }, "path"_a = 0, "Return the compiled sector visits and iteration budgets for one complete path.");
    ldpc_py::quantization_readback::bind_quantization_readback<true>(
        cls, [](const Decoder& self) { return self.quantization_report(); });
    bind_path_quantization<T>(cls);
    cls.def_static("_quantization_report", [](nb::object model, nb::kwargs kwargs) -> nb::object {
        ldpc::SectorOptions<T> captured;
        struct Release {
            ~Release() { ValidatedOptionsCapture<T>::target = nullptr; }
        } release;
        ValidatedOptionsCapture<T>::target = &captured;
        nb::type<Decoder>().attr("_validate")(model, **kwargs);
        ValidatedOptionsCapture<T>::target = nullptr;
        const auto reported = ldpc::sector_detail::sector_report_options(captured);
        if (reported.message_precision == ldpc::SerialEnsembleMessagePrecision::Float) return nb::none();
        const auto native = nb::cast<std::shared_ptr<const ldpc::SectorModel>>(model);
        return refusing([&] {
            return ldpc_py::quantization_readback::report_dict(
                ldpc::sector_detail::make_sector_quantization_report<T>(*native, reported));
        });
    }, nb::sig("def _quantization_report(model: _SectorModel, **kwargs: object) -> dict | None"),
       "model"_a, "kwargs"_a, sector_quantization_report_doc);
}
