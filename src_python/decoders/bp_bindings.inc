// decoders/bp_bindings.inc
//
// Bind the `backend=` cap, the read-back properties shared by classes with a
// route (route, backend request, float precision, serial layers, flat-batch
// witnesses, horizontal wave), and BpDecoder (bind_decoder).
//
// decoder_bindings.inc includes this file inside namespace ldpc_py. It is not
// a self-contained header.

// Map each class to its terminal repair: 0 none, 1 LSD-0, 2 OSD-0.
template <class> struct RouteRepairKind : std::integral_constant<int, 0> {};
template <class T> struct RouteRepairKind<ldpc::BpLsdDecoder<T>> : std::integral_constant<int, 1> {};
template <class T> struct RouteRepairKind<ldpc::BpOsdDecoder<T>> : std::integral_constant<int, 2> {};
template <class T> struct RouteRepairKind<ldpc::EnsembleLsdDecoder<T>> : std::integral_constant<int, 1> {};
template <class T> struct RouteRepairKind<ldpc::EnsembleOsdDecoder<T>> : std::integral_constant<int, 2> {};
template <class T> struct RouteRepairKind<ldpc::BpSimdLsdDecoder<T>> : std::integral_constant<int, 1> {};
template <class T> struct RouteRepairKind<ldpc::BpSimdOsdDecoder<T>> : std::integral_constant<int, 2> {};
template <class T> struct RouteRepairKind<ldpc::LsdDecoder<T>> : std::integral_constant<int, 1> {};
template <class T> struct RouteRepairKind<ldpc::OsdDecoder<T>> : std::integral_constant<int, 2> {};

template <class> struct RouteLaneOf { using type = float; };
template <template <class> class Owner, class T> struct RouteLaneOf<Owner<T>> { using type = T; };


template <typename DecoderT>
static void bind_route_readback(nb::class_<DecoderT>& cls) {
    namespace rr = ldpc_py::route_readback;
    using Lane = typename RouteLaneOf<DecoderT>::type;
    constexpr int kRepair = RouteRepairKind<DecoderT>::value;
    const char* const repair_name = kRepair == 1 ? "+lsd0" : kRepair == 2 ? "+osd0" : "";
    if constexpr (requires(DecoderT& d) {
                      d.prepared_within_shot_route(std::size_t{1}, true);
                      d.execution_policy();
                  }) {
        cls.def("explain", [repair_name](DecoderT& self, std::size_t shots,
                                         const std::string& entry, int num_threads) {
            rr::check_entry(shots, entry);
            // Take the call lock because calls and setters modify this state.
            return OwnerCall(&self).held([&]() -> nb::dict {
            nb::dict routes;
            bool prepared = false;
            const bool batch = entry == "batch";
            const auto prepared_route = self.prepared_within_shot_route(shots, batch, num_threads);
            const rr::Route stage = rr::ensemble_stage(
                prepared_route, shots,
                batch ? rr::EnsembleEntry::Batch : rr::EnsembleEntry::Single, routes, prepared);
            std::string configured =
                "serial_ensemble" + std::string(repair_name) + "[" +
                rr::enum_name(self.execution_policy()) + ", simd_mode=" +
                rr::enum_name(self.simd_mode()) + ", message_precision=" +
                rr::enum_name(self.message_precision()) + "]";
            // When a one-member integer ensemble delegates to the direct
            // integer lane, record that target and include its within-shot
            // route.
            if constexpr (requires(const DecoderT& d) { d.integer_lane_delegate(); }) {
                if (self.integer_lane_delegate()) {
                    configured += " -> direct_bp" + std::string(repair_name);
                    nb::dict lane_routes;
                    self.visit_integer_lane([&](const auto& lane) {
                        rr::direct_bp(lane, shots, !batch, lane_routes, num_threads);
                    });
                    routes["intra_frame"] = lane_routes["intra_frame"];
                }
            }
            const std::string schedule = rr::member_schedules(self.members());
            nb::dict out;
            if constexpr (kRepair != 0) {
                const rr::Route repair = rr::repair_stage();
                out = rr::readback(shots, entry, configured, schedule, stage, prepared, routes, &repair);
            } else {
                out = rr::readback(shots, entry, configured, schedule, stage, prepared, routes);
            }
            // Include path capacity for one shot's members and the cores they
            // may run on.
            if constexpr (requires(const DecoderT& d) { d.path_capacity(); })
                out["path_capacity"] = ldpc_py::path_capacity_readback::path_capacity_dict(self.path_capacity());
            return out;
            });
        }, "shots"_a = 0, "entry_point"_a = "batch", "num_threads"_a = 0,
        ldpc_py::route_readback::kExplainDoc);
    } else if constexpr (requires(const DecoderT& d) { d.prepared_native_batch(); }) {
        cls.def("explain", [repair_name](const DecoderT& self, std::size_t shots,
                                         const std::string& entry, int num_threads) {
            rr::check_entry(shots, entry);
            // Take the call lock because calls and setters modify this state.
            return OwnerCall(&self).held([&]() -> nb::dict {
            nb::dict routes;
            const rr::Route stage = rr::maintained_bp<Lane>(
                self, shots, entry == "single", routes, num_threads);
            const std::string configured = "maintained_bp" + std::string(repair_name);
            const std::string schedule = rr::enum_name(self.get_schedule());
            if constexpr (kRepair != 0) {
                const rr::Route repair = rr::repair_stage();
                return rr::readback(shots, entry, configured, schedule, stage, true, routes,
                                    &repair);
            } else {
                return rr::readback(shots, entry, configured, schedule, stage, true, routes);
            }
            });
        }, "shots"_a = 0, "entry_point"_a = "batch", "num_threads"_a = 0,
        ldpc_py::route_readback::kExplainDoc);
    } else if constexpr (requires(const DecoderT& d) { d.bp().prepared_kernel_plan(); } ||
                         requires(const DecoderT& d) { d.prepared_kernel_plan(); }) {
        cls.def("explain", [repair_name](const DecoderT& self, std::size_t shots,
                                         const std::string& entry, int num_threads) {
            rr::check_entry(shots, entry);
            // Take the call lock because calls and setters modify this state.
            return OwnerCall(&self).held([&]() -> nb::dict {
            nb::dict routes;
            const rr::Route stage = rr::direct_bp(self, shots, entry == "single", routes, num_threads);
            const std::string schedule = rr::enum_name(rr::direct_stage(self).schedule());
            const std::string configured = "direct_bp" + std::string(repair_name);
            if constexpr (kRepair != 0) {
                const rr::Route repair = rr::repair_stage();
                return rr::readback(shots, entry, configured, schedule, stage, true, routes,
                                    &repair);
            } else {
                return rr::readback(shots, entry, configured, schedule, stage, true, routes);
            }
            });
        }, "shots"_a = 0, "entry_point"_a = "batch", "num_threads"_a = 0,
        ldpc_py::route_readback::kExplainDoc);
    } else if constexpr (kRepair != 0) {
        // Standalone GF(2) solvers run only the repair stage.
        cls.def("explain", [](const DecoderT& self, std::size_t shots,
                              const std::string& entry, int num_threads) {
            rr::check_entry(shots, entry);
            // Take the call lock because calls and setters modify this state.
            return OwnerCall(&self).held([&]() -> nb::dict {
            (void)num_threads;
            nb::dict routes;
            const rr::Route repair = rr::repair_stage();
            return rr::readback(shots, entry, kRepair == 1 ? "lsd0" : "osd0", "", repair,
                                true, routes, &repair);
            });
        }, "shots"_a = 0, "entry_point"_a = "batch", "num_threads"_a = 0,
        ldpc_py::route_readback::kExplainDoc);
    }
}

// Bind route read-backs and the `backend=` cap. Python validates the backend
// name and sets the cap before returning the new decoder, so later route
// queries use the capped plan. Classes with a configurable cap get both
// bindings. Standalone solvers choose no instruction set and get neither.
template <typename DecoderT>
static void bind_backend_request(nb::class_<DecoderT>& cls) {
    bind_route_readback(cls);
    if constexpr (requires(const DecoderT& decoder) { decoder.members(); }) {
        cls.def_prop_ro("_failure_aggregation_policy", [](const DecoderT& self) {
            return self.failure_aggregation_policy();
        }, "Name the policy used when all members fail under the configured "
           "failure_aggregate: first_two_normalised, combined_secs or "
           "best_of_four. Without a repair stage or with at most two members, "
           "'both' uses first_two_normalised.");
    }
    if constexpr (requires(DecoderT& decoder) {
                      decoder.set_backend_request("auto");
                  }) {
        cls.def(
            "_set_backend_request",
            [](DecoderT& self, const std::string& request) {
                OwnerCall(&self).released([&] { self.set_backend_request(request.c_str()); });
            },
            nb::arg("request"),
            "Private: apply a validated ``backend=`` cap at configuration.");
        cls.def_prop_ro(
            "_backend_request",
            [](const DecoderT& self) {
                return OwnerCall(&self).released(
                    [&] { return std::string(self.backend_request_name()); });
            },
            "Private: the ISA cap this decoder is configured with.");
    }
}

// Floating-point decoders report their precision as 'f32' or 'f64' and
// fixed-point widths as None.
template <typename T, typename Class>
static void bind_float_precision_readbacks(Class& cls) {
    quantization_readback::bind_precision_readbacks(
        cls, std::is_same_v<T, float> ? "f32" : "f64",
        [](const typename Class::Type&) -> const ldpc::quantization::QuantizationReport* {
            return nullptr;
        });
}

// Bind the serial-order and layering properties exposed by BpDecoder and by
// the BP stage of the BP+LSD/OSD pipelines.
template <typename DecoderT>
static void bind_serial_layer_readbacks(nb::class_<DecoderT>& cls) {
    cls.def_prop_ro(
            "serial_schedule_order",
            [](const DecoderT& d) -> std::optional<std::vector<int>> {
                return OwnerCall(&d).released([&]() -> std::optional<std::vector<int>> {
                    switch (d.get_schedule()) {
                        case ldpc::BpSchedule::SerialVerticalBitwise: return d.bit_order();
                        case ldpc::BpSchedule::SerialHorizontalCheckwise: return d.check_order();
                        default: return std::nullopt;
                    }
                });
            },
            "Index order visited in each serial iteration: bits under "
            "SerialVerticalBitwise, checks under SerialHorizontalCheckwise, "
            "or None under a flooding schedule. Read-only.")
        .def_prop_ro(
            "layered",
            [](const DecoderT& decoder) { return decoder.layered(); },
            "Whether serial iterations step through a layer partition of the "
            "schedule axis. Read-only and fixed at construction along with "
            "the iteration order.")
        .def_prop_ro(
            "layer_count",
            [](const DecoderT& decoder) { return decoder.layer_count(); },
            "Number of layers in the partition this decoder visits, or 0 when "
            "it is not layered.")
        .def_prop_ro(
            "_serial_check_row_pair_steps",
            [](const DecoderT& decoder) {
                return decoder.serial_check_row_pair_steps();
            },
            "Number of serial-horizontal steps per iteration that fuse two "
            "commuting check rows, or 0 when the R = 2 pair plan is not used. "
            "This depends on the iteration order, because rows within a layer "
            "are adjacent and commute on the horizontal axis. Fusing rows "
            "writes the same bytes in the same order and does not change the "
            "output.");
}

// Bind private witnesses of the last flat batch call.
template <typename DecoderT>
static void bind_flat_batch_witnesses(nb::class_<DecoderT>& cls) {
    cls.def_prop_ro(
            "_last_flat_batch_used_native",
            [](const DecoderT& self) {
                return OwnerCall(&self).released([&] {
                    return ldpc::detail::FlatBatchAccess::last_flat_batch_used_native(self);
                });
            })
        .def_prop_ro(
            "_last_flat_batch_native_vector_bytes",
            [](const DecoderT& self) {
                return OwnerCall(&self).released([&] {
                    return ldpc::detail::FlatBatchAccess::last_flat_batch_native_vector_bytes(self);
                });
            })
        .def_prop_ro(
            "_last_flat_batch_exceptional_reruns",
            [](const DecoderT& self) {
                return OwnerCall(&self).released([&] {
                    return ldpc::detail::FlatBatchAccess::last_flat_batch_exceptional_reruns(self);
                });
            });
}

// Bind intra-shot horizontal node-lane properties. `subject` names the stage.
template <typename DecoderT>
static void bind_horizontal_wave_readbacks(nb::class_<DecoderT>& cls, const char* subject) {
    const std::string active = std::string("Whether ") + subject +
        " will use the intra-shot horizontal node-lane kernel, running "
        "`width` check rows of one commuting layer per register. Rows in a "
        "layer share no bit column and commute exactly, so decoded bytes "
        "do not change. Only latency and the reported route change.";
    cls.def_prop_ro("_serial_horizontal_wave_active",
                    locked_copy<DecoderT>(&DecoderT::serial_horizontal_wave_active), active.c_str())
        .def_prop_ro(
            "_serial_horizontal_wave_width",
            locked_copy<DecoderT>(&DecoderT::serial_horizontal_wave_width),
            "Lane count of the horizontal node-lane kernel, or 0 when it is "
            "not used. On x86 this build supports only width 16, run in one "
            "AVX-512 register or as two 256-bit halves when only AVX2 may "
            "run. The route table compares the median layer size with the "
            "kernel's lane count, so on x86 this is 16 or 0.")
        .def_prop_ro(
            "_serial_horizontal_wave_decline_reason",
            [](const DecoderT& decoder) {
                return OwnerCall(&decoder).released([&] {
                    return decoder.serial_horizontal_wave_decision().decline_reason;
                });
            },
            "Stable reason the horizontal node-lane kernel was not used, or "
            "empty when it is active.");
}

// Bind batch-worker pool properties for classes that use BP's worker pool.
template <typename DecoderT>
static void bind_batch_workers(nb::class_<DecoderT>& cls) {
    cls.def_prop_ro("_batch_worker_pool_cap", &DecoderT::batch_worker_pool_cap)
        .def_prop_ro("_batch_worker_pool_size", locked_copy<DecoderT>(&DecoderT::batch_worker_pool_size))
        .def_prop_ro("_batch_worker_active_workers", locked_copy<DecoderT>(&DecoderT::batch_worker_active_workers))
        .def_prop_ro("_batch_worker_pool_growth_count",
                     locked_copy<DecoderT>(&DecoderT::batch_worker_pool_growth_count));
}

// Bind llr_history as the name of the BP row passed to repair on failure.
template <typename DecoderT>
static void bind_llr_history(nb::class_<DecoderT>& cls, const char* doc) {
    cls.def_prop_ro("llr_history", [](const DecoderT& self) {
        return std::string(self.llr_history() == ldpc::LlrHistoryMode::RoundMinimum ? "round_minimum" : "final");
    }, doc);
}

// Decode a batch and, when `details` is True, include per-shot iterations and
// convergence.
template <typename DecoderT>
static nb::object bp_batch(DecoderT& self, const nb::object& syndromes, int num_threads, bool logical, bool details,
                           bool bit_packed) {
    std::vector<int> iterations;
    std::vector<uint8_t> converged;
    auto rows = decode_converted(self, syndromes, logical, bit_packed,
        [&](const BatchSyndromeInput& input, ldpc::detail::MutableRowsView out) {
            ldpc::detail::FlatBatchAccess::decode(self, input.view, out, &iterations, num_threads, logical,
                                                  details ? &converged : nullptr);
        });
    ldpc_py::BatchDetails record;
    if (details) {
        record.iterations = nb::cast(ints_to_ndarray(iterations));
        record.converged = nb::cast(bytes_to_ndarray(converged));
    }
    return ldpc_py::batch_result(std::move(rows), details, std::move(record));
}

template <typename T>
static void bind_decoder(nb::module_& m, const char* name) {
    using DecoderT = ldpc::BpDecoder<T>;
    std::string decoder_doc_text = decoder_doc<T>();
    auto cls = nb::class_<DecoderT>(m, name, decoder_doc_text.c_str())
        .def("__init__",
             [](DecoderT* self,
                nb::object pcm,
                nb::object channel_probs,
                nb::object channel_llrs,
                int max_iterations,
                bool check_syndrome,
                int syndrome_check_interval,
                T min_sum_offset,
                T min_sum_normalization,
                T min_sum_clamp,
                T product_sum_offset,
                T product_sum_normalization,
                T product_sum_clamp,
                ldpc::BpSchedule schedule,
                ldpc::BpCheckUpdate check_update,
                nb::object logical_observables,
                nb::object bit_order,
                nb::object check_order,
                bool layered,
                nb::object layers) {
                 const ldpc::PCM matrix = pcm_from_arraylike(pcm);
                 init_decoder<T>(self,
                                 matrix,
                                 channel_probs,
                                 channel_llrs,
                                 max_iterations,
                                 check_syndrome,
                                 syndrome_check_interval,
                                 min_sum_offset,
                                 min_sum_normalization,
                                 min_sum_clamp,
                                 product_sum_offset,
                                 product_sum_normalization,
                                 product_sum_clamp,
                                 schedule,
                                 check_update,
                                 bit_order,
                                 check_order,
                                 layered,
                                 layers);
                 ConstructedInstanceGuard<DecoderT> construction_guard(self);
                 install_logical_observables(self, logical_observables);
                 construction_guard.release();
             },
             nb::kw_only(),
             "pcm"_a,
             "channel_probs"_a = nb::none(),
             "channel_llrs"_a = nb::none(),
             "max_iterations"_a,
             "check_syndrome"_a = true,
             "syndrome_check_interval"_a = 1,
             "min_sum_offset"_a = static_cast<T>(0),
             "min_sum_normalization"_a = static_cast<T>(1),
             "min_sum_clamp"_a = static_cast<T>(0),
             "product_sum_offset"_a = static_cast<T>(0),
             "product_sum_normalization"_a = static_cast<T>(1),
             "product_sum_clamp"_a = static_cast<T>(0),
             "schedule"_a = ldpc::kDefaultBpSchedule,
             "check_update"_a = ldpc::BpCheckUpdate::MinSum,
             "logical_observables"_a = nb::none(),
             "bit_order"_a = nb::none(),
             "check_order"_a = nb::none(),
             "layered"_a = false,
             "layers"_a = nb::none(),
             decoder_doc_text.c_str());
    bind_decode_pair(cls, kDecodeDoc, kDecodeCorrectionDoc);
    bind_batch_pair(cls, &bp_batch<DecoderT>, kBatchDecodeDoc, kBatchDecodeCorrectionDoc);
    cls
        .def("update_channel_probs", [](DecoderT& self, const ChannelArg<T>& probs) {
                 locked<DecoderT>(&DecoderT::update_channels)(self, probs.vector());
             },
             "channel_probs"_a, "Update channel probabilities.")
        .def("update_llrs", &update_llrs<DecoderT, T>, "channel_llrs"_a, kDocUpdateLlrs)
        .def_prop_ro("max_iterations", &DecoderT::get_max_iterations)
        .def_prop_ro("_check_syndrome", &DecoderT::get_check_syndrome)
        .def_prop_ro("_syndrome_check_interval", &DecoderT::get_syndrome_check_interval)
        .def_prop_ro("min_sum_offset", &DecoderT::get_min_sum_offset, kDocPropMinSumOffset)
        .def_prop_ro("min_sum_normalization", &DecoderT::get_min_sum_normalization)
        .def_prop_ro("min_sum_clamp", &DecoderT::get_min_sum_clamp, kDocPropMinSumClamp)
        .def_prop_ro("_product_sum_offset", &DecoderT::get_product_sum_offset)
        .def_prop_ro("_product_sum_normalization", &DecoderT::get_product_sum_normalization)
        .def_prop_ro("_product_sum_clamp", &DecoderT::get_product_sum_clamp)
        .def_prop_ro("schedule", &DecoderT::get_schedule)
        .def_prop_ro("check_update", &DecoderT::get_check_update)
        .def_prop_ro("bit_count", &DecoderT::get_bit_count)
        .def_prop_ro("check_count", &DecoderT::get_check_count)
        .def_prop_ro("edge_count", &DecoderT::get_edge_count);
    bind_flat_batch_witnesses(cls);
    cls.def_prop_ro("channel_llrs", [](const DecoderT& d) {
            return floats_to_ndarray(OwnerCall(&d).released([&] { return d.get_channel_llrs(); }));
        }, nb::rv_policy::move)
        .def_prop_ro("log_prob_ratios", [](const DecoderT& d) {
            return floats_to_ndarray(OwnerCall(&d).released([&] { return d.decoding_llrs; }));
        }, nb::rv_policy::move)
        .def_prop_ro("has_logical_observables", &DecoderT::has_logical_observables)
        .def_prop_ro("logical_count", &DecoderT::logical_observable_count);
    bind_serial_layer_readbacks(cls);
    cls.def_prop_ro("iter", locked_copy<DecoderT>(&DecoderT::last_iters))
        .def_prop_ro("counters", &decoder_counters<DecoderT>, "Work of the last call, as a dict of counts.")
        .def_prop_ro("converged", locked_copy<DecoderT>(&DecoderT::last_converged))
        .def_prop_ro(
            "_serial_horizontal_edge_simd_active",
            locked_copy<DecoderT>(&DecoderT::serial_horizontal_edge_simd_active),
            "Whether the current schedule, check update and checkpoint "
            "settings will use the intra-shot SIMD edge-row kernel (float32: "
            "8 edges per AVX2 register on x86-64 and 4 on AArch64 NEON, "
            "float64: 4 on AVX2 and 2 on NEON).")
        .def_prop_ro(
            "_serial_horizontal_edge_simd_width",
            locked_copy<DecoderT>(&DecoderT::serial_horizontal_edge_simd_width),
            "Lane count of the SIMD edge-row kernel when active (float32: 8 "
            "on AVX2 and 4 on NEON, float64: 4 on AVX2 and 2 on NEON), or 0 "
            "otherwise. Indicates which instruction set runs.");
    bind_horizontal_wave_readbacks(cls, "this decoder's current configuration");
    bind_batch_workers(cls);
    bind_backend_request(cls);
    bind_float_precision_readbacks<T>(cls);
}
