// ldpc_bindings.cpp
//
// Define the ldpc._core extension module, its enums, classes and free
// functions. The decoders themselves are C++ headers under src_cpp/ldpc/.
//
// This file initialises the module and includes each helper fragment once:
//
// - decoders/decoder_bindings.inc: argument conversion, array-like matrix
//   lifetimes, logical observables, batch wrappers, and BP, order-0 and
//   BP+repair classes. Shared with ldpc_order_bindings.cpp.
// - call/: syndrome_rows.inc, array_types.inc, syndrome_batch.inc and
//   decode_converted.inc convert syndromes.
// - decoders/: ensemble_bindings.inc, ensemble_repair_bindings.inc and
//   bp_simd_bindings.inc bind ensemble, ensemble-repair and SIMD BP decoders.
// - module/: decoder_specs.inc and plan_owner_specs.inc are the registration
//   tables, where new decoder classes are registered. module_enums.inc and
//   module_ensemble_values.inc are the enum and ensemble blocks of module
//   initialisation.
// - readback/quantization_facts.inc: quantisation reports without a decoder.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "call/array_output.hpp"
#include "readback/batch_details.hpp"
#include "call/call_state.hpp"
#include "call/channel_input.hpp"
#include "decoders/member_cutoff.hpp"
#include "call/packed_view.hpp"
#include "readback/path_capacity_readback.hpp"
#include "readback/quantization_readback.hpp"
#include "readback/route_readback.hpp"
#include "call/syndrome_input.hpp"
#include "readback/team_narrowing_readback.hpp"

#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/bp/bp_plan.hpp"
#include "ldpc/decoders/bp/cpu/simd/horizontal_edge.hpp"
#include "ldpc/decoders/bp/cpu/simd/vertical_wave_i16.hpp"
#include "ldpc/decoders/core/detail/packed_byte_codec.hpp"
#include "ldpc/decoders/core/gpu/capabilities.hpp"
#include "ldpc/decoders/ensemble/serial_ensemble_capabilities.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_edge_i16.hpp"
#include "ldpc/decoders/sector/shared/sector_options.hpp"
#include "ldpc/decoders/sector/simd/sector_simd.hpp"
#include "ldpc/runtime/backend_registry.hpp"
#include "ldpc/runtime/cpu_topology.hpp"
#include "ldpc/runtime/memory_budget.hpp"

// The direct SIMD decoders are not in the umbrella header.
#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"
#include "ldpc/decoders/pipelines/detail/direct_simd_batch_access.hpp"

#ifdef LDPC_HAS_CUDA
#include "ldpc/decoders/ensemble/layered_member_generation.hpp"
#include "ldpc/decoders/pipelines/gpu/pipeline_decoder.hpp"
#endif

#if defined(_WIN32)
static_assert(SIZEOF_VOID_P == sizeof(void*), "Python's headers need MS_WIN64 defined (CMakeLists.txt)");
#endif

namespace nb = nanobind;
using namespace nb::literals;

#include "call/syndrome_rows.inc"

namespace ldpc_py {

// Read the converged-member mask under the call lock as one Python int for
// both CPU mask widths. Return the low word directly when the high word is 0.
template <typename DecoderT>
static nb::int_ ensemble_converged_member_mask(const DecoderT& decoder) {
    const auto words = OwnerCall(&decoder).released(
        [&] { return decoder.last_converged_member_mask_words(); });
    if (words[1] == 0U) {
        return nb::int_(words[0]);
    }
    nb::object result = (nb::int_(words[1]) << nb::int_(64)) | nb::int_(words[0]);
    return nb::borrow<nb::int_>(result);
}

#include "decoders/decoder_bindings.inc"

#include "decoders/ensemble_bindings.inc"

#include "decoders/ensemble_repair_bindings.inc"

#include "decoders/bp_simd_bindings.inc"

#include "module/decoder_specs.inc"

#include "module/plan_owner_specs.inc"

#include "readback/quantization_facts.inc"

static nb::list plan_owner_specs_metadata() {
    nb::list rows;
    for (const PlanOwnerSpec& spec : kPlanOwnerSpecs) {
        nb::dict keywords;
        for (const PlanKeyword& keyword : spec.keywords) {
            nb::dict entry;
            entry["scope"] = keyword.scope;
            entry["field"] = keyword.field;
            nb::list devices;
            if (keyword.devices & kPlanCpu) devices.append("cpu");
            if (keyword.devices & kPlanCuda) devices.append("cuda");
            entry["devices"] = nb::tuple(devices);
            entry["precisions"] = plan_comma_list(keyword.precisions);
            keywords[keyword.name] = entry;
        }
        nb::dict row;
        row["family"] = spec.family;
        row["owner"] = spec.owner;
        row["backends"] = plan_comma_list(spec.backends);
        row["keywords"] = keywords;
        rows.append(row);
    }
    return rows;
}

// Register each row under its bound name only, with no alias attribute. Each
// per-precision class has one underscore-prefixed name in the extension, and
// the Python package accesses it only through this table.
static void bind_decoder_specs(nb::module_& m) {
    for (const DecoderSpec& spec : kDecoderSpecs) {
        spec.bind(m, spec.bound_name);
#ifdef LDPC_HAS_CUDA
        const auto name = std::string(spec.bound_name) + "_cuda";
        if (std::string(spec.dtype) == "f32") bind_cuda_kind<float>(m, name.c_str(), spec.kind);
        else if (std::string(spec.dtype) == "f64") bind_cuda_kind<double>(m, name.c_str(), spec.kind);
#endif
    }
}

}  // namespace ldpc_py

static const char* kSerialEnsembleMemberDoc = R"doc(
One serial schedule axis and its exact iteration permutation.

Parameters
----------
axis : SerialEnsembleAxis
    Horizontal-check or vertical-bit update axis.
order : sequence of int
    Exact permutation of ``range(check_count)`` for horizontal members or
    ``range(bit_count)`` for vertical members.

Attributes
----------
axis : SerialEnsembleAxis
    Immutable schedule axis.
order : list of int
    Immutable exact iteration permutation.
)doc";

static const char* kSerialScheduleFingerprintDoc = R"doc(
Stable report-only 128-bit compiled schedule fingerprint.

Parameters
----------
None
    Default construction produces the all-zero sentinel. Decoder fingerprints
    hash the member axis, dimension, positions and values.

Attributes
----------
low, high : int
    Low and high unsigned 64-bit words.

Notes
-----
Use fingerprints for provenance and reporting. Check schedule duplication on
exact member descriptors instead of hashes.
)doc";

static const char* kSerialEnsembleCountersDoc = R"doc(
Read-only native work counters for the most recent call.

Default construction gives a zero snapshot.

Attributes
----------
adopted_shots : int
    Nonzero-syndrome shots executed by the selected SIMD backend.
dense_tiles : int
    Compacted SIMD tiles, including a final partial tile.
tile_iterations : int
    Executed vector rounds. The count depends on thread and chunk sizes.
active_lane_iterations : int
    Sum of executed BP rounds over shots and members. See Notes for the
    effect of concurrent execution.
refill_events : int
    Lane re-seed events: (shot, member) pairs that entered a lane at a
    complete-round boundary, mid-pass.
zero_syndrome_fastpath_shots : int
    Shots returned through the zero-syndrome path.
zero_classification_shot_scans : int
    Syndrome scans used to detect zero rows. Ensemble batch routes
    classify each shot once and share the result with the executor and
    finaliser. A one-member direct bypass reports zero ensemble work.
    Requires ``collect_statistics``.
scalar_fallback_shots : int
    Shots executed by scalar multi-member decoding.
bp_success_shots : int
    Shots with at least one proven BP candidate.
all_members_failed_shots : int
    Shots with no BP candidate.
physical_output_rows_materialised : int
    Statistics-only count of full-width correction rows written by a native
    multi-member ensemble call. Logical-only calls report zero. Composed
    physical pipelines count only BP-success rows because repair overwrites
    failed rows. A one-member ensemble does not count them.
total_member_rounds : int
    Total BP rounds executed across finalised shots and members. Requires
    ``collect_statistics``.
post_cutoff_member_rounds : int
    Member rounds executed beyond each shot's canonical cutoff.
    Requires ``collect_statistics``.
serial_step_early_stops : int
    Members that stop before the final dependency wave of a round under
    ``convergence_check=EveryLayer``. Requires ``collect_statistics``.
quantised_prior_saturations : int
    Channel priors clipped to the magnitude limit of an integer message
    format at construction. Requires ``collect_statistics``.
saturated_history_codes : int
    Round-minimum codes at the int8 magnitude limit in the rows supplied
    to repair by the first two members. Requires ``collect_statistics``.
saturated_member_posteriors : int
    Integer posteriors at the format's magnitude limit across shots,
    members and bits. Requires ``collect_statistics``.
prior_rank_groups, prior_rank_collisions, prior_rank_groups_adjusted, prior_rank_bits_adjusted : int
    Groups of identical columns with distinct float priors, adjacent priors
    quantised to the same value, and groups and bits adjusted to preserve
    their order. Requires an integer store and ``collect_statistics``.
selected_backend : SerialEnsembleBackend
    Widest backend used during the call, including SIMD within a shot.
selected_vector_width : int
    Number of lanes on that backend. Scalar execution reports 1.
selected_execution_policy : SerialEnsembleExecutionPolicy
    Executor used during the call. A member team reports
    ``PathParallelLatency``, even when requested through ``AsyncMemberCohort``.
    The policy, backend and width are available with statistics disabled.
auto_fallback_reason : str
    Reason a requested executor or SIMD route falls back, or an empty
    string. A different executor can still use SIMD. Requires
    ``collect_statistics``.
path_capacity : dict
    Thread demand, available concurrency and rounds for one shot's
    members on this call. For the configured capacity, inspect
    ``explain()['path_capacity']``.

Chunk, node-lane and vertical-wave counters are documented on their own
properties.

Notes
-----
Only real shots count as adopted. A one-member direct bypass reports
zero ensemble work. With ``AsyncMemberCohort`` or multiple threads under
``ShotParallel``, timing can change the work counters even on repeated
calls with identical input. Use the decoded rows to check reproducibility.
)doc";

// src_python/ldpc_sector_bindings.cpp binds the sector decoders under private
// names outside the central DecoderSpec table for the opt-in ldpc.sector
// module.
void ldpc_bind_sector(nb::module_& m);
void ldpc_bind_window(nb::module_& m);

NB_MODULE(_core, m) {
    m.doc() =
        "CPU LDPC decoder bindings for BP, OSD-0, LSD-0, BP+OSD-0, BP+LSD-0 "
        "and serial-schedule ensembles. BP classes support flooding and serial "
        "schedules, with min-sum, product-sum and probability-ratios updates "
        "where available. Standalone post-processors and composed pipelines "
        "share the same CPU batch, logical-observable and BP soft-output "
        "interfaces.";
    // Retain poisoned decoders in a forked child (call_state.hpp).
    ldpc_py::fork_hook();
    ldpc_py::numpy_rows.load();
#ifdef NDEBUG
    nb::set_leak_warnings(false);  // Daemon threads keep globals alive at exit
#endif
    // Add a message for plain std::bad_alloc and keep subclass messages.
    nb::register_exception_translator([](const std::exception_ptr& refusal, void*) {
        try {
            std::rethrow_exception(refusal);
        } catch (const std::bad_alloc& e) {
            PyErr_SetString(PyExc_MemoryError, typeid(e) != typeid(std::bad_alloc) ? e.what()
                : "not enough memory: fewer threads, a smaller batch or a window (window=) needs less, "
                  "and Vibe(circuit) needs less than BpOsdDecoder");
        }
    });

    ldpc_py::bind_batch_details(m);

    // Configure CPU topology. Python captures process affinity before loading
    // this OpenMP-linked extension, and the native runtime resolves thread
    // policy. The first call records that startup mask. Later queries use the
    // same PID/affinity-aware resolver as C++ worker pools.
    m.def(
        "_configure_runtime_cpu_topology",
        [](const std::vector<int>& startup_cpus,
           bool openmp_binding_requested) {
            ldpc::runtime::configure_python_startup_affinity(
                startup_cpus.data(), startup_cpus.size(),
                openmp_binding_requested);
        },
        "startup_cpus"_a, "openmp_binding_requested"_a,
        "Seed the private native topology resolver after extension import.");
    // In a multiprocessing worker, sector.py records how many workers decode
    // alongside it.
    m.def("_set_worker_processes", &ldpc::runtime::set_worker_processes, "processes"_a,
          "Set how many processes decode concurrently, including this one.");
    // Expose whether OpenMP thread teams are built. Without OpenMP, a single
    // shot's paths always run one after another regardless of core count, so
    // PathOversubscriptionWarning does not apply.
#ifdef _OPENMP
    m.attr("_HAS_OPENMP") = true;
#else
    m.attr("_HAS_OPENMP") = false;
#endif
    m.def(
        "_runtime_cpu_budget",
        []() {
            const ldpc::runtime::CpuBudget budget =
                ldpc::runtime::cpu_budget();
            return std::make_tuple(
                budget.logical_cpus, budget.physical_cores,
                budget.recommended_workers, budget.affinity_fingerprint,
                budget.process_id);
        },
        "Return private native logical, physical and recommended CPU counts.");
    m.def(
        "memory_budget",
        [](nb::object total, nb::object processes) {
            const auto read = [](nb::object value, const char* name) {
                std::size_t result = 0;
                if (PyBool_Check(value.ptr()) ||
                    !nb::try_cast(value, result, false)) {
                    ldpc_py::throw_value_error(std::string(name) +
                                      " must be a non-negative integer");
                }
                return result;
            };
            const auto budget = ldpc::runtime::memory_budget(
                read(total, "total_budget_bytes"),
                read(processes, "process_count"));
            nb::typed<nb::dict, nb::str, nb::any> result;
            result["available_bytes"] = budget.available_bytes;
            result["process_count"] = budget.process_count;
            result["share_bytes"] = budget.share_bytes;
            result["known"] = budget.known;
            result["reason"] = budget.reason;
            return result;
        },
        nb::kw_only(), "total_budget_bytes"_a = 0, "process_count"_a = 0,
        "Estimate this process's share of memory for a repair pool.\n\n"
        "Parameters\n----------\n"
        "total_budget_bytes : int, default=0\n"
        "    Memory budget to share. 0 reads host or container headroom when\n"
        "    called.\n"
        "process_count : int, default=0\n"
        "    Number of sharing processes. 0 infers it from competing affinity\n"
        "    shares.\n\n"
        "Returns\n-------\n"
        "dict\n"
        "    ``available_bytes``, ``process_count``, ``share_bytes``, ``known`` and\n"
        "    ``reason``.\n");

#include "module/module_enums.inc"

#include "module/module_ensemble_values.inc"

    static const char* kDocPcm =
        "Binary parity-check matrix in CSR form.\n"
        "\n"
        "Supply each (row, column) coordinate at most once. The constructor\n"
        "preserves the order within each row. Decoders also accept dense and\n"
        "sparse matrices with finite binary entries, adding duplicate sparse\n"
        "coordinates modulo two before converting to CSR.\n"
        "\n"
        "Each decoder copies the matrix at construction.\n"
        "``ensure_csc()`` builds the column view and ``clear_csc()`` releases it.\n"
        "Both operations preserve the CSR data and require exclusive access\n"
        "to this matrix.\n"
        "\n"
        "Parameters\n"
        "----------\n"
        "check_count : int\n"
        "    Non-negative number of rows. ``PCM()`` with no arguments is the\n"
        "    empty matrix.\n"
        "bit_count : int\n"
        "    Non-negative number of columns.\n"
        "csr_ptr : sequence of int, length check_count + 1\n"
        "    Row offsets into ``csr_ind``, starting at 0 and non-decreasing.\n"
        "csr_ind : sequence of int, length csr_ptr[-1]\n"
        "    Column index of each entry, row by row, each in [0, bit_count).\n"
        "\n"
        "Raises\n"
        "------\n"
        "TypeError\n"
        "    If dimensions or CSR arrays cannot be converted to the native integer\n"
        "    arguments.\n"
        "RuntimeError\n"
        "    If a dimension is negative, ``csr_ptr`` has the wrong length, does not\n"
        "    start at zero, decreases or ends at a value different from\n"
        "    ``len(csr_ind)``, a column index is outside [0, bit_count), or a\n"
        "    coordinate occurs more than once in a row.";
    nb::class_<ldpc::PCM>(m, "PCM", kDocPcm)
        .def(nb::init<>(), kDocPcm)
        .def(nb::init<int, int, const std::vector<int>&, const std::vector<int>&>(),
             "check_count"_a,
             "bit_count"_a,
             "csr_ptr"_a,
             "csr_ind"_a)
        .def_prop_ro("bit_count", [](const ldpc::PCM& pcm) { return pcm.bit_count; },
                     "Number of columns.")
        .def_prop_ro("check_count", [](const ldpc::PCM& pcm) { return pcm.check_count; },
                     "Number of rows.")
        .def_prop_ro("edge_count", [](const ldpc::PCM& pcm) { return pcm.edge_count; },
                     "Number of nonzero entries.")
        .def_prop_ro("csr_ptr", [](const ldpc::PCM& pcm) { return pcm.csr_ptr; },
                     "Row offsets into ``csr_ind`` (a copy).")
        .def_prop_ro("csr_ind", [](const ldpc::PCM& pcm) { return pcm.csr_ind; },
                     "Column indices, row by row (a copy).")
        .def("ensure_csc", &ldpc::PCM::ensure_csc, "Build the derived column view if it is absent.")
        .def("has_csc", &ldpc::PCM::has_csc, "Whether the derived column view is built.")
        .def("clear_csc", &ldpc::PCM::clear_csc,
             "Release the column view. This operation requires exclusive access to the matrix.");

    // All native decoders and their capabilities are registered in the
    // constexpr DecoderSpec table, including the integer decoders built by
    // central classes for precision='i16' and precision='i8'.
    ldpc_py::bind_decoder_specs(m);
    ldpc_bind_sector(m);
    m.def("_window_pcm", [](const nb::object& pcm) { return ldpc_py::pcm_from_arraylike(pcm); }, "pcm"_a,
          "Convert a matrix to PCM for window planning.");
    ldpc_bind_window(m);
    m.def("_decoder_specs", &ldpc_py::decoder_specs_metadata,
          "Private: return native decoder registration data.");
    m.def("_quantization_inputs", &ldpc_py::quantization_inputs, "pcm"_a,
          "channel_probs"_a = nb::none(), "channel_llrs"_a = nb::none(),
          ldpc_py::kQuantizationInputsDoc);
    m.def("_quantization_report", &ldpc_py::quantization_report_free, "pcm"_a,
          "channel_probs"_a = nb::none(), "channel_llrs"_a = nb::none(), nb::kw_only(),
          "precision"_a, "fractional_bits"_a, "quant_magnitude_bits"_a = 0, "route_kind"_a,
          "posterior_ceiling"_a = 0, "min_sum_offset"_a = 0.0,
          "min_sum_normalization"_a = 1.0, "min_sum_clamp"_a = 0.0,
          "rank_preserving"_a = true, ldpc_py::kQuantizationReportDoc);
    m.def("_fractional_bits_bands", &ldpc_py::fractional_bits_bands,
          ldpc_py::kFractionalBitsBandsDoc);
    // Expose native rules to the Python layer.
    {
        using Value = ldpc::SerialEnsembleFailureAggregate;
        // Map failure_aggregation_policy to its failure_aggregate name.
        nb::dict words;
        for (const Value value : {Value::FirstTwo, Value::Combined, Value::Both})
            words[nb::str(ldpc::ensemble_detail::failure_aggregation_policy(3, value))] =
                nb::str(ldpc::ensemble_detail::failure_aggregate_name(value));
        m.attr("_FAILURE_AGGREGATE_OF_POLICY") = words;
    }
    m.attr("_LARGE_COHORT_MEMBERS") = ldpc::ensemble_simd::kLargeCohortMembers;
    m.attr("_EXPLICIT_MEMBERS_REFUSAL") = ldpc_py::kExplicitMembersRefusal;
    m.def("_plan_owner_specs", &ldpc_py::plan_owner_specs_metadata,
          "Private: return the keyword and backend table for plan owners. "
          "Each row lists the family, class name, accepted backends and "
          "routed keywords (scope, dedicated field, devices and precisions).");
    m.def("_resolve_backend_request", &ldpc_py::resolve_backend_request,
          nb::arg("request"),
          "Private: resolve a central class's ``backend=`` argument against "
          "this process's backend registry. ``'auto'`` returns the "
          "registry's choice. A named backend caps the route policy and is "
          "checked against this CPU and the LDPC_SIMD_BACKEND upper bound.");

    m.def("_set_host_headroom_for_testing", [](std::optional<std::size_t> bytes) {
        ldpc::runtime::set_host_headroom_for_testing(
            bytes ? *bytes : ldpc::runtime::kHostHeadroomFromSnapshot);
    }, "bytes"_a.none(),
    "For tests, override available host memory in preflight growth checks to\n"
    "``bytes`` (no floor), or pass ``None`` to restore live snapshots.");

    m.def("_set_memory_share_for_testing", [](std::optional<std::size_t> bytes) {
        ldpc::runtime::set_memory_share_for_testing(
            bytes ? *bytes : ldpc::runtime::kMemoryShareFromSnapshot);
    }, "bytes"_a.none(),
    "For tests, override the repair-pool memory share to ``bytes`` (one process,\n"
    "no host query), or pass ``None`` to restore live snapshots.");

    m.def("_direct_route_policy_invocations",
          []() { return ldpc::bpsimd::direct_engine_policy_invocations(); },
          "Private: return how often a direct-BP call walked the route "
          "table because the decoder lacked a stored plan. A configured "
          "decoder never does, so the count stays 0.");

    m.def("_simd_kernel_storage_shapes", []() {
        using namespace ldpc::runtime;
        nb::list shapes;
        for (const auto kernel : {SimdKernel::Neon_128,
                                  SimdKernel::Avx2_256,
                                  SimdKernel::Avx512Vl_256,
                                  SimdKernel::Avx512_512}) {
            nb::dict row;
            row["kernel"] = simd_kernel_name(kernel);
            row["register_bytes"] = simd_kernel_vector_bytes(kernel);
            nb::dict lanes;
            lanes["f64"] = simd_kernel_lane_count(kernel, KernelPrecision::F64);
            lanes["f32"] = simd_kernel_lane_count(kernel, KernelPrecision::F32);
            lanes["i16"] = simd_kernel_lane_count(kernel, KernelPrecision::I16);
            lanes["i8"] = simd_kernel_lane_count(kernel, KernelPrecision::I8);
            row["packed_message_lanes"] = std::move(lanes);
            shapes.append(std::move(row));
        }
        return shapes;
    }, R"doc(Return native register storage capacities for audit tools.

Returns
-------
list of dict
    Kernel name, register size in bytes and packed message capacity.
    Storage width depends on the format. Check the runtime counters to
    identify the executed kernel and lane count.
)doc");

    m.def("_route_capabilities", []() {
        using namespace ldpc::runtime;
        nb::list rows;
        for (std::size_t index = 0; index < route_capability_count(); ++index) {
            const RouteCapability row = route_capability(index);
            nb::dict out;
            out["family"] = row.family;
            nb::list used_by;
            std::string_view families(row.used_by);
            while (!families.empty()) {
                const std::size_t comma = families.find(',');
                used_by.append(std::string(families.substr(0, comma)));
                families = comma == std::string_view::npos
                               ? std::string_view()
                               : families.substr(comma + 1);
            }
            out["used_by"] = nb::tuple(used_by);
            out["precision"] = kernel_precision_name(row.precision);
            out["route"] = row.route;
            out["axis"] = row.axis;
            out["isa"] = backend_name(row.isa);
            out["object"] = row.object;
            out["lane_width"] = row.lane_width;
            out["compiled"] = row.compiled;
            out["runtime_available"] = row.runtime_available;
            // Attach the message-store constraints enforced at this precision
            // (serial_ensemble_capabilities.hpp) to every row used by
            // ensembles.
            nb::list constraints;
            if (std::string_view(row.used_by).find("ensemble") !=
                std::string_view::npos) {
                const auto store =
                    row.precision == KernelPrecision::I16
                        ? ldpc::SerialEnsembleMessagePrecision::Int16
                    : row.precision == KernelPrecision::I8
                        ? ldpc::SerialEnsembleMessagePrecision::Int8
                        : ldpc::SerialEnsembleMessagePrecision::Float;
                const auto caps =
                    ldpc::ensemble_detail::precision_capabilities(store);
                if (caps.requires_force()) {
                    constraints.append(caps.forced_simd_reason);
                }
                if (!caps.allows_mixed_axes()) {
                    constraints.append(caps.mixed_axes_reason);
                }
            }
            out["ensemble_constraints"] = nb::tuple(constraints);
            rows.append(std::move(out));
        }
        return rows;
    }, R"doc(Return the native route capability table.

Returns
-------
list of dict
    One row per ISA-flagged CPU object, with keys ``family`` (owning
    family), ``used_by`` (all families that use it), ``precision``,
    ``route`` (``cross_shot``, ``intra_frame``, ``edge``, ``node_lane``,
    ``vertical_wave``, ``sector_lanes``, ``sector_single_shot`` or
    ``repair``), ``axis``, ``isa``, ``object`` (translation unit),
    ``lane_width`` (width reported by the route), ``compiled`` (included in
    this build), ``runtime_available`` (allowed by this CPU, OS and
    ``LDPC_SIMD_BACKEND``) and ``ensemble_constraints`` (member-set rules at
    that precision).

Notes
-----
Rows come from ``runtime/backend_registry.cpp``, which is compiled inside
the ISA-kernel library with the same per-object build definitions as the
dispatchers. Scalar reference implementations are always compiled and are
not listed.
)doc");
    m.def("_route_object_probes", []() {
        // Query each dispatcher directly to check for drift against the
        // registry table above. Each entry is the predicate that a route
        // checks before calling that object.
        namespace es = ldpc::ensemble_simd;
        namespace bs = ldpc::bp_simd;
        using ldpc::runtime::CpuSimdBackend;
        nb::dict out;
        const auto put = [&out](const char* object, bool compiled,
                                bool runtime) {
            out[object] = nb::make_tuple(compiled, runtime);
        };
        const auto levers = es::horizontal_runtime_levers();
        // The f32, f64 and narrow int16 cross-shot objects share one object
        // library per ISA and one capability answer.
        for (const char* object : {"serial_ensemble_avx2", "serial_ensemble_avx2_f64",
                                   "serial_ensemble_avx2_i16"}) {
            put(object, levers.capabilities.avx2_compiled, levers.capabilities.avx2_runtime);
        }
        for (const char* object : {"serial_ensemble_avx512", "serial_ensemble_avx512_f64"}) {
            put(object, levers.capabilities.avx512_compiled,
                levers.capabilities.avx512_runtime);
        }
        // Check if the int16 route can use the wide int16 tile.
        put("serial_ensemble_avx512_i16",
            es::horizontal_widest_vector_width(sizeof(std::int16_t)) ==
                es::kHorizontalVectorWidthAvx512I16,
            es::horizontal_widest_vector_width(sizeof(std::int16_t)) ==
                es::kHorizontalVectorWidthAvx512I16);
        // Probe the any-axis vertical tiles. Width 8 is the process default
        // when available, and width 16 is the widest tile the route considers.
        put("serial_ensemble_vertical_avx2",
            es::any_axis_selected_backend_kind() == es::HorizontalBackendKind::Avx2,
            es::any_axis_selected_backend_kind() == es::HorizontalBackendKind::Avx2);
        put("serial_ensemble_vertical_avx512",
            es::any_axis_widest_vector_width() == es::kHorizontalVectorWidthAvx512,
            es::any_axis_widest_vector_width() == es::kHorizontalVectorWidthAvx512);
        // Probe the compiled int8 node-lane objects using their setup checks.
        if (es::node_lane_i8_backend() == CpuSimdBackend::Avx512) {
            put("serial_ensemble_nodelane_i8_avx512", true, es::node_lane_i8_available(false));
        }
        put("serial_ensemble_nodelane_i8_avx2", es::node_lane_i8_avx2_available(),
            es::node_lane_i8_avx2_available());
        put("vertical_wave_i16_avx2", bs::vertical_wave_i16_avx2_available(),
            bs::vertical_wave_i16_avx2_available());
        put("horizontal_edge_avx2", bs::horizontal_edge_avx2_compiled(),
            bs::horizontal_edge_avx2_runtime_available());
        if (bs::vertical_wave_i16_backend() == CpuSimdBackend::Avx512) {
            put("vertical_wave_i16_avx512", bs::vertical_wave_i16_compiled(),
                bs::vertical_wave_i16_runtime_available());
        }
        if (es::horizontal_node_lane_backend() == CpuSimdBackend::Avx512) {
            put("serial_ensemble_nodelane_avx512",
                es::horizontal_node_lane_compiled(),
                es::horizontal_node_lane_avx512_usable());
            put("serial_ensemble_nodelane_avx512_f64",
                es::horizontal_node_lane_f64_compiled(),
                es::horizontal_node_lane_f64_runtime_available());
        }
        if (es::horizontal_node_lane_avx2_compiled()) {
            put("serial_ensemble_nodelane_avx2", true,
                es::horizontal_node_lane_avx2_usable());
        }
        put("serial_ensemble_nodelane_i16_avx512",
            es::horizontal_node_lane_i16_avx512_compiled(),
            es::horizontal_node_lane_i16_avx512_runtime_available());
        put("serial_ensemble_nodelane_i16_avx2",
            es::horizontal_node_lane_i16_avx2_compiled(),
            es::horizontal_node_lane_i16_avx2_runtime_available());
        // The int16 member team's edge-row objects are built, and probed,
        // with the int16 node-lane object of the same instruction set.
        put("serial_ensemble_edge_i16_avx2",
            es::horizontal_node_lane_i16_avx2_compiled(),
            es::horizontal_node_lane_i16_avx2_runtime_available());
        put("serial_ensemble_edge_i16_avx512",
            es::horizontal_node_lane_i16_avx512_compiled(),
            es::horizontal_node_lane_i16_avx512_runtime_available());
        put("sector_simd_avx2", ldpc::sector_simd::sector_avx2_compiled(),
            ldpc::sector_simd::select_sector_kernels_f32(
                CpuSimdBackend::Avx2, 0).isa == CpuSimdBackend::Avx2);
        put("sector_simd_avx512",
            ldpc::sector_simd::sector_avx512_compiled(),
            ldpc::sector_simd::select_sector_kernels_f32(
                CpuSimdBackend::Avx512, 0).isa == CpuSimdBackend::Avx512);
        put("simd_executor_avx2", ldpc::bpsimd::avx2_runtime_available(),
            ldpc::bpsimd::avx2_runtime_available());
        put("simd_executor_avx512",
            ldpc::bpsimd::avx512_runtime_available(),
            ldpc::bpsimd::avx512_runtime_available());
        // Probe each AArch64 object via its own dispatcher (edge for both
        // message types, int16 edge row, sector lanes and direct executor).
        put("horizontal_edge_neon",
            bs::horizontal_edge_backend() == CpuSimdBackend::Neon,
            bs::horizontal_edge_neon_runtime_available());
        const bool edge_i16_neon =
            es::edge_row_i16_tier(CpuSimdBackend::Avx512) == CpuSimdBackend::Neon;
        put("serial_ensemble_edge_i16_neon", edge_i16_neon, edge_i16_neon);
        put("sector_simd_neon", ldpc::sector_simd::sector_neon_compiled(),
            ldpc::sector_simd::select_sector_kernels_f32(
                CpuSimdBackend::Avx512, 0).isa == CpuSimdBackend::Neon);
        put("simd_executor_neon", ldpc::bpsimd::neon_runtime_available(),
            ldpc::bpsimd::neon_runtime_available());
        out["vertical_cross_shot_i16"] = nb::make_tuple(
            es::vertical_cross_shot_i16_available(),
            es::vertical_cross_shot_i16_available());
        return out;
    }, "Private: return each ISA object's dispatch probe as (compiled, "
       "runtime_available) to check the route capability table. The pack, "
       "executor, wide-int16, any-axis and cross-shot int16 probes (plus "
       "NEON edge-row and executor) fold compilation into the runtime "
       "check, so both values match.");

    m.def("simd_backend", []() { return ldpc::bpsimd::active_simd_backend(); },
          R"doc(Return the widest vector instructions available to batch BP in this process.

Returns
-------
str
    'avx512', 'avx2', 'neon' (AArch64) or 'scalar', supported by this build
    and CPU and allowed by environment variable LDPC_SIMD_BACKEND.

Notes
-----
A decoder can use narrower instructions or scalar code depending on
``backend``, schedule and shot count. Call ``explain()`` to see what runs.
Single-shot calls can also use vector code within a shot, which this does not
report.
)doc");

}
