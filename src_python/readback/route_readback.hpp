// readback/route_readback.hpp
//
// Build the prepared-route dict returned by `explain(shots, entry_point)` on
// every CPU owner. All CPU owners share one schema: the top-level executor
// keys (`configured_executor`, `effective_executor`, its reason, `isa` and
// `lane_width`) plus one record per candidate stage route. Values come from
// the same state that decoding consults: the direct executor's stored kernel
// plan, the maintained BP decoder's within-shot SIMD state, and the ensemble's
// cached node-lane decision and prepared member kernels for the requested
// entry point.
//
// Nothing here runs or times a decode, and nothing depends on
// `collect_statistics`. Actual runtime work is still reported by each owner's
// counters. Both central and sector bindings include this header. Add a stage
// helper here for any new CPU owner.
#ifndef LDPC_PYTHON_ROUTE_READBACK_HPP
#define LDPC_PYTHON_ROUTE_READBACK_HPP

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/bp/cpu/simd/horizontal_edge.hpp"
#include "ldpc/runtime/backend_registry.hpp"

namespace ldpc_py::route_readback {

namespace nb = nanobind;

inline constexpr const char* kRevision = "route-readback-v1";
inline constexpr const char* kScope =
    "prepared route for the requested shape, read "
    "before any decode; the decoder's counters say what "
    "ran";

// Contract for the readback dictionary.
// The returned dict contains ``configured_executor``, ``effective_executor``
// (the kernel that the call will enter, ``'empty'`` when ``shots == 0``, or
// ``None`` when chosen during the call), ``effective_executor_reason``,
// ``isa``, ``lane_width``, ``object_prepared``, ``schedule`` (resolved
// ``BpSchedule`` name of the first stage, or ``None`` for a stand-alone
// solver) and ``routes``. ``routes`` maps each applicable stage route (``bp``
// for the resolved first stage, plus ``cross_shot``, ``intra_frame``,
// ``edge``, ``node_lane``, ``vertical_wave`` and ``repair``) to a dict with
// ``consulted``, ``adopted``, ``object``, ``isa``, ``lane_width`` and
// ``reason``.
//
// Every field comes from the state used by decoding (the direct executor's
// stored kernel plan, the maintained decoder's within-shot SIMD state, and the
// ensemble's cached node-lane choice and prepared member kernels), independent
// of ``collect_statistics``. Ensembles reuse the node-lane decision cached at
// construction or when a backend cap changes, so ``explain`` prepares nothing.
//
// Because ``explain`` receives no syndromes, it treats all shots of an
// ensemble call as active. At runtime, a batch containing zero syndromes may
// switch to the per-shot route, and an all-zero batch runs no members.
//
// At ``shots=1``, ``entry_point`` changes the route. On an ensemble's
// one-member bypass, ``'batch'`` reports the maintained BP decoder's
// flat-batch kernel, while ``'single'`` reports its single-shot kernel.
// Neither consults the ensemble's node lane or vertical wave. Integer message
// stores (``i16``, ``i8``) use the per-shot route below their measured
// per-shot crossover, so a one-shot ``'batch'`` call reports the same kernel
// as ``'single'`` (the int16 member kernel when the node lane is not adopted).
//
// Counters remain the record of what a call actually ran. A batch compacts its
// nonzero shots per block, and a shot proven before any round runs no kernel.
inline constexpr const char* kExplainDoc = R"doc(Describe what a call would run, without decoding.

Parameters
----------
shots : int, default=0
    Number of shots in the call.
entry_point : str, default='batch'
    ``'batch'`` for ``batch_decode``, or ``'single'`` for ``decode`` (requires
    ``shots=1``).
num_threads : int, default=0
    Number of threads for the call.

Returns
-------
dict
    ``schedule`` gives the BP schedule. ``effective_executor`` and ``isa`` give
    the kernel and CPU instructions, ``lane_width`` gives the shots decoded
    side by side, and ``effective_executor_reason`` gives the reason.
    ``routes`` holds the same details for each stage, such as ``'bp'`` and
    ``'repair'``.

Raises
------
ValueError
    If ``entry_point`` is unrecognised, or ``'single'`` is passed without
    ``shots=1``.
)doc";

// Record for one candidate route of a stage. `object` holds the kernel name
// (the registry SimdKernel name for BP, or `<backend> w<width>` for ensemble
// stage one), or is empty when there is no vector object.
struct Route {
    bool consulted = false;
    bool adopted = false;
    std::string object;
    std::string isa = "scalar";
    int lane_width = 1;
    std::string reason;
};

inline nb::dict route_dict(const Route& route) {
    nb::dict out;
    out["consulted"] = route.consulted;
    out["adopted"] = route.adopted;
    out["object"] =
        route.object.empty() ? nb::none() : nb::cast(route.object);
    out["isa"] = route.isa;
    out["lane_width"] = route.lane_width;
    out["reason"] = route.reason;
    return out;
}

inline void check_entry(std::size_t shots, const std::string& entry) {
    if (entry != "batch" && entry != "single") {
        throw nb::value_error("entry_point must be batch or single");
    }
    if (entry == "single" && shots != 1) {
        throw nb::value_error("single entry_point requires shots=1");
    }
}

template <class Lane>
constexpr ldpc::runtime::KernelPrecision precision_of() {
    using ldpc::runtime::KernelPrecision;
    if constexpr (std::is_same_v<Lane, double>) {
        return KernelPrecision::F64;
    } else if constexpr (std::is_same_v<Lane, std::int16_t>) {
        return KernelPrecision::I16;
    } else if constexpr (std::is_same_v<Lane, std::int8_t>) {
        return KernelPrecision::I8;
    } else {
        return KernelPrecision::F32;
    }
}

template <class Enum>
std::string enum_name(Enum value) {
    return nb::cast<std::string>(nb::cast(value).attr("name"));
}

// Read one band of a stored kernel plan for the batch engine.
inline Route kernel_band(const ldpc::runtime::SimdKernelPlan& band,
                         ldpc::runtime::KernelPrecision precision) {
    using namespace ldpc::runtime;
    Route route;
    route.consulted = true;
    route.adopted = band.kernel != SimdKernel::Scalar;
    route.object = simd_kernel_name(band.kernel);
    route.isa = backend_name(simd_kernel_isa(band.kernel));
    route.lane_width =
        route.adopted
            ? static_cast<int>(simd_kernel_lane_count(band.kernel, precision))
            : 1;
    route.reason = std::string("route-table row ") + band.evidence;
    return route;
}

inline Route repair_stage() {
    Route route;
    route.consulted = true;
    route.reason = "the repair's elimination is exact scalar GF(2) and has no "
                   "ISA-flagged object";
    return route;
}

// Inspect the maintained BP stage (BpDecoder<T> and the BpLsd/BpOsd pipelines
// built on it). Reports its within-shot kernels in single-shot preference
// order, plus native batch admission and the planned batch band.
template <class T, class Decoder>
Route maintained_bp(const Decoder& decoder, std::size_t shots, bool single,
                    nb::dict& routes, int num_threads = 0) {
    using namespace ldpc::runtime;
    Route node;
    node.consulted = true;
    const auto& horizontal = decoder.serial_horizontal_wave_decision();
    node.adopted = decoder.serial_horizontal_wave_active();
    if (node.adopted) {
        node.object = simd_kernel_name(horizontal.kernel);
        node.isa = backend_name(simd_kernel_isa(horizontal.kernel));
        node.lane_width = decoder.serial_horizontal_wave_width();
    }
    node.reason = node.adopted ? "" : horizontal.decline_reason;

    // Check edge kernels: serial-horizontal row, or flooding on either
    // flooding schedule. One schedule runs, so at most one is adopted.
    Route edge;
    edge.consulted = true;
    if (decoder.flooding_edge_simd_active()) {
        edge.adopted = true;
        edge.isa = backend_name(decoder.flooding_edge_simd_backend());
        edge.object = std::string("flooding_row_") + edge.isa;
        edge.lane_width = decoder.flooding_edge_simd_width();
    } else if (decoder.serial_horizontal_edge_simd_active()) {
        edge.adopted = true;
        edge.isa =
            backend_name(ldpc::bp_simd::horizontal_edge_backend());
        edge.object = std::string("horizontal_edge_") + edge.isa;
        edge.lane_width = decoder.serial_horizontal_edge_simd_width();
    } else {
        edge.reason = "not adopted at configuration: the edge objects serve "
                      "float32 and float64 min-sum rows, on flooding schedules "
                      "and on the serial-horizontal schedules they support, "
                      "under this decoder's cap";
    }

    Route per_shot = node.adopted ? node : edge.adopted ? edge : Route{};
    if (!per_shot.adopted) {
        per_shot.consulted = true;
        per_shot.reason = "no within-shot vector kernel was adopted; the "
                          "scalar code runs";
    }

    Route cross = kernel_band(decoder.prepared_batch_plan(shots, num_threads).for_shots(shots),
                              precision_of<T>());
    cross.consulted = !single;
    if (!decoder.prepared_native_batch()) {
        cross.adopted = false;
        cross.object.clear();
        cross.isa = "scalar";
        cross.lane_width = 1;
        cross.reason = "the configured schedule, update or numerics are "
                       "outside the native direct subset; each shot runs the "
                       "single-shot route";
    } else if (cross.adopted &&
               decoder.prepared_flat_batch_vector_bytes(shots) == 0) {
        cross.adopted = false;
        cross.object.clear();
        cross.isa = "scalar";
        cross.lane_width = 1;
        cross.reason = "no vector backend serves the serial-vertical engine "
                       "in this process; the native batch runs the scalar "
                       "kernel";
    }
    // When every thread claim at `num_threads` is sub-width
    // (runtime/call_shape.hpp), a maintained BpDecoder or BP+LSD-0/BP+OSD-0
    // pipeline runs the batch shot by shot on its single-shot route, so batch
    // readback reports that route.
    bool sub_width = false;
    if constexpr (requires { decoder.prepared_batch_per_shot_route(shots, 0, false); }) {
        sub_width = !single && decoder.prepared_batch_per_shot_route(
                                   shots, num_threads,
                                   decoder.get_logical_only());
    }
    if (sub_width) {
        cross.consulted = false;
    }
    routes["node_lane"] = route_dict(node);
    routes["edge"] = route_dict(edge);
    routes["cross_shot"] = route_dict(cross);
    if (single || sub_width || !decoder.prepared_native_batch()) {
        return per_shot;
    }
    return cross;
}

// The BP stage supplies the vector objects. Its owner sizes the claims.
template <class Owner>
const auto& direct_stage(const Owner& owner) {
    if constexpr (requires { owner.bp_stage(); }) return owner.bp_stage();
    else if constexpr (requires { owner.bp(); }) return owner.bp();
    else return owner;
}

template <class Owner>
Route direct_bp(const Owner& owner, std::size_t shots, bool single,
                nb::dict& routes, int num_threads) {
    const auto& bp = direct_stage(owner);
    using Lane = typename std::remove_cvref_t<decltype(bp)>::lane_type;
    Route intra;
    intra.consulted = true;
    const std::string backend = bp.single_shot_backend();
    intra.adopted = backend != "scalar";
    intra.isa = backend;
    if (intra.adopted) {
        const bool flooding =
            bp.schedule() == ldpc::BpSchedule::Flooding ||
            bp.schedule() == ldpc::BpSchedule::SingleScanFlooding;
        intra.object = (flooding ? "flooding_row_" : "intra_frame_") + backend;
        intra.lane_width = bp.single_shot_width();
    }
    intra.reason = bp.single_shot_decline_reason();

    Route cross = kernel_band(owner.prepared_batch_plan(shots, num_threads).for_shots(shots),
                              precision_of<Lane>());
    cross.consulted = !single;
    const std::string vertical = bp.vertical_backend();
    if (cross.adopted && vertical == "scalar") {
        cross.adopted = false;
        cross.object.clear();
        cross.isa = "scalar";
        cross.lane_width = 1;
        cross.reason = "no vector backend serves the serial-vertical engine "
                       "in this process (vertical_backend is scalar)";
    }
    // A sub-width batch (runtime/call_shape.hpp) runs shot by shot on the
    // decode() kernel, so batch readback reports that route.
    const bool sub_width = !single && owner.prepared_batch_per_shot_route(shots, num_threads);
    if (sub_width) {
        cross.consulted = false;
    }
    routes["intra_frame"] = route_dict(intra);
    routes["cross_shot"] = route_dict(cross);
    return single || sub_width ? intra : cross;
}

inline const char* ensemble_backend_name(ldpc::SerialEnsembleBackend backend) {
    switch (backend) {
        case ldpc::SerialEnsembleBackend::Avx2: return "Avx2";
        case ldpc::SerialEnsembleBackend::Neon: return "Neon";
        case ldpc::SerialEnsembleBackend::Avx512: return "Avx512";
        case ldpc::SerialEnsembleBackend::Avx512NodeLane: return "Avx512NodeLane";
        case ldpc::SerialEnsembleBackend::Avx2NodeLane: return "Avx2NodeLane";
        case ldpc::SerialEnsembleBackend::NeonNodeLane: return "NeonNodeLane";
        default: return "Scalar";
    }
}

inline const char* ensemble_backend_isa(ldpc::SerialEnsembleBackend backend) {
    switch (backend) {
        case ldpc::SerialEnsembleBackend::Avx2:
        case ldpc::SerialEnsembleBackend::Avx2NodeLane: return "avx2";
        case ldpc::SerialEnsembleBackend::Avx512:
        case ldpc::SerialEnsembleBackend::Avx512NodeLane: return "avx512";
        case ldpc::SerialEnsembleBackend::Neon:
        case ldpc::SerialEnsembleBackend::NeonNodeLane: return "neon";
        default: return "scalar";
    }
}

inline std::string ensemble_witness(ldpc::SerialEnsembleBackend backend,
                                    int width) {
    return std::string(ensemble_backend_name(backend)) + " w" +
           std::to_string(width);
}

// Selects whether an owner enters ensemble stage one through batch methods or
// single-shot decode, following the public entry point.
enum class EnsembleEntry { Batch, Single };

// Build an ensemble's stage-one route from its prepared state. Sets
// `prepared` when the kernel is fixed before the call.
template <class Prepared>
Route ensemble_stage(const Prepared& r, std::size_t shots, EnsembleEntry entry,
                     nb::dict& routes, bool& prepared) {
    Route node;
    node.consulted = r.node_lane_consulted;
    node.adopted = r.node_lane_adopted;
    node.reason = r.node_lane_reason;
    if (node.adopted && r.object_prepared) {
        node.object = ensemble_witness(r.backend, r.width);
        node.isa = ensemble_backend_isa(r.backend);
        node.lane_width = r.width;
    }
    Route wave;
    wave.consulted = r.vertical_wave_consulted;
    wave.adopted = r.vertical_wave_adopted;
    wave.reason = r.vertical_wave_reason;
    // Int16 vertical executors choose their kernel on each call.
    Route cross;
    // On a one-member bypass, `executor_reason` is non-empty when delegated
    // to the direct integer lane and empty for the float bypass.
    const bool integer_lane = r.maintained_bypass && r.executor_reason[0] != '\0';
    if (integer_lane) {
        cross.reason =
            r.cross_shot
                ? "the one-member integer store runs the direct integer "
                  "lane's flat batch, which bands its nonzero shots per "
                  "block; counters.selected_backend and selected_vector_width "
                  "report the widest object that ran"
                : "the one-member integer store decodes on the direct integer "
                  "lane; the ensemble's cross-shot tile is not used";
    } else if (r.maintained_bypass) {
        cross.reason =
            r.cross_shot
                ? "the one-member bypass runs the plain BP decoder's flat "
                  "batch, which compacts and bands its nonzero shots per "
                  "block; counters.selected_backend and selected_vector_width "
                  "report the widest object that ran"
                : "the one-member bypass decodes on the plain BP decoder; "
                  "the ensemble's cross-shot tile is not used";
    } else if (r.executor_reason[0] != '\0') {
        cross.reason = r.executor_reason;
    } else if (r.cross_shot) {
        cross.consulted = true;
        cross.reason =
            "the cross-shot tile width is priced per call; "
            "counters.selected_backend and selected_vector_width report the "
            "object that ran, and ldpc.capabilities() lists the candidates";
    } else {
        cross.reason = "a single shot takes the within-shot route";
    }
    routes["node_lane"] = route_dict(node);
    routes["vertical_wave"] = route_dict(wave);
    routes["cross_shot"] = route_dict(cross);

    Route stage;
    stage.consulted = true;
    prepared = shots == 1 && r.object_prepared;
    if (prepared) {
        stage.adopted = r.backend != ldpc::SerialEnsembleBackend::Scalar;
        stage.object = ensemble_witness(r.backend, r.width);
        stage.isa = ensemble_backend_isa(r.backend);
        stage.lane_width = r.width;
        if (integer_lane) {
            stage.reason =
                entry == EnsembleEntry::Batch
                    ? "the one-member integer store runs the direct integer "
                      "lane's one-shot batch, below its per-shot crossover, on "
                      "the lane's single-shot object"
                    : "the one-member integer store runs the direct integer "
                      "lane's single-shot object";
        } else if (r.maintained_bypass) {
            stage.reason =
                entry == EnsembleEntry::Batch
                    ? "the one-member bypass runs the plain BP decoder's "
                      "flat batch: the object its native executor enters at "
                      "the one-shot band, or the single-shot "
                      "kernel where the batch is outside the native subset"
                    : "the one-member bypass runs the plain BP decoder's "
                      "configured single-shot kernel";
        } else if (r.executor_reason[0] != '\0') {
            stage.reason = r.executor_reason;
        } else {
            stage.reason = node.adopted ? "the node lane adopted"
                         : stage.adopted
                             ? "the node lane declined; the member kernel "
                               "prepared at configuration runs"
                             : "no within-shot vector object was prepared; "
                               "the scalar member body runs";
        }
    } else {
        stage.isa = "";
        stage.lane_width = 0;
        stage.reason = integer_lane ? cross.reason
                       : r.executor_reason[0] != '\0'
                           ? r.executor_reason
                       : r.cross_shot || r.maintained_bypass
                           ? cross.reason
                       : shots >= 2
                           ? "each shot's object is resolved on its own "
                             "within-shot route"
                           : "the message store chooses its batch-one "
                             "executor per call";
    }
    return stage;
}

// Return the BpSchedule names used by an ensemble's members.
template <class Members>
std::string member_schedules(const Members& members) {
    bool horizontal = false;
    bool vertical = false;
    for (const auto& member : members) {
        (member.axis == ldpc::SerialEnsembleAxis::VerticalBits ? vertical
                                                               : horizontal) =
            true;
    }
    if (horizontal && vertical) {
        return "SerialHorizontalCheckwise+SerialVerticalBitwise";
    }
    return vertical ? "SerialVerticalBitwise" : "SerialHorizontalCheckwise";
}

// Build the top-level dict. `schedule` is the first stage's schedule, or
// empty for a stand-alone solver.
inline nb::dict readback(std::size_t shots, const std::string& entry,
                         const std::string& configured,
                         const std::string& schedule, const Route& stage,
                         bool prepared, nb::dict routes,
                         const Route* repair = nullptr) {
    nb::dict out;
    out["executor_revision"] = kRevision;
    out["shots"] = shots;
    out["entry_point"] = entry;
    out["configured_executor"] = configured;
    out["schedule"] = schedule.empty() ? nb::none() : nb::cast(schedule);
    if (shots == 0) {
        out["effective_executor"] = "empty";
        out["effective_executor_reason"] = "an empty call runs no kernel";
        out["isa"] = nb::none();
        out["lane_width"] = 0;
    } else if (prepared) {
        out["effective_executor"] =
            stage.object.empty() ? std::string("scalar") : stage.object;
        out["effective_executor_reason"] = stage.reason;
        out["isa"] = stage.isa;
        out["lane_width"] = stage.lane_width;
    } else {
        out["effective_executor"] = nb::none();
        out["effective_executor_reason"] = stage.reason;
        out["isa"] = nb::none();
        out["lane_width"] = nb::none();
    }
    out["object_prepared"] = shots != 0 && prepared;
    routes["bp"] = route_dict(stage);
    if (repair != nullptr) {
        routes["repair"] = route_dict(*repair);
    }
    out["routes"] = routes;
    out["scope"] = kScope;
    return out;
}

}  // namespace ldpc_py::route_readback

#endif  // LDPC_PYTHON_ROUTE_READBACK_HPP
