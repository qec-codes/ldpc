// ldpc_sector_bindings.cpp
//
// Private bindings for sector passing. ldpc.Vibe selects the route and
// python/ldpc/sector.py prepares the model and its decoders.
// The sector classes register separately from the matrix DecoderSpec table.
//
// This module binds `_SectorModel` (an immutable model built from parent
// records and a complete detector partition), `_SectorDecoderF32` and
// `_SectorDecoderF64` (float32 and float64 decoders), `_SectorHalvesF32` and
// `_SectorHalvesF64` (two decoders combined into one), and
// `_sector_kernel_availability()`.
//
// The class bindings live in `decoders/sector_decoder_bindings.inc`,
// `decoders/sector_halves_bindings.inc` and `gpu/sector_bindings.inc`. This
// file holds shared docstrings, syndrome input views, option parsers and
// registration.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "call/array_output.hpp"
#include "call/call_state.hpp"
#include "call/channel_input.hpp"
#include "decoders/member_cutoff.hpp"
#include "call/packed_view.hpp"
#include "readback/path_capacity_readback.hpp"
#include "readback/quantization_readback.hpp"
#include "readback/route_readback.hpp"
#include "call/syndrome_input.hpp"
#include "readback/team_narrowing_readback.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/sector_halves.hpp"
#include "ldpc/decoders/sector/shared/sector_execution.hpp"
#include "ldpc/utils/axis_layer_plan.hpp"
#include "ldpc/utils/lane_colouring.hpp"

#if defined(LDPC_HAS_CUDA)
#include <nanobind/stl/array.h>
#include "ldpc/decoders/core/gpu/repair_decoder.hpp"
#include "ldpc/decoders/ensemble/layered_member_generation.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/ensemble/gpu/ensemble_decoder.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

#if defined(LDPC_HAS_CUDA)
namespace ldpc_py {
template <typename T>
struct BoundCudaSector : ldpc::gpu::SectorDecoderT<T> {
    using ldpc::gpu::SectorDecoderT<T>::SectorDecoderT;
    std::shared_ptr<CudaCallState> call_state = std::make_shared<CudaCallState>();
};
template <typename T>
ldpc::gpu::SectorDecoderT<T>* window_gpu_sector_engine_typed(
    nb::handle object, std::vector<CudaWindowLease>& leases) {
    BoundCudaSector<T>* owner = nullptr;
    if (!nb::try_cast(object, owner) || !owner) return nullptr;
    for (const auto& lease : leases)
        if (lease.state == owner->call_state) return owner;
    leases.emplace_back(owner->call_state);
    return owner;
}
ldpc::gpu::SectorDecoder* window_gpu_sector_engine(
    nb::handle object, std::vector<CudaWindowLease>& leases) {
    return window_gpu_sector_engine_typed<float>(object, leases);
}
ldpc::gpu::SectorDecoderT<double>* window_gpu_sector_engine_f64(
    nb::handle object, std::vector<CudaWindowLease>& leases) {
    return window_gpu_sector_engine_typed<double>(object, leases);
}
} // namespace ldpc_py
#endif

namespace {

using ByteMatrix = nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<2>>;
using ByteVector = nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<1>>;
using IntVector = nb::ndarray<nb::numpy, int, nb::ndim<1>>;
using DoubleVector = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

constexpr const char* sector_model_doc = R"doc(
Compile immutable parent identities, sector projections and local graph plans.

Parameters
----------
detector_count, observable_count : int
    Number of detectors and observables.
detector_sector : sequence of int
    One binary label per detector. The built-in schemas put X checks in sector 0.
parent_det_ptr, parent_det_ind, parent_obs_ptr, parent_obs_ind : sequence of int
    CSR supports of independent parent mechanisms. Duplicates fold by XOR.
probabilities : sequence of float
    Finite parent probabilities in [0, 1]. Deterministic offsets are kept.
decomposition : {'compact', 'parent'}, optional
    Group equal projections or keep one local variable per projected parent.
max_bicliques, max_row_xors : int, optional
    Limit on exact edge-saving rewrites per sector. Both default to 0.
rewrite_candidate_budget, min_edge_saving : int, optional
    Preparation work limit and minimum edge reduction, default 16384 and 1.
logical_sector : {-2, -1, 0, 1}, optional
    Sector supporting the enclosing model's observables in a window.
    Values 0 and 1 identify that sector. Use -2 for support split across
    sectors and -1 (default) to infer support from this model's parents.

Notes
-----
Use ``ldpc.sector.SectorModel.from_dem`` or ``from_circuit`` to build
the model. Graph rewrites preserve the physical model and can change
approximate BP decisions.
)doc";

// Parameter descriptions shared by the CPU and CUDA sector decoders.
constexpr const char* kSectorPathSelectionDoc = R"doc(correction_limit : int, optional
    When set to K in 1..ensemble_size (default 0, off), stop the shot at the
    earliest checkpoint where K paths have converged (each at the first
    stoppable checkpoint after its first proof). Paths converging by then
    compete on cost and later paths stop. Requires stop_at_first_valid=True
    (implied at passes=2) and stop_at_first_valid_path=False, and cannot be
    used with per-path visit records. Any path that finishes without a proof
    is repaired as it ends, as in cost selection, unless K paths have decided
    the shot.
member_cutoff : {'complete_round', 'arrival'}, optional
    Selects candidate paths when correction_limit = K. 'complete_round' uses
    the deterministic checkpoint rule above and is the CPU default. 'arrival'
    admits the first K paths that find a proof, and any path that runs to its
    end before then is repaired and competes with them. On CUDA, 'arrival' is
    the default when correction_limit > 0. The CPU tiled route (batches, and a
    single shot on one worker) and CUDA admit paths deterministically in path
    order regardless of finish order. At K = 1, if no earlier path's repair
    wins, this matches stop_at_first_valid_path=True. On the CPU path team (a
    single shot on several workers) admission follows real-time finish order,
    so a raced shot's result can differ between identical calls. Once K paths
    are admitted, every other path stops at its next visit boundary without
    repair. If no path converges on a shot, or K = ensemble_size, the result
    matches 'complete_round'. Has no effect without correction_limit.
    counters['arrival_shots'] counts shots raced by the CPU path team.
)doc";
constexpr const char* kSectorIntervisitRepairDoc = R"doc(intervisit_repair : {'off', 'every_visit'}, optional
    With ``'off'`` (default), repair runs at the end. With ``'every_visit'``,
    a failed local visit tries projected LSD-0 or OSD-0 before publication.
    A successful repair supplies hard decisions for the checkpoint proof
    and early stopping until the next visit. BP messages, posteriors and
    cross-sector publications are unchanged. Multiple paths
    require ``stop_at_first_valid_path=False``. With ``stop_at_first_valid=True``,
    an early repair can end the search before a cheaper candidate appears.
)doc";
constexpr const char* kSectorFailureRowsDoc = R"doc(failure_aggregate : {'both', 'first_two', 'combined'}, optional
    When first-valid selection finds no proof across multiple paths,
    ``'first_two'`` uses the mean of the L2-normalised rows from paths 0
    and 1. ``'combined'`` forms the SECS row from all paths' local posteriors
    (selected by llr_history).
    The default ``'both'`` keeps the cheaper candidate from the two
    projected repairs. Cost selection and ``correction_limit`` use per-path
    repair and require the default setting.
)doc";

// Cross-sector exchange options shared by the CPU and CUDA sector decoders.
constexpr const char* kSectorExchangeDoc = R"doc(prior_policy : {'feedback', 'fixed_marginals', 'hard_reweight'}, optional
    'feedback' (default) consumes cross-sector publications. 'fixed_marginals'
    consumes none. 'hard_reweight' exchanges certified hard rows. A consuming
    visit uses the path's initial marginal lowered by the opposite sector's
    certified group row, and visits do not publish. Hard paths require
    passes > 2 and the exact interface (plus floating local state on CUDA),
    and cannot use per-path visit records or intervisit repair.
hard_reweight_weight : float, optional
    Blend weight in (0, 1] for hard-path targets, default 0.75.
path_prior_policies, path_interface_rules : sequence of str, optional
    One prior policy ('feedback' or 'hard_reweight') and one interface rule
    ('exact' or 'minsum') per complete path, to mix soft and hard paths. An
    empty list uses the scalar option for every path. Every path uses warm,
    and hard paths use hard_reweight_weight. Reported in options.
llr_history : {'final', 'round_minimum'}, optional
    Posteriors read by sector repair. 'final' (default) uses each visit's last
    local posterior, and 'round_minimum' uses the signed per-column minimum
    over the visit's completed BP iterations. On CUDA, floating local state
    records it only for per-path repair, while soft integer paths record it in
    their codes for either repair.
)doc";

// Document path_axes for both the CPU and CUDA sector decoders.
constexpr const char* kSectorPathAxesDoc = R"doc(path_axes : sequence of {'horizontal', 'vertical'}, optional
    One local schedule axis per complete path, shared by both sectors and
    every visit. When empty (default), every path uses axis. Orders are built
    per axis, and each path uses its rank among paths on the same axis. A
    uniform list gives the same iteration as the shared axis. Conflicts with
    axis='vertical' or 'flooding', explicit orders or axes, and per-path visit
    records.
)doc";

constexpr const char* kSectorIterationsDoc = R"doc(passes : int, optional
    Planned sector visits per path, default 3. The first two passes
    use independent marginal priors. Each later pass can use the
    preceding result from the opposite sector.
iterations_per_pass : sequence of int, optional
    One positive BP iteration limit per pass, shared across paths.
    Vibe passes [1, 2, 4], or [1, 2, 4, 2] with passes=4 when the observables
    are split across two populated sectors. The native default is empty.
iterations_per_sector : int, optional
    When iterations_per_pass is empty, split this total across each sector's
    visits, assigning the remainder to earlier visits. The native
    default of 5 gives [3, 5, 2] for three passes.
)doc";

const std::string sector_decoder_doc = std::string(R"doc(

Parameters
----------
model : _SectorModel
    Shared immutable prepared model. Each decoder owns its mutable workspaces.
layered : bool, optional
    Use deterministic colour-block path orders, default False. This changes
    inference. Path 0 uses the lead block order, later even paths permute the
    blocks, and each odd path runs its even partner's blocks backwards. The
    requested path count does not guarantee distinct trajectories.
)doc") + kSectorIterationsDoc + R"doc(direction : {'logical_support', 'sector_0_first', 'sector_1_first', 'alternate'}, optional
    The default ends on the sector supporting the logicals when unambiguous,
    else runs and reads back 'sector_0_first'. 'logical_support' given by name
    refuses observables that factor through neither sector.
stop_at_first_valid : bool, optional
    End a path at the first permitted checkpoint with a proof, default False.
)doc" + kSectorPathSelectionDoc + R"doc(min_feedback_visits : int, optional
    Consuming visits required before early stopping, default 0. Proofs found
    earlier remain candidates. pass_plan() exposes the consumed generations.
    Has no effect unless a path can stop early (stop_at_first_valid or
    correction_limit).
path_message_precisions : sequence of {'float', 'i16', 'i8'}, optional
    Local storage for each complete path, fixed across both sectors and all
    visits. An empty list uses message_precision. 'float' uses this decoder's
    scalar precision, which interfaces and repair also use for every path.
path_message_frac_bits : sequence of int, optional
    Fractional bits per path. When empty, paths using the decoder's store keep
    its scale and other paths use their format's default (6 for i16, 1 for i8).
    Reported in options. Explicit float entries must be 0, i16 5..8, i8 0..3.
)doc" + kSectorIntervisitRepairDoc + R"doc(path_min_sum_normalizations : sequence of float, optional
    Per-path min-sum alpha in (0, 1] in this owner's scalar precision, fixed
    across both sectors and all visits. Empty inherits min_sum_normalization.
)doc" + kSectorFailureRowsDoc + kSectorExchangeDoc + kSectorPathAxesDoc + R"doc(bits_per_step, candidate_tie_shift : optional
    LSD-0 options for every LSD solver the decoder builds (sector repair and
    the full_lsd fallback). Default to 1 and 0. Non-default values require an
    LSD solver.
repair_prior_residual : bool, optional
    For i16 local state with projected sector_lsd or sector_osd repair only.
    Add the consuming visit's float prior minus its dequantised code to each
    dequantised local posterior before ordering columns. Changes inference.
    Default False.
refinement : int, optional
    Maximum nullspace witnesses kept per cluster in sector LSD refinement
    after LSD-0, scored by the sector's group priors. Default 0 (LSD-0 only).
    Must be in [0, 4096] on the CPU or [0, 1024] on CUDA. Changes inference
    and requires repair='sector_lsd'. Above 0, counters include the seven
    lsd_refine_* counts and three by-sector pairs
    (lsd_refine_solves_by_sector, lsd_refine_witnesses_by_sector,
    lsd_refine_moves_by_sector). At 0 they are omitted.
message_precision : {'float', 'i16', 'i8'}, optional
    Local message storage, default 'float'.
message_frac_bits : int, optional
    Fractional bits for integer messages, 5..8 for i16 and 0..3 for i8.
    Defaults to 6 for i16, 1 for i8, and 6 (the only accepted value) for
    float.
proof : {'syndrome', 'logical_sector'}, optional
    Selects what a proof certifies. 'syndrome' (default) requires all
    original detectors. 'logical_sector' also accepts a proof of the single
    sector that the observables factor through, ranked after proofs of all
    detectors. It stops paths and publishes logical predictions, and candidate
    repair runs only on that sector. Hard reweighting can still solve the
    other sector to certify decisions for exchange. 'logical_sector' cannot be
    used with passes=2, fixed marginals, path_visit_options, a fallback, or a
    model not certified by the algebraic test to factor through one sector.
ensemble_size : int, optional
    Complete paths per shot, default 1 here. ``ldpc.sector.SectorDecoder``
    passes 8.
stop_at_first_valid_path : bool, optional
    Publish the first path in path order that proves the shot. Default True
    here. ``ldpc.sector.SectorDecoder`` passes False to select by cost.
seed : int, optional
    Unsigned 64-bit seed for generated path orders.
layered_colouring : SerialEnsembleColouring or str, optional
    Colouring for layered orders. Requires layered=True.
axis : {'horizontal', 'vertical', 'flooding'}, optional
    Local schedule for every path, default 'horizontal'.
interface_rule : {'exact', 'minsum'}, optional
    Cross-sector publication rule, default 'exact'.
warm : bool, optional
    Keep a sector's messages between visits, default True. False restarts
    each visit from its prior.
local_check_interval : int, optional
    BP iterations between local syndrome checks, default 1. Set 0 to run all
    iterations of each visit.
llr_cap, min_sum_offset, min_sum_normalization, min_sum_clamp : float, optional
    Magnitude cap on priors and messages, and local min-sum parameters.
    Defaults are 30, 0, 1 and 0. A zero clamp leaves llr_cap as the only cap.
repair : {'sector_lsd', 'sector_osd', 'none'}, optional
    Repair method for locally unsatisfied sectors, default 'sector_lsd'.
fallback : {'none', 'full_lsd', 'full_osd'}, optional
    Whole-matrix solve after a failed sector repair, default 'none'.
backend : str, optional
    CPU ISA cap, default 'auto'.
force_lane_width : int, optional
    Shots decoded side by side, default 0 (chosen by the host).
path_refill : bool, optional
    Compact unproven shots in a batch after each complete path, default
    False. Requires stop_at_first_valid_path=True.
explicit_orders, explicit_axes, path_visit_options : sequence, optional
    Explicit orders, axes and visit plans per path. Generated when empty
    (default).

**kwargs
    Unknown keyword arguments raise ValueError naming ``SectorDecoder``.

Notes
-----
See ``docs/sector_passing.md`` for the recurrence and Vibe's settings.
The ``options`` property and ``pass_plan()`` report the resolved settings
and visit budgets. An unresolved route means decoding failed.
)doc";

[[noreturn]] void value_error(const std::string& message) {
    throw nb::value_error(message.c_str());
}

ldpc::axis_layering::LayerBalance parse_layer_balance(const std::string& value) {
    using Balance = ldpc::axis_layering::LayerBalance;
    if (value == "none") return Balance::None;
    if (value == "nodes") return Balance::Nodes;
    if (value == "degree") return Balance::Degree;
    value_error("layer_balance must be none, nodes or degree");
}

ByteVector bytes_vector(const std::vector<std::uint8_t>& v) {
    return ldpc_py::copy_output<std::uint8_t, ByteVector>(v);
}
IntVector int_vector(const std::vector<int>& v) { return ldpc_py::copy_output<int, IntVector>(v); }
DoubleVector double_vector(const std::vector<double>& v) {
    return ldpc_py::copy_output<double, DoubleVector>(v);
}

// Read an integer sequence, copying a contiguous int64 array directly.
std::vector<int> to_int_vector(const nb::object& obj, const char* name) {
    nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> array;
    if (nb::try_cast(ldpc_py::readable(obj), array, false)) {
        const std::span<const std::int64_t> values(array.data(), array.size());
        if (std::ranges::all_of(values, [](std::int64_t value) { return value == static_cast<int>(value); }))
            return {values.begin(), values.end()};
    }
    try {
        return nb::cast<std::vector<int>>(obj);
    } catch (const nb::cast_error&) {
        value_error(std::string(name) + " must be a sequence of integers");
    }
}
std::vector<std::uint8_t> to_byte_vector(const nb::object& obj, const char* name) {
    std::vector<int> ints = to_int_vector(obj, name);
    std::vector<std::uint8_t> out(ints.size());
    for (std::size_t i = 0; i < ints.size(); ++i) {
        if (ints[i] < 0 || ints[i] > 255) value_error(std::string(name) + " entries must be bytes");
        out[i] = static_cast<std::uint8_t>(ints[i]);
    }
    return out;
}

std::vector<std::uint8_t> to_binary_vector(const nb::object& obj, const char* name) {
    auto out = to_byte_vector(obj, name);
    for (std::uint8_t value : out)
        if (value > 1U) value_error(std::string(name) + " entries must be binary");
    return out;
}

// Read one syndrome (`dimensions` == 1) or a batch (2), or raise ValueError.
ldpc_py::SyndromeInput read_syndromes(const nb::object& given, int dimensions, std::size_t detectors) {
    static constexpr const char *one = "syndrome must be a 1-dimensional binary array",
                                *batch = "syndromes must be a 2-dimensional binary array";
    static constexpr ldpc_py::SyndromeWords words[2] = {
        {one, "syndrome must have an integer or boolean dtype", one,
         "syndrome length does not match the model's detector count"},
        {batch, "syndromes must have an integer or boolean dtype", batch,
         "syndromes width does not match the model's detector count"}};
    return ldpc_py::read_syndromes(given, dimensions, detectors, words[dimensions - 1]);
}

// Hold a batch call's input and output rows, with one byte per detector
// (read_syndromes) or one bit per detector when `bit_packed` is set.
struct SectorBatch {
    ldpc_py::SyndromeInput bytes;
    ldpc_py::PackedRows packed;
    ldpc::detail::SyndromeRowsView in;
    ldpc_py::OutputBuf<std::uint8_t> out, routes;
    std::size_t row_bytes = 0;

    void read(const nb::object& syndromes, std::size_t detectors, std::size_t width, bool bit_packed) {
        if (bit_packed) {
            packed = ldpc_py::read_packed_rows(syndromes, detectors);
            in = {packed.data, packed.stride, packed.shots, detectors};
        } else {
            bytes = read_syndromes(syndromes, 2, detectors);
            in = ldpc::detail::make_syndrome_rows(bytes.shots ? bytes.data : nullptr, detectors, bytes.shots, detectors);
        }
        row_bytes = bit_packed ? (width + 7) / 8 : width;
        out = ldpc_py::alloc_output<std::uint8_t>(in.shots * row_bytes);
        routes = ldpc_py::alloc_output<std::uint8_t>(in.shots);
    }
    // `width` counts values per row, even when packed.
    ldpc::detail::MutableRowsView view(std::size_t width) {
        return {in.shots && width ? out.get() : nullptr, row_bytes, in.shots, width};
    }
    nb::tuple adopt() {
        return nb::make_tuple(ldpc_py::adopt_block<std::uint8_t, ByteMatrix>(std::move(out), {in.shots, row_bytes}),
                              ldpc_py::adopt_block<std::uint8_t, ByteVector>(std::move(routes), {in.shots}));
    }
};

const char* route_name(ldpc::SectorRoute r) {
    switch (r) {
        case ldpc::SectorRoute::ZeroSyndrome: return "zero_syndrome";
        case ldpc::SectorRoute::Threshold: return "threshold";
        case ldpc::SectorRoute::Lift: return "lift";
        case ldpc::SectorRoute::SectorRepair: return "sector_repair";
        case ldpc::SectorRoute::FullFallback: return "full_fallback";
        case ldpc::SectorRoute::Unresolved: return "unresolved";
    }
    return "unknown";
}

// Omitting direction selects 'logical_support', falling back to
// 'sector_0_first' unless exactly one sector supports the observables.
// Explicit 'logical_support' fails if they factor through neither sector.
std::string direction_name(const nb::object& direction) {
    if (direction.is_none()) return "logical_support";
    if (!nb::isinstance<nb::str>(direction))
        value_error("direction must be 'logical_support', 'sector_0_first', 'sector_1_first' or 'alternate'");
    return nb::cast<std::string>(direction);
}
template <typename T>
void resolve_logical_support(const ldpc::SectorModel& model, const nb::object& direction, ldpc::SectorOptions<T>& o) {
    if (o.direction != ldpc::SectorDirection::LogicalSupport) return;
    const auto support = ldpc::SectorPassPlan::logical_support(model);
    if (direction.is_none()) {
        if (support.inferred() < 0) o.direction = ldpc::SectorDirection::XFirst;
    } else if (support.nonempty && !support.sector[0] && !support.sector[1]) {
        value_error("direction='logical_support' requires the observables to factor through one sector; "
                    "pass direction='sector_0_first' or 'sector_1_first'");
    }
}

// Ellipsis distinguishes an omitted generator keyword from an explicit default.
// Explicit orders conflict with any generation keyword, even one set to its default.
template <typename T>
void parse_schedule_source(ldpc::SectorOptions<T>& o, const nb::object& passes, const nb::object& seed,
                           const nb::object& layered, const nb::object& layered_colouring,
                           const std::vector<std::vector<int>>& explicit_orders) {
    try {
        if (!passes.is_none()) o.passes = nb::cast<int>(passes);
    } catch (const nb::cast_error&) {
        value_error("passes must be an integer");
    }
    if (!explicit_orders.empty() &&
        (seed.ptr() != Py_Ellipsis || layered.ptr() != Py_Ellipsis || layered_colouring.ptr() != Py_Ellipsis))
        value_error("explicit orders conflict with seed/layer generation sources");
    if (seed.is_none()) throw nb::type_error("seed must be an unsigned integer");
    if (layered.is_none()) throw nb::type_error("layered must be boolean");
    if (seed.ptr() != Py_Ellipsis) o.seed = nb::cast<std::uint64_t>(seed);
    if (layered.ptr() != Py_Ellipsis) o.layered = nb::cast<bool>(layered);
}

template <typename T>
void parse_options(ldpc::SectorOptions<T>& o, int iterations_per_sector, int local_check_interval,
                   bool stop_at_first_valid, int min_feedback_visits, int paths,
                   bool stop_at_first_valid_path, const std::string& axis, const std::string& direction,
                   const std::string& interface_rule, bool warm, double llr_cap, double min_sum_offset,
                   double min_sum_normalization, double min_sum_clamp, const std::string& repair,
                   const std::string& failure_aggregate, const std::string& fallback,
                   const std::string& backend, int force_lane_width, const std::string& node_lane_mode) {
    o.iterations_per_sector = iterations_per_sector;
    o.local_check_interval = local_check_interval;
    o.stop_at_first_valid = stop_at_first_valid;
    o.min_feedback_visits = min_feedback_visits;
    o.paths = paths;
    o.stop_at_first_valid_path = stop_at_first_valid_path;
    if (axis == "horizontal") o.axis = ldpc::SectorAxis::Horizontal;
    else if (axis == "vertical") o.axis = ldpc::SectorAxis::Vertical;
    else if (axis == "flooding") o.axis = ldpc::SectorAxis::Flooding;
    else value_error("axis must be 'horizontal', 'vertical' or 'flooding'");
    if (direction == "sector_0_first") o.direction = ldpc::SectorDirection::XFirst;
    else if (direction == "sector_1_first") o.direction = ldpc::SectorDirection::ZFirst;
    else if (direction == "alternate") o.direction = ldpc::SectorDirection::Alternate;
    else if (direction == "logical_support") o.direction = ldpc::SectorDirection::LogicalSupport;
    else value_error("direction must be 'logical_support', 'sector_0_first', 'sector_1_first' or 'alternate'");
    if (interface_rule == "exact") o.interface_rule = ldpc::SectorInterfaceRule::Exact;
    else if (interface_rule == "minsum") o.interface_rule = ldpc::SectorInterfaceRule::MinSum;
    else value_error("interface_rule must be 'exact' or 'minsum'");
    o.warm = warm;
    // Check bounds in double before narrowing to T. Reject finite values
    // outside T's range or nonzero values that underflow to zero, and leave
    // non-finite values to the shared validator.
    const auto narrow = [](double value, const char* name) {
        if (std::isfinite(value) && std::fabs(value) > static_cast<double>(std::numeric_limits<T>::max()))
            value_error(std::string(name) + " is outside the decoder precision's range");
        const T narrowed = static_cast<T>(value);
        if (value != 0.0 && narrowed == T(0))
            value_error(std::string(name) + " narrows to zero at the decoder precision");
        return narrowed;
    };
    o.llr_cap = narrow(llr_cap, "llr_cap");
    o.min_sum_offset = narrow(min_sum_offset, "min_sum_offset");
    o.min_sum_normalization = narrow(min_sum_normalization, "min_sum_normalization");
    o.min_sum_clamp = narrow(min_sum_clamp, "min_sum_clamp");
    if (repair == "none") o.repair = ldpc::SectorRepair::None;
    else if (repair == "sector_lsd") o.repair = ldpc::SectorRepair::SectorLsd;
    else if (repair == "sector_osd") o.repair = ldpc::SectorRepair::SectorOsd;
    else value_error("repair must be 'none', 'sector_lsd' or 'sector_osd'");
    if (failure_aggregate == "first_two") o.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::FirstTwo;
    else if (failure_aggregate == "combined") o.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::Combined;
    else if (failure_aggregate == "both") o.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::Both;
    else value_error("failure_aggregate must be 'first_two', 'combined' or 'both'");
    if (fallback == "none") o.fallback = ldpc::SectorFallback::None;
    else if (fallback == "full_lsd") o.fallback = ldpc::SectorFallback::FullLsd;
    else if (fallback == "full_osd") o.fallback = ldpc::SectorFallback::FullOsd;
    else value_error("fallback must be 'none', 'full_lsd' or 'full_osd'");
    bool forced = false;
    ldpc::runtime::CpuSimdBackend cap = ldpc::runtime::CpuSimdBackend::Avx512;
    if (!ldpc::runtime::parse_backend_request(backend.c_str(), forced, cap)) {
        value_error("backend must be 'auto', 'scalar', 'neon', 'avx2' or 'avx512'");
    }
    o.backend_cap = forced ? cap : ldpc::runtime::CpuSimdBackend::Avx512;
    o.backend_forced = forced;
    o.force_lane_width = force_lane_width;
    if (node_lane_mode == "off") o.node_lane_mode = ldpc::SectorNodeLaneMode::Off;
    else if (node_lane_mode == "force") o.node_lane_mode = ldpc::SectorNodeLaneMode::Force;
    else value_error("node_lane_mode must be 'off' or 'force'");
    // Defer validation until local storage, axes and per-path options are
    // attached, as global defaults need not match per-path settings. Both
    // callers run native preparation checks before allocating.
}

ldpc::SerialEnsembleMessagePrecision parse_message_precision(const std::string& precision,
                                                     bool per_path) {
    if (precision == "float") return ldpc::SerialEnsembleMessagePrecision::Float;
    if (precision == "i16") return ldpc::SerialEnsembleMessagePrecision::Int16;
    if (precision == "i8") return ldpc::SerialEnsembleMessagePrecision::Int8;
    value_error(per_path ? "path_message_precisions entries must be 'float', 'i16' or 'i8'"
                         : "message_precision must be 'float', 'i16' or 'i8'");
}

const char* message_precision_name(ldpc::SerialEnsembleMessagePrecision precision) {
    switch (precision) {
        case ldpc::SerialEnsembleMessagePrecision::Float: return "float";
        case ldpc::SerialEnsembleMessagePrecision::Int16: return "i16";
        case ldpc::SerialEnsembleMessagePrecision::Int8: return "i8";
    }
    value_error("unknown sector message precision");
}

template <typename T>
void parse_intervisit_options(ldpc::SectorOptions<T>& options, const std::string& policy) {
    if (policy == "off") options.intervisit_repair = ldpc::SectorIntervisitRepair::Off;
    else if (policy == "every_visit") options.intervisit_repair = ldpc::SectorIntervisitRepair::EveryVisit;
    else value_error("intervisit_repair must be 'off' or 'every_visit'");
}

template <typename T>
void parse_proof(ldpc::SectorOptions<T>& options, const std::string& proof) {
    if (proof == "logical_sector") options.proof = ldpc::SectorProof::LogicalSector;
    else if (proof != "syndrome") value_error("proof must be 'syndrome' or 'logical_sector'");
}

// Bind `path_quantization`, returning each path's integer quantisation record
// or None for float paths. `quantization` reports the decoder's scalar store.
template <typename T, class Class>
void bind_path_quantization(Class& cls) {
    using Owner = typename Class::Type;
    cls.def_prop_ro("path_quantization", [](const Owner& self) {
        const auto& options = self.options();
        nb::list records;
        ldpc_py::OwnerCall(&self).held([&] {  // lock against update_llrs
            for (int path = 0; path < options.paths; ++path) {
                const auto store = ldpc::sector_detail::sector_path_report_options(options, path);
                records.append(store.message_precision == ldpc::SerialEnsembleMessagePrecision::Float ? nb::none() :
                    nb::object(ldpc_py::quantization_readback::report_dict(
                        ldpc::sector_detail::make_sector_quantization_report<T>(self.model(), store))));
            }
        });
        return nb::tuple(records);
    }, nb::for_getter(nb::sig("def path_quantization(self, /) -> tuple[dict | None, ...]")),
    "One quantisation record per path, or None for floating-point paths.");
}

// Reject unknown keyword arguments with an error naming SectorDecoder.
inline void refuse_unknown_keywords(const nb::kwargs& extra) {
    for (auto [key, value] : extra) {
        const auto name = nb::cast<std::string>(key);
        value_error("SectorDecoder got an unexpected keyword argument '" + name + "'");
    }
}

// `commit_columns` (`_commit_columns`, one byte per column) marks a window's
// committed columns so cost-selected paths can stop early by vote
// (SectorOptions::commit_votes). Empty bytes enable vote stopping outside
// windows (ldpc.Vibe). Tests set the vote count with `commit_votes` (0 runs all
// paths).
template <typename T>
void parse_commit_columns(ldpc::SectorOptions<T>& o, nb::kwargs& extra) {
    if (extra.contains("commit_columns")) {
        const auto columns = nb::cast<nb::bytes>(extra["commit_columns"]);
        const auto* const first = static_cast<const std::uint8_t*>(columns.data());
        o.commit_columns.assign(first, first + columns.size());
        nb::del(extra["commit_columns"]);
        if (ldpc::votes_on_commits(o)) o.commit_votes = ldpc::kCommitVotes;
    }
    if (extra.contains("commit_votes")) {
        o.commit_votes = nb::cast<int>(extra["commit_votes"]);
        nb::del(extra["commit_votes"]);
    }
}

// Read the enclosing model that certifies a marked window model's proof sector
// (SectorOptions::window_proof_model, Python `_window_proof_model`). It is
// consumed at construction. A direct decoder on a marked model requires it too
// and rejects standalone calls, while the window certifies its scope on the
// enclosing model.
template <typename T>
void parse_window_proof_model(ldpc::SectorOptions<T>& o, nb::kwargs& extra) {
    if (!extra.contains("window_proof_model")) return;
    o.window_proof_model = nb::cast<std::shared_ptr<const ldpc::SectorModel>>(extra["window_proof_model"]);
    nb::del(extra["window_proof_model"]);
}

// When `fractional_bits` is omitted, store the precision default from
// sector_default_frac_bits (6 for i16, 1 for i8, 6 for float) so `options`
// reports the active value. C++ callers leaving the sentinel value get the
// same default from sector_message_frac_bits.
template <typename T>
void parse_local_options(ldpc::SectorOptions<T>& o, const std::string& precision,
                         std::optional<int> fractional_bits, const std::string& prior_policy,
                         bool path_refill,
                         const std::vector<std::string>& path_message_precisions,
                         const std::vector<int>& path_message_frac_bits,
                         const std::vector<T>& path_min_sum_normalizations) {
    o.path_refill = path_refill;
    o.message_precision = parse_message_precision(precision, false);
    o.message_frac_bits = fractional_bits ? *fractional_bits
                                          : ldpc::sector_default_frac_bits(o.message_precision);
    o.path_message_precisions.reserve(path_message_precisions.size());
    for (const auto& path_precision : path_message_precisions)
        o.path_message_precisions.push_back(parse_message_precision(path_precision, true));
    o.path_message_frac_bits = path_message_frac_bits;
    o.path_min_sum_normalizations = path_min_sum_normalizations;
    if (prior_policy == "feedback") o.prior_policy = ldpc::SectorPriorPolicy::Feedback;
    else if (prior_policy == "fixed_marginals") o.prior_policy = ldpc::SectorPriorPolicy::FixedMarginals;
    else if (prior_policy == "hard_reweight") o.prior_policy = ldpc::SectorPriorPolicy::HardReweight;
    else value_error("prior_policy must be 'feedback', 'fixed_marginals' or 'hard_reweight'");
}

// Parse cross-sector exchange options after prior_policy, interface_rule and
// warm. Sets hard_reweight_weight, llr_history (the BP decoders' keyword
// name), and one path_exchanges entry per path using the scalar warm setting
// and applying the weight only to hard paths. Native code validates
// combinations.
template <typename T>
void parse_exchange_options(ldpc::SectorOptions<T>& o, double hard_reweight_weight,
                            const std::vector<std::string>& path_prior_policies,
                            const std::vector<std::string>& path_interface_rules,
                            const std::string& llr_history) {
    o.hard_reweight_weight = hard_reweight_weight;
    if (llr_history == "round_minimum") o.llr_history = ldpc::LlrHistoryMode::RoundMinimum;
    else if (llr_history != "final") value_error("llr_history must be 'final' or 'round_minimum'");
    if (path_prior_policies.empty() && path_interface_rules.empty()) return;
    for (const auto* list : {&path_prior_policies, &path_interface_rules})
        if (!list->empty() && list->size() != static_cast<std::size_t>(o.paths))
            value_error("path_prior_policies and path_interface_rules require one entry per path");
    for (int path = 0; path < o.paths; ++path) {
        ldpc::SectorPathExchange e{o.prior_policy, o.interface_rule, o.warm, 0.75};
        if (!path_prior_policies.empty()) {
            const auto& name = path_prior_policies[static_cast<std::size_t>(path)];
            if (name == "feedback") e.policy = ldpc::SectorPriorPolicy::Feedback;
            else if (name == "hard_reweight") e.policy = ldpc::SectorPriorPolicy::HardReweight;
            else value_error("path_prior_policies entries must be 'feedback' or 'hard_reweight'");
        }
        if (!path_interface_rules.empty()) {
            const auto& name = path_interface_rules[static_cast<std::size_t>(path)];
            if (name == "exact") e.rule = ldpc::SectorInterfaceRule::Exact;
            else if (name == "minsum") e.rule = ldpc::SectorInterfaceRule::MinSum;
            else value_error("path_interface_rules entries must be 'exact' or 'minsum'");
        }
        if (e.policy == ldpc::SectorPriorPolicy::HardReweight) e.hard_reweight_weight = hard_reweight_weight;
        o.path_exchanges.push_back(e);
    }
}

template <typename T>
void parse_visit_options(ldpc::SectorOptions<T>& o, const nb::object& layered_colouring,
                         const std::vector<std::vector<int>>& explicit_orders,
                         const std::vector<int>& explicit_axes, const std::vector<std::vector<int>>& path_visit_options,
                         const std::vector<int>& iterations_per_pass, int correction_limit) {
    if (layered_colouring.ptr() != Py_Ellipsis)
        o.layered_colouring.strategy = nb::cast<ldpc::SerialEnsembleColouring>(layered_colouring);
    o.explicit_orders = explicit_orders;
    for (int value : explicit_axes) {
        if (value < 0 || value > 1) value_error("explicit axis must be 0 or 1");
        o.explicit_axes.push_back(value == 0 ? ldpc::SectorAxis::Horizontal : ldpc::SectorAxis::Vertical);
    }
    o.path_visit_options = path_visit_options;
    o.iterations_per_pass = iterations_per_pass;
    o.correction_limit = correction_limit;
}

// Parse path_axes. Native preparation validates its length and combinations.
template <typename T>
void parse_path_axes(ldpc::SectorOptions<T>& o, const std::vector<std::string>& path_axes) {
    for (const auto& name : path_axes) {
        if (name == "horizontal") o.path_axes.push_back(ldpc::SectorAxis::Horizontal);
        else if (name == "vertical") o.path_axes.push_back(ldpc::SectorAxis::Vertical);
        else if (name == "flooding")
            value_error("path_axes entries must be 'horizontal' or 'vertical': 'flooding' runs one path, "
                        "axis='flooding' with ensemble_size=1");
        else value_error("path_axes entries must be 'horizontal' or 'vertical'");
    }
}

// Parse terminal-repair options for CPU and CUDA sector decoders, including
// shared LSD settings and repair_prior_residual. Native code validates
// combinations.
template <typename T>
void parse_sector_repair_options(ldpc::SectorOptions<T>& o, int bits_per_step,
                                 int candidate_tie_shift, bool repair_prior_residual, int lsd_refine,
                                 int lsd_refine_max = ldpc::kLsdRefineMax) {
    o.lsd.bits_per_step = bits_per_step;
    o.lsd.candidate_tie_shift = candidate_tie_shift;
    o.lsd.lsd_refine = ldpc::checked_lsd_refine(lsd_refine, lsd_refine_max);
    o.repair_prior_residual = repair_prior_residual;
}

template <typename T>
nb::dict options_dict(const ldpc::SectorOptions<T>& o) {
    nb::dict d;
    d["passes"] = o.passes;
    d["message_precision"] = message_precision_name(o.message_precision);
    d["message_frac_bits"] = o.message_frac_bits;
    nb::list path_precisions;
    for (auto precision : o.path_message_precisions)
        path_precisions.append(nb::str(message_precision_name(precision)));
    d["path_message_precisions"] = std::move(path_precisions);
    // Resolve fractional bits for each path's storage format.
    std::vector<int> path_fractions = o.path_message_frac_bits;
    if (path_fractions.empty())
        for (std::size_t path = 0; path < o.path_message_precisions.size(); ++path)
            path_fractions.push_back(ldpc::sector_path_message_frac_bits(o, static_cast<int>(path)));
    d["path_message_frac_bits"] = path_fractions;
    d["path_min_sum_normalizations"] = o.path_min_sum_normalizations;
    d["prior_policy"] = o.prior_policy == ldpc::SectorPriorPolicy::Feedback ? "feedback"
                        : o.prior_policy == ldpc::SectorPriorPolicy::HardReweight ? "hard_reweight" : "fixed_marginals";
    d["hard_reweight_weight"] = o.hard_reweight_weight;
    nb::list path_policies, path_rules;
    for (const auto& e : o.path_exchanges) {
        path_policies.append(nb::str(e.policy == ldpc::SectorPriorPolicy::HardReweight ? "hard_reweight" : "feedback"));
        path_rules.append(nb::str(e.rule == ldpc::SectorInterfaceRule::Exact ? "exact" : "minsum"));
    }
    d["path_prior_policies"] = std::move(path_policies);
    d["path_interface_rules"] = std::move(path_rules);
    d["llr_history"] = o.llr_history == ldpc::LlrHistoryMode::RoundMinimum ? "round_minimum" : "final";
    d["path_refill"] = o.path_refill;
    d["iterations_per_sector"] = o.iterations_per_sector;
    d["iterations_per_pass"] = o.iterations_per_pass;
    d["local_check_interval"] = o.local_check_interval;
    d["stop_at_first_valid"] = o.stop_at_first_valid;
    d["min_feedback_visits"] = o.min_feedback_visits;
    d["ensemble_size"] = o.paths;
    d["proof"] = o.proof == ldpc::SectorProof::LogicalSector ? "logical_sector" : "syndrome";
    if (!o.explicit_orders.empty()) d["explicit_orders"] = o.explicit_orders;
    if (o.cuda_twin) d["cuda_twin"] = true;
    if (!o.joint_repair) d["joint_repair"] = false;
    if (o.window_proof_model) d["window_proof_model"] = o.window_proof_model;
    // Report the votes as commit_votes when commit_columns (kept internal) is
    // set, or as vote_lead otherwise.
    if (o.commit_votes) d[o.commit_columns.empty() ? "vote_lead" : "commit_votes"] = o.commit_votes;
    if (!o.explicit_axes.empty()) {
        std::vector<int> axes;
        for (auto axis : o.explicit_axes) axes.push_back(axis == ldpc::SectorAxis::Vertical ? 1 : 0);
        d["explicit_axes"] = axes;
    }
    if (!o.path_visit_options.empty()) d["path_visit_options"] = o.path_visit_options;
    if (o.explicit_orders.empty()) {
    d["layered"] = o.layered;
    d["layered_colouring"] = nb::cast(o.layered_colouring.strategy);
    }
    d["stop_at_first_valid_path"] = o.stop_at_first_valid_path;
    d["correction_limit"] = o.correction_limit;
    d["member_cutoff"] = ldpc_py::member_cutoff_name(o.arrival_cutoff);
    if (o.explicit_orders.empty()) d["seed"] = o.seed;
    d["axis"] = std::string(o.axis == ldpc::SectorAxis::Horizontal ? "horizontal"
                            : o.axis == ldpc::SectorAxis::Flooding ? "flooding" : "vertical");
    nb::list path_axes;
    for (auto axis : o.path_axes) path_axes.append(nb::str(axis == ldpc::SectorAxis::Vertical ? "vertical" : "horizontal"));
    d["path_axes"] = std::move(path_axes);
    d["direction"] = std::string(o.direction == ldpc::SectorDirection::XFirst ? "sector_0_first"
                                 : o.direction == ldpc::SectorDirection::ZFirst ? "sector_1_first"
                                 : o.direction == ldpc::SectorDirection::Alternate ? "alternate" : "logical_support");
    d["interface_rule"] = std::string(o.interface_rule == ldpc::SectorInterfaceRule::Exact ? "exact" : "minsum");
    // Exact-interface arithmetic for this precision.
    d["exact_math"] = ldpc::sector_exact_lane(o) ? "lane" : "double";
    d["warm"] = o.warm;
    d["llr_cap"] = static_cast<double>(o.llr_cap);
    d["min_sum_offset"] = static_cast<double>(o.min_sum_offset);
    d["min_sum_normalization"] = static_cast<double>(o.min_sum_normalization);
    d["min_sum_clamp"] = static_cast<double>(o.min_sum_clamp);
    d["repair"] = std::string(o.repair == ldpc::SectorRepair::None ? "none"
                              : o.repair == ldpc::SectorRepair::SectorLsd ? "sector_lsd" : "sector_osd");
    d["failure_aggregate"] = ldpc::ensemble_detail::failure_aggregate_name(o.failure_aggregate);
    d["intervisit_repair"] = o.intervisit_repair == ldpc::SectorIntervisitRepair::Off ? "off" : "every_visit";
    d["fallback"] = std::string(o.fallback == ldpc::SectorFallback::None ? "none"
                                : o.fallback == ldpc::SectorFallback::FullLsd ? "full_lsd" : "full_osd");
    d["bits_per_step"] = o.lsd.bits_per_step;
    d["candidate_tie_shift"] = o.lsd.candidate_tie_shift;
    d["refinement"] = o.lsd.lsd_refine;
    d["repair_prior_residual"] = o.repair_prior_residual;
    d["backend"] = std::string(o.backend_forced ? ldpc::runtime::backend_name(o.backend_cap) : "auto");
    d["force_lane_width"] = o.force_lane_width;
    d["node_lane_mode"] = o.node_lane_mode == ldpc::SectorNodeLaneMode::Force ? "force" : "off";
    return d;
}

template <typename T>
nb::dict counters_dict(const typename ldpc::SectorDecoder<T>::Counters& c, bool lsd_refine = false) {
    nb::dict d;
    d["shots"] = c.shots;
    d["zero_syndrome"] = c.zero_syndrome;
    d["threshold_valid"] = c.threshold_valid;
    d["lift_valid"] = c.lift_valid;
    d["sector_repairs"] = c.sector_repairs;
    d["sector_repairs_by_sector"] = nb::make_tuple(c.sector_repairs_by_sector[0], c.sector_repairs_by_sector[1]);
    d["checkpoint0_repairs"] = c.checkpoint0_repairs;
    d["joint_repairs"] = c.joint_repairs;
    d["sector_repair_valid"] = c.sector_repair_valid;
    d["repair_lift_infeasible"] = c.repair_lift_infeasible;
    d["full_fallbacks"] = c.full_fallbacks;
    d["full_fallback_valid"] = c.full_fallback_valid;
    d["sector_repair_routes"] = c.sector_repair_routes;
    d["full_fallback_routes"] = c.full_fallback_routes;
    d["unresolved"] = c.unresolved;
    d["path_refill_passes"] = c.path_refill_passes;
    d["paths_started"] = c.paths_started;
    d["paths_cancelled"] = c.paths_cancelled;
    d["auxiliary_repairs"] = c.auxiliary_repairs;
    d["auxiliary_repair_valid"] = c.auxiliary_repair_valid;
    d["arrival_shots"] = c.arrival_shots;
    d["paths_skipped"] = c.paths_skipped;
    d["paths_rederived"] = c.paths_rederived;
    d["checkpoints_run"] = c.checkpoints_run;
    d["passes_run"] = c.passes_run;
    d["feedback_visits"] = c.feedback_visits;
    d["local_visits"] = c.local_visits;
    d["iterations_executed"] = c.iterations_executed;
    d["local_edge_iterations"] = c.local_edge_iterations;
    d["reused_iterations"] = c.reused_iterations;
    d["reused_edge_iterations"] = c.reused_edge_iterations;
    d["active_lane_iterations"] = c.active_lane_iterations;
    d["interface_group_publications"] = c.interface_group_publications;
    d["hard_checks"] = c.hard_checks;
    d["candidates_proven"] = c.candidates_proven;
    d["tiles"] = c.tiles;
    d["workers_used"] = c.workers_used;
    d["lane_width"] = c.lane_width;
    d["kernel"] = std::string(c.kernel);
    d["path_capacity"] = ldpc_py::path_capacity_readback::path_capacity_dict(c.path_capacity);
    // Only when the terminal-pool budget reduced workers.
    if (c.team_narrowing.reason)
        d["team_narrowing"] = ldpc_py::team_narrowing_readback::team_narrowing_dict(c.team_narrowing);
    // Refinement counts exist only when refinement is enabled.
    if (lsd_refine) {
        d["lsd_refine_solves"] = c.lsd_refine_solves;
        d["lsd_refine_shots"] = c.lsd_refine_shots;
        d["lsd_refine_admissions"] = c.lsd_refine_admissions;
        d["lsd_refine_witnesses"] = c.lsd_refine_witnesses;
        d["lsd_refine_moves"] = c.lsd_refine_moves;
        d["lsd_refine_arena_full"] = c.lsd_refine_arena_full;
        d["lsd_refine_arena_full_shots"] = c.lsd_refine_arena_full_shots;
        d["lsd_refine_solves_by_sector"] = nb::make_tuple(c.lsd_refine_solves_by_sector[0],
                                                          c.lsd_refine_solves_by_sector[1]);
        d["lsd_refine_witnesses_by_sector"] = nb::make_tuple(c.lsd_refine_witnesses_by_sector[0],
                                                             c.lsd_refine_witnesses_by_sector[1]);
        d["lsd_refine_moves_by_sector"] = nb::make_tuple(c.lsd_refine_moves_by_sector[0],
                                                         c.lsd_refine_moves_by_sector[1]);
    }
    return d;
}

template <typename T>
nb::dict execution_descriptor(const ldpc::SectorModel& model,
        const ldpc::SectorOptions<T>& options,
        const std::string& kernel, std::size_t shots, std::size_t capacity,
        int device, int cooperative_threads, bool prefix) {
    const auto shape = ldpc::sector_detail::resolve_sector_execution(shots, capacity, options.paths, prefix);
    nb::dict out;
    out["configured_executor"] = kernel;
    out["effective_executor"] = device < 0 ? nb::none() : nb::cast(shots ? kernel : std::string("empty"));
    out["effective_executor_reason"] = device < 0
        ? "a call runs one shot alone, a thread team on one shot or several shots side by side; the counters say which"
        : "prepared fixed CUDA route for this shape; empty performs no launch";
    out["task_count_scope"] = device < 0
        ? "paths admitted for the shots; CPU launches, lanes and worker tasks are not counted"
        : "paths admitted for the shots on the device; achieved work and occupancy are not counted";
    out["executor_revision"] = "sector-execution-v2";
    out["admission_reason"] = "the executor of this decoder, with the settings it was given";
    out["device_id"] = device < 0 ? nb::none() : nb::cast(device);
    out["shots"] = shape.shots;
    out["chunk_capacity"] = shape.chunk_capacity;
    out["full_chunks"] = shape.full_chunks;
    out["tail_shots"] = shape.tail_shots;
    out["tasks_per_shot"] = shape.tasks_per_shot;
    out["full_chunk_tasks"] = shape.full_chunk_tasks;
    out["tail_tasks"] = shape.tail_tasks;
    out["cooperative_threads"] = cooperative_threads;
    out["ensemble_size"] = options.paths;
    out["ordered_prefix"] = prefix;
    out["detectors"] = model.detector_count();
    out["physical_columns"] = model.input_parent_count();
    out["observables"] = model.observable_count();
    out["local_rows"] = nb::make_tuple(model.local_graph(0).rows, model.local_graph(1).rows);
    out["local_columns"] = nb::make_tuple(model.local_graph(0).columns, model.local_graph(1).columns);
    out["local_edges"] = nb::make_tuple(model.local_graph(0).edge_count, model.local_graph(1).edge_count);
    out["repair_fraction"] = nb::none();
    out["repair_fraction_reason"] = "unknown before decoding";
    auto native_options = options_dict<T>(options);
    out["configured_wave_layout"] = native_options["node_lane_mode"];
    out["wave_layout"] = device < 0 ? nb::none() : nb::cast(std::string(
        options.node_lane_mode == ldpc::SectorNodeLaneMode::Force ? "forced_node_waves" :
        options.axis == ldpc::SectorAxis::Vertical ? "cached_column_waves" : "warp_row_updates"));
    // explicit_axes is path-major over (path, sector). path_axes is per path.
    if (!options.explicit_axes.empty()) {
        std::vector<std::string> axes;
        for (auto axis : options.explicit_axes) axes.push_back(axis == ldpc::SectorAxis::Vertical ? "vertical" : "horizontal");
        out["path_sector_axes"] = axes;
        if (device >= 0 && options.node_lane_mode != ldpc::SectorNodeLaneMode::Force)
            out["wave_layout"] = "warp_rows_and_cached_column_waves";
    }
    if (!options.path_axes.empty()) {
        std::vector<std::string> axes;
        bool rows = false, columns = false;
        for (auto axis : options.path_axes) {
            axes.push_back(axis == ldpc::SectorAxis::Vertical ? "vertical" : "horizontal");
            (axis == ldpc::SectorAxis::Vertical ? columns : rows) = true;
        }
        out["path_axes"] = axes;
        if (device >= 0 && options.node_lane_mode != ldpc::SectorNodeLaneMode::Force)
            out["wave_layout"] = rows && columns ? "warp_rows_and_cached_column_waves"
                : columns ? "cached_column_waves" : "warp_row_updates";
    }
    out["precision"] = options.message_precision == ldpc::SerialEnsembleMessagePrecision::Int16 ? "i16" :
        options.message_precision == ldpc::SerialEnsembleMessagePrecision::Int8 ? "i8" :
        std::is_same_v<T, double> ? "f64" : "f32";
    out["fractional_bits"] = options.message_precision == ldpc::SerialEnsembleMessagePrecision::Float
        ? nb::none() : nb::cast(options.message_frac_bits);
    out["numerical_policy"] = native_options;
    return out;
}

#if defined(LDPC_HAS_CUDA)
// Keep the Python object so None distinguishes an omitted width from an
// explicit cooperative_threads=32.
int launch_integer(nb::object value, const char* name, int omitted) {
    if (value.is_none()) return omitted;
    if (PyBool_Check(value.ptr()) ||
        nb::isinstance(value, nb::module_::import_("numpy").attr("bool_")) ||
        !PyIndex_Check(value.ptr()))
        value_error(std::string(name) + " must be an integer");
    auto index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
    if (!index.is_valid()) throw nb::python_error();
    int result;
    if (!nb::try_cast(index, result)) value_error(std::string(name) + " is out of range");
    return result;
}
// Row threshold on the larger local sector when width is omitted. Without
// node lanes, models at or above this size use 64 threads for all-vertical
// paths, 128 for all-horizontal float32 with float local state, and 32
// otherwise. Mixed-axis cohorts default to node lanes from this size up
// and run without them below it.
constexpr int kSectorWideVerticalRows = 100;
// With node lanes and no width keyword, models whose larger local sector has
// fewer rows than this run 32-thread tasks, while 1-shot calls still use 512
// threads. On an NVIDIA GeForce RTX 5090, 32-thread lanes decode batches
// faster than 128-thread lanes on models up to 48 rows (surface codes of
// distance 3 to 5 at a few rounds, superdense d3, surface d5 window inners)
// and slower on superdense d5 (54 rows). Above 32 rows, row count by itself
// does not separate the two.
constexpr int kSectorNarrowLaneRows = 32;

// Accept 'auto' (both zero), a positive byte count, or a float in (0, 1].
void parse_memory_budget(nb::handle value, ldpc::gpu::SectorExecution &execution) {
    const auto refuse = [] { value_error("memory_budget must be 'auto', a positive int of bytes or a float in (0, 1]"); };
    if (nb::isinstance<nb::str>(value)) {
        if (nb::cast<std::string>(value) != "auto") refuse();
    } else if (nb::isinstance<nb::bool_>(value)) {
        refuse();
    } else if (nb::isinstance<nb::int_>(value)) {
        if (!nb::try_cast(value, execution.memory_budget_bytes) || !execution.memory_budget_bytes) refuse();
    } else if (nb::isinstance<nb::float_>(value)) {
        execution.memory_budget_fraction = nb::cast<double>(value);
        if (!(execution.memory_budget_fraction > 0 && execution.memory_budget_fraction <= 1)) refuse();
    } else {
        refuse();
    }
}
nb::object memory_budget_value(const ldpc::gpu::SectorExecution &execution) {
    if (execution.memory_budget_bytes) return nb::cast(execution.memory_budget_bytes);
    if (execution.memory_budget_fraction) return nb::cast(execution.memory_budget_fraction);
    return nb::str("auto");
}
template <typename T>
nb::dict cuda_execution_descriptor(const ldpc::gpu::SectorDecoderT<T>& self,
        std::size_t shots, const std::string& entry) {
    if (entry != "batch" && entry != "single" && entry != "device")
        value_error("entry_point must be batch, single or device");
    if (entry == "single" && shots != 1)
        value_error("single entry_point requires shots=1");
    const auto& e = self.execution();
    if (entry == "device" && shots > e.chunk_shots)
        value_error("CUDA sector: device shots exceed chunk_shots");
    // Query launch settings for the first chunk (or a full chunk when shots
    // is 0), including path ordering and task thread count. Cost selection
    // and small launches run every path.
    const auto launch = shots ? std::min(shots, e.chunk_shots) : e.chunk_shots;
    auto out = execution_descriptor(self.model(), self.options(),
        self.kernel_name(), shots, e.chunk_shots, e.device_id, self.launch_task_threads(launch),
        self.ordered_prefix(launch));
    out["entry_point"] = entry;
    // Shots in the first launch, capped by the active chunk_shots limit.
    out["head.chunk_shots"] = std::min(shots, e.chunk_shots);
    out["configured_use_cuda_graph"] = e.use_cuda_graph;
    out["collect_statistics"] = e.collect_statistics;
    out["use_cuda_graph"] = shots != 0 && entry != "device" && e.use_cuda_graph;
    out["configured_stream_chunks"] = e.stream_chunks;
    out["stream_chunks"] = entry != "device" && e.stream_chunks && shots > e.chunk_shots;
    // Configured capacity. Per-call values live in counters["execution"].
    out["path_capacity"] = ldpc_py::path_capacity_readback::path_capacity_dict(self.path_capacity());
    out["transport_scope"] = entry == "device" ? "borrowed device buffers and caller stream; outer owner controls graph replay"
        : "host batch transport and sector-owned graph cache";
    return out;
}
#endif

// Capture validated options during `_quantization_report`. It installs a
// thread-local target and calls `_validate`, receiving the exact options
// that the decoder constructor would build.
template <typename T>
struct ValidatedOptionsCapture {
    static inline thread_local ldpc::SectorOptions<T>* target = nullptr;
};

constexpr const char* sector_quantization_report_doc =
    R"doc(Return the quantisation report for these settings without building a decoder.

Parameters
----------
model : _SectorModel
    Prepared sector model.
**kwargs
    Constructor keywords for this decoder, parsed and validated by
    ``_validate``. alpha0 comes from the constructor's initial-prior helper,
    using the same interface rule, ``llr_cap`` and ``prior_policy``.

Returns
-------
dict or None
    The ``quantization`` record (combined view and ``sectors``), or ``None``
    for float local state.)doc";

// Unary `+` converts the captureless lambda to a function pointer. Passing a
// null pointer runs only the preparation checks.
template <class Decoder, class... Args, class... Extra>
void def_validate_and_init(nb::class_<Decoder>& cls, void (*construct)(Decoder*, Args...),
                           const char* doc, const Extra&... extra) {
    const auto bind = [&](const auto&... keywords) {
        cls.def_static("_validate", [construct](Args... args) {
            construct(nullptr, std::forward<Args>(args)...);
        }, keywords..., doc);
        cls.def("__init__", construct, keywords..., doc);
    };
    bind("model"_a, nb::kw_only(), "passes"_a = nb::none(),
         "iterations_per_sector"_a = 5, "local_check_interval"_a = 1,
         "stop_at_first_valid"_a = false, "min_feedback_visits"_a = 0,
         "ensemble_size"_a = 1, "stop_at_first_valid_path"_a = true,
         "seed"_a = nb::borrow<nb::object>(Py_Ellipsis), "axis"_a = "horizontal",
         "direction"_a = nb::none(), "interface_rule"_a = "exact", "warm"_a = true,
         "llr_cap"_a = 30.0, "min_sum_offset"_a = 0.0,
         "min_sum_normalization"_a = 1.0, "min_sum_clamp"_a = 0.0,
         "repair"_a = "sector_lsd", "failure_aggregate"_a = "both",
         "fallback"_a = "none", "backend"_a = "auto", "force_lane_width"_a = 0,
         extra...);
}

// Build the pass_plan(path) dictionary of compiled visits and iteration
// budgets for both the CPU and CUDA sector decoders.
template <class Plan>
nb::dict pass_plan_dict(const Plan& plan, int path) {
    nb::dict out;
    nb::list sectors, iterations_per_pass, initial, checkpoints, marginal, generations, feedback, can_stop;
    for (const auto& visit : plan.visits(path)) {
        sectors.append(visit.sector);
        iterations_per_pass.append(visit.iterations);
        initial.append(visit.initial);
        checkpoints.append(visit.checkpoint);
        marginal.append(visit.marginal);
        generations.append(visit.source_generation);
        feedback.append(visit.feedback_visits);
        can_stop.append(visit.can_stop);
    }
    nb::list repair_visits;
    for (std::size_t visit = 0; visit < plan.visits(path).size(); ++visit)
        repair_visits.append(plan.repair_visit(path, static_cast<int>(visit)));
    out["repair_visits"] = repair_visits;
    out["sectors"] = sectors;
    out["iterations_per_pass"] = iterations_per_pass;
    out["initial"] = initial;
    out["checkpoints"] = checkpoints;
    out["marginal"] = marginal;
    out["source_generation"] = generations;
    out["feedback_visits"] = feedback;
    out["can_stop"] = can_stop;
    out["inferred_sector"] = plan.inferred_sector();
    out["iterations_per_sector"] = std::make_pair(plan.iterations_per_sector(path, 0),
                                               plan.iterations_per_sector(path, 1));
    return out;
}

#include "decoders/sector_decoder_bindings.inc"
#include "decoders/sector_halves_bindings.inc"

#if defined(LDPC_HAS_CUDA)
#include "gpu/sector_bindings.inc"
#endif

}  // namespace

void ldpc_bind_sector(nb::module_& m) {
    // Bind preparation utilities. Graph and ordering algorithms live in
    // utils/, and ldpc.utils provides the public Python wrapper.
    m.def("_axis_path_orders", [](const ldpc::PCM& pcm, int count, std::uint64_t seed,
            int stream, bool horizontal, bool layered, const std::string& balance, ldpc::SerialEnsembleColouring colouring) {
        const auto mode = parse_layer_balance(balance);
        const auto plan = ldpc::axis_layering::AxisLayerPlan::build(pcm, horizontal);
        return ldpc::axis_layering::build_path_orders(plan->incidence(), count, seed,
            stream, horizontal, layered, mode, {colouring});
    }, "pcm"_a, "count"_a, "seed"_a, "stream"_a, "horizontal"_a, "layered"_a, "balance"_a, "colouring"_a = ldpc::SerialEnsembleColouring::Auto);
    m.def("_axis_colouring", [](const ldpc::PCM& pcm, bool horizontal, const std::string& balance, ldpc::SerialEnsembleColouring colouring) {
        const bool lanes = balance == "lanes";
        const auto mode = lanes ? ldpc::axis_layering::LayerBalance::None : parse_layer_balance(balance);
        return refusing([&] {
            const auto plan = ldpc::axis_layering::AxisLayerPlan::build(pcm, horizontal);
            auto classes = ldpc::axis_layering::build_colouring(plan->incidence(), mode, {colouring});
            if (lanes) ldpc::axis_layering::fill_lanes(plan->incidence(), classes);
            return std::move(classes.layers);
        });
    }, "pcm"_a, "horizontal"_a, "balance"_a = "none", "colouring"_a = ldpc::SerialEnsembleColouring::Auto, R"doc(
Return the native deterministic conflict-free colour classes.

Parameters
----------
pcm : PCM
    Prepared sparse matrix. Stored incidence determines conflicts.
horizontal : bool
    Colour checks when True, otherwise columns.
balance : {'none', 'nodes', 'degree', 'lanes'}, optional
    Keep the classes unchanged, balance node or degree loads without
    adding colours, or fill sixteen lanes like a sector decoder's default
    check order. WeightAscending does not support 'nodes' or 'degree'.
colouring : SerialEnsembleColouring, optional
    Auto (default, DSATUR), Dsatur or WeightAscending.

Returns
-------
list of list of int
    The classes of the chosen colouring. Greedy colouring is not generally
    optimal.
)doc");
    m.def("_axis_waves", [](const ldpc::PCM& pcm, nb::object order, bool horizontal) {
        const auto units = to_int_vector(order, "order");
        ldpc::axis_layering::WaveDecomposition waves;
        std::vector<int> levels, opposite;
        refusing([&] {
            const auto plan = ldpc::axis_layering::AxisLayerPlan::build(pcm, horizontal);
            plan->wave_decomposition(units, waves, levels, opposite);
        });
        std::vector<std::vector<int>> groups;
        groups.reserve(static_cast<std::size_t>(waves.wave_count));
        for (int wave = 1; wave <= waves.wave_count; ++wave)
            groups.emplace_back(waves.ordered.begin() + waves.wave_begin[static_cast<std::size_t>(wave)],
                                waves.ordered.begin() + waves.wave_begin[static_cast<std::size_t>(wave) + 1]);
        return groups;
    }, "pcm"_a, "order"_a, "horizontal"_a, R"doc(
Return the native minimum-depth waves preserving a scheduled dependency order.

Parameters
----------
pcm : PCM
    Prepared sparse matrix. Stored incidence determines conflicts.
order : sequence of int
    Complete permutation of checks or columns.
horizontal : bool
    Schedule checks when True, otherwise columns.

Returns
-------
list of list of int
    Stable conflict-free waves, preserving every dependent pair's order.

Raises
------
ValueError
    If order is not a complete permutation.
)doc");
    nb::class_<ldpc::SectorModel>(m, "_SectorModel", sector_model_doc, nb::is_weak_referenceable())
        .def("__init__",
             [](ldpc::SectorModel* self, int detector_count, int observable_count,
                nb::object detector_sector, nb::object parent_det_ptr, nb::object parent_det_ind,
                nb::object parent_obs_ptr, nb::object parent_obs_ind, nb::object probabilities,
                const std::string& decomposition, int max_bicliques, int max_row_xors,
                int rewrite_candidate_budget, int min_edge_saving, int logical_sector) {
                 ldpc::SectorModelInput in;
                 in.detector_count = detector_count;
                 in.logical_sector = logical_sector;
                 in.observable_count = observable_count;
                 in.detector_sector = to_byte_vector(detector_sector, "detector_sector");
                 in.parent_det_ptr = to_int_vector(parent_det_ptr, "parent_det_ptr");
                 in.parent_det_ind = to_int_vector(parent_det_ind, "parent_det_ind");
                 in.parent_obs_ptr = to_int_vector(parent_obs_ptr, "parent_obs_ptr");
                 in.parent_obs_ind = to_int_vector(parent_obs_ind, "parent_obs_ind");
                 try {
                     in.probabilities = nb::cast<std::vector<double>>(probabilities);
                 } catch (const nb::cast_error&) {
                     value_error("probabilities must be a sequence of floats");
                 }
                 refusing([&] {
                     ldpc::SectorDecomposition mode;
                     if (decomposition == "compact") mode = ldpc::SectorDecomposition::Compact;
                     else if (decomposition == "parent") mode = ldpc::SectorDecomposition::Parent;
                     else value_error("decomposition must be 'compact' or 'parent'");
                     ldpc::SectorRewriteOptions rewrites;
                     rewrites.max_bicliques = max_bicliques;
                     rewrites.max_row_xors = max_row_xors;
                     rewrites.candidate_budget = rewrite_candidate_budget;
                     rewrites.min_edge_saving = min_edge_saving;
                     new (self) ldpc::SectorModel(in, mode, rewrites);
                 });
             },
             "detector_count"_a, "observable_count"_a, "detector_sector"_a, "parent_det_ptr"_a,
             "parent_det_ind"_a, "parent_obs_ptr"_a, "parent_obs_ind"_a, "probabilities"_a,
             nb::kw_only(), "decomposition"_a = "compact", "max_bicliques"_a = 0,
             "max_row_xors"_a = 0, "rewrite_candidate_budget"_a = 16384, "min_edge_saving"_a = 1,
             "logical_sector"_a = -1, sector_model_doc)
        .def("_with_probabilities", [](const ldpc::SectorModel& m,
                                       const nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>& probabilities)
                 -> std::unique_ptr<ldpc::SectorModel> {
            const std::span<const double> p(probabilities.data(), probabilities.shape(0));
            if (!m.keeps_fixed_parents(p)) return nullptr;
            return std::make_unique<ldpc::SectorModel>(m, p);
        }, "probabilities"_a, "Return a copy with new probabilities for the input parents, or None if any "
           "parent changes to or from probability 0 or 1.")
        .def_prop_ro("logical_sector", [](const ldpc::SectorModel& m) {
            const auto support = ldpc::SectorPassPlan::logical_support(m);
            return support.nonempty && !support.sector[0] && !support.sector[1] ? -2 : support.inferred();
        }, "Unique sector that all observables factor through (0 for X, 1 for Z), -2 "
           "if they split across both (rejected by explicit logical_support), or -1.")
        .def_prop_ro("observable_sectors", &ldpc::SectorPassPlan::observable_sectors,
                     "First sector that each observable factors through, or -1 if it needs both.")
        .def_prop_ro("parent_pcm", [](const ldpc::SectorModel& m) {
            return ldpc::PCM(m.detector_count(), m.parent_count(), m.det_parent_ptr(), m.det_parent_ind());
        }, "Check matrix of input detectors by stochastic parents.")
        .def_prop_ro("detector_count", &ldpc::SectorModel::detector_count)
        .def_prop_ro("observable_count", &ldpc::SectorModel::observable_count)
        .def_prop_ro("input_parent_count", &ldpc::SectorModel::input_parent_count)
        .def_prop_ro("parent_count", &ldpc::SectorModel::parent_count)
        .def_prop_ro("group_counts", [](const ldpc::SectorModel& m) {
            return std::make_pair(m.sector(0).columns, m.sector(1).columns);
        })
        .def_prop_ro("llr", [](const ldpc::SectorModel& m) { return double_vector(m.llr()); }, nb::rv_policy::automatic)
        .def_prop_ro("original_index", [](const ldpc::SectorModel& m) { return int_vector(m.original_index()); }, nb::rv_policy::automatic)
        .def_prop_ro("syndrome_shift", [](const ldpc::SectorModel& m) { return bytes_vector(m.syndrome_shift()); }, nb::rv_policy::automatic)
        .def_prop_ro("logical_shift", [](const ldpc::SectorModel& m) { return bytes_vector(m.logical_shift()); }, nb::rv_policy::automatic)
        .def_prop_ro("detector_sector", [](const ldpc::SectorModel& m) { return bytes_vector(m.detector_sector()); }, nb::rv_policy::automatic)
        .def_prop_ro("census", [](const ldpc::SectorModel& m) {
            const auto& c = m.census();
            nb::dict d;
            d["input_parents"] = c.input_parents;
            d["stochastic_parents"] = c.stochastic_parents;
            d["fixed_one_parents"] = c.fixed_one_parents;
            d["fixed_zero_parents"] = c.fixed_zero_parents;
            d["detector_silent_parents"] = c.detector_silent_parents;
            d["mixed_parents"] = c.mixed_parents;
            // Parents per sector whose detectors lie only in that sector.
            nb::list single_sector;
            single_sector.append(c.x_only_parents);
            single_sector.append(c.z_only_parents);
            d["single_sector_parents"] = single_sector;
            d["interface_incidences"] = c.interface_incidences;
            d["negative_llr_parents"] = c.negative_llr_parents;
            d["lift_closed_components"] = c.lift_closed_components;
            d["full_nnz"] = c.full_nnz;
            d["multi_parent_groups"] = c.multi_parent_groups;
            d["max_group_size"] = c.max_group_size;
            nb::list sectors;
            for (int s = 0; s < 2; ++s) {
                const auto& g = m.sector(s);
                nb::dict sd;
                sd["rows"] = g.rows;
                sd["columns"] = g.columns;
                sd["nnz"] = g.edge_count;
                sd["max_row_degree"] = g.max_row_degree;
                sd["max_col_degree"] = g.max_col_degree;
                sd["singleton_groups"] = g.singleton_groups;
                const auto& local = m.local_graph(s);
                const auto& rewrite = m.rewrite_plan(s);
                sd["local_rows"] = local.rows;
                sd["local_columns"] = local.columns;
                sd["local_nnz"] = local.edge_count;
                sd["auxiliary_columns"] = rewrite.auxiliary_count();
                sd["biclique_rewrites"] = rewrite.biclique_count();
                sd["row_xors"] = rewrite.row_xor_count();
                sectors.append(sd);
            }
            d["sectors"] = sectors;
            return d;
        })
        .def("sector_csr", [](const ldpc::SectorModel& m, int s) {
            if (s < 0 || s > 1) value_error("sector must be 0 or 1");
            const auto& g = m.sector(s);
            return std::make_tuple(g.rows, g.columns, int_vector(g.csr_ptr), int_vector(g.csr_ind));
        }, "sector"_a, "The compact sector matrix Hbar_s as (rows, columns, csr_ptr, csr_ind).")
        .def("local_csr", [](const ldpc::SectorModel& m, int s) {
            if (s < 0 || s > 1) value_error("sector must be 0 or 1");
            const auto& g = m.local_graph(s);
            return std::make_tuple(g.rows, g.columns, int_vector(g.csr_ptr), int_vector(g.csr_ind));
        }, "sector"_a, "The prepared local solver matrix, including any exact graph rewrites.")
        .def("sector_detectors", [](const ldpc::SectorModel& m, int s) {
            if (s < 0 || s > 1) value_error("sector must be 0 or 1");
            return int_vector(m.sector(s).detector_of_row);
        }, "sector"_a, "Original detector id of each local row of sector s.")
        .def("group_parents", [](const ldpc::SectorModel& m, int s) {
            if (s < 0 || s > 1) value_error("sector must be 0 or 1");
            const auto& g = m.sector(s);
            return std::make_pair(int_vector(g.group_parent_ptr), int_vector(g.group_parent_ind));
        }, "sector"_a, "The parent/group incidence A_s as (ptr, ind) over stochastic parents.")
        .def("parent_groups", [](const ldpc::SectorModel& m) {
            return std::make_pair(int_vector(m.group_of(0)), int_vector(m.group_of(1)));
        }, "Return X and Z group indices per stochastic parent (-1 if absent).")
        .def("parent_detectors", [](const ldpc::SectorModel& m) {
            return std::make_pair(int_vector(m.parent_det_ptr()), int_vector(m.parent_det_ind()));
        })
        .def("verify_syndrome", [](const ldpc::SectorModel& m, nb::object f, nb::object s) {
            const std::vector<std::uint8_t> fv = to_binary_vector(f, "f");
            const std::vector<std::uint8_t> sv = to_binary_vector(s, "syndrome");
            if (fv.size() != static_cast<std::size_t>(m.parent_count()) ||
                sv.size() != static_cast<std::size_t>(m.detector_count())) {
                value_error("verify_syndrome: f is over stochastic parents, s over detectors");
            }
            return m.verify_syndrome(fv.data(), sv.data());
        }, "f"_a, "syndrome"_a)
        .def("configuration_cost", [](const ldpc::SectorModel& m, nb::object f) {
            const std::vector<std::uint8_t> fv = to_binary_vector(f, "f");
            if (fv.size() != static_cast<std::size_t>(m.parent_count())) value_error("f is over stochastic parents");
            return m.configuration_cost(fv.data());
        }, "f"_a);

    const std::string f32_doc = std::string(
        "Built by ``ldpc.Vibe`` for CPU sector passing with float32 arithmetic.\n") + sector_decoder_doc;
    const std::string f64_doc = std::string(
        "Built by ``ldpc.Vibe`` for CPU sector passing with float64 arithmetic.\n"
        "Batches can use four AVX2 lanes or two NEON lanes.\n") + sector_decoder_doc;
    bind_sector_decoder<float>(m, "_SectorDecoderF32", f32_doc.c_str());
    bind_sector_decoder<double>(m, "_SectorDecoderF64", f64_doc.c_str());
    bind_sector_halves<float>(m, "_SectorHalvesF32");
    bind_sector_halves<double>(m, "_SectorHalvesF64");
    {
        const nb::object f32 = m.attr("_SectorDecoderF32");
        const nb::object f64 = m.attr("_SectorDecoderF64");
        m.def("_sector_quantization_report",
              [f32, f64](nb::object model, const std::string& dtype, nb::kwargs kwargs) {
                  if (dtype != "float32" && dtype != "float64")
                      value_error("dtype must be 'float32' or 'float64'");
                  return (dtype == "float32" ? f32 : f64).attr("_quantization_report")(model, **kwargs);
              },
              "model"_a, nb::kw_only(), "dtype"_a = "float32", "kwargs"_a,
              nb::sig("def _sector_quantization_report(model: _SectorModel, *, dtype: str = 'float32', "
                      "**kwargs: object) -> dict | None"),
              R"doc(
Return the quantisation report for a native CPU sector decoder.

Parameters
----------
model : _SectorModel
    Prepared sector model.
dtype : {'float32', 'float64'}, optional
    Interface arithmetic, selecting ``_SectorDecoderF32`` (default) or
    ``_SectorDecoderF64``.
**kwargs
    Constructor keywords for the selected decoder.

Returns
-------
dict or None
    The ``quantization`` record, or ``None`` for float local state.
)doc");
    }
#if defined(LDPC_HAS_CUDA)
    bind_gpu_sector<float>(m, "_SectorDecoderCuda");
    bind_gpu_sector<double>(m, "_SectorDecoderCudaF64");
#endif

    m.def("_sector_kernel_availability", []() {
        nb::dict d;
        d["avx2_compiled"] = ldpc::sector_simd::sector_avx2_compiled();
        d["avx512_compiled"] = ldpc::sector_simd::sector_avx512_compiled();
        d["neon_compiled"] = ldpc::sector_simd::sector_neon_compiled();
        const ldpc::sector_simd::Kernels<float> k =
            ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 0);
        d["selected"] = std::string(k.name);
        d["lane_width"] = k.width;
        d["single_shot"] = std::string(
            ldpc::sector_simd::select_sector_single_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512).name);
        return d;
    }, "Report which sector kernels were compiled, which batch kernel 'auto' selects, and which width-1 kernel "
       "single-shot routes use.");
}
