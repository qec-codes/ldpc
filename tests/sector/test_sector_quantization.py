"""Compact local storage, sector-passing policies and execution-only refill parity."""
import itertools

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit, five_detector_dem, surface_circuit
from _helpers import (
    DecodingPlan, ExecutionProfile, quantization_outcomes, RepairOptions, sector_tiles, SectorDecoder, skip_without_cuda)
from ldpc.sector import SECTOR_ROUTES, SectorModel

FORMATS = [("i16", k) for k in range(5, 9)] + [("i8", k) for k in range(4)]
#: The process's own instruction set and, where that is AVX-512, the 256-bit objects too.
BACKENDS = ("auto", *(("avx2",) if ldpc.simd_backend() == "avx512" else ()))


@pytest.fixture(scope="module")
def problem():
    model = SectorModel._from_dem(five_detector_dem(), partition=[0, 0, 0, 1, 1], max_bicliques=4, max_row_xors=4)
    targets = np.array(list(itertools.product((0, 1), repeat=5)), np.uint8)
    targets = np.concatenate((targets, targets[:3]))  # partial tile, zeros and repeats
    return model, targets


def construct(model, precision, fraction, **options):
    skip_without_cuda(options.get("backend"))
    return SectorDecoder(model, precision=precision, fractional_bits=fraction, **options)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("precision,fraction", FORMATS)
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("recipe", ["marginal", "fixed"])
def test_compact_quantized_policies_and_refill(problem, precision, fraction, axis, recipe, backend):
    model, targets = problem
    options = dict(iterations_per_pass=[2, 4, 2], ensemble_size=4, layered=True, axes=axis, interface_rule="minsum",
                   repair="osd", warm=True, stop_at_first_valid_path=True)
    options.update(passes=3)
    if recipe == "fixed":
        options["_prior_policy"] = "fixed_marginals"
    scalar = construct(model, precision, fraction, backend="scalar", **options)
    expected, routes = scalar.batch_decode_correction(targets, num_threads=1, details=True)
    routes = routes.route
    vector = construct(model, precision, fraction, path_refill=True, backend=backend, **options)
    actual, actual_routes = vector.batch_decode_correction(targets, num_threads=3, details=True)
    actual_routes = actual_routes.route
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_routes, routes)
    assert vector.explain()["options"]["precision"] == precision
    assert vector.fractional_bits == vector.explain()["options"]["fractional_bits"] == fraction
    assert vector.explain()["options"]["path_refill"]
    clone = SectorDecoder(model, **vector.explain()["options"])
    np.testing.assert_array_equal(clone.batch_decode_correction(targets, num_threads=1), expected)
    assert vector.counters["path_refill_passes"] > 0
    # The refill re-derives the paths of a shot none proved for its repair rows; the tiles summed them as they ran.
    assert vector.counters["paths_started"] == scalar.counters["paths_started"]
    for key in ("passes_run", "feedback_visits", "active_lane_iterations"):
        assert vector.counters[key] >= scalar.counters[key]
    if recipe == "fixed":
        assert vector.counters["feedback_visits"] == 0
    for index in (0, 13, 34):
        np.testing.assert_array_equal(vector.decode_correction(targets[index], num_threads=3), expected[index])


@pytest.mark.parametrize("precision,fraction", [("f32", None), *FORMATS])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_compact_cuda_formats(problem, precision, fraction, axis):
    import ldpc
    if "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        pytest.skip("CUDA build unavailable")
    model, targets = problem
    options = dict(passes=3, iterations_per_pass=[2, 4, 2], ensemble_size=3, layered=True, axes=axis,
                   interface_rule="minsum", repair="osd", _min_feedback_visits=1,
                   stop_at_first_valid=True, stop_at_first_valid_path=False)
    with quantization_outcomes() as twin:
        reference = construct(model, precision, fraction, backend="scalar", _cuda_twin=True, **options)  # the CPU twin
    expected, routes = reference.batch_decode_correction(targets, num_threads=1, details=True)
    routes = routes.route
    for threads in (32, 64, 128):
        with quantization_outcomes() as found:
            gpu = construct(model, precision, fraction, backend="cuda", chunk_shots=17,
                            cooperative_threads=threads,
                            use_cuda_graph=True, **options)
        actual, actual_routes = gpu.batch_decode_correction(targets, details=True)
        actual_routes = actual_routes.route
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_routes, routes)
        np.testing.assert_array_equal(gpu.batch_decode_correction(targets), expected)
        assert precision in gpu.kernel_name and axis in gpu.kernel_name
        if fraction is not None:  # MinSum publishes the CPU's bytes, so it takes the CPU's classification
            assert [{**item, "record": None} for item in found] == [{**item, "record": None} for item in twin]


@pytest.mark.parametrize("precision,fraction", [("i8", -1), ("i8", 7), ("i16", 4), ("i16", 9)])
def test_invalid_compact_integer_format(problem, precision, fraction):
    with pytest.raises((ValueError, RuntimeError), match="fractional[_ ]bits"):
        SectorDecoder(problem[0], precision=precision, fractional_bits=fraction)


@pytest.mark.parametrize("native", ("_SectorDecoderF32", "_SectorDecoderF64"))
def test_native_sector_owner_resolves_an_absent_count_per_precision(problem, native):
    """An integer ``message_precision`` without a count takes 6/1, not Q1.6.

    The binding resolves the absent keyword; the C++ struct default (6) and
    the validator apply to an explicit count, and a non-default count at
    float local state is refused.
    """
    from ldpc import _core
    model = problem[0]
    cls = getattr(_core, native)
    precisions = {"i16": 6, "i8": 1}
    for precision, expected in precisions.items():
        owner = cls(model.native, message_precision=precision)
        assert owner.options["message_frac_bits"] == expected
        assert owner.quantization["fractional_bits"] == expected
        explicit = cls(model.native, message_precision=precision, message_frac_bits=expected)
        targets = problem[1]
        np.testing.assert_array_equal(owner.batch_decode(targets, num_threads=1)[0],
                                      explicit.batch_decode(targets, num_threads=1)[0])
    assert cls(model.native).options["message_frac_bits"] == 6
    assert cls(model.native, message_frac_bits=6).quantization is None
    with pytest.raises(ValueError, match="requires integer message_precision"):
        cls(model.native, message_frac_bits=4)


def test_plan_precision_and_policy_readbacks(problem):
    model, targets = problem
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", fractional_bits=3, _prior_policy="fixed_marginals",
                              passes=3, iterations_per_pass=[2, 4, 2], stop_at_first_valid_path=True), precision="i8",
                                  repair=RepairOptions("osd"))
    owner = plan.compile(model, execution=ExecutionProfile(backend="scalar", options={"path_refill": True}))
    assert owner._decoder.precision == "i8" and owner._decoder.fractional_bits == 3
    assert owner._decoder.explain()["options"]["_prior_policy"] == "fixed_marginals"
    assert owner._decoder.explain()["options"]["path_refill"]
    assert "no cross-sector feedback" in owner._decoder.explain()["description"]
    assert owner.batch_decode_correction(targets).shape == (len(targets), model.parent_count)
    for options in (dict(fractional_bits=3), dict(precision="i8", fractional_bits=True),
                    dict(message_precision="i8"), dict(_prior_policy="fixed_marginals", _min_feedback_visits=1)):
        with pytest.raises((ValueError, RuntimeError)):
            SectorDecoder(model, **options)


@pytest.fixture(scope="module")
def circuit_problem():
    circuit = surface_circuit(3, basis="x", p=2e-3)
    detectors = circuit.compile_detector_sampler(seed=4703).sample(83).astype(np.uint8)
    return SectorModel.from_circuit(circuit), detectors


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("precision,fraction", [("i16", 5), ("i16", 8), ("i8", 0), ("i8", 3)])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("recipe", ["warm", "cold", "fixed", "wide_cap"])
def test_integer_install_and_evidence_lanes_match_scalar(circuit_problem, precision, fraction, axis, recipe, backend):
    """The lane-wide integer prior install (quantisation, per-edge saturating
    warm fold) and dequantised evidence export equal the scalar element loops:
    whole outputs, logicals and single shots on full and partial tiles, and
    the counters of one tile (a larger batch runs path 0 again for the shots
    that leave their tile, by its width), with priors that saturate the storage ceiling (wide caps, fine
    fractional steps) and with cold and fixed-marginal installs."""
    model, targets = circuit_problem
    options = dict(passes=4, iterations_per_pass=[2, 2, 1, 1], axes=axis, interface_rule="minsum", repair=None)
    if recipe == "cold":
        options["warm"] = False
    elif recipe == "fixed":
        options["_prior_policy"] = "fixed_marginals"
    elif recipe == "wide_cap":
        options.update(llr_cap=600.0, min_sum_offset=0.25, min_sum_normalization=0.875)
        if fraction == 0:
            options.pop("min_sum_offset")
    scalar = construct(model, precision, fraction, backend="scalar", **options)
    tiles = dict(_force_lane_width=8) if (backend, precision) == ("avx2", "i16") else sector_tiles(precision)
    vector = construct(model, precision, fraction, backend=backend, **tiles, **options)
    if vector.lane_width == 1:
        pytest.skip("no vector sector object on this host")
    assert scalar.lane_width == 1
    expected, routes = scalar.batch_decode_correction(targets, num_threads=1, details=True)
    routes = routes.route
    actual, actual_routes = vector.batch_decode_correction(targets, num_threads=1, details=True)
    actual_routes = actual_routes.route
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_routes, routes)
    for decoder in (scalar, vector):
        decoder.batch_decode_correction(targets[:vector.lane_width], num_threads=1)
    for key in ("paths_started", "passes_run", "feedback_visits", "active_lane_iterations"):
        assert vector.counters[key] == scalar.counters[key], key
    np.testing.assert_array_equal(vector.batch_decode(targets, num_threads=2),
                                  scalar.batch_decode(targets, num_threads=1))
    for index in (0, 41, 82):
        np.testing.assert_array_equal(vector.decode_correction(targets[index]), expected[index])


# Every prior of this decoupled fixture lies within one i16f5 step (1/32 LLR),
# so the int16 code grid merges every prior; a min-sum offset at the LLR cap
# zeroes every local check message, so each repaired sector's solver input is
# its dequantised posterior = its dequantised prior. Without the restored
# residual every column looks equally reliable; with it, the solver sees the
# f32 priors and orders the columns as the f32 decoder does.
_SUBSTEP_DEM = """
error(0.0200) D0 D1
error(0.0200) D1 D2
error(0.0200) D2 D3
error(0.0200) D0 D3
error(0.0195) D0 D2
error(0.0199) D1 D3 L0
error(0.0197) D0 D1 D2
error(0.0200) D4 D5
error(0.0200) D5 D6
error(0.0200) D6 D7
error(0.0200) D4 D7 L0
error(0.01945) D4 D6
error(0.0198) D5 D7
error(0.0196) D4 D5 D6
"""


@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_sector_repair_prior_residual_restores_the_f32_column_order(repair):
    import stim
    model = SectorModel.from_dem(stim.DetectorErrorModel(_SUBSTEP_DEM), partition=[0] * 4 + [1] * 4)
    targets = np.array(list(itertools.product((0, 1), repeat=model.detector_count)), np.uint8)
    options = dict(passes=2, iterations_per_pass=[1, 1], min_sum_offset=30.0, repair=repair)
    reference, reference_routes = SectorDecoder(model, **options).batch_decode_correction(targets, details=True)
    reference_routes = reference_routes.route
    assert {SECTOR_ROUTES[route] for route in reference_routes} == {"zero_syndrome", "sector_repair"}
    restored = SectorDecoder(model, precision="i16", fractional_bits=5, _repair_prior_residual=True, **options)
    bits, routes = restored.batch_decode_correction(targets, num_threads=2, details=True)
    routes = routes.route
    np.testing.assert_array_equal(bits, reference)
    np.testing.assert_array_equal(routes, reference_routes)
    assert restored.explain()["options"]["_repair_prior_residual"] is True
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=2, after_clifford_depolarization=0.003)
    for owner in (restored, ldpc.Vibe(circuit, precision="i16", _repair_prior_residual=True, _joint_repair=True)):
        assert "quantisation residual" in owner.explain()["description"].split("a joint repair")[0]
    merged = SectorDecoder(model, precision="i16", fractional_bits=5, **options).batch_decode_correction(targets)
    assert np.any(merged != reference)


@pytest.mark.parametrize("precision,fraction", [("i16", 5), ("i16", 6)])
@pytest.mark.parametrize("recipe", ["marginal", "fixed"])
def test_sector_repair_prior_residual_route_identity(problem, precision, fraction, recipe):
    """The restored residual on consuming (new_prior) and marginal visits keeps
    every proof and the scalar/vector, worker and one-shot route identity."""
    model, targets = problem
    options = dict(passes=4, iterations_per_pass=[2, 2, 2, 2], ensemble_size=3, repair="lsd", _repair_prior_residual=True)
    if recipe == "fixed":
        options["_prior_policy"] = "fixed_marginals"
    scalar = construct(model, precision, fraction, backend="scalar", **options)
    expected, routes = scalar.batch_decode_correction(targets, num_threads=1, details=True)
    routes = routes.route
    vector = construct(model, precision, fraction, **options)
    actual, actual_routes = vector.batch_decode_correction(targets, num_threads=3, details=True)
    actual_routes = actual_routes.route
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_routes, routes)
    for index in (0, 13, 34):
        np.testing.assert_array_equal(vector.decode_correction(targets[index], num_threads=2), expected[index])
    assert vector.counters["sector_repairs"] > 0 or scalar.counters["sector_repairs"] > 0


@pytest.mark.parametrize("options,message", [
    (dict(precision="f32"), "requires integer local state"),
    (dict(precision="i16", repair=None), "requires repair='lsd' or 'osd'"),
])
def test_sector_repair_prior_residual_refusals(problem, options, message):
    model, _ = problem
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, _repair_prior_residual=True, **options)


@pytest.mark.parametrize("options,message", [
    (dict(fractional_bits=4), "fractional_bits must be from 0 to 3 with precision='i8'; got 4"),
    (dict(_repair_prior_residual=True), "the int8 interface refuses repair_prior_residual"),
])
def test_int8_interface_refusals(problem, options, message):
    model, _ = problem
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, **{"precision": "i8", **options})


def test_sector_i8_default_keeps_the_int8_posterior_out_of_saturation_at_superdense_d9():
    """The int8 local posterior shares the message width. At Q5.2 (ceiling 31.75 LLR) one path saturates on
    a circuit-level superdense d9 sector and its failures run two orders above float; Q6.1 does not
    saturate there. The omitted and ``'auto'``
    counts must not resolve to the saturating format, and a named Q5.2 classifies high."""
    import warnings
    from ldpc._decoders import quantization as q
    circuit = packaged_circuit("superdense_uniform_d9_p1e-3")
    model = SectorModel.from_circuit(circuit)
    dets, obs = circuit.compile_detector_sampler(seed=20261007).sample(5000, separate_observables=True)
    dets, obs = dets.astype(np.uint8), obs.astype(np.uint8)
    profile = ExecutionProfile(num_threads=1)

    def compiled(precision, fraction=None):
        options = {} if fraction is None else dict(fractional_bits=fraction)
        with q.suppressed():
            return DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[3, 5, 2], ensemble_size=1, layered=True,
                                       interface_rule="minsum", **options),
                                           precision=precision).compile(model, execution=profile)

    def failures(precision, fraction=None):
        plan = compiled(precision, fraction)
        logical = plan.batch_decode(dets)
        return plan._decoder, int((np.asarray(logical, np.uint8) != obs).any(axis=1).sum())

    _, floating = failures("f32")
    default, fails = failures("i8")
    assert default.fractional_bits == 1
    assert fails <= 3 * floating + 20, (fails, floating)
    _, saturated = failures("i8", 2)
    assert saturated >= 10 * max(floating, 1), (saturated, floating)
    assert compiled("i8", "auto")._decoder.fractional_bits == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        q._reset_registry()
        DecodingPlan("vibe", options=dict(method="sector_passing", fractional_bits=2, interface_rule="minsum"), precision="i8").compile(
            model, execution=profile)
    levels = [entry.message.severity for entry in caught if issubclass(entry.category, q.QuantizationWarning)]
    assert levels == ["high"]


def test_a_path_among_mixed_ones_is_graded_under_the_same_cap_as_alone(problem, monkeypatch):
    from ldpc._decoders import quantization as _quantization

    seen, emit = [], _quantization.emit_for_owner
    monkeypatch.setattr(_quantization, "emit_for_owner", lambda owner, case, **options:
                        seen.append((case.cap, options["label"])) or emit(owner, case, **options))
    for precision in ("i8", ["i8", "f32"]):
        SectorDecoder(problem[0], precision=precision, ensemble_size=2)
    alone, mixed = seen
    assert alone == mixed and alone[0] > 0 and alone[1] == "Sector passing"  # the name for every class
