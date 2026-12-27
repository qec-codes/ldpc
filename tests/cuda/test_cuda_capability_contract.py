"""Construct the advertised native CUDA precision/schedule cells."""
import itertools
import os
from pathlib import Path

import numpy as np
import pytest
import ldpc
from ldpc import _core
from _helpers import decoder_named, ensemble_native, EnsembleBpDecoder, owner_plan
from _subprocess import run_ldpc_python

ROWS = [row for row in _core._decoder_specs() if row.get("cuda_bound_name")]
pytestmark = pytest.mark.skipif(not ROWS, reason="CUDA build required")
CELLS = [(row, precision, rule, pair["schedule"], update, fraction)
         for row in ROWS for precision, rule in row.get("cuda_precision_rules", {}).items()
         for pair in rule["supported_pairs"] for update in pair["check_updates"]
         for fraction in (range(rule["fractional_bits"][0], rule["fractional_bits"][1] + 1)
                          if rule["fractional_bits"] is not None else (None,))]


@pytest.mark.parametrize("row,precision,rule,schedule,update,fraction", CELLS)
def test_advertised_cell_constructs_and_decodes(row, precision, rule, schedule, update, fraction):
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(channel_llrs=[1., 2., 3.], max_iterations=2,
                   backend="cuda", precision=precision, layered=False,
                   schedule=schedule, check_update=update)
    if row["ensemble_shape"]:
        options.update(ensemble_size=2)
    else:
        options.update(allow_approximate_math=rule["product_sum_requires_approximate_math"])
    if fraction is not None:
        options["fractional_bits"] = fraction
    decoder = decoder_named(row["central_name"])(matrix, **options)
    assert np.array_equal(decoder.decode([0, 0]), [0, 0, 0])
    syndrome = np.array([1, 0], dtype=np.uint8)
    correction = decoder.decode(syndrome)
    np.testing.assert_array_equal((matrix @ correction) % 2, syndrome)


@pytest.mark.parametrize("dtype,ensembles_only,precision,option,sentence", [
    # The message format is precision=; the native width is refused as its second spelling.
    ("f64", False, "f64", dict(message_bits=8), "message_bits is a second spelling"),
    # As the CPU ensemble refuses them: no product-sum update (by name, at any value, its default
    # included), and only the int8 store freezes.
    ("f32", True, "f32", dict(_sticky_posterior=False), "the int8 store's posterior freeze"),
    ("f32", True, "i16", dict(_sticky_posterior=False), "the int8 store's posterior freeze"),
    ("f32", True, "f32", dict(_product_sum_offset=0.5), "product_sum_offset is not a CUDA ensemble option"),
    ("f32", True, "f32", dict(_product_sum_normalization=1.0), "product_sum_normalization is not a CUDA ensemble"),
    ("f32", True, "f32", dict(_product_sum_clamp=0.0), "product_sum_clamp is not a CUDA ensemble option"),
    ("f32", True, "f32", dict(allow_approximate_math=True), "allow_approximate_math is not a CUDA ensemble"),
    ("f32", True, "f32", dict(allow_approximate_math=False), "allow_approximate_math is not a CUDA ensemble")])
def test_cuda_refuses_what_its_format_never_runs(dtype, ensembles_only, precision, option, sentence):
    # The native owner refuses the combination by name.
    for row in ROWS:
        if row["dtype"] != dtype or row["kind"] in ("osd", "lsd") or (ensembles_only and not row["ensemble_shape"]):
            continue
        assert dtype != "f64" or not {"i8", "i16"} & set(row["cuda_precisions"])
        options = dict(ensemble_size=2) if row["ensemble_shape"] else {}
        with pytest.raises(ValueError, match=sentence):
            decoder_named(row["central_name"])([[1, 1, 0], [0, 1, 1]], channel_llrs=[1., 2., 3.], backend="cuda",
                                               precision=precision, max_iterations=2, **option, **options)


@pytest.mark.parametrize("name,option,sentence", [
    # The standalone solvers run no BP stage, so no transcendental: refused by name at any value.
    ("OsdDecoder", dict(allow_approximate_math=False), "allow_approximate_math"),
    ("LsdDecoder", dict(allow_approximate_math=True), "allow_approximate_math"),
    # One width check before any route widens or narrows it: the LSD repair and a RoundBoundary cohort.
    ("LsdDecoder", dict(_cooperative_threads=7), "warp multiple in \\[32,1024\\]"),
    ("EnsembleBpDecoder", dict(ensemble_size=2, max_iterations=2, cooperative_threads=7),
     "warp multiple in \\[32,1024\\]")])
def test_cuda_refuses_by_name_what_no_route_runs(name, option, sentence):
    with pytest.raises(ValueError, match=sentence):
        decoder_named(name)([[1, 1, 0], [0, 1, 1]], channel_llrs=[1., 2., 3.], backend="cuda", **option)


def test_registration_covers_every_bound_precision_and_solver():
    for row in ROWS:
        rules = row["cuda_precision_rules"]
        assert set(rules) == set(row["cuda_precisions"])
        for precision, rule in rules.items():
            assert rule["publication_precision"] == row["dtype"]
            assert rule["repair_precision"] == (row["dtype"] if row["postprocess"] else "")
            if not rule["supported_pairs"]:
                decoder = decoder_named(row["central_name"])([[1, 1]],
                    channel_llrs=[1., 2.], backend="cuda", precision=precision)
                assert np.array_equal(decoder.decode([1]), [1, 0])


@pytest.mark.parametrize("precision,schedule", list(itertools.product(
    ("i8", "i16"), ("Flooding", "SingleScanFlooding"))))
def test_integer_flooding_metadata_defaults_and_serial_ensemble_boundary(precision, schedule):
    for row in ROWS:
        if precision not in row["cuda_precision_rules"]:
            continue
        rule = row["cuda_precision_rules"][precision]
        assert rule["integer_flooding"] == (not row["ensemble_shape"] and bool(rule["supported_pairs"]))
    options = dict(channel_llrs=[1., 2.], backend="cuda", precision=precision,
                   layered=False, max_iterations=2, schedule=schedule)
    decoder = ldpc.BpDecoder([[1, 1]], **options)
    assert decoder._sticky_posterior is False
    assert decoder.explain()["sticky_posterior"] is False
    np.testing.assert_array_equal(decoder.decode([1]), [1, 0])
    for keyword, value in (("_sticky_posterior", True), ("_min_sum_clamp", 1.)):
        with pytest.raises(ValueError, match=keyword.lstrip("_")):
            ldpc.BpDecoder([[1, 1]], **options, **{keyword: value})
    with pytest.raises(ValueError, match="schedule|serial"):
        EnsembleBpDecoder([[1, 1]], ensemble_size=2, **options)


@pytest.mark.parametrize("row", [r for r in ROWS if r["ensemble_shape"]])
def test_native_cuda_axis_contracts(row):
    rules = row["cuda_precision_rules"]
    for precision, rule in rules.items():
        assert rule["mixed_axes"]
        assert "member_execution" not in rule


# These checks need the compiled catalogue, but never a CUDA device. Replace
# only the final constructor boundary so entering it is an explicit witness.
INTEGER_ROWS = [row for row in ROWS if "i8" in row["cuda_precision_rules"]]
INTEGER_FRACTIONS = [(row, precision, tuple(rule["fractional_bits"]))
                     for row in INTEGER_ROWS for precision, rule in row["cuda_precision_rules"].items()
                     if rule["fractional_bits"] is not None]


class NativeConstructorReached(Exception):
    def __init__(self, options):
        self.options = options


def _plan(central_name, precision, options):
    """The DecodingPlan of a central class: its stage one, with full repair for a repair class."""
    from _helpers import RepairOptions

    stage = "ensemble_bp" if central_name.startswith("Ensemble") else "bp"
    method = "lsd" if central_name.endswith("LsdDecoder") else "osd" if central_name.endswith("OsdDecoder") else None
    return owner_plan(stage, precision=precision, options=options,
                        repair=None if method is None else RepairOptions(method))


@pytest.fixture
def native_constructor_boundary(monkeypatch):
    class Boundary:
        def __init__(self, **options):
            raise NativeConstructorReached(options)

    for row in INTEGER_ROWS:
        monkeypatch.setattr(_core, row["cuda_bound_name"], Boundary)


def construct_host_fraction(route, row, precision, fraction, schedule):
    from _helpers import ExecutionProfile, vibe_order

    options = dict(max_iterations=2, layered=False, schedule=schedule)
    if row["ensemble_shape"]:
        options["ensemble_size"] = 2
    if fraction is not None:
        options["fractional_bits"] = fraction
    if route == "constructor":
        return decoder_named(row["central_name"])([[1, 1, 0], [0, 1, 1]],
            channel_probs=[.1, .2, .15], backend="cuda", precision=precision, **options)
    plan = _plan(row["central_name"], precision, options)
    execution = ExecutionProfile(backend="cuda", num_threads=1)
    if route == "plan":
        return plan.compile([[1, 1, 0], [0, 1, 1]], channel_probs=[.1, .2, .15], execution=execution)
    stim = pytest.importorskip("stim")
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder
    name = row["central_name"]
    if name.startswith("Ensemble"):  # Vibe's matrix ensemble, by its repair
        cls = ldpc.Vibe
        options = vibe_order(options)
        route = dict(method="full", repair="lsd" if name.endswith("LsdDecoder") else
                     "osd" if name.endswith("OsdDecoder") else None)
    else:
        cls, route = getattr(ldpc, name), {}
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 D1\nerror(0.15) D1 L0")
    return SinterDecoder(cls, backend="cuda", precision=precision, num_threads=1, **route,
                         **options).compile_decoder_for_dem(dem=dem)


@pytest.mark.parametrize("route", ["constructor", "plan", "sinter"])
@pytest.mark.parametrize("schedule", ["SerialHorizontalCheckwise", "SerialVerticalBitwise"])
@pytest.mark.parametrize("row,precision,bounds", INTEGER_FRACTIONS)
@pytest.mark.parametrize("side", [0, 1])
def test_host_fraction_refusal_precedes_native_cuda_constructor(
        native_constructor_boundary, route, schedule, row, precision, bounds, side):
    invalid = bounds[side] + (-1 if side == 0 else 1)
    with pytest.raises(ValueError, match="fractional_bits"):
        construct_host_fraction(route, row, precision, invalid, schedule)


@pytest.mark.parametrize("route", ["constructor", "plan", "sinter"])
@pytest.mark.parametrize("schedule", ["SerialHorizontalCheckwise", "SerialVerticalBitwise"])
@pytest.mark.parametrize("row,precision,bounds", INTEGER_FRACTIONS)
@pytest.mark.parametrize("side", [0, 1, None])
def test_host_fraction_boundaries_forward_unchanged_and_defaults_are_left_to_the_native_rule(
        native_constructor_boundary, route, schedule, row, precision, bounds, side):
    fraction = None if side is None else bounds[side]
    with pytest.raises(NativeConstructorReached) as reached:
        construct_host_fraction(route, row, precision, fraction, schedule)
    options = reached.value.options
    # An omitted fraction reaches the native constructor unfilled: the per-format-and-schedule
    # default is resolved once, natively, and read back from the decoder.
    if fraction is None:
        assert "fractional_bits" not in options
    else:
        assert options["fractional_bits"] == fraction
    assert options["message_bits"] == (8 if precision == "i8" else 16)


def _layered_axis_admission_without_device():
    """Exercise the real CUDA resolver before unavailable-device selection."""
    from _helpers import ExecutionProfile

    h = ensemble_native.SerialEnsembleAxis.HorizontalChecks
    v = ensemble_native.SerialEnsembleAxis.VerticalBits
    # Distinct H/V dimensions catch applying a check colouring to bit orders.
    matrix = [[1, 1, 1, 1]] * 3
    asymmetric = [[1, 1, 0], [0, 0, 1]]  # H capacity 1!, V capacity 2!.
    cases = [
        (matrix, dict(axes=[h, v, h]), "cudaGetDevice"),  # Both generated families fit this graph.
        (matrix, dict(layered=False, axes=[h, v, h]), "cudaGetDevice"),
        (matrix, dict(layered=True, axes=[h, v, h]), "cudaGetDevice"),
        (matrix, dict(layered=True, axes=[v, h, v]), "cudaGetDevice"),
        (matrix, dict(layered=True, axes=[]), "cudaGetDevice"),
        (matrix, dict(layered=True, axes=[v]), "cudaGetDevice"),
        (matrix, dict(layered=True, ensemble_size=1, axes=[v]), "cudaGetDevice"),
        (matrix, dict(layered=True, axes=[h, v]), "axes must contain one entry"),
        (matrix, dict(layered=True, axes=[h, h]), "axes must contain one entry"),
        (matrix, dict(layered=True, axes=[h, v, h], layers=[[0], [1], [2]]),
         "cannot use one layers partition"),
        (asymmetric, dict(layered=True, axes=[h, v, v]), "cudaGetDevice"),
        (asymmetric, dict(layered=True, axes=[h, h, v]), "exceeds the 1 distinct layer orders"),
        (asymmetric, dict(layered=True, ensemble_size=4, axes=[h, v, v, v]),
         "exceeds the 2 distinct layer orders"),
    ]
    checked = 0
    for name in ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"):
        for precision in ("f32", "f64"):
            row = next(row for row in ROWS if row["central_name"] == name and row["dtype"] == precision)
            native = getattr(_core, row["cuda_bound_name"])
            for pcm, changes, message in cases:
                options = dict(max_iterations=3, ensemble_size=3, seed=69)
                options.update(changes)
                for route in ("native", "central", "plan"):
                    try:
                        if route == "native":
                            native(pcm, channel_llrs=[1.] * len(pcm[0]), **options)
                        elif route == "central":
                            decoder_named(name)(pcm, channel_llrs=[1.] * len(pcm[0]),
                                               backend="cuda", precision=precision, **options)
                        else:
                            plan = _plan(name, precision, options)
                            plan.compile(pcm, channel_llrs=[1.] * len(pcm[0]),
                                         execution=ExecutionProfile("cuda"))
                    except (ValueError, RuntimeError) as error:
                        assert message in str(error), (name, precision, route, changes, message, str(error))
                    else:
                        raise AssertionError((name, precision, route, "constructor unexpectedly returned"))
                    checked += 1
    assert checked == 234
    print(f"{checked} layered-axis hidden-device constructor refusals/canaries")


def _default_layering_without_device():
    from _helpers import ExecutionProfile

    cases = [([[1, 0], [0, 1]], 2, "exceeds the 1 distinct layer orders"),
             ([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], 3,
              "exceeds the 2 distinct layer orders")]
    checked = 0
    for repair in ("", "_lsd", "_osd"):
        name = {"": "EnsembleBpDecoder", "_lsd": "EnsembleBpLsdDecoder",
                "_osd": "EnsembleBpOsdDecoder"}[repair]
        for precision in ("f32", "f64"):
            row = next(row for row in ROWS if row["central_name"] == name and row["dtype"] == precision)
            native = getattr(_core, row["cuda_bound_name"])
            for matrix, count, refusal in cases:
                # An inferred layered cohort past the code's L! layer orders draws
                # the random family and reaches device selection; an explicit
                # layered=True still refuses by name before it.
                for layered in (None, False, True):
                    options = dict(max_iterations=3, ensemble_size=count)
                    if layered is not None:
                        options["layered"] = layered
                    for route in ("native", "central", "plan"):
                        if layered is True and route == "plan":
                            continue
                        message = refusal if layered is True else "cudaGetDevice"
                        explicit_off = layered
                        try:
                            if route == "native":
                                native(matrix, channel_llrs=[1.] * len(matrix[0]), **options)
                            elif route == "central":
                                decoder_named(name)(matrix, channel_llrs=[1.] * len(matrix[0]),
                                    precision=precision, backend="cuda", **options)
                            else:
                                _plan(name, precision, options).compile(
                                    matrix, channel_llrs=[1.] * len(matrix[0]), execution=ExecutionProfile("cuda"))
                        except (ValueError, RuntimeError) as error:
                            assert message in str(error), (name, precision, route, explicit_off, message, str(error))
                        else:
                            raise AssertionError("hidden-device constructor unexpectedly returned")
                        checked += 1
    for name in ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"):
        for precision in ("f32", "f64"):
            row = next(row for row in ROWS if row["central_name"] == name and row["dtype"] == precision)
            native = getattr(_core, row["cuda_bound_name"])
            for options in (
                dict(check_update=ldpc.BpCheckUpdate.ProductSumProbabilityRatios),
                dict(check_update=ldpc.BpCheckUpdate.ProductSumProbabilityRatios, layered=False),
                dict(schedule=ldpc.BpSchedule.Flooding),
                dict(schedule=ldpc.BpSchedule.SerialHorizontalCheckwise, layers=[[0, 2], [1]]),
            ):
                try:
                    native(cases[1][0], channel_llrs=[1.] * 4, max_iterations=3, **options)
                except (ValueError, RuntimeError) as error:
                    assert "cudaGetDevice" in str(error), (name, precision, options, str(error))
                else:
                    raise AssertionError("hidden-device constructor unexpectedly returned")
                checked += 1
    assert checked == 120
    print("120 default-layering hidden-device refusals/canaries")


@pytest.mark.parametrize("probe, expected", [
    ("_layered_axis_admission_without_device", "234 layered-axis hidden-device constructor refusals/canaries"),
    ("_default_layering_without_device", "120 default-layering hidden-device refusals/canaries"),
])
def test_layered_validation_precedes_device_selection(probe, expected):
    result = run_ldpc_python(
        "import runpy, sys\nrunpy.run_path(sys.argv[1])[sys.argv[2]]()",
        args=[str(Path(__file__).resolve()), probe],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout


def test_sector_cuda_omitted_layering_preparation():
    pytest.importorskip("stim")
    from test_sector_cuda import model

    # Preparation-only entry point; no CUDA device selection or decoder allocation.
    native = _core._SectorDecoderCuda
    weight = ensemble_native.SerialEnsembleColouring.WeightAscending
    native._validate(model()._native, interface_rule="minsum", layered_colouring=weight)
    with pytest.raises(ValueError, match="layered_colouring requires layered=True"):
        native._validate(model()._native, interface_rule="minsum", layered_colouring=weight, layered=False)


@pytest.mark.parametrize("precision,fraction", [("i8", 2), ("i16", 6)])
@pytest.mark.parametrize("schedule", ["Flooding", "SingleScanFlooding"])
@pytest.mark.parametrize("budget", [0, 1, 3])
def test_integer_flooding_python_boundary_matches_scalar_cpu(precision, fraction, schedule, budget):
    matrix = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    rows = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]], dtype=np.uint8)
    options = dict(channel_llrs=[-1., 1., .5], precision=precision,
                   fractional_bits=fraction, max_iterations=budget,
                   schedule=schedule, layered=False)
    cpu = ldpc.BpDecoder(matrix, backend="scalar", **options)
    gpu = ldpc.BpDecoder(matrix, backend="cuda", _use_cuda_graph=True, chunk_shots=3,
                         _sticky_posterior=False, collect_posteriors=True, **options)
    expected, posteriors, iterations, converged = [], [], [], []
    for syndrome in rows:
        expected.append(np.asarray(cpu.decode(syndrome)).copy())
        posteriors.append(np.asarray(cpu.log_prob_ratios).copy())
        iterations.append(cpu.iter)
        converged.append(cpu.converged)
        np.testing.assert_array_equal(gpu.decode(syndrome), expected[-1])
        np.testing.assert_array_equal(gpu.log_prob_ratios, posteriors[-1])
        assert gpu.iter == iterations[-1]
        assert gpu.converged == converged[-1]
    for _ in range(2):
        actual, actual_details = gpu.batch_decode(rows, details=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_details.iterations, iterations)
        np.testing.assert_array_equal(gpu.batch_posteriors, np.asarray(posteriors).reshape(-1))
        np.testing.assert_array_equal(gpu.batch_converged, converged)
