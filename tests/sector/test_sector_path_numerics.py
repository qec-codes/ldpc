"""Per-path numerical recipes reach existing scalar/CUDA sector owners unchanged."""
import json
import pickle
import warnings

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import (
    all_syndromes, DecodingPlan, ExecutionProfile, mixed_paths, RepairOptions, rows_and_routes, rows_and_status,
    SectorDecoder, skip_without_cuda)
from ldpc.sector import SECTOR_ROUTES, SectorModel
from ldpc.window import SlidingWindowDecoder

stim = pytest.importorskip("stim")


def problem():
    dem = stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\n"
        "error(0.07) D2\nerror(0.15) D3 L0\nerror(0.04) D2 D3\n"
        "error(0.02) D0 D2\nerror(0.03) D1 D3\nerror(0.8) L0\nerror(1) D2")
    return dem, SectorModel.from_dem(dem, partition=[0, 1, 0, 1])


def assert_proof(model, corrections, routes, rows):
    for shot in np.flatnonzero(routes != SECTOR_ROUTES.index("unresolved")):
        proof = np.zeros(model.detector_count, dtype=np.uint8)
        for bit in np.flatnonzero(corrections[shot]):
            for detector in model.parents[bit].detectors:
                proof[detector] ^= 1
        np.testing.assert_array_equal(proof, rows[shot])


def compare(reference, candidate, model):
    for rows in (all_syndromes(), all_syndromes()[4::-1].copy(), all_syndromes()[:1]):
        for method in ("batch_decode_correction", "batch_decode"):
            expected = rows_and_routes(getattr(reference, method)(rows, num_threads=1, details=True))
            actual = rows_and_routes(getattr(candidate, method)(rows, num_threads=1, details=True))
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            if method == "batch_decode_correction":
                assert_proof(model, *actual, rows)
    np.testing.assert_array_equal(reference.decode_correction(all_syndromes()[1]), candidate.decode_correction(all_syndromes()[1]))
    np.testing.assert_array_equal(reference.decode(all_syndromes()[1]), candidate.decode(all_syndromes()[1]))


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("precision,fraction", [("f32", None), ("i8", 2), ("i16", 6)])
def test_uniform_path_recipe_equals_scalar_options(backend, axis, precision, fraction):
    skip_without_cuda(backend)
    _, model = problem()
    options = dict(backend=backend, ensemble_size=2, layered=True, axes=axis, passes=3,
                   iterations_per_pass=[3, 5, 2], interface_rule="minsum", stop_at_first_valid_path=False)
    reference = SectorDecoder(model, precision=precision, fractional_bits=fraction,
                              min_sum_normalization=.75, **options)
    recipe = dict(precision=["f32" if fraction is None else precision] * 2,
                  fractional_bits=[0 if fraction is None else fraction] * 2,
                  min_sum_normalization=[.75, .75])
    candidate = SectorDecoder(model, **options, **recipe)
    compare(reference, candidate, model)
    assert all(candidate.explain()["options"][key] == value for key, value in recipe.items())
    assert all(candidate.explain()["numerical_policy"][key] == value for key, value in recipe.items())
    clone = SectorDecoder(model, **candidate.explain()["options"])
    compare(candidate, clone, model)
    recipe["fractional_bits"][0] = 99
    candidate.explain()["options"]["fractional_bits"][0] = 99
    assert candidate.explain()["options"]["fractional_bits"][0] != 99
    assert "fractional_bits" in candidate.explain()["description"]


@pytest.mark.parametrize("repair", ["lsd", "osd"])
@pytest.mark.parametrize("fractions", [[0, 0, 5], [0, 3, 8]])
@pytest.mark.parametrize("node", ["off", "force"])
def test_mixed_cuda_paths_match_scalar_and_direct_plan(repair, fractions, node):
    skip_without_cuda("cuda")
    _, model = problem()
    options = dict(mixed_paths(model), interface_rule="minsum",
                   repair=repair, stop_at_first_valid_path=False,
                   precision=["f32", "i8", "i16"],
                   fractional_bits=fractions,
                   min_sum_normalization=[1., .5, .75])
    cpu = SectorDecoder(model, backend="scalar", _cuda_twin=True, **options)  # the CUDA owner's CPU twin
    execution = dict(chunk_shots=3, use_cuda_graph=True, node_lane_mode=node)
    gpu = SectorDecoder(model, backend="cuda", **execution, **options)
    compare(cpu, gpu, model)
    for path in range(3):
        assert cpu.pass_plan(path) == gpu.pass_plan(path)
    plan_options = {key: value for key, value in options.items() if key != "repair"}
    plan = DecodingPlan("vibe", options={**plan_options, "method": "sector_passing"}, repair=RepairOptions(repair))
    compiled = plan.compile(model, execution=ExecutionProfile(backend="cuda", options=execution))
    for a, b in zip(rows_and_routes(gpu.batch_decode_correction(all_syndromes(), details=True)),
                    rows_and_routes(compiled._decoder.batch_decode_correction(all_syndromes(), details=True)), strict=True):
        np.testing.assert_array_equal(a, b)


def test_mixed_cuda_paths_with_an_int8_path_match_the_cpu():
    """Float and int8 paths share the exact rule's prefix scratch: every
    path's slot stays its own on 512 superdense d5 shots."""
    skip_without_cuda("cuda")
    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    model = SectorModel.from_circuit(circuit)
    sampled = circuit.compile_detector_sampler(seed=5).sample(2048).astype(np.uint8)
    shots = np.ascontiguousarray(np.vstack([sampled[:4], sampled[sampled.any(axis=1)]])[:512])
    options = dict(ensemble_size=3, precision=["f32", "i8", "f32"], fractional_bits=[0, 2, 0],
                   stop_at_first_valid_path=False, interface_rule="exact")
    cpu = SectorDecoder(model, _cuda_twin=True, **options)  # the CUDA owner's CPU twin
    gpu = SectorDecoder(model, backend="cuda", **options)
    for a, b in zip(rows_and_routes(cpu.batch_decode_correction(shots, details=True)), rows_and_routes(gpu.batch_decode_correction(shots, details=True)), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
@pytest.mark.parametrize("changes", [
    {"precision": ["f32"]},
    {"precision": ["f32", "i4", "i16"]},
    {"fractional_bits": [0, 7, 6]},
    {"fractional_bits": [1, 2, 6]},
    {"fractional_bits": [0, 2, 4]},
    {"fractional_bits": [0, True, 6]},
    {"fractional_bits": [0, 2.5, 6]},
    {"min_sum_normalization": [1., 0., 1.]},
    {"min_sum_normalization": [1., float("inf"), 1.]},
    {"min_sum_normalization": [1., 2., 1.]},
    {"min_sum_normalization": [1.]},
])
def test_path_numeric_refusals_share_preparation(backend, changes):
    skip_without_cuda(backend)
    _, model = problem()
    options = dict(backend=backend, ensemble_size=3, interface_rule="minsum",
                   precision=["f32", "i8", "i16"],
                   fractional_bits=[0, 2, 6],
                   min_sum_normalization=[1., .5, .75])
    options.update(changes)
    for construct in (SectorDecoder, SectorDecoder._validate_preparation):
        with pytest.raises((ValueError, TypeError)):
            construct(model, **options)


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
@pytest.mark.parametrize("paths,expected", [
    (["i8", "i8"], [1, 1]),
    (["f32", "i8", "i16"], [0, 1, 6]),
    (["i8", "i16"], [1, 6]),
])
def test_omitted_path_widths_resolve_by_each_paths_format(backend, paths, expected):
    """An omitted per-path width is the path's own format's, not the scalar's.

    A path that keeps the owner's store takes its scale; any other path takes
    its own format's default, never a floating owner's unread six, which an
    int8 path would run as Q1.6. The resolved vector reads back and decodes
    exactly as the explicit one.
    """
    skip_without_cuda(backend)
    _, model = problem()
    options = dict(backend=backend, ensemble_size=len(paths), passes=3, iterations_per_pass=[3, 5, 2], layered=True,
                   interface_rule="minsum", stop_at_first_valid_path=False,
                   precision=paths)
    omitted = SectorDecoder(model, **options)
    explicit = SectorDecoder(model, fractional_bits=expected, **options)
    assert omitted.explain()["options"]["fractional_bits"] == expected
    compare(explicit, omitted, model)
    compare(omitted, SectorDecoder(model, **omitted.explain()["options"]), model)


I8F3 = dict(precision="i8", fractional_bits=3)


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
@pytest.mark.parametrize("override,plain", [
    (dict(precision=["i8"], fractional_bits=[3]), I8F3),
    (dict(precision="i8", fractional_bits=[3]), I8F3),
    (dict(precision=["f32"]), dict(precision="f32")),
])
def test_uniform_paths_report_the_format_that_runs(backend, override, plain):
    skip_without_cuda(backend)
    _, model = problem()

    def build(**options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ldpc._decoders.quantization._reset_registry()
            decoder = SectorDecoder(model, backend=backend, ensemble_size=1, **options)
        # The registry key is the warned outcome: format, route, class, level and reasons.
        return decoder, [w.message.report["registry_key"] for w in caught
                         if issubclass(w.category, ldpc.QuantizationWarning)]

    reference, expected = build(**plain)
    candidate, emitted = build(**override)
    assert candidate.quantization == reference.quantization and emitted == expected
    assert (candidate.quantization["token"] == "i8f3") if plain is I8F3 else candidate.quantization is None


def test_the_owner_record_follows_no_paths_rule():
    """A cohort of one format reports its format under the owner's own rule, whichever path is listed first.

    A hard path on its own exact rule beside min-sum soft paths runs its own
    marginal; its path record says so, and the owner's record stays the
    min-sum store the owner's priors come from.
    """
    # Multi-parent groups (the two rules' marginals differ) and an observable through sector 0, as hard_reweight needs.
    dem = stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1 L0\nerror(0.07) D2\nerror(0.15) D3\n"
        "error(0.04) D2 D3\nerror(0.02) D0 D2 L0\nerror(0.03) D1 D3\nerror(0.05) D0 D2 L0\nerror(0.06) D1 D3")
    model = SectorModel.from_dem(dem, partition=[0, 1, 0, 1])
    common = dict(passes=3, iterations_per_pass=[3, 5, 2], layered=True, stop_at_first_valid_path=False, precision="i16",
                  interface_rule="minsum")
    hard_first = SectorDecoder(model, ensemble_size=2, prior_policy=["hard_reweight", "feedback"],
                               interface_rule=["exact", "minsum"], **{k: v for k, v in common.items() if k != "interface_rule"})
    soft_first = SectorDecoder(model, ensemble_size=2, prior_policy=["feedback", "hard_reweight"],
                               interface_rule=["minsum", "exact"], **{k: v for k, v in common.items() if k != "interface_rule"})
    plain = SectorDecoder(model, ensemble_size=2, **common)
    assert hard_first.quantization == soft_first.quantization
    assert plain.quantization["interface"] == "minsum"
    assert hard_first.path_quantization == soft_first.path_quantization[::-1]
    assert hard_first.path_quantization[0]["interface"] == "exact"


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_mixed_path_cohort_reads_back_the_store_each_path_runs(backend):
    """A mixed per-path cohort reads back one record per path, the plain owner's of that format."""
    skip_without_cuda(backend)
    _, model = problem()
    common = dict(backend=backend, passes=5, iterations_per_pass=[2, 3, 2, 2, 1], layered=True, interface_rule="minsum",
                  stop_at_first_valid_path=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ldpc._decoders.quantization._reset_registry()
        mixed = SectorDecoder(model, ensemble_size=3, precision=np.array(["f32", "i8", "i16"]),
                              fractional_bits=[0, 2, 6], min_sum_normalization=[1., .5, .75],
                              **common)
    # One construction warning per integer path store.
    assert sum(issubclass(w.category, ldpc.QuantizationWarning) for w in caught) == 2
    plain = tuple(SectorDecoder(model, ensemble_size=1, precision=precision, fractional_bits=fraction,
                                min_sum_normalization=alpha, **common).quantization
                  for precision, fraction, alpha in (("f32", None, 1.), ("i8", 2, .5), ("i16", 6, .75)))
    assert plain[0] is None and plain[1]["token"] == "i8f2" and plain[2]["token"] == "i16f6"
    assert mixed.path_quantization == plain
    uniform = SectorDecoder(model, ensemble_size=2, precision="i8", fractional_bits=2, **common)
    assert uniform.path_quantization == (uniform.quantization,) * 2


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_path_numeric_sinter_roundtrip_and_detached_recipe(backend):
    skip_without_cuda(backend)
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder
    dem, model = problem()
    # The observables split over both sectors and the paths take the min-sum interface: the syndrome proof and
    # the feedback prior over Vibe's recipe.
    options = dict(backend=backend, ensemble_size=3, passes=5, iterations_per_pass=[2, 3, 2, 2, 1], layered=True,
                   _interface_rule="minsum", prior_policy="feedback", proof="syndrome",
                   stop_at_first_valid_path=False,
                   precision=["f32", "i8", "i16"],
                   fractional_bits=np.array([0, 2, 6]),
                   min_sum_normalization=np.array([1., .5, .75]))
    direct = ldpc.Vibe(model, method="sector_passing", member_cutoff="complete_round", **options)
    adapter = SinterDecoder(ldpc.Vibe, method="sector_passing", partition=[0, 1, 0, 1], _max_batch_shots=3,
                            **options)
    json.dumps(adapter.configuration())
    clone = pickle.loads(pickle.dumps(adapter))
    assert clone == adapter and hash(clone) == hash(adapter)
    options["precision"][0] = "i8"
    adapter.configuration()["fractional_bits"][0] = 99
    assert clone.configuration() == adapter.configuration()
    compiled = clone.compile_decoder_for_dem(dem=dem)
    expected = direct.batch_decode(all_syndromes())
    actual = compiled.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(all_syndromes(), axis=1, bitorder="little"))
    np.testing.assert_array_equal(actual, np.packbits(expected, axis=1, bitorder="little"))


def test_float_paths_retain_f64_interface():
    _, model = problem()
    options = dict(backend="scalar", precision="f64", ensemble_size=2, axes="vertical",
                   interface_rule="minsum", min_sum_normalization=.75)
    reference = SectorDecoder(model, **options)
    candidate = SectorDecoder(model, **dict(options, precision=["f64"] * 2, fractional_bits=[0, 0],
                                             min_sum_normalization=[.75, .75]))
    compare(reference, candidate, model)
    assert candidate.precision == "f64"


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_window_plan_preserves_path_numerics(backend):
    skip_without_cuda(backend)
    from _helpers import WindowOptions
    _, model = problem()
    recipe = dict(precision=["f32", "i8", "i16"],
                  fractional_bits=[0, 2, 6], min_sum_normalization=[1., .5, .75])
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", ensemble_size=3, iterations_per_pass=[3, 5, 2], interface_rule="minsum",
        **recipe), window=WindowOptions(window=2, rounds=3, chunk_shots=3))
    # Against CUDA the CPU twin (the CUDA owner's repair rules, without the first-stage repair).
    twin = {"_cuda_twin": True} if backend == "cuda" else {}
    cpu = DecodingPlan("vibe", options=dict(plan.options, method="sector_passing", precision=plan.precision, **twin), window=plan.window).compile(
        model, detector_rounds=[0, 0, 1, 1], execution=ExecutionProfile(backend="scalar"))
    candidate = plan.compile(model, detector_rounds=[0, 0, 1, 1],
                       execution=ExecutionProfile(backend=backend))
    for inner in candidate._decoder._inners:
        assert all(inner.explain()["options"][key] == value for key, value in recipe.items())
    for method in ("batch_decode_correction", "batch_decode"):
        for a, b in zip(rows_and_status(getattr(cpu._decoder, method)(all_syndromes(), details=True)),
                        rows_and_status(getattr(candidate._decoder, method)(all_syndromes(), details=True)), strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_mixed_path_recipe_reaches_repair_and_proves_original_syndrome(repair):
    skip_without_cuda("cuda")
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=3,
                                     after_clifford_depolarization=.02)
    model = SectorModel.from_circuit(circuit)
    rows, _ = circuit.compile_detector_sampler(seed=73).sample(48, separate_observables=True)
    rows = rows.astype(np.uint8)
    # A single iteration leaves work for the existing repair owner.
    options = dict(ensemble_size=3, passes=2, iterations_per_pass=[1, 1], axes="vertical", layered=True,
                   interface_rule="minsum", repair=repair, stop_at_first_valid_path=False,
                   precision=["f32", "i8", "i16"],
                   fractional_bits=[0, 2, 6], min_sum_normalization=[1., .5, .75])
    cpu = SectorDecoder(model, backend="scalar", _cuda_twin=True, **options)  # the CUDA owner's CPU twin
    gpu = SectorDecoder(model, backend="cuda", chunk_shots=7, node_lane_mode="force",
                        use_cuda_graph=True, **options)
    for method in ("batch_decode_correction", "batch_decode"):
        expected = rows_and_routes(getattr(cpu, method)(rows, num_threads=1, details=True))
        actual = rows_and_routes(getattr(gpu, method)(rows, details=True))
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        assert cpu.counters["sector_repairs"] > 0
        assert gpu.counters["sector_repairs"] > 0
        if method == "batch_decode_correction":
            assert_proof(model, *actual, rows)


# ----------------------------------------------------------------------------
# node_lane_mode is a CUDA execution lever of the sector decoder
# ----------------------------------------------------------------------------


REFUSAL = "^CUDA execution options require backend='cuda': node_lane_mode$"


def model():
    dem = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D2 D3")
    return SectorModel.from_dem(dem, partition=[0, 1, 0, 1])


@pytest.mark.parametrize("mode", ["off", "force"])
def test_cpu_sector_refuses_node_lane_mode_as_a_cuda_option(mode):
    problem = model()
    for entry in (SectorDecoder, SectorDecoder._validate_preparation):
        with pytest.raises(ValueError, match=REFUSAL):
            entry(problem, node_lane_mode=mode)
    with pytest.raises(ValueError, match=REFUSAL):
        SlidingWindowDecoder._from_sector(problem, [0, 0, 1, 1], window=2, node_lane_mode=mode)
    assert "node_lane_mode" not in SectorDecoder(problem).explain()["options"]


def test_cpu_sector_plans_refuse_node_lane_mode_as_a_cuda_execution_option():
    plan = DecodingPlan("vibe", options={"method": "sector_passing", "ensemble_size": 2})
    with pytest.raises(ValueError, match="node_lane_mode is not accepted"):
        plan.compile(model(), execution=ExecutionProfile("auto", 1, options={"node_lane_mode": "force"}))


def test_the_arrival_form_runs_node_lanes_as_the_scalar_table():
    # Superdense d7's horizontal int16 orders take node-lane layouts, under member_cutoff='arrival' too: one shot on
    # one worker (a deterministic route) answers as the scalar table, which has no node lanes, does.
    import numpy as np
    from ldpc.recommended import _sector_options
    circuit = packaged_circuit("superdense_uniform_d7_p1e-3")
    syndromes = np.ascontiguousarray(circuit.compile_detector_sampler(seed=7).sample(40).astype(np.uint8))
    problem = SectorModel.from_circuit(circuit)
    config = dict(_sector_options(problem, False, False)[0], correction_limit=1, member_cutoff="arrival")
    lanes, scalar = SectorDecoder(problem, **config), SectorDecoder(problem, backend="scalar", **config)
    for row in syndromes:
        np.testing.assert_array_equal(lanes.decode(row, num_threads=1), scalar.decode(row, num_threads=1))
