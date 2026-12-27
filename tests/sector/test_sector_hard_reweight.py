"""The sector decoder's hard-reweight exchange and mixed soft/hard cohorts.

``prior_policy='hard_reweight'``, ``hard_reweight_weight``, ``prior_policy``
and ``interface_rule`` lower to the native ``SectorOptions`` fields; the
native suite (``sector_hard_reweight_probe``) holds their decoding
contracts. These tests pin the Python surface: lowering, read-back and the named refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from _circuits import both_sides_dem, circuit as packaged_circuit, surface_circuit
from _helpers import rows_and_flags, rows_and_routes, sector_cuda_owner as cuda_owner, SectorDecoder, skip_without_cuda

stim = pytest.importorskip("stim")

PATHS = 4
SOFT_HARD = ["feedback", "hard_reweight"] * (PATHS // 2)


@pytest.fixture(scope="module")
def surface():
    circuit = surface_circuit(p=0.01)
    shots = circuit.compile_detector_sampler(seed=5).sample(300).astype(np.uint8)
    return SectorModel.from_circuit(circuit), shots[shots.any(axis=1)][:120]


def _decode(decoder, shots):
    return [np.asarray(part) for part in rows_and_routes(decoder.batch_decode_correction(shots, num_threads=1, details=True))]


def test_hard_reweight_reads_back_and_counts_its_auxiliary_repairs(surface):
    model, shots = surface
    decoder = SectorDecoder(model, ensemble_size=PATHS, prior_policy="hard_reweight", hard_reweight_weight=0.5)
    options = decoder.explain()["options"]
    assert options["prior_policy"] == "hard_reweight" and options["hard_reweight_weight"] == 0.5
    assert decoder.explain()["numerical_policy"]["exact_math"] == "double"
    decoder.batch_decode_correction(shots, num_threads=1)
    counters = decoder.counters
    assert 0 <= counters["auxiliary_repair_valid"] <= counters["auxiliary_repairs"] <= counters["sector_repairs"]


def _strengths(decoder):
    """The strength that each compiled decoder of a whole problem, of its two halves or of its windows reads back."""
    window = getattr(decoder, "_decoder", None)
    parts = getattr(decoder, "_halves", None) or ([decoder] if window is None else window._inners)
    return [part.explain()["options"]["hard_reweight_weight"] for part in parts]


@pytest.mark.parametrize("keywords", [{}, {"method": "sector_passing"}, {"window": 2}])
def test_the_strength_of_the_hard_paths_is_three_quarters_by_default(surface, keywords):
    """On one logical sector, in windows and on the two halves of a problem with an observable in each sector."""
    model, shots = surface
    halves = both_sides_dem(0.03)
    problems = [(surface_circuit(p=0.01), shots), (halves, halves.compile_sampler(seed=3).sample(200)[0])]
    for problem, given in problems[:1 if "window" in keywords else 2]:
        default, named = ldpc.Vibe(problem, **keywords), ldpc.Vibe(problem, hard_reweight_weight=0.75, **keywords)
        parts = default._decoder.plan.window_count if "window" in keywords else 2 if problem is halves else 1
        assert _strengths(default) == _strengths(named) == [0.75] * parts
        assert problem is not halves or _strengths(ldpc.Vibe(problem, hard_reweight_weight=0.5, **keywords)) == [0.5] * 2
        np.testing.assert_array_equal(default.batch_decode(given), named.batch_decode(given))
        if "window" not in keywords:
            assert default.explain()["options"] == named.explain()["options"]


@pytest.mark.parametrize("backend", ["auto", "cuda"])
@pytest.mark.parametrize("precision", ["f32", "i16", "i8"])
@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_a_named_strength_reaches_the_hard_paths(surface, weight, precision, backend):
    from ldpc.sinter_decoder import SinterDecoder

    skip_without_cuda(backend)
    if backend == "cuda" and precision != "f32":
        pytest.skip("CUDA runs hard paths in floating point")
    circuit, (_, shots) = surface_circuit(p=0.01), surface
    keywords = dict(hard_reweight_weight=weight, precision=precision, backend=backend)
    decoder = ldpc.Vibe(circuit, **keywords)
    assert _strengths(decoder) == [weight]
    rows = decoder.batch_decode(shots, details=True)
    assert rows[1].converged.all()
    again = ldpc.Vibe.from_configuration(circuit, decoder.configuration())
    np.testing.assert_array_equal(again.batch_decode(shots), rows[0])
    assert SinterDecoder(ldpc.Vibe, **keywords).configuration()["hard_reweight_weight"] == weight
    windowed = ldpc.Vibe(circuit, window=2, **keywords)
    assert _strengths(windowed) == [weight] * windowed._decoder.plan.window_count
    assert windowed.batch_decode(shots).shape == rows[0].shape
    for cls in (ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder):
        single = cls(circuit, method="sector_passing", prior_policy="hard_reweight", **keywords)
        assert _strengths(single) == [weight] and single.precision == precision
        single.batch_decode(shots)


def test_the_strength_is_refused_out_of_range_and_without_a_hard_path():
    circuit = surface_circuit(p=0.01)
    for weight in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match=r"hard_reweight_weight must be in \(0, 1\]"):
            ldpc.Vibe(circuit, hard_reweight_weight=weight)
    for policy in ("feedback", ["feedback"] * 8):
        with pytest.raises(ValueError, match="require prior_policy = hard_reweight"):
            ldpc.Vibe(circuit, hard_reweight_weight=0.5, prior_policy=policy, precision="f32")
    with pytest.raises(TypeError, match="unexpected keyword '_hard_reweight_weight'"):
        ldpc.Vibe(circuit, _hard_reweight_weight=0.5)


def test_uniform_per_path_policies_are_the_scalar_policy(surface):
    """A per-path list naming one policy for every path decodes as that scalar policy, byte for byte."""
    model, shots = surface
    for policy in ("feedback", "hard_reweight"):
        scalar = SectorDecoder(model, ensemble_size=PATHS, prior_policy=policy)
        listed = SectorDecoder(model, ensemble_size=PATHS, prior_policy=[policy] * PATHS)
        assert listed.explain()["options"]["prior_policy"] == [policy] * PATHS
        assert listed.explain()["options"]["interface_rule"] == ["exact"] * PATHS
        for expected, actual in zip(_decode(scalar, shots), _decode(listed, shots), strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_one_hard_path_among_others_takes_the_strength():
    """At the strength named, a list of hard paths decodes as the scalar policy, and one hard path moves rows."""
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3", p="0.02")
    model, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=5).sample(200).astype(np.uint8)
    rows = []
    for weight in (0.5, 1.0):
        keywords = dict(ensemble_size=2, hard_reweight_weight=weight)
        scalar, listed, mixed = (_decode(SectorDecoder(model, prior_policy=policy, **keywords), shots)[0]
                                 for policy in ("hard_reweight", ["hard_reweight"] * 2, SOFT_HARD[:2]))
        np.testing.assert_array_equal(listed, scalar)
        rows.append(mixed)
    assert np.any(rows[0] != rows[1])


def test_a_mixed_cohort_reads_back_its_paths_and_resolves_the_lane_route(surface):
    model, shots = surface
    mixed = SectorDecoder(model, ensemble_size=PATHS, prior_policy=SOFT_HARD)
    options = mixed.explain()["options"]
    assert options["ensemble_size"] == PATHS and options["prior_policy"] == SOFT_HARD
    # float32 selects exact_math='lane' where a soft path runs the exact rule ...
    assert mixed.explain()["numerical_policy"]["exact_math"] == "lane"
    # ... and the double route where every soft path runs min-sum.
    minsum = SectorDecoder(model, ensemble_size=PATHS, prior_policy=SOFT_HARD,
                           interface_rule=["minsum", "exact"] * (PATHS // 2))
    assert minsum.explain()["numerical_policy"]["exact_math"] == "double"
    assert minsum.explain()["options"]["interface_rule"] == ["minsum", "exact"] * (PATHS // 2)
    bits, routes = mixed.batch_decode_correction(shots, num_threads=1, details=True)
    routes = routes.route
    assert bits.shape == (len(shots), model.parent_count) and routes.shape == (len(shots),)


@pytest.mark.parametrize("precision", ["i16", "i8"])
def test_integer_mixed_history_publishes_the_same_logicals_on_each_cpu_route(surface, precision):
    """The mixed P8 history recipe decodes through integer local state and reaches repair."""
    model, shots = surface
    decoder = SectorDecoder(
        model, precision=precision, layered=True, min_sum_normalization=0.875,
        ensemble_size=8, prior_policy=["feedback", "hard_reweight"] * 4,
        hard_reweight_weight=0.75, proof="logical_sector", stop_at_first_valid=True,
        iterations_per_pass=[1, 2, 4], llr_history="round_minimum")
    assert decoder.precision == precision and decoder.explain()["options"]["llr_history"] == "round_minimum"
    expected, routes = decoder.batch_decode(shots, num_threads=1, details=True)
    routes = routes.route
    assert decoder.counters["sector_repairs"] > 0
    actual, threaded_routes = decoder.batch_decode(shots, num_threads=4, details=True)
    threaded_routes = threaded_routes.route
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(threaded_routes, routes)
    singles = np.stack([decoder.decode(row, num_threads=1) for row in shots])
    np.testing.assert_array_equal(singles, expected)


@pytest.mark.parametrize("storage", [
    dict(precision=["f32", "i16"]),
    dict(precision=["i8", "f32"]),
])
@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_mixed_integer_history(surface, storage):
    model, shots = surface
    decoder = cuda_owner(model, ensemble_size=2, llr_history="round_minimum", **storage)
    actual, status = decoder.batch_decode(shots, details=True)
    status = status.route
    for got, want in zip(rows_and_routes(decoder.batch_decode(shots, details=True)), (actual, status)):
        np.testing.assert_array_equal(got, want)
    assert decoder.explain()["options"]["llr_history"] == "round_minimum"


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("intervisit", ["off", "every_visit"])
@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_soft_integer_history(surface, precision, intervisit):
    model, shots = surface
    decoder = cuda_owner(model, precision=precision, ensemble_size=2,
                            stop_at_first_valid_path=False, proof="logical_sector",
                            iterations_per_pass=[1, 2, 4], llr_history="round_minimum",
                            intervisit_repair=intervisit, chunk_shots=7, stream_chunks=True)
    assert decoder.explain()["options"]["llr_history"] == "round_minimum"
    decoder.batch_decode(shots[:1])
    small = decoder.device_bytes_held
    expected, routes = decoder.batch_decode(shots, details=True)
    routes = routes.route
    held = decoder.device_bytes_held
    assert held >= small > 0
    actual, repeated_routes = decoder.batch_decode(shots, details=True)
    repeated_routes = repeated_routes.route
    assert decoder.device_bytes_held == held
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(repeated_routes, routes)
    np.testing.assert_array_equal(np.stack([decoder.decode(row) for row in shots]), expected)
    decoder.trim()
    assert decoder.device_bytes_held == decoder._native.pinned_workspace_bytes == 0
    for actual, wanted in zip(rows_and_routes(decoder.batch_decode(shots, details=True)), (expected, routes)):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_integer_history_keeps_hard_refusal(surface, precision):
    model, _ = surface
    with pytest.raises(ValueError, match="hard_reweight require.*floating local state"):
        SectorDecoder(model, backend="cuda", precision=precision, llr_history="round_minimum",
                      prior_policy="hard_reweight", passes=4)
    with pytest.raises(ValueError, match=f"^Vibe: precision='{precision}' with backend='cuda' needs prior_policy='feedback'"):
        ldpc.Vibe(model, backend="cuda", precision=precision)


@pytest.mark.parametrize("changes,message", [
    (dict(prior_policy="hard_reweight", interface_rule="minsum"), "reads no interface rule"),
    (dict(prior_policy="hard_reweight", passes=2), "requires passes > 2"),
    (dict(prior_policy=SOFT_HARD, interface_rule=["exact", "minsum"] * (PATHS // 2)),
     "reads no interface rule"),
    (dict(prior_policy=SOFT_HARD[:-1]), "require one entry per path"),
    (dict(prior_policy=["feedback", "fixed_marginals"] * (PATHS // 2)), "'feedback' or 'hard_reweight'"),
    (dict(hard_reweight_weight=0.5), "require prior_policy = hard_reweight"),
])
def test_named_refusals(surface, changes, message):
    model, _ = surface
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, ensemble_size=PATHS, **changes)


def test_a_window_model_decodes_with_hard_reweight():
    from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.01)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    model = SectorModel.from_circuit(circuit)
    decoder = SlidingWindowDecoder._from_sector(model, rounds, window=2, proof="syndrome",
                                               ensemble_size=PATHS, prior_policy=SOFT_HARD)
    shots = circuit.compile_detector_sampler(seed=731).sample(32)
    bits, satisfied = decoder.batch_decode_correction(shots, num_threads=1, details=True)
    satisfied = satisfied.converged
    h = np.zeros((model.detector_count, model.parent_count), dtype=np.uint8)
    for column, parent in enumerate(model.parents):
        h[list(parent.detectors), column] = 1
    assert satisfied.all()
    np.testing.assert_array_equal((h @ bits.T).T % 2, shots)


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("aggregate", ["first_two", "combined", "both"])
@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_integer_history_row_repair(surface, precision, aggregate):
    model, shots = surface
    decoder = cuda_owner(model, precision=precision, llr_history="round_minimum",
        ensemble_size=8, stop_at_first_valid_path=True, failure_aggregate=aggregate, chunk_shots=7)
    bits = decoder.batch_decode_correction(shots)
    h = np.zeros((model.detector_count, model.parent_count), dtype=np.uint8)
    for col, parent in enumerate(model.parents):
        h[list(parent.detectors), col] ^= 1
    np.testing.assert_array_equal((h @ bits.T).T % 2, shots)


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("width", [2, "full"])
@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_integer_history_window_lifecycle(precision, width):
    from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.01)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    if width == "full":
        width = int(np.max(rounds)) + 1
    model = SectorModel.from_circuit(circuit)
    decoder = SlidingWindowDecoder._from_sector(model, rounds, window=width, backend="cuda",
        precision=precision, ensemble_size=2, stop_at_first_valid_path=False,
        llr_history="round_minimum", chunk_shots=3, use_cuda_graph=True)
    shots, _ = circuit.compile_detector_sampler(seed=618).sample(7, separate_observables=True)
    expected = rows_and_flags(decoder.batch_decode(shots, details=True))
    for count in (1, 7, 2, 0, 7):
        for actual, wanted in zip(rows_and_flags(decoder.batch_decode(shots[:count], details=True)), expected):
            np.testing.assert_array_equal(actual, wanted[:count])
    decoder.trim()
    for actual, wanted in zip(rows_and_flags(decoder.batch_decode(shots, details=True)), expected):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.skipif(not hasattr(ldpc._core, "_SectorDecoderCuda"), reason="a CUDA build is required")
def test_cuda_admits_the_mixed_cohort(surface):
    if not ldpc._decoder_support_matrix()["BpDecoder"].get("cuda"):
        pytest.skip("this build has no CUDA BpDecoder")
    model, shots = surface
    gpu = cuda_owner(model, ensemble_size=PATHS, prior_policy=SOFT_HARD)
    assert gpu.explain()["options"]["prior_policy"] == SOFT_HARD
    bits, routes = gpu.batch_decode_correction(shots, details=True)
    routes = routes.route
    assert np.asarray(bits).shape == (len(shots), model.parent_count)
