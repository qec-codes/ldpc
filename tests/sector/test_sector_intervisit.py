"""Binding contract for optional projected repair between sector visits.

Native literal-recurrence tests own the algorithm oracle. These checks cover
configuration, readback, wrapper routing and original-coordinate I/O.
"""

import numpy as np
import pytest


stim = pytest.importorskip("stim")
from ldpc.sector import SECTOR_ROUTES, SectorModel
from _helpers import sector_cuda_owner, SectorDecoder
from _circuits import circuit as packaged_circuit


def model():
    return SectorModel._from_dem(stim.DetectorErrorModel("""
        error(0.25) D0 L0
        error(0.25) D0 L1
        error(0.125) D2
        error(0.2) D1 L0
        error(0.2) D3 L1
        error(0.15) D1 D3 L0 L1
        error(1) D2 L1
    """), partition=[0, 0, 1, 1], decomposition="parent")


def recipe(**changes):
    return {**dict(interface_rule="exact", passes=4, iterations_per_pass=[1, 1, 1, 1],
                   layered=False, direction="sector_0_first", local_check_interval=0,
                   stop_at_first_valid=False, stop_at_first_valid_path=False,
                   intervisit_repair="every_visit"), **changes}


@pytest.mark.parametrize("rule", ["minsum", "exact"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_intervisit_binding_preserves_original_coordinates(precision, repair, rule):
    m = model()
    decoder = SectorDecoder(m, precision=precision, repair=repair,
                            backend="scalar", _force_lane_width=1, **recipe(interface_rule=rule))
    targets = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    h = np.zeros((m.detector_count, m.parent_count), dtype=np.uint8)
    logical = np.zeros((m.observable_count, m.parent_count), dtype=np.uint8)
    for col, parent in enumerate(m.parents):
        h[list(parent.detectors), col] = 1
        logical[list(parent.observables), col] = 1
    expected = np.stack([decoder.decode_correction(row).copy() for row in targets])
    physical, routes = decoder.batch_decode_correction(targets, num_threads=1, details=True)
    routes = routes.route
    np.testing.assert_array_equal(physical, expected)
    np.testing.assert_array_equal(physical @ h.T % 2, targets)
    assert decoder.counters["sector_repairs"] > 0
    assert SECTOR_ROUTES.index("sector_repair") in routes
    predictions, logical_routes = decoder.batch_decode(targets, num_threads=1, details=True)
    logical_routes = logical_routes.route
    np.testing.assert_array_equal(predictions, physical @ logical.T % 2)
    np.testing.assert_array_equal(logical_routes, routes)
    assert decoder.pass_plan()["repair_visits"] == [True] * 4


@pytest.mark.parametrize("rule", ["minsum", "exact"])
def test_soft_intervisit_cuda_matches_cpu(rule):
    m = model()
    options = recipe(interface_rule=rule, repair="lsd")
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True, **options)
    gpu = sector_cuda_owner(m, chunk_shots=5, **options)
    targets = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    physical, routes = gpu.batch_decode_correction(targets, details=True)
    routes = routes.route
    expected, expected_routes = cpu.batch_decode_correction(targets, num_threads=1, details=True)
    expected_routes = expected_routes.route
    np.testing.assert_array_equal(physical, expected)
    np.testing.assert_array_equal(routes, expected_routes)
    assert gpu.counters["sector_repairs"] == cpu.counters["sector_repairs"] > 0


@pytest.mark.parametrize("changes,match", [
    ({"intervisit_repair": "unknown"}, "intervisit_repair must"),
    ({"ensemble_size": 2, "stop_at_first_valid_path": True}, "intervisit_repair with paths > 1"),
])
def test_intervisit_invalid_recipes_reject(changes, match):
    options = recipe()
    options.update(changes)
    with pytest.raises((ValueError, RuntimeError), match=match):
        SectorDecoder(model(), **options)


# ----------------------------------------------------------------------------
# Selected-visit repair under a soft interface
# ----------------------------------------------------------------------------


# layered=False keeps the unlayered visit order on both backends.
RECIPE = dict(interface_rule="minsum", ensemble_size=1, passes=3, iterations_per_pass=[3, 5, 2], stop_at_first_valid=False, layered=False,
              repair="lsd")
KEYS = ("route", "valid", "cost", "path", "cycle")


@pytest.fixture(scope="module")
def superdense():
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3")
    shots = circuit.compile_detector_sampler(seed=20261005).sample(60_000).astype(np.uint8)
    shots = shots[shots.any(axis=1)][:2048]
    assert len(shots) == 2048
    return SectorModel.from_circuit(circuit), shots


def owner(model, backend, **options):
    if backend == "cpu":
        return SectorDecoder(model, **RECIPE, **options)
    return sector_cuda_owner(model, **RECIPE, **options)


def outcomes(decoder, shots):
    rows = []
    for syndrome in shots:
        bits = bytes(decoder.decode_correction(syndrome))
        rows.append((bits, {key: decoder.last_result[key] for key in KEYS}))
    return rows


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_every_visit_repair_keeps_every_terminal_candidate_and_bp_label(superdense, backend):
    model, shots = superdense
    terminal = outcomes(owner(model, backend), shots)
    every = outcomes(owner(model, backend, intervisit_repair="every_visit"), shots)
    if backend == "cuda":  # every-visit CUDA reproduces the CPU payload and selection metadata
        assert every == outcomes(owner(model, "cpu", precision="f32", intervisit_repair="every_visit"), shots)
    cheaper = rescued = repaired = 0
    for (t_bits, t), (e_bits, e) in zip(terminal, every, strict=True):
        assert e["valid"] or not t["valid"]
        if t["valid"]:
            assert e["cost"] <= t["cost"]
        cheaper += t["valid"] and e["cost"] < t["cost"]
        rescued += e["valid"] and not t["valid"]
        if e["route"] in ("threshold", "lift"):
            assert (e_bits, e) == (t_bits, t)
        elif e["route"] == "sector_repair":
            repaired += 1
            assert e["cycle"] >= 0
    # Fail loudly when the fixture stops separating every-visit from terminal-only repair.
    assert repaired > 0 and cheaper + rescued > 0, (backend, repaired, cheaper, rescued)
