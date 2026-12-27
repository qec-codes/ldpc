"""Per-path local axes on the sector decoder (``SectorDecoder(axes=...)``).

What is pinned here, on the committed superdense d3 circuit:

* a uniform list decodes exactly as ``axes=`` does, at every CPU precision;
* a mixed cohort runs each axis's own generated family, a path taking the
  entry of its rank among the paths on its axis: the same bytes as those
  orders given one by one;
* a mixed cohort proves every published syndrome at f32, i16 and i8 and
  beside the per-path and selection options, one worker equals two and a
  single shot equals its batch row;
* the axes read back, and the refusals are named.
"""

from __future__ import annotations


import numpy as np
import pytest

stim = pytest.importorskip("stim")

from ldpc.schedules import AxisScheduleSpec  # noqa: E402
from ldpc.sector import SECTOR_ROUTES, SectorModel  # noqa: E402
from _circuits import circuit as packaged_circuit
from _helpers import parent_syndrome as _syndrome_of, SectorDecoder

_CIRCUIT = "superdense_uniform_d3_p1e-3"
_MIXED = ["horizontal", "vertical", "horizontal", "horizontal", "vertical", "horizontal"]


@pytest.fixture(scope="module")
def problem() -> tuple[SectorModel, np.ndarray]:
    circuit = packaged_circuit(_CIRCUIT)
    dets = circuit.compile_detector_sampler(seed=803).sample(400).astype(np.uint8)
    return SectorModel.from_circuit(circuit), np.ascontiguousarray(dets)


def _payload(decoder: SectorDecoder, dets: np.ndarray, threads: int = 1) -> bytes:
    bits, routes = decoder.batch_decode_correction(dets, num_threads=threads, details=True)
    routes = routes.route
    return bits.tobytes() + routes.tobytes()


@pytest.mark.parametrize("precision", ["f32", "i16", "i8"])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_a_uniform_list_decodes_as_its_axis(problem, axis: str, precision: str) -> None:
    model, dets = problem
    listed = SectorDecoder(model, precision=precision, axes=[axis] * 6)
    named = SectorDecoder(model, precision=precision, ensemble_size=6, axes=axis)
    assert _payload(listed, dets) == _payload(named, dets)


def test_a_mixed_cohort_takes_each_axis_family_by_rank(problem) -> None:
    model, dets = problem
    decoder = SectorDecoder(model, precision="f32", axes=_MIXED)
    seed = decoder.explain()["options"]["seed"]
    matrices = [model._sector_matrix(s, rewritten=True, format="pcm") for s in (0, 1)]
    families = {(axis, s): AxisScheduleSpec.generated(matrices[s], count=len(_MIXED), seed=seed, axis=axis, stream=s,
                                                      layered=True)
                for axis in ("horizontal", "vertical") for s in (0, 1)}
    orders = [families[axis, s][_MIXED[:p].count(axis)].order for p, axis in enumerate(_MIXED) for s in (0, 1)]
    assert orders == [tuple(decoder.path_order(p, s)) for p in range(len(_MIXED)) for s in (0, 1)]
    explicit = SectorDecoder(model, precision="f32", ensemble_size=len(_MIXED), _explicit_orders=orders,
                             _explicit_axes=[int(axis == "vertical") for axis in _MIXED for s in (0, 1)])
    assert _payload(decoder, dets) == _payload(explicit, dets)


@pytest.mark.parametrize(
    "extra",
    [dict(precision="f32"), dict(precision="i16"), dict(precision="i8"),
     dict(correction_limit=3, stop_at_first_valid=True),
     dict(correction_limit=1, member_cutoff="arrival", stop_at_first_valid=True),
     dict(precision="f32", llr_history="round_minimum"),
     dict(prior_policy=["feedback", "hard_reweight"] * 3, min_sum_normalization=0.875),
     dict(precision=["i16", "f32", "i8"] * 2,
          min_sum_normalization=[0.75, 0.875, 1.0] * 2)],
    ids=["f32", "i16", "i8", "k3", "k1-arrival", "history", "hard-paths", "per-path-formats"])
def test_a_mixed_cohort_proves_every_published_syndrome(problem, extra: dict) -> None:
    model, dets = problem
    decoder = SectorDecoder(model, axes=_MIXED, **extra)
    bits, routes = decoder.batch_decode_correction(dets, num_threads=1, details=True)
    routes = routes.route
    for i, route in enumerate(routes):
        if SECTOR_ROUTES[route] != "unresolved":
            assert np.array_equal(_syndrome_of(model, bits[i]), dets[i]), f"shot {i} route {route}"
    assert decoder.counters["unresolved"] <= 2
    assert _payload(decoder, dets, threads=2) == bits.tobytes() + routes.tobytes()
    for i in (0, 7, 31):
        assert np.array_equal(decoder.decode_correction(dets[i], num_threads=1), bits[i])


def test_the_axes_read_back(problem) -> None:
    model, _ = problem
    decoder = SectorDecoder(model, axes=["Horizontal", "vertical"] * 3)
    assert decoder.explain()["options"]["ensemble_size"] == 6
    assert decoder.explain()["options"]["axes"] == ["horizontal", "vertical"] * 3
    assert decoder.explain()["axes"] == ["horizontal", "vertical"] * 3
    assert SectorDecoder(model).explain()["options"]["axes"] == "horizontal"


@pytest.mark.parametrize(
    "keywords, message",
    [(dict(ensemble_size=4, axes=["vertical"] * 3), "axes requires one axis per path"),
     *((dict(ensemble_size=4, **{key: []}), f"{key} requires one entry per path")
       for key in ("axes", "prior_policy", "min_sum_normalization", "fractional_bits", "interface_rule")),
     (dict(axes=["horizontal", "diagonal"]), "axes entries must be 'horizontal' or 'vertical'"),
     (dict(axes=["horizontal", "VerticalBits"]), "SerialEnsembleAxis member name"),
     (dict(ensemble_size=1, axes=["vertical"], _explicit_orders=[[0], [0]]), "axes does not combine with")])
def test_axes_refusals_are_named(problem, keywords: dict, message: str) -> None:
    model, _ = problem
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, **keywords)
