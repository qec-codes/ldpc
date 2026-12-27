"""Actual local graph rewrites through the public sector decoder routes.

The C++ probe owns exhaustive algebraic equivalence. These tests require
reached rewrites, then hold the transformed scalar/SIMD/repair execution to
original-parent syndrome and logical proofs, including partial tiles and
reused workspaces. They make no accuracy equivalence claim between graphs.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ldpc")
stim = pytest.importorskip("stim")

from ldpc.sector import SECTOR_ROUTES, SectorModel  # noqa: E402
from _helpers import SectorDecoder

_PARTITION = [0] * 12 + [1] * 3


def _dem() -> stim.DetectorErrorModel:
    # The first two X rows admit one row XOR. The next three contain a
    # strictly edge-saving biclique, with distinct column supports below it.
    rows = [(6, 7, 8, 9), (6, 7, 8, 9, 10), (0, 1, 2, 3), (0, 1, 2, 4),
            (0, 1, 2, 5), (0,), (1,), (2,), (6,), (7,), (8,), (9,)]
    lines = []
    for column in range(12):
        source = 0 if column == 11 else column
        detectors = [r for r, columns in enumerate(rows) if source in columns]
        detectors.append(12 + column % 3)
        targets = [f"D{d}" for d in detectors]
        if source % 2 == 0:
            targets.append("L0")
        lines.append(f"error({.02 + .013 * column:.4f}) " + " ".join(targets))
    lines += ["error(1) D0 D14 L1", "error(0) D2 L1", "error(0.8) L1"]
    return stim.DetectorErrorModel("\n".join(lines))


def _model(decomposition: str, row_xors: int) -> SectorModel:
    model = SectorModel._from_dem(
        _dem(), partition=_PARTITION, decomposition=decomposition,
        max_bicliques=4, max_row_xors=row_xors, rewrite_candidate_budget=100000,
    )
    x = model.census["sectors"][0]
    assert x["biclique_rewrites"] > 0
    assert x["row_xors"] == row_xors
    assert x["local_nnz"] < x["nnz"]
    assert x["auxiliary_columns"] == x["biclique_rewrites"]
    before = model.sector_matrix(0, dense=True)
    after = model.sector_matrix(0, dense=True, rewritten=True)
    assert after.shape == (before.shape[0] + x["auxiliary_columns"],
                           before.shape[1] + x["auxiliary_columns"])
    return model


def _matrices(model: SectorModel) -> tuple[np.ndarray, np.ndarray]:
    h = np.zeros((model.detector_count, model.parent_count), dtype=np.uint8)
    logical = np.zeros((model.observable_count, model.parent_count), dtype=np.uint8)
    for j, parent in enumerate(model.parents):
        h[list(parent.detectors), j] = 1
        logical[list(parent.observables), j] = 1
    return h, logical


def _syndromes(model: SectorModel, shots: int = 35) -> np.ndarray:
    h, _ = _matrices(model)
    faults = np.random.default_rng(76198).integers(0, 2, (shots, model.parent_count), dtype=np.uint8)
    for j, parent in enumerate(model.parents):
        if parent.probability == 1:
            faults[:, j] = 1
        elif parent.probability == 0:
            faults[:, j] = 0
    return faults @ h.T % 2


def _prove(model: SectorModel, bits: np.ndarray, logicals: np.ndarray, syndromes: np.ndarray) -> None:
    h, logical = _matrices(model)
    assert np.array_equal(bits @ h.T % 2, syndromes)
    assert np.array_equal(bits @ logical.T % 2, logicals)
    for j, parent in enumerate(model.parents):
        if parent.probability in (0, 1):
            assert np.all(bits[:, j] == int(parent.probability))


@pytest.fixture(scope="module", params=[("compact", 0), ("compact", 1), ("parent", 0), ("parent", 1)])
def rewritten_model(request: pytest.FixtureRequest) -> SectorModel:
    return _model(*request.param)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("passes", [3, 5])
def test_rewritten_graph_all_local_bodies_and_routes(
    rewritten_model: SectorModel, axis: str, warm: bool, passes: int,
) -> None:
    model = rewritten_model
    syndromes = _syndromes(model)
    options = dict(axes=axis, passes=passes, iterations_per_pass={3: [3, 6, 3], 4: [3, 3, 3, 3], 5: [2, 3, 2, 3, 2]}[passes],
                   ensemble_size=3, warm=warm, local_check_interval=0,
                   stop_at_first_valid=False, stop_at_first_valid_path=False,
                   repair=None, _fallback="full_osd")
    native = SectorDecoder(model, **options)
    scalar = SectorDecoder(model, backend="scalar", **options)
    expected, expected_routes = scalar.batch_decode_correction(syndromes, num_threads=1, details=True)
    expected_routes = expected_routes.route
    bits, routes = native.batch_decode_correction(syndromes, num_threads=3, details=True)
    routes = routes.route
    assert np.array_equal(bits, expected)
    assert np.array_equal(routes, expected_routes)
    assert SECTOR_ROUTES.index("unresolved") not in routes
    # A tile hands its last few shots over to run their path again whole, so its passes are at least these.
    every_pass = len(syndromes) * passes * 3
    assert native.counters["passes_run"] >= every_pass
    assert native.counters["lane_width"] > 1 or native.counters["passes_run"] == every_pass
    logicals, logical_routes = native.batch_decode(syndromes, num_threads=2, details=True)
    logical_routes = logical_routes.route
    assert np.array_equal(logical_routes, routes)
    _prove(model, bits, logicals, syndromes)
    local = model.sector_matrix(0, dense=True, rewritten=True)
    assert len(native.path_order(0, 0)) == local.shape[0 if axis == "horizontal" else 1]
    # Reusing the workspace after a partial tile must reset all auxiliary
    # priors and zero-syndrome rows, for both physical and logical output.
    tail, tail_routes = native.batch_decode_correction(syndromes[-3:], num_threads=1, details=True)
    tail_routes = tail_routes.route
    assert np.array_equal(tail, expected[-3:])
    assert np.array_equal(tail_routes, expected_routes[-3:])
    for i in (1, 6):
        assert np.array_equal(native.decode_correction(syndromes[i]), expected[i])
        assert np.array_equal(native.decode_correction(syndromes[i], num_threads=3), expected[i])
        assert np.array_equal(native.decode(syndromes[i], num_threads=3), logicals[i])
    empty, empty_routes = native.batch_decode_correction(syndromes[:0], num_threads=3, details=True)
    empty_routes = empty_routes.route
    assert empty.shape == (0, model.parent_count) and empty_routes.shape == (0,)
    assert native.counters["shots"] == native.counters["passes_run"] == 0
    repeated, repeated_routes = native.batch_decode_correction(syndromes, num_threads=1, details=True)
    repeated_routes = repeated_routes.route
    assert np.array_equal(repeated, expected) and np.array_equal(repeated_routes, expected_routes)


@pytest.mark.parametrize("interface_rule", ["exact", "minsum"])
@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_repair_solves_the_transformed_graph(interface_rule: str, repair: str) -> None:
    model = _model("compact", 1)
    syndromes = _syndromes(model, 97)
    # The small cap starves the BP stage on degree-one
    # variables. Repair must satisfy the augmented checks before lifting.
    options = dict(passes=3, iterations_per_pass=[1, 2, 1], ensemble_size=2, direction="sector_0_first", llr_cap=.01,
                   interface_rule=interface_rule, repair=repair,
                   _fallback="full_osd", local_check_interval=0)
    decoder = SectorDecoder(model, **options)
    expected = SectorDecoder(model, backend="scalar", **options)
    bits, routes = decoder.batch_decode_correction(syndromes, num_threads=3, details=True)
    routes = routes.route
    scalar_bits, scalar_routes = expected.batch_decode_correction(syndromes, num_threads=1, details=True)
    scalar_routes = scalar_routes.route
    assert np.array_equal(bits, scalar_bits) and np.array_equal(routes, scalar_routes)
    assert decoder.counters["sector_repairs"] > 0
    assert decoder.counters["sector_repair_valid"] > 0
    assert SECTOR_ROUTES.index("sector_repair") in routes
    logicals, logical_routes = decoder.batch_decode(syndromes, num_threads=2, details=True)
    logical_routes = logical_routes.route
    assert np.array_equal(logical_routes, routes)
    _prove(model, bits, logicals, syndromes)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_rewritten_f64_routes(axis: str) -> None:
    model = _model("parent", 1)
    decoder = SectorDecoder(model, precision="f64", passes=5, ensemble_size=2,
                            axes=axis, stop_at_first_valid=False,
                            _fallback="full_osd")
    syndromes = _syndromes(model, 19)
    bits, routes = decoder.batch_decode_correction(syndromes, num_threads=3, details=True)
    routes = routes.route
    logicals, logical_routes = decoder.batch_decode(syndromes, num_threads=1, details=True)
    logical_routes = logical_routes.route
    assert np.array_equal(routes, logical_routes)
    _prove(model, bits, logicals, syndromes)
    for i in (0, 7, 18):
        assert np.array_equal(decoder.decode_correction(syndromes[i], num_threads=2), bits[i])


@pytest.mark.parametrize("options", [
    {"decomposition": "split"}, {"max_bicliques": -1}, {"max_row_xors": -1},
    {"rewrite_candidate_budget": -1}, {"min_edge_saving": 0},
])
def test_model_rewrite_options_reject_invalid_values(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SectorModel._from_dem(_dem(), partition=_PARTITION, **options)


@pytest.mark.parametrize("name", ["max_bicliques", "max_row_xors", "rewrite_candidate_budget", "min_edge_saving"])
@pytest.mark.parametrize("value", [.5, np.float64(1), "1", 1 << 40])
def test_rewrite_integer_options_never_truncate(name: str, value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        SectorModel._from_dem(_dem(), partition=_PARTITION, **{name: value})


def test_prepared_graph_readbacks_cannot_mutate_native_plan() -> None:
    labels = np.asarray(_PARTITION, dtype=np.uint8)
    model = SectorModel._from_dem(_dem(), partition=labels, decomposition="parent",
                                 max_bicliques=4, max_row_xors=1)
    decoder = SectorDecoder(model, ensemble_size=2, _fallback="full_osd")
    syndromes = _syndromes(model)
    before, before_routes = decoder.batch_decode_correction(syndromes, num_threads=2, details=True)
    before_routes = before_routes.route
    expected_matrix = model.sector_matrix(0, dense=True, rewritten=True)
    _, _, ptr, ind = model.native.local_csr(0)
    ptr[:] = 0
    ind[:] = 0
    model.sector_matrix(0, rewritten=True).data[:] = 0
    model.llr[:] = np.nan
    model.census["sectors"][0]["local_rows"] = -1
    labels[:] ^= 1
    assert np.array_equal(model.sector_matrix(0, dense=True, rewritten=True), expected_matrix)
    assert np.array_equal(model.partition.labels, _PARTITION)
    after, after_routes = decoder.batch_decode_correction(syndromes, num_threads=1, details=True)
    after_routes = after_routes.route
    assert np.array_equal(after, before) and np.array_equal(after_routes, before_routes)
    clone = SectorDecoder(model, ensemble_size=2, _fallback="full_osd")
    copied, copied_routes = clone.batch_decode_correction(syndromes, num_threads=3, details=True)
    copied_routes = copied_routes.route
    assert np.array_equal(copied, before) and np.array_equal(copied_routes, before_routes)


def test_parent_decomposition_preserves_physical_model_and_defaults() -> None:
    compact = SectorModel.from_dem(_dem(), partition=_PARTITION)
    parent = _model("parent", 0)
    assert compact.parents == parent.parents
    assert np.array_equal(compact.llr, parent.llr)
    assert compact.census["sectors"][0]["columns"] < parent.census["sectors"][0]["columns"]
    for s in range(2):
        assert np.array_equal(compact.sector_matrix(s, dense=True),
                              compact.sector_matrix(s, dense=True, rewritten=True))
        assert compact.census["sectors"][s]["biclique_rewrites"] == 0
        assert compact.census["sectors"][s]["row_xors"] == 0
