"""The sector-passing decoder's flooding visit (``axes='flooding'``).

Held shot for shot to the independent NumPy reference of ``_sector_flooding_reference.py`` on a one-sector model
whose groups are single parents, where no exchange happens: a two-pass path is one flooding run with its checkpoint,
a three-pass path adds a warm run and a second checkpoint; its admission refusals by name; its read-back; and its
route identity across the backends, the workers and the call shapes. The complete trajectory on two-sector models and every local format is held to the C++
recurrence (``tests/cpp/sector_flooding_probe.cpp``).
"""

from __future__ import annotations


import numpy as np
import pytest

from _circuits import circuit as packaged_circuit, circuit_syndromes
from _helpers import SectorDecoder, skip_without_cuda
from _sector_flooding_reference import LocalGraph, flooding_visit

stim = pytest.importorskip("stim")

from ldpc.sector import SECTOR_ROUTES, SectorModel  # noqa: E402


def _ascending_cost(llr: np.ndarray, bits: np.ndarray) -> float:
    """The configuration cost in ascending parent order, one double addition at a time."""
    total = 0.0
    for j in np.flatnonzero(bits):
        total += float(llr[j])
    return total


# (iterations_per_pass of the path on the one-sector model): two passes are one cold flooding visit of the sector and the
# checkpoint; three add the empty sector's checkpoint visit and a warm visit of the sector (its prior the same
# marginal, its posterior the prior plus the stored messages), with a second checkpoint.
@pytest.mark.parametrize("plan", [[1, 1], [3, 1], [8, 1], [2, 1, 3], [5, 1, 4]])
def test_a_one_sector_flooding_path_is_the_numpy_flooding_min_sum(plan: list[int]) -> None:
    """A one-sector model whose groups are single parents, shot for shot at float64: every visit of the sector against
    the reference visit, and every checkpoint's two candidates (the thresholded beliefs, then the locally satisfied
    decisions), the cheaper proof winning across the checkpoints, the smaller row on a tie and the earlier proof of
    the same row."""
    circuit = packaged_circuit("bb72_uniform_d6_p3e-3_x")
    model = SectorModel._from_circuit(circuit, decomposition="parent")
    counts = model.partition.counts
    assert 0 in counts and max(counts) > 0, "the fixture is a one-sector model"
    s = int(np.argmax(counts))
    native = model._native
    rows, columns, ptr, ind = native.local_csr(s)
    graph = LocalGraph(rows, columns, np.asarray(ptr), np.asarray(ind))
    group_ptr, group_ind = (np.asarray(a) for a in native.group_parents(s))
    assert np.all(np.diff(group_ptr) == 1), "every group of the fixture is a single parent"
    parent_of_column = group_ind
    assert np.array_equal(np.sort(parent_of_column), np.arange(model.parent_count)), "every parent has one column"
    llr = model.llr
    assert np.all(llr > 0)
    cap = 30.0
    alpha0 = np.clip(llr[parent_of_column], -cap, cap)
    det_ptr, det_ind = (np.asarray(a) for a in native.parent_detectors())
    shift = np.asarray(native.syndrome_shift, dtype=np.uint8)
    detectors = np.asarray(native.sector_detectors(s))
    original_index = np.asarray(native.original_index)

    shots = 400
    dets = circuit_syndromes(circuit, shots, seed=20261203 + sum(plan) * len(plan))
    shifted = dets ^ shift
    target = shifted[:, detectors]

    decoder = SectorDecoder(model, axes="flooding", passes=len(plan), iterations_per_pass=plan, interface_rule="minsum",
                            precision="f64", local_check_interval=1,
                            direction="sector_0_first" if s == 0 else "sector_1_first")
    assert decoder.explain()["options"]["axes"] == "flooding"
    assert list(decoder.pass_plan(0)["sectors"]) == [s, 1 - s, s][: len(plan)]
    assert list(decoder.pass_plan(0)["iterations_per_pass"]) == plan
    corrections, details = decoder.batch_decode_correction(dets, num_threads=1, details=True)
    routes = [SECTOR_ROUTES[route] for route in details.route]

    def proves(f: np.ndarray, shot: int) -> bool:
        syndrome = np.zeros(dets.shape[1], dtype=np.uint8)
        for j in np.flatnonzero(f):
            syndrome[det_ind[det_ptr[j]:det_ptr[j + 1]]] ^= 1
        return np.array_equal(syndrome, shifted[shot])

    nonzero = shifted.any(axis=1)
    messages = np.zeros((shots, graph.indices.size))
    posterior = np.tile(alpha0, (shots, 1))
    best: list = [None] * shots
    lane_iterations = 0
    for visit, iterations in enumerate(plan):
        if visit == 1:
            lane_iterations += int(nonzero.sum())  # the empty sector's visit: one iteration, its check holds on no rows
        else:
            if visit == 2:  # warm: the same marginal, plus the stored messages in edge order
                posterior = np.tile(alpha0, (shots, 1))
                for cols, edges in graph.column_slots:
                    posterior[:, cols] = posterior[:, cols] + messages[:, edges]
            executed, satisfied = flooding_visit(graph, posterior, messages, target, cap, iterations, 1, active=nonzero)
            lane_iterations += int(executed.sum())
        if visit == 0:
            continue
        evidence = graph.evidence(messages)
        publication = np.where(evidence <= 0, -np.minimum(np.abs(evidence), cap), np.minimum(np.abs(evidence), cap))
        for shot in np.flatnonzero(nonzero):
            belief = np.zeros(model.parent_count)
            belief[parent_of_column] = llr[parent_of_column] + publication[shot]
            threshold = (belief < 0).astype(np.uint8)
            candidates = [("threshold", threshold)] if proves(threshold, shot) else []
            if satisfied[shot]:
                lift = np.zeros(model.parent_count, dtype=np.uint8)
                lift[parent_of_column] = (posterior[shot] <= 0).astype(np.uint8)
                assert proves(lift, shot)
                candidates.append(("lift", lift))
            for route, f in candidates:
                cost = _ascending_cost(llr, f)
                held = best[shot]
                if held is None or cost < held[2] or (cost == held[2] and tuple(f) < tuple(held[1])):
                    best[shot] = (route, f, cost)

    checked = {"zero_syndrome": 0, "threshold": 0, "lift": 0, "unproved": 0}
    for shot in range(shots):
        if not nonzero[shot]:
            assert routes[shot] == "zero_syndrome" and not corrections[shot].any()
            checked["zero_syndrome"] += 1
        elif best[shot] is None:
            assert routes[shot] in ("sector_repair", "unresolved"), f"shot {shot}: no BP proof in the reference"
            checked["unproved"] += 1
        else:
            expected = np.zeros(corrections.shape[1], dtype=np.uint8)
            expected[original_index] = best[shot][1]
            assert routes[shot] == best[shot][0], f"shot {shot}: route {routes[shot]} against {best[shot][0]}"
            assert np.array_equal(corrections[shot], expected), f"shot {shot}: the published row"
            checked[best[shot][0]] += 1
    assert decoder.counters["active_lane_iterations"] == lane_iterations
    assert checked["lift"] + checked["threshold"] > 0 and checked["zero_syndrome"] < shots, checked


def _two_sector_model() -> tuple[SectorModel, np.ndarray]:
    circuit = packaged_circuit("superdense_uniform_d3_p3e-3")
    model = SectorModel.from_circuit(circuit)
    assert min(model.partition.counts) > 0
    return model, circuit_syndromes(circuit, 130, seed=5)


@pytest.mark.parametrize("axis", ["flooding", "Flooding"])
def test_vibe_flooding_defaults_to_one_unlayered_path(axis: str) -> None:
    import ldpc

    model, shots = _two_sector_model()
    options = dict(axes=axis, iterations_per_pass=[1, 2, 4], backend="scalar")
    implicit = ldpc.Vibe(model, **options)
    explicit = ldpc.Vibe(model, ensemble_size=1, layered=False, **options)
    assert implicit.ensemble_size == 1 and implicit.explain()["options"]["layered"] is False
    assert implicit.path_order(0, 0).size == 0
    assert np.array_equal(implicit.batch_decode(shots, num_threads=1), explicit.batch_decode(shots, num_threads=1))
    with pytest.raises(ValueError, match="flooding runs one path"):
        ldpc.Vibe(model, ensemble_size=2, **options)


def test_flooding_reads_back_and_differs_from_the_serial_path() -> None:
    model, dets = _two_sector_model()
    decoder = SectorDecoder(model, axes="Flooding", passes=3, iterations_per_pass=[2, 3, 4])
    assert decoder.explain()["options"]["axes"] == "flooding"
    assert decoder.path_order(0, 0).size == 0 and decoder.path_order(0, 1).size == 0
    assert "flooding" in decoder.explain()["description"] and decoder.explain()["precision"] == "i16"  # the CPU soft default
    assert decoder.explain()["options"]["ensemble_size"] == 1 and decoder.explain()["options"]["layered"] is False
    serial = SectorDecoder(model, axes="horizontal", passes=3, iterations_per_pass=[2, 3, 4], ensemble_size=1, layered=False)
    flooding_rows = decoder.batch_decode_correction(dets, num_threads=1)
    serial_rows = serial.batch_decode_correction(dets, num_threads=1)
    assert not np.array_equal(flooding_rows, serial_rows), "the flooding visit is bound, not the serial one"
    # Naming the values the omitted keywords resolve to changes no row.
    named = SectorDecoder(model, axes="flooding", passes=3, iterations_per_pass=[2, 3, 4], ensemble_size=1, layered=False)
    assert np.array_equal(named.batch_decode_correction(dets, num_threads=1), flooding_rows)


@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
def test_flooding_route_identity(precision: str) -> None:
    """The widest admitted object against the scalar cap, batches against single shots, one worker against four."""
    model, dets = _two_sector_model()
    keywords = dict(axes="flooding", passes=3, iterations_per_pass=[1, 2, 4], precision=precision,
                    llr_history="round_minimum" if precision in ("f32", "i16") else "final")
    reference = SectorDecoder(model, backend="scalar", **keywords)
    expected, expected_details = reference.batch_decode_correction(dets, num_threads=1, details=True)
    widest = SectorDecoder(model, **keywords)
    for threads in (1, 4):
        rows, details = widest.batch_decode_correction(dets, num_threads=threads, details=True)
        assert np.array_equal(rows, expected) and np.array_equal(details.route, expected_details.route)
    for threads in (1, 2):  # two threads give the path's two initial visits a helper each
        single = np.stack([widest.decode_correction(row, num_threads=threads) for row in dets[:40]])
        assert np.array_equal(single, expected[:40])


@pytest.mark.parametrize("keywords, sentence", [
    (dict(ensemble_size=2), "axes = flooding runs one path"),
    (dict(layered=True), "axes = flooding has no order to layer"),
    (dict(axes=["flooding"]), "'flooding' runs one path, axes='flooding' with ensemble_size=1"),
])
def test_flooding_admission_refusals_are_named(keywords: dict, sentence: str) -> None:
    model, _ = _two_sector_model()
    base = dict(axes="flooding")
    if "axes" in keywords:
        base = {}
    with pytest.raises(ValueError, match=sentence):
        SectorDecoder(model, **base, **keywords)


def test_flooding_on_cuda_is_refused_by_name() -> None:
    skip_without_cuda()
    model, _ = _two_sector_model()
    with pytest.raises((RuntimeError, ValueError), match="axes='flooding' runs on the CPU only"):
        SectorDecoder(model, axes="flooding", backend="cuda", interface_rule="minsum")
