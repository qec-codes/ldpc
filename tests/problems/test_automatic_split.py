"""The automatic split: where no schema classifies a circuit's detectors, ``method='sector_passing'``
searches for a split with one logical sector (the first time split in order, then the periodic split) before refusing,
and ``Vibe(circuit)`` with no route word takes the periodic split alone (a memory whose checks change their basis in a
cycle of three rounds), or one sector where no split can serve (two parents with one detector set flip different
observables), and keeps the whole matrix otherwise.

``ldpc.sector.find_partition`` reports the split the route words use and every candidate it tried as a record that
saves as JSON. The circuits are those of ``tests/_circuits.py`` that no schema classifies: ``UNCLASSIFIED_CIRCUITS`` and
``cycle_circuit`` (Y-basis preparations and measurements) and ``s_gate_circuit`` (a transversal S gate, mixed-basis
detectors, a Y logical). Every packaged circuit keeps its schema's split (``tests/sector/test_sector_classification.py``).

The automatic split runs the mechanisms' split (``split_detectors``' cascade) before the time search, and on those
circuits its classes serve. This module holds the time and periodic search alone: the fixture below has the
mechanisms' split serve nowhere. ``tests/problems/test_split_detectors.py`` holds the routes with it.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc._sector import model as _model, split as _split  # noqa: E402
from ldpc.sector import SectorModel, find_partition  # noqa: E402

from _circuits import cycle_circuit, s_gate_circuit, unclassified_circuit, with_colour_coordinate  # noqa: E402
from _helpers import SectorDecoder  # noqa: E402


@pytest.fixture(autouse=True)
def _time_search_alone(monkeypatch) -> None:
    """The mechanisms' split serves nowhere, so the automatic split is the time and periodic search."""
    monkeypatch.setattr(_split, "_mechanism_split", lambda records, detectors, observables: {
        "labels": np.zeros(detectors, dtype=np.uint8), "method": "one_sector", "reason": "held off"})


#: Each unclassified circuit's split with one logical sector: the step that finds it, None where only ``partition=``
#: gives it, and its sector-0 detectors.
_SPLITS = {
    "time_split_three": ("time_split", [0, 1, 2]),
    "time_split_four": ("time_split", [0, 1, 2, 3]),
    "time_split_wide": ("time_split", [0, 1, 2]),
    "greedy": (None, [0, 2, 5, 7, 9, 10]),
    "s_gate": (None, [4, 6, 8]),
}


def _circuit(name: str) -> stim.Circuit:
    return s_gate_circuit() if name == "s_gate" else unclassified_circuit(name)


def _shots(circuit: stim.Circuit, n: int = 2000) -> np.ndarray:
    return circuit.compile_detector_sampler(seed=11).sample(n).astype(np.uint8)


@pytest.mark.parametrize("name", sorted(_SPLITS))
def test_each_unclassified_circuit_takes_its_automatic_split(name) -> None:
    circuit = _circuit(name)
    source, zero = _SPLITS[name]
    labels = [int(detector not in zero) for detector in range(circuit.num_detectors)]
    record = find_partition(circuit)
    assert record["format"] == _split.AUTO_SPLIT_FORMAT and record["schema_refusal"].startswith("auto: ")
    assert record["schema_evidence"] is None and record["found"] == (source is not None)
    assert json.loads(json.dumps(record)) == record  # a plain record
    assert list(record) == list(_split._RECORD_KEYS)  # every key on every record
    assert all(list(c) == list(_split._CANDIDATE_KEYS) for c in record["candidates"])
    assert find_partition(circuit) == record  # deterministic
    if source is None:  # no time split serves: the route word refuses, and partition= takes the split
        assert record["labels"] is None
        with pytest.raises(ValueError, match=r"nor any automatic split \(ldpc\.sector\.find_partition\)"):
            ldpc.Vibe(circuit, method="sector_passing")
        given = ldpc.Vibe(circuit, partition=labels)
        assert np.array_equal(given.model.partition.labels, labels)
        assert int(given.model.native.logical_sector) == 1
        return
    assert (record["source"], record["labels"], record["logical_sector"]) == (source, labels, 1)
    assert record["time_split"] == 1.0
    decoder = ldpc.Vibe(circuit, method="sector_passing")
    assert np.array_equal(decoder.model.partition.labels, record["labels"])
    assert int(decoder.model.native.logical_sector) == 1
    readback = decoder.explain()["partition"]
    assert readback["schema"] == _split.AUTO_SPLIT_SCHEMA
    assert readback["evidence"][_split.AUTO_SPLIT_SCHEMA].startswith("automatic time split at t < 1:")


@pytest.mark.parametrize("name", ["time_split_three", "time_split_four"])
def test_the_automatic_route_decodes_as_its_split_given_explicitly(name) -> None:
    circuit = _circuit(name)
    labels = find_partition(circuit)["labels"]
    automatic = ldpc.Vibe(circuit, method="sector_passing")
    given = ldpc.Vibe(SectorModel.from_circuit(circuit, partition=labels))
    shots = _shots(circuit)
    assert np.array_equal(automatic.batch_decode(shots, num_threads=1), given.batch_decode(shots, num_threads=1))
    assert np.array_equal(automatic.model.partition.labels, labels)


def test_the_split_and_native_model_share_one_parent_walk(monkeypatch) -> None:
    circuit = _circuit("time_split_three")
    reference = SectorModel.from_circuit(circuit, partition=find_partition(circuit)["labels"])
    walk = _model._error_arrays
    calls = []

    def counted(dem, merge):
        calls.append(dem)
        return walk(dem, merge)

    monkeypatch.setattr(_model, "_error_arrays", counted)
    model = ldpc.Vibe(circuit, method="sector_passing").model
    assert len(calls) == 1
    assert model.parents == reference.parents
    assert model.census == dict(reference.census, partition_schema=_split.AUTO_SPLIT_SCHEMA)
    assert model._source == reference._source
    calls.clear()
    record = find_partition(circuit)
    assert len(calls) == 1
    assert record["labels"] == model.partition.labels.tolist()
    assert record["observable_detectors"] == [
        sorted({d for parent in model.parents if o in parent.observables for d in parent.detectors})
        for o in range(model.observable_count)
    ]


@pytest.mark.parametrize("name", sorted(_SPLITS))
def test_the_screen_is_the_native_logical_sector_test(name) -> None:
    circuit = _circuit(name)
    dem = circuit.detector_error_model(decompose_errors=False)
    detectors = dem.num_detectors
    screen = _split._LogicalSupportScreen(_model._parent_records(dem, True)[0], detectors, dem.num_observables)
    times = _split._detector_times(dem.get_detector_coordinates(), detectors)
    splits = [(times >= t).astype(np.uint8) for t in sorted(set(times.tolist()))[1:]]
    splits += [np.where(np.arange(detectors) == d, 0, 1).astype(np.uint8) for d in range(detectors)]
    for labels in splits:
        native = SectorModel.from_dem(dem, partition=labels.tolist())._native.logical_sector
        assert screen.logical_sector(labels) == int(native)


def test_a_circuit_no_split_serves_is_reported_and_falls_back() -> None:
    circuit = _circuit("greedy")
    record = find_partition(circuit)
    assert not record["found"] and record["source"] is None and record["labels"] is None
    assert [c["kind"] for c in record["candidates"]].count("time_split") >= 1
    assert all(c["logical_sector"] not in (0, 1) for c in record["candidates"] if c["kind"] == "time_split")
    assert not hasattr(ldpc.Vibe(circuit), "model")  # the whole matrix
    with pytest.raises(ValueError, match=r"nor any automatic split \(ldpc\.sector\.find_partition\) with one logical "
                                         r"sector; supply partition="):
        ldpc.Vibe(circuit, method="sector_passing")


def test_a_circuit_no_split_can_serve_takes_one_sector() -> None:
    # Two of its parents share a detector set and flip different observables: no split certifies the observables, so
    # the search ends in one sector, which every door decodes on the whole-syndrome proof.
    circuit = cycle_circuit(3, twins=True)
    record = find_partition(circuit)
    assert record["found"] and record["source"] == "one_sector" and record["logical_sector"] == -2
    assert record["labels"] == [0] * circuit.num_detectors and record["candidates"][-1]["kind"] == "one_sector"
    decoder = ldpc.Vibe(circuit)
    assert isinstance(decoder, SectorDecoder) and list(decoder._model.partition.counts) == [circuit.num_detectors, 0]
    assert decoder.explain()['options']['proof'] == "syndrome"
    shots = _shots(circuit, 300)
    rows = decoder.batch_decode(shots, num_threads=1)
    assert np.array_equal(rows, ldpc.Vibe(circuit, method="sector_passing").batch_decode(shots, num_threads=1))


def test_a_classified_circuit_keeps_its_schema_split_and_a_model_is_refused() -> None:
    surface = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                     after_clifford_depolarization=3e-3)
    record = find_partition(surface)
    assert list(record) == list(_split._RECORD_KEYS) and record["source"] == "schema"
    assert record["schema_refusal"] is None and record["time_split"] is None
    assert record["schema_evidence"] and len(record["candidates"]) == 1
    entry = record["candidates"][0]
    assert list(entry) == list(_split._CANDIDATE_KEYS) and (entry["kind"], entry["schema"]) == ("schema", "auto")
    assert record["labels"] == SectorModel.from_circuit(surface).partition.labels.tolist()
    assert len(record["detectors"]) == record["detector_count"] == surface.num_detectors
    assert ldpc.Vibe(surface).explain()["partition"]["schema"] == "auto"
    with pytest.raises(TypeError, match="^find_partition: pass a stim.Circuit"):
        find_partition(surface.detector_error_model())


#: The circuits a route word switches to the automatic time split.
_SWITCHED = sorted(name for name, (source, _) in _SPLITS.items() if source == "time_split")


@pytest.mark.parametrize("name", sorted(_SPLITS))
def test_with_no_route_word_an_unclassified_circuit_keeps_the_whole_matrix(name) -> None:
    from ldpc.window import detector_rounds_from_coordinates

    circuit = _circuit(name)
    decoder = ldpc.Vibe(circuit)
    assert not hasattr(decoder, "model")
    assert decoder.explain()["note"].endswith("method='sector_passing' takes an automatic split where one has "
                                                     "a single logical sector (ldpc.sector.find_partition)")
    shots = _shots(circuit, 300)
    plain = ldpc.Vibe(circuit, method="full", max_iterations=5, min_sum_normalization=0.875, refinement=32)
    assert np.array_equal(decoder.batch_decode(shots, num_threads=1), plain.batch_decode(shots, num_threads=1))
    # The matrix keywords and the window refusal are those of any circuit without a sector model.
    assert not hasattr(ldpc.Vibe(circuit, max_iterations=5), "model")
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    with pytest.raises(ValueError, match="^Vibe: detector_rounds= and window=: the detectors do not split into two sectors"):
        ldpc.Vibe(circuit, detector_rounds=rounds, window=3)
    assert not hasattr(ldpc.BpLsdDecoder(circuit, max_iterations=30), "model")


@pytest.mark.parametrize("name", _SWITCHED)
def test_a_route_word_builds_the_automatic_split(name) -> None:
    from ldpc.window import detector_rounds_from_coordinates

    circuit = _circuit(name)
    labels = find_partition(circuit)["labels"]
    shots = _shots(circuit, 200)
    doors = (ldpc.Vibe(circuit, method="sector_passing"),
             ldpc.Vibe(circuit, method="sector_passing", ensemble_size=4),
             ldpc.Vibe(circuit, method="sector_passing", ensemble_size=1, max_iterations=30))
    for door in doors:
        readback = door.explain()["partition"]
        assert readback["schema"] == _split.AUTO_SPLIT_SCHEMA
        assert readback["evidence"][_split.AUTO_SPLIT_SCHEMA].startswith("automatic time split at t < 1:")
        assert door.batch_decode(shots, num_threads=1).shape == (200, circuit.num_observables)
    assert np.array_equal(doors[0].model.partition.labels, labels)
    # Under the route word the split is a sector model like a classified circuit's: the matrix keywords are refused
    # by the sentences a classified circuit's sector route gives them, and a window takes the sector window recipe
    # where its overlap covers the model's longest mechanism and is refused otherwise, as the matrix's window is.
    surface = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                     after_clifford_depolarization=3e-3)
    for keywords in (dict(max_iterations=5, iterations_per_pass=[3, 5, 2]),
                     dict(_members=[[0]])):
        refusals = []
        for problem in (circuit, surface):
            with pytest.raises(ValueError) as caught:
                ldpc.Vibe(problem, method="sector_passing", **keywords)
            refusals.append(str(caught.value))
        assert refusals[0] == refusals[1], keywords
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    window = ldpc.Vibe(circuit, method="sector_passing", detector_rounds=rounds, window=int(rounds.max()) + 1)
    assert window.explain()["partition"]["schema"] == _split.AUTO_SPLIT_SCHEMA
    assert window.batch_decode(shots, num_threads=1).shape == (200, circuit.num_observables)
    refusals = []
    for keywords in (dict(method="sector_passing"), dict(method="full", max_iterations=5)):
        with pytest.raises(RuntimeError) as caught:
            ldpc.Vibe(circuit, detector_rounds=rounds, window=2, **keywords)
        refusals.append(str(caught.value))
    assert refusals[0] == refusals[1]
    assert refusals[0].startswith("window: overlap must cover the maximum column detector-round span")


#: Circuits whose time splits the bisection is held to the scan in order on (the search runs on any circuit here).
_GENERATED = (("cycle", 3, 4), ("cycle", 3, 9), ("twins", 3, 5), ("surface_code:rotated_memory_x", 3, 5),
              ("surface_code:rotated_memory_z", 5, 6), ("repetition_code:memory", 5, 7),
              ("surface_code:unrotated_memory_z", 3, 4))


@pytest.mark.parametrize("problem", sorted(_SPLITS) + [f"{c}:{d}:{r}" for c, d, r in _GENERATED])
def test_the_bisection_finds_the_first_time_split_in_order(problem) -> None:
    if problem in _SPLITS:
        circuit = _circuit(problem)
    else:
        code, d, r = problem.rsplit(":", 2)
        circuit = (stim.Circuit.generated(code, distance=int(d), rounds=int(r), after_clifford_depolarization=1e-3)
                   if ":" in code else cycle_circuit(int(r), twins=code == "twins", width=int(d)))
    dem = circuit.detector_error_model(decompose_errors=False)
    screen = _split._LogicalSupportScreen(_model._parent_records(dem, True)[0], dem.num_detectors,
                                          dem.num_observables)
    times = _split._detector_times(dem.get_detector_coordinates(), dem.num_detectors)
    if times is None:  # no time coordinate (stim's repetition code): nothing to try, and the model is not walked
        model, record = _split._automatic_split(circuit)
        assert model is None and record["candidates"] == [] and not record["found"]
        return
    values = sorted(set(times.tolist()))[1:]
    scan = next((t for t in values if screen.logical_sector((times >= t).astype(np.uint8)) in (0, 1)), None)
    model, record = _split._automatic_split(circuit)
    periodic = record["source"] == "periodic_split"  # tried only where no time split serves
    one = record["source"] == "one_sector"  # where no split can serve
    assert record["time_split"] == scan and (model is not None) == (scan is not None or periodic or one)
    assert not (periodic and scan is not None)
    screened = [c for c in record["candidates"] if c["kind"] == "time_split"]
    assert len(screened) <= 1 + math.ceil(math.log2(max(len(values), 1)))
    for entry in screened:  # each screen's two tests, against the native test
        labels = (times >= entry["t"]).astype(np.uint8)
        native = SectorModel.from_dem(dem, partition=labels.tolist())._native.logical_sector
        assert entry["logical_sector"] == int(native)


@pytest.mark.parametrize("start", ["both", "neither"])
@pytest.mark.parametrize("change", [1, 2, 5, 8, 9])
def test_the_bisection_takes_the_first_change_of_the_monotone_test(monkeypatch, start, change) -> None:
    # The screen replaced by a monotone stand-in: where the first split supports both sectors, sector 1's support
    # vanishes at split ``change``; where it supports neither, sector 0's appears there. The first split with one
    # logical sector is ``change``, which the bisection reaches in at most 1 + ceil(log2(n)) screens and hands to
    # the native test (which decides; here it refuses the stand-in's answer). L0 is flipped at the first three times
    # and at the last, so no time or periodic split has one logical sector natively.
    circuit = _line_circuit(list(range(12)), {0: 0.1, 1: 0.1, 2: 0.1, 11: 0.1})
    dem = circuit.detector_error_model(decompose_errors=False)
    times = _split._detector_times(dem.get_detector_coordinates(), dem.num_detectors)
    values = sorted(set(times.tolist()))[1:]
    index = {int((times < t).sum()): i for i, t in enumerate(values)}

    def supported(self, labels, s):
        i = index.get(int((labels == 0).sum())) if np.all(np.diff(labels[np.argsort(times, kind="stable")]) >= 0) else None
        if i is None:  # a periodic split, tried after the time splits: the stand-in supports neither sector there
            return False
        if start == "both":
            return True if s == 0 else i < change
        return i >= change if s == 0 else False

    monkeypatch.setattr(_split._LogicalSupportScreen, "supported", supported)
    model, record = _split._automatic_split(circuit)
    assert model is None  # the native test refuses the stand-in's split
    screened = [c for c in record["candidates"] if c["kind"] == "time_split"]
    assert len(screened) <= 1 + math.ceil(math.log2(len(values)))
    handed = [c["t"] for c in screened if c["native_logical_sector"] is not None]
    assert handed == ([values[change]] if change < len(values) else [])


def _line_circuit(times: list[int], flips: dict[int, float], deterministic: int = 0) -> stim.Circuit:
    """One detector a time value (a fresh qubit prepared and measured in the Y basis after an X error of probability
    0.1), the detectors in ``flips`` also flipping L0, and ``deterministic`` more qubits flipped with probability one
    into L0 only. Y-basis preparations and measurements and no basis coordinate: no schema classifies it."""
    c = stim.Circuit()
    for q, t in enumerate(times):
        c.append("RY", [q])
        c.append("X_ERROR", [q], flips.get(q, 0.1))
        c.append("MY", [q])
        c.append("DETECTOR", [stim.target_rec(-1)], [q, 0, t])
        if q in flips:
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    for k in range(deterministic):
        q = len(times) + k
        c.append("RY", [q])
        c.append("X_ERROR", [q], 1.0)
        c.append("MY", [q])
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return c


def test_a_deterministic_logical_flip_does_not_hide_the_split() -> None:
    # error(0.1) D0, error(0.1) D1 L0, error(1) L0: the native model folds the probability-one flip into a fixed
    # logical shift, so the split [0, 1] has logical sector 1, and the screen, reading the same stochastic parents,
    # takes it.
    circuit = _line_circuit([0, 1], {1: 0.1}, deterministic=1)
    dem = circuit.detector_error_model(decompose_errors=False)
    assert sorted(str(e) for e in dem if e.type == "error") == ["error(0.1) D0", "error(0.1) D1 L0", "error(1) L0"]
    native = SectorModel.from_dem(dem, partition=[0, 1])._native.logical_sector
    assert int(native) == 1
    record = find_partition(circuit)
    assert record["schema_refusal"] is not None and record["found"] and record["source"] == "time_split"
    assert record["time_split"] == 1 and record["labels"] == [0, 1] and record["logical_sector"] == 1
    # Named hard paths refuse a deterministic parent. The default paths are all soft beside one, and the fixed flip is
    # in every prediction.
    with pytest.raises(ValueError, match=r"hard_reweight refuses deterministic \(p = 1\) parents"):
        ldpc.Vibe(circuit, method="sector_passing", prior_policy="hard_reweight")
    decoder = ldpc.Vibe(circuit, method="sector_passing")
    assert decoder.model.partition.labels.tolist() == [0, 1]
    shots, flips = circuit.compile_detector_sampler(seed=7).sample(2000, separate_observables=True)
    predicted = np.asarray(decoder.batch_decode(shots.astype(np.uint8)))
    assert np.array_equal(predicted[:, 0], flips[:, 0].astype(np.uint8))  # D1 alone carries the fault


def test_the_first_time_split_past_256_values_is_found() -> None:
    # Detector times 0 to 300; L0 flipped by two faults seen only at times 0 and 256. Every split up to 256 puts
    # them in different sectors (no logical sector); 257 is the first with one (sector 0), found by bisection over
    # all 300 values in at most 1 + ceil(log2(300)) = 10 screens.
    circuit = _line_circuit(list(range(301)), {0: 0.1, 256: 0.1})
    record = find_partition(circuit)
    assert record["source"] == "time_split" and record["time_split"] == 257 and record["logical_sector"] == 0
    screened = [c for c in record["candidates"] if c["kind"] == "time_split"]
    assert len(screened) <= 1 + math.ceil(math.log2(300))
    assert [c for c in screened if c["t"] == 257][0]["native_logical_sector"] == 0


@pytest.mark.parametrize("coordinate,value", [(2, np.nan), (2, np.inf), (2, -np.inf), (4, np.nan)])
def test_search_uses_finite_times_and_reports_finite_coordinates(coordinate, value):
    base = _circuit("time_split_three").flattened()
    circuit = stim.Circuit()
    for op in base:
        if op.name == "DETECTOR":
            coords = op.gate_args_copy()
            coords.extend([0.] * max(0, coordinate + 1 - len(coords)))
            coords[coordinate] = value
            circuit.append(op.name, op.targets_copy(), coords)
        else:
            circuit.append(op)
    with pytest.raises(ValueError, match=r"detector 0 needs .*finite"):
        find_partition(circuit)
    if coordinate == 2:
        with pytest.raises(ValueError, match=r"automatic split: detector 0 needs a finite time"):
            ldpc.Vibe(circuit, method="sector_passing")


@pytest.mark.parametrize("rounds", [5, 14])
def test_a_circuit_with_a_cycle_of_three_rounds_takes_the_periodic_split_with_no_route_word(rounds) -> None:
    circuit = cycle_circuit(rounds)
    coordinates = circuit.get_detector_coordinates()
    times = np.array([coordinates[d][2] for d in range(circuit.num_detectors)])
    record = find_partition(circuit)
    assert record["found"] and record["source"] == "periodic_split" and record["logical_sector"] == 0
    assert record["time_split"] is None and list(record) == list(_split._RECORD_KEYS)
    # No time boundary serves; the residues are tried in order and the first with one logical sector is taken.
    assert all(c["logical_sector"] not in (0, 1) for c in record["candidates"] if c["kind"] == "time_split")
    tried = [(c["t"], c["logical_sector"]) for c in record["candidates"] if c["kind"] == "periodic_split"]
    assert tried == [(0.0, -2), (1.0, -2), (2.0, 0)] and _split.AUTO_SPLIT_PERIOD == 3
    assert record["candidates"][-1]["native_logical_sector"] == 0
    labels = ((times % 3 == 2) & (times != times.max())).astype(int).tolist()  # the last time holds the data readout
    assert record["labels"] == labels and 0 < sum(labels) < len(labels)

    decoder = ldpc.Vibe(circuit)
    assert isinstance(decoder, SectorDecoder) and decoder.explain()["route"] == "sector passing"
    partition = decoder.explain()["partition"]
    assert partition["schema"] == "automatic_split"
    assert partition["evidence"]["automatic_split"] == ("automatic periodic split: sector 1 holds the detectors with "
                                                        "time 2 modulo 3, the last time excepted; logical sector 0")
    shots = _shots(circuit, 300)
    rows = decoder.batch_decode(shots, num_threads=1)
    for other in (ldpc.Vibe(circuit, partition=labels), ldpc.Vibe(circuit, method="sector_passing"),
                  ldpc.Vibe.from_configuration(circuit, decoder.configuration())):
        assert isinstance(other, SectorDecoder) and np.array_equal(rows, other.batch_decode(shots, num_threads=1))
    assert decoder.configuration() == {}
    # The whole matrix keeps its name, and the single classes their whole-matrix default.
    assert not hasattr(ldpc.Vibe(circuit, method="full"), "model")
    assert not hasattr(ldpc.BpLsdDecoder(circuit, max_iterations=30), "model")
    assert hasattr(ldpc.Vibe(circuit, ensemble_size=1, max_iterations=5), "model")


def test_a_circuit_with_twin_faults_has_no_periodic_split_and_takes_one_sector() -> None:
    circuit = cycle_circuit(3, twins=True)
    record = find_partition(circuit)
    assert record["source"] == "one_sector" and record["labels"] == [0] * circuit.num_detectors
    assert [c["logical_sector"] for c in record["candidates"] if c["kind"] == "periodic_split"] == [-2, -2]
    decoder = ldpc.Vibe(circuit)
    assert isinstance(decoder, SectorDecoder) and decoder.explain()["route"] == "sector passing"
    shots = _shots(circuit, 300)
    rows = decoder.batch_decode(shots, num_threads=1)
    assert np.array_equal(rows, ldpc.Vibe(circuit, method="sector_passing").batch_decode(shots, num_threads=1))
    assert not hasattr(ldpc.Vibe(circuit, method="full"), "model")


@pytest.mark.parametrize("name", _SWITCHED)
def test_a_time_split_ends_the_search_before_the_periodic_splits(name, monkeypatch) -> None:
    # A circuit a time boundary serves never reaches the periodic splits, and with no route word its search builds no
    # model: Vibe(circuit) keeps the whole matrix there.
    circuit = _circuit(name)
    record = find_partition(circuit)
    assert record["source"] == "time_split" and not any(c["kind"] == "periodic_split" for c in record["candidates"])
    built = []
    monkeypatch.setattr(SectorModel, "_from_parent_records",
                        classmethod(lambda cls, *a, **k: built.append(1) or pytest.fail("a model was built")))
    model, alone = _split._automatic_split(circuit, periodic_only=True)
    assert model is None and not alone["found"] and built == []


@pytest.mark.parametrize("colour_only", [False, True], ids=["three-coordinates", "colour-coordinate"])
def test_a_detector_error_model_with_times_takes_the_periodic_split_as_its_circuit_does(colour_only) -> None:
    circuit = with_colour_coordinate(cycle_circuit(5)) if colour_only else cycle_circuit(5)
    dem = circuit.detector_error_model(decompose_errors=False)
    shots = _shots(circuit, 300)
    rows = ldpc.Vibe(circuit).batch_decode(shots, num_threads=1)
    for decoder in (ldpc.Vibe(dem), ldpc.Vibe(dem, method="sector_passing")):
        assert isinstance(decoder, SectorDecoder)
        assert decoder.explain()["partition"]["evidence"]["automatic_split"].startswith("automatic periodic split")
        assert np.array_equal(rows, decoder.batch_decode(shots, num_threads=1))
    # Where no split can serve, one sector needs no basis: the model's own coordinates do.
    small = with_colour_coordinate(cycle_circuit(3, twins=True)) if colour_only else cycle_circuit(3, twins=True)
    small_dem = small.detector_error_model(decompose_errors=False)
    one = ldpc.Vibe(small_dem)
    assert isinstance(one, SectorDecoder) and list(one._model.partition.counts) == [small_dem.num_detectors, 0]
    small_shots = _shots(small, 300)
    assert np.array_equal(one.batch_decode(small_shots, num_threads=1),
                          ldpc.Vibe(small).batch_decode(small_shots, num_threads=1))
    # A model without detector times has no periodic split to try.
    timeless = stim.DetectorErrorModel(re_times(str(dem)))
    assert not isinstance(_whole_or_refused(timeless), SectorDecoder)


def re_times(text: str) -> str:
    """A detector error model's text with every detector's coordinates cut to its first two."""
    import re

    return re.sub(r"detector\(([^,)]*),([^,)]*)[^)]*\)", r"detector(\1,\2)", text)


def _whole_or_refused(dem: stim.DetectorErrorModel):
    try:
        return ldpc.Vibe(dem)
    except ValueError:
        return None
