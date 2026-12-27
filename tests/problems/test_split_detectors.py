"""``ldpc.sector.split_detectors``: two sectors for a problem without detector coordinates, read from its mechanisms.

Its steps run in order: ``'classes'`` joins the detectors of every mechanism that is not the disjoint union of two
others' detector sets and moves classes out of the logical sector while every observable still factors through it (on
a CSS problem the classes are the check types); ``'periodic'`` splits the rounds it infers from the detector ids by a
residue (a memory whose checks change their basis in a cycle); ``'one_sector'`` keeps every detector in sector 0 and says why no split serves.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc import sector  # noqa: E402
from ldpc._sector import model as _model, split as _split  # noqa: E402
from ldpc.sector import SectorModel, find_partition, split_detectors  # noqa: E402
from _helpers import hamming74_pcm

from _circuits import circuit as packaged_circuit, cycle_circuit, s_gate_circuit, unclassified_circuit  # noqa: E402


#: The distance-3 colour code: both check types are the Hamming [7, 4] checks.
_HAMMING = hamming74_pcm()


def _colour_code() -> tuple[np.ndarray, np.ndarray]:
    """Code capacity with X, Z and Y faults: Z checks (rows 0-2) see X faults, X checks (rows 3-5) see Z faults, a Y
    fault is both; the Z logical (all seven qubits) flips under X and Y faults."""
    zero = np.zeros_like(_HAMMING)
    check = np.block([[_HAMMING, zero, _HAMMING], [zero, _HAMMING, _HAMMING]])
    ones, none = np.ones((1, 7), dtype=np.uint8), np.zeros((1, 7), dtype=np.uint8)
    return check, np.hstack([ones, none, ones])


def _dem(check: np.ndarray, observables: np.ndarray, p: float = 0.01) -> stim.DetectorErrorModel:
    """One ``error`` a column, then every detector declared, so the model keeps its detector count."""
    lines = [f"error({p})" + "".join(f" D{d}" for d in np.flatnonzero(check[:, j]))
             + "".join(f" L{o}" for o in np.flatnonzero(observables[:, j])) for j in range(check.shape[1])]
    lines += [f"detector D{d}" for d in range(check.shape[0])]
    return stim.DetectorErrorModel("\n".join(lines))


def _strip(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The circuit's undecomposed model with every detector's coordinates removed (each detector still declared)."""
    text = str(circuit.detector_error_model(decompose_errors=False).flattened())
    stripped = stim.DetectorErrorModel(re.sub(r"(?m)^detector\([^)]*\)", "detector", text))
    assert stripped.num_detectors == circuit.num_detectors and not any(stripped.get_detector_coordinates().values())
    return stripped


def _stripped(name: str) -> tuple[stim.Circuit, stim.DetectorErrorModel]:
    """A packaged circuit and its stripped model."""
    circuit = packaged_circuit(name)
    return circuit, _strip(circuit)


def test_a_css_matrix_splits_by_check_type_with_the_logical_type_in_its_sector() -> None:
    check, observables = _colour_code()
    split = split_detectors(check, observables)
    labels = split["labels"]
    assert split["method"] == "classes" and labels.dtype == np.uint8 and labels.tolist() == [0, 0, 0, 1, 1, 1]
    model = SectorModel.from_dem(_dem(check, observables), partition=labels)
    assert int(model._native.logical_sector) == 0
    # The X logical flips under Z and Y faults: the same split, the X checks now the logical sector.
    x_logical = np.hstack([np.zeros((1, 7)), np.ones((1, 7)), np.ones((1, 7))]).astype(np.uint8)
    assert split_detectors(check, x_logical)["labels"].tolist() == [0, 0, 0, 1, 1, 1]
    assert int(SectorModel.from_dem(_dem(check, x_logical), partition=labels)._native.logical_sector) == 1


def test_a_matrix_and_its_detector_error_model_split_alike_and_the_split_decodes() -> None:
    check, observables = _colour_code()
    dem = _dem(check, observables)
    labels = split_detectors(dem)["labels"]
    assert np.array_equal(labels, split_detectors(ldpc.PCM(6, 21, *_csr(check)), observables)["labels"])
    decoder = ldpc.Vibe(dem, partition=labels)
    assert type(decoder).__name__ == "_SectorDecoder"
    syndromes = check[:, [0, 9, 16]].T  # an X fault, a Z fault and a Y fault, one a shot
    flips = decoder.batch_decode(np.ascontiguousarray(syndromes))
    assert flips.reshape(-1).tolist() == [1, 0, 1]


def _csr(matrix: np.ndarray) -> tuple[list[int], list[int]]:
    rows, cols = np.nonzero(matrix)
    return np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=matrix.shape[0]))]).tolist(), cols.tolist()


@pytest.mark.parametrize("path", ["surface_uniform_d3_x_p1e-3",
                                  "superdense_uniform_d3_p1e-3",
                                  "bb72_uniform_d6_p1e-3_xz"])
def test_a_stripped_css_circuit_recovers_its_coordinate_split(path) -> None:
    circuit, stripped = _stripped(path)
    split = split_detectors(stripped)
    labels = split["labels"]
    coordinates = np.array(find_partition(circuit)["labels"], dtype=np.uint8)
    assert split["method"] == "classes"
    assert np.array_equal(labels, coordinates) or np.array_equal(labels, 1 - coordinates)
    assert type(ldpc.Vibe(stripped, partition=labels)).__name__ == "_SectorDecoder"


def test_the_classes_do_not_depend_on_the_block_of_pairwise_differences(monkeypatch) -> None:
    """The classes test each set against its least detector's group a block of rows at a time: a block of one row, of
    a few rows and of the whole group give the same classes (groups of up to tens of sets here)."""
    dem = packaged_circuit("bb72_uniform_d6_p1e-3_xz").detector_error_model()
    sets = [r.detectors for r in _model._parent_records(dem, True)[0] if 0.0 < r.probability < 1.0]
    whole = _split._mechanism_classes(sets, dem.num_detectors)
    assert np.unique(whole).size < dem.num_detectors   # some sets join their detectors
    for block in (1, 5, 64):
        monkeypatch.setattr(_split, "_CLASS_BLOCK", block)
        assert np.array_equal(_split._mechanism_classes(sets, dem.num_detectors), whole), block


@pytest.mark.parametrize("rounds", [5, 7])
def test_a_stripped_circuit_with_a_cycle_of_three_rounds_takes_their_periodic_split(rounds) -> None:
    circuit = cycle_circuit(rounds)
    stripped = _strip(circuit)
    split = split_detectors(stripped)
    record = find_partition(circuit)
    assert split["method"] == "periodic" and record["source"] == "periodic_split"
    assert split["labels"].tolist() == record["labels"]
    assert "at 2 modulo 3, the last round excepted" in split["reason"]
    shots = circuit.compile_detector_sampler(seed=5).sample(256)
    assert np.array_equal(ldpc.Vibe(stripped, partition=split["labels"]).batch_decode(shots),
                          ldpc.Vibe(circuit).batch_decode(shots))
    # No route takes the inferred periodic split: with no route word the model without coordinates keeps the whole
    # matrix, and a route word is refused (no classes split serves).
    assert not hasattr(ldpc.Vibe(stripped), "model")
    with pytest.raises(ValueError, match="found no compatible detector annotations"):
        ldpc.Vibe(stripped, method="sector_passing")


def test_twin_mechanisms_leave_no_split() -> None:
    check, observables = _colour_code()
    twin = np.hstack([check, check[:, :1]]), np.hstack([observables, 1 - observables[:, :1]])
    split = split_detectors(*twin)
    assert split["method"] == "one_sector" and not split["labels"].any()
    assert split["reason"] == ("two mechanisms with the same detectors flip different observables, so no split has "
                               "one logical sector")


def test_a_logical_flip_without_detectors_leaves_no_split() -> None:
    check, observables = _colour_code()
    silent = np.hstack([check, np.zeros((6, 1), dtype=np.uint8)]), np.hstack([observables, [[1]]]).astype(np.uint8)
    split = split_detectors(*silent)
    assert split["method"] == "one_sector" and split["reason"].startswith("a mechanism flips observables [0] and no detector")


def test_one_check_type_leaves_one_sector() -> None:
    repetition = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    split = split_detectors(repetition, np.array([[1, 0, 0, 0]], dtype=np.uint8))
    assert split["method"] == "one_sector" and split["labels"].tolist() == [0, 0, 0]
    assert split["reason"].startswith("the observables need every class of detectors (1)")
    model = SectorModel.from_dem(_dem(repetition, np.array([[1, 0, 0, 0]], dtype=np.uint8)),
                                 partition=split["labels"])
    assert model.partition.counts == (3, 0)


def test_no_flipped_observable_leaves_no_split() -> None:
    check, observables = _colour_code()
    split = split_detectors(check, np.zeros_like(observables))
    assert split["method"] == "one_sector" and split["reason"].startswith("no mechanism flips an observable")


def test_the_inputs_it_refuses() -> None:
    check, observables = _colour_code()
    circuit = stim.Circuit.generated("repetition_code:memory", rounds=2, distance=3, before_round_data_depolarization=0.01)
    with pytest.raises(TypeError, match="a circuit carries its own split"):
        split_detectors(circuit)
    with pytest.raises(TypeError, match="needs logical_observables="):
        split_detectors(check)
    with pytest.raises(TypeError, match="goes with a check matrix"):
        split_detectors(_dem(check, observables), observables)
    with pytest.raises(ValueError, match="logical_observables has 7 columns"):
        split_detectors(check, observables[:, :7])


def test_a_classified_problem_never_runs_the_mechanisms_split(monkeypatch) -> None:
    """A problem the schemas classify keeps its route: the mechanisms' split is not run."""
    def refuse(*args, **kwargs):
        raise AssertionError("the mechanisms' split ran on a classified problem")

    monkeypatch.setattr(_split, "_mechanism_split", refuse)
    classified = packaged_circuit("surface_uniform_d3_x_p1e-3")
    assert type(ldpc.Vibe(classified)).__name__ == "_SectorDecoder"
    assert type(ldpc.Vibe(classified, method="sector_passing")).__name__ == "_SectorDecoder"
    assert find_partition(classified)["source"] == "schema"


def test_a_route_word_decodes_a_model_without_coordinates_by_the_mechanisms_split() -> None:
    """A route word takes the classes split of a model whose detectors carry no coordinates and decodes as its circuit
    does; with no route word the model keeps the whole matrix."""
    circuit, stripped = _stripped("surface_uniform_d3_x_p1e-3")
    labels = split_detectors(stripped)["labels"]
    decoder = ldpc.Vibe(stripped, method="sector_passing")
    assert type(decoder).__name__ == "_SectorDecoder"
    assert decoder.model.partition.schema == _split.AUTO_SPLIT_SCHEMA
    evidence = decoder.model.partition.evidence[_split.AUTO_SPLIT_SCHEMA]
    assert evidence.startswith("automatic split from the mechanisms: ")
    assert np.array_equal(decoder.model.partition.labels, labels)
    shots = circuit.compile_detector_sampler(seed=3).sample(512)
    assert np.array_equal(decoder.batch_decode(shots), ldpc.Vibe(circuit).batch_decode(shots))
    assert not hasattr(ldpc.Vibe(stripped), "model")


def test_no_route_word_keeps_the_whole_matrix_of_a_repetition_memory_model() -> None:
    """Stim's repetition-code model holds its time at coordinate 1, so it reads as carrying no times: with no route
    word it decodes as its whole matrix, as method='full' does, and as its circuit does on the same shots."""
    circuit = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=5,
                                     before_measure_flip_probability=1e-2)
    dem = circuit.detector_error_model()
    plain = ldpc.Vibe(dem)
    assert not hasattr(plain, "model")
    full = ldpc.Vibe(dem, method="full", max_iterations=5, min_sum_normalization=0.875, refinement=32)
    assert type(plain).__name__ == type(full).__name__
    detectors, observables = circuit.compile_detector_sampler(seed=11).sample(20_000, separate_observables=True)
    rows = [np.asarray(d.batch_decode(detectors.astype(np.uint8)), dtype=bool)
            for d in (plain, full, ldpc.Vibe(circuit))]
    assert np.array_equal(rows[0], rows[1])
    failures = [int(np.any(r != observables, axis=1).sum()) for r in rows]
    assert failures[0] <= failures[2] + 2


@pytest.mark.parametrize("name", ["time_split_three", "time_split_wide", "s_gate"])
def test_a_circuit_no_schema_classifies_takes_the_classes_split_first(name) -> None:
    circuit = s_gate_circuit() if name == "s_gate" else unclassified_circuit(name)
    stripped = _strip(circuit)
    record = find_partition(circuit)
    assert record["source"] == "classes" and record["candidates"][0]["kind"] == "classes"
    assert record["labels"] == split_detectors(stripped)["labels"].tolist()
    assert ldpc.Vibe(circuit, method="sector_passing").model.partition.labels.tolist() == record["labels"]
    # With no route word a circuit whose detectors carry times keeps its default: the whole matrix here.
    assert not hasattr(ldpc.Vibe(circuit), "model")


def test_one_check_type_keeps_the_whole_matrix() -> None:
    """One check type: the cascade gives one sector, and a model without coordinates keeps the whole matrix (a route
    word is refused)."""
    _, stripped = _stripped("bb72_uniform_d6_p1e-3_x")
    assert split_detectors(stripped)["method"] == "one_sector"
    assert not hasattr(ldpc.Vibe(stripped), "model")
    with pytest.raises(ValueError, match="found no compatible detector annotations"):
        ldpc.Vibe(stripped, method="sector_passing")


def test_twin_mechanisms_take_the_route_of_their_problem() -> None:
    """Twin mechanisms: the cascade gives one sector. The circuit's sector-passing route decodes its parents in one
    sector; its model without coordinates keeps the whole matrix with no route word."""
    circuit, stripped = _stripped("surface_twins_d3_z")
    assert split_detectors(stripped)["method"] == "one_sector"
    decoder = ldpc.Vibe(circuit)
    assert type(decoder).__name__ == "_SectorDecoder" and decoder.model.partition.counts == (circuit.num_detectors, 0)
    assert not hasattr(ldpc.Vibe(stripped), "model")


def test_a_route_word_takes_one_sector_on_twin_mechanisms_without_coordinates() -> None:
    """Twin mechanisms on a model without coordinates: ``method='sector_passing'`` decodes the parents in one sector, as on the circuit, at the class door and in a Sinter
    worker."""
    pytest.importorskip("sinter")
    from ldpc import sinter_decoder
    circuit, stripped = _stripped("surface_twins_d3")
    shots = circuit.compile_detector_sampler(seed=7).sample(48)
    packed = np.packbits(shots, axis=1, bitorder="little")
    for cls, keywords in ((ldpc.Vibe, dict(method="sector_passing")),
                          (ldpc.Vibe, dict(method="sector_passing", ensemble_size=1, max_iterations=30))):
        door = cls(stripped, **keywords)
        assert door.model.partition.counts == (circuit.num_detectors, 0)
        assert door.model.partition.schema == _split.AUTO_SPLIT_SCHEMA
        assert door.model.partition.evidence[_split.AUTO_SPLIT_SCHEMA] == _split._ONE_SECTOR_EVIDENCE
        rows = np.asarray(door.batch_decode(shots))
        assert np.array_equal(rows, cls(circuit, **keywords).batch_decode(shots))
        worker = sinter_decoder.SinterDecoder(cls, **keywords).compile_decoder_for_dem(dem=stripped)
        predicted = worker.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        assert np.array_equal(np.unpackbits(predicted, axis=1, bitorder="little")[:, :rows.shape[1]], rows)


@pytest.mark.parametrize("cls, keywords", [
    (ldpc.Vibe, dict(method="sector_passing")),
    (ldpc.Vibe, dict(method="sector_passing", ensemble_size=1, max_iterations=4)),
], ids=["vibe-sector", "single-flag"])
@pytest.mark.parametrize("source", ["surface_uniform_d3_x_p1e-3", "greedy", "s_gate",
                                    "time split"], ids=["stripped-surface", "unclassified", "s-gate", "time-split"])
def test_a_route_word_takes_one_split_at_the_class_door_and_in_the_sinter_worker(cls, keywords, source) -> None:
    """Every explicit route word takes the same automatic split on a detector error model at the class door and in a
    Sinter worker: the classes split, on a model without coordinates and on a model no schema classifies, and the
    time split on a model whose classes leave no split and whose times do."""
    pytest.importorskip("sinter")
    from ldpc import sinter_decoder
    if source == "time split":  # detector 0 at time 0, detectors 1 to 6 at time 1, each joined to detector 0
        dem = stim.DetectorErrorModel("\n".join(["error(0.01) D0", *(f"error(0.01) D0 D{i} L0" for i in range(1, 7)),
                                                 "detector(0, 0, 0) D0",
                                                 *(f"detector({i}, 0, 1) D{i}" for i in range(1, 7))]))
        labels = np.array([0, 1, 1, 1, 1, 1, 1], dtype=np.uint8)
        shots = dem.compile_sampler(seed=7).sample(256)[0].astype(np.uint8)
    else:
        real = {"greedy": lambda: unclassified_circuit("greedy"), "s_gate": s_gate_circuit}
        circuit, stripped = (real[source](), None) if source in real else _stripped(source)
        dem = stripped if source.startswith("surface") else circuit.detector_error_model(decompose_errors=False)
        labels = split_detectors(dem)["labels"]
        shots = circuit.compile_detector_sampler(seed=7).sample(256).astype(np.uint8)
    door = cls(dem, **keywords)
    worker = sinter_decoder.SinterDecoder(cls, **keywords).compile_decoder_for_dem(dem=dem)._decoder
    if hasattr(door, "model"):
        assert np.array_equal(door.model.partition.labels, labels)
        assert np.array_equal(worker.model.partition.labels, labels)
    assert np.array_equal(door.batch_decode(shots), worker.batch_decode(shots))


def test_a_two_basis_model_whose_observables_both_sectors_carry_keeps_its_two_sectors() -> None:
    """The schemas' split leaves an X and a Z observable split over both sectors and no two parents are twins: the
    sector-passing route keeps the two sectors, as two halves and with the joint plan named; only twins take one
    sector."""
    dem = stim.DetectorErrorModel("error(0.01) D0 L0\nerror(0.01) D1 L1\nerror(0.01) D0 D1 L0 L1\n"
                                  "detector(1, 1, 0, 0) D0\ndetector(1, 1, 0, 3) D1")
    assert int(sector.SectorModel.from_dem(dem)._native.logical_sector) == -2
    shots = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.uint8)
    joint = dict(passes=4, iterations_per_pass=[1, 2, 4, 2])
    for keywords, halves in (({}, 2), (dict(method="sector_passing"), 2), (joint, 0)):
        decoder = ldpc.Vibe(dem, **keywords)
        explained = decoder.explain()
        assert decoder.model.partition.counts == (1, 1)
        assert _split.AUTO_SPLIT_SCHEMA not in decoder.model.partition.evidence
        assert len(explained.get("halves", ())) == halves, keywords
        assert ("no one sector decides every observable" in explained["note"]) == (halves == 0), keywords
        assert decoder.batch_decode(shots).tolist() == [[0, 0], [1, 0], [0, 1], [1, 1]], keywords
