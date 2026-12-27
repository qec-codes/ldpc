"""Detector classification: each detector's X-check (0) or Z-check (1) sector.

``css_frames_v1`` and ``'auto'`` against an independent error-injection oracle on every packaged circuit and its CZ and
Hadamard-turned forms; copies with colour-only, missing, exchanged and wrong coordinates through both doors (``SectorModel``
and ``ldpc.Vibe``); circuits that are CSS in no Hadamard frame; what each schema refuses; and custom splits, labels and
rules, taken as given.
"""

from __future__ import annotations

import collections
import re

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc._sector import css_frames as _css_frames, schemas as _schemas  # noqa: E402
from ldpc.schedules import AxisScheduleSpec  # noqa: E402
from ldpc._sector.partition import _DetectorPartition  # noqa: E402
from ldpc._sector.schemas import _SCHEMAS, _classify_detectors  # noqa: E402
from ldpc.sector import SectorModel  # noqa: E402

from _circuits import (MADE_CIRCUITS, circuit as packaged_circuit, circuit_names, colour_only, cycle_circuit, keep_colour,
                       recoordinate)
from _helpers import SectorDecoder  # noqa: E402

#: Every circuit by its name without the noise level, with its levels.
_LEVELS: dict[str, list[str]] = {}
for _name in (*circuit_names(), *MADE_CIRCUITS):
    _LEVELS.setdefault(re.sub(r"_p\de-\d", "", _name), []).append(_name)


def _same_split(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two labellings split the detectors alike, whatever they call the two sectors."""
    a, b = np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)
    return bool(np.array_equal(a, b) or np.array_equal(a, 1 - b))


def _exchanged(values: list[str], index: int) -> list[str]:
    return values[:3] + [str((int(float(values[3])) + 3) % 6)]


def _three_flipped(values: list[str], index: int) -> list[str]:
    return _exchanged(values, index) if index in (5, 17, 29) else values


# ---------------------------------------------------------------------------
# the independent oracle
# ---------------------------------------------------------------------------
_MEASURE = {"M": "Z", "MZ": "Z", "MR": "Z", "MRZ": "Z", "MX": "X", "MRX": "X"}
_RESET = {"R", "RZ", "RX"}
_TWO_QUBIT = {"CX", "CNOT", "CZ"}


def _oracle_classes(circuit: stim.Circuit) -> np.ndarray:
    """Each detector's class from data-qubit errors read through Stim's own error model, independent of the library.

    Data qubits are the qubits measured once. Without the circuit's noise, single-qubit errors are inserted on every
    data qubit before the first two-qubit gate, after every measurement of ancillas only, and before every
    measurement of data qubits. At each point a data qubit's error is its final readout Pauli carried back through
    the Hadamards it receives before that readout: run A inserts the Pauli that anticommutes with it, run B the Pauli
    itself. Class 0 holds the detectors run A flips, class 1 those run B flips; the two must be disjoint and cover
    every detector.
    """
    flat = list(circuit.without_noise().flattened())
    measured: collections.Counter[int] = collections.Counter()
    for inst in flat:
        if inst.name in _MEASURE:
            measured.update(t.value for t in inst.targets_copy())
    data = sorted(q for q, n in measured.items() if n == 1)
    data_set = set(data)
    parity: collections.Counter[int] = collections.Counter()
    final: dict[int, tuple[str, int]] = {}
    points: list[tuple[int, dict[int, int]]] = []
    entangled = False
    for i, inst in enumerate(flat):
        if not entangled and inst.name in _TWO_QUBIT:
            entangled = True
            points.append((i, dict((q, parity[q]) for q in data)))
        if inst.name in _MEASURE and entangled:
            qubits = [t.value for t in inst.targets_copy()]
            if any(q in data_set for q in qubits):
                points.append((i, dict((q, parity[q]) for q in data)))
                for q in qubits:
                    if q in data_set:
                        final[q] = (_MEASURE[inst.name], parity[q])
            else:
                points.append((i + 1, dict((q, parity[q]) for q in data)))
        elif inst.name == "H":
            parity.update(t.value for t in inst.targets_copy())
        elif inst.name in _RESET:
            for t in inst.targets_copy():
                if t.value in data_set:
                    parity[t.value] = 0
    assert set(final) == data_set, "every data qubit is read out once"
    other = {"X": "Z", "Z": "X"}

    def flipped(anticommuting: bool) -> set[int]:
        inserted: dict[int, list[dict[int, int]]] = collections.defaultdict(list)
        for i, frame in points:
            inserted[i].append(frame)
        lines: list[str] = []  # parsed once: a stim.Circuit grown one append at a time costs a minute on BB144
        for i, inst in enumerate(flat + [None]):
            for frame in inserted.get(i, []):
                paulis: dict[str, list[int]] = {"X": [], "Z": []}
                for q in data:
                    basis, at_readout = final[q]
                    readout = basis if (at_readout - frame[q]) % 2 == 0 else other[basis]
                    paulis[other[readout] if anticommuting else readout].append(q)
                for pauli, qubits in paulis.items():
                    if qubits:
                        lines.append(f"{pauli}_ERROR(0.01) " + " ".join(map(str, qubits)))
            if inst is None:
                continue
            lines.append(str(inst))
        noiseless = stim.Circuit("\n".join(lines))
        model = noiseless.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
        return {t.val for e in model.flattened() if e.type == "error" for t in e.targets_copy()
                if t.is_relative_detector_id()}

    first, second = flipped(True), flipped(False)
    assert not first & second, "the two classes are disjoint"
    assert first | second == set(range(circuit.num_detectors)), "the two classes cover every detector"
    classes = np.zeros(circuit.num_detectors, dtype=np.uint8)
    classes[sorted(second)] = 1
    return classes


# ---------------------------------------------------------------------------
# every circuit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("form", _LEVELS)
def test_every_circuit_splits_as_the_error_injection_oracle_with_the_x_checks_in_sector_0(form: str) -> None:
    circuits = [packaged_circuit(name) for name in _LEVELS[form]]
    # The oracle and the frames read the circuit without its noise, which is one circuit at every noise level. Its
    # class 0 holds the checks of the memory's own basis, which is Z for a surface memory `_z` and for BB72.
    assert all(circuit.without_noise() == circuits[0].without_noise() for circuit in circuits)
    labels = _oracle_classes(circuits[0]) ^ np.uint8(form.endswith("_z") or form in ("bb72_uniform_d6_xz", "bb72_cz_d6"))
    for circuit in circuits:
        dem = circuit.detector_error_model(decompose_errors=False)
        given = dict(detector_count=dem.num_detectors, coordinates=dem.get_detector_coordinates())
        if "twins" not in form:   # no gate joins the added check of a twins circuit to the others
            frames = _classify_detectors(detector_count=dem.num_detectors, schema="css_frames_v1", circuit=circuit)
            assert _same_split(frames.labels, labels)
        part = _classify_detectors(**given, circuit=circuit)
        np.testing.assert_array_equal(part.labels, labels)
        assert part.evidence["css_frames_v1"].startswith("decides; numbers from ")
        # The coordinates of the detector error model alone name the bases, where it has any.
        if form.startswith("bb"):
            with pytest.raises(ValueError, match="^auto: no schema could classify the detectors"):
                _classify_detectors(**given)
        else:
            np.testing.assert_array_equal(_classify_detectors(**given).labels, labels)
        # A rule on the basis coordinate gives the automatic labels.
        if given["coordinates"] and all(len(c) >= 4 for c in given["coordinates"].values()):
            assert [int(given["coordinates"][d][3] >= 3) for d in range(dem.num_detectors)] == labels.tolist()


# ---------------------------------------------------------------------------
# copies with colour-only, missing, exchanged and wrong coordinates, through both doors
# ---------------------------------------------------------------------------
_CZ_CIRCUITS = ("superdense_cz_d5", "surface_cz_d5", "bb72_cz_d6")


def test_a_made_circuit_has_the_faults_of_its_packaged_circuit() -> None:
    for name, (source, _) in MADE_CIRCUITS.items():
        if "twins" not in name:
            made, given = ({str(fault.targets_copy()): fault.args_copy()[0] for fault in
                            packaged_circuit(n).flattened().detector_error_model() if fault.type == "error"}
                           for n in (name, source))
            assert made == pytest.approx(given, rel=1e-12), name


@pytest.mark.parametrize("name, copy", [("superdense_cz_d5", "colour_only"), ("superdense_cz_d5", "no_fourth"),
                                        ("superdense_cz_d5", "no_coordinates"), ("surface_cz_d5", "no_coordinates"),
                                        ("superdense_turned_d5", "colour_only"), ("superdense_turned_d5", "no_coordinates")])
def test_a_cz_circuit_without_its_basis_coordinate_splits_from_its_frames(name: str, copy: str) -> None:
    # Every record is read with M, so the measurement basis reads one sector; the split is the circuit's own.
    rule = {"colour_only": keep_colour, "no_fourth": lambda v, i: v[:3], "no_coordinates": lambda v, i: []}[copy]
    annotated = SectorModel.from_circuit(packaged_circuit(name)).partition.labels
    circuit = recoordinate(packaged_circuit(name), rule)
    model = SectorModel.from_circuit(circuit)
    # Detector 0 of each of these memories is annotated X: where nothing else numbers the sectors, the convention
    # (detector 0 is in sector 0) gives the annotated labels too, so the copy decodes as the circuit does.
    assert np.array_equal(model.partition.labels, annotated)
    assert model.partition.evidence["css_frames_v1"] in ("decides; numbers from detecting_regions_v1: sector 0 holds "
                                                         "the X-check detectors",
                                                         "decides; numbers by convention: detector 0 is in sector 0")
    assert model.partition.evidence["measurement_basis_v1"] == "single sector"
    decoder = ldpc.Vibe(circuit)
    assert isinstance(decoder, SectorDecoder)
    assert np.array_equal(decoder.model.partition.labels, model.partition.labels)
    if copy != "no_coordinates":  # the coordinates of the detector error model alone establish no basis
        dem = circuit.detector_error_model(decompose_errors=False)
        with pytest.raises(ValueError):
            SectorModel.from_dem(dem)


@pytest.mark.parametrize("name", ("superdense_cz_d5", "superdense_turned_d5", "superdense_uniform_d5_p1e-3"))
def test_wrong_basis_coordinates_are_refused_and_the_circuit_alone_overrides_them(name: str) -> None:
    circuit = recoordinate(packaged_circuit(name), _three_flipped)
    with pytest.raises(ValueError, match=r"^auto: basis_coordinate_v1 disagrees with css_frames_v1, .* on detectors "
                                         r"5, 17.*give the split with partition="):
        SectorModel.from_circuit(circuit)
    by_circuit = SectorModel._from_circuit(circuit, schema="css_frames_v1")
    assert np.array_equal(by_circuit.partition.labels, SectorModel.from_circuit(packaged_circuit(name)).partition.labels)
    decoder = ldpc.Vibe(circuit)
    assert not isinstance(decoder, SectorDecoder)
    assert "basis_coordinate_v1 disagrees with css_frames_v1" in decoder.explain()["note"]


def test_exchanged_bases_number_the_sectors_where_nothing_else_does() -> None:
    # On the turned circuit only the basis coordinate numbers the sectors: its numbers are taken.
    name = "superdense_turned_d5"
    exchanged = SectorModel.from_circuit(recoordinate(packaged_circuit(name), _exchanged))
    assert np.array_equal(exchanged.partition.labels, 1 - SectorModel.from_circuit(packaged_circuit(name)).partition.labels)
    # On the superdense circuit the measurement basis names them too, and the two names disagree.
    name = "superdense_uniform_d5_p1e-3"
    with pytest.raises(ValueError, match=r"^auto: schemas disagree on 90 detectors \(basis_coordinate_v1 vs "
                                         r"measurement_basis_v1\): they split the detectors alike and number"):
        SectorModel.from_circuit(recoordinate(packaged_circuit(name), _exchanged))


def test_ignored_detectors_leave_the_split_to_the_circuit() -> None:
    # A fourth coordinate of -1 marks an ignored detector, which the basis coordinate refuses; the circuit decides.
    name = "superdense_uniform_d5_p1e-3"
    circuit = recoordinate(packaged_circuit(name), lambda v, i: v[:3] + ["-1"] if i % 7 == 0 else v)
    model = SectorModel.from_circuit(circuit)
    assert np.array_equal(model.partition.labels, SectorModel.from_circuit(packaged_circuit(name)).partition.labels)
    assert model.partition.evidence["basis_coordinate_v1"].startswith("skipped: basis_coordinate_v1 admits")


def test_colour_only_coordinates_alone_are_refused_by_both_doors() -> None:
    circuit = colour_only(packaged_circuit(_CZ_CIRCUITS[0]))
    dem = circuit.detector_error_model(decompose_errors=False)
    with pytest.raises(ValueError, match="^auto: colour-only coordinates do not establish an X/Z basis"):
        SectorModel.from_dem(dem)
    with pytest.raises(ValueError, match="cannot be split into its sectors without the circuit or a partition"):
        ldpc.Vibe(dem)
    assert np.array_equal(SectorModel.from_dem(dem, circuit=circuit).partition.labels,
                          SectorModel.from_circuit(circuit).partition.labels)


@pytest.mark.parametrize("copy", ["colour_only", "no_coordinates"])
def test_each_sector_passing_path_is_coloured_on_its_own_sectors_matrix(copy: str) -> None:
    rule = keep_colour if copy == "colour_only" else (lambda v, i: [])
    circuit = recoordinate(packaged_circuit("surface_cz_d5" if copy == "no_coordinates" else "superdense_cz_d5"), rule)
    decoder = ldpc.Vibe(circuit)
    assert isinstance(decoder, SectorDecoder)
    model = decoder.model
    for s in (0, 1):
        local = model.sector_matrix(s, rewritten=True)
        classes = AxisScheduleSpec.from_sector(decoder, s).layers
        assert all(local[list(members)].sum(axis=0).max() == 1 for members in classes)
        class_of = {unit: k for k, members in enumerate(classes) for unit in members}
        for path in range(decoder.explain()["options"]["ensemble_size"]):
            order = decoder.path_order(path, s).tolist()
            assert sorted(order) == list(range(local.shape[0]))
            start = 0
            while start < len(order):  # the order is whole colour classes of this sector's matrix, one after another
                members = classes[class_of[order[start]]]
                block = order[start:start + len(members)]
                assert sorted(block) == sorted(members) and block == sorted(block)
                start += len(members)


# ---------------------------------------------------------------------------
# circuits that are CSS in no Hadamard frame, and the gate rules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text, refusal", [
    ("R 0\nS 0\nM 0\nDETECTOR rec[-1]", "S is a CSS gate in no Hadamard frame"),
    ("RY 0\nMY 0\nDETECTOR rec[-1]", "RY reads or prepares a Y basis"),
    ("R 0 1\nM 0\nCX rec[-1] 1\nM 1\nDETECTOR rec[-1]", "a classically controlled CX joins the two error types"),
    ("R 0 1\nH 0 1\nCZ 0 1\nH 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]",
     "the circuit is CSS in no Hadamard frame: detector 0 contradicts the frames"),
    ("RX 0 1\nR 2\nCX 0 2\nM 2\nMX 0 1\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-1] rec[-3]",
     "the circuit is CSS in no Hadamard frame: detector 1 contradicts the frames"),
    ("MPAD 0\nDETECTOR rec[-1]", "detector 0 compares no measurement record that has a basis"),
    ("R 0 1\nM 0 1\nM 0 1\nDETECTOR rec[-1] rec[-3]\nDETECTOR rec[-2] rec[-4]",
     "the detectors fall in 2 sets of frames that no gate or detector joins"),
])
def test_a_circuit_css_in_no_frame_is_refused_by_name(text: str, refusal: str) -> None:
    circuit = stim.Circuit(text)
    with pytest.raises(ValueError, match=f"^css_frames_v1: {re.escape(refusal)}"):
        _classify_detectors(detector_count=circuit.num_detectors, schema="css_frames_v1", circuit=circuit)


@pytest.mark.parametrize("text, types", [("RY 0\nTICK\nMY 0\nDETECTOR rec[-1]", "['Y']"),
                                         ("R 0\nRX 1\nTICK\nM 0\nMX 1\nDETECTOR rec[-1] rec[-2]", "['X', 'Z']")])
def test_a_detector_with_a_region_of_another_type_is_refused_with_its_types(text: str, types: str) -> None:
    with pytest.raises(ValueError, match=re.escape(f"detector 0 is not a pure X- or Z-type region ({types})")):
        _classify_detectors(detector_count=1, schema="detecting_regions_v1", circuit=stim.Circuit(text))


def test_one_sector_that_the_measurement_basis_alone_reads_is_no_split() -> None:
    """Each record of the circuit is read with M, and its S gate is CSS in no frame."""
    for rule, words in ((lambda values, index: values[:3], "only measurement_basis_v1 reports a single sector"),
                        (keep_colour, "names colours, not an X/Z basis")):
        circuit = recoordinate(packaged_circuit("superdense_turned_d5"), rule) + stim.Circuit("S 0")
        with pytest.raises(ValueError, match=words):
            SectorModel.from_circuit(circuit)
        decoder = ldpc.Vibe(circuit)
        assert not isinstance(decoder, SectorDecoder) and words in decoder.explain()["note"]


def test_a_schema_refuses_the_coordinates_and_the_records_it_cannot_read() -> None:
    for schema, coordinates, words in (("basis_coordinate_v1", (0, 0, 0, -1), "0..5"), ("basis_coordinate_v1", (0, 0, 0, 2.4), "integral"),
                                       ("stim_rotated_v1", (1, 0, 0), "even"), ("rgb_only", (0, 0, 0, 1), "unsupported schema")):
        with pytest.raises(ValueError, match=words):
            _classify_detectors(detector_count=1, schema=schema, coordinates={0: coordinates})
    # Colours alone name no basis; the schema by its name reads them as the X checks.
    colours = {0: (0, 0, 0, 0), 1: (2, 0, 0, 1), 2: (4, 0, 0, 2)}
    with pytest.raises(ValueError, match="colour-only"):
        _classify_detectors(detector_count=3, coordinates=colours)
    assert _classify_detectors(detector_count=3, schema="basis_coordinate_v1", coordinates=colours).counts == (3, 0)
    # The first detector reads the MZZ record, a Z parity; the record before it is the X measurement.
    parity = stim.Circuit("RX 0\nR 1 2\nMX 0\nMZZ 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]")
    assert _classify_detectors(detector_count=2, schema="measurement_basis_v1", circuit=parity).labels.tolist() == [1, 0]
    with pytest.raises(ValueError, match="^circuit= has 2 detectors and the error model 1$"):
        _classify_detectors(detector_count=1, circuit=parity)
    for name, line in (("MPAD", "MPAD 0"), ("HERALDED_ERASE", "HERALDED_ERASE(0.1) 1")):
        with pytest.raises(ValueError, match=f"^measurement_basis_v1 does not classify {name} records$"):
            _classify_detectors(detector_count=1, schema="measurement_basis_v1",
                                circuit=stim.Circuit(f"RX 0\nMX 0\n{line}\nDETECTOR rec[-2]"))


def test_auto_reads_the_other_schemas_where_css_frames_refuses() -> None:
    circuit = cycle_circuit(3)
    with pytest.raises(ValueError, match="^auto: no schema could classify the detectors.*css_frames_v1: skipped: "
                                         "css_frames_v1: RY reads or prepares a Y basis"):
        SectorModel.from_circuit(circuit)
    # Two separate qubits, each read twice in its own basis: the measurement basis names each one's sector.
    circuit = stim.Circuit("R 0\nRX 1\nM 0\nMX 1\nM 0\nMX 1\nDETECTOR rec[-2] rec[-4]\nDETECTOR rec[-1] rec[-3]")
    part = _classify_detectors(detector_count=2, circuit=circuit)
    assert part.labels.tolist() == [1, 0]
    assert part.evidence["css_frames_v1"] == ("decides; numbers from measurement_basis_v1: sector 0 holds the "
                                              "X-check detectors")


@pytest.mark.parametrize("gate, rule", [
    ("H", ("toggle",)), ("SQRT_Y", ("toggle",)), ("I", ("keep",)), ("X", ("keep",)), ("Z", ("keep",)),
    ("CX", ("pair", 0, False)), ("CZ", ("pair", 1, False)), ("XCX", ("pair", 1, False)), ("XCZ", ("pair", 0, False)),
    ("SWAP", ("pair", None, True)), ("CXSWAP", ("pair", 0, False)), ("CZSWAP", ("pair", 1, True)),
    ("S", ("refuse",)), ("SQRT_X", ("refuse",)), ("C_XYZ", ("refuse",)), ("CY", ("refuse",)), ("ISWAP", ("refuse",)),
    ("SQRT_ZZ", ("refuse",)), ("MY", ("refuse",)), ("MYY", ("refuse",)),
])
def test_each_gate_is_read_from_its_tableau(gate: str, rule: tuple) -> None:
    assert _css_frames._css_rule(gate)[:len(rule)] == rule


@pytest.mark.parametrize("gate", ["CZSWAP", "CXSWAP", "SWAP"])
@pytest.mark.parametrize("start", ["", "H 0", "H 1", "H 2", "H 0 1", "H 0 2", "H 1 2"])
def test_a_chain_of_pairs_in_one_instruction_reads_as_its_gates_in_turn(gate: str, start: str) -> None:
    ends = "M 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    chained, apart = (_css_frames._css_frames(stim.Circuit(f"R 0 1 2\n{start}\n{gates}\n{ends}"), 3)
                      for gates in (f"{gate} 0 1 1 2 2 0", f"{gate} 0 1\nTICK\n{gate} 1 2\nTICK\n{gate} 2 0"))
    assert chained.labels.tolist() == apart.labels.tolist()
    assert chained.component.tolist() == apart.component.tolist()


def test_chained_swaps_of_opposite_frames_split_by_the_faults_they_carry() -> None:
    # X faults on qubits 1 and 2 are of one type and flip records 0 and 1; an X fault on qubit 0 is of the other type
    # and flips record 2.
    circuit = stim.Circuit("R 0 1 2\nH 1\nCZSWAP 0 1 1 2\nM 0 1 2\n"
                           "DETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    assert _css_frames._css_frames(circuit, 3).labels.tolist() == [0, 0, 1]


def test_a_product_measurement_needs_one_code_type_over_its_factors() -> None:
    product = stim.Circuit("RX 0 1\nMPP X0*X1\nMPP X0*X1\nDETECTOR rec[-1] rec[-2]")
    assert _classify_detectors(detector_count=1, schema="css_frames_v1", circuit=product).counts in ((1, 0), (0, 1))
    mixed = stim.Circuit("R 0 1\nMPP X0*Z1\nDETECTOR rec[-1]")
    assert _classify_detectors(detector_count=1, schema="css_frames_v1", circuit=mixed).counts in ((1, 0), (0, 1))
    with pytest.raises(ValueError, match="MPP measures a Y factor"):
        _classify_detectors(detector_count=1, schema="css_frames_v1", circuit=stim.Circuit("MPP Y0\nDETECTOR rec[-1]"))


# ---------------------------------------------------------------------------
# custom splits: labels and rules
# ---------------------------------------------------------------------------
def _basis_rule(detector: int, coordinates: tuple[float, ...]) -> int:
    """A function a caller writes: the fourth coordinate, basis times three plus colour."""
    return int(coordinates[3] >= 3)


@pytest.mark.parametrize("name", ["superdense_uniform_d5_p1e-3",
                                  "superdense_turned_d5",
                                  "bb72_cz_d6",
                                  "bb72_uniform_d6_p1e-3_xz"])
def test_a_custom_split_that_agrees_builds_the_automatic_model(name: str) -> None:
    circuit = packaged_circuit(name)
    automatic = SectorModel.from_circuit(circuit)
    by_labels = SectorModel.from_circuit(circuit, partition=automatic.partition.labels.tolist())
    assert np.array_equal(by_labels.partition.labels, automatic.partition.labels)
    assert by_labels.census == {**automatic.census, "partition_schema": "explicit"}
    assert by_labels.partition.schema == "explicit"
    assert by_labels.partition.evidence == {"explicit": "taken as given"}
    shots = circuit.compile_detector_sampler(seed=3).sample(64).astype(np.uint8)
    rows = ldpc.Vibe(automatic).batch_decode(shots, num_threads=1)
    assert np.array_equal(ldpc.Vibe(by_labels).batch_decode(shots, num_threads=1), rows)
    coordinates = circuit.get_detector_coordinates()
    if all(len(c) >= 4 for c in coordinates.values()):
        by_rule = SectorModel.from_circuit(circuit, partition=_basis_rule)
        assert np.array_equal(by_rule.partition.labels, automatic.partition.labels)
        assert by_rule.partition.schema == "rule"
        assert by_rule.partition.evidence["rule"] == f"{__name__}._basis_rule"
        assert np.array_equal(ldpc.Vibe(by_rule).batch_decode(shots, num_threads=1), rows)
    else:  # no coordinates: a function of the detector's id, which receives () for them
        seen = []
        labels = automatic.partition.labels
        by_id = SectorModel.from_circuit(circuit, partition=lambda detector, coordinates: (
            seen.append(coordinates), int(labels[detector]))[1])
        assert np.array_equal(by_id.partition.labels, labels) and by_id.partition.schema == "rule"
        assert seen == [()] * circuit.num_detectors


def test_a_custom_split_is_taken_as_given_and_an_empty_sector_warns() -> None:
    circuit = recoordinate(packaged_circuit("superdense_cz_d5"), _three_flipped)
    labels = SectorModel.from_circuit(packaged_circuit("superdense_cz_d5")).partition.labels.copy()
    labels[[7, 40]] ^= 1  # neither the circuit's split nor the coordinates'
    given = SectorModel.from_circuit(circuit, partition=labels)
    assert np.array_equal(given.partition.labels, labels)
    assert given.partition.evidence == {"explicit": "taken as given"}
    dem = circuit.detector_error_model(decompose_errors=False)
    with pytest.warns(UserWarning, match="^partition: every detector is in sector 0, so the other sector is empty"):
        one = SectorModel.from_dem(dem, partition=lambda detector, coordinates: 0)
    assert one.partition.counts == (dem.num_detectors, 0) and one.partition.schema == "rule"


def test_given_labels_cover_the_detectors_with_0_and_1() -> None:
    assert "css_frames_v1" in _SCHEMAS
    # Taken beside coordinates that split otherwise.
    part = _classify_detectors(detector_count=2, explicit=[1, 0], coordinates={0: (0, 2, 0), 1: (0, 0, 0)})
    assert isinstance(part, _DetectorPartition) and part.evidence == {"explicit": "taken as given"} and part.counts == (1, 1)
    with pytest.raises(ValueError, match="cover exactly"):
        _classify_detectors(detector_count=2, explicit={0: 0})
    for bad in (256, -256, 0.5, np.nan, np.inf, 2**63):
        for build in (lambda: _classify_detectors(detector_count=2, explicit=[bad, 0]),
                      lambda: _DetectorPartition(np.array([bad, 0]), "explicit", {})):
            with pytest.raises(ValueError, match="binary"):
                build()
    with pytest.warns(UserWarning, match=r"^partition: every detector is in sector 1"):
        _classify_detectors(detector_count=1, explicit=[1])


def _frames(labels: list[int]) -> _css_frames._CssFrames:
    return _css_frames._CssFrames(labels=np.array(labels, dtype=np.uint8), component=np.zeros(len(labels), dtype=np.int64),
                                  components=1)


def test_a_regions_reading_that_alone_differs_is_set_aside_where_the_coordinates_agree_with_the_frames() -> None:
    # A CZ+H circuit can close a measurement layer with its data qubits Hadamard-rotated: detecting_regions_v1 then
    # reads the laboratory-frame type of the last layer's detectors.
    frames = [0, 0, 1, 1, 0, 1]
    regions = np.array([0, 0, 1, 1, 1, 0], dtype=np.uint8)
    readings = {"basis_coordinate_v1": np.array(frames, dtype=np.uint8), "detecting_regions_v1": regions}
    evidence: dict[str, str] = {}
    labels = _schemas._decided_by_frames(_frames(frames), dict(readings), evidence)
    assert labels.tolist() == frames
    assert evidence["detecting_regions_v1"] == ("set aside: differs from css_frames_v1 on detectors 4, 5, where "
                                                "basis_coordinate_v1 agrees with it")
    assert evidence["basis_coordinate_v1"] == "agreed"
    # Frames that are one set stand by themselves: the regions are set aside with no coordinate reading either, and the
    # numbers are the convention's.
    evidence = {}
    alone = _schemas._decided_by_frames(_frames(frames), {"detecting_regions_v1": regions}, evidence)
    assert alone.tolist() == frames and evidence["css_frames_v1"] == "decides; numbers by convention: detector 0 is in sector 0"
    assert evidence["detecting_regions_v1"] == ("set aside: differs from css_frames_v1 on detectors 4, 5, where the "
                                                "circuit's frames are one set")
    # Frames in several sets that nothing numbers against each other leave the regions standing.
    several = _css_frames._CssFrames(labels=np.array(frames, dtype=np.uint8), component=np.array([0, 0, 0, 1, 1, 1]),
                                     components=2)
    with pytest.raises(ValueError, match=r"^auto: detecting_regions_v1 disagrees with css_frames_v1, .* on detector"):
        _schemas._decided_by_frames(several, {"detecting_regions_v1": np.array([0, 1, 1, 1, 0, 0], dtype=np.uint8)}, {})
    with pytest.raises(ValueError, match=r"^auto: basis_coordinate_v1 disagrees with css_frames_v1"):
        _schemas._decided_by_frames(_frames(frames), {"basis_coordinate_v1": regions, "detecting_regions_v1": regions}, {})


def ticked_after_measurements(circuit: stim.Circuit) -> tuple[stim.Circuit, set[int], set[int]]:
    return _schemas._ticked_after_measurements(circuit, _schemas._flat_steps(circuit))


@pytest.mark.parametrize("line", ["I 0", "II 0 1", "I_ERROR(0.01) 0", "II_ERROR(0.01) 0 1", "MPAD 0", "X_ERROR(0.01) 0"])
def test_an_instruction_that_moves_no_qubit_leaves_the_measurement_layer_last(line):
    """Identities, noise and constant records after a measurement are no gate: ``detecting_regions_v1`` adds no TICK."""
    name = line.split("(")[0].split()[0]
    if name not in stim.gate_data():
        pytest.skip(f"input: this Stim has no {name}")
    assert ticked_after_measurements(stim.Circuit(f"M 0 1\n{line}\nTICK"))[1:] == (set(), {0})
    assert ticked_after_measurements(stim.Circuit("M 0 1\nH 0\nTICK\nTICK"))[1:] == ({0}, {1})


def test_a_tick_follows_each_measurement_that_a_gate_follows_before_the_next_tick():
    """The first of two measurements in a row gets none, and a circuit that needs none is its flattened form."""
    circuit = stim.Circuit("""
        R 0 1 2
        TICK
        MR[first] 1
        REPEAT 2 {
            H 0
            TICK
            M 1
            MX 2
            DETECTOR(0, 1) rec[-1]
            CX 0 1
        }
        M 0
    """)
    ticked, added, canonical = ticked_after_measurements(circuit)
    assert ticked == stim.Circuit("""
        R 0 1 2
        TICK
        MR[first] 1
        TICK
        H 0
        TICK
        M 1
        MX 2
        TICK
        DETECTOR(0, 1) rec[-1]
        CX 0 1
        H 0
        TICK
        M 1
        MX 2
        TICK
        DETECTOR(0, 1) rec[-1]
        CX 0 1
        M 0
    """)
    assert added == {1, 3, 5} and canonical == {0}
    plain = stim.Circuit("M 0\nTICK\nH 0\nTICK\nREPEAT 2 {\n    M 0\n    TICK\n}")
    assert ticked_after_measurements(plain) == (plain.flattened(), set(), {0, 2, 3})
