"""Custom detector annotations on every route that splits a problem's detectors into two sectors.

``partition=`` takes the labels (a sequence or a mapping from every detector id) or a function of each detector's id and
its coordinates, called once a detector at construction; ``Vibe``'s sector route takes
it and refuses a problem ``'auto'`` classifies nothing of in one sentence that names the schemas it read.
The packaged circuits' automatic split is held by ``tests/sector/test_sector_classification.py``.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import ldpc

stim = pytest.importorskip("stim")

from ldpc.dem import compile_dem  # noqa: E402
from ldpc._sector.partition import AUTO_SCHEMAS  # noqa: E402
from ldpc._sector.schemas import _classify_detectors  # noqa: E402
from ldpc.sector import SectorModel  # noqa: E402

from _circuits import unclassified_circuit  # noqa: E402


def _surface() -> stim.Circuit:
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                  after_clifford_depolarization=3e-3, before_measure_flip_probability=3e-3)


def _bare(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The circuit's undecomposed model with every detector's coordinates removed: nothing classifies it alone."""
    bare = stim.DetectorErrorModel()
    for instruction in circuit.detector_error_model(decompose_errors=False).flattened():
        bare.append(stim.DemInstruction("detector", [], instruction.targets_copy())
                    if instruction.type == "detector" else instruction)
    return bare


def _colour_only(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The circuit's undecomposed model with a fourth coordinate of 0 on every detector: a colour, not a basis."""
    model = stim.DetectorErrorModel()
    coordinates = circuit.detector_error_model(decompose_errors=False).get_detector_coordinates()
    for instruction in circuit.detector_error_model(decompose_errors=False).flattened():
        if instruction.type == "detector":
            target = instruction.targets_copy()[0]
            instruction = stim.DemInstruction("detector", [*coordinates[target.val][:3], 0], [target])
        model.append(instruction)
    return model


@pytest.fixture
def no_mechanism_split(monkeypatch) -> None:
    """The mechanisms' split serves nowhere: a problem no schema classifies meets the refusals below, as one whose
    mechanisms leave no split does (``tests/problems/test_split_detectors.py`` holds the split where it serves)."""
    from ldpc._sector import split as sector

    monkeypatch.setattr(sector, "_mechanism_split", lambda records, detectors, observables: {
        "labels": np.zeros(detectors, dtype=np.uint8), "method": "one_sector", "reason": "held off"})


def _shots(circuit: stim.Circuit, count: int = 64) -> np.ndarray:
    return circuit.compile_detector_sampler(seed=5).sample(count).astype(np.uint8)


def _sector_of(detector: int, coordinates: tuple[float, ...]) -> int:
    """A module-level function a caller writes: the stock rotated layout's check type from its coordinates."""
    return (int(coordinates[0]) // 2 + int(coordinates[1]) // 2 + 1) % 2


_SENTENCE = (r"found no compatible detector annotations \(tried: " + re.escape(", ".join(AUTO_SCHEMAS)) +
             r"\); supply partition= \(labels, or a function of the detector id and its coordinates returning 0 or "
             r"1\)")
#: The same sentence where a route searched the problem for an automatic split (``find_partition``) and found none.
_SEARCHED = _SENTENCE.replace(r"\); supply", r"\), nor any automatic split \(ldpc\.sector\.find_partition\) with one "
                                            r"logical sector; supply") + " or "


def test_labels_a_mapping_and_a_function_build_the_model_the_labels_build() -> None:
    circuit = _surface()
    labels = SectorModel.from_circuit(circuit).partition.labels
    given = SectorModel.from_circuit(circuit, partition=labels.tolist())
    for partition in (dict(enumerate(labels.tolist())), _sector_of):
        model = SectorModel.from_circuit(circuit, partition=partition)
        assert np.array_equal(model.partition.labels, given.partition.labels)
        assert {**model.census, "partition_schema": None} == {**given.census, "partition_schema": None}
    shots = _shots(circuit)
    rows = ldpc.Vibe(given).batch_decode(shots, num_threads=1)
    assert np.array_equal(ldpc.Vibe(circuit, partition=_sector_of).batch_decode(shots, num_threads=1), rows)
    single = ldpc.Vibe(given, ensemble_size=1, max_iterations=4).batch_decode(shots, num_threads=1)
    assert np.array_equal(ldpc.Vibe(circuit, ensemble_size=1, max_iterations=4,
                                             partition=_sector_of).batch_decode(shots, num_threads=1), single)


def test_a_function_takes_an_id_and_coordinates_and_returns_0_or_1() -> None:
    for wrong in (2, -1, None, "1", 0.5):
        with pytest.raises(ValueError, match=rf"^partition: the function returned {re.escape(repr(wrong))} for detector 0; it must "
                                             "return 0 or 1$"):
            SectorModel.from_circuit(_surface(), partition=lambda detector, coordinates: wrong)
    for label in (True, 1.0):
        assert SectorModel.from_circuit(_surface(), partition=lambda detector, coordinates: label).partition.counts[0] == 0
    with pytest.raises(TypeError, match=r"^partition: a function of a detector's id and its coordinates, "
                                        r"partition\(detector, coordinates\) -> 0 or 1, cannot be called with those"):
        SectorModel.from_circuit(_surface(), partition=lambda coordinates: 0)


def test_an_id_function_splits_an_unannotated_model_as_its_labels_do_once_a_detector() -> None:
    circuit = _surface()
    dem = _bare(circuit)
    labels = SectorModel.from_circuit(circuit).partition.labels
    calls: list[tuple[int, tuple[float, ...]]] = []

    def by_id(detector: int, coordinates: tuple[float, ...]) -> int:
        calls.append((detector, coordinates))
        return int(labels[detector])

    decoder = ldpc.Vibe(dem, method="sector_passing", partition=by_id)
    assert calls == [(detector, ()) for detector in range(dem.num_detectors)]  # at construction, () for no coordinates
    given = ldpc.Vibe(SectorModel.from_dem(dem, partition=labels), method="sector_passing")
    assert np.array_equal(decoder.model.partition.labels, given.model.partition.labels)
    shots = _shots(circuit)
    assert np.array_equal(decoder.batch_decode(shots, num_threads=1), given.batch_decode(shots, num_threads=1))
    decoder.decode(shots[0])
    assert len(calls) == dem.num_detectors  # never per shot


@pytest.mark.usefixtures("no_mechanism_split")
def test_a_problem_no_schema_classifies_is_refused_in_one_sentence() -> None:
    colour = unclassified_circuit("greedy")
    # The route searches a circuit or a detector error model for an automatic split first.
    for problem in (colour, _bare(_surface())):
        with pytest.raises(ValueError, match="^Vibe: method='sector_passing' " + _SEARCHED + "use method='full'$"):
            ldpc.Vibe(problem, method="sector_passing")
    # Vibe with no route word, decodes such a problem as its whole matrix.
    assert not hasattr(ldpc.Vibe(colour), "model")


@pytest.mark.usefixtures("no_mechanism_split")
def test_coordinates_that_name_colours_are_the_one_sentence_where_a_route_asks_and_a_split_builds() -> None:
    circuit = _surface()
    dem = _colour_only(circuit)
    with pytest.raises(ValueError, match="^Vibe: method='sector_passing' " + _SEARCHED + "use method='full'$"):
        ldpc.Vibe(dem, method="sector_passing")
    # Vibe with no route word reads its problem's own route, and refuses colours as no basis.
    with pytest.raises(ValueError, match=r"^Vibe: this detector error model cannot be split into its sectors without "
                                         r"the circuit or a partition"):
        ldpc.Vibe(dem)
    labels = SectorModel.from_circuit(circuit).partition.labels
    decoder = ldpc.Vibe(dem, partition=lambda detector, coordinates: int(labels[detector]))
    assert np.array_equal(decoder.model.partition.labels, labels)


def test_explain_reads_the_split_back() -> None:
    circuit = _surface()
    automatic = ldpc.Vibe(circuit).explain()["partition"]
    assert automatic["schema"] == "auto" and automatic["evidence"]["css_frames_v1"].startswith("decides")
    ruled = ldpc.Vibe(circuit, partition=_sector_of).explain()["partition"]
    assert ruled["schema"] == "rule" and ruled["evidence"]["rule"] == f"{__name__}._sector_of"
    assert ruled["evidence"]["explicit"] == "taken as given"
    labels = SectorModel.from_circuit(circuit).partition.labels.tolist()
    single = ldpc.Vibe(circuit, ensemble_size=1, max_iterations=4, partition=labels).explain()["partition"]
    assert single["schema"] == "explicit" and single["evidence"]["explicit"] == "taken as given"


@pytest.mark.parametrize("name", ["R", "H", "C_XYZ", "CX", "CZ", "SWAP", "M", "MXX", "MPP"])
def test_an_instruction_without_targets_changes_no_split(name: str) -> None:
    idle = stim.Circuit()
    idle.append(name, [])
    small = stim.Circuit("R 0 1") + idle + stim.Circuit("TICK\nCX 0 1\nM 1\nDETECTOR rec[-1]")
    assert _classify_detectors(detector_count=1, schema="css_frames_v1", circuit=small).labels.tolist() == [0]
    circuit = _surface()
    padded = circuit[:4] + idle + circuit[4:]
    part = SectorModel.from_circuit(padded).partition
    assert part.evidence["css_frames_v1"].startswith("decides")
    np.testing.assert_array_equal(part.labels, SectorModel.from_circuit(circuit).partition.labels)
    shots = circuit.compile_detector_sampler(seed=7).sample(16)
    np.testing.assert_array_equal(ldpc.Vibe(padded).batch_decode(shots), ldpc.Vibe(circuit).batch_decode(shots))


def test_a_detector_without_records_keeps_its_number() -> None:
    circuit = stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]\nDETECTOR")
    with pytest.raises(ValueError, match="^css_frames_v1: detector 1 compares no measurement record that has a basis$"):
        _classify_detectors(detector_count=2, schema="css_frames_v1", circuit=circuit)


def test_a_split_is_refused_by_name_where_nothing_is_split() -> None:
    circuit = _surface()
    labels = SectorModel.from_circuit(circuit).partition.labels.tolist()
    model = SectorModel.from_circuit(circuit)
    matrix = compile_dem(circuit.detector_error_model(decompose_errors=False))
    splits = ("partition= splits the detectors of a circuit or a detector error model into the two sectors of a "
              "sector route")
    for build, why in (
        (lambda: ldpc.Vibe(matrix.check_matrix, channel_probs=matrix.channel_probs, max_iterations=4,
                            partition=labels), "a matrix has no detectors to split"),
        (lambda: ldpc.Vibe(model, partition=labels), "a SectorModel carries its own split"),
        (lambda: ldpc.Vibe(circuit, method="full", max_iterations=4, partition=labels),
         "method='full' decodes the whole matrix"),
    ):
        with pytest.raises(ValueError, match=f"^\\w+: {splits}, and {why}: omit it$"):
            build()
    flipped = list(labels)
    flipped[0] ^= 1
    assert ldpc.Vibe(circuit, partition=flipped).explain()["partition"]["schema"] == "explicit"


def test_a_record_names_the_split_and_the_loader_refuses_it() -> None:
    import hashlib

    circuit = _surface()
    labels = SectorModel.from_circuit(circuit).partition.labels.tolist()
    for partition, named in ((_sector_of, f"rule:{__name__}._sector_of"),
                             (labels, "sha256:" + hashlib.sha256(bytes(labels)).hexdigest())):
        record = ldpc.Vibe(circuit, partition=partition).configuration()
        assert record["partition"] == named
        with pytest.raises(ValueError, match=r"^Vibe\.from_configuration: the record names its partition= by a"):
            ldpc.Vibe.from_configuration(circuit, record)


def test_a_sinter_adapter_takes_a_module_level_function_and_refuses_a_lambda() -> None:
    pytest.importorskip("sinter")
    from ldpc import sinter_decoder
    circuit = _surface()
    dem = circuit.detector_error_model(decompose_errors=False)
    labels = SectorModel.from_circuit(circuit).partition.labels.tolist()
    packed = dem.compile_sampler(seed=3).sample(100, bit_packed=True)[0]
    keywords = dict(max_iterations=4, method="sector_passing", ensemble_size=1)
    ruled = sinter_decoder.SinterDecoder(ldpc.Vibe, partition=_sector_of, **keywords)
    given = sinter_decoder.SinterDecoder(ldpc.Vibe, partition=labels, **keywords)
    mapped = sinter_decoder.SinterDecoder(ldpc.Vibe, partition=dict(enumerate(labels)), **keywords)
    assert mapped.configuration()["partition"] == given.configuration()["partition"]
    rows = given.compile_decoder_for_dem(dem=dem).decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    for other in (ruled, mapped):
        decoder = other.compile_decoder_for_dem(dem=dem)
        assert np.array_equal(decoder.decode_shots_bit_packed(bit_packed_detection_event_data=packed), rows)
    with pytest.raises(ValueError, match="a partition rule must pickle for the sinter workers: pass a module-level "
                                         "function"):
        sinter_decoder.SinterDecoder(ldpc.Vibe, partition=lambda detector, coordinates: 0, **keywords)
    with pytest.raises(TypeError, match=r"^SinterDecoder\(Vibe\): partition: a function of a detector's id "
                                        r"and its coordinates"):
        sinter_decoder.SinterDecoder(ldpc.Vibe, partition=_one_argument, **keywords)


def _one_argument(coordinates: tuple[float, ...]) -> int:
    """A module-level function of the coordinates alone: it pickles, and cannot take a detector's id."""
    return 0


@pytest.mark.parametrize("adapter, sentence", [
    (lambda s: s.SinterDecoder(ldpc.Vibe, method="sector_passing"),
     r"SinterDecoder\(Vibe\): method='sector_passing' {}use method='full'"),
], ids=["vibe"])
@pytest.mark.usefixtures("no_mechanism_split")
def test_a_sinter_worker_refuses_an_unannotated_model_in_the_one_sentence(adapter, sentence) -> None:
    pytest.importorskip("sinter")
    from ldpc import sinter_decoder
    with pytest.raises(ValueError, match="^" + sentence.format(_SEARCHED) + "$"):
        adapter(sinter_decoder).compile_decoder_for_dem(dem=_bare(_surface()))
