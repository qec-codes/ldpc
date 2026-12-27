"""Read each detector's sector from the circuit's gates or the detectors' coordinates.

``'auto'`` runs every schema that applies and requires agreement. ``css_frames`` holds the schema that decides on a
circuit.
"""

from __future__ import annotations

import collections
import functools
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .css_frames import _CssFrames, _css_frames, _labels_css_frames
from .partition import AUTO_SCHEMAS, _DetectorPartition, _Unclassified, _binary_array

#: Detector classification schemas. ``'auto'`` runs every applicable strict
#: schema and requires agreement; on a circuit ``'css_frames_v1'`` reads, it
#: decides.
_SCHEMAS: tuple[str, ...] = (*AUTO_SCHEMAS, "auto")

# Instructions by the names that Stim gives them, whatever alias the circuit's text writes.
# Measurements of single qubits: one record per target, in this basis.
_MEASURE = {"M": "Z", "MR": "Z", "MX": "X", "MRX": "X", "MY": "Y", "MRY": "Y"}
# Two-qubit parity measurements: one record per target pair, in the pair's basis.
_MEASURE_PAIRS = {"MXX": "X", "MYY": "Y", "MZZ": "Z"}
# Resets, annotations, noise and identities.
_NO_GATE = frozenset({
    "R", "RX", "RY", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "TICK",
    "X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
    "E", "ELSE_CORRELATED_ERROR", "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1", "I", "II", "I_ERROR",
    "II_ERROR", "MPAD",
})


def _integer_coordinate(value: float, what: str) -> int:
    if not math.isfinite(value) or abs(value) >= 2**52:
        raise ValueError(f"{what}: coordinate {value!r} is not a finite integer-like value")
    rounded = int(round(value))
    if abs(value - rounded) > 1e-8:
        raise ValueError(f"{what}: coordinate {value!r} is not integral")
    return rounded


def _labels_stim_rotated(coords: Mapping[int, Sequence[float]], detector_count: int) -> np.ndarray:
    labels = np.zeros(detector_count, dtype=np.uint8)
    for det in range(detector_count):
        c = coords.get(det, ())
        if len(c) < 3:
            raise ValueError("stim_rotated_v1 needs (x, y, t) coordinates on every detector")
        x = _integer_coordinate(c[0], "stim_rotated_v1")
        y = _integer_coordinate(c[1], "stim_rotated_v1")
        if x % 2 or y % 2:
            raise ValueError("stim_rotated_v1 needs the stock untransformed even check sites")
        labels[det] = 0 if (x // 2 + y // 2) % 2 == 1 else 1
    return labels


def _labels_basis_coordinate(coords: Mapping[int, Sequence[float]], detector_count: int) -> np.ndarray:
    labels = np.zeros(detector_count, dtype=np.uint8)
    for det in range(detector_count):
        c = coords.get(det, ())
        if len(c) < 4:
            raise ValueError("basis_coordinate_v1 needs a fourth (basis/colour) coordinate")
        bc = _integer_coordinate(c[3], "basis_coordinate_v1")
        if not 0 <= bc <= 5:
            raise ValueError(
                "basis_coordinate_v1 admits basis/colour values 0..5 only; an ignored "
                "detector (-1) is refused by strict complete decoding"
            )
        labels[det] = bc // 3
    return labels


# The instructions of a flattened circuit, each beside its name: Stim makes both anew at every reading.
_Steps = list[tuple[str, Any]]


def _flat_steps(circuit: Any) -> _Steps:
    return [(inst.name, inst) for inst in circuit.flattened()]


def _labels_measurement_basis(steps: _Steps, detector_count: int) -> np.ndarray:
    import stim
    # Every other instruction that writes measurement records is refused by name, so no record index shifts.
    recording = {name for name, gate in stim.gate_data().items() if gate.produces_measurements}
    record_basis: list[str] = []
    labels = np.zeros(detector_count, dtype=np.uint8)
    index = 0
    for name, inst in steps:
        if name in _MEASURE:
            record_basis.extend([_MEASURE[name]] * len(inst.targets_copy()))
        elif name in _MEASURE_PAIRS:
            record_basis.extend([_MEASURE_PAIRS[name]] * (len(inst.targets_copy()) // 2))
        elif name == "MPP":
            raise ValueError("measurement_basis_v1 does not classify MPP products")
        elif name in recording:
            raise ValueError(f"measurement_basis_v1 does not classify {name} records")
        elif name == "DETECTOR":
            bases = set()
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    bases.add(record_basis[len(record_basis) + t.value])
            if bases == {"X"}:
                labels[index] = 0
            elif bases == {"Z"}:
                labels[index] = 1
            else:
                raise ValueError(
                    f"measurement_basis_v1: detector {index} compares records of bases {sorted(bases)}"
                )
            index += 1
    if index != detector_count:
        raise ValueError("measurement_basis_v1: detector count mismatch")
    return labels


def _ticked_after_measurements(circuit: Any, steps: _Steps) -> tuple[Any, set[int], set[int]]:
    """The flattened circuit with a TICK after each measurement instruction that a gate follows before the next TICK,
    the indices of the added TICKs, and those of the circuit's own canonical ticks, its first TICK among them.

    A canonical tick of ``detecting_regions_v1`` closes a measurement layer that no gate follows. A CZ+H circuit can
    read its data qubits (H, then M) in the same tick segment as its last ancilla measurement; a final-layer detector
    then holds no canonical tick, and every other tick of its region has Hadamard-rotated data qubits. An added TICK
    makes the moment after such a measurement a reported tick; the TICKs of the circuit keep their canonical status
    (a TICK changes no detector, observable or error mechanism).
    """
    import stim
    flat = circuit.flattened()
    ticked, copied = stim.Circuit(), 0  # the circuit with its added TICKs, up to instruction `copied`
    added: set[int] = set()
    canonical: set[int] = set()
    ticks = 0
    measured: int | None = None  # the latest measurement, until a TICK or a gate follows it
    for index, (name, _) in enumerate(steps):
        if name in _MEASURE or name == "MPP":
            measured = index
        elif name == "TICK":
            if measured is not None or ticks == len(added):
                canonical.add(ticks)
            measured, ticks = None, ticks + 1
        elif measured is not None and name not in _NO_GATE:
            ticked += flat[copied:measured + 1]
            ticked.append("TICK")
            added.add(ticks)
            copied, measured, ticks = measured + 1, None, ticks + 1
    return (ticked + flat[copied:] if added else flat), added, canonical


def _labels_detecting_regions(circuit: Any, steps: _Steps, detector_count: int) -> np.ndarray:
    import stim
    flat, added, canonical = _ticked_after_measurements(circuit, steps)
    measured = collections.Counter(target.value for name, inst in steps if name in _MEASURE or name == "MPP"
                                   for target in inst.targets_copy() if not target.is_combiner)
    ancilla = {q for q, n in measured.items() if n > 1}

    def types(ticks: Mapping[int, Any]) -> set[str]:
        # The Pauli types a region holds on data qubits (ancillas measured more than once are left out).
        found: set[str] = set()
        for pauli in ticks.values():
            found.update([kind for kind in "XYZ" if kind not in found
                          and not ancilla.issuperset(pauli.pauli_indices(kind))])
        return found

    def regions(ticks: Iterable[int], targets: Sequence[int] | None = None) -> dict[int, set[str]]:
        # The types of each detector's region at these ticks.
        if not (wanted := sorted(ticks)):
            return {}
        chosen = {} if targets is None else {"targets": [stim.DemTarget.relative_detector_id(det) for det in targets]}
        found = flat.detecting_regions(ticks=wanted, **chosen)
        return {int(target.val): types(region) for target, region in found.items() if target.is_relative_detector_id()}

    # The canonical ticks of the circuit decide a detector that has a Pauli type there; a detector with none reads its
    # whole region (the circuit's own ticks), and where that is neither pure X nor pure Z an added tick decides it.
    # Each step reads the regions of the detectors that the one before it leaves open.
    keys_of = {det: kept for det, kept in regions(canonical).items() if kept}
    rest = [det for det in range(detector_count) if det not in keys_of]
    if rest:
        whole = regions(set(range(flat.num_ticks)) - added, rest)
        keys_of.update(whole)
        mixed = [det for det, kept in whole.items() if kept not in ({"X"}, {"Z"})]
        if mixed:
            keys_of.update((det, kept) for det, kept in regions(added, mixed).items() if kept)
    labels = np.zeros(detector_count, dtype=np.uint8)
    seen = np.zeros(detector_count, dtype=bool)
    for det in sorted(keys_of):
        keys = keys_of[det]
        if keys == {"X"}:
            labels[det] = 0
        elif keys == {"Z"}:
            labels[det] = 1
        else:
            raise ValueError(
                f"detecting_regions_v1: detector {det} is not a pure X- or Z-type region "
                f"({sorted(keys)}); give the split with partition="
            )
        seen[det] = True
    if not seen.all():
        raise ValueError("detecting_regions_v1: some detectors have no detecting region")
    return labels


def _split_differs(labels: np.ndarray, reading: _CssFrames) -> np.ndarray:
    """The detectors where ``labels`` splits differently from ``reading``, each frame set compared up to its numbers."""
    differ = np.zeros(labels.size, dtype=bool)
    for k in range(reading.components):
        mine = reading.component == k
        named, exchanged = labels[mine] != reading.labels[mine], labels[mine] == reading.labels[mine]
        differ[mine] = named if named.sum() <= exchanged.sum() else exchanged
    return np.flatnonzero(differ)


def _detectors(ids: np.ndarray, shown: int = 4) -> str:
    """``'detectors 3, 17 and 2 more'``: the first few of a list of detector ids."""
    more = int(ids.size) - shown
    return (f"detector{'s' if ids.size > 1 else ''} {', '.join(str(int(d)) for d in ids[:shown])}"
            + (f" and {more} more" if more > 0 else ""))


def _one_sector(labels: np.ndarray) -> bool:
    return bool(labels.size) and int(labels.min()) == int(labels.max())


#: The readings of the detector coordinates, which name each detector's basis from the circuit's own annotation.
_COORDINATE_SCHEMAS = ("basis_coordinate_v1", "stim_rotated_v1")
_REGIONS = "detecting_regions_v1"


def _set_aside_regions(reading: _CssFrames, readings: dict[str, np.ndarray], evidence: dict[str, str]) -> None:
    """Drop ``detecting_regions_v1`` from ``readings`` where it alone splits differently from ``css_frames_v1``.

    It reads laboratory-frame Pauli types at the ticks that close a measurement layer, which a circuit can reach with
    its data qubits Hadamard-rotated: a CZ+H circuit that leaves them rotated across a measurement (every second
    cycle where the gate layers alternate order), or an X-basis preparation by a reset and a Hadamard. The regions'
    different split is set aside, and ``evidence`` says so, where the frame reading stands by itself: its frames are
    one set, joined by the circuit's gates and detectors (each detector's type then follows from the circuit up to the
    sectors' numbers), or a reading of the detector coordinates splits as it does. Otherwise the regions stand.
    """
    regions = readings.get(_REGIONS)
    if regions is None or not _split_differs(regions, reading).size:
        return
    agreeing = [name for name in _COORDINATE_SCHEMAS
                if name in readings and not _split_differs(readings[name], reading).size]
    if agreeing or reading.components <= 1:
        why = f"{', '.join(agreeing)} agrees with it" if agreeing else "the circuit's frames are one set"
        evidence[_REGIONS] = (f"set aside: differs from css_frames_v1 on {_detectors(_split_differs(regions, reading))}, "
                              f"where {why}")
        del readings[_REGIONS]


def _decided_by_frames(reading: _CssFrames, readings: dict[str, np.ndarray], evidence: dict[str, str]) -> np.ndarray:
    """``'auto'`` with a circuit ``css_frames_v1`` reads: its split decides, every other reading must split alike, and
    the numbers come from the readings that number the sectors, else from the convention."""
    _set_aside_regions(reading, readings, evidence)
    for name, labels in readings.items():
        differ = _split_differs(labels, reading)
        if differ.size:
            raise ValueError(f"auto: {name} disagrees with css_frames_v1, which reads each detector's check type from "
                             f"the circuit's own gates, on {_detectors(differ)}; correct the metadata {name} "
                             f"reads, or give the split with partition=")
    if readings:
        reference_name, reference = next(iter(readings.items()))
        for name, labels in readings.items():
            if not np.array_equal(labels, reference):
                raise ValueError(f"auto: schemas disagree on {int(np.sum(labels != reference))} detectors "
                                 f"({reference_name} vs {name}): they split the detectors alike and number the two "
                                 f"sectors the other way round; give the split with partition=")
            evidence[name] = "agreed (single sector)" if _one_sector(labels) else "agreed"
        evidence["css_frames_v1"] = f"decides; numbers from {', '.join(readings)}: sector 0 holds the X-check detectors"
        return reference
    if reading.components > 1:
        raise ValueError(f"auto: css_frames_v1 splits the detectors into {reading.components} sets of frames that no "
                         f"gate or detector joins, and no schema numbers the sectors of each against the others; "
                         f"supply a basis coordinate (the fourth detector coordinate) or partition=")
    evidence["css_frames_v1"] = ("decides; numbers by convention: detector 0 is in sector 0" if reading.components
                                 else "decides")
    return reading.labels


def _decided_by_metadata(readings: dict[str, np.ndarray], evidence: dict[str, str], measurement_single: bool,
                         colour_only: bool) -> np.ndarray:
    """``'auto'`` without a circuit ``css_frames_v1`` reads: the readings must agree, and one sector stands only where
    a reading other than the measurement basis shows it."""
    if not readings:
        if measurement_single and colour_only:
            raise _Unclassified("auto: a fourth coordinate confined to 0..2 names colours, not an X/Z basis, and no "
                             "schema of the circuit classifies the detectors (measurement_basis_v1 reads one sector "
                             "on every circuit that measures each ancilla in one basis); give the split "
                             "with partition=")
        if measurement_single:
            raise _Unclassified("auto: only measurement_basis_v1 reports a single sector, which it reports for every "
                             "circuit that measures each ancilla in one basis; supply a basis coordinate (the "
                             "fourth detector coordinate) or partition=")
        raise _Unclassified("auto: no schema could classify the detectors; details: "
                         + "; ".join(f"{k}: {v}" for k, v in evidence.items()))
    split = {name: labels for name, labels in readings.items() if not _one_sector(labels)}
    reference_name, reference = next(iter(split.items())) if split else next(iter(readings.items()))
    for name, labels in readings.items():
        if not np.array_equal(labels, reference):
            raise ValueError(f"auto: schemas disagree on {int(np.sum(labels != reference))} detectors "
                             f"({reference_name} vs {name}); give the split with partition=")
        evidence[name] = "agreed" if split else "agreed (single sector)"
    return reference


def _classify_detectors(
    *,
    detector_count: int,
    schema: str = "auto",
    coordinates: Mapping[int, Sequence[float]] | None = None,
    circuit: Any = None,
    explicit: Sequence[int] | Mapping[int, int] | None = None,
) -> _DetectorPartition:
    """Classify every detector into sector 0 or sector 1 (for the built-in schemas, the X-check and the Z-check
    detectors).

    Parameters
    ----------
    detector_count : int
        Detectors of the model; every one must be classified.
    schema : str
        One of :data:`_SCHEMAS`. ``'auto'`` evaluates every schema whose inputs
        are present: where ``css_frames_v1`` reads the circuit it decides the
        split and every other schema must split alike (``detecting_regions_v1`` is
        set aside where it alone differs and the frames are one set or a
        coordinate schema splits as ``css_frames_v1`` does); without a
        circuit, or on one ``css_frames_v1`` refuses, the schemas must agree. A named schema
        classifies alone.
    coordinates : mapping, optional
        ``detector -> coordinates`` as Stim returns them (expanded, keyed by
        detector id); needed by the coordinate schemas.
    circuit : stim.Circuit, optional
        Needed by the circuit schemas.
    explicit : sequence or mapping, optional
        A complete label per detector, taken as given in place of any schema.

    Returns
    -------
    _DetectorPartition
        The labels, the schema and each schema's outcome in ``evidence``.

    Raises
    ------
    ValueError
        When the schema cannot classify all detectors, the inputs it needs are
        missing, a schema disagrees with another schema, or
        under ``'auto'`` the only reading is one sector from
        ``measurement_basis_v1`` (it reads one on every circuit that measures
        each ancilla in one basis) or from a fourth coordinate confined to
        0..2 (colour labels).

    Warns
    -----
    UserWarning
        When the ``explicit`` labels leave a sector empty.
    """

    if schema not in _SCHEMAS:
        raise ValueError(f"unsupported schema {schema!r}; one of {_SCHEMAS}")
    if detector_count < 0:
        raise ValueError("detector_count must be non-negative")
    if explicit is not None:
        if isinstance(explicit, Mapping):
            if set(explicit) != set(range(detector_count)):
                raise ValueError("explicit map must cover exactly the detector ids")
            labels = _binary_array([explicit[d] for d in range(detector_count)], "explicit labels", 1)
        else:
            labels = _binary_array(explicit, "explicit labels", 1)
            if labels.shape[0] != detector_count:
                raise ValueError("explicit labels must have one entry per detector")
        if _one_sector(labels):
            from .._decoders.quantization import _warn
            _warn(f"partition: every detector is in sector {int(labels[0])}, so the other sector is empty")
        return _DetectorPartition(labels=labels, schema="explicit", evidence={"explicit": "taken as given"})

    if circuit is not None and circuit.num_detectors > detector_count:
        raise ValueError(f"circuit= has {circuit.num_detectors} detectors and the error model {detector_count}")
    steps = functools.cache(lambda: _flat_steps(circuit))

    def run(name: str) -> np.ndarray:
        if name == "stim_rotated_v1":
            if coordinates is None:
                raise ValueError("stim_rotated_v1 needs coordinates=")
            return _labels_stim_rotated(coordinates, detector_count)
        if name == "basis_coordinate_v1":
            if coordinates is None:
                raise ValueError("basis_coordinate_v1 needs coordinates=")
            return _labels_basis_coordinate(coordinates, detector_count)
        if name == "measurement_basis_v1":
            if circuit is None:
                raise ValueError("measurement_basis_v1 needs circuit=")
            return _labels_measurement_basis(steps(), detector_count)
        if name == "detecting_regions_v1":
            if circuit is None:
                raise ValueError("detecting_regions_v1 needs circuit=")
            return _labels_detecting_regions(circuit, steps(), detector_count)
        if name == "css_frames_v1":
            if circuit is None:
                raise ValueError("css_frames_v1 needs circuit=")
            return _labels_css_frames(circuit, detector_count)
        raise ValueError(name)

    if schema != "auto":
        return _DetectorPartition(labels=run(schema), schema=schema, evidence={schema: "agreed"})

    # A fourth coordinate confined to 0..2 can name the colour alone, and then
    # establishes no X/Z basis: 'auto' never reads it as one. Without a circuit
    # nothing else can classify such a model.
    colour_only = bool(coordinates) and detector_count > 0 and all(
        len(coordinates.get(d, ())) >= 4 and coordinates[d][3] in (0, 1, 2)
        for d in range(detector_count)
    )
    if colour_only and circuit is None:
        raise _Unclassified("auto: colour-only coordinates do not establish an X/Z basis; give the split with "
                            "partition=")

    evidence: dict[str, str] = {}
    reading: _CssFrames | None = None
    if circuit is None:
        evidence["css_frames_v1"] = "skipped: css_frames_v1 needs circuit="
    else:
        try:
            reading = _css_frames(circuit, detector_count)
        except ValueError as exc:
            evidence["css_frames_v1"] = f"skipped: {exc}"
    readings: dict[str, np.ndarray] = {}
    for name in AUTO_SCHEMAS[1:]:
        if name == "basis_coordinate_v1" and colour_only:
            evidence[name] = "skipped: a fourth coordinate confined to 0..2 names colours, not an X/Z basis"
            continue
        try:
            readings[name] = run(name)
        except ValueError as exc:
            evidence[name] = f"skipped: {exc}"
    # The measurement basis reads one sector on every circuit that measures each ancilla in one basis (a CZ+H
    # compilation reads every ancilla with M), so its single sector is evidence of nothing.
    measurement_single = readings.pop("measurement_basis_v1") if (
        "measurement_basis_v1" in readings and _one_sector(readings["measurement_basis_v1"])) else None
    if measurement_single is not None:
        evidence["measurement_basis_v1"] = "single sector"
    labels = (_decided_by_frames(reading, readings, evidence) if reading is not None else
              _decided_by_metadata(readings, evidence, measurement_single is not None, colour_only))
    if measurement_single is not None and np.array_equal(measurement_single, labels):
        evidence["measurement_basis_v1"] = "agreed (single sector)"
    return _DetectorPartition(labels=labels.astype(np.uint8), schema="auto", evidence=evidence)
