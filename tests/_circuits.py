"""The circuits, samples and matrices that the tests share.

``circuit(name)`` reads a circuit file, ``stim_circuits/FAMILY/NAME.stim``, has Stim generate a surface-code memory, or
makes one of ``MADE_CIRCUITS`` from one of these. ``sample(name)`` draws 1,024 shots of a circuit.
``raw_matrices`` compiles a detector error model without merging or dropping a column, so sampled
error bits line up with the columns.
"""

from __future__ import annotations

import functools
import itertools
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent


def circuit_path(name: str) -> Path:
    """The file of a packaged circuit, by its name without the ending."""
    return next((ROOT / "stim_circuits").glob(f"*/{name}.stim"))


def circuit_names() -> list[str]:
    """The circuits by name: the files and the surface-code memories of distance 3 to 11."""
    files = {path.stem for path in (ROOT / "stim_circuits").glob("*/*.stim")}
    return sorted(files | {f"surface_uniform_d{distance}_x_p1e-3" for distance in range(3, 13, 2)})


def circuit(name: str, rounds: int | None = None, p: str | None = None) -> Any:
    """A circuit as a ``stim.Circuit``; the test is skipped without Stim. ``rounds`` changes the count of its one REPEAT
    block, for a circuit that runs as many rounds as its distance. The noise has the strength in the name, or ``p``: a file
    holds the circuit at 1e-3, and at another strength each number of its noise is another."""
    import pytest

    stim = pytest.importorskip("stim")
    if name in MADE_CIRCUITS:
        source, make = MADE_CIRCUITS[name]
        return make(circuit(source, rounds, p))
    surface = re.fullmatch(r"surface_uniform_d(\d+)_([xz])_p(.*)", name)
    if surface:
        return surface_circuit(int(surface[1]), rounds, surface[2], float(p or surface[3]))
    named = re.search(r"_p(\de-\d)", name)[1]
    text = circuit_path(name.replace(named, "1e-3")).read_text()
    p = p or f"{float(named):g}"
    if rounds is not None:
        more = rounds - int(re.search(r"_d(\d+)", name)[1])
        text, blocks = re.subn(r"^REPEAT (\d+) \{$", lambda m: f"REPEAT {int(m[1]) + more} {{", text, flags=re.M)
        assert blocks == 1, f"{name} has {blocks} REPEAT blocks"
    return stim.Circuit(text.replace("(0.001)", f"({p})"))


@functools.lru_cache(maxsize=1)
def circuit_model(name: str) -> Any:
    """The sector model of a packaged circuit, read once for the cases of one test."""
    from ldpc.sector import SectorModel

    return SectorModel.from_circuit(circuit(name))


def cz_form(source: Any) -> Any:
    """The circuit with every two-qubit gate a CZ and every preparation and measurement in the Z basis: a CX is
    ``H CZ H`` on its target. No fault changes, so the detector error model is the circuit's own, while no record names
    the basis of a check."""
    import stim

    sides = {"CX": (1,), "XCX": (0, 1), "XCZ": (0,)}   # the qubits of a pair on which the gate acts by X

    def rewritten(match: re.Match) -> str:
        space, gate, noise, targets = match[1], match[2], match[3] or "", match[4]
        if gate in sides:
            turned = " ".join(q for side in sides[gate] for q in targets.split()[side::2])
            return f"{space}H {turned}\n{space}CZ {targets}\n{space}H {turned}"
        before = "" if gate == "RX" else f"{space}H {targets}\n"
        return f"{before}{space}{gate[:-1]}{noise} {targets}\n{space}H {targets}"
    return stim.Circuit(re.sub(r"^( *)(CX|XCX|XCZ|RX|MRX|MX)(\([^)]*\))? (.*)$", rewritten, str(source), flags=re.M))


def turned_form(source: Any) -> Any:
    """The circuit, unrolled, with every other data qubit in the Hadamard frame: its X and Z are exchanged, and with them
    its preparation, measurement, gates and noise. No fault changes, so the detector error model is the circuit's own,
    while each check that reads the data has X and Z factors both."""
    import stim

    measured = [t.value for step in source.flattened() if re.fullmatch("MR?X?", step.name) for t in step.targets_copy()]
    turned = {q for q in sorted(q for q in set(measured) if measured.count(q) == 1)[::2]}
    single = {"R": "RX", "RX": "R", "M": "MX", "MX": "M", "X_ERROR": "Z_ERROR", "Z_ERROR": "X_ERROR"}
    pair = {(False, False): "CX", (False, True): "CZ", (True, False): "XCX", (True, True): "XCZ"}
    lines: list[str] = []
    for step in source.flattened():
        targets, noise = step.targets_copy(), f"({step.gate_args_copy()[0]})" if step.gate_args_copy() else ""
        if step.name == "CX":
            lines += [f"{pair[a.value in turned, b.value in turned]} {a.value} {b.value}"
                      for a, b in zip(targets[::2], targets[1::2])]
        elif step.name in single:
            lines += [f"{single[step.name] if t.value in turned else step.name}{noise} {t.value}" for t in targets]
        else:
            assert step.name != "H" or not turned & {t.value for t in targets}
            lines.append(str(step))
    return stim.Circuit("\n".join(lines))


def twin_faults(source: Any, basis: str, place: str) -> Any:
    """The memory in ``basis`` and one more check, at the coordinates ``place`` of a check of that basis, which two
    faults of the noise's strength flip, each on a qubit of its own. One of them flips the observable too, so no split
    of the detectors leaves the observable to one sector."""
    import stim

    a, b, p = source.num_qubits, source.num_qubits + 1, re.search(r"\((0\.\d+)\)", str(source))[1]
    return source + stim.Circuit(f"R{basis} {a} {b}\nTICK\n{'XZ'[basis == 'X']}_ERROR({p}) {a} {b}\nM{basis} {a} {b}\n"
                                 f"DETECTOR({place}) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")


#: The circuits made from a packaged one: its name and what is done to it.
MADE_CIRCUITS = {
    "surface_cz_d3": ("surface_uniform_d3_x_p1e-3", cz_form),
    "surface_cz_d5": ("surface_uniform_d5_x_p1e-3", cz_form),
    "superdense_cz_d5": ("superdense_uniform_d5_p1e-3", cz_form),
    "superdense_turned_d5": ("superdense_uniform_d5_p1e-3", lambda source: cz_form(turned_form(source))),
    "bb72_cz_d6": ("bb72_uniform_d6_p1e-3_xz", cz_form),
    "surface_twins_d3": ("surface_uniform_d3_x_p1e-3", lambda source: twin_faults(source, "X", "2, 0, 0")),
    "surface_twins_d3_z": ("surface_uniform_d3_z_p1e-3", lambda source: twin_faults(source, "Z", "2, 2, 0")),
}


@functools.lru_cache(maxsize=None)
def _sample(name: str) -> dict[str, np.ndarray]:
    raw = raw_matrices(circuit(name).detector_error_model())
    return dict(pcm=raw.check_matrix, channel_probs=raw.channel_probs, logical_observables=raw.logical_observables,
                syndromes=numpy_shots(raw, 1024)[0])


def sample(name: str) -> SimpleNamespace:
    """A circuit's ``pcm``, ``channel_probs`` and ``logical_observables`` with the ``syndromes`` of 1,024 shots."""
    return SimpleNamespace(**{key: value.copy() for key, value in _sample(name).items()})


def numpy_shots(raw: Any, shots: int) -> tuple[np.ndarray, np.ndarray]:
    """The syndromes and the observables' flips of ``shots`` shots on ``raw_matrices``. NumPy draws the errors, so the
    shots are the same on every machine, which a recorded digest and a counted failure need; Stim's are not."""
    errors = (np.random.default_rng(1).random((shots, raw.channel_probs.size)) < raw.channel_probs).astype(np.float32)
    return tuple((errors @ rows.T.astype(np.float32) % 2).astype(np.uint8)
                 for rows in (raw.check_matrix, raw.logical_observables))


def raw_matrices(dem: Any, dense: bool = True) -> SimpleNamespace:
    """A detector error model's ``check_matrix``, ``logical_observables`` and ``channel_probs``: one column an error
    instruction, in the model's order, none merged and none dropped. ``dense=False`` keeps the matrices ``ldpc.PCM``."""
    from ldpc.dem import DemPolicy, compile_dem

    compiled = compile_dem(dem, policy=DemPolicy(merge_duplicates=False, canonicalise=False, prune=False))
    check, logical = compiled.dense() if dense else (compiled.check_matrix, compiled.logical_observables)
    return SimpleNamespace(check_matrix=check, logical_observables=logical, channel_probs=compiled.channel_probs)


def long_superdense(rounds: int) -> tuple[Any, np.ndarray]:
    """The distance-5 superdense colour code over ``rounds`` rounds, and each detector's round."""
    from ldpc.window import detector_rounds_from_coordinates

    long = circuit("superdense_uniform_d5_p1e-3", rounds=rounds)
    return long, np.asarray(detector_rounds_from_coordinates(long, time_coordinate=2), dtype=np.int32)


def surface_circuit(distance: int = 3, rounds: int | None = None, basis: str = "z", p: float = 5e-3) -> Any:
    """Stim's rotated surface-code memory with uniform noise of strength ``p``."""
    import pytest

    return pytest.importorskip("stim").Circuit.generated(
        f"surface_code:rotated_memory_{basis}", distance=distance, rounds=distance if rounds is None else rounds,
        after_clifford_depolarization=p, before_round_data_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p)


def recoordinate(source: Any, rule: Any) -> Any:
    """The circuit with each DETECTOR's coordinates replaced by ``rule(values, index)``: lists of strings, the index in
    text order."""
    import stim

    count = itertools.count()

    def replaced(match: re.Match) -> str:
        values = rule([value.strip() for value in match[1].split(",")], next(count))
        return "DETECTOR" + (f"({', '.join(values)})" if values else "")
    return stim.Circuit(re.sub(r"DETECTOR\(([^)]*)\)", replaced, str(source)))


def keep_colour(values: list[str], index: int) -> list[str]:
    """A rule of ``recoordinate``: the fourth coordinate, basis times three plus colour, reduced to the colour."""
    return values[:3] + [str(int(float(values[3])) % 3)]


def colour_only(source: Any) -> Any:
    """The circuit whose detectors name their colour and not their basis."""
    return recoordinate(source, keep_colour)


def with_colour_coordinate(source: Any) -> Any:
    """The circuit with a fourth detector coordinate that names a colour and no basis."""
    return recoordinate(source.flattened(), lambda values, index: values[:3] + [str(int(float(values[0])) % 3)])


def circuit_syndromes(circuit: Any, shots: int, seed: int) -> np.ndarray:
    """The detector rows of ``shots`` samples of a circuit, one ``uint8`` a detector."""
    return np.ascontiguousarray(circuit.compile_detector_sampler(seed=seed).sample(shots), dtype=np.uint8)


def noisy_surface_problem(p: float = 0.03, shots: int = 256, seed: int = 1153) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check matrix, priors and syndromes of the distance-5 X memory at a noise where LSD's clusters merge."""
    circuit = surface_circuit(5, basis="x", p=p)
    raw = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    return raw.check_matrix, raw.channel_probs, circuit_syndromes(circuit, shots, seed)


def bb144_problem(rounds: int, shots: int, seed: int) -> tuple[Any, np.ndarray, np.ndarray]:
    """``ldpc.PCM``, priors and syndromes of the BB144 circuit with both check types at p = 0.003: 144 checks a round."""
    bb144 = circuit("bb144_uniform_d12_p1e-3_xz", rounds=rounds, p="0.003")
    raw = raw_matrices(bb144.detector_error_model(decompose_errors=False), dense=False)
    assert raw.check_matrix.check_count == 144 * rounds
    return raw.check_matrix, raw.channel_probs, circuit_syndromes(bb144, shots, seed)


def surface_sample(distance: int = 3, shots: int = 256, seed: int = 5, p: float = 0.03) -> tuple[Any, np.ndarray, np.ndarray]:
    """``(matrices, detectors, observables)`` of a surface-code memory."""
    dem = surface_circuit(distance, p=p).detector_error_model()
    detectors, observables, _ = dem.compile_sampler(seed=seed).sample(shots)
    return raw_matrices(dem), detectors.astype(np.uint8), observables.astype(np.uint8)


def sampled_problem(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The matrix, the priors and the syndromes of ``sample(name)``."""
    data = sample(name)
    return data.pcm, data.channel_probs, data.syndromes


def surface_d5_sample() -> tuple[np.ndarray, ...]:
    """4,096 shots of the distance-5 surface memory at p = 5e-3, where plain BP fails about one shot in twenty: the
    matrix, priors, syndromes, observables matrix, observed logicals and the indices of the shots with a nonzero
    syndrome."""
    raw = raw_matrices(circuit("surface_uniform_d5_x_p1e-3", p="0.005").detector_error_model())
    syndromes, observed = numpy_shots(raw, 4096)
    return (raw.check_matrix, raw.channel_probs, syndromes, raw.logical_observables, observed,
            np.flatnonzero(syndromes.any(axis=1)))


def node_lane_sample(distance: int = 7, ensemble_size: int = 4) -> tuple[Any, ...]:
    """``(pcm, float32 priors, syndromes, members)`` of a surface-code sample whose layered members the batch-one node
    lane adopts: a real graph, since the adoption keys on the mean commuting wave and the padding."""
    from ldpc import _core

    pcm, probs, syndromes = sampled_problem(f"surface_uniform_d{distance}_x_p1e-3")
    members, _layers = _core.generate_layered_members(pcm, ensemble_size=ensemble_size, seed=24301)
    return pcm, probs.astype(np.float32), syndromes, members


def coordinate_window_problem() -> tuple[Any, Any]:
    """The sector model of a d5 surface memory and its detectors' rounds."""
    from ldpc.sector import SectorModel
    from ldpc.window import detector_rounds_from_coordinates

    memory = surface_circuit(5, basis="x", p=2e-3)
    return SectorModel.from_circuit(memory), detector_rounds_from_coordinates(memory, time_coordinate=2)


def bb144_dem_pcm() -> tuple[Any, np.ndarray, tuple[int, int]]:
    """``(pcm, float32 priors, shape)`` of the BB144 circuit with both check types, the largest matrix the tests build."""
    from _helpers import csr_pcm

    matrices = raw_matrices(circuit("bb144_uniform_d12_p1e-3_xz").detector_error_model(decompose_errors=False))
    return csr_pcm(matrices.check_matrix), matrices.channel_probs.astype(np.float32), matrices.check_matrix.shape


def both_sides_dem(p: float = 1e-3, *, joined: bool = False, distance: int = 3, pure_y: bool = False) -> Any:
    """An X and a Z surface-code memory side by side: each sector carries one observable, with no twin parents.

    ``joined`` gives the two logicals one observable, their parity, which needs both sectors. ``pure_y`` makes every fault a Y.
    """
    import pytest

    stim = pytest.importorskip("stim")

    def memory(basis: str) -> Any:
        noise = {"before_round_data_depolarization" if pure_y else "after_clifford_depolarization": p}
        circuit = stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=distance, rounds=3,
                                         before_measure_flip_probability=p, **noise)
        if pure_y:
            circuit = stim.Circuit(re.sub("DEPOLARIZE1|[XZ]_ERROR", "Y_ERROR", str(circuit)))
        return circuit.detector_error_model(decompose_errors=False)

    x, z = memory("x"), memory("z")
    other = z if joined else stim.DetectorErrorModel(str(z).replace(" L0", " L1"))
    return x + stim.DetectorErrorModel(f"shift_detectors(0, 0, 10) {x.num_detectors}") + other


def temporal_dem() -> Any:
    """A three-detector model, a detector a round, with a fault above probability 1/2 and a deterministic one: affine
    offsets on both the detectors and the observables."""
    import stim

    return stim.DetectorErrorModel("""
        error(0.8) D0 L0
        error(0.1) D0 D1 L1
        error(0.15) D1 D2
        error(0.2) D2 L0
        error(1) D1 L1
        detector(0, 0, 0) D0
        detector(0, 0, 1) D1
        detector(0, 0, 2) D2
    """)


def five_detector_dem() -> Any:
    """Seven faults on five detectors, for the partition [0, 0, 0, 1, 1]: four of them cross it."""
    import stim

    return stim.DetectorErrorModel("""
        error(.11) D0 D1 D3 L0
        error(.08) D1 D2 D4
        error(.17) D0 D3 D4 L0
        error(.05) D2 D4
        error(.23) D0 D2
        error(.07) D1 D3
        error(.19) D2 D3
    """)


def cross_round_dem(crossing: float) -> Any:
    """Three rounds of four blocks of four detectors, the sectors [0, 0, 1, 1] in each block; eight faults of
    probability ``crossing`` reach from a round into the next."""
    import stim

    dem = stim.DetectorErrorModel()
    detector, observable = stim.target_relative_detector_id, stim.target_logical_observable_id
    faults = [(.01, [0, 1]), (.04, [0]), (.05, [1]), (.02, [2, 3]), (.08, [2]), (.03, [3]), (.025, [0, 2]), (.015, [1, 3])]
    for block in range(12):
        for index, (probability, support) in enumerate(faults):
            flips = [observable(block % 2)] if index % 3 == 0 else []
            dem.append("error", probability, [detector(4 * block + row) for row in support] + flips)
    for block in range(8):
        dem.append("error", crossing, [detector(4 * block), detector(4 * (block + 4) + 2), observable(block % 2)])
    return dem


def three_bit_split_model():
    """A two-sector model of three detectors and five mechanisms."""
    import stim
    from ldpc.sector import SectorModel

    return SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\nerror(0.07) D2\nerror(0.04) D1 D2"),
        partition=[0, 1, 0])


def four_detector_model(partition):
    """A two-sector model of four detectors and eight mechanisms, two of which join the sectors' halves."""
    import stim
    from ldpc.sector import SectorModel

    return SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\nerror(0.07) D2\nerror(0.15) D3 L0\n"
        "error(0.04) D2 D3\nerror(0.02) D0 D2\nerror(0.03) D1 D3"), partition=partition)


def parent_matrices(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """A sector model's input-parent detector and observable incidence, dense."""
    h = np.zeros((model.detector_count, len(model.parents)), np.uint8)
    logical = np.zeros((model.observable_count, len(model.parents)), np.uint8)
    for column, parent in enumerate(model.parents):
        h[list(parent.detectors), column] = 1
        logical[list(parent.observables), column] = 1
    return h, logical


def circuit_matrices(circuit: Any) -> tuple[Any, np.ndarray]:
    """The matrices of a circuit's undecomposed detector error model, and the check matrix dense."""
    from _helpers import dense_pcm
    from ldpc.dem import compile_dem

    matrices = compile_dem(circuit.detector_error_model(decompose_errors=False))
    return matrices, dense_pcm(matrices.check_matrix)


def sample_detectors(dem: Any, shots: int, seed: int) -> np.ndarray:
    """``shots`` detector rows of a stim DEM, as a C-contiguous uint8 block."""
    detectors, _, _ = dem.compile_sampler(seed=seed).sample(shots)
    return np.ascontiguousarray(detectors, dtype=np.uint8)


#: Circuits no schema classifies, each given by its mechanisms: ``(detector times, [(detectors, flips L0), ...])``.
#: ``time_split_three`` and ``time_split_four`` have a time split with one logical sector (sector 0 the three or four
#: detectors at time 0) and a mechanism spanning two times; ``time_split_wide`` is a third such circuit;
#: ``greedy`` has no time or periodic split with one logical sector, and one where sector 0 holds detectors 0, 2, 5, 7,
#: 9 and 10. On every one the mechanisms' classes split serves.
UNCLASSIFIED_CIRCUITS: dict[str, tuple[list[int], list[tuple[tuple[int, ...], bool]]]] = {
    "time_split_three": ([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3], [
        ((0,), False), ((0, 1), False), ((0, 2), False), ((0, 6), False), ((1,), False), ((1, 3), False),
        ((1, 5), False), ((2,), False), ((3, 4, 9), False), ((4,), False), ((4, 6, 8), False), ((5,), False),
        ((5, 6), False), ((6,), False), ((7, 10), True), ((8, 9), False), ((8, 10), False), ((10,), False)]),
    "time_split_four": ([0, 0, 0, 0, 1, 1, 2, 2, 2, 3, 3], [
        ((0, 1), False), ((0, 3), False), ((1,), False), ((1, 3), False), ((1, 4, 6), False), ((1, 7), False),
        ((2,), False), ((4,), False), ((4, 6), False), ((5,), False), ((5, 6), False), ((5, 7), False),
        ((6,), False), ((7,), False), ((8,), False), ((9, 10), True), ((10,), False)]),
    "time_split_wide": ([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3], [
        ((0, 2), False), ((0, 3, 6), False), ((0, 9), False), ((1, 3, 7), True), ((2, 5), False), ((3,), False),
        ((3, 9), False), ((4,), False), ((4, 5), False), ((5,), False), ((5, 6), True), ((6, 10), False),
        ((6, 12), False), ((7, 12), False), ((8,), False), ((9,), False), ((10,), False), ((11,), False),
        ((12,), False)]),
    "greedy": ([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3], [
        ((0, 5), False), ((1,), True), ((1, 3), False), ((1, 4), False), ((2,), False), ((2, 8, 9), True),
        ((3,), False), ((3, 4), False), ((3, 7), False), ((4, 5, 8), False), ((5,), False), ((6,), True),
        ((9,), False), ((10,), False)]),
}


def _y_basis_circuit(times: list[int], mechanisms: list[tuple[tuple[int, ...], bool]], p: float) -> Any:
    """One qubit a mechanism, prepared and measured in the Y basis after an X error of probability ``p``; detector ``d``
    the parity of the mechanisms that touch it, at coordinates ``(d, 0, time)``, and L0 the parity of the mechanisms
    that flip it. Y-basis preparations and measurements and no basis coordinate: no schema classifies it."""
    import stim

    count = len(mechanisms)
    circuit = stim.Circuit()
    circuit.append("RY", range(count))
    circuit.append("X_ERROR", range(count), p)
    circuit.append("MY", range(count))
    for d, t in enumerate(times):
        circuit.append("DETECTOR", [stim.target_rec(q - count) for q, (dets, _) in enumerate(mechanisms) if d in dets],
                       [d, 0, t])
    circuit.append("OBSERVABLE_INCLUDE",
                   [stim.target_rec(q - count) for q, (_, flips) in enumerate(mechanisms) if flips], 0)
    return circuit


def unclassified_circuit(name: str, p: float = 0.01) -> Any:
    """The circuit ``UNCLASSIFIED_CIRCUITS[name]`` describes, which no schema classifies."""
    return _y_basis_circuit(*UNCLASSIFIED_CIRCUITS[name], p)


def cycle_circuit(rounds: int, *, twins: bool = False, width: int = 3, p: float = 0.01) -> Any:
    """A memory whose observable every round but each third one reads, the last round included; no schema classifies it.

    Each round has ``width`` checks. A fault flips one check and the same check a round later, or two neighbours, or the
    check at an end of the row; the one at the lower end flips L0 in the rounds that read it. No boundary in time
    leaves L0 to one side of it, since the first and the last round both read it; the rounds at 2 modulo 3 as a sector
    of their own do. With ``twins`` one more fault flips the first two checks and L0, beside the one that flips the two
    checks alone, and no split at all leaves L0 to one sector."""
    def reads(t: int) -> bool:
        return t % 3 != 2 or t == rounds - 1

    faults: list[tuple[tuple[int, ...], bool]] = [((0, 1), True)] if twins else []
    for t in range(rounds):
        row = [t * width + i for i in range(width)]
        faults += [((row[0],), reads(t)), ((row[-1],), False), *(((a, a + 1), False) for a in row[:-1])]
        if t + 1 < rounds:   # the lower check's fault flips L0 where one of its two rounds reads it
            faults += [((a, a + width), a == row[0] and reads(t) != reads(t + 1)) for a in row]
    return _y_basis_circuit([t for t in range(rounds) for _ in range(width)], faults, p)


def s_gate_circuit(p: float = 1e-3) -> Any:
    """A memory of the distance-3 colour code through a transversal S gate, the one real circuit of this kind here:
    ``|+>`` prepared, a round of X and Z checks (``MPP`` products), the transversal S, two more rounds, and a Y
    measurement of every qubit; L0 is the logical Y. S maps each X check to a Y check, so the first X detector after it
    is mixed-basis (the X check against the one before S and the Z check beside it), as is each final Y detector (the
    measured Y check against the last X and Z checks). Detector ``i`` of a round is at ``(i, kind, round)`` (kind 0: X,
    1: Z, 2: the final Y). Depolarising noise ``p`` before each round and before the final measurement, and measurement
    flips ``p``. No schema classifies it."""
    import stim

    checks = ((0, 2, 4, 6), (1, 2, 5, 6), (3, 4, 5, 6))
    circuit = stim.Circuit()
    circuit.append("RX", range(7))
    for t, after_s in enumerate((None, True, False)):   # the S gate before round 1
        if after_s:
            circuit.append("S", range(7))
        circuit.append("DEPOLARIZE1", range(7), p)
        for target in (stim.target_x, stim.target_z):
            for support in checks:
                product = [x for q in support for x in (target(q), stim.target_combiner())][:-1]
                circuit.append("MPP", product, p)
        for i in range(3):   # records: X checks at -6..-4, Z checks at -3..-1, the round before 6 records earlier
            x = [stim.target_rec(i - 6)] + ([] if t == 0 else [stim.target_rec(i - 12)])
            circuit.append("DETECTOR", x + ([stim.target_rec(i - 3)] if after_s else []), [i, 0, t])
            if t:
                circuit.append("DETECTOR", [stim.target_rec(i - 3), stim.target_rec(i - 9)], [i, 1, t])
        circuit.append("TICK")
    circuit.append("DEPOLARIZE1", range(7), p)
    circuit.append("MY", range(7), p)
    for i, support in enumerate(checks):
        circuit.append("DETECTOR", [stim.target_rec(q - 7) for q in support]
                       + [stim.target_rec(i - 13), stim.target_rec(i - 10)], [i, 2, 3])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(q - 7) for q in range(7)], 0)
    return circuit


#: The circuits of the integer-format tests by a short name.
_FORMAT_CIRCUITS = {"bb72": "bb72_uniform_d6_p1e-3_xz", "bb144": "bb144_uniform_d12_p1e-3_xz",
                    "superdense_d5": "superdense_uniform_d5_p1e-3", "surface_uniform_d5": "surface_uniform_d5_x_p1e-3"}


@functools.lru_cache(maxsize=None)
def format_circuit(name: str, p: float = 1e-3) -> Any:
    """A circuit of the integer-format tests: one of ``_FORMAT_CIRCUITS``, or ``surface_d3``, ``surface_d5`` and
    ``surface_d7``, Stim's Z memory with noise ``p``."""
    return circuit(_FORMAT_CIRCUITS[name]) if name in _FORMAT_CIRCUITS else surface_circuit(int(name[-1]), p=p)


@functools.lru_cache(maxsize=None)
def format_model(name: str, p: float = 1e-3) -> Any:
    """The ``SectorModel`` of ``format_circuit``."""
    from ldpc.sector import SectorModel

    return SectorModel.from_circuit(format_circuit(name, p))


@functools.lru_cache(maxsize=None)
def format_parents(name: str, p: float = 1e-3) -> tuple[Any, np.ndarray, Any]:
    """Check matrix, priors and observables of ``format_model``'s parents; the arrays are shared and read only."""
    from ldpc._sector.model import original_parent_matrices

    pcm, probs, logical = original_parent_matrices(format_model(name, p))
    probs = np.array(probs, dtype=np.float64)
    probs.setflags(write=False)
    return pcm, probs, logical
