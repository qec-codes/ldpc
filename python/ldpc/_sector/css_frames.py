"""Infer each detector's check type from the circuit gates (``css_frames_v1``)."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# css_frames_v1: each detector's check type from the circuit's own structure
# ---------------------------------------------------------------------------
# A CSS circuit compiled to CZ+H keeps the type of its checks only in a Hadamard frame chosen per qubit: a CZ is a CX
# when exactly one of its two qubits is rotated, a CX stays a CX when both or neither are, and an M on a rotated qubit
# is an X measurement. Each qubit's frame is an unknown bit, one per qubit at the start and a new one at every reset;
# H toggles it; each two-qubit gate, pair or product measurement and detector is one XOR equation between frame bits
# (the gate's CSS form fixes its two qubits' relative frame, and a detector needs one code basis on all its records).
# The solver tracks relative parity within components. A solution is a frame in which every gate is CSS and every
# preparation and measurement is in the X or the Z basis, so every detector is flipped by errors of one code type
# only, and its type is the code basis of its records. Which relation a gate needs is read from Stim's tableau of the
# gate in every pair of frames.
_CSS_SKIPPED = frozenset({"OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "TICK"})


def _css_gate(name: str, before: tuple[int, ...], after: tuple[int, ...]) -> bool:
    """Return whether gate ``name`` is CSS on qubits moving from Hadamard frames ``before`` to ``after``."""
    import stim
    qubits = " ".join(str(q) for q in range(len(before)))
    text = [f"I {qubits}"] + [f"H {q}" for q, f in enumerate(before) if f] + [f"{name} {qubits}"]
    text += [f"H {q}" for q, f in enumerate(after) if f]
    tableau = stim.Tableau.from_circuit(stim.Circuit("\n".join(text)))
    n = len(tableau)
    return all(tableau.x_output_pauli(k, j) in (0, 1) and tableau.z_output_pauli(k, j) in (0, 3)
               for k in range(n) for j in range(n))


@functools.lru_cache(maxsize=None)
def _css_rule(name: str) -> tuple[Any, ...]:
    """Classify instruction ``name`` into a frame-operation tuple, or ``('refuse', why)``."""
    import stim
    gate = stim.gate_data(name)
    canonical = gate.name
    if canonical == "DETECTOR":
        return ("detector",)
    if canonical in _CSS_SKIPPED:
        return ("skip",)
    if canonical in ("M", "MX", "MR", "MRX"):
        return ("measure", int(canonical in ("MX", "MRX")), canonical in ("MR", "MRX"))
    if canonical in ("R", "RX"):
        return ("reset",)
    if canonical in ("MXX", "MZZ"):
        return ("pair_measure", int(canonical == "MXX"))
    if canonical == "MPP":
        return ("product_measure",)
    if canonical == "MPAD" or (gate.produces_measurements and canonical.startswith("HERALDED_")):
        return ("basisless",)
    if canonical in ("MY", "MRY", "RY", "MYY"):
        return ("refuse", f"{canonical} reads or prepares a Y basis, which no Hadamard frame makes X or Z")
    if gate.produces_measurements:
        return ("refuse", f"{canonical} writes measurement records whose basis it does not read")
    if gate.is_noisy_gate:
        return ("skip",)
    if gate.is_unitary and gate.is_single_qubit_gate:
        valid = {(f, g) for f in (0, 1) for g in (0, 1) if _css_gate(canonical, (f,), (g,))}
        if valid == {(0, 0), (1, 1)}:
            return ("keep",)
        if valid == {(0, 1), (1, 0)}:
            return ("toggle",)
    elif gate.is_unitary and gate.is_two_qubit_gate:
        pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
        valid = {(before, after) for before in pairs for after in pairs if _css_gate(canonical, before, after)}
        entries = frozenset(before for before, _ in valid)
        relation = {frozenset(pairs): None, frozenset({(0, 0), (1, 1)}): 0, frozenset({(0, 1), (1, 0)}): 1}
        if entries in relation and len(valid) == len(entries):  # one way out of every way in
            if all(after == before for before, after in valid):
                return ("pair", relation[entries], False)
            if all(after == before[::-1] for before, after in valid):
                return ("pair", relation[entries], True)
    return ("refuse", f"{canonical} is a CSS gate in no Hadamard frame")


def _css_compile(circuit: Any, names: list[str]) -> list[tuple[Any, ...]]:
    """Compile the circuit into array frame operations. REPEAT bodies compile once."""
    import stim
    ops: list[tuple[Any, ...]] = []
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            ops.append(("repeat", inst.repeat_count, _css_compile(inst.body_copy(), names)))
            continue
        rule = _css_rule(inst.name)
        tag = rule[0]
        if tag == "skip":
            continue
        targets = inst.targets_copy()
        if tag == "detector":
            ops.append((tag, [t.value for t in targets if t.is_measurement_record_target]))
            continue
        if not targets:
            continue  # an instruction without targets does nothing; a detector without records keeps its number
        qubits = np.array([t.value for t in targets if not (t.is_combiner or t.is_measurement_record_target
                                                             or t.is_sweep_bit_target)], dtype=np.int64)
        if tag == "refuse":
            raise ValueError(f"css_frames_v1: {rule[1]} (qubits {qubits[:4].tolist()})")
        if tag in ("keep", "toggle", "pair") and len(qubits) != len(targets):
            raise ValueError(f"css_frames_v1: a classically controlled {inst.name} joins the two error types")
        if tag in ("pair", "pair_measure"):
            names.append(f"{inst.name} on qubits {int(qubits[0])} and {int(qubits[1])}")
            ops.append((tag, qubits[0::2], qubits[1::2], *rule[1:], len(set(qubits.tolist())) < len(qubits),
                        len(names) - 1))
        elif tag == "product_measure":
            products: list[list[tuple[int, int]]] = []
            joined = True
            for t in targets:
                if t.is_combiner:
                    joined = True
                    continue
                if t.pauli_type == "Y":
                    raise ValueError("css_frames_v1: MPP measures a Y factor, which no Hadamard frame makes X or Z")
                if not joined or not products:
                    products.append([])
                products[-1].append((t.value, int(t.pauli_type == "X")))
                joined = False
            names.append(f"MPP on qubits {[q for q, _ in products[0]]}")
            ops.append((tag, [(np.array([q for q, _ in p], dtype=np.int64), np.array([x for _, x in p], dtype=np.uint8))
                              for p in products], len(names) - 1))
        elif tag == "measure":
            ops.append((tag, qubits, *rule[1:], len(set(qubits.tolist())) < len(qubits)))
        elif tag == "basisless":
            ops.append((tag, len(targets)))
        else:  # keep, toggle, reset
            ops.append((tag, qubits))
    return ops


class _CssWalk:
    """Walk the compiled frame operations to collect XOR equations and record and detector frames."""

    def __init__(self, circuit: Any):
        n = circuit.num_qubits
        self.var = np.arange(n, dtype=np.int64)       # each qubit's current frame bit
        self.h = np.zeros(n, dtype=np.uint8)          # Hadamards applied since that bit started
        self.next_var = n
        # A frame bit and c, for each record that has a basis and each detector: its code basis is X iff the bit XOR c.
        self.records: list[tuple[int, int] | None] = []
        self.detectors: list[tuple[int, int]] = []
        self.equations: list[tuple[int, int, int, int]] = []  # two frame bits, their XOR, the origin

    def equation(self, u: Any, v: Any, parity: Any, origin: int) -> None:
        self.equations.extend(zip(*(np.atleast_1d(side).tolist() for side in (u, v, parity)), itertools.repeat(origin)))

    def record(self, var: Any, c: Any) -> None:
        self.records.extend(zip(np.atleast_1d(var).tolist(), np.atleast_1d(c).tolist()))

    def fresh(self, count: int) -> np.ndarray:
        self.next_var += count
        return np.arange(self.next_var - count, self.next_var, dtype=np.int64)

    def run(self, ops: list[tuple[Any, ...]]) -> None:
        for op in ops:
            tag = op[0]
            if tag == "repeat":
                for _ in range(op[1]):
                    self.run(op[2])
                continue
            if tag == "detector":
                d = len(self.detectors)
                if min(op[1], default=0) < -len(self.records):
                    raise ValueError(f"css_frames_v1: detector {d} reads a record before the first")
                compared = [record for back in op[1] if (record := self.records[back]) is not None]
                if not compared:
                    raise ValueError(f"css_frames_v1: detector {d} compares no measurement record that has a basis")
                (v0, c0), *others = compared
                self.equations.extend([(v0, v, c0 ^ c, d) for v, c in others])
                self.detectors.append((v0, c0))
                continue
            if tag == "basisless":
                self.records.extend([None] * op[1])
                continue
            if tag == "product_measure":
                for qubits, xs in op[1]:
                    c = self.h[qubits] ^ xs
                    if qubits.size > 1:
                        self.equation(np.full(qubits.size - 1, self.var[qubits[0]]), self.var[qubits[1:]],
                                      c[0] ^ c[1:], -1 - op[2])
                    self.record(self.var[qubits[0]], c[0])
                continue
            if tag in ("pair", "pair_measure"):
                a, b = op[1], op[2]
                if tag == "pair_measure":
                    self.equation(self.var[a], self.var[b], self.h[a] ^ self.h[b], -1 - op[-1])
                    self.record(self.var[a], self.h[a] ^ np.uint8(op[3]))
                else:
                    for x, y in zip(a.tolist(), b.tolist()) if op[4] and op[5] else ((a, b),):
                        if op[3] is not None:  # the relative frame the gate's CSS form needs
                            self.equation(self.var[x], self.var[y], self.h[x] ^ self.h[y] ^ np.uint8(op[3]), -1 - op[-1])
                        if op[4]:  # the frames move with the qubits' states
                            self.var[x], self.var[y] = self.var[y].copy(), self.var[x].copy()
                            self.h[x], self.h[y] = self.h[y].copy(), self.h[x].copy()
                continue
            qubits = op[1]
            if tag == "toggle":
                np.bitwise_xor.at(self.h, qubits, 1)
            elif tag == "reset":
                self.var[qubits] = self.fresh(qubits.size)
                self.h[qubits] = 0
            elif tag == "measure":
                for q in (qubits.tolist() if op[4] and op[3] else (qubits,)):
                    self.record(self.var[q], self.h[q] ^ np.uint8(op[2]))
                    if op[3]:
                        self.var[q] = self.fresh(np.size(q)) if np.ndim(q) else self.fresh(1)[0]
                        self.h[q] = 0


@dataclasses.dataclass(frozen=True)
class _CssFrames:
    """Hold ``css_frames_v1`` sector labels and the frame-set assignment of each detector."""

    labels: np.ndarray
    component: np.ndarray
    components: int


def _css_frames(circuit: Any, detector_count: int) -> _CssFrames:
    names: list[str] = []
    walk = _CssWalk(circuit)
    walk.run(_css_compile(circuit, names))
    if len(walk.detectors) != detector_count:
        raise ValueError(f"css_frames_v1: the circuit has {len(walk.detectors)} detectors, the model {detector_count}")
    parent = list(range(walk.next_var))
    parity = [0] * walk.next_var

    def find(x: int) -> tuple[int, int]:
        path, p = [], 0
        while parent[x] != x:
            path.append(x)
            p ^= parity[x]
            x = parent[x]
        acc = p
        for node in path:  # each node on the path now points at the root, with its parity to it
            acc, parity[node], parent[node] = acc ^ parity[node], acc, x
        return x, p

    for u, v, p, o in walk.equations:
        (ru, pu), (rv, pv) = find(u), find(v)
        if ru == rv:
            if pu ^ pv != p:
                what = f"detector {o}" if o >= 0 else names[-1 - o]
                raise ValueError(f"css_frames_v1: the circuit is CSS in no Hadamard frame: {what} contradicts the "
                                 f"frames the gates and detectors before it fix")
            continue
        parent[rv], parity[rv] = ru, pu ^ pv ^ p
    roots, parities = np.empty(walk.next_var, dtype=np.int64), np.empty(walk.next_var, dtype=np.uint8)
    for v in range(walk.next_var):
        roots[v], parities[v] = find(v)
    det_var, det_c = np.array(walk.detectors, dtype=np.int64).reshape(-1, 2).T
    det_root = roots[det_var]
    is_x = parities[det_var] ^ det_c                  # each detector's code basis is X, at root value 0
    component_roots, lowest, component = np.unique(det_root, return_index=True, return_inverse=True)
    rank = np.empty(lowest.size, dtype=np.int64)
    rank[np.argsort(lowest)] = np.arange(lowest.size)  # frame sets numbered by their lowest detector
    # The numbers: the lowest detector of each frame set is in sector 0.
    flips = np.zeros(walk.next_var, dtype=np.uint8)
    flips[component_roots] = 1 - is_x[lowest]
    is_x = is_x ^ flips[det_root]
    return _CssFrames(labels=(1 - is_x).astype(np.uint8), component=rank[component].astype(np.int64),
                      components=int(component_roots.size))


def _labels_css_frames(circuit: Any, detector_count: int) -> np.ndarray:
    reading = _css_frames(circuit, detector_count)
    if reading.components > 1:
        raise ValueError(f"css_frames_v1: the detectors fall in {reading.components} sets of frames that no gate or "
                         f"detector joins, and nothing numbers the sectors of each against the others; supply a basis "
                         f"coordinate (the fourth detector coordinate) or a partition")
    return reading.labels
