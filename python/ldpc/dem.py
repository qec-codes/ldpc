"""Turn Stim detector error models into matrices and fault probabilities.

Each error instruction represents one Bernoulli event. With
``decompose_errors=True``, each ``^``-separated part is a separate event. Use
``iter_mechanisms`` to stream events and ``compile_dem`` to build decoder
matrices and fault probabilities.
"""

from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
from typing import Any, Generator, Iterable, Iterator, Sequence, TypeAlias

import numpy as np

from ._core import PCM
from ._decoders.problems import _stim_kind, circuit_model, warn_split_errors


@dataclass(frozen=True)
class DemPolicy:
    """Choose how independent error instructions become matrix columns.

    Parameters
    ----------
    merge_duplicates : bool, default True
        Combine events with identical detector and observable supports.
        Two independent events of probabilities p and q have odd parity
        with probability ``p + q - 2*p*q``.
    canonicalise : bool, default True
        Replace each probability p above 1/2 by ``1 - p`` and toggle the
        corresponding detector and logical offsets before merging.
    prune : bool, default True
        Omit zero-probability and detector-free columns after merging.
        Detector-free logical events with nonzero probability remain in
        ``CompiledDem.logical_residuals``.

    Notes
    -----
    Set all three boolean options to ``False`` to keep one column per
    error instruction in source order, or per part of a split error,
    including probabilities zero and one.
    """

    merge_duplicates: bool = True
    canonicalise: bool = True
    prune: bool = True

    def __post_init__(self) -> None:
        for name in ("merge_duplicates", "canonicalise", "prune"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True)
class Mechanism:
    """One error mechanism of a detector error model.

    Parameters
    ----------
    detectors : tuple of int
        The detector indices it flips, ascending, each at most once (repeated
        targets fold modulo two).
    observables : tuple of int
        The logical observable indices it flips, ascending, folded the same way.
    probability : float
        Fault probability from the model, or after merging and
        canonicalisation in a compiled model.
    """

    detectors: tuple[int, ...]
    observables: tuple[int, ...]
    probability: float


#: The fields of a ``Mechanism``, in order.
_Fields: TypeAlias = tuple[tuple[int, ...], tuple[int, ...], float]


def iter_mechanisms(dem: Any) -> Iterator[Mechanism]:
    """Stream error mechanisms without building a flattened DEM.

    Repeated targets fold modulo two. Decomposed errors (``decompose_errors=True``) yield one mechanism per
    ``^``-separated part, each with the instruction's probability. Repeat bodies are parsed once and replayed without
    keeping the full expanded model in memory.

    Parameters
    ----------
    dem : stim.Circuit or stim.DetectorErrorModel
        A circuit is read as in ``compile_dem``.

    Yields
    ------
    Mechanism
        One per ``error`` instruction or decomposed part, in model order.
    """
    return (Mechanism(*fields) for fields in _iter_fields(_model_of(dem)))


def _model_of(dem: Any) -> Any:
    """Return ``dem`` unchanged, or extract the detector error model of a ``stim.Circuit``."""
    kind = _stim_kind(dem)
    if kind is None:
        raise TypeError(f"dem must be a stim.Circuit or a stim.DetectorErrorModel; got {type(dem).__name__}")
    return circuit_model(dem) if kind == "circuit" else dem


def _read(block: Any) -> Iterator[Any]:
    """Parse ``block`` once, yielding ``(detectors, observables, probability)`` per unshifted error part, integer
    shifts, or ``(count, body)`` repeats."""
    for instruction in block:
        if instruction.type == "error":
            probability = instruction.args_copy()[0]  # the text can round it
            for part in str(instruction).rpartition(")")[2].split("^"):  # a tag stands before the bracket
                targets = part.split()
                if len({*targets}) < len(targets):  # a target that is named twice cancels
                    targets = [target for target in {*targets} if targets.count(target) % 2]
                yield (sorted([int(target[1:]) for target in targets if target[0] == "D"]),
                       tuple(sorted([int(target[1:]) for target in targets if target[0] == "L"])), probability)
        elif instruction.type == "repeat":
            yield instruction.repeat_count, list(_read(instruction.body_copy()))
        elif instruction.type == "shift_detectors":
            yield int(instruction.targets_copy()[0])


def _iter_fields(dem: Any) -> Iterator[_Fields]:
    """Yield plain ``(detectors, observables, probability)`` tuples as in :func:`iter_mechanisms`."""

    def walk(steps: Iterable[Any], offset: int) -> Generator[_Fields, None, int]:
        for step in steps:
            if isinstance(step, int):
                offset += step
            elif len(step) == 3:
                yield tuple([offset + detector for detector in step[0]]), step[1], step[2]
            else:
                for _ in range(step[0]):
                    offset = yield from walk(step[1], offset)
        return offset

    yield from walk(_read(dem), 0)


def _xor_probability(a: float, b: float) -> float:
    """Return the probability ``a + b - 2*a*b`` that exactly one of two independent events occurs, used to merge
    mechanisms with identical support."""
    return a + b - 2.0 * a * b


def _error_arrays(dem: Any, merge: bool) -> tuple[tuple[np.ndarray, ...], np.ndarray, int]:
    """Return non-empty errors from :func:`iter_mechanisms` as arrays, plus the total raw mechanism count.

    Returns detector and observable ``(pointers, targets)`` pairs (error ``j`` flips
    ``targets[pointers[j]:pointers[j + 1]]``), ``probabilities`` and the raw count. When ``merge`` is ``True``,
    identical errors merge at their first occurrence. Merging folds probabilities above 1/2 via ``1 - p``
    as in :func:`compile_dem`, and an odd number of them keeps the result above 1/2, and below 1 unless each is 0
    or 1.
    """

    def expand(steps: Iterable[Any]) -> tuple[list[np.ndarray], int]:
        # The number of detectors of each error and all of them, the same of the observables, the probabilities; and the
        # shift of the whole block. A repeat's body is expanded once.
        pieces: list[list[np.ndarray]] = []
        errors: list[tuple[Sequence[int], Sequence[int], float]] = []
        offset = 0

        def close() -> None:
            detectors, observables, probabilities = zip(*errors) if errors else ((), (), ())
            pieces.append([np.array(values, dtype=np.int64) for side in (detectors, observables)
                           for values in ([*map(len, side)], [*chain.from_iterable(side)])]
                          + [np.array(probabilities, dtype=np.float64)])
            errors.clear()

        for step in steps:
            if isinstance(step, int):
                offset += step
            elif len(step) == 3:
                errors.append(([offset + detector for detector in step[0]], step[1], step[2]))
            else:
                close()
                body, shift = expand(step[1])
                pieces.append([np.tile(part, step[0]) for part in body])
                pieces[-1][1] = (body[1] + offset + shift * np.arange(step[0])[:, None]).ravel()
                offset += step[0] * shift
        close()
        return [np.concatenate(parts) for parts in zip(*pieces)], offset

    detector_counts, detectors, observable_counts, observables, probabilities = expand(_read(dem))[0]
    sides = ((detector_counts, detectors), (observable_counts, observables))
    raw = probabilities.size
    kept = detector_counts + observable_counts > 0
    if merge:
        # Errors have one name as long as the targets read so far are the same, and keep that of their last target. No
        # two steps give the same name.
        name = np.zeros(raw, dtype=np.int64)
        for counts, targets in sides:
            starts, width = np.cumsum(counts) - counts, int(targets.max(initial=0)) + 1
            for j in range(int(counts.max(initial=0))):
                longer = np.flatnonzero(counts > j)
                read = name[longer] * width + targets[starts[longer] + j]
                name[longer] = raw * (j + 1) + np.unique(read, return_inverse=True)[1]
            name = np.unique(name, return_inverse=True)[1]
        first = np.unique(name, return_index=True)[1][name]
        later = np.flatnonzero(kept & (first != np.arange(raw)))
        above = np.bincount(first, probabilities > 0.5, raw) % 2 > 0
        probabilities = np.fmin(probabilities, 1 - probabilities)
        for j, k in zip(first[later].tolist(), later.tolist()):
            probabilities[j] = _xor_probability(float(probabilities[j]), float(probabilities[k]))
        least, most = np.nextafter(0.5, 1), np.where(probabilities > 0, np.nextafter(1, 0), 1)
        probabilities = np.where(above, np.clip(1 - probabilities, least, most), np.fmin(probabilities, 0.5))
        kept[later] = False
    arrays: list[np.ndarray] = []
    for counts, targets in sides:
        arrays += np.concatenate(([0], np.cumsum(counts[kept]))), targets[np.repeat(kept, counts)]
    return tuple(arrays), probabilities[kept], raw


def _entries(supports: Sequence[tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(row_indices, col_indices)`` for the nonzero entries of columns ``supports``."""
    weights = np.fromiter(map(len, supports), np.int64, len(supports))
    rows = np.fromiter(chain.from_iterable(supports), np.int64, int(weights.sum()))
    return rows, np.repeat(np.arange(len(supports)), weights)


def _csr(supports: Sequence[tuple[int, ...]], row_count: int) -> PCM:
    """Build a CSR ``PCM`` from column ``supports`` with ascending columns in each row."""
    rows, columns = _entries(supports)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=row_count))])
    return PCM(row_count, len(supports), offsets.tolist(), columns[np.argsort(rows, kind="stable")].tolist())


@dataclass(frozen=True)
class CompiledDem:
    """Compiled columns, offsets and the source indices behind each column.

    ``mechanisms`` gives the columns in matrix order. Source indices count
    error instructions, or the parts of split ones, from zero with repeats
    expanded. ``source_groups``
    includes all groups before pruning. ``column_sources`` includes only
    retained groups. ``source_to_column`` maps each source to its column or
    -1 if pruned.

    XOR ``detector_offset`` into a syndrome before decoding and
    ``logical_offset`` into the predicted observables afterwards. The
    syndrome carries no information about detector-free events in
    ``logical_residuals``.
    """

    mechanisms: tuple[Mechanism, ...]
    detector_count: int
    observable_count: int
    detector_offset: np.ndarray
    logical_offset: np.ndarray
    source_to_column: tuple[int, ...]
    column_sources: tuple[tuple[int, ...], ...]
    source_groups: tuple[tuple[int, ...], ...]
    logical_residuals: tuple[Mechanism, ...]
    policy: DemPolicy

    @property
    def channel_probs(self) -> np.ndarray:
        """One probability per compiled column."""
        return np.asarray([m.probability for m in self.mechanisms], dtype=np.float64)

    @property
    def error_count(self) -> int:
        """Number of columns after merging and pruning."""
        return len(self.mechanisms)

    @cached_property
    def check_matrix(self) -> PCM:
        """Binary matrix of detectors by compiled mechanisms."""
        return _csr(tuple(m.detectors for m in self.mechanisms), self.detector_count)

    @cached_property
    def logical_observables(self) -> PCM:
        """Binary matrix of observables in the same column order as the checks."""
        return _csr(tuple(m.observables for m in self.mechanisms), self.observable_count)

    @property
    def raw_error_count(self) -> int:
        """Number of raw mechanisms, repeats expanded, before merging and pruning."""
        return len(self.source_to_column)

    @property
    def fingerprint(self) -> str:
        """SHA256 of dimensions, policy, columns, offsets and source mapping."""
        payload = {
            "version": 1,
            "shape": [self.detector_count, self.observable_count],
            "policy": vars(self.policy),
            "columns": [vars(m) for m in self.mechanisms],
            "detector_offset": self.detector_offset.tolist(),
            "logical_offset": self.logical_offset.tolist(),
            "source_to_column": self.source_to_column,
            "column_sources": self.column_sources,
            "source_groups": self.source_groups,
            "logical_residuals": [vars(m) for m in self.logical_residuals],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def dense(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the same columns as dense binary matrices.

        Returns
        -------
        tuple of ndarray
            ``(check, logical)`` as ``uint8`` matrices of shapes
            ``(detector_count, n)`` and ``(observable_count, n)``, where
            ``n = len(mechanisms)``.
        """
        check = np.zeros((self.detector_count, len(self.mechanisms)), dtype=np.uint8)
        logical = np.zeros((self.observable_count, len(self.mechanisms)), dtype=np.uint8)
        check[_entries([m.detectors for m in self.mechanisms])] = 1
        logical[_entries([m.observables for m in self.mechanisms])] = 1
        return check, logical

    def sparse(self) -> tuple[PCM, PCM]:
        """Return both matrices as ``ldpc.PCM``.

        Returns
        -------
        tuple of PCM
            ``(check, logical)`` in CSR format with the shapes of ``dense()``.
        """
        return self.check_matrix, self.logical_observables


def compile_dem(dem: Any, *, policy: DemPolicy = DemPolicy()) -> CompiledDem:
    """Compile a detector error model into matrices, ordering columns by first appearance.

    Parameters
    ----------
    dem : stim.Circuit or stim.DetectorErrorModel
        Detector error model with independent errors, or a circuit read via
        ``circuit.detector_error_model()`` with
        ``approximate_disjoint_errors=True``, as in Sinter.
    policy : DemPolicy, default DemPolicy()
        Controls merging, offsets and pruning.

    Returns
    -------
    CompiledDem
        Columns, offsets and source mappings shared by the sparse and dense
        matrix exports.

    Notes
    -----
    If errors are decomposed (``decompose_errors=True``), a warning is issued
    and each part is treated as an independent error. With
    ``merge_duplicates=False``, each part becomes a separate column.
    """
    if not isinstance(policy, DemPolicy):
        raise TypeError("policy must be DemPolicy")
    model = _model_of(dem)
    warn_split_errors(dem)
    return _compiled(model, policy)


def _compiled(dem: Any, policy: DemPolicy = DemPolicy()) -> CompiledDem:
    """Run :func:`compile_dem` on an extracted model without warning about split errors."""
    detector_count, observable_count = int(dem.num_detectors), int(dem.num_observables)
    detector_offset = np.zeros(detector_count, dtype=np.uint8)
    logical_offset = np.zeros(observable_count, dtype=np.uint8)
    groups: list[list[int]] = []
    mechanisms: list[Mechanism] = []
    key_to_group: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    source_to_column: list[int] = []
    for source, (detectors, observables, probability) in enumerate(_iter_fields(dem)):
        source_to_column.append(-1)
        if policy.canonicalise and probability > 0.5:
            probability = 1.0 - probability
            detector_offset[list(detectors)] ^= np.uint8(1)
            logical_offset[list(observables)] ^= np.uint8(1)
        group = len(mechanisms)
        if policy.merge_duplicates:
            group = key_to_group.setdefault((detectors, observables), group)
        if group == len(mechanisms):
            mechanisms.append(Mechanism(detectors, observables, probability))
            groups.append([source])
        else:
            previous = mechanisms[group].probability
            mechanisms[group] = Mechanism(detectors, observables, _xor_probability(previous, probability))
            groups[group].append(source)

    retained: list[Mechanism] = []
    retained_sources: list[tuple[int, ...]] = []
    source_groups = tuple(tuple(group) for group in groups)
    residuals: list[Mechanism] = []
    for mechanism, sources in zip(mechanisms, source_groups):
        if policy.prune and (not mechanism.detectors or mechanism.probability == 0):
            if mechanism.observables and mechanism.probability != 0:
                residuals.append(mechanism)
            continue
        for source in sources:
            source_to_column[source] = len(retained)
        retained.append(mechanism)
        retained_sources.append(sources)
    detector_offset.flags.writeable = False
    logical_offset.flags.writeable = False
    return CompiledDem(tuple(retained), detector_count, observable_count, detector_offset, logical_offset,
                       tuple(source_to_column), tuple(retained_sources), source_groups, tuple(residuals), policy)


# Each constructor documents itself with its class docstring (one source).
Mechanism.__init__.__doc__ = Mechanism.__doc__
DemPolicy.__init__.__doc__ = DemPolicy.__doc__
CompiledDem.__init__.__doc__ = CompiledDem.__doc__
