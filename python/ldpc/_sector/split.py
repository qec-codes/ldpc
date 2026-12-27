"""Find a detector split when no schema applies.

``find_partition`` splits a circuit by its faults or its rounds. ``split_detectors`` splits problems without
coordinates using only their faults.
"""

from __future__ import annotations

import collections
import math
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from .. import _core
from .._decoders.problems import circuit_model, warn_split_errors
from .model import _DEFAULT_PREPARATION, _ParentRecord, SectorModel, _parent_records, parent_incidence
from .partition import _DetectorPartition, _Unclassified

# ---------------------------------------------------------------------------
# automatic split: a partition with one logical sector where no schema classifies a circuit
# ---------------------------------------------------------------------------
#: The period of the periodic splits, in detector times: the cycle of a circuit that measures its checks in X, Y and Z
#: in turn.
AUTO_SPLIT_PERIOD = 3
#: The schema name a model's automatically split partition reads back.
AUTO_SPLIT_SCHEMA = "automatic_split"
#: The format name that a ``find_partition`` record carries.
AUTO_SPLIT_FORMAT = "ldpc.find_partition/1"
#: The keys of a ``find_partition`` record, in order: every record carries all of them, None where one does not apply.
_RECORD_KEYS = ("format", "found", "source", "time_split", "labels", "logical_sector", "schema_evidence",
                "schema_refusal", "candidates", "detector_count", "observable_count", "detectors", "observable_detectors")
#: The keys of each entry of a record's ``candidates``: every entry carries all of them, None where one does not apply
#: (``native_logical_sector`` is the native test's answer where it ran, on a split the screen accepted).
_CANDIDATE_KEYS = ("kind", "schema", "t", "sector0_count", "logical_sector", "native_logical_sector")


def _candidate(**fields: Any) -> dict[str, Any]:
    """Build one ``candidates`` record entry containing every key in :data:`_CANDIDATE_KEYS`."""
    return {key: fields.get(key) for key in _CANDIDATE_KEYS}


class _LogicalSupportScreen:
    """Screen candidate partitions for logical support before the native check.

    An observable factors through sector ``s`` if each parent that flips it
    touches ``s`` and parents with the same non-empty projection on ``s``
    agree on the flip. The screen uses stochastic parents only. The native
    model folds deterministic flips into fixed syndrome and observable shifts.

    Prefix sums of 64-bit detector weights identify equal projections.
    A collision may cost a native check or skip a split. Support persists
    as detectors join a sector, so a bisection over time boundaries can
    find where sector 0 gains support and sector 1 loses it.
    """

    def __init__(self, records: Sequence[_ParentRecord], detector_count: int, observable_count: int):
        pointers, self._detector = parent_incidence(records, "detectors")
        self._start, self._stop = pointers[:-1], pointers[1:]
        words = np.frombuffer(np.random.default_rng(0x5EC70).bytes(8 * max(detector_count, 1)), dtype=np.uint64)
        self._word = words[self._detector]
        flips: list[list[int]] = [[] for _ in range(observable_count)]
        for j, r in enumerate(records):
            for o in r.observables:
                flips[o].append(j)
        self._flips = [np.asarray(f, dtype=np.int64) for f in flips if f]

    def supported(self, labels: np.ndarray, s: int) -> bool:
        """Return whether every observable factors through sector ``s`` under ``labels``."""
        on = labels[self._detector] == s
        keys = np.zeros(self._detector.size + 1, dtype=np.uint64)
        np.cumsum(np.where(on, self._word, np.uint64(0)), out=keys[1:])  # wraps modulo 2**64, as the sum does
        counts = np.zeros(self._detector.size + 1, dtype=np.int64)
        np.cumsum(on, out=counts[1:])
        present = counts[self._stop] - counts[self._start] > 0
        cls = np.full(present.size, -1, dtype=np.int64)
        _, inverse = np.unique((keys[self._stop] - keys[self._start])[present], return_inverse=True)
        cls[present] = np.asarray(inverse).reshape(-1)
        size = np.bincount(cls[present])
        for f in self._flips:
            c = cls[f]
            if np.any(c < 0):
                return False
            hit = np.bincount(c, minlength=size.size)
            touched = np.flatnonzero(hit)
            if np.any(hit[touched] != size[touched]):
                return False
        return True

    def verdict(self, zero: bool, one: bool) -> int:
        """Return ``0`` or ``1`` if only that sector supports every observable, ``-2`` if neither does, or ``-1`` if
        both do or no parent flips an observable."""
        if not self._flips or zero == one:
            return -2 if self._flips and not zero else -1
        return 0 if zero else 1

    def logical_sector(self, labels: np.ndarray) -> int:
        """Return the logical sector code (``0``, ``1``, ``-1`` or ``-2``) for ``labels`` (:meth:`verdict`)."""
        return self.verdict(self.supported(labels, 0), self.supported(labels, 1))


def _detector_times(coordinates: Mapping[int, Sequence[float]], detector_count: int) -> np.ndarray | None:
    """Return each detector's third coordinate (time, after shifts), or ``None`` if any detector lacks one."""
    times = np.empty(detector_count)
    for d in range(detector_count):
        c = coordinates.get(d, ())
        if len(c) < 3:
            return None
        times[d] = float(c[2])
        if not math.isfinite(times[d]):
            raise ValueError(f"automatic split: detector {d} needs a finite time coordinate; got {c[2]!r}")
    return times


#: The evidence a one-sector model records.
_ONE_SECTOR_EVIDENCE = ("one sector: two parents share a detector set and flip different observables, so no split "
                        "lets the observables factor through one sector")


def _no_split_certifies(records: Sequence[_ParentRecord]) -> bool:
    """Return ``True`` if two stochastic parents share the same non-empty detector set and flip different observables.

    Such parents have identical projections in every sector under any partition, so no split can factor all
    observables through one sector."""
    flips: dict[tuple[int, ...], tuple[int, ...]] = {}
    for record in records:
        if 0.0 < record.probability < 1.0 and record.detectors and \
                flips.setdefault(record.detectors, record.observables) != record.observables:
            return True
    return False


def _one_sector_model(records: Sequence[_ParentRecord], detector_count: int, observable_count: int, raw: int,
                      source: Mapping[str, Any], evidence: Mapping[str, str],
                      options: Mapping[str, Any]) -> SectorModel:
    """Build a ``SectorModel`` from ``records`` with all detectors in sector 0 (:data:`_ONE_SECTOR_EVIDENCE`), used
    when :func:`_no_split_certifies` holds."""
    partition = _DetectorPartition(np.zeros(detector_count, dtype=np.uint8), AUTO_SPLIT_SCHEMA,
                                  {**evidence, AUTO_SPLIT_SCHEMA: _ONE_SECTOR_EVIDENCE})
    return SectorModel._from_parent_records(
        records, detector_count=detector_count, observable_count=observable_count, labels=partition, source=source,
        merge_duplicate_mechanisms=True, raw_error_count=raw,
        **{key: options[key] for key in _DEFAULT_PREPARATION})


def _route_model(model: SectorModel) -> SectorModel:
    """Return ``model`` for sector passing, or collapse all detectors into sector 0 when ``model`` splits observables
    across both sectors and :func:`_no_split_certifies` holds."""
    if int(model._native.logical_sector) != -2 or not _no_split_certifies(model.parents):
        return model
    return _one_sector_model(model.parents, model.detector_count, model.observable_count, model.raw_error_count,
                             {"kind": model._source.get("kind", "dem")}, model.partition.evidence,
                             {key: model._source.get(key, value) for key, value in _DEFAULT_PREPARATION.items()})


def _automatic_split(circuit: Any, refusal: str | None = None, *, dem: Any = None, periodic_only: bool = False,
                     word: bool = True) -> tuple[SectorModel | None, dict[str, Any]]:
    """Find the first split with one logical sector and record the candidates.

    When ``word`` is ``True`` (an explicit sector-passing request), try the
    mechanism-class split from :func:`split_detectors` first, ignoring its
    inferred periodic fallback. Next, bisect the boundaries between detector
    times using two monotone support tests. If no time boundary works, try
    periodic splits that place detectors with a given time residue modulo
    :data:`AUTO_SPLIT_PERIOD` (except the last time) in sector 1. All steps
    use the same parent records as the native verification. When
    ``periodic_only`` is ``True``, a valid time boundary stops the search and
    returns ``None`` so the caller keeps the whole matrix. If no split can
    certify the observables (:func:`_no_split_certifies`), place all detectors
    in sector 0.

    Each screen tests both sectors with prefix sums over parent-detector
    incidences and a sort of parents. Bisection runs at most
    ``1 + ceil(log2(n))`` screens for ``n`` time values. The native model is built
    once, for the chosen split.
    """
    source_kind = "circuit" if dem is None else "dem"
    if dem is None:
        dem = circuit_model(circuit)
    detector_count, observable_count = int(dem.num_detectors), int(dem.num_observables)
    times = _detector_times(dem.get_detector_coordinates(), detector_count)
    candidates: list[dict[str, Any]] = []
    record: dict[str, Any] = dict.fromkeys(_RECORD_KEYS)
    record.update(format=AUTO_SPLIT_FORMAT, found=False, schema_refusal=refusal, candidates=candidates)
    if (times is None or detector_count < 2) and not word:
        return None, record  # no time split to try: the model is not walked
    records, raw = _parent_records(dem, True)
    # The native model folds a probability-one parent into fixed syndrome and logical shifts and drops a
    # probability-zero one before its logical-support test; the screen reads the same stochastic parents.
    screen = _LogicalSupportScreen([r for r in records if 0.0 < r.probability < 1.0],
                                   detector_count, observable_count)

    def accept(labels: np.ndarray, sector: int, source: str, evidence: str, t: float | None,
               entry: dict[str, Any]) -> SectorModel | None:
        partition = _DetectorPartition(labels, AUTO_SPLIT_SCHEMA, {
            AUTO_SPLIT_SCHEMA: evidence,
            "auto": re.sub(r"^auto: ", "", refusal or "no schema classifies the detectors"),
        })
        model = SectorModel._from_parent_records(
            records, detector_count=detector_count, observable_count=observable_count, labels=partition,
            source={"kind": source_kind}, merge_duplicate_mechanisms=True, raw_error_count=raw,
            **_DEFAULT_PREPARATION,
        )
        check = int(model._native.logical_sector)
        entry["native_logical_sector"] = check
        if check != sector:  # The native test decides which screened partitions qualify.
            return None
        record.update(found=True, source=source, time_split=t, labels=labels.astype(int).tolist(),
                      logical_sector=sector)
        return model

    # A route word takes the mechanisms' classes split where it serves; with no route word the search is the time
    # and periodic splits alone. The inferred periodic split is split_detectors' and partition='s, never a route's.
    mechanisms = _mechanism_split(records, detector_count, observable_count) if word else None
    if mechanisms is not None and mechanisms["method"] == "classes":
        labels = mechanisms["labels"]
        entry = _candidate(kind="classes", sector0_count=int((labels == 0).sum()),
                           logical_sector=screen.logical_sector(labels))
        candidates.append(entry)
        model = accept(labels, entry["logical_sector"], "classes",
                       f"automatic split from the mechanisms: {mechanisms['reason']}", None, entry)
        if model is not None:
            return model, record
    if times is not None and detector_count > 1:
        values = sorted(set(times.tolist()))[1:]
        tried: dict[int, tuple[bool, bool, int]] = {}
        entries: dict[int, dict[str, Any]] = {}

        def time_split(i: int) -> tuple[bool, bool, int]:
            """Screen the ``i``-th time split once: sector 0's support, sector 1's, the logical sector."""
            if i not in tried:
                labels = (times >= values[i]).astype(np.uint8)
                zero, one = screen.supported(labels, 0), screen.supported(labels, 1)
                tried[i] = (zero, one, screen.verdict(zero, one))
                entries[i] = _candidate(kind="time_split", t=values[i], sector0_count=int((labels == 0).sum()),
                                        logical_sector=tried[i][2])
                candidates.append(entries[i])
            return tried[i]

        # The first time split with one logical sector, in order. Along the splits sector 0's support can only
        # appear and sector 1's only vanish (the screen's monotonicity), so where the first split supports both
        # sectors or neither, the first with one logical sector is the first where the test that differs from
        # sector 0's first answer changes: found by bisection, at most 1 + ceil(log2(len(values))) screens.
        first = 0
        if values and time_split(0)[2] not in (0, 1) and time_split(0)[0] == time_split(0)[1]:
            moves = (lambda i: not time_split(i)[1]) if time_split(0)[1] else (lambda i: time_split(i)[0])
            low, high = 1, len(values)
            while low < high:
                middle = (low + high) // 2
                low, high = (low, middle) if moves(middle) else (middle + 1, high)
            first = low
        if first < len(values) and time_split(first)[2] in (0, 1):
            t, sector = values[first], time_split(first)[2]
            if periodic_only:
                return None, record
            model = accept((times >= t).astype(np.uint8), sector, "time_split",
                           f"automatic time split at t < {t:g}: sector 0 holds the detectors with time below "
                           f"{t:g}; logical sector {sector}", t, entries[first])
            if model is not None:
                return model, record
        # The periodic splits: a circuit that measures each check in a cycle of bases (X, Y and Z in turn)
        # has detectors whose regions move through the cycle in step with the observables' or out of
        # step with them, by the time modulo the cycle's length; the last time holds the data measurements.
        phase, last = np.mod(times, AUTO_SPLIT_PERIOD), times.max()
        for residue in sorted(set(phase.tolist())):
            labels = ((phase == residue) & (times != last)).astype(np.uint8)
            if not labels.any():
                continue
            zero, one = screen.supported(labels, 0), screen.supported(labels, 1)
            sector = screen.verdict(zero, one)
            entry = _candidate(kind="periodic_split", t=float(residue), sector0_count=int((labels == 0).sum()),
                               logical_sector=sector)
            candidates.append(entry)
            if sector in (0, 1):
                model = accept(labels, sector, "periodic_split",
                               f"automatic periodic split: sector 1 holds the detectors with time {residue:g} modulo "
                               f"{AUTO_SPLIT_PERIOD}, the last time excepted; logical sector {sector}", None, entry)
                if model is not None:
                    return model, record
    # One sector where no split can certify the observables; else nothing found.
    if not _no_split_certifies(records):
        return None, record
    model = _one_sector_model(records, detector_count, observable_count, raw, {"kind": source_kind}, {
        "auto": re.sub(r"^auto: ", "", refusal or "no schema classifies the detectors")}, _DEFAULT_PREPARATION)
    sector = int(model._native.logical_sector)
    candidates.append(_candidate(kind="one_sector", sector0_count=detector_count, logical_sector=sector,
                                 native_logical_sector=sector))
    record.update(found=True, source="one_sector", labels=[0] * detector_count, logical_sector=sector)
    return model, record


# The schemas' split where they classify the detectors, else the automatic split (_automatic_split, which gives the
# order of its steps). Every step is deterministic.
def find_partition(circuit: Any) -> dict[str, Any]:
    """Split a circuit's detectors into two sectors and report how the split was found.

    Runs the same search as ``Vibe(circuit, method='sector_passing')``, trying gates and detector coordinates first,
    then faults, and finally rounds. Pass ``labels`` as ``partition=`` to decode with the split.

    Parameters
    ----------
    circuit : stim.Circuit
        Circuit to split. For a detector error model, see :func:`split_detectors`.

    Returns
    -------
    dict
        Search result with ``found`` (bool), ``labels`` (0 or 1 per detector), ``logical_sector`` (0 or 1 for the
        observable sector, -2 if observables require both sectors, or -1 if either sector suffices or no fault flips an
        observable) and ``source`` (``'schema'``, ``'classes'``, ``'time_split'``, ``'periodic_split'``,
        ``'one_sector'`` or None). Other keys record the search, among them ``schema_refusal`` and ``candidates``
        (every split tried). The dictionary is JSON-serialisable.

    Raises
    ------
    TypeError
        If ``circuit`` is not a ``stim.Circuit``.
    ValueError
        If the circuit's annotations contradict each other, or a detector coordinate is not finite.
    """
    stim = sys.modules.get("stim")
    if stim is None or not isinstance(circuit, stim.Circuit):
        raise TypeError("find_partition: pass a stim.Circuit (a detector error model keeps its own route)")
    dem = circuit_model(circuit)
    try:
        model = SectorModel._from_dem(dem, circuit=circuit)
    except _Unclassified as error:
        model, record = _automatic_split(circuit, str(error), dem=dem)
    else:
        labels, sector = model.partition.labels, int(model._native.logical_sector)
        candidates = [_candidate(kind="schema", schema=model.partition.schema, sector0_count=int((labels == 0).sum()),
                                 logical_sector=sector, native_logical_sector=sector)]
        record = {"format": AUTO_SPLIT_FORMAT, "found": True, "source": "schema",
                  "labels": labels.astype(int).tolist(), "logical_sector": sector,
                  "schema_evidence": dict(model.partition.evidence), "candidates": candidates}
        routed = _route_model(model)
        if routed is not model:  # no split certifies the observables: the route decodes one sector
            sector = int(routed._native.logical_sector)
            candidates.append(_candidate(kind="one_sector", sector0_count=int(dem.num_detectors),
                                         logical_sector=sector, native_logical_sector=sector))
            record.update(source="one_sector", labels=[0] * int(dem.num_detectors), logical_sector=sector)
    coords = dem.get_detector_coordinates()
    record["detector_count"] = int(dem.num_detectors)
    record["observable_count"] = int(dem.num_observables)
    record["detectors"] = [[float(v) for v in coords.get(d, ())] for d in range(int(dem.num_detectors))]
    for d, coordinate in enumerate(record["detectors"]):
        if not all(map(math.isfinite, coordinate)):
            raise ValueError(f"find_partition: detector {d} needs finite coordinates for its partition record")
    support: list[set[int]] = [set() for _ in range(int(dem.num_observables))]
    parents = model.parents if model is not None else _parent_records(dem, True)[0]
    for r in parents:
        for o in r.observables:
            support[o].update(r.detectors)
    record["observable_detectors"] = [sorted(s) for s in support]
    return {key: record.get(key) for key in _RECORD_KEYS}


# ---------------------------------------------------------------------------
# split from the mechanisms alone: a partition for a problem without detector coordinates
# ---------------------------------------------------------------------------
def _matrix_records(check_matrix: Any, logical_observables: Any) -> tuple[list[_ParentRecord], int, int]:
    """Build one parent record per column of ``check_matrix`` from its detector rows and ``logical_observables`` rows,
    with probability 1/2 so every column is treated as stochastic."""
    def columns(matrix: Any, name: str) -> tuple[list[np.ndarray], int, int]:
        try:
            pcm = _core._window_pcm(matrix)
        except (TypeError, ValueError) as error:
            raise type(error)(f"split_detectors: {name}: {error}") from None
        ptr, ind = np.asarray(pcm.csr_ptr, dtype=np.int64), np.asarray(pcm.csr_ind, dtype=np.int64)
        rows = np.repeat(np.arange(pcm.check_count, dtype=np.int64), np.diff(ptr))
        order = np.lexsort((rows, ind))  # column-major, rows ascending within a column
        cuts = np.cumsum(np.bincount(ind, minlength=pcm.bit_count))[:-1]
        return np.split(rows[order], cuts), int(pcm.check_count), int(pcm.bit_count)

    detectors, detector_count, n = columns(check_matrix, "check_matrix")
    observables, observable_count, m = columns(logical_observables, "logical_observables")
    if m != n:
        raise ValueError(f"split_detectors: logical_observables has {m} columns; check_matrix has {n}")
    records = [_ParentRecord(0.5, tuple(d.tolist()), tuple(o.tolist())) for d, o in zip(detectors, observables)]
    return records, detector_count, observable_count


#: The most pairwise differences :func:`_mechanism_classes` holds at once (a block of rows of one group).
_CLASS_BLOCK = 1 << 20


def _mechanism_classes(detector_sets: Sequence[tuple[int, ...]], detector_count: int) -> np.ndarray:
    """Group detectors using mechanisms that are not the disjoint union of two other detector sets, returning the
    smallest detector ID in each detector's class.

    If ``D`` is the disjoint union of ``A`` and ``B`` and ``A`` contains ``D``'s smallest detector, then ``A`` and
    ``D`` share that smallest detector. Each set ``D`` is tested against sets ``A`` with the same smallest detector
    using 64-bit random detector weights, checking whether ``sum(D) - sum(A)`` matches another set's sum (a hash
    collision can only omit a join). Pairwise differences are evaluated in blocks of at most :data:`_CLASS_BLOCK`
    entries to bound peak memory.
    """
    sets = list(dict.fromkeys(s for s in detector_sets if s))
    lengths = np.fromiter((len(s) for s in sets), dtype=np.int64, count=len(sets))
    flat = np.fromiter((d for s in sets for d in s), dtype=np.int64, count=int(lengths.sum()))
    starts = np.cumsum(lengths) - lengths
    words = np.frombuffer(np.random.default_rng(0x5B117).bytes(8 * max(detector_count, 1)), dtype=np.uint64)
    sums = np.add.reduceat(words[flat], starts) if sets else np.zeros(0, dtype=np.uint64)
    known = np.sort(sums)
    composite = np.zeros(len(sets), dtype=bool)
    least = flat[starts]
    order = np.argsort(least, kind="stable")
    _, first, count = np.unique(least[order], return_index=True, return_counts=True)
    for f, c in zip(first.tolist(), count.tolist()):
        if c < 2:
            continue
        group = order[f:f + c]
        group_sums = sums[group]
        rows = max(1, _CLASS_BLOCK // c)
        for r in range(0, c, rows):
            block = group_sums[r:r + rows]
            rest = block[:, None] - group_sums[None, :]  # wraps modulo 2**64, as the sums do
            found = known[np.minimum(np.searchsorted(known, rest), known.size - 1)] == rest
            np.fill_diagonal(found[:, r:r + block.size], False)  # a set against itself
            composite[group[r:r + rows]] |= found.any(axis=1)
    # Join the detectors of every set that is no such union: label propagation to the least member.
    simple = ~composite & (lengths > 1)
    edge_starts, edge_ends = starts[simple], starts[simple] + lengths[simple] - 1
    u = np.concatenate([np.arange(s, e) for s, e in zip(edge_starts, edge_ends)] or [np.zeros(0, dtype=np.int64)])
    u, v = flat[u], flat[u + 1]
    root = np.arange(detector_count)
    while True:
        lo, hi = np.minimum(root[u], root[v]), np.maximum(root[u], root[v])
        if not np.any(lo != hi):
            return root
        np.minimum.at(root, hi, lo)
        while not np.array_equal(root[root], root):
            root = root[root]


#: The periods the helper's periodic step tries over the inferred rounds, in order: a two-basis alternation, then the
#: three-basis cycle X, Y, Z (:data:`AUTO_SPLIT_PERIOD`, the coordinate route's period).
SPLIT_PERIODS = (2, AUTO_SPLIT_PERIOD)


def _round_size(records: Sequence[_ParentRecord], detector_count: int) -> int:
    """Return the most common gap between detector IDs in one mechanism (smallest on ties, or 0 without a pair).
    Stim numbers detectors round by round, so a fault seen by one check in consecutive rounds spans one round."""
    by_length: dict[int, list[tuple[int, ...]]] = collections.defaultdict(list)
    for r in records:
        if len(r.detectors) > 1:
            by_length[len(r.detectors)].append(r.detectors)
    gaps = np.zeros(max(detector_count, 1), dtype=np.int64)
    for length, group in by_length.items():
        ids = np.asarray(group, dtype=np.int64)
        first, second = np.triu_indices(length, 1)
        gaps += np.bincount((ids[:, second] - ids[:, first]).ravel(), minlength=gaps.size)
    return int(np.argmax(gaps)) if gaps.any() else 0


# The first step under which every observable factors through one sector gives the labels; sector 0 holds detector 0.
# 'classes': the detectors a fault joins make one class, leaving out a fault that is the disjoint union of two others
# (a Y fault); classes change sector, largest first, while that holds. 'periodic': rounds read from the detector ids;
# one sector takes a residue of the round modulo each of SPLIT_PERIODS, the last round excepted. 'one_sector':
# neither serves, and every label is 0.
def split_detectors(problem: Any, logical_observables: Any = None) -> dict[str, Any]:
    """Split a problem without detector coordinates into two sectors using only its faults.

    Use this on a detector error model without coordinates, for example
    ``ldpc.Vibe(dem, partition=split_detectors(dem)['labels'])``.

    Parameters
    ----------
    problem : stim.DetectorErrorModel or array_like
        Detector error model, or a check matrix with one column per fault.
    logical_observables : array_like, optional
        Observables for a check matrix, one per row. Omit when passing a detector error model.

    Returns
    -------
    dict
        ``labels`` (0 or 1 per detector), ``method`` and ``reason`` (how the split was found or why none exists).
        ``method`` is ``'classes'`` (detectors linked by faults not composed of two others), ``'periodic'``
        (alternating rounds) or ``'one_sector'`` (unsplit, all labels 0).

    Raises
    ------
    TypeError
        If ``problem`` is a circuit (use :func:`find_partition`) or a matrix without ``logical_observables``.
    ValueError
        If ``logical_observables`` does not match the matrix column count.
    """
    stim = sys.modules.get("stim")
    if stim is not None and isinstance(problem, stim.Circuit):
        raise TypeError("split_detectors: a circuit carries its own split (find_partition(circuit)); pass "
                        "circuit.detector_error_model() to split by the mechanisms alone")
    if stim is not None and isinstance(problem, stim.DetectorErrorModel):
        if logical_observables is not None:
            raise TypeError("split_detectors: logical_observables= goes with a check matrix; a detector error model "
                            "carries its own observables")
        warn_split_errors(problem)
        records = _parent_records(problem, True)[0]
        detector_count, observable_count = int(problem.num_detectors), int(problem.num_observables)
    else:
        if logical_observables is None:
            raise TypeError("split_detectors: a check matrix needs logical_observables= (observables by the same "
                            "mechanisms)")
        records, detector_count, observable_count = _matrix_records(problem, logical_observables)
    return _mechanism_split(records, detector_count, observable_count)


def _mechanism_split(records: Sequence[_ParentRecord], detector_count: int, observable_count: int) -> dict[str, Any]:
    """Run the :func:`split_detectors` cascade on the stochastic entries of ``records``."""
    records = [r for r in records if 0.0 < r.probability < 1.0]  # the stochastic parents the native model tests
    screen = _LogicalSupportScreen(records, detector_count, observable_count)
    labels = np.ones(detector_count, dtype=np.uint8)

    def split(method: str, reason: str) -> dict[str, Any]:
        return {"labels": labels ^ labels[0] if detector_count else labels, "method": method, "reason": reason}

    silent = next((r for r in records if r.observables and not r.detectors), None)
    if not screen._flips:
        reason = "no mechanism flips an observable"
    elif silent is not None:
        reason = f"a mechanism flips observables {list(silent.observables)} and no detector"
    elif not screen.supported(labels, 1):
        reason = "two mechanisms with the same detectors flip different observables"
    else:
        reason = ""
    if reason:
        labels[:] = 0
        return split("one_sector", f"{reason}, so no split has one logical sector")
    # 1. Classes: every class starts in the logical sector (1 here) and leaves it while the observables stay.
    root = _mechanism_classes([r.detectors for r in records], detector_count)
    classes, size = np.unique(root, return_counts=True)  # each class's least detector, ascending
    for c in classes[np.argsort(-size, kind="stable")]:
        moved = root == c
        labels[moved] = 0
        if not screen.supported(labels, 1):
            labels[moved] = 1
    if not labels.all() and not screen.supported(labels, 0):
        return split("classes", f"{classes.size} detector classes joined by the mechanisms that are no disjoint union "
                                f"of two others; sector {int(labels[0] ^ 1)} is the logical sector")
    # 2. Periodic: rounds of k consecutive detector ids, sector 1 the rounds at r modulo the period but the last.
    k = _round_size(records, detector_count)
    if k:
        rounds = np.arange(detector_count) // k
        for period in SPLIT_PERIODS:
            for residue in range(period):
                labels = ((rounds % period == residue) & (rounds != rounds[-1])).astype(np.uint8)
                if labels.any() and screen.verdict(screen.supported(labels, 0), screen.supported(labels, 1)) in (0, 1):
                    return split("periodic", f"rounds of {k} detector ids (the most common gap between two "
                                             f"detector ids of one mechanism); sector {1 ^ int(labels[0])} holds the "
                                             f"rounds at {residue} modulo {period}, the last round excepted")
    labels = np.zeros(detector_count, dtype=np.uint8)
    return split("one_sector", f"the observables need every class of detectors ({classes.size}), and no periodic "
                               f"split of the inferred rounds{f' ({k} detector ids a round)' if k else ''} leaves them "
                               f"in one sector")


find_partition.__module__ = split_detectors.__module__ = "ldpc.sector"
