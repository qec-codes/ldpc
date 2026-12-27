"""Represent a problem as two sector check matrices linked by shared faults."""

from __future__ import annotations

import copy
import dataclasses
import functools
import operator
from itertools import chain
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .. import _core
from .._core import PCM
from .._decoders.problems import circuit_model, warn_split_errors
from ..dem import _error_arrays
from .partition import _DetectorPartition, _binary_array, _check_rule, _rule_name
from .schemas import _classify_detectors

# ---------------------------------------------------------------------------
# model compilation
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class _ParentRecord:
    probability: float
    detectors: tuple[int, ...]
    observables: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class _SectorProblem:
    """Hold one sector's decoding problem as a check matrix, priors and observables.

    Attributes
    ----------
    check_matrix : ldpc.PCM
        Detectors in the sector (rows, ascending detector ID) by merged fault
        columns. Parents touching the sector with the same sector support and
        observable flips merge into one column, ordered by representative
        parent.
    channel_probs : numpy.ndarray
        ``float64`` probability of each column, combining its parents'
        probabilities via ``p + q - 2pq``.
    logical_observables : ldpc.PCM
        Observables (rows) by the same columns.
    detectors : numpy.ndarray
        Original detector ID of each row. ``syndrome[:, detectors]`` selects
        the sector syndrome.
    parents : numpy.ndarray
        Lowest-index parent of each column, in ascending order
        (``parents[i] == parent_groups[i][0]``). Scattering a sector correction
        into ``parents`` yields a model-parent correction with the same sector
        syndrome and observables.
    parent_groups : tuple of numpy.ndarray
        Parent indices in each column, in ascending order.
    """

    check_matrix: Any
    channel_probs: np.ndarray
    logical_observables: Any
    detectors: np.ndarray
    parents: np.ndarray
    parent_groups: tuple[np.ndarray, ...]


def _records(targets: tuple[np.ndarray, ...], probabilities: np.ndarray) -> list[_ParentRecord]:
    """Build ``_ParentRecord`` objects from ``targets`` and ``probabilities`` (:func:`_error_arrays`)."""
    det_ptr, det_ind, obs_ptr, obs_ind = (part.tolist() for part in targets)
    return [_ParentRecord(p, tuple(det_ind[a:b]), tuple(obs_ind[c:d])) for p, a, b, c, d in
            zip(probabilities.tolist(), det_ptr, det_ptr[1:], obs_ptr, obs_ptr[1:])]


def _parent_records(dem: Any, merge_duplicate_mechanisms: bool) -> tuple[list[_ParentRecord], int]:
    """Return parent records in DEM order, merging duplicates via XOR if requested, and the raw mechanism count."""
    targets, probabilities, raw = _error_arrays(dem, merge_duplicate_mechanisms)
    return _records(targets, probabilities), raw


def _sector_number(sector: Any) -> int:
    """Return ``sector`` as ``0`` or ``1``, or raise ``ValueError``."""
    number = operator.index(sector)
    if number not in (0, 1):
        raise ValueError("sector must be 0 or 1")
    return number


def parent_incidence(parents: Sequence[Any], side: str) -> tuple[np.ndarray, np.ndarray]:
    """Return CSR-style ``(pointers, targets)`` incidences for ``'detectors'`` or ``'observables'``.

    Parent ``c`` touches ``targets[pointers[c]:pointers[c + 1]]``, in recorded order.
    """
    records = [getattr(parent, side) for parent in parents]
    pointers = np.zeros(len(records) + 1, dtype=np.int64)
    np.cumsum(np.fromiter(map(len, records), dtype=np.int64, count=len(records)), out=pointers[1:])
    targets = np.fromiter(chain.from_iterable(records), dtype=np.int64, count=int(pointers[-1]))
    return pointers, targets


def original_parent_matrices(model: Any) -> tuple[PCM, np.ndarray, PCM]:
    """Build the parent matrices without decomposing or merging columns.

    Returns the detector matrix, per-parent probabilities and observable
    matrix in original parent order. Plan compilation and window preparation
    share this builder. Callers needing only the matrices can ignore the
    probabilities.
    """
    def matrix(pointers: np.ndarray, rows: np.ndarray, row_count: int) -> PCM:
        columns = np.repeat(np.arange(model.parent_count, dtype=np.int64), np.diff(pointers))
        columns = columns[np.argsort(rows, kind="stable")]  # by row, and ascending in each
        row_pointers = np.zeros(row_count + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=row_count), out=row_pointers[1:])
        return PCM(row_count, model.parent_count, row_pointers.tolist(), columns.tolist())

    det_ptr, det_ind, obs_ptr, obs_ind = model._targets()
    return (matrix(det_ptr, det_ind, model.detector_count), model._probabilities(),
            matrix(obs_ptr, obs_ind, model.observable_count))


# Model construction and automatic splits share the same graph preparation.
_DEFAULT_PREPARATION: dict[str, Any] = {
    "decomposition": "compact", "max_bicliques": 0, "max_row_xors": 0,
    "rewrite_candidate_budget": 16384, "min_edge_saving": 1,
}


class SectorModel:
    """Two-sector model with one check matrix per sector and the faults linking them.

    ``Vibe`` builds one automatically. Construct it directly to inspect the
    split with ``print(model.describe())`` or to reuse it.

    >>> from ldpc.sector import SectorModel
    >>> model = SectorModel.from_circuit(circuit)
    >>> decoder = ldpc.Vibe(model)
    """

    # A parent is one fault of the error model and a projection group a column of one sector. Construction verifies
    # H_s = Hbar_s A_s on every parent, which proves it for every parent vector by linearity.
    def __init__(self, *prepared: Any):
        """Use :meth:`from_circuit` or :meth:`from_dem`."""
        if len(prepared) != 6:
            raise TypeError("SectorModel: use SectorModel.from_circuit(circuit) or SectorModel.from_dem(dem)")
        native, partition, parents, merged, raw_error_count, source = prepared
        self._native = native
        self._observable_count = int(native.observable_count)
        self._partition: _DetectorPartition = partition
        # The parents, as records or as arrays: each form is read from the other where it is first asked for.
        self._parents: tuple[_ParentRecord, ...] | None = None if parents is None else tuple(parents)
        self._incidence: tuple[np.ndarray, ...] | None = None
        self._priors: np.ndarray | None = None
        self._merged = bool(merged)
        self._raw_error_count = int(raw_error_count)
        self._source = dict(source)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_dem(
        cls,
        dem: Any,
        *,
        partition: (_DetectorPartition | Sequence[int] | Mapping[int, int]
                    | Callable[[int, tuple[float, ...]], int] | None) = None,
        circuit: Any = None,
    ) -> "SectorModel":
        """Build a two-sector model from a detector error model.

        Parameters
        ----------
        dem : stim.DetectorErrorModel
            Input model, such as ``circuit.detector_error_model()``. If errors are decomposed
            (``decompose_errors=True``), a warning is issued and each part is treated as a separate error.
        partition : sequence of int, mapping or callable, optional
            Custom split assigning 0 or 1 to each detector, or a function ``partition(detector, coordinates)``
            called once per detector and used as given. If omitted, the split is inferred from coordinates and
            ``circuit``.
        circuit : stim.Circuit, optional
            Circuit that produced ``dem``. Its gates can identify the split when coordinates do not.

        Returns
        -------
        SectorModel
            Prepared model for ``ldpc.Vibe(model)``.
        """
        warn_split_errors(dem)
        return cls._from_dem(dem, partition=partition, circuit=circuit)

    @classmethod
    def _from_dem(
        cls,
        dem: Any,
        *,
        partition: (_DetectorPartition | Sequence[int] | Mapping[int, int]
                    | Callable[[int, tuple[float, ...]], int] | None) = None,
        schema: str = "auto",
        circuit: Any = None,
        merge_duplicate_mechanisms: bool = True,
        decomposition: str = _DEFAULT_PREPARATION["decomposition"],
        max_bicliques: int = _DEFAULT_PREPARATION["max_bicliques"],
        max_row_xors: int = _DEFAULT_PREPARATION["max_row_xors"],
        rewrite_candidate_budget: int = _DEFAULT_PREPARATION["rewrite_candidate_budget"],
        min_edge_saving: int = _DEFAULT_PREPARATION["min_edge_saving"],
    ) -> "SectorModel":
        """Run :meth:`from_dem` with explicit preparation options.

        ``merge_duplicate_mechanisms`` merges identical faults. ``decomposition='parent'`` keeps one column per fault
        in a sector rather than merging indistinguishable ones. ``schema`` selects the split rule, and the four
        integer budgets bound edge-reducing rewrites (disabled at 0 and 0)."""
        # Bindings may coerce numeric strings; preparation budgets require
        # the integer protocol, including NumPy integers, before native bounds.
        max_bicliques, max_row_xors, rewrite_candidate_budget, min_edge_saving = (
            operator.index(value) for value in
            (max_bicliques, max_row_xors, rewrite_candidate_budget, min_edge_saving)
        )
        detector_count = int(dem.num_detectors)
        observable_count = int(dem.num_observables)
        coords = dem.get_detector_coordinates()
        if partition is None:
            part = _classify_detectors(detector_count=detector_count, schema=schema, coordinates=coords, circuit=circuit)
        else:
            rule = None
            if isinstance(partition, _DetectorPartition):
                labels: Any = partition.labels
            elif callable(partition):  # a function of each detector's id and coordinates gives the labels it implies
                rule = partition
                _check_rule(rule)
                labels = [rule(det, tuple(float(v) for v in coords.get(det, ()))) for det in range(detector_count)]
                try:  # the given labels' one rule
                    _binary_array(labels, "partition labels", 1)
                except ValueError:
                    det = next((d for d, label in enumerate(labels) if isinstance(label, (str, bytes))
                                or not (np.ndim(label) == 0 and label in (0, 1))), 0)
                    raise ValueError(f"partition: the function returned {labels[det]!r} for detector {det}; it must "
                                     f"return 0 or 1") from None
            else:
                labels = partition
            part = _classify_detectors(detector_count=detector_count, explicit=labels)
            evidence = dict(part.evidence)
            if rule is not None:
                evidence = {"rule": _rule_name(rule), **evidence}
            part = _DetectorPartition(labels=part.labels, schema="explicit" if rule is None else "rule",
                                     evidence=evidence)
        if part.labels.shape[0] != detector_count:
            raise ValueError("partition must label every detector of the model")
        targets, probabilities, raw = _error_arrays(dem, merge_duplicate_mechanisms)
        preparation = dict(decomposition=decomposition, max_bicliques=max_bicliques, max_row_xors=max_row_xors,
                           rewrite_candidate_budget=rewrite_candidate_budget, min_edge_saving=min_edge_saving)
        return cls._from_targets(
            targets, probabilities, part, detector_count=detector_count, observable_count=observable_count,
            source=dict(kind="dem", num_detectors=detector_count, num_observables=observable_count, **preparation),
            merged=merge_duplicate_mechanisms, raw_error_count=raw, **preparation)

    @classmethod
    def from_circuit(
        cls,
        circuit: Any,
        *,
        partition: (_DetectorPartition | Sequence[int] | Mapping[int, int]
                    | Callable[[int, tuple[float, ...]], int] | None) = None,
    ) -> "SectorModel":
        """Build a two-sector model from a Stim circuit.

        Calls :meth:`from_dem` with the circuit and ``partition``.
        """
        return cls._from_circuit(circuit, partition=partition)

    @classmethod
    def _from_circuit(cls, circuit: Any, **options: Any) -> "SectorModel":
        """Build a model from ``circuit`` with the keywords of :meth:`_from_dem`."""
        model = cls._from_dem(circuit_model(circuit), circuit=circuit, **options)
        model._source["kind"] = "circuit"
        return model

    @classmethod
    def _from_parent_records(cls, records: Sequence[_ParentRecord], *, detector_count: int,
                             observable_count: int, labels: Any, source: Mapping[str, Any],
                             merge_duplicate_mechanisms: bool = False, raw_error_count: int | None = None,
                             **model_options: Any) -> "SectorModel":
        """Compile the supplied parent records in order on the given partition.

        A whole model retains its partition evidence and counts before merging.
        A window supplies local labels and preserves one column per record.
        """
        records = tuple(records)
        if isinstance(labels, _DetectorPartition):
            partition = labels
            source = dict(source, num_detectors=detector_count, num_observables=observable_count, **model_options)
        else:
            partition = _DetectorPartition(np.asarray(labels, dtype=np.uint8), "explicit", {})
        det_ind: list[int]
        obs_ind: list[int]
        det_ptr, det_ind, obs_ptr, obs_ind, probabilities = [0], [], [0], [], []
        for record in records:
            det_ind.extend(record.detectors)
            det_ptr.append(len(det_ind))
            obs_ind.extend(record.observables)
            obs_ptr.append(len(obs_ind))
            probabilities.append(record.probability)
        native = _core._SectorModel(int(detector_count), int(observable_count), partition.labels.tolist(),
                                    det_ptr, det_ind, obs_ptr, obs_ind, probabilities, **model_options)
        if raw_error_count is None:
            raw_error_count = len(records)
        return cls(native, partition, records, merge_duplicate_mechanisms, raw_error_count, source)

    def _with_parents(self, records: Sequence[_ParentRecord]) -> "SectorModel":
        """Build a ``SectorModel`` from ``records`` with this model's partition, counts and preparation settings."""
        return SectorModel._from_parent_records(
            records, detector_count=self.detector_count, observable_count=self.observable_count, labels=self._partition,
            source=self._source, merge_duplicate_mechanisms=self._merged, raw_error_count=self._raw_error_count,
            **{key: self._source[key] for key in _DEFAULT_PREPARATION})

    @classmethod
    def _from_targets(cls, targets: tuple[np.ndarray, ...], probabilities: np.ndarray, partition: _DetectorPartition,
                      *, detector_count: int, observable_count: int, source: Mapping[str, Any], merged: bool = False,
                      raw_error_count: int | None = None, **model_options: Any) -> "SectorModel":
        """Build a ``SectorModel`` from ``targets`` (in :meth:`_targets` format) and ``probabilities`` arrays."""
        native = _core._SectorModel(detector_count, observable_count, partition.labels.tolist(), *targets,
                                    probabilities.tolist(), **model_options)
        model = cls(native, partition, None, merged, probabilities.size if raw_error_count is None else raw_error_count,
                    source)
        model._incidence, model._priors = targets, probabilities
        return model

    def _with_probabilities(self, probabilities: np.ndarray) -> "SectorModel":
        """Return a copy of this model with new ``probabilities``, one per entry in :attr:`parents`."""
        native = None if self._native is None else self._native._with_probabilities(probabilities)
        if native is not None:
            model = copy.copy(self)
            model._native, model._parents, model._incidence, model._priors = native, None, self._targets(), probabilities
            return model
        # Without a compiled model, or with other parents at probability 0 or 1, from the parents.
        return SectorModel._from_targets(
            self._targets(), probabilities, self._partition, detector_count=self._partition.labels.size,
            observable_count=self._observable_count, source=self._source, merged=self._merged,
            raw_error_count=self._raw_error_count, **{key: self._source[key] for key in _DEFAULT_PREPARATION})

    def _with_priors_of(self, native: Any) -> "SectorModel":
        """Return a copy of this model updated with the priors of ``native`` on the same parents."""
        probabilities = self._probabilities().copy()
        probabilities[np.asarray(native.original_index, np.intp)] = np.fmin(1 / (1 + np.exp(np.asarray(native.llr))), 1 - 2**-53)
        return self._with_probabilities(probabilities)

    def _without_native(self) -> "SectorModel":
        """Return a copy keeping only the arrays needed by :meth:`_with_probabilities`, dropping the native model for
        window decoders."""
        kept = copy.copy(self)
        kept._incidence, kept._priors = self._targets(), self._probabilities()
        kept._native = kept._parents = None
        return kept

    def _targets(self) -> tuple[np.ndarray, ...]:
        """Return and cache ``parent_incidence`` arrays for detectors followed by observables."""
        if self._incidence is None:
            self._incidence = (*parent_incidence(self.parents, "detectors"),
                               *parent_incidence(self.parents, "observables"))
        return self._incidence

    def _probabilities(self) -> np.ndarray:
        """Return the error probability array for :attr:`parents`."""
        if self._priors is None:
            self._priors = np.fromiter((parent.probability for parent in self.parents), np.float64, self.parent_count)
        return self._priors

    # -- properties --------------------------------------------------------
    @property
    def native(self) -> Any:
        """The compiled model that the decoders read."""
        return self._native

    @property
    def partition(self) -> _DetectorPartition:
        """Detector split with ``labels`` (0 or 1 per detector), ``schema`` and per-rule ``evidence``."""
        return self._partition

    @property
    def detector_count(self) -> int:
        """Total number of detectors."""
        return int(self._native.detector_count)

    @property
    def observable_count(self) -> int:
        """Number of observables."""
        return self._observable_count

    @property
    def parent_count(self) -> int:
        """Number of faults, which is the length of a correction."""
        return int(self._native.input_parent_count)

    @property
    def raw_error_count(self) -> int:
        """Number of errors in the model before merging duplicates."""
        return self._raw_error_count

    @property
    def parents(self) -> tuple[_ParentRecord, ...]:
        """Fault records giving detectors, observables and probability."""
        if self._parents is None:
            self._parents = tuple(_records(self._targets(), self._probabilities()))
        return self._parents

    @property
    def census(self) -> dict[str, Any]:
        """Dictionary of model sizes, with detectors, columns and edges per sector."""
        c = dict(self._native.census)
        c["raw_error_count"] = self._raw_error_count
        c["merged_duplicates"] = self._merged
        c["partition_schema"] = self._partition.schema
        c["sector_detectors"] = list(self._partition.counts)
        c["decomposition"] = self._source["decomposition"]
        return c

    @property
    def llr(self) -> np.ndarray:
        """Log-likelihood ratio log((1 - p) / p) of each fault with a probability strictly between 0 and 1."""
        return np.asarray(self._native.llr)

    def sector_matrix(self, sector: int, *, dense: bool = False, rewritten: bool = False) -> Any:
        """Return a sector's check matrix, with rows sorted by detector index and one column per distinct fault
        pattern in that sector.

        Parameters
        ----------
        sector : {0, 1}
            Sector index.
        dense : bool, default=False
            Return a ``uint8`` array instead of a SciPy CSR matrix.
        rewritten : bool, default=False
            Return the matrix used by the decoder, including any rows and columns added by ``from_dem``.
        """
        return self._sector_matrix(sector, rewritten=rewritten, format="dense" if dense else "csr")

    def _sector_matrix(self, sector: int, *, rewritten: bool = False, format: str = "csr") -> Any:
        """Return the sector check matrix as a SciPy ``'csr'`` matrix, a ``'dense'`` array, or an ``ldpc.PCM``
        (``'pcm'``, used by schedule lowering)."""
        if format not in ("pcm", "csr", "dense"):
            raise ValueError("format must be 'pcm', 'csr' or 'dense'")
        sector = _sector_number(sector)
        rows, columns, ptr, ind = (self._native.local_csr if rewritten else self._native.sector_csr)(sector)
        ptr, ind = np.asarray(ptr), np.asarray(ind)
        if format == "pcm":
            return _core.PCM(rows, columns, ptr.tolist(), ind.tolist())
        if format == "dense":
            result = np.zeros((rows, columns), dtype=np.uint8)
            for row in range(rows):
                result[row, ind[ptr[row]:ptr[row + 1]]] = 1
            return result
        import scipy.sparse as sp
        return sp.csr_matrix((np.ones(ind.size, dtype=np.uint8), ind.copy(), ptr.copy()), shape=(rows, columns))

    def sector_detectors(self, sector: int) -> np.ndarray:
        """Return sector detectors in ascending order."""
        return np.asarray(self._native.sector_detectors(sector))

    def sector_problem(self, sector: int | None = None) -> _SectorProblem:
        """Return the sector that holds the observables as a problem for any decoder class.

        >>> problem = model.sector_problem()
        >>> decoder = ldpc.BpLsdDecoder(problem.check_matrix, channel_probs=problem.channel_probs,
        ...                             logical_observables=problem.logical_observables)
        >>> predicted = decoder.batch_decode(syndromes[:, problem.detectors])

        The other sector is ignored, so this is faster and fails more often than sector passing.

        Parameters
        ----------
        sector : {0, 1}, optional
            Sector to keep. Defaults to the sector containing the observables.

        Returns
        -------
        object
            Object with ``check_matrix``, ``channel_probs``, ``logical_observables``, ``detectors`` (detector index per
            row) and ``parents`` (representative fault index per column, mapping sector corrections to the model).

        Raises
        ------
        ValueError
            If the sector does not hold every observable, if a merged column has a probability above 1/2, or if both
            sectors hold the observables and ``sector`` is omitted.
        """
        from ..dem import _csr, _xor_probability
        h, probs, logical = original_parent_matrices(self)
        # int64 even when a matrix has no entries (an empty list would be float64).
        h_ptr, h_ind = np.asarray(h.csr_ptr, dtype=np.int64), np.asarray(h.csr_ind, dtype=np.int64)
        l_ptr, l_ind = np.asarray(logical.csr_ptr, dtype=np.int64), np.asarray(logical.csr_ind, dtype=np.int64)
        labels = self._partition.labels
        # Per parent: which sectors it has a detector in, and whether it flips an observable.
        in_sector = np.zeros((2, self.parent_count), dtype=bool)
        for row in range(self.detector_count):
            in_sector[labels[row], h_ind[h_ptr[row]:h_ptr[row + 1]]] = True
        flips = np.zeros(self.parent_count, dtype=bool)
        flips[l_ind] = True
        undetected = np.flatnonzero(flips & ~in_sector.any(axis=0))
        if undetected.size:
            raise ValueError(f"no sector-only form: parent {int(undetected[0])} flips an observable and has no "
                             "detector, so the logical has support outside every sector")

        def carries_logical(s: int) -> bool:
            return not np.any(flips & ~in_sector[s])

        if sector is None:
            qualifying = [s for s in (0, 1) if carries_logical(s)]
            if not qualifying:
                raise ValueError("no sector-only form: the logical has support in both sectors")
            if len(qualifying) == 2:
                raise ValueError("no sector-only form without a sector: both sectors carry every "
                                 "observable's parents; name the sector to keep")
            sector = qualifying[0]
        sector = _sector_number(sector)
        if not carries_logical(sector):
            raise ValueError(f"no sector-only form: the logical has support outside sector {sector}")
        detectors = self.sector_detectors(sector).astype(np.int64)
        parents = np.flatnonzero(in_sector[sector]).astype(np.int64)
        column = np.full(self.parent_count, -1, dtype=np.int64)
        column[parents] = np.arange(parents.size)

        def supports(ptr: np.ndarray, ind: np.ndarray, rows: Sequence[int]) -> list[tuple[int, ...]]:
            # Rows by kept parents, transposed into per-parent supports.
            out: list[list[int]] = [[] for _ in range(parents.size)]
            for local, row in enumerate(rows):
                for parent in ind[ptr[row]:ptr[row + 1]]:
                    if column[parent] >= 0:
                        out[column[parent]].append(local)
            return [tuple(c) for c in out]

        checks = supports(h_ptr, h_ind, detectors.tolist())
        flips_of = supports(l_ptr, l_ind, list(range(self.observable_count)))
        # Faults with the same detectors and observables become one column, in the order of their first fault.
        merged: dict[Any, list[int]] = {}
        for k, key in enumerate(zip(checks, flips_of)):
            merged.setdefault(key, []).append(k)
        probabilities = [functools.reduce(_xor_probability, (float(probs[parents[k]]) for k in members))
                         for members in merged.values()]
        for k, probability in enumerate(probabilities):
            if probability > 0.5:
                raise ValueError(f"no sector-only form: column {k} has probability {probability!r} above "
                                 "1/2, which the full decoder classes read as not flipped")
        groups = tuple(parents[np.asarray(members, dtype=np.int64)] for members in merged.values())
        return _SectorProblem(
            _csr(tuple(key[0] for key in merged), int(detectors.size)),
            np.asarray(probabilities, dtype=np.float64),
            _csr(tuple(key[1] for key in merged), self.observable_count),
            detectors, np.asarray([group[0] for group in groups], dtype=np.int64), groups)

    def interface(self, sector: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the faults of each column of a sector as CSR arrays ``(ptr, ind)``."""
        ptr, ind = self._native.group_parents(sector)
        return np.asarray(ptr), np.asarray(ind)

    def parent_groups(self) -> tuple[np.ndarray, np.ndarray]:
        """Return each fault's column in sector 0 and sector 1, or -1 if absent."""
        gx, gz = self._native.parent_groups()
        return np.asarray(gx), np.asarray(gz)

    def describe(self, *, max_rows: int = 12, max_cols: int = 40) -> str:
        """Return a text summary of the split, sizes and sector matrices.

        Each matrix is truncated to ``max_rows`` rows and ``max_cols`` columns.
        """
        c = self.census
        lines = [
            "SectorModel",
            f"  detectors {self.detector_count} (sector 0: {c['sector_detectors'][0]}, "
            f"sector 1: {c['sector_detectors'][1]}), "
            f"observables {self.observable_count}, split: {c['partition_schema']}",
            f"  faults {c['input_parents']} from {c['raw_error_count']} errors of the model"
            f"{', equal ones merged' if c['merged_duplicates'] else ''}; {c['fixed_one_parents']} with probability 1, "
            f"{c['fixed_zero_parents']} with probability 0, {c['negative_llr_parents']} between 1/2 and 1",
            f"  faults with detectors in both sectors {c['mixed_parents']}, "
            f"in sector 0 alone {c['single_sector_parents'][0]}, in sector 1 alone {c['single_sector_parents'][1]}, "
            f"without a detector {c['detector_silent_parents']}",
        ]
        for s in (0, 1):
            sd = c["sectors"][s]
            lines.append(
                f"  sector {s}: {sd['rows']} rows x {sd['columns']} columns, {sd['nnz']} ones, "
                f"at most {sd['max_row_degree']} in a row and {sd['max_col_degree']} in a column"
            )
            dense = self.sector_matrix(s, dense=True)
            shown_r = min(dense.shape[0], max_rows)
            shown_c = min(dense.shape[1], max_cols)
            for r in range(shown_r):
                row = "".join("1" if v else "." for v in dense[r, :shown_c])
                tail = " ..." if dense.shape[1] > shown_c else ""
                lines.append(f"    det {int(self.sector_detectors(s)[r]):5d} | {row}{tail}")
            if dense.shape[0] > shown_r:
                lines.append(f"    ... {dense.shape[0] - shown_r} more rows")
        lines.append(f"  whole matrix: {c['full_nnz']} ones over {c['stochastic_parents']} faults")
        return "\n".join(lines)

    def __repr__(self) -> str:
        c = self.census
        return (
            f"SectorModel(detectors={self.detector_count}, observables={self.observable_count}, "
            f"parents={self.parent_count}, sectors={c['sector_detectors']}, groups={tuple(self._native.group_counts)})"
        )


_SectorProblem.__init__.__doc__ = _SectorProblem.__doc__
SectorModel.__init__.__doc__ = SectorModel.__doc__
SectorModel.__module__ = "ldpc.sector"
