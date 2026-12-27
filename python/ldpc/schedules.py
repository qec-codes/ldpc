"""Define a belief-propagation schedule before building a decoder with :class:`AxisScheduleSpec`.

Schedules are immutable and tied to one matrix, so :meth:`AxisScheduleSpec.from_json` rejects any different matrix. The
native library validates each order and finds which updates can run in parallel. A schedule stores no messages and does
not run decoding itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Literal, NoReturn, cast

import numpy as np
from numpy.typing import ArrayLike

from . import PCM, _core
from ._decoders.integer_formats import whole_number
from ._decoders.resolve import _colouring_spec, _horizontal, axis_word

#: The two update axes: check rows (horizontal) or bit columns (vertical).
Axis = Literal["horizontal", "vertical"]

__all__ = ["AxisScheduleSpec"]


def _ints(values: Iterable[Any], name: str) -> tuple[int, ...]:
    result = []
    for value in values:
        number = whole_number(value)
        if number is None:
            raise ValueError(f"{name} entries must be integers")
        if not 0 <= number <= 2147483647:
            raise ValueError(f"{name} entry out of range")
        result.append(number)
    return tuple(result)


def _permutation(values: Iterable[Any], size: int, name: str) -> tuple[int, ...]:
    result = _ints(values, name)
    if len(result) != size or set(result) != set(range(size)):
        raise ValueError(f"{name} must cover the axis exactly once (size {size})")
    return result


def _matrix(pcm: PCM | ArrayLike) -> PCM:
    return pcm if isinstance(pcm, PCM) else _core._window_pcm(pcm)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class _Graph:
    """A matrix with its shape, offsets, columns and digest, read once for all the schedules on it."""

    def __init__(self, problem: Any) -> None:
        self.matrix = pcm = _matrix(problem)
        self.shape, ptr, ind = (pcm.check_count, pcm.bit_count), list(pcm.csr_ptr), list(pcm.csr_ind)
        self.digest = _digest((*self.shape, ptr, ind))
        self.ptr, self.ind = np.asarray(ptr, dtype=np.int64), np.asarray(ind, dtype=np.int64)


def _graph(problem: Any) -> _Graph:
    return problem if isinstance(problem, _Graph) else _Graph(problem)


@dataclass(frozen=True, init=False)
class AxisScheduleSpec:
    """Order in which BP visits the checks or columns of a matrix, with optional layers.

    Each check or column appears exactly once, and layers cannot be empty. Conflicting nodes within a layer run
    sequentially in the given order.

    Parameters
    ----------
    problem : PCM or array_like
        The matrix that the decoder uses. For a ``Vibe`` sector, use :meth:`from_sector` because its matrix
        differs from the circuit matrix.
    axis : {'horizontal', 'vertical'}, default 'horizontal'
        Check rows (horizontal) or bit columns (vertical).
    order : sequence of int, optional
        Permutation of the axis. Pass either ``order`` or ``layers``.
    layers : sequence of sequence of int, optional
        Disjoint groups covering every node once. Requires ``layer_order``.
    layer_order : sequence of int, optional
        Order in which ``layers`` run per iteration, as layer indices.
    strict_independence : bool, default False
        Reject layers with conflicting nodes (checks sharing a column, or columns sharing a check).

    Attributes
    ----------
    order : tuple of int
        The nodes in the order of their updates.
    waves : tuple of tuple of int
        Execution steps whose nodes can update together with the same result.
    matrix_shape : tuple of int
        Checks and columns of the matrix.
    node_degrees : tuple of int
        Degree (non-zero count) of each node.
    generation : tuple or None
        How :meth:`generated` or :meth:`coloured` made the order.
    graph_fingerprint, fingerprint, provenance_fingerprint : str
        Digests of the matrix, of the matrix with the order, and of both with ``generation``.
    """
    axis: str
    order: tuple[int, ...]
    layers: tuple[tuple[int, ...], ...] | None
    layer_order: tuple[int, ...] | None
    strict_independence: bool
    graph_fingerprint: str
    fingerprint: str
    waves: tuple[tuple[int, ...], ...]
    generation: tuple[Any, ...] | None
    provenance_fingerprint: str
    matrix_shape: tuple[int, int]
    node_degrees: tuple[int, ...]

    def __init__(self, problem: PCM | ArrayLike, *, axis: Axis = "horizontal",
                 order: Iterable[int] | None = None,
                 layers: Iterable[Iterable[int]] | None = None,
                 layer_order: Iterable[int] | None = None,
                 strict_independence: bool = False) -> None:
        axis = axis_word(axis)
        if axis not in ("horizontal", "vertical"):
            raise ValueError("axis must be horizontal or vertical")
        if (order is None) == (layers is None):
            raise ValueError("choose exactly one schedule source: order or layers")
        if not isinstance(strict_independence, (bool, np.bool_)):
            raise ValueError("strict_independence must be boolean")
        graph = _graph(problem)
        size = graph.shape[axis == "vertical"]
        rows = np.repeat(np.arange(graph.shape[0]), np.diff(graph.ptr))
        nodes, others = (rows, graph.ind) if axis == "horizontal" else (graph.ind, rows)
        blocks: tuple[tuple[int, ...], ...] | None = None
        permutation: tuple[int, ...] | None = None
        if layers is None:
            if layer_order is not None:
                raise ValueError("layer_order requires layers")
            resolved = _permutation(cast(Iterable[int], order), size, "order")
        else:
            blocks = tuple(_ints(block, "layers") for block in layers)
            if any(not block for block in blocks):
                raise ValueError("layers must not contain empty blocks")
            _permutation((node for block in blocks for node in block), size, "layers")
            if layer_order is None:
                raise ValueError("explicit layers require layer_order")
            permutation = _permutation(layer_order, len(blocks), "layer_order")
            resolved = tuple(node for index in permutation for node in blocks[index])
            if strict_independence:
                layer = np.empty(size, dtype=np.int64)
                for index, block in enumerate(blocks):
                    layer[list(block)] = index
                touched = np.sort(layer[nodes] * sum(graph.shape) + others)
                if (touched[1:] == touched[:-1]).any():  # two nodes of a layer share a neighbour
                    raise ValueError("layers violate strict independence")
        graph_id = graph.digest
        degrees = tuple(np.bincount(nodes, minlength=size).tolist())
        values = dict(axis=axis, order=resolved, layers=blocks, layer_order=permutation,
                      strict_independence=bool(strict_independence),
                      graph_fingerprint=graph_id, generation=None,
                      provenance_fingerprint=_digest((graph_id, axis, resolved, None)),
                      fingerprint=_digest((graph_id, axis, resolved)),
                      waves=tuple(map(tuple, _core._axis_waves(graph.matrix, resolved, _horizontal(axis)))),
                      matrix_shape=graph.shape, node_degrees=degrees)
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_sector(cls, decoder: Any, sector: int, *, path: int = 0,
                    window: int | None = None) -> AxisScheduleSpec:
        """Read the order of one path in a decoder that ``Vibe`` built for a circuit.

        Parameters
        ----------
        decoder : object
            Sector-passing decoder.
        sector : {0, 1}
            Sector index to read.
        path : int, default 0
            Zero-based path index.
        window : int, optional
            Zero-based window index, required for windowed decoders.

        Returns
        -------
        AxisScheduleSpec
            Schedule on that sector's matrix, with ``layers`` and
            ``layer_order`` set when layered.

        Raises
        ------
        ValueError
            If the indices do not identify a path, or the path updates all checks at once.
        """
        from ._decoders.plan_decoder import _sector_path
        from .window import _integer

        owner, path = _sector_path(decoder, path, window, "from_sector")
        sector = _integer(sector, "sector")
        if sector > 1:
            raise ValueError("sector must be 0 or 1")
        order = owner.path_order(path, sector).tolist()
        options = owner._public_options
        axis = options["axes"][path] if isinstance(options["axes"], list) else options["axes"]
        if axis == "flooding":
            raise ValueError("a flooding iteration has no serial order")
        matrix = owner.model._sector_matrix(sector, rewritten=True, format="pcm")
        if not options["layered"]:
            return cls(matrix, axis=axis, order=order)
        strategy = _colouring_spec(options["_layered_colouring"])
        rows = axis == "horizontal"
        lanes = (rows and strategy == _core.SerialEnsembleColouring.Auto
                 and owner.model._source.get("kind") != "window")  # as prepare_sector_orders
        balance = "lanes" if lanes else "none"
        groups = tuple(map(tuple, _core._axis_colouring(matrix, rows, balance, strategy)))
        first = {group[0]: i for i, group in enumerate(groups)}
        spec = cls(matrix, axis=axis, layers=groups, layer_order=(first[u] for u in order if u in first),
                   strict_independence=True)
        if spec.order != tuple(order):
            raise RuntimeError("sector path order disagrees with the local colouring")
        return spec

    @classmethod
    def generated(cls, problem: PCM | ArrayLike, *, count: int, seed: int, axis: Axis = "horizontal",
                  stream: int = 0, layered: bool = False, balance: str = "none",
                  colouring: str = "Auto") -> tuple[AxisScheduleSpec, ...]:
        """Generate ``count`` path schedules. A smaller ``count`` returns the same leading schedules.

        Parameters
        ----------
        problem : PCM or array_like
            The matrix that the decoder uses.
        count : int
            Positive number of schedules.
        seed : int
            Integer seed from 0 to 2**64 - 1.
        axis : {'horizontal', 'vertical'}, default 'horizontal'
            Order checks (horizontal) or columns (vertical).
        stream : int, default 0
            Change this to draw distinct schedules from the same seed.
        layered : bool, default False
            Permute the layers of :func:`ldpc.utils.colouring` instead of the nodes.
        balance : {'none', 'nodes', 'degree'}, default 'none'
            As in :func:`ldpc.utils.colouring`.
        colouring : str, default 'Auto'
            The ``strategy`` of :func:`ldpc.utils.colouring`.

        Returns
        -------
        tuple of AxisScheduleSpec
            One schedule per order. ``generation`` holds the arguments.
        """
        count, stream = _ints((count, stream), "generation")
        number = whole_number(seed)
        if number is None or not 0 <= number < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if not isinstance(layered, (bool, np.bool_)):
            raise ValueError("layered must be boolean")
        if count == 0:
            raise ValueError(f"count must be positive; got {count!r}")
        axis = axis_word(axis)
        if axis not in ("horizontal", "vertical"):
            raise ValueError("axis must be horizontal or vertical")
        strategy = _colouring_spec(colouring)
        graph: Any = _Graph(problem)
        orders = _core._axis_path_orders(graph.matrix, count, number,
                                         stream, axis == "horizontal", layered, balance, strategy)
        result = tuple(cls(graph, axis=axis, order=order) for order in orders)
        for path, spec in enumerate(result):
            # The eighth field is a fixed 0, a slot of every provenance fingerprint.
            generation = ("axis_orders", number, stream, path, bool(layered), balance, strategy.name, 0)
            object.__setattr__(spec, "generation", generation)
            object.__setattr__(spec, "provenance_fingerprint", _digest((spec.fingerprint, generation)))
        return result

    @classmethod
    def coloured(cls, problem: PCM | ArrayLike, *, axis: Axis = "horizontal",
                 strategy: str = "Auto", balance: str = "none") -> AxisScheduleSpec:
        """Return the layers of :func:`ldpc.utils.colouring` as a schedule.

        Parameters
        ----------
        problem : PCM or array_like, shape (checks, columns)
            The matrix to colour.
        axis : {'horizontal', 'vertical'}, default 'horizontal'
            Groups contain checks on the horizontal axis and columns on the
            vertical axis.
        strategy : str, default 'Auto'
            As in :func:`ldpc.utils.colouring`.
        balance : {'none', 'nodes', 'degree'}, default 'none'
            As in :func:`ldpc.utils.colouring`. Balancing can change
            the corrections and is not always faster.

        Returns
        -------
        AxisScheduleSpec
            Conflict-free layers ordered by colour index.

        Notes
        -----
        Node indices apply only to this matrix.
        """
        from .utils import colouring
        problem = _matrix(problem)
        groups = colouring(problem, axis=axis, balance=balance, strategy=strategy)
        spec = cls(problem, axis=axis, layers=groups, layer_order=range(len(groups)),
                   strict_independence=True)
        generation = ("colouring", _colouring_spec(strategy).name, 0, balance)  # 0: a fixed slot of the fingerprint
        object.__setattr__(spec, "generation", generation)
        object.__setattr__(spec, "provenance_fingerprint", _digest((spec.fingerprint, generation)))
        return spec

    def _geometry(self) -> dict[str, Any]:
        # Counts describe the supplied/generated layers in layer_order. Native
        # dependency waves are reported separately.
        groups: list[tuple[int, ...]] | None = None
        boundaries: list[int] | None = None
        if self.layers is not None and self.layer_order is not None:
            groups = [self.layers[i] for i in self.layer_order]
            boundaries = [0]
            for group in groups:
                boundaries.append(boundaries[-1] + len(group))
        return dict(matrix_shape=list(self.matrix_shape), node_degrees=list(self.node_degrees),
                    layer_boundaries=boundaries,
                    layer_edge_counts=None if groups is None else
                        [sum(self.node_degrees[i] for i in group) for group in groups],
                    layer_work=None if groups is None else
                        [sum(max(1, self.node_degrees[i]) for i in group) for group in groups],
                    layer_max_degree=None if groups is None else
                        [max((self.node_degrees[i] for i in group), default=0) for group in groups],
                    wave_edge_counts=[sum(self.node_degrees[i] for i in wave) for wave in self.waves],
                    wave_work=[sum(max(1, self.node_degrees[i]) for i in wave) for wave in self.waves],
                    wave_max_degree=[max((self.node_degrees[i] for i in wave), default=0)
                                     for wave in self.waves],
                    total_edges=sum(self.node_degrees),
                    total_work=sum(max(1, degree) for degree in self.node_degrees))

    def describe(self) -> str:
        """Return a text summary of the layers and execution waves.

        Returns
        -------
        str
            One line per layer and dependency ``wave`` listing its nodes,
            non-zero count (``edges``) and ``work`` (sum of max(1, degree)).
        """
        geometry = self._geometry()
        noun = "checks" if self.axis == "horizontal" else "columns"
        lines = [f"{self.axis}: {len(self.order)} matrix-local {noun}; "
                 f"{geometry['total_edges']} edges; {geometry['total_work']} work (max(1, degree))"]
        generation = self._json_generation()
        if generation is not None:
            lines.append("generation: " + ", ".join(
                f"{key}={value}" for key, value in generation.items()))
        if self.layers is None or self.layer_order is None:
            lines.append(f"explicit order: {list(self.order)}; no layer partition")
        else:
            for position, layer in enumerate(self.layer_order):
                lines.append(f"layer {layer}: {list(self.layers[layer])}; "
                             f"edges={geometry['layer_edge_counts'][position]}, "
                             f"work={geometry['layer_work'][position]}, "
                             f"max_degree={geometry['layer_max_degree'][position]}")
        lines.append("dependency waves:")
        for index, wave in enumerate(self.waves):
            lines.append(f"wave {index}: {list(wave)}; edges={geometry['wave_edge_counts'][index]}, "
                         f"work={geometry['wave_work'][index]}, "
                         f"max_degree={geometry['wave_max_degree'][index]}")
        return "\n".join(lines)

    def _json_generation(self) -> dict[str, Any] | None:
        if self.generation is None:
            return None
        if self.generation[0] == "colouring":
            _, strategy, seed, balance = self.generation
            return dict(kind="colouring", strategy=strategy,
                        colouring_seed=seed, balance=balance)
        _, seed, stream, path, layered, balance, strategy, colour_seed = self.generation
        return dict(kind="axis_orders", seed=seed, stream=stream, path=path,
                    layered=layered, balance=balance, strategy=strategy,
                    colouring_seed=colour_seed)

    def _json_record(self) -> dict[str, Any]:
        return dict(schema="ldpc.axis_schedule", version=1, coordinates="matrix-local",
                    axis=self.axis, order=list(self.order),
                    layers=None if self.layers is None else [list(x) for x in self.layers],
                    layer_order=None if self.layer_order is None else list(self.layer_order),
                    strict_independence=self.strict_independence,
                    graph_fingerprint=self.graph_fingerprint, fingerprint=self.fingerprint,
                    provenance_fingerprint=self.provenance_fingerprint,
                    generation=self._json_generation(),
                    waves=[list(x) for x in self.waves], **self._geometry())

    def to_json(self) -> str:
        """Serialise the schedule to a JSON string for :meth:`from_json`.

        Returns
        -------
        str
            JSON text with the order, layers, waves, sizes, and matrix and
            order digests.
        """
        return json.dumps(self._json_record(), allow_nan=False, sort_keys=True, indent=2) + "\n"

    @classmethod
    def from_json(cls, problem: PCM | ArrayLike, text: str) -> AxisScheduleSpec:
        """Read a schedule that :meth:`to_json` wrote.

        Parameters
        ----------
        problem : PCM or array_like
            The matrix that the schedule was made for.
        text : str
            The text of :meth:`to_json`.

        Returns
        -------
        AxisScheduleSpec

        Raises
        ------
        ValueError
            If the matrix differs or the JSON text was modified.
        """
        def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError(f"duplicate schedule JSON field: {key}")
                result[key] = value
            return result

        def invalid_constant(value: str) -> NoReturn:
            raise ValueError(f"non-finite schedule JSON value: {value}")

        record = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
        if (not isinstance(record, dict) or record.get("schema") != "ldpc.axis_schedule"
                or type(record.get("version")) is not int or record["version"] != 1):
            raise ValueError("unsupported schedule JSON schema/version")
        graph: Any = _Graph(problem)
        if record.get("graph_fingerprint") != graph.digest:
            raise ValueError("the schedule belongs to another matrix (its identity differs)")
        try:
            spec = cls(graph, axis=record["axis"],
                       order=record["order"] if record["layers"] is None else None,
                       layers=record["layers"], layer_order=record["layer_order"],
                       strict_independence=record["strict_independence"])
            generation = record["generation"]
            if generation is not None:
                if not isinstance(generation, dict):
                    raise ValueError(f"generation must be an object or null; got {generation!r}")
                strategy, balance = generation["strategy"], generation["balance"]
                colour_seed = generation["colouring_seed"]
                _colouring_spec(strategy)
                if colour_seed != 0 or type(colour_seed) is not int:  # a recorded field; no strategy reads a seed, so it is 0
                    raise ValueError("generation colouring_seed must be 0")
                if generation["kind"] == "colouring":
                    if spec.layers is None or not spec.strict_independence:
                        raise ValueError("colouring requires independent layers")
                    generation = ("colouring", strategy, colour_seed, balance)
                elif generation["kind"] == "axis_orders":
                    seed, stream, path = generation["seed"], generation["stream"], generation["path"]
                    layered = generation["layered"]
                    if type(seed) is not int or not 0 <= seed < 2**64:
                        raise ValueError("seed must be an unsigned 64-bit integer")
                    _ints((stream, path), "generation")
                    if type(layered) is not bool or spec.layers is not None:
                        raise ValueError("invalid axis_orders provenance")
                    generation = ("axis_orders", seed, stream, path, layered, balance, strategy, colour_seed)
                else:
                    raise ValueError("generation kind must be 'colouring' or 'axis_orders'; "
                                     f"got {generation['kind']!r}")
                if balance not in ("none", "nodes", "degree"):
                    raise ValueError("unknown layer balance")
                object.__setattr__(spec, "generation", generation)
                object.__setattr__(spec, "provenance_fingerprint", _digest((spec.fingerprint, generation)))
        except (KeyError, TypeError) as error:
            raise ValueError("invalid schedule JSON fields") from error
        # Canonical JSON comparison also distinguishes booleans from integers
        # and integers from floats in derived fields; Python equality does not.
        canonical = lambda value: json.dumps(value, allow_nan=False, sort_keys=True)
        if canonical(record) != canonical(spec._json_record()):
            raise ValueError("schedule JSON fields or derived metadata differ")
        return spec

    def inspect(self) -> dict[str, Any]:
        """Return the schedule as arrays. Modifying them does not affect the schedule.

        Returns
        -------
        dict
            ``order`` and ``layer_order`` as ``int32`` arrays, and ``layers``
            and ``waves`` as lists of ``int32`` arrays. ``layers`` and
            ``layer_order`` are None when unlayered. Other entries hold
            fingerprints, sizes and ``generation`` (tuple or None).
        """
        return dict(axis=self.axis, order=np.array(self.order, dtype=np.int32),
                    layers=None if self.layers is None else [np.array(x, dtype=np.int32) for x in self.layers],
                    layer_order=None if self.layer_order is None else np.array(self.layer_order, dtype=np.int32),
                    waves=[np.array(x, dtype=np.int32) for x in self.waves],
                    graph_fingerprint=self.graph_fingerprint, fingerprint=self.fingerprint,
                    generation=self.generation, provenance_fingerprint=self.provenance_fingerprint,
                    **self._geometry())


AxisScheduleSpec.__init__.__doc__ = AxisScheduleSpec.__doc__
