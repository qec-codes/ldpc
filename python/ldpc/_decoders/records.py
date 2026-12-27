"""Record constructor keywords for ``configuration()`` and attach the route and a note to ``explain()``.

A record holds the keywords as plain data, without the problem. ``load_configuration`` loads a record.
"""

from __future__ import annotations

import copy
import enum
import hashlib
import json
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator

import numpy as np

from . import composed as _composed, problems as _problems

_EXPLAIN_NOTE: ContextVar[str | None] = ContextVar("ldpc_explain_note", default=None)
_RECORDING: ContextVar[bool] = ContextVar("ldpc_recording", default=False)
_EXPLAIN_ROUTE: ContextVar[str | None] = ContextVar("ldpc_explain_route", default=None)
#: ``explain()['route']`` of a single class's two routes on a circuit or a detector error model, and of ``Vibe``'s
#: matrix ensemble on a matrix.
WHOLE_MATRIX_ROUTE = "the whole detector error model as one matrix"
SECTOR_PASSING_ROUTE = "sector passing"
MATRIX_ROUTE = "the matrix as given"
#: ``explain()['route']`` by the ``source`` of ``explain_route``.
MATRIX_ROUTES = {"matrix": MATRIX_ROUTE, **dict.fromkeys(_problems.MODEL_KINDS, WHOLE_MATRIX_ROUTE)}


@contextmanager
def recording() -> Iterator[None]:
    """Mark decoders built in this block so they can store a ``Vibe`` configuration record."""
    token = _RECORDING.set(True)
    try:
        yield
    finally:
        _RECORDING.reset(token)


@contextmanager
def explain_route(source: str | None) -> Iterator[None]:
    """Tag matrix decoders built in this block with ``source`` from ``MATRIX_ROUTES``. ``explain()`` then reports the
    route, and ``update_channel_probs`` enforces the checks for ``source``."""
    token = _EXPLAIN_ROUTE.set(source)
    try:
        yield
    finally:
        _EXPLAIN_ROUTE.reset(token)


@contextmanager
def explain_note(note: str | None) -> Iterator[None]:
    """Attach ``note`` as ``explain()['note']`` to decoders built in this block."""
    token = _EXPLAIN_NOTE.set(note)
    try:
        yield
    finally:
        _EXPLAIN_NOTE.reset(token)


@lru_cache(maxsize=None)
def _noted_class(native: Any, note: str | None, source: str | None = None) -> Any:
    """Return a subclass of ``native`` that adds ``configuration()`` and enriches ``explain()``.

    ``explain()`` adds ``'note'`` from ``note`` and ``'route'`` from ``source`` when either is not ``None``.
    Decoding still uses the native methods. Native instances accept no Python attributes, so ``Vibe`` uses this
    subclass to store construction keywords. For CUDA classes without ``explain()``, the subclass provides one from
    the resolved options with the same arguments and checks as on the CPU."""
    from . import resolve as _resolve

    extra = {key: value for key, value in (("note", note), ("route", MATRIX_ROUTES.get(source)))
             if value is not None}
    described = extra or not hasattr(native, "explain") or hasattr(native, "_failure_aggregation_policy")

    class Noted(native):
        # Standalone native owners keep just their keywords. They do not
        # retain the caller's matrix or accept arbitrary new attributes.
        if not extra:
            __slots__ = ("_construction", "_vibe_configuration", "_vibe_resolved")
        if described and hasattr(native, "explain"):  # one that only carries the record leaves explain() as it is
            def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]:
                result = dict(super().explain(shots, entry_point=entry_point, num_threads=num_threads), **extra)
                if hasattr(self, "_failure_aggregation_policy"):
                    result["failure_aggregation_policy"] = self._failure_aggregation_policy
                return result
        elif described:
            def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]:
                if entry_point not in ("batch", "single"):
                    raise ValueError("entry_point must be batch or single")
                if entry_point == "single" and shots != 1:
                    raise ValueError("single entry_point requires shots=1")
                if shots < 0:
                    raise ValueError("shots must be non-negative")
                if num_threads < 0:
                    raise ValueError("num_threads must be non-negative")
                result = dict(self._resolved_configuration, **extra)
                if hasattr(self, "_failure_aggregation_policy"):
                    result["failure_aggregation_policy"] = self._failure_aggregation_policy
                return result

    if hasattr(native, "update_channel_probs") and hasattr(native, "bit_count"):  # a decoder of a matrix
        def update_channel_probs(self, channel_probs: Any) -> None:
            """Change the error probability of every fault.

            The decoder then decodes as a new one with these probabilities and the same ``fractional_bits``. A number
            that ``fractional_bits='auto'`` chose stays: build the decoder again if the probabilities change a lot.

            Parameters
            ----------
            channel_probs : float or array_like of float, shape (bit_count,)
                One probability from 0 to 1 for each column of the matrix, or one for all.

            Raises
            ------
            ValueError
                For a probability outside 0 to 1, NaN or a value of another shape, and for one above 1/2 where the
                decoder was built on a circuit, a detector error model or a ``SectorModel``. The decoder stays as it was.
            """
            priors = _resolve.per_bit_prior("update_channel_probs", "channel_probs", channel_probs, self,
                                            "to update_llrs()")
            if len(priors) != self.bit_count:
                raise ValueError("update_channel_probs: channel_probs takes one probability for each of the "
                                 f"{self.bit_count} columns of the matrix; got {len(priors)}")
            _problems.refuse_shifted_update(source, priors)
            native.update_channel_probs(self, priors)

        update_channel_probs.__qualname__ = f"{native.__name__}.update_channel_probs"
        Noted.update_channel_probs = update_channel_probs

    Noted.__name__ = Noted.__qualname__ = native.__name__
    Noted.__module__ = native.__module__  # repr() and type() read as the class the decoder stands for
    Noted.__doc__ = native.__doc__  # and help() and an editor's hover show its documentation
    if described:
        Noted.explain.__qualname__ = f"{native.__name__}.explain"  # a bound method's repr names no helper class
        Noted.explain.__doc__ = ((getattr(getattr(native, "explain", None), "__doc__", None)
                                  or "Describe the prepared route for a call shape.")
                                 + "\n\nThis decoder's record also carries ``route`` and, in special cases, "
                                   "``note``.\n")
    Noted.configuration = _configuration  # a plain function, so its repr and a traceback name no helper class
    return Noted


#: Configurations omit the problem. Supply matrix priors and observables when loading.
_PROBLEM_KEYWORDS = _composed.PROBLEM_FIELDS


class _Unrecordable:
    """Defer reporting a non-serialisable keyword until ``configuration()`` is called."""

    def __init__(self, value: Any) -> None:
        self.kind = type(value).__name__


def _plain(value: Any) -> Any:
    """Convert ``value`` to plain JSON data, mapping enums to names (or axis strings) and arrays or tuples to
    lists."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("a non-finite float")
        return value
    if isinstance(value, enum.Enum):
        from .resolve import AXIS_WORDS

        words = {member: word for word, member in AXIS_WORDS.items()}
        return words.get(value.name, value.name) if type(value).__name__ == "SerialEnsembleAxis" else value.name
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _plain(item) for key, item in value.items()}
    raise TypeError(type(value).__name__)


def split_entry(partition: Any) -> str:
    """Format a partition for a record. Callables use their qualified name (``partition._rule_name``), and labels use
    the SHA-256 of one byte per detector in detector order. Also used for Sinter records."""
    if callable(partition):
        from .._sector.partition import _rule_name

        return f"rule:{_rule_name(partition)}"
    labels = getattr(partition, "labels", partition)  # a _DetectorPartition's
    if isinstance(labels, Mapping):
        labels = [labels[detector] for detector in sorted(labels)]
    return "sha256:" + hashlib.sha256(np.asarray(labels, dtype=np.uint8).tobytes()).hexdigest()


def _record_of(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-ready copy of ``snapshot``, raising ``ValueError`` for any non-serialisable keyword."""
    for key, value in snapshot.items():
        if isinstance(value, _Unrecordable):
            raise ValueError(f"{snapshot.get('decoder_class', 'Vibe')}: {key}= holds a {value.kind}, which is not plain data, so this decoder's "
                             f"configuration cannot be recorded as JSON")
    return copy.deepcopy(dict(snapshot))


def refuse_named_split(before: str, call: str, keywords: Mapping[str, Any], names: tuple[str, ...]) -> None:
    """Reject records that store a partition as a digest or function name (``split_entry``). Prefix the error with
    ``before`` and tell the caller to pass the partition to ``call``."""
    for key in names:
        named = keywords.get(key)
        if isinstance(named, str) and named.startswith(("sha256:", "rule:")):
            by = "a digest" if named.startswith("sha256:") else "a function name"
            raise ValueError(f"{before}the record names its {key}= by {by} ({named!r}), which does not hold the split: "
                             f"pass {key}= to {call}")


def _configuration(decoder: Any) -> dict[str, Any]:
    """Return the construction keywords as plain data, excluding the problem and its priors.

    Raises
    ------
    ValueError
        If the decoder has no construction record or a keyword cannot be written as plain data.
    """
    snapshot = getattr(decoder, "_vibe_configuration", getattr(decoder, "_construction", None))
    if snapshot is None:
        raise ValueError(f"{type(decoder).__name__} was not built by Vibe, so it records no Vibe keywords")
    return _record_of(snapshot)


#: The entries a Sinter record or a registry's metadata adds to the keywords: the decoder's name, its family's name
#: and the alias it is filed under.
_RECORD_ENTRIES = ("decoder", "decoder_family", "profile")

#: The keywords of a Sinter record that ``Vibe`` does not take: ``SinterDecoder``'s transport, with that of its matrix
#: routes.
_SINTER_KEYWORDS = ("num_threads", "_max_batch_shots", "_merge_duplicate_mechanisms", "_process_count",
                    "_total_budget_bytes")


def load_configuration(configuration: Any, *, sinter: bool = False) -> tuple[dict[str, Any], str | None]:
    """Load configuration keywords from a dict or JSON file path, and return them with any decoder name declared by
    Sinter or registry metadata."""
    if isinstance(configuration, (str, os.PathLike)):
        with open(configuration, encoding="utf-8") as stream:
            configuration = json.load(stream)
    if not isinstance(configuration, Mapping) or not all(isinstance(key, str) for key in configuration):
        raise TypeError("a configuration is a dict of keyword names, or the path of a JSON file that holds one; "
                        f"got {type(configuration).__name__}")
    declared = configuration.get("decoder_family", configuration.get("decoder", configuration.get("decoder_class")))
    vibe = isinstance(declared, str) and (declared == "Vibe" or declared.startswith("ldpc_vibe"))
    if declared is not None and not vibe and not (sinter and "decoder_class" in configuration):
        raise ValueError(f"the record is for the decoder {declared!r}, not for Vibe: it holds that decoder's keywords, "
                         f"and a Vibe record is what Vibe's configuration() and SinterDecoder(Vibe, ...) give")
    return {key: value for key, value in configuration.items() if key not in _RECORD_ENTRIES}, declared
