"""A split of the detectors into two sectors: its labels, and what gave them."""

from __future__ import annotations

import dataclasses
import functools
import inspect
from typing import Any, Mapping

import numpy as np


def _binary_array(value: Any, name: str, ndim: int) -> np.ndarray:
    """Validate before converting: a cast must never turn 256 or 0.5 into 0."""
    array = np.asarray(value)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional binary array")
    if array.dtype.kind not in "buif" or not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} entries must be binary (0 or 1)")
    return np.ascontiguousarray(array, dtype=np.uint8)


#: The schemas ``'auto'`` reads, in the order it reads them.
AUTO_SCHEMAS: tuple[str, ...] = ("css_frames_v1", "basis_coordinate_v1", "stim_rotated_v1", "measurement_basis_v1",
                                 "detecting_regions_v1")


def _check_rule(rule: Any, before: str = "") -> None:
    """Refuse a partition function that does not take a detector's id and its coordinates; ``before`` opens the
    sentence."""
    try:
        inspect.signature(rule).bind(0, ())
    except TypeError:
        raise TypeError(f"{before}partition: a function of a detector's id and its coordinates, "
                        "partition(detector, coordinates) -> 0 or 1, cannot be called with those two "
                        "arguments") from None
    except ValueError:
        pass  # no signature to read (a builtin): the call itself says


def _rule_name(rule: Any) -> str:
    """The name of a partition rule, with bound arguments and instance state left out."""
    while isinstance(rule, functools.partial):
        rule = rule.func
    if not hasattr(rule, "__qualname__"):
        rule = type(rule)
    return f"{getattr(rule, '__module__', '?')}.{rule.__qualname__}"


def _partition_readback(partition: _DetectorPartition) -> dict[str, Any]:
    """A split's read-back in ``explain()``: the schema that decided it and each schema's outcome."""
    return {"schema": partition.schema, "evidence": dict(partition.evidence)}


class _Unclassified(ValueError):
    """``'auto'`` found no schema that classifies the detectors: the one refusal a caller answers with a split of its
    own (``partition=``). ``tried`` names the schemas ``'auto'`` read."""

    tried = AUTO_SCHEMAS


@dataclasses.dataclass(frozen=True)
class _DetectorPartition:
    """A validated two-way detector partition.

    Attributes
    ----------
    labels : numpy.ndarray
        ``uint8`` per detector, its sector: 0 or 1 (for the built-in schemas,
        0 holds the X-check detectors).
    schema : str
        The schema that produced the labels (``'auto'`` names the agreeing
        schemas in ``evidence``); a model's custom split reads ``'explicit'``
        (labels) or ``'rule'`` (a rule on the coordinates), and the split the
        routes found where no schema classifies a circuit
        ``'automatic_split'`` (:func:`find_partition`).
    evidence : dict
        Per-schema outcome: ``'decides; ...'`` (``css_frames_v1`` under
        ``'auto'``, with where the sector numbers come from), ``'agreed'``,
        ``'agreed (single sector)'``, ``'single sector'`` (a reading that
        carries no basis), ``'skipped: ...'``, ``'set aside: ...'``
        (``detecting_regions_v1`` where it alone differs from
        ``css_frames_v1``), ``'taken as given'``; a rule's qualified name
        under ``'rule'``, and under ``'automatic_split'`` how the split was
        found, with the schemas' refusal under ``'auto'``.
    """

    labels: np.ndarray
    schema: str
    evidence: Mapping[str, str]

    def __post_init__(self) -> None:
        labels = _binary_array(self.labels, "partition labels", 1).copy()
        labels.flags.writeable = False
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "evidence", dict(self.evidence))

    @property
    def counts(self) -> tuple[int, int]:
        ones = int(np.count_nonzero(self.labels))
        return self.labels.size - ones, ones


# Each constructor documents itself with its class docstring (one source).
_DetectorPartition.__init__.__doc__ = _DetectorPartition.__doc__
