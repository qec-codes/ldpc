"""The sector-passing decoder of a problem whose observables sit on both sectors, each of them on one.

``Vibe``'s recipe with no sector keyword named but :data:`PLAIN_KEYWORDS` deals its paths to two halves. A half is the
sector-passing decoder of the same parents with the observables of one sector: it runs the one-sided recipe and proves
that sector. The two rows of predictions XOR to the answer, so a shot converged where both halves proved. The native
pair (``sector_halves.hpp``) runs both halves' paths on one team where it has a worker for each.

A problem with an observable that needs both sectors or an error above probability 1/2 (a half's hard paths refuse it),
a window, CUDA, a value for each path and any named sector keyword outside ``PLAIN_KEYWORDS`` (``passes`` and
``prior_policy`` among them) keep the recipe's joint form, whose every path proves the whole syndrome.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .. import _core  # type: ignore
from .._decoders import quantization as _quantization
from .._runtime import path_capacity as _path_capacity
from .decoder import SECTOR_ROUTES, _SectorDecoder
from .model import SectorModel

#: Sector keywords that a call may name beside the halves: the passes' iteration limits, the scale of the messages, an
#: integer store's fraction, the strength of the hard paths and the default member cutoff (``SinterDecoder`` names it on
#: every task).
PLAIN_KEYWORDS = frozenset({"max_iterations", "iterations_per_pass", "min_sum_normalization", "fractional_bits",
                            "hard_reweight_weight", "member_cutoff"})

#: What the halves add to ``explain()`` as ``note``.
NOTE = ("sector passing: both sectors carry observables and each observable needs only one of them, so half of the paths "
        "decode each sector's observables")


def observable_sectors(model: SectorModel, size: int, options: Mapping[str, Any]) -> list[int] | None:
    """Each observable's sector where ``size`` paths decode ``model`` as halves; ``None`` where they run jointly."""
    from .. import recommended
    from .._decoders import problems as _problems

    if (size < recommended._SECTOR_HALVES["paths"] or not set(options) <= PLAIN_KEYWORDS
            or options.get("member_cutoff", "complete_round") != "complete_round"
            or min(model.partition.counts) == 0 or _problems.model_has_signed_priors(model)
            or not _problems.observables_split(model)):
        return None
    sectors = [int(sector) for sector in model._native.observable_sectors]
    return None if -1 in sectors else sectors


def half_models(model: SectorModel, sectors: list[int]) -> list[SectorModel]:
    """``model``'s parents and partition twice, half ``h`` with the observables of sector ``h`` alone (every observable
    keeps its index)."""
    return [model._with_parents(
        [dataclasses.replace(record, observables=tuple(o for o in record.observables if sectors[o] == half))
         for record in model.parents]) for half in (0, 1)]


class _SectorHalvesDecoder(_SectorDecoder):
    """The decoder ``ldpc.Vibe`` returns where both sectors carry observables: half of the paths decode each sector's.

    Do not construct it directly. The first ``(ensemble_size + 1) // 2`` paths decode the
    observables of sector 0 and the others those of sector 1, each half as ``Vibe`` decodes a problem that carries only
    its observables, at the half's path count. The halves share no state.

    ``decode`` and ``batch_decode`` return the predictions of every observable. ``converged`` is true where both halves
    solve their sector, and a shot's route is the later of its halves' in the order of ``SECTOR_ROUTES``.
    ``decode_correction`` and ``batch_decode_correction`` join the halves' two corrections into one, with these flips where it
    converged.

    One shot runs both halves at once where there is a thread for every path, and one half after the other
    elsewhere, as a batch does; the predictions are the same.

    The paths are numbered through both halves, sector 0's first (``pass_plan(path)``, ``path_order(path, sector)``, the
    lists in ``explain()['options']``). ``counters`` sums the halves' work and counts every shot once. ``last_result`` gives
    ``cost``, ``path`` and ``cycle`` as pairs, sector 0's half first.
    """

    def __init__(self, model: SectorModel, sectors: list[int], build: Callable[[int, SectorModel], _SectorDecoder]):
        # Construction warnings name the whole decoder once: the halves hold the same parents, hence the same stores.
        models = half_models(model, sectors)
        with _path_capacity.collecting():
            first = build(0, models[0])
            with _quantization.suppressed():
                second = build(1, models[1])
        self._halves = (first, second)
        self._sectors = tuple(sectors)
        self._model = model
        self._precision, self._fractional_bits = first._precision, first._fractional_bits
        self._precision_note = first._precision_note
        self._observed, self._logical_calls_only = True, False
        owner = _core._SectorHalvesF64 if isinstance(first._native, _core._SectorDecoderF64) else _core._SectorHalvesF32
        self._native = owner(first._native, second._native)
        self._bind_rows()
        _path_capacity.emit(_path_capacity.record_of(self), owner="Vibe")

    def _compiled_model(self) -> Any:
        return self._halves[0]._compiled_model()

    def _llr_writer(self, built: bool = False) -> Any:
        native, halves = self._native, self._halves

        def write(values: Any) -> None:
            native.update_llrs(values)
            for half in halves:
                half._model_behind = True

        return write

    def _half_of(self, path: int) -> tuple[_SectorDecoder, int]:
        """The half that runs ``path`` and the path's index there."""
        first, second = self._halves
        count = first.ensemble_size
        return (first, path) if path < count else (second, path - count)

    @property
    def quantization(self) -> dict[str, Any] | None:
        """The integer format in use, the same in both halves; None for floating point."""
        return self._halves[0].quantization

    @property
    def path_quantization(self) -> tuple[dict[str, Any] | None, ...]:
        """The integer format of each path, sector 0's half first; None for a path in floating point."""
        return self._halves[0].path_quantization + self._halves[1].path_quantization

    @property
    def ensemble_size(self) -> int:
        """Number of paths, both halves together."""
        return sum(half.ensemble_size for half in self._halves)

    @property
    def refinement(self) -> int:
        """How many groups of faults a cluster of the repair may swap."""
        return self._halves[0].refinement

    def _resolved_options(self) -> dict[str, Any]:
        """The halves' one recipe with the paths of both: the per-path lists run through sector 0's half first."""
        first, second = (half._resolved_options() for half in self._halves)
        joined = {key: value + second[key] for key, value in first.items()
                  if key.startswith("path_") and isinstance(value, list)}
        return dict(first, ensemble_size=self.ensemble_size, **joined)

    def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]:
        """Describe what a call would run, without decoding.

        ``shots`` is the number of shots of the call, ``entry_point`` ``'batch'`` or ``'single'`` (one shot), and
        ``num_threads`` its threads. ``print(decoder.explain()['description'])`` gives a summary to read.

        ``halves`` lists each half's ``sector``, ``observables`` and ``paths``. Every other entry describes the whole
        decoder: path and task counts cover both halves.
        """
        first, second = (half.explain(shots, entry_point, num_threads) for half in self._halves)
        result = dict(first, options=self._public_options)
        if entry_point == "batch" and self._native.batch_uses_single_route(first["shots"]):
            single = self._halves[0].explain(1, entry_point="single")
            result.update({key: single[key] for key in ("batch_route", "effective_executor", "effective_executor_reason",
                                                         "lane_width", "wave_layout")})
        for key in ("ensemble_size", "tasks_per_shot", "full_chunk_tasks", "tail_tasks"):
            result[key] = first[key] + second[key]
        policy, other = first["numerical_policy"], second["numerical_policy"]
        result["numerical_policy"] = {key: value + other[key] if isinstance(value, list)
                                      else value for key, value in policy.items()}
        result["path_capacity"] = dict(self._native.path_capacity)
        result["halves"] = [{"sector": h, "paths": half.ensemble_size,
                             "observables": [o for o, sector in enumerate(self._sectors) if sector == h]}
                            for h, half in enumerate(self._halves)]
        result["description"] = self._description(result, (first, second))
        return result

    def _description(self, execution: dict[str, Any], halves: tuple[dict[str, Any], ...]) -> str:
        """The two halves, each as the sector-passing decoder describes itself."""
        return "\n".join(
            f"half {entry['sector']}: {entry['paths']} paths decode observables {entry['observables']} through sector "
            f"{entry['sector']}\n{half['description']}" for entry, half in zip(execution['halves'], halves))

    @property
    def lane_width(self) -> int:
        return self._halves[0].lane_width

    @property
    def kernel_name(self) -> str:
        return self._halves[0].kernel_name

    @property
    def last_result(self) -> dict[str, Any]:
        """The last single-shot call: ``route`` and ``valid`` of the shot, ``cost``, ``path`` and ``cycle`` as pairs."""
        first, second = self._native.last_results
        return {"route": max(first["route"], second["route"], key=SECTOR_ROUTES.index),
                "valid": first["valid"] and second["valid"],
                **{key: (first[key], second[key]) for key in ("cost", "path", "cycle")}}

    @property
    def workspace_bytes(self) -> int:
        """Working memory of both halves in bytes."""
        return sum(half.workspace_bytes for half in self._halves)

    @property
    def worker_cap(self) -> int:
        return self._halves[0].worker_cap

    @property
    def terminal_pool_size(self) -> int:
        """Number of repairs that can run beside the first one, in both halves."""
        return sum(half.terminal_pool_size for half in self._halves)

    @property
    def terminal_slot_byte_ceiling(self) -> int:
        return max(half.terminal_slot_byte_ceiling for half in self._halves)

    def path_order(self, path: int, sector: int) -> np.ndarray:
        half, index = self._half_of(path)
        return half.path_order(index, sector)

    def pass_plan(self, path: int = 0) -> dict[str, Any]:
        """The passes of a path: ``sectors`` and ``iterations_per_pass`` give the sector and the BP limit of each."""
        half, index = self._half_of(path)
        return half.pass_plan(index)
