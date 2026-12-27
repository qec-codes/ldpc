"""Search decoder keyword settings on a circuit in ``ldpc.recommended.tune``.

Every setting decodes the same shots and is compared on shots where only one fails (exact McNemar test).
:func:`_search` tries single-keyword changes to the defaults, drops any setting significantly beaten in failures by one
no slower, combines the survivors and stops at its time share. The kept settings and defaults then decode fresh shots.
Only those counts are reported, as search counts favour the winners. :class:`_Bench` runs and times decoders. The
search uses only its ``fails``, ``time``, ``cost``, ``decoder`` and ``left``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import time
import types
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from . import stats as _stats

#: Shots of one numbered chunk. A chunk's shots depend on the seed, the stage and its number alone.
_CHUNK = 2048
#: Unpacked syndromes of one decoding call, in bytes, and the most shots.
_BYTES, _CALL = 1 << 27, 1 << 16
#: Failures of the defaults that end a round, and the fewest that can rank settings.
_ENOUGH, _FEWEST = 200, 20
#: Shares of the seconds: the search ends at the first, one count of the defaults takes at most the second.
_SEARCH, _ONE = 0.6, 0.03
#: One-sided p at which a setting leaves the search, and the two-sided level of the confirmation.
_DROP, _LEVEL = 0.01, 0.05
#: Settings confirmed on fresh shots, and new settings of one round after the first.
_CONFIRMED, _ROUND = 3, 8
#: A faster setting takes at most this share of the defaults' time, and its interval ends at most at this many times
#: their failures.
_FASTER, _AS_GOOD = 0.9, 1.1

#: The scales of the min-sum messages tried on every route.
_SCALES = (0.625, 0.75, 0.8, 0.875, 1.0)
#: The values tried on the sector route; the defaults' own values join them.
_SECTOR_SPACE: dict[str, tuple[Any, ...]] = {
    "ensemble_size": (4, 8, 16, 32),
    "iterations_per_pass": ((1, 1, 2), (1, 2, 4), (2, 4, 8), (4, 8, 16), (1, 2, 4, 2), (1, 2, 4, 2, 4)),
    "refinement": (0, 32, 128, 512),
    "min_sum_normalization": _SCALES,
}
#: The values tried where ``Vibe`` decodes the whole matrix.
_MATRIX_SPACE: dict[str, tuple[Any, ...]] = {
    "ensemble_size": (2, 4, 8, 16),
    "max_iterations": (3, 5, 10, 20),
    "refinement": (0, 32, 128, 512),
    "min_sum_normalization": _SCALES,
}
#: The values tried on the whole matrix with a decoder of one path.
_SINGLE_SPACE: dict[str, tuple[Any, ...]] = {
    "max_iterations": (5, 10, 20, 30, 50, 100),
    "refinement": (0, 32, 128, 512),
    "min_sum_normalization": _SCALES,
}
#: The decoders of one path that ``decoder`` takes beside ``Vibe``.
_SINGLES = ("BpLsdDecoder", "BpOsdDecoder", "BpDecoder")

#: A setting: its changes from the defaults, sorted by keyword.
_Setting = tuple[tuple[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class TunedSetting:
    """One candidate setting in a :class:`Tuned` result, evaluated on fresh shots.

    Attributes
    ----------
    keywords : mapping
        Decoder keywords combining those passed to :func:`tune` with this setting's changes (none for the defaults).
    time : float
        Decoding time relative to the defaults.
    failures : int
        Number of failed shots.
    only_this, only_defaults : int
        Shots where only this setting fails, and shots where only the defaults fail.
    p_value : float
        Exact two-sided McNemar p-value for those two counts, multiplied by the number of confirmed settings.
    ratio : tuple of float
        ``(ratio, low, high)`` giving failures relative to the defaults and simultaneous 95 % confidence bounds
        across confirmed settings.
    """

    keywords: types.MappingProxyType
    time: float
    failures: int
    only_this: int
    only_defaults: int
    p_value: float
    ratio: tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class Tuned:
    """Result returned by :func:`tune`. ``print`` formats it as a table.

    Attributes
    ----------
    keywords : mapping
        Recommended keywords for ``ldpc.Vibe(circuit, **result.keywords)`` or the given ``decoder``. Unchanged if no
        setting beats the defaults.
    reason : str
        Summary explaining the choice, with failure counts.
    front : tuple of TunedSetting
        The defaults and confirmed settings, ordered fastest first. Empty if no setting was tested.
    shots : int
        Number of fresh shots decoded by every setting in ``front``.
    searched : int
        Number of settings tested during the search.
    search_shots : int
        Number of shots decoded with the defaults during the search, excluded from ``shots``.
    """

    keywords: types.MappingProxyType
    reason: str
    front: tuple[TunedSetting, ...]
    shots: int
    searched: int
    search_shots: int

    def __str__(self) -> str:
        if not self.front:
            return self.reason
        lines = [self.reason,
                 f"{self.searched} settings tried on {self.search_shots:,} shots; on {self.shots:,} fresh shots:",
                 f"{'time':>6} {'failures':>9} {'ratio (95 %)':>20} {'p':>8}  setting"]
        given = min((row.keywords for row in self.front), key=len)  # the defaults add none to those given
        for row in self.front:
            ratio, low, high = row.ratio
            text = ", ".join(f"{key}={value!r}" for key, value in row.keywords.items() if key not in given) or "defaults"
            against = ("", "") if text == "defaults" else (f"{ratio:.2f} ({low:.2f} to {high:.2f})", f"{row.p_value:.2g}")
            lines.append(f"{row.time:6.2f} {row.failures:9,} {against[0]:>20} {against[1]:>8}  {text}")
        return "\n".join(lines)


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _keywords(setting: _Setting) -> dict[str, Any]:
    """Return ``setting`` as decoder keywords."""
    return {key: _plain(value) for key, value in setting}


def _tuple(value: Any) -> Any:
    """Return ``value`` with lists as tuples and NumPy values as plain ones."""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    return tuple(map(_tuple, value)) if isinstance(value, (list, tuple)) else value


class _Bench:
    """Decode numbered shots under candidate settings and time them against the defaults."""

    def __init__(self, problem: Any, fixed: Mapping[str, Any], num_threads: int, seed: int,
                 seconds: float, build: Any = None) -> None:
        from .._decoders.vibe import Vibe

        self.build = Vibe if build is None else build
        self.problem, self.fixed = problem, dict(fixed)
        self._source, self._options = problem, dict(fixed)  # what the decoders are built from
        self.num_threads, self.seed, self.seconds = num_threads, seed, seconds
        self._begin = time.perf_counter()
        self._cuda = fixed.get("backend") == "cuda"
        self._decoders: dict[_Setting, Any] = {}
        self.refused: dict[_Setting, str] = {}  # the settings that the decoder rejects, with its words
        self._shots: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._flags: dict[tuple[_Setting, int], list[np.ndarray]] = {}
        self._times: dict[tuple[_Setting, int], float] = {}
        self.rates: dict[_Setting, float] = {}  # shots a second of each setting's last count

    def left(self, share: float = 1.0) -> float:
        """Return the seconds remaining before ``share`` of the time budget is spent."""
        return share * self.seconds - (time.perf_counter() - self._begin)

    def decoder(self, setting: _Setting) -> Any:
        """Return the decoder for ``setting``, or ``None`` if rejected. Only one CUDA decoder is kept at a time because
        each uses free GPU memory."""
        from .._decoders import quantization as _quantization
        from .._sector.decoder import _SectorDecoder

        if setting not in self._decoders:
            if self._cuda or len(self._decoders) > 8:
                self._decoders.clear()
            # A warning that the process gives once stays for the decoder that the caller builds.
            with warnings.catch_warnings(), _quantization.suppressed():
                warnings.simplefilter("ignore")
                try:
                    decoder = self.build(self._source, **{**self._options, **_keywords(setting)})
                except (ValueError, TypeError) as error:
                    if not setting:
                        raise
                    decoder, self.refused[setting] = None, str(error).partition("\n")[0]
            if not setting and type(decoder) is _SectorDecoder:  # its split and matrices serve every setting
                self._source = decoder.model
                self._options.pop("partition", None)
            self._decoders[setting] = decoder
        return self._decoders[setting]

    def chunk(self, stage: int, number: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the bit-packed syndromes and observable flips for one chunk."""
        key = stage, number
        if key not in self._shots:
            seed = int(np.random.SeedSequence([self.seed, stage, number]).generate_state(1, np.uint64)[0] >> np.uint64(1))
            if hasattr(self.problem, "compile_detector_sampler"):
                rows, flips = self.problem.compile_detector_sampler(seed=seed).sample(_CHUNK, separate_observables=True)
            else:
                rows, flips, _ = self.problem.compile_sampler(seed=seed).sample(_CHUNK)
            self._shots[key] = np.packbits(rows, axis=1), np.asarray(flips, dtype=np.uint8)
        return self._shots[key]

    def rows(self, stage: int, numbers: range) -> tuple[np.ndarray, np.ndarray]:
        chunks = [self.chunk(stage, number) for number in numbers]
        packed = np.concatenate([rows for rows, _ in chunks])
        return (np.unpackbits(packed, axis=1, count=self.problem.num_detectors),
                np.concatenate([flips for _, flips in chunks]))

    def fails(self, setting: _Setting, stage: int, chunks: int) -> np.ndarray:
        """Return a Boolean failure array, one entry per shot, over the first ``chunks`` chunks of ``stage``."""
        held = self._flags.setdefault((setting, stage), [])
        step = max(1, min(_CALL, _BYTES // max(1, self.problem.num_detectors)) // _CHUNK)
        while len(held) < chunks:
            numbers = range(len(held), min(chunks, len(held) + step))
            rows, flips = self.rows(stage, numbers)
            decoder = self.decoder(setting)
            begin = time.perf_counter()
            predicted = np.asarray(decoder.batch_decode(rows))
            self.rates[setting] = len(rows) / (time.perf_counter() - begin)
            held.extend(np.split((predicted != flips).any(axis=1), len(numbers)))
        return np.concatenate(held[:chunks])

    def cost(self, settings: list[_Setting], chunks: int) -> float:
        """Estimate the seconds needed for previously measured ``settings`` to decode ``chunks`` more chunks."""
        return chunks * _CHUNK * sum(1 / self.rates[each] for each in settings)

    def time(self, setting: _Setting, stage: int) -> float:
        """Return the decoding time of ``setting`` divided by that of the defaults on the same shots."""
        if not setting:
            return 1.0
        key = setting, stage
        if key not in self._times:
            seconds = self.seconds * (0.003 if stage == 0 else 0.02)
            calls: dict[str, Any] = {} if self.num_threads == 0 else {"num_threads": self.num_threads}
            if not self._cuda:
                chunks, size = 1, 64
            else:
                chunks = max(1, min(_CALL, int(self.rates[()] * seconds / 4)) // _CHUNK)
                size = chunks * _CHUNK
            rows = self.rows(stage, range(chunks))[0]
            blocks: list[dict[_Setting, float]] = []
            order = [(), setting]
            if self._cuda:  # one decoder at a time holds the card, so its blocks follow one another
                spent = {each: [self._clock(each, rows[:size], calls, warm=block == 0) for block in range(3)]
                         for each in order}
                blocks = [{each: spent[each][block] for each in order} for block in range(3)]
            most = 64 if stage == 0 else 1 << 14
            while not self._cuda and (len(blocks) < 4 or len(blocks) < most and sum(each[()] for each in blocks) < seconds):
                part = rows[len(blocks) % (len(rows) // size) * size:][:size]
                blocks.append({each: self._clock(each, part, calls, warm=not blocks) for each in order})
                order.reverse()
            # The median passes over the blocks that other work on the machine disturbs.
            self._times[key] = float(np.median([each[setting] / each[()] for each in blocks]))
        return self._times[key]

    def _clock(self, setting: _Setting, rows: np.ndarray, calls: Mapping[str, Any], *, warm: bool) -> float:
        """Time ``rows`` one shot per call on the CPU and as one batch on CUDA."""
        decoder = self.decoder(setting)
        if warm:
            decoder.batch_decode(rows, **calls) if self._cuda else [decoder.decode(row, **calls) for row in rows[:16]]
        begin = time.perf_counter()
        if self._cuda:
            decoder.batch_decode(rows, **calls)
        else:
            for row in rows:
                decoder.decode(row, **calls)
        return time.perf_counter() - begin


def _ordered(values: Iterable[Any], own: Any) -> tuple[Any, ...]:
    """Return ``values`` and the default ``own`` in ascending order, plans of iterations by their sum and a list with one
    value per path by its mean."""
    def weight(value: Any) -> Any:
        if isinstance(own, tuple):
            return sum(value), value
        return (sum(value) / max(1, len(value)), value) if isinstance(value, tuple) else (value, (value,))

    return tuple(sorted({*map(_tuple, values), own}, key=weight))


def _space(bench: _Bench) -> dict[str, tuple[tuple[Any, ...], Any]]:
    """Map each tunable keyword to ``(ordered_values, default_value)``."""
    decoder = bench.decoder(())
    single = bench.build.__name__ in _SINGLES
    explained = decoder.explain()
    options = explained.get("options")
    if options is None and "window" in explained:  # the decoder inside the windows
        options = next(iter(explained.get("executors") or ()), {}).get("numerical_policy")
    sector = isinstance(options, Mapping) and options.get("iterations_per_pass") is not None
    space: dict[str, tuple[tuple[Any, ...], Any]] = {}
    for key, values in (_SECTOR_SPACE if sector else _SINGLE_SPACE if single else _MATRIX_SPACE).items():
        if key in bench.fixed or single and key == "ensemble_size":
            continue
        if key == "iterations_per_pass" and "max_iterations" in bench.fixed:  # one or the other
            continue
        own = _tuple(options.get(key) if sector else getattr(decoder, key, None))
        if own is None:
            continue
        if key == "min_sum_normalization" and "ProductSum" in str(getattr(decoder, "check_update", "")):
            continue
        if isinstance(own, float):  # a float32 store reads 0.8 back as 0.800000011920929
            own = round(own, 6)
        if key == "iterations_per_pass" and "passes" in bench.fixed:
            values = [value for value in values if len(value) == len(own)]
        space[key] = _ordered(values, own), own
    if sector and options.get("stop_at_first_valid_path") and "stop_at_first_valid_path" not in bench.fixed:
        space["stop_at_first_valid_path"] = (False, True), True
    return space


def _with(setting: _Setting, changes: Mapping[str, Any], space: Mapping[str, tuple[tuple[Any, ...], Any]]) -> _Setting:
    """Return ``setting`` updated with ``changes``, dropping any keyword set to its default value."""
    merged = {**dict(setting), **changes}
    return tuple(sorted((key, value) for key, value in merged.items() if value != space[key][1]))


def _p(more: int, fewer: int) -> float:
    """Return the one-sided McNemar p-value for ``more`` against ``fewer`` discordant shots."""
    return _stats.mcnemar_exact(more, fewer)["p_value"] / 2 if more > fewer else 1.0


def _search(bench: Any, space: Mapping[str, tuple[tuple[Any, ...], Any]], shots: int,
            max_slowdown: float) -> tuple[list[_Setting], int, int, int]:
    """Evaluate settings on stage-0 shots and return ``(picks, settings_tried, chunks, default_failures)``."""
    limit = max(1, shots // _CHUNK)
    chunks, start, failures = 1, bench.left(), int(bench.fails((), 0, 1).sum())
    while chunks < limit and failures < _ENOUGH:
        share = _ONE if failures >= _FEWEST else 4 * _ONE
        if 2 * (start - bench.left()) > share * start:  # the next doubling costs as much as all before it
            break
        chunks = min(limit, 2 * chunks)
        failures = int(bench.fails((), 0, chunks).sum())
    if failures < _FEWEST:
        return [], 0, chunks, failures
    kept: list[_Setting] = [()]
    counted: dict[_Setting, np.ndarray] = {(): bench.fails((), 0, chunks)}
    tried: set[_Setting] = {()}
    new = _first_settings(space)
    searched = 0
    while bench.left(_SEARCH) > 0:
        for setting in new:
            tried.add(setting)
            if bench.left(_SEARCH) <= 0:
                break
            if bench.decoder(setting) is None:
                continue
            searched += 1
            if bench.time(setting, 0) > max_slowdown:
                continue
            for part in sorted({max(1, chunks // 4), max(1, chunks // 2), chunks}):
                counted[setting] = bench.fails(setting, 0, part)
                if _beaten(setting, kept, counted, bench):
                    break
            else:
                kept.append(setting)
        kept = [each for each in kept
                if not each or not _beaten(each, [other for other in kept if other != each], counted, bench)]
        front = [each for each in _front(kept, counted, bench) if each]
        near = _combined(kept, counted, bench, space, max_slowdown)
        for each in front:
            for key, (values, own) in space.items():
                place = values.index(dict(each).get(key, own))
                near += [_with(each, {key: values[i]}, space) for i in (place - 1, place + 1) if 0 <= i < len(values)]
        new = [each for each in dict.fromkeys(near) if each not in tried][:_ROUND]
        if not new:  # nothing near the front is left: count what is kept on four times the shots
            more = min(limit, 4 * chunks)
            if chunks == limit or bench.cost(kept, more - chunks) > bench.left(_SEARCH):
                break
            chunks = more
            for each in kept:
                counted[each] = bench.fails(each, 0, chunks)
    front = [each for each in _front(kept, counted, bench) if each]
    fails = {each: int(counted[each].sum()) for each in [(), *front]}
    promising = [each for each in front if fails[each] < fails[()] or bench.time(each, 0) < _FASTER]
    picks = sorted(promising, key=lambda each: fails[each])[:1]
    quick = [each for each in promising if bench.time(each, 0) < _FASTER and fails[each] <= _AS_GOOD * fails[()]]
    picks += sorted(quick, key=lambda each: bench.time(each, 0))[:1]
    picks += sorted(promising, key=lambda each: fails[each] * bench.time(each, 0))
    return list(dict.fromkeys(picks))[:_CONFIRMED], searched, chunks, failures


def _first_settings(space: Mapping[str, tuple[tuple[Any, ...], Any]]) -> list[_Setting]:
    """Return single-keyword changes interleaved across keywords, starting nearest each default, so an early stop still
    tests every keyword."""
    ranked = []
    for place, (key, (values, own)) in enumerate(space.items()):
        others = sorted((value for value in values if value != own),
                        key=lambda value: abs(values.index(value) - values.index(own)))
        ranked += [(turn, place, ((key, value),)) for turn, value in enumerate(others)]
    return [setting for *_, setting in sorted(ranked, key=lambda each: each[:2])]


def _combined(kept: list[_Setting], counted: Mapping[_Setting, np.ndarray], bench: Any,
              space: Mapping[str, tuple[tuple[Any, ...], Any]], max_slowdown: float) -> list[_Setting]:
    """Combine disjoint pairs of kept settings whose multiplied failure and time ratios are not yet dominated, ordered
    most promising first."""
    points = {each: (max(1, int(counted[each].sum())), bench.time(each, 0)) for each in kept}
    ranked = []
    for one, other in itertools.combinations([each for each in kept if each], 2):
        if dict(one).keys() & dict(other).keys():
            continue
        fails = points[one][0] * points[other][0] / points[()][0]
        slowdown = points[one][1] * points[other][1]
        if slowdown <= max_slowdown and not any(a <= fails and b <= slowdown for a, b in points.values()):
            ranked.append((fails * slowdown, _with(one, dict(other), space)))
    return [setting for _, setting in sorted(ranked, key=lambda each: each[0])]


def _beaten(setting: _Setting, others: list[_Setting], counted: Mapping[_Setting, np.ndarray], bench: Any) -> bool:
    """Return whether an entry in ``others`` is no slower with significantly fewer failures, or is clearly faster, not
    significantly worse and leaves ``setting`` at most 5 % fewer failures at two standard deviations."""
    flags, slowdown = counted[setting], bench.time(setting, 0)
    for other in others:
        theirs = counted[other][:len(flags)]
        mine, only = int((flags & ~theirs).sum()), int((theirs & ~flags).sum())
        ratio = bench.time(other, 0) / slowdown
        gain, spread = only - mine, 2 * math.sqrt(mine + only)
        if (ratio <= 1.05 and _p(mine, only) < _DROP) or (
                ratio <= 0.85 and gain <= spread and gain + spread <= 0.05 * theirs.sum()):
            return True
    return False


def _front(kept: list[_Setting], counted: Mapping[_Setting, np.ndarray], bench: Any) -> list[_Setting]:
    """Return the settings that no other setting beats in both failures and time, fastest first."""
    points = {each: (int(counted[each].sum()), bench.time(each, 0)) for each in kept}
    return sorted((each for each in kept if not any(
        points[other][0] <= points[each][0] and points[other][1] <= points[each][1] and points[other] != points[each]
        for other in kept)), key=lambda each: points[each][1])


def _confirm(bench: Any, picks: list[_Setting], shots: int) -> tuple[list[TunedSetting], int]:
    """Evaluate the defaults and ``picks`` on fresh stage-1 shots. The shot count is fixed beforehand from the search
    rates rather than the new counts, so the p-values and intervals remain valid."""
    for setting in picks:  # on other shots; the counts then fill what the clock leaves
        bench.time(setting, 2)
    chunks = max(1, min(shots // _CHUNK, int(0.8 * bench.left() / bench.cost([(), *picks], 1))))
    base, rows = bench.fails((), 1, chunks), []
    for setting in [(), *picks]:
        flags = bench.fails(setting, 1, chunks)
        mine, only = int((flags & ~base).sum()), int((base & ~flags).sum())
        many = max(1, len(picks))
        rows.append(TunedSetting(
            types.MappingProxyType(_keywords(setting)), bench.time(setting, 2), int(flags.sum()),
            mine, only, min(1.0, many * _stats.mcnemar_exact(mine, only)["p_value"]),
            _stats.paired_ratio(int((flags & base).sum()), mine, only, 1 - _LEVEL / many)))
    return sorted(rows, key=lambda row: row.time), chunks * _CHUNK


def _choose(front: list[TunedSetting], shots: int, max_slowdown: float) -> tuple[Mapping[str, Any], str]:
    """Return the chosen keywords from ``front`` and the reason string."""
    (base,) = (row for row in front if not row.keywords)
    others = [row for row in front if row.keywords]
    better = [row for row in others if row.p_value < _LEVEL and row.failures < base.failures and row.time <= max_slowdown]
    if better:
        row = min(better, key=lambda each: (each.failures, each.time))
        return row.keywords, (f"Fewer failures than the defaults: {row.failures:,} against {base.failures:,} in {shots:,} "
                              f"shots, at {row.time:.2f} times the time.")
    quick = [row for row in others if row.time <= min(_FASTER, max_slowdown) and row.ratio[2] <= _AS_GOOD
             and (row.p_value >= _LEVEL or row.failures <= base.failures)]
    if quick:
        row = min(quick, key=lambda each: each.time)
        return row.keywords, (f"Faster than the defaults, {row.time:.2f} times the time, at no more than "
                              f"{row.ratio[2]:.2f} times the failures: {row.failures:,} against {base.failures:,} in "
                              f"{shots:,} shots.")
    return {}, f"Nothing beats the defaults: they fail {base.failures:,} of {shots:,} fresh shots."


def tune(circuit: Any, *, decoder: Any = None, vary: Sequence[str] | Mapping[str, Any] | None = None,
         backend: str = "auto", num_threads: int = 0, seconds: float = 60.0, shots: int = 1 << 20,
         max_slowdown: float = 2.0, seed: int = 0, **keywords: Any) -> Tuned:
    """Search decoder keyword settings for your circuit.

    >>> result = ldpc.recommended.tune(circuit, seconds=5)
    >>> decoder = ldpc.Vibe(circuit, **result.keywords)
    >>> scale = ldpc.recommended.tune(circuit, decoder=ldpc.BpLsdDecoder, vary=["min_sum_normalization"], seconds=5)

    The search varies pass count and per-pass iterations (or ``max_iterations`` on a whole matrix), path count,
    refinement and min-sum scaling. All settings decode the same shots, and settings that are slower and fail more
    often are dropped early. The top candidates and the defaults are then compared on fresh shots to choose the
    winner. Search counts are omitted because they favour the selected candidates.

    ``tune`` prefers a setting with fewer failures than the defaults on fresh shots (p < 0.05). If none qualifies,
    it picks one at least 10 % faster, without significantly more failures and with a 95 % upper bound of at most
    1.1 times their failures. Otherwise it returns the defaults.

    Parameters
    ----------
    circuit : stim.Circuit or stim.DetectorErrorModel
        Problem at your target noise rate, with at least one observable. A circuit with few failures needs more
        ``seconds``.
    decoder : type, optional
        Decoder class, defaulting to ``ldpc.Vibe``. Also accepts ``ldpc.BpLsdDecoder``, ``ldpc.BpOsdDecoder`` or
        ``ldpc.BpDecoder`` on the whole matrix or with ``method="sector_passing"``.
    vary : str, sequence of str or mapping, optional
        Subset of ``ensemble_size``, ``iterations_per_pass``, ``max_iterations``, ``refinement``,
        ``min_sum_normalization`` and ``stop_at_first_valid_path`` to search. Other keywords keep their defaults.
        Defaults to all searchable keywords of the decoder. A mapping gives your own values to try beside the default,
        such as ``{"min_sum_normalization": [0.7, 0.8, 0.9]}``.
    backend : {'auto', 'cuda'}, default='auto'
        Where to decode, as for ``Vibe``. The CPU is timed one shot per call and CUDA in batches.
    num_threads : int, default=0
        CPU threads for timed calls, as for ``decode``. Failure counting uses all CPUs available to the process.
    seconds : float, default=60
        Approximate time budget in seconds.
    shots : int, default=1048576
        Maximum shots decoded per setting in the search, and again on fresh shots. Shots come in chunks of 2,048, at
        least one.
    max_slowdown : float, default=2
        The slowest setting to consider, as a multiple of the defaults' time.
    seed : int, default=0
        Random seed for sampling shots. On one machine the same seed produces the same shots, so equal shot counts give
        equal failure counts. Timing varies across runs and determines how many shots are decoded.
    **keywords
        Fixed keywords passed to every decoder, such as ``partition``, ``precision`` or ``window``. Passing a
        searchable keyword fixes its value.

    Returns
    -------
    Tuned
        Recommended ``keywords``, ``reason`` and ``front`` comparing failures and time.

    Raises
    ------
    TypeError
        If ``circuit`` is neither a circuit nor a detector error model, or ``decoder`` is not a supported class.
    ValueError
        If ``circuit`` lacks detectors or observables, a numeric option is out of range, ``vary`` includes an
        unsupported keyword, or ``keywords`` leave nothing to search (such as ``window`` on a whole matrix).
    """
    import ldpc

    from .._decoders.plan_options import _num_threads
    from .._decoders.problems import warn_split_errors

    if not (hasattr(circuit, "compile_detector_sampler") or hasattr(circuit, "compile_sampler")):
        raise TypeError(f"tune samples a stim.Circuit or a stim.DetectorErrorModel; got {type(circuit).__name__}")
    if not circuit.num_detectors or not circuit.num_observables:
        raise ValueError(f"tune counts wrong observables and needs a detector and an observable; the circuit has "
                         f"{circuit.num_detectors} detectors and {circuit.num_observables} observables")
    if decoder is not None and decoder is not ldpc.Vibe and decoder not in [getattr(ldpc, name) for name in _SINGLES]:
        raise TypeError(f"tune takes decoder=ldpc.Vibe, {', '.join(f'ldpc.{name}' for name in _SINGLES[:-1])} or "
                        f"ldpc.{_SINGLES[-1]}; got {decoder!r}")
    warn_split_errors(circuit)
    for name, value, least in (("seconds", seconds, 0), ("shots", shots, 0), ("max_slowdown", max_slowdown, 0)):
        if not value > least or not math.isfinite(value):
            raise ValueError(f"{name} must be positive and finite; got {value!r}")
    if "logical_observables" in keywords:
        raise ValueError("tune counts the observables of the circuit or detector error model: omit logical_observables=")
    fixed = {**({} if backend == "auto" else {"backend": backend}), **keywords}
    bench = _Bench(circuit, fixed, _num_threads(num_threads), seed, float(seconds), decoder)
    space = _space(bench)
    if not space:
        inside = "; inside windows it varies sector passing alone" if fixed.get("window") is not None else ""
        raise ValueError(f"tune has nothing to vary beside {', '.join(f'{key}=' for key in sorted(fixed))}{inside}")
    if vary is not None:
        named = vary if isinstance(vary, Mapping) else dict.fromkeys([vary] if isinstance(vary, str) else vary)
        if not named or set(named) - set(space):
            raise ValueError(f"vary names one or more of {', '.join(space)} here; got {vary!r}")
        space = {key: space[key] for key in space if key in named}
        for key, values in named.items():
            if values is not None:
                try:
                    space[key] = _ordered(values, own := space[key][1]), own
                except TypeError:
                    example = ", such as [[1, 2, 4], [2, 4, 8]]" if key == "iterations_per_pass" else ""
                    raise ValueError(f"vary[{key!r}] takes a list of values to try{example}; got {values!r}") from None
        if all(values == (own,) for values, own in space.values()):
            own = ", ".join(f"{key}={_plain(own)!r}" for key, (_, own) in space.items())
            raise ValueError(f"vary gives only the defaults, {own}: name other values to try beside them")
    picks, searched, chunks, failures = _search(bench, space, int(shots), max_slowdown)
    seen = chunks * _CHUNK
    refused = "".join(f" {bench.build.__name__} refuses {key}={_plain(value)!r} ({why})."
                      for ((key, value), *more), why in bench.refused.items()
                      if not more and isinstance(vary, Mapping) and vary[key] is not None)
    if failures < _FEWEST:
        reason = (f"Not enough failures to decide: the defaults fail {failures} of {seen:,} shots, and a choice needs "
                  f"{_FEWEST}. Allow more seconds or shots, or tune at a higher error rate.")
        return Tuned(types.MappingProxyType(fixed), reason, (), 0, searched, seen)
    if not searched:
        why = (f"{bench.build.__name__} refuses every one beside the keywords given" if bench.left(_SEARCH) > 0 else
               f"counting the defaults' failures took the search's share of the {seconds:g} seconds. Allow more seconds")
        return Tuned(types.MappingProxyType(fixed), f"No setting was tried: {why}.{refused}", (), 0, 0, seen)
    front, fresh = _confirm(bench, picks, int(shots))
    chosen, reason = _choose(front, fresh, max_slowdown)
    front = [dataclasses.replace(row, keywords=types.MappingProxyType({**fixed, **row.keywords})) for row in front]
    return Tuned(types.MappingProxyType({**fixed, **chosen}), reason + refused, tuple(front), fresh, searched, seen)


Tuned.__module__ = TunedSetting.__module__ = tune.__module__ = "ldpc.recommended"
