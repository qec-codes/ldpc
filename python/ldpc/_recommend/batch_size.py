"""Find the smallest batch size that decodes at full throughput in ``ldpc.recommended.batch_size``.

Throughput grows with batch size until the threads or GPU are saturated, then levels off. :class:`Climb` doubles the
batch while throughput rises and picks the smallest size near the peak whose calls stay under one second.
:func:`batch_size` runs it on ``batch_decode``, and ``ldpc.sinter_decoder.SinterSampler`` uses it during Sinter runs.
"""
from __future__ import annotations

import dataclasses
import time
import types
from typing import Any

import numpy as np

from .._decoders.integer_formats import whole_number

#: A doubling counts as a gain above this ratio.
_GAIN = 1.01
#: Doublings in a row without a gain that end the climb: a wide team gains little until every worker has its share.
_FLAT = 4
#: The size kept is the smallest whose rate is at least this share of the best.
_NEAR = 0.98
#: Unpacked syndromes of one batch, in bytes.
_BYTES = 1 << 28


@dataclasses.dataclass(frozen=True)
class BatchSize:
    """Result returned by :func:`batch_size`.

    Attributes
    ----------
    shots : int
        Recommended batch size. Among tested sizes taking at most one second per call, the smallest within 2 % of their
        peak rate, or the smallest tested size if all took longer.
    shots_per_second : float
        Throughput at ``shots``, in shots per second.
    measured : mapping of int to float
        The rate of every batch tried, in shots per second.
    """

    shots: int
    shots_per_second: float
    measured: types.MappingProxyType


class Climb:
    """Batch-size search state. Decode ``size`` shots and call :meth:`record` until ``settled``."""

    def __init__(self, detectors: int, *, start: int = 128, seconds: float = 0.1, longest: float = 1.0) -> None:
        self.size, self.settled = start, False
        self.rates: dict[int, float] = {}
        self._largest = max(start, _BYTES // max(1, detectors))
        self._seconds, self._longest = seconds, longest
        self._down, self._flat = False, 0
        self._move(start)

    def _move(self, size: int) -> None:
        self.size, self._warm, self._calls, self._shots, self._spent = size, False, 0, 0, 0.0

    def _settle(self) -> None:
        within = [size for size, rate in self.rates.items() if size <= self._longest * rate] or [min(self.rates)]
        best = max(self.rates[size] for size in within)
        self._move(min(size for size in within if self.rates[size] >= _NEAR * best))

    def record(self, seconds: float) -> None:
        """Record the time in seconds for one call of ``size`` shots, skipping an initial warm-up call under 1 s."""
        if self.settled:
            return
        if not self._warm and seconds < self._longest:
            self._warm = True
            return
        self._calls, self._shots, self._spent = self._calls + 1, self._shots + self.size, self._spent + seconds
        if self._spent < self._seconds:
            return
        size, rate, best = self.size, self._shots / self._spent, max(self.rates.values(), default=0.0)
        self.rates[size] = rate
        if not self._down:
            self._flat = 0 if rate > _GAIN * best else self._flat + 1
            if self._flat < _FLAT and 2 * size <= self._largest and 2 * size / rate <= self._longest:
                self._move(2 * size)
                return
        self._settle()
        self._down = self.size == min(self.rates) and self.size > 1
        if self._down:  # nothing smaller has been tried, and the smallest is near the best or its calls are too long
            size, rate = self.size // 2, self.rates[self.size]
            while size > 1 and size > self._longest * rate:
                size //= 2
            self._move(size)
        else:
            self.settled = True


def batch_size(decoder: Any, shots: Any, *, start: int = 128, **keywords: Any) -> BatchSize:
    """Measure how many shots to pass to one ``decoder.batch_decode`` call.

    >>> size = ldpc.recommended.batch_size(decoder, circuit)
    >>> predicted = decoder.batch_decode(syndromes[:size.shots])

    Larger batches are faster up to a point. The search doubles the batch size from ``start`` while throughput
    rises and a call is expected to take at most one second, or halves it if a smaller batch is as fast. Decoded
    outputs do not depend on batch size, except when ``member_cutoff='arrival'`` keeps whichever member finishes first.
    Run it on the machine that decodes, with nothing else running.

    Parameters
    ----------
    decoder : object
        A decoder with ``batch_decode``, on the CPU or CUDA.
    shots : numpy.ndarray or stim.Circuit
        Syndrome array of shape ``(shots, detectors)`` (cycled if a batch needs more rows), or a circuit to sample. With
        ``bit_packed=True`` pass packed rows, as for ``batch_decode``. Use your target noise rate, because throughput
        depends on noise.
    start : int, default=128
        The first batch tried.
    **keywords
        Keywords for ``batch_decode``, such as ``num_threads``.

    Returns
    -------
    BatchSize
        ``shots`` gives the recommended batch size, ``shots_per_second`` its rate and ``measured`` all tested rates.

    Raises
    ------
    ValueError
        If ``start`` is not a positive integer or ``shots`` contains no syndromes.
    """
    if (whole_number(start) or 0) < 1:
        raise ValueError(f"start must be an integer of at least 1; got {start!r}")
    if hasattr(shots, "compile_detector_sampler"):
        sampler = shots.compile_detector_sampler()
        width, packed = shots.num_detectors, bool(keywords.get("bit_packed"))

        def draw(count: int) -> np.ndarray:
            return np.asarray(sampler.sample(count, bit_packed=packed), dtype=np.uint8)
    else:
        rows = np.asarray(shots)
        if rows.ndim != 2 or not rows.shape[0]:
            raise ValueError(f"shots must be syndromes of shape (shots, detectors); got shape {rows.shape}")
        width, cursor = rows.shape[1], 0

        def draw(count: int) -> np.ndarray:
            nonlocal cursor
            batch = rows[np.arange(cursor, cursor + count) % rows.shape[0]]
            cursor = (cursor + count) % rows.shape[0]
            return batch
    climb = Climb(width, start=start)
    while not climb.settled:
        batch = draw(climb.size)
        begin = time.perf_counter()
        decoder.batch_decode(batch, **keywords)
        climb.record(time.perf_counter() - begin)
    return BatchSize(climb.size, climb.rates[climb.size], types.MappingProxyType(dict(sorted(climb.rates.items()))))


BatchSize.__module__ = batch_size.__module__ = "ldpc.recommended"
