"""``ldpc.sinter_decoder.SinterSampler``: a Sinter sampler that tunes batch sizes and uses both CPU and CUDA.

Sinter distributes shots of each task across worker processes. Each worker grows its batch size while throughput
rises (``batch_size.Climb``). When ``backend`` is omitted, the first worker to claim the CUDA device decodes on it
and the remaining workers decode on the CPU.
"""
from __future__ import annotations

import collections
import os
import tempfile
import time
from typing import Any

import numpy as np
import sinter

from .._recommend.batch_size import Climb
from .adapter import SinterDecoder

_device: Any = None  # the open lock file of the worker process that decodes on the device


def _cuda_built() -> bool:
    """Return whether this build includes the CUDA backend, without querying any device."""
    from .. import _core
    from .._decoders import capabilities as _capabilities

    return any(row.cuda_bound_name for row in _capabilities.available_decoder_capabilities(_core))


def _take_device() -> bool:
    """Return whether this process claims the CUDA device. The first to ask keeps the lock until exit."""
    global _device
    if _device is None:
        try:
            import fcntl
        except ImportError:  # no advisory locks on this platform, and no CUDA build
            return False
        try:
            lock = open(os.path.join(tempfile.gettempdir(), f"ldpc-sinter-cuda-{os.getuid()}.lock"), "a")
        except OSError:  # no temporary directory this process may write
            return False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            return False
        _device = lock
    return True


class SinterSampler(sinter.Sampler):
    """A decoder class for :func:`sinter.collect` that sizes its batches and uses the CPU and the CUDA device together.

    ``SinterSampler(Cls, **keywords)`` accepts the same arguments as :class:`SinterDecoder`. For each task, a worker
    doubles its batch size from 128 shots while throughput grows and keeps calls under one second, so
    ``max_batch_size`` has no effect. Shots decoded during this search are counted. When ``backend`` is omitted, one
    worker uses the device and the others use the CPU. Without a CUDA build or device, or if CUDA rejects the
    configuration, all workers use the CPU.

    Parameters
    ----------
    decoder_class : type
        ``Vibe`` or one of the single decoder classes.
    **keywords
        Keywords for :class:`SinterDecoder`. Setting ``backend`` puts all workers on that backend. ``num_threads``
        applies to CPU workers.

    Notes
    -----
    Task statistics combine shots from both backends, which can choose different corrections and fail at different
    rates (docs/gpu.md, Differences from the CPU). Set ``backend`` to measure one backend.
    ``custom_counts['cuda_shots']`` and ``custom_counts['cuda_errors']`` record the device counts, and the rest come
    from the CPU. Sinter rejects ``count_detection_events`` and ``count_observable_error_combos`` with a sampler.

    Examples
    --------
    >>> from ldpc import Vibe
    >>> from ldpc.sinter_decoder import SinterSampler, sinter_decoders
    >>> sorted(sinter_decoders(SinterSampler(Vibe)))
    ['ldpc_vibe']
    """

    def __init__(self, decoder_class: Any, /, **keywords: Any) -> None:
        self._decoder = SinterDecoder(decoder_class, **keywords)
        self._on_cuda = keywords.get("backend") == "cuda"
        self._cuda = None
        if keywords.get("backend") is None and _cuda_built():
            keywords.pop("num_threads", None)
            try:
                self._cuda = SinterDecoder(decoder_class, **{**keywords, "backend": "cuda"})
            except (TypeError, ValueError):  # keywords only the CPU takes, such as repair_each_member=
                pass

    @property
    def decoder_class(self) -> str:
        """Return the decoder class name."""
        return self._decoder.decoder_class

    @property
    def name(self) -> str | None:
        """Return the configuration's registered name, or ``None``."""
        return self._decoder.name

    def configuration(self) -> dict[str, Any]:
        """Return the configuration as plain data (for CPU workers if no backend is set)."""
        return self._decoder.configuration()

    def compiled_sampler_for_task(self, task: sinter.Task) -> sinter.CompiledSampler:
        """Build the task's decoder on this worker's backend."""
        dem = task.detector_error_model
        if self._cuda is not None and _take_device():
            try:
                return _Sampling(task, self._cuda.compile_decoder_for_dem(dem=dem), True)
            except (RuntimeError, TypeError, ValueError):  # no device, or a configuration CUDA does not take
                pass
        return _Sampling(task, self._decoder.compile_decoder_for_dem(dem=dem), self._on_cuda)


class _Sampling(sinter.CompiledSampler):
    """Sample and decode one task in a worker at its current batch size."""

    def __init__(self, task: sinter.Task, decoder: sinter.CompiledDecoder, cuda: bool) -> None:
        self._task, self._decoder, self._cuda = task, decoder, cuda
        self._sampler = task.circuit.compile_detector_sampler()
        self._climb = Climb(task.circuit.num_detectors)

    def handles_throttling(self) -> bool:
        return True

    def sample(self, suggested_shots: int) -> sinter.AnonTaskStats:
        shots = min(suggested_shots, self._climb.size)
        begin = time.monotonic()
        syndromes, flips = self._sampler.sample(shots, bit_packed=True, separate_observables=True)
        discards = 0
        if self._task.postselection_mask is not None:
            kept = ~np.any(syndromes & self._task.postselection_mask, axis=1)
            syndromes, flips = syndromes[kept], flips[kept]
            discards = shots - len(flips)
        wrong = self._decoder.decode_shots_bit_packed(bit_packed_detection_event_data=syndromes) ^ flips
        if self._task.postselected_observables_mask is not None:
            kept = ~np.any(wrong & self._task.postselected_observables_mask, axis=1)
            discards += int(np.count_nonzero(~kept))
            wrong = wrong[kept]
        errors = int(np.count_nonzero(np.any(wrong, axis=1)))
        seconds = time.monotonic() - begin
        if shots == self._climb.size:
            self._climb.record(seconds)
        return sinter.AnonTaskStats(shots=shots, errors=errors, discards=discards, seconds=seconds,
                                    custom_counts=collections.Counter(
                                        {"cuda_shots": shots, "cuda_errors": errors} if self._cuda else {}))


SinterSampler.__init__.__doc__ = SinterSampler.__doc__


SinterSampler.__module__ = "ldpc.sinter_decoder"
