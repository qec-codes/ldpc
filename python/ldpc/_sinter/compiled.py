"""The Sinter adapter's compiled decoder: bit-packed in, bit-packed out.

``_CompiledEnsembleDecoder`` wraps one decoder for one task and
``_EmptyLogicalDecoder`` answers a task without observables; the helpers
build a task's matrices and size its repair pool. A private module:
:mod:`ldpc.sinter_decoder` documents the transport.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import sinter

from .. import _core as _native_core
from .._decoders.integer_formats import whole_number
from ..dem import CompiledDem, DemPolicy, _compiled


class _EmptyLogicalDecoder(sinter.CompiledDecoder):
    """A zero-observable task has a unique empty prediction for every shot."""

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        return np.empty((len(bit_packed_detection_event_data), 0), dtype=np.uint8)


def _task_matrices(dem: Any, merge_duplicate_mechanisms: bool = True) -> CompiledDem:
    """One task's matrices; a model with observables and nothing to decode is refused."""
    matrices = _compiled(dem, DemPolicy(merge_duplicates=merge_duplicate_mechanisms))
    if matrices.observable_count and matrices.error_count == 0:
        raise ValueError(
            "this detector error model has no decodable error mechanism "
            f"({matrices.raw_error_count} error instruction(s) read, all "
            "detector-free or zero-probability); there is nothing for a "
            "belief-propagation decoder to do"
        )
    return matrices


def _memory_request(repairs: bool, process_count: Any, total_budget_bytes: Any) -> dict[str, int]:
    """Validate caller limits without querying the parent process's memory; ``repairs`` says the decoder has a
    repair."""
    request: dict[str, int] = {}
    for name, value in (("_process_count", process_count),
                        ("_total_budget_bytes", total_budget_bytes)):
        if value is None:
            continue
        number = whole_number(value)
        if number is None or not 1 <= number <= np.iinfo(np.uintp).max:
            raise ValueError(f"{name} must be a positive integer or None")
        request[name] = number
    if request and not repairs:
        raise ValueError("_process_count= and _total_budget_bytes= divide a repair's memory, and this decoder has no "
                         "repair (BpLsdDecoder, BpOsdDecoder and Vibe with repair='lsd' or 'osd' have one)")
    return request


def _repair_options(options: Mapping[str, Any], request: Mapping[str, int]
                    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve a caller's total allowance once in the Sinter task worker."""
    resolved = dict(options)
    if not request:
        return resolved, None
    if resolved.get("repair_memory"):
        return resolved, {"reason": "explicit_per_pool_budget",
                          "share_bytes": resolved["repair_memory"]}
    snapshot = dict(_native_core.memory_budget(**{key[1:]: value for key, value in request.items()}))
    # Zero is the native option's automatic-policy sentinel. One byte encodes
    # no additional solver clone when the caller's share is empty.
    resolved["repair_memory"] = max(1, snapshot["share_bytes"])
    return resolved, snapshot


class _CompiledEnsembleDecoder(sinter.CompiledDecoder):
    """One decoder pinned to one detector error model.

    Built by :meth:`SinterDecoder.compile_decoder_for_dem` inside a
    ``sinter`` worker process, then reused for every batch of that task: the
    problem's conversion and the decoder's own setup are paid once. Not
    picklable and not shared between processes: one worker,
    one instance.
    """

    def __init__(
        self,
        *,
        decoder: Any,
        num_threads: int,
        max_batch_shots: int | None = None,
        detector_offset: np.ndarray | None = None,
        logical_offset: np.ndarray | None = None,
        memory_budget: Mapping[str, Any] | None = None,
    ) -> None:
        self._decoder = decoder
        self.memory_budget = None if memory_budget is None else dict(memory_budget)
        # The flips of the errors above probability 1/2, which the matrix holds as their complements: packed, and None
        # where there are none.
        self._offsets = [None if bits is None or not np.any(bits) else np.packbits(bits, bitorder="little")
                         for bits in (detector_offset, logical_offset)]
        #: The thread count every batch of this task is decoded at, the
        #: integer the wrapper resolved in this process. Diagnostic only.
        self.num_threads = int(num_threads)
        self._max_batch_shots = (
            None if max_batch_shots is None else int(max_batch_shots)
        )

    # -- the sinter.CompiledDecoder contract --------------------------------

    def decode_shots_bit_packed(
        self, *, bit_packed_detection_event_data: np.ndarray
    ) -> np.ndarray:
        """Predict observable flips for one bit-packed batch of shots.

        Parameters
        ----------
        bit_packed_detection_event_data : numpy.ndarray
            ``uint8`` array of shape ``(shots, ceil(detectors / 8))``,
            little-endian bit packed.

        Returns
        -------
        numpy.ndarray
            ``uint8`` array of shape ``(shots, ceil(observables / 8))``,
            little-endian bit packed.
        """
        rows, (detectors, observables) = bit_packed_detection_event_data, self._offsets
        if detectors is not None and not isinstance(rows, (list, tuple, bytes)):
            rows = np.asarray(rows)
            # batch_decode refuses rows of another form, which the flips would spread or convert.
            if rows.dtype == np.uint8 and rows.shape[1:] == detectors.shape:
                rows = rows ^ detectors
        limit = self._max_batch_shots or len(rows) or 1
        parts = [self._decoder.batch_decode(rows[start:start + limit], num_threads=self.num_threads, bit_packed=True)
                 for start in range(0, len(rows) or 1, limit)]
        flips: np.ndarray = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return flips if observables is None else flips ^ observables
