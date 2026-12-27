"""Implement ``update_channel_probs`` and ``update_llrs`` for Python-composed decoders (sector passing and windows).

When possible, ``update_llrs`` writes new values directly into the compiled decoders via ``_llr_writer``.
``update_channel_probs``, and ``update_llrs`` when an in-place update is not possible, rebuild the decoder with
``_rebuild`` and copy the new instance's state. ``update_llrs`` then writes the exact ratios into the rebuilt decoder.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from .resolve import refuse_non_probability


def compiled_columns(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``SectorModel`` parent indices that appear as columns in ``compile_dem``, in column order, and a
    boolean array marking parents with probability above 1/2 (stored as complements)."""
    probabilities = model._probabilities()
    detected = np.diff(model._targets()[0]) > 0
    columns = np.flatnonzero(detected & (probabilities > 0) & (probabilities < 1))
    return columns, probabilities[columns] > 0.5


class Updatable:
    """Base class for Python-composed decoders. Construction sets the attributes below, and decoding reads none."""

    #: Builds the decoder again: from the ``SectorModel`` with new priors, or from a matrix and ``channel_probs``.
    _rebuild: Any
    #: The ``SectorModel`` that the decoder decodes, None for a matrix.
    _model: Any = None
    #: Which parents an update names: None for all of them, ``"compiled"`` for the columns of ``compile_dem``, which the
    #: first update reads and keeps (``compiled_columns``).
    _columns: Any = None
    #: What ``update_llrs`` calls with its argument, made by the first call (``_named_writer``).
    _write_llrs: Any = None
    #: Whether ``update_llrs`` has written priors that ``_model`` does not hold.
    _model_behind: bool = False

    def update_channel_probs(self, channel_probs: Any) -> None:
        """Change the error probability of every fault.

        The decoder then behaves like a new one built with these probabilities, keeping the problem, split and
        options. Do not use the decoder from other threads during this call.

        Parameters
        ----------
        channel_probs : float or array_like of float, shape (faults,)
            One probability from 0 to 1 per fault, or one value for all faults. Order them as
            ``ldpc.dem.compile_dem(problem).channel_probs`` for a circuit or detector error model, as the columns for a
            matrix, or as ``model.parents`` for a ``SectorModel``.

        Raises
        ------
        ValueError
            If the count does not match, or a probability is NaN, outside 0 to 1, or rejected by the decoder. The
            decoder is left unchanged.
        RuntimeError
            If a stream on this decoder is open.
        """
        count, values = self._named()[2], np.asarray(channel_probs, dtype=np.float64)
        if values.ndim and values.shape != (count,):
            raise ValueError("update_channel_probs: channel_probs takes one probability for each of the "
                             f"{count} faults of the problem; got shape {values.shape}")
        refuse_non_probability("update_channel_probs", "channel_probs", values, "to update_llrs()")
        self._decode_with("update_channel_probs", values)

    def update_llrs(self, channel_llrs: Any) -> None:
        """Change the log-likelihood ratio of every fault, without checks.

        The decoder then behaves like a new one built with these ratios. The CPU uses them directly, while CUDA
        converts them to probabilities ``1 / (1 + exp(llr))``. Pass one ratio per fault, from 1e-5 to 27
        (probabilities from 2e-12 to just below 1/2). Values and array length are not checked. Use
        :meth:`update_channel_probs` for checked updates.

        A contiguous ``float64`` or ``float32`` NumPy array is fastest, even with integer messages. When possible, the
        call updates the existing decoder in place and keeps any step chosen by ``fractional_bits='auto'``. It rebuilds
        the decoder and recomputes that step on CUDA, after ``copy.copy``, and when windows sharing a decoder get
        different ratios. Sector passing can also need this when a fault's old probability was 0, 1 or above 1/2.

        Do not use the decoder from other threads during this call. Copies of a windowed decoder share its stream until
        one is updated. Close the stream before updating either copy.

        Parameters
        ----------
        channel_llrs : float or array_like of float, shape (faults,)
            ``log((1 - p) / p)`` for each fault, or one number for all, in the order of :meth:`update_channel_probs`.

        Raises
        ------
        RuntimeError
            If a stream on this decoder is open, or if an integer format cannot distinguish different ratios on
            identical columns. The decoder is left unchanged.
        """
        if self._stream_open():
            raise RuntimeError("update_llrs: close the open stream of this decoder first")
        if self._write_llrs is None:
            self._write_llrs = self._named_writer()
        if self._write_llrs(channel_llrs):
            self._model_behind = True
            return
        with np.errstate(over="ignore"):
            values = 1 / (1 + np.exp(np.asarray(channel_llrs, dtype=np.float64)))
        # Inside 0 and 1, NaN too, and so is a complement: the model keeps its structure, and its sorts read numbers.
        above_half = self._named()[1]
        least, most = np.where(above_half, 2**-53, 1e-300), np.where(above_half, 0.5, 1) - 2**-53
        self._decode_with("update_llrs", np.fmin(np.fmax(values, least), most))
        self._write_llrs = self._named_writer(built=True)
        self._model_behind = self._write_llrs(channel_llrs)  # the ratios themselves, which a probability rounds

    def __copy__(self) -> Any:
        """Return a copy sharing the compiled decoder. Both rebuild their own decoder on their next update."""
        self._write_llrs, twin = lambda values: False, type(self).__new__(type(self))
        vars(twin).update(vars(self))
        return twin

    def _llr_writer(self, built: bool = False) -> Any:
        """Return a callable that writes per-parent or per-column LLRs in place, or ``None`` if rebuilding is always
        required. The callable returns ``False`` when the decoder must be rebuilt. ``built`` is ``True`` right after a
        rebuild for the current update."""
        return None

    def _named_writer(self, built: bool = False) -> Any:
        """Return a wrapper around ``_llr_writer`` for ``update_llrs`` that returns ``True`` on an in-place write."""
        write = self._llr_writer(built)
        if write is None:
            return lambda values: False
        index, complement, count = self._named()
        if self._model is None:
            index = None
        else:
            probabilities = self._model._probabilities()
            named = probabilities[index]
            if np.any((named <= 0) | (named >= 1) | ((named > 0.5) != complement)):
                return lambda values: False  # the new decoder has other faults at 0 or 1, or other paths
            order = np.arange(probabilities.size)
            if not np.any(complement) and np.array_equal(order[index], order):
                index = None
            else:  # the parents that no fault names keep their numbers
                sign = np.where(complement, -1.0, 1.0) * np.ones(count)
                with np.errstate(divide="ignore"):
                    every = np.log1p(-probabilities) - np.log(probabilities)

        def written(values: Any) -> bool:
            values = np.asarray(values)
            if values.dtype not in (np.float32, np.float64) or not values.flags.c_contiguous:
                values = np.array(values, np.float64)
            if values.ndim == 0:
                values = np.full(count, values)
            if index is not None:
                values, named = every.copy(), values[:count]
                values[index[:named.size]] = sign[:named.size] * named
            return write(values) is not False

        return written

    def _named(self) -> tuple[Any, Any, int]:
        """Return the updated fault indices, their complement flags, and the fault count."""
        if self._model is None:
            return slice(None), False, self._matrix_columns()
        if self._columns is None:
            return slice(None), False, self._model._probabilities().size
        if isinstance(self._columns, str):
            self._columns = compiled_columns(self._model)
        return *self._columns, len(self._columns[0])

    def _decode_with(self, method: str, values: np.ndarray) -> None:
        """Rebuild the decoder with probabilities ``values`` (scalar or per-fault) for public call ``method``."""
        if self._stream_open():
            raise RuntimeError(f"{method}: close the open stream of this decoder first")
        with contextlib.suppress(ValueError):  # the CPU, and a window on a matrix, have nothing to free
            self.trim()  # type: ignore[attr-defined]
        index, complement, count = self._named()
        priors = np.empty(count) if self._model is None else self._model._probabilities().copy()
        priors[index] = np.where(complement, 1 - values, values) if np.any(complement) else values
        self._take(self._built_again(None if self._model is None else self._model._with_probabilities(priors), priors))

    def _matrix_columns(self) -> int:
        """Return the number of matrix columns when decoding without a model."""
        raise NotImplementedError

    def _stream_open(self) -> bool:
        """Return whether this decoder has an open stream."""
        return False

    def _built_again(self, model: Any, probabilities: Any = None) -> Any:
        """Rebuild the decoder in its original context with warnings suppressed."""
        from .._runtime import path_capacity as _path_capacity
        from . import quantization as _quantization, records as _records

        recording = _records.recording() if hasattr(self, "_vibe_configuration") else contextlib.nullcontext()
        with recording, _records.explain_route(getattr(self, "_route", None)), _path_capacity.quiet(), \
                _quantization.suppressed():
            return self._rebuild(model) if model is not None else self._rebuild_matrix(probabilities)

    def _rebuild_matrix(self, probabilities: np.ndarray) -> Any:
        """Rebuild the decoder on its stored matrix with new ``probabilities``."""
        raise NotImplementedError

    def _take(self, fresh: Any) -> None:
        """Adopt the state of ``fresh`` while keeping this decoder's record, construction, rebuild hook and public
        attributes."""
        kept = {key: value for key, value in vars(self).items()
                if not key.startswith("_") or key in ("_construction", "_vibe_configuration", "_rebuild")}
        if "_vibe_configuration" in kept:
            kept["_vibe_configuration"] = {**kept["_vibe_configuration"], **getattr(fresh, "_vibe_resolved", {})}
        self.__class__, self.__dict__ = type(fresh), {**vars(fresh), **kept, "_columns": self._columns}
