# Static declarations of the five public classes
# `_decoders.classes.central_decoder_classes` builds at import;
# `tests/interface/test_typing_surface.py` keeps them equal to the runtime. The overload
# that accepts a window or a route of `Vibe` returns Any.
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._core import (
    BatchDetails,
    BpCheckUpdate,
    BpSchedule,
    PCM,
)
from ._decoders.repair import RepairFallback as RepairFallback
from ._decoders.repair import RepairMethod as RepairMethod
from ._decoders.plan_options import Backend as Backend
from ._decoders.plan_options import PlanPrecision as PlanPrecision
from .schedules import Axis as Axis
from .sector import SectorModel
import stim

Precision = Literal["f32", "f64", "i16", "i8"]
SolverPrecision = Literal["f32", "f64"]

_Bits = NDArray[np.uint8]
_Pcm = PCM | ArrayLike
_Problem = _Pcm | SectorModel | stim.Circuit | stim.DetectorErrorModel
_FractionalBits = int | np.integer[Any] | Literal["auto"] | None
_Count = int | np.integer[Any]
_Layers = Iterable[Iterable[int]] | None
_Priors = ArrayLike | None
_Llrs = Sequence[float] | NDArray[Any]

# Each class declares the members every one of its native lanes carries;
# lane-specific members read as Any.
class _Decoder:
    """Decoding: the observable predictions when observables were given, else the correction."""

    def __getattr__(self, name: str) -> Any: ...
    @property
    def bit_count(self) -> int: ...
    @property
    def check_count(self) -> int: ...
    @property
    def logical_count(self) -> int: ...
    @property
    def precision(self) -> str: ...
    @property
    def fractional_bits(self) -> int | None: ...
    @property
    def integer_bits(self) -> int | None: ...
    @property
    def has_logical_observables(self) -> bool: ...
    @property
    def converged(self) -> bool: ...
    @property
    def counters(self) -> dict[str, Any]: ...
    def configuration(self) -> dict[str, Any]: ...
    def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]: ...
    def decode(self, syndrome: ArrayLike, *, num_threads: int = 0) -> _Bits: ...
    def decode_correction(self, syndrome: ArrayLike, *, num_threads: int = 0) -> _Bits: ...
    @overload
    def batch_decode(self, syndromes: ArrayLike, *, num_threads: int = 0,
                     details: Literal[False] = False, bit_packed: bool = False) -> _Bits: ...
    @overload
    def batch_decode(self, syndromes: ArrayLike, *, num_threads: int = 0,
                     details: Literal[True], bit_packed: bool = False) -> tuple[_Bits, BatchDetails]: ...
    @overload
    def batch_decode_correction(self, syndromes: ArrayLike, *, num_threads: int = 0,
                                details: Literal[False] = False) -> _Bits: ...
    @overload
    def batch_decode_correction(self, syndromes: ArrayLike, *, num_threads: int = 0,
                                details: Literal[True]) -> tuple[_Bits, BatchDetails]: ...

class _Solver(_Decoder):
    """A standalone order-0 solver: batch outputs are bit matrices."""

    def decode(self, syndrome: ArrayLike, llrs: ArrayLike | None = None, *, num_threads: int = 0) -> _Bits: ...
    def decode_correction(self, syndrome: ArrayLike, llrs: ArrayLike | None = None, *, num_threads: int = 0) -> _Bits: ...

    @overload
    def batch_decode(self, syndromes: ArrayLike, *, num_threads: int = 0, details: Literal[False] = False,
                     llrs: ArrayLike | None = None, bit_packed: bool = False) -> _Bits: ...
    @overload
    def batch_decode(self, syndromes: ArrayLike, *, num_threads: int = 0, details: Literal[True],
                     llrs: ArrayLike | None = None, bit_packed: bool = False) -> tuple[_Bits, BatchDetails]: ...
    @overload
    def batch_decode_correction(self, syndromes: ArrayLike, *, num_threads: int = 0,
                                details: Literal[False] = False, llrs: ArrayLike | None = None) -> _Bits: ...
    @overload
    def batch_decode_correction(self, syndromes: ArrayLike, *, num_threads: int = 0,
                                details: Literal[True], llrs: ArrayLike | None = None) -> tuple[_Bits, BatchDetails]: ...
    def update_channel_probs(self, channel_probs: ArrayLike) -> None: ...
    def update_llrs(self, channel_llrs: float | _Llrs) -> None: ...

class _BpStage(_Decoder):
    """A BP-bearing decoder: its batch record carries the per-shot BP iterations."""

    @property
    def max_iterations(self) -> int: ...
    @property
    def iter(self) -> int: ...

class _BpRepair(_BpStage):
    """BP with one repair per failed shot."""

    @property
    def bp_converged(self) -> bool: ...
    @property
    def min_sum_normalization(self) -> float: ...
    @property
    def min_sum_offset(self) -> float: ...
    @property
    def schedule(self) -> BpSchedule: ...
    @property
    def check_update(self) -> BpCheckUpdate: ...
    @property
    def min_sum_clamp(self) -> float: ...
    @property
    def layered(self) -> bool: ...
    @property
    def llr_history(self) -> str: ...
    @property
    def log_prob_ratios(self) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def update_channel_probs(self, channel_probs: ArrayLike) -> None: ...
    def update_llrs(self, channel_llrs: float | _Llrs) -> None: ...

class BpDecoder(_BpStage):
    """Belief propagation on a binary parity-check matrix."""

    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full"] | None = None, passes: None = None, iterations_per_pass: None = None,
        partition: None = None, prior_policy: None = None, hard_reweight_weight: None = None,
        channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: Precision = "f32", schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: None = None, window: None = None, commit: None = None, rounds: None = None,
        **options: Any
    ) -> BpDecoder: ...
    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full", "sector_passing"] | None = None, passes: _Count | None = None,
        iterations_per_pass: Iterable[int] | None = None,
        partition: Sequence[int] | Mapping[int, int] | Callable[..., int] | None = None,
        prior_policy: Literal["feedback", "hard_reweight"] | None = None, hard_reweight_weight: float | None = None,
        channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: Precision = "f32", schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: ArrayLike | None = None, window: _Count | None = None,
        commit: _Count | None = None, rounds: _Count | None = None,
        **options: Any
    ) -> Any: ...
    @property
    def schedule(self) -> BpSchedule: ...
    @property
    def check_update(self) -> BpCheckUpdate: ...
    @property
    def min_sum_offset(self) -> float: ...
    @property
    def min_sum_normalization(self) -> float: ...
    @property
    def min_sum_clamp(self) -> float: ...
    @property
    def layered(self) -> bool: ...
    @property
    def log_prob_ratios(self) -> NDArray[np.float32] | NDArray[np.float64]: ...
    def update_channel_probs(self, channel_probs: ArrayLike) -> None: ...
    def update_llrs(self, channel_llrs: float | _Llrs) -> None: ...

class BpOsdDecoder(_BpRepair):
    """Belief propagation with one OSD repair per failed shot, at order 0 unless ``osd_order`` names a higher one."""

    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full"] | None = None, passes: None = None, iterations_per_pass: None = None,
        partition: None = None, prior_policy: None = None, hard_reweight_weight: None = None,
        channel_probs: _Priors = None,
        channel_llrs: _Llrs | None = None,
        precision: Precision | None = None, schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: None = None, window: None = None, commit: None = None, rounds: None = None,
        **options: Any
    ) -> BpOsdDecoder: ...
    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full", "sector_passing"] | None = None, passes: _Count | None = None,
        iterations_per_pass: Iterable[int] | None = None,
        partition: Sequence[int] | Mapping[int, int] | Callable[..., int] | None = None,
        prior_policy: Literal["feedback", "hard_reweight"] | None = None, hard_reweight_weight: float | None = None,
        channel_probs: _Priors = None,
        channel_llrs: _Llrs | None = None,
        precision: Precision | None = None, schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: ArrayLike | None = None, window: _Count | None = None,
        commit: _Count | None = None, rounds: _Count | None = None,
        **options: Any
    ) -> Any: ...
    @property
    def refinement(self) -> int: ...
    @property
    def osd_method(self) -> str: ...
    @property
    def osd_order(self) -> int: ...
    @property
    def osd_invocations(self) -> int: ...

class BpLsdDecoder(_BpRepair):
    """Belief propagation with one LSD repair per failed shot, at order 0 unless ``lsd_order`` names a higher one."""

    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full"] | None = None, passes: None = None, iterations_per_pass: None = None,
        partition: None = None, prior_policy: None = None, hard_reweight_weight: None = None,
        channel_probs: _Priors = None,
        channel_llrs: _Llrs | None = None,
        precision: Precision | None = None, schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: None = None, window: None = None, commit: None = None, rounds: None = None,
        **options: Any
    ) -> BpLsdDecoder: ...
    @overload
    def __new__(
        cls, problem: _Problem, *,
        method: Literal["full", "sector_passing"] | None = None, passes: _Count | None = None,
        iterations_per_pass: Iterable[int] | None = None,
        partition: Sequence[int] | Mapping[int, int] | Callable[..., int] | None = None,
        prior_policy: Literal["feedback", "hard_reweight"] | None = None, hard_reweight_weight: float | None = None,
        channel_probs: _Priors = None,
        channel_llrs: _Llrs | None = None,
        precision: Precision | None = None, schedule: BpSchedule | str | None = None,
        check_update: BpCheckUpdate | str | None = None,
        layered: bool | None = None,
        layers: _Layers = None, backend: Backend = "auto", max_iterations: _Count | None = None,
        logical_observables: _Pcm | None = None,
        fractional_bits: _FractionalBits = None,
        detector_rounds: ArrayLike | None = None, window: _Count | None = None,
        commit: _Count | None = None, rounds: _Count | None = None,
        **options: Any
    ) -> Any: ...
    @property
    def bits_per_step(self) -> int: ...
    @property
    def refinement(self) -> int: ...
    @property
    def lsd_method(self) -> str: ...
    @property
    def lsd_order(self) -> int: ...
    @property
    def lsd_invocations(self) -> int: ...

class OsdDecoder(_Solver):
    """Standalone order-0 ordered-statistics decoding."""

    @overload
    def __new__(
        cls, problem: _Problem, *, channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: SolverPrecision = "f32", backend: Backend = "auto",
        logical_observables: _Pcm | None = None,
        detector_rounds: None = None, window: None = None, commit: None = None, rounds: None = None,
        **options: Any
    ) -> OsdDecoder: ...
    @overload
    def __new__(
        cls, problem: _Problem, *, channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: SolverPrecision = "f32", backend: Backend = "auto",
        logical_observables: _Pcm | None = None,
        detector_rounds: ArrayLike | None = None, window: _Count | None = None,
        commit: _Count | None = None, rounds: _Count | None = None,
        **options: Any
    ) -> Any: ...
    @property
    def refinement(self) -> int: ...

class LsdDecoder(_Solver):
    """Standalone order-0 localised-statistics decoding."""

    @overload
    def __new__(
        cls, problem: _Problem, *, channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: SolverPrecision = "f32", backend: Backend = "auto",
        logical_observables: _Pcm | None = None,
        detector_rounds: None = None, window: None = None, commit: None = None, rounds: None = None,
        **options: Any
    ) -> LsdDecoder: ...
    @overload
    def __new__(
        cls, problem: _Problem, *, channel_probs: _Priors = None, channel_llrs: _Llrs | None = None,
        precision: SolverPrecision = "f32", backend: Backend = "auto",
        logical_observables: _Pcm | None = None,
        detector_rounds: ArrayLike | None = None, window: _Count | None = None,
        commit: _Count | None = None, rounds: _Count | None = None,
        **options: Any
    ) -> Any: ...
    @property
    def bits_per_step(self) -> int: ...
    @property
    def refinement(self) -> int: ...
