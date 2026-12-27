"""Decode binary syndromes from a parity-check matrix, Stim circuit or detector error model.

Use ``BpDecoder`` for belief propagation (BP). ``BpLsdDecoder`` and
``BpOsdDecoder`` repair shots that BP leaves unresolved with localised or
ordered statistics decoding. ``LsdDecoder`` and ``OsdDecoder`` run the respective
order-zero solvers directly.

``Vibe`` runs several BP decoders on each shot. On a circuit or detector error
model it passes information between the X and Z sectors when it can separate
them. On a matrix it decodes the matrix as given.

For a matrix, ``decode(syndrome)`` returns a correction unless you supply
``logical_observables``, in which case it predicts those observables. Circuits
and detector error models carry their own observables. Use
``rows, details = decoder.batch_decode(syndromes, details=True)`` and check
``details.converged`` for each shot. An unresolved shot still produces a row.

CPU execution is the default. Each constructor documents its precision
and backend options, including ``backend='cuda'`` where supported.

Use recommended to tune a decoder, sinter_decoder for Sinter, dem for
matrix extraction, sector for detector partitions, window for streams,
mod2 for binary linear algebra and codes for check matrices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any as _Any

# OpenMP may bind the calling thread when _core loads. Capture affinity first.
from ._runtime import cpu_affinity as _cpu_affinity
from ._decoders import classes as _classes
from . import _core as _native_core

from ._core import (
    _configure_runtime_cpu_topology,
    BpCheckUpdate,
    BpSchedule,
    PCM,
    BatchDetails,
    simd_backend,
    memory_budget,
)

_classes.install_public_decoder_exports(globals(), _native_core)
if TYPE_CHECKING:
    __version__: str
    from . import codes as codes, dem as dem, mod2 as mod2, protograph as protograph, schedules as schedules
    from . import sector as sector, sinter_decoder as sinter_decoder, utils as utils, window as window
    from ._central import (
        BpDecoder,
        BpLsdDecoder,
        BpOsdDecoder,
        LsdDecoder,
        OsdDecoder,
    )

# The thread rules query the native runtime during import.
_configure_runtime_cpu_topology(
    sorted(_cpu_affinity.STARTUP_CPUS or ()),
    _cpu_affinity.openmp_binding_requested(),
)
from ._decoders.quantization import QuantizationWarning
from ._runtime.path_capacity import PathOversubscriptionWarning
from . import recommended as recommended
from ._runtime import version2 as _version2
from ._decoders.vibe import Vibe


def _decoder_support_matrix() -> dict[str, dict[str, _Any]]:
    """Return an independent report for each registered central decoder.

    Keys include the five single decoder names and the native registry names
    of the three private matrix ensembles that ``Vibe`` builds. Each report lists
    the supported precisions. The ``cuda`` entry appears
    when the build provides that backend.

    Returns
    -------
    dict
        One report per decoder name, as described above.
    """
    return _classes._decoder_support_matrix(_native_core)


def capabilities() -> list[dict[str, _Any]]:
    """List the CPU SIMD implementations written for specific instruction sets.

    Each dictionary gives the ``family``, ``precision``, ``route``, ``axis``, ``isa``
    (instruction set), source file (``object``) and ``lane_width``. ``used_by`` lists the
    families that use it. ``ensemble_constraints`` describes member restrictions.

    Check ``compiled`` for build support and ``runtime_available`` for availability
    under the CPU, operating system and ``LDPC_SIMD_BACKEND`` cap. Scalar
    implementations are always present and are not listed. A decoder's
    ``explain()`` reports its own selection.

    Returns
    -------
    list of dict
        One dictionary per implementation, with the keys above.
    """
    return _native_core._route_capabilities()


__all__ = [
    "BpDecoder",
    "OsdDecoder",
    "LsdDecoder",
    "BpOsdDecoder",
    "BpLsdDecoder",
    "PCM",
    "memory_budget",
    "BpCheckUpdate",
    "BpSchedule",
    "simd_backend",
    "capabilities",
    "QuantizationWarning",
    "PathOversubscriptionWarning",
    "Vibe",
    "recommended",
    "BatchDetails",
]


#: The public modules, each loaded where ``ldpc.<name>`` is first read.
_MODULES = ("codes", "dem", "mod2", "protograph", "recommended", "schedules", "sector", "sinter_decoder", "utils",
            "window")

if not TYPE_CHECKING:  # a type checker would take any name from a module with __getattr__
    def __getattr__(name: str) -> _Any:
        # Read on first use: decoding does not need the package metadata.
        if name == "__version__":
            from importlib.metadata import version

            return globals().setdefault(name, version("ldpc"))
        if name in _MODULES:
            from importlib import import_module

            try:
                return import_module(f"{__name__}.{name}")
            except ImportError as error:  # sinter_decoder without sinter: hasattr() and help() go on without it
                raise AttributeError(str(error)) from error
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_MODULES, "__version__"})
