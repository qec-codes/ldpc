"""Run the package's decoders in Sinter.

``SinterDecoder(Class, **keywords)`` wraps a decoder class, ``sinter_decoders`` builds the decoder dictionary for
``sinter.collect``, and ``SinterSampler`` runs CPU and GPU workers on the same tasks. ``import ldpc`` does not import
this module. Install Sinter with ``pip install sinter``::

    import ldpc
    import sinter
    from ldpc.sinter_decoder import SinterDecoder, sinter_decoders

    task = sinter.Task(circuit=circuit, detector_error_model=circuit.detector_error_model())
    stats = sinter.collect(num_workers=4, max_shots=100_000, tasks=[task], decoders=["ldpc_vibe"],
                           custom_decoders=sinter_decoders(SinterDecoder(ldpc.Vibe)))

In a script, call ``sinter.collect`` under ``if __name__ == "__main__":``, because the workers import the script.
The ``sinter`` CLI discovers ``Vibe``, ``BpLsdDecoder`` and ``BpOsdDecoder`` directly through ``sinter_decoders``::

    sinter collect --circuits circuit.stim --decoders ldpc_vibe --max_shots 100000 \\
        --custom_decoders_module_function "ldpc.sinter_decoder:sinter_decoders"

Names
-----
The name depends on the class, ``method`` and ``repair``, at every precision:

* ``ldpc_vibe``, ``ldpc_vibe_osd`` and ``ldpc_vibe_bp``: ``Vibe`` with LSD, OSD and no repair;
* ``ldpc_vibe_sector``: ``Vibe`` with ``method='sector_passing'`` and LSD, ``ldpc_vibe_{K}_pass`` with ``passes=K``;
* ``ldpc_vibe_full``, ``ldpc_vibe_full_osd`` and ``ldpc_vibe_full_bp``: ``Vibe`` with ``method='full'``;
* ``ldpc_bp_lsd``, ``ldpc_bp_osd`` and ``ldpc_bp``: the BP classes, with ``_sector`` or ``_{K}_pass`` at the end
  for ``method='sector_passing'``.

``SinterDecoder(...).name`` is ``None`` for other configurations, such as windows, orders above 0 or ``backend``
outside sector passing. Register those in ``aliases``.

Speed
-----
Sinter runs one process per worker on a single thread by default. Set ``num_threads`` to use more threads. Sinter pins
worker k to CPU k unless ``allowed_cpu_affinity_ids`` is passed to ``sinter.collect`` (pass ``[]`` to disable
pinning). Sinter caps batches at 1,024 shots unless ``max_batch_size`` is raised, which GPUs require. See
``docs/sinter.md`` for settings.
"""

from __future__ import annotations

import re
from typing import Mapping

try:  # pragma: no cover - exercised only on installs without the extra
    import sinter  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise ImportError(
        "ldpc.sinter_decoder needs the optional 'sinter' package (which "
        "brings 'stim'); install it with `pip install sinter`. Importing "
        "ldpc itself does not require it."
    ) from _missing

from ._sinter.adapter import FULL_NAMES, PLAIN_NAMES, VIBE_NAMES, SinterDecoder
from ._sinter.sampler import SinterSampler

__all__ = [
    "SinterDecoder",
    "SinterSampler",
    "sinter_decoders",
]

#: The registered names a registry files only against the configuration that carries each; a sector route's is
#: ``ldpc_vibe_sector`` or ``ldpc_vibe_{passes}_pass``, and a BP class's opens with the class's name.
_REGISTERED_NAMES = frozenset((*FULL_NAMES.values(), *PLAIN_NAMES.values(), *VIBE_NAMES.values()))
_SECTOR_NAME = re.compile(rf"(ldpc_vibe|{'|'.join(PLAIN_NAMES.values())})_(sector|[0-9]+_pass)")


def _described(value: object) -> str:
    """What the caller passed; a decoder class comes with the call that makes a Sinter decoder of it."""
    if isinstance(value, type):
        return f"the class {value.__name__}: pass SinterDecoder({value.__name__})"
    return type(value).__name__


def _refuse_other(decoder: object) -> None:
    if not isinstance(decoder, (SinterDecoder, SinterSampler)):
        raise TypeError(
            f"expected an ldpc sinter decoder, got {_described(decoder)}"
        )


def _register(result: dict[str, SinterDecoder | SinterSampler], alias: str,
              decoder: SinterDecoder | SinterSampler) -> None:
    """File one decoder under one name; a taken name, or a registered name of another configuration, is refused."""
    if not isinstance(alias, str):
        raise TypeError("decoder alias must be a string")
    if not alias or alias.strip() != alias:
        raise ValueError("decoder alias must be a non-empty trimmed string")
    _refuse_other(decoder)
    if alias in result:
        raise ValueError(f"duplicate decoder alias {alias!r}")
    if (alias in _REGISTERED_NAMES or _SECTOR_NAME.fullmatch(alias)) and alias != decoder.name:
        label = (f"SinterDecoder({decoder.decoder_class}, ...), registered as {decoder.name!r}"
                 if decoder.name is not None
                 else f"SinterDecoder({decoder.decoder_class}, ...), which has no registered name")
        raise ValueError(f"registered name {alias!r} cannot alias {label}; use a distinct profile alias")
    result[alias] = decoder


def sinter_decoders(
    *decoders: SinterDecoder | SinterSampler,
    aliases: Mapping[str, SinterDecoder | SinterSampler] | None = None,
) -> dict[str, SinterDecoder | SinterSampler]:
    """Build a decoder dictionary for ``custom_decoders`` in :func:`sinter.collect`.

    Parameters
    ----------
    *decoders : SinterDecoder or SinterSampler
        Decoders to register under their standard ``name``. If neither ``decoders``
        nor ``aliases`` is given, registers default ``Vibe``, ``BpLsdDecoder`` and
        ``BpOsdDecoder``.
    aliases : mapping, optional
        Mapping from custom names to decoders, used to compare settings of one class
        or register a decoder whose ``name`` is ``None``.

    Returns
    -------
    dict
        Mapping from decoder name to decoder instance.

    Raises
    ------
    TypeError, ValueError
        If an entry is not a Sinter decoder from this package or a name is given twice.

    Examples
    --------
    >>> from ldpc import Vibe
    >>> from ldpc.sinter_decoder import SinterDecoder, sinter_decoders
    >>> few, many = SinterDecoder(Vibe, ensemble_size=2), SinterDecoder(Vibe, ensemble_size=16)
    >>> sorted(sinter_decoders(aliases={"vibe-2": few, "vibe-16": many}))
    ['vibe-16', 'vibe-2']
    """
    if not (decoders or aliases):
        import ldpc

        decoders = tuple(SinterDecoder(cls) for cls in (ldpc.Vibe, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder))
    result: dict[str, SinterDecoder | SinterSampler] = {}
    if aliases is not None:
        if not isinstance(aliases, Mapping):
            raise TypeError("aliases must be a mapping from names to decoders")
        for alias, decoder in aliases.items():
            _register(result, alias, decoder)

    for decoder in decoders:
        _refuse_other(decoder)
        if decoder.name is None:
            raise ValueError(
                f"{type(decoder).__name__}({decoder.decoder_class}, ...) with these keywords (a window, a backend, a split, a "
                "higher order or a standalone solver) has no name of its own: file it under an alias, "
                "sinter_decoders(aliases={'my name': decoder})"
            )
        if decoder.name in result:
            raise ValueError(
                f"two decoders were given for the name {decoder.name!r}; each "
                "name maps to exactly one configuration per collection run"
            )
        _register(result, decoder.name, decoder)
    return result
