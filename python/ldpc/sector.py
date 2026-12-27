"""Prepare sector models and decode detector error models by sector passing.

``ldpc.Vibe`` returns a sector-passing decoder for a ``SectorModel``::

    import ldpc
    from ldpc.sector import SectorModel

    model = SectorModel.from_circuit(circuit)
    decoder = ldpc.Vibe(model, passes=3, ensemble_size=2)
    predictions, details = decoder.batch_decode(detector_samples, details=True)

The model
---------
A ``SectorModel`` holds a check matrix for each sector. A fault touching both sectors has a column in each, and the
decoder passes results between them. ``model.describe()`` shows the matrices, and ``decoder.explain()`` shows the
settings.

The split
---------
The sectors are numbered 0 and 1. On a circuit, gates and detector coordinates identify X checks (sector 0) and Z
checks (sector 1). When only the two-way split is known, sector 0 holds detector 0. All applicable rules must agree.
Pass ``partition=`` to give a custom split as labels or a function of detector index and coordinates. It is used as
given.

Outputs
-------
For a batch with ``details=True``, ``converged`` records whether each shot satisfies the checks selected by ``proof=``.
Unresolved shots still get a best-effort row. Benchmarks and Sinter score the predictions, so an unresolved shot counts
as a failure when its prediction is wrong (:mod:`ldpc.sinter_decoder`).
"""

from __future__ import annotations

from ._sector.decoder import SECTOR_ROUTES as _ROUTES, _SectorDecoder as _SectorDecoder
from ._sector.model import SectorModel
from ._sector.split import find_partition, split_detectors

__all__ = ["SECTOR_ROUTES", "SectorModel", "find_partition", "split_detectors"]

#: Route byte -> name, in the native enumeration order.
SECTOR_ROUTES: tuple[str, ...] = _ROUTES
