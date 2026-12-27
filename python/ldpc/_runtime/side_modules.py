"""Load ldpc._order, the extension module that imports ldpc._core and links a separate CPU runtime."""
from __future__ import annotations

import os
from functools import cache
from types import ModuleType

import numpy as np

from .. import _core
from .._decoders import classes as _classes
from . import cpu_affinity as _cpu_affinity


@cache
def open_core_team() -> None:
    """Run one two-thread OpenMP team in ldpc._core when ldpc._order has opened a pool.

    Each extension module tracks separately whether an OpenMP pool exists. Setting
    ldpc._core's flag makes any child forked later use single-thread teams in both
    modules. In a forked child this does nothing because the child inherits its
    parent's flags."""
    if os.getpid() != _cpu_affinity.STARTUP_PID:
        return
    h = _core.PCM(1, 2, [0, 2], [0, 1])
    stock = _classes.central_decoder_classes(_core)["BpDecoder"]
    stock(h, channel_probs=[0.1, 0.1], max_iterations=1).batch_decode(np.zeros((2, 1), dtype=np.uint8), num_threads=2)


@cache
def order_module() -> ModuleType:
    """Load and return ldpc._order for higher-order repairs on first use of order > 0. Any child forked afterwards
    runs single-thread teams in ldpc._order, and in ldpc._core once a pool has been opened."""
    from .. import _order

    # The runtime reads the live CPU mask, preserving any pin made since the first import (ldpc._core handles
    # import-time affinity restoration).
    _order._configure_runtime_cpu_topology([], False)
    # In a forked child the module may inherit a parent's OpenMP pool.
    if os.getpid() != _cpu_affinity.STARTUP_PID:
        _order._openmp_child_serial()
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=lambda: _order._openmp_pool_opened() and open_core_team(),
                            after_in_child=_order._openmp_child_serial)
    return _order
