"""Settings of the test session: the folders on the path, the warnings that no test means, and the refusals of a host without
a CUDA device or a build without OpenMP."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import pytest

from _helpers import openmp_runtime as _openmp_runtime

# A test may take a problem from a file of another folder, and a child process the helpers of this one.
_FOLDERS = [str(folder) for folder in sorted(Path(__file__).parent.iterdir()) if any(folder.glob("test_*.py"))]
sys.path.extend(_FOLDERS)
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).parent), *_FOLDERS, os.environ.get("PYTHONPATH")]))

#: The warnings that small problems raise on purpose. A test that reads one records it whatever is ignored outside.
WARNINGS = ("ignore::ldpc.QuantizationWarning", "ignore::ldpc.PathOversubscriptionWarning",
            "ignore:partition. every detector is in sector")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for warning in WARNINGS:
            item.add_marker(pytest.mark.filterwarnings(warning))


#: The CUDA runtime's sentence when a CUDA build runs in a process that sees no device.
_NO_CUDA_DEVICE = "no CUDA-capable device is detected"
#: The library's sentence when a build without OpenMP is asked for an OpenMP-only executor
#: (``PathParallelLatency``, ``AsyncMemberCohort``).
_NO_OPENMP_BUILD = "requires a build with OpenMP support"
_openmp_linked: bool | None = None


def _built_without_openmp() -> bool:
    """True when the extension under test links no OpenMP runtime, read once per session.

    The probe of ``_helpers.omp_worker_budget``: ``omp_get_max_threads`` is not
    reachable from ``ldpc._core`` in a build without OpenMP.
    """
    global _openmp_linked
    if _openmp_linked is None:
        try:
            _openmp_runtime().omp_get_max_threads
            _openmp_linked = True
        except (AttributeError, OSError):
            _openmp_linked = False
    return not _openmp_linked


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
    """A test that reaches a CUDA owner in a process with no visible device is a skip,
    and so is a test that asks a build without OpenMP for an OpenMP-only executor.

    A CUDA build run with ``CUDA_VISIBLE_DEVICES`` empty refuses device selection with the
    runtime's no-device sentence, and a build without OpenMP refuses the path-parallel and
    asynchronous-cohort executors with its own sentence; that is the host or the build
    answering. On a build that links OpenMP the sentence is a failure.
    """
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None and _NO_CUDA_DEVICE in str(call.excinfo.value):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"Skipped: CUDA device unavailable ({_NO_CUDA_DEVICE})")
    elif (report.failed and call.excinfo is not None and call.excinfo.errisinstance(RuntimeError)
          and _NO_OPENMP_BUILD in str(call.excinfo.value) and _built_without_openmp()):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"Skipped: a build without OpenMP ({call.excinfo.value})")


@pytest.fixture
def fresh_quantization_registry():
    """An empty record of the quantisation warnings given in this process, before and after the test."""
    from ldpc._decoders import quantization

    quantization._reset_registry()
    yield
    quantization._reset_registry()
