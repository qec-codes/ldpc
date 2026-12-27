"""A memory-sized chunk under a cgroup memory limit: no OOM, no refusal.

The throughput chunk is sized from the process's memory share, and a cgroup-v2
``memory.max`` is one of the domains that share reads. A child decodes eight
budget-priced chunks' worth of shots inside a ``systemd-run --user --scope``
whose ``MemoryMax`` leaves room for half of one such chunk: the call must
complete, publish what the unconstrained call publishes and run chunks smaller
than ``c0``. Skipped where a user scope with a memory limit cannot be created.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import ldpc
from _subprocess import package_environment  # noqa: E402
from _helpers import ensemble_native, runtime_worker_ceiling, skip_without_forced_simd  # noqa: E402

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[2]

_CHILD = r"""
import hashlib, json, resource, sys
import numpy as np
import ldpc.utils
sys.path.insert(0, sys.argv[1] + "/tests")
from _circuits import sampled_problem

threads = int(sys.argv[2])
pcm, probs, rows = sampled_problem("surface_uniform_d5_x_p1e-3")
rows = rows[rows.any(axis=1)]
shots = np.ascontiguousarray(np.resize(rows, (int(sys.argv[3]), rows.shape[1])))
decoder = ldpc._EnsembleBpDecoder(problem=pcm[:, :1500].copy(), channel_probs=probs[:1500], ensemble_size=64,
                                   max_iterations=5, seed=24301, collect_statistics=True)
decoder.batch_decode(shots[:64], num_threads=threads)
with open("/proc/self/status") as status:
    rss = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmRSS:"))
rows, details = decoder.batch_decode(shots, num_threads=threads, details=True)
info = (rows, details.iterations, details.converged, details.selected_member)
def digest(fields):
    state = hashlib.sha256()
    for field in fields:
        state.update(np.ascontiguousarray(field))
    return state.hexdigest()
print(json.dumps(dict(
    core=ldpc._core.__file__, rss=rss, decoded=digest(info),
    chunk=max(decoder.counters['executed_chunk_shots'], default=0),
    reason=decoder.counters['auto_fallback_reason'])))
"""


def _run(threads, shots, memory_max=None):
    command = [sys.executable, "-c", _CHILD, str(_ROOT), str(threads), str(shots)]
    if memory_max is not None:
        command = ["systemd-run", "--user", "--scope", "--quiet",
                   "-p", f"MemoryMax={memory_max}", "-p", "MemorySwapMax=0",
                   "--"] + command
    return subprocess.run(command, capture_output=True, text=True, env=package_environment(), timeout=900)


@pytest.mark.skipif(any(name in os.environ.get("LD_PRELOAD", "") for name in ("asan", "tsan")),
                    reason="a preloaded sanitizer runtime maps its own memory under the memory limit")
def test_a_memory_limited_call_completes_with_a_smaller_chunk() -> None:
    skip_without_forced_simd()
    if not sys.platform.startswith("linux") or shutil.which("systemd-run") is None:
        pytest.skip("needs Linux and systemd-run")
    probe = subprocess.run(
        ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=1G",
         "-p", "MemorySwapMax=0", "--", "true"],
        capture_output=True, text=True, timeout=60)
    if probe.returncode != 0:
        pytest.skip(f"no memory-limited user scope here: {probe.stderr.strip()}")
    threads = min(runtime_worker_ceiling(), 8)
    pcm_bits, checks = 1500, 120  # of the code's 1,679: rows short enough that Auto takes lanes on NEON too
    # c0 is the chunk the 192 MiB budget prices with statistics on (every
    # member's row stored); eight of them make the batch.
    c0 = ldpc._core.serial_ensemble_chunk_capacity(
        threads, 64, pcm_bits, checks, 1, 32, 4,
        ensemble_native.SerialEnsembleChunkByteBudget.Throughput, pcm_bits * 4)
    price = ldpc._core.serial_ensemble_chunk_per_shot_bytes(64, pcm_bits, checks, 1) + pcm_bits * 4
    shots = 8 * c0
    free = _run(threads, shots)
    assert free.returncode == 0, free.stderr
    reference = json.loads(free.stdout.strip().splitlines()[-1])
    assert reference["core"] == ldpc._core.__file__
    # Room for half of one c0 chunk above the warm process, plus the call's
    # own output rows and per-shot records.
    limit = reference["rss"] + c0 * price // 2 + shots * (pcm_bits + 64)
    limited = _run(threads, shots, limit)
    assert limited.returncode == 0, limited.stderr
    result = json.loads(limited.stdout.strip().splitlines()[-1])
    assert result["core"] == reference["core"]
    assert result["decoded"] == reference["decoded"]
    assert result["chunk"] < c0 <= reference["chunk"], (result, reference, c0)
