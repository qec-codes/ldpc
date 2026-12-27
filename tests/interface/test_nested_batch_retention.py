"""A batch given as a list of rows leaves nothing behind: the block of ``shots x bits`` bytes that a call fills is released
with it, not kept on the decoder. A process of its own reads its memory before and after one large batch of each class. The
block is larger than the largest threshold (32 MiB) above which glibc's allocator maps a block, so its release unmaps it."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

from _subprocess import run_ldpc_python

CLASSES = ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder", "_EnsembleBpDecoder")
BLOCK_BYTES = 640 * 65536

PROBE = r"""
import gc, json, os, sys
import numpy as np, ldpc
CHECKS, BITS, SHOTS, WEIGHT = 512, 65536, 640, 12

def committed_bytes():  # Windows: a /proc that a compatibility layer shows there describes another process
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters(cb=ctypes.sizeof(Counters))
    if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PagefileUsage

def used_bytes():
    gc.collect()
    if sys.platform == "win32":
        return committed_bytes()
    try:  # exact, where statm can miss a release on a host with 64 KiB pages
        with open("/proc/self/smaps_rollup", encoding="ascii") as handle:
            return int(next(line for line in handle if line.startswith("Rss:")).split()[1]) * 1024
    except (FileNotFoundError, PermissionError):
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

rng = np.random.default_rng(20260818)
rows = [np.sort(rng.choice(BITS, size=WEIGHT, replace=False)).tolist() for _ in range(CHECKS)]
pcm = ldpc.PCM(CHECKS, BITS, [WEIGHT * row for row in range(CHECKS + 1)], sum(rows, []))
report = {}
for name in sys.argv[1:]:
    # two members: one alone runs the class it stands for
    decoder = getattr(ldpc, name)(pcm, channel_probs=0.01, max_iterations=1, **({"ensemble_size": 2} if "Ensemble" in name else {}))
    zero = [0] * CHECKS
    decoder.batch_decode([zero] * 4, num_threads=2, details=True)  # the worker clones stay, so they come before the baseline
    before = used_bytes()
    result, details = decoder.batch_decode([zero] * SHOTS, num_threads=2, details=True)
    assert result.shape == (SHOTS, BITS) and not result.any() and details.iterations.shape == (SHOTS,)
    grown = used_bytes() - before
    del result, details
    kept = used_bytes() - before
    decoder.batch_decode([zero] * 4, num_threads=2, details=True)
    report[name] = grown, kept, used_bytes() - before
print(json.dumps(report))
"""


def _under_a_sanitizer() -> bool:
    maps = Path("/proc/self/maps")
    mapped = maps.read_text(errors="replace") if maps.exists() else ""
    return any(name in mapped for name in ("libasan", "libhwasan", "libtsan")) or any(
        os.environ.get(name) for name in ("ASAN_OPTIONS", "TSAN_OPTIONS"))


@pytest.mark.skipif(sys.platform != "win32" and not os.path.exists("/proc/self/statm"), reason="reads /proc/self/statm")
@pytest.mark.skipif(_under_a_sanitizer(), reason="a sanitizer's redzones and quarantine inflate the resident set")
def test_a_large_batch_given_as_a_list_leaves_no_block_on_the_decoder() -> None:
    done = run_ldpc_python(PROBE.replace("sys.argv[1:]", repr(CLASSES)), timeout=600)
    assert done.returncode == 0, done.stderr
    for name, (grown, kept, kept_after_a_small_call) in json.loads(done.stdout.splitlines()[-1]).items():
        assert grown > BLOCK_BYTES // 4, (name, "the probe sees the block of a live result")
        assert max(kept, kept_after_a_small_call) <= BLOCK_BYTES // 4, (name, kept, kept_after_a_small_call)
