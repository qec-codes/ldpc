"""The vector kernels raise none of three floating-point flags (invalid operation, division by zero, overflow), and a
decode leaves subnormal numbers and the sign of zero as they are.

A batch of 129 shots fills whole tiles at both register widths and leaves a partial one, whose empty lanes hold
sentinels (a quiet NaN, the largest finite number). A kernel that computes with them sets a flag and changes no output,
so only the flags show it. The flags are the calling thread's, which decodes alone but in the cells with a team. Each
cell runs in a child process capped at one instruction set, checks from the decoder's counters that this backend
decoded every shot, and holds the rows to the scalar decoder's.
"""

import os
import struct

import numpy as np
import pytest

import ldpc
from _helpers import ensemble_native, resolved_team_width, route_object_runs, skip_without_forced_simd
from _subprocess import run_ldpc_python

_CHILD = """
import ctypes, itertools, sys
import numpy as np
import ldpc
from ldpc._core import SerialEnsembleExecutionPolicy as Policy

BACKEND, WIDTH, TEAM = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SHOTS = 129
libc = ctypes.CDLL(None)
FORBIDDEN, ALL = 0x01 | 0x04 | 0x08, 0x3F  # invalid, division by zero, overflow
syndromes = np.asarray([[1, 1], [0, 1], [1, 0]] * 43, dtype=np.uint8)
COMMON = dict(channel_llrs=[1.25, -0.75, 0.5], seed=7, correction_limit=1, max_iterations=4, min_sum_offset=0.1,
              collect_statistics=True)


def decode(mode, threads=1, **options):
    decoder = ldpc._EnsembleBpDecoder([[1, 1, 0], [0, 1, 1]], **COMMON, _simd_mode=mode, **options)
    libc.feclearexcept(ALL)
    rows, details = decoder.batch_decode(syndromes, num_threads=threads, details=True)
    assert libc.fetestexcept(FORBIDDEN) == 0, (mode, options)
    counters = decoder.counters
    if mode == "Force":
        assert (counters["selected_backend"].name, counters["selected_vector_width"]) == (BACKEND, WIDTH), options
        assert counters["adopted_shots"] == SHOTS and counters["dense_tiles"] >= -(-SHOTS // WIDTH), options
    return [np.asarray(x) for x in (rows, details.iterations, details.converged, details.selected_member)], counters


def same(left, right, cell):
    assert all(np.array_equal(a, b) for a, b in zip(left, right, strict=True)), cell


two = dict(ensemble_size=2, min_sum_normalization=0.875, min_sum_clamp=2.0)
scalar, _ = decode("Off", **two)
vector, counters = decode("Force", **two)
same(scalar, vector, "corrections")
assert counters["physical_output_rows_materialised"] == SHOTS
logicals = np.asarray([[1, 0, 1]], dtype=np.uint8)
scalar_logical, _ = decode("Off", logical_observables=logicals, **two)
logical, counters = decode("Force", logical_observables=logicals, **two)
same(scalar_logical, logical, "predictions")
assert np.array_equal(logical[0], vector[0] @ logicals.T & 1)
assert counters["physical_output_rows_materialised"] == 0
H, V = "horizontal", "vertical"
same(decode("Off", axes=[H, V], **two)[0], decode("Force", axes=[H, V], **two)[0], "clamped, mixed axes")
for normalization, axes in itertools.product((0.875, 1.0), ([H, H], [H, V], [V, V])):
    options = dict(axes=axes, ensemble_size=2, min_sum_normalization=normalization, min_sum_clamp=0.0)
    same(decode("Off", **options)[0], decode("Force", **options)[0], (normalization, axes))
    # The same members on a team of two; a mixed set needs a third member to be shared out by member.
    if H in axes and V in axes:
        options.update(axes=axes + [H], ensemble_size=3)
    team, counters = decode("Force", threads=2, _execution_policy=Policy.AsyncMemberCohort, **options)
    same(decode("Off", **options)[0], team, (normalization, axes, "team"))
    assert counters["selected_execution_policy"] == (Policy.AsyncMemberCohort if TEAM == 2 else Policy.ShotParallel)
print("ALL CELLS RAN")
"""


@pytest.mark.parametrize("cap, backend, width", [("avx2", "Avx2", 8), ("avx512", "Avx512", 16)])
def test_a_forced_batch_raises_no_flag_on_its_thread_and_equals_the_scalar_rows(
        cap: str, backend: str, width: int) -> None:
    if os.name == "nt":
        pytest.skip("reads the floating-point flags of a Unix C library")
    if not route_object_runs(cap, route="cross_shot", precision="f32"):
        pytest.skip(f"this build and CPU do not run the {cap} object")
    done = run_ldpc_python(_CHILD, args=[backend, str(width), str(resolved_team_width(2))],
                           env=dict(os.environ, LDPC_SIMD_BACKEND=cap), timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ALL CELLS RAN" in done.stdout


def test_a_decode_leaves_subnormal_numbers_and_the_sign_of_zero_alone() -> None:
    """A library built with relaxed arithmetic can switch the processor to flush subnormal numbers to zero, for the
    whole process and as soon as it is loaded."""
    skip_without_forced_simd()
    # Bits, since a processor that takes subnormal operands as zero also compares them as zero.
    halved = lambda: (np.array([2.0 ** -1022]) / 2.0).view(np.uint64)[0]  # noqa: E731
    single = lambda: (np.array([2.0 ** -126], np.float32) / np.float32(2.0)).view(np.uint32)[0]  # noqa: E731
    zero = lambda: struct.pack("<d", (np.array([-1.0]) * 0.0)[0])  # noqa: E731
    before = halved(), single(), zero()
    assert before == (1 << 51, 1 << 22, struct.pack("<d", -0.0))
    decoder = ldpc._EnsembleBpDecoder([[1, 1, 0], [0, 1, 1]], channel_llrs=[1.25, -0.75, 0.5], ensemble_size=2,
                                      correction_limit=1, max_iterations=4,
                                      _simd_mode=ensemble_native.SerialEnsembleSimdMode.Force)
    decoder.batch_decode([[1, 1], [0, 1], [1, 0], [1, 1], [0, 1], [1, 0], [1, 1]], num_threads=1)
    assert (halved(), single(), zero()) == before
