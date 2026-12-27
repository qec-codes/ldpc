"""One shot of an ensemble: the kernel and the backend that its counters name, how wide its team is, and shapes without bits
or checks. ``test_ensemble_routes.py`` holds the bytes of every route to the scalar route.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import ldpc
from _helpers import (
    affinity_cores, batch_info, csr_pcm, edge_object_witness, ensemble_native as native, EnsembleBpDecoder,
    EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, hamming74_pcm, is_unavailable_isa_refusal)
from _subprocess import run_ldpc_python

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
SCALAR = native.SerialEnsembleBackend.Scalar, 1
CLASSES = {"bare": EnsembleBpDecoder, "lsd": EnsembleBpLsdDecoder, "osd": EnsembleBpOsdDecoder}

#: Eight checks of eight bits of their own, which is one register of the widest edge kernel, and 32 of them.
ROWS_OF_EIGHT = np.kron(np.eye(8, dtype=np.uint8), np.ones((1, 8), dtype=np.uint8))
MANY_ROWS_OF_EIGHT = np.kron(np.eye(32, dtype=np.uint8), np.ones((1, 8), dtype=np.uint8))


def _built(cls, pcm, **options):
    try:
        return cls(pcm, **options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


def _member(axis, size, shift=0):
    return native.SerialEnsembleMember(axis, [(shift + index) % size for index in range(size)])


@pytest.mark.filterwarnings("ignore:.*duplicate schedule")
@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("axes, policy, members", [
    (axes, policy, members) for axes in ("H", "V", "HV", "checked each layer")
    for policy, members in ((POLICY.ShotParallel, 1), (POLICY.ShotParallel, 2), (POLICY.PathParallelLatency, 2),
                            (POLICY.PathParallelLatency, 20)) if members > 1 or axes != "HV"])  # one member has one axis
def test_the_counters_name_the_kernel_of_the_members(axes, policy, members, kind):
    """The edge kernel of the horizontal members, in a loop, in a team and on the copies of a batch, and the scalar sweep of
    the vertical ones. A zero syndrome runs none, whatever ran before it. Counters without statistics name the kernel too."""
    pcm = MANY_ROWS_OF_EIGHT if axes == "HV" else ROWS_OF_EIGHT
    checks, bits = pcm.shape
    order = [_member(V, bits, shift) if axes == "V" or (axes == "HV" and shift % 2) else _member(H, checks, shift)
             for shift in range(members)]
    check = {} if axes != "checked each layer" else dict(convergence_check=native.SerialEnsembleConvergenceCheck.EveryLayer)
    decoder = _built(CLASSES[kind], pcm, channel_probs=[0.05] * bits, members=order, correction_limit=1, max_iterations=3,
                     _simd_mode=MODE.Off, _node_lane_mode=native.SerialEnsembleNodeLaneMode.Off, _execution_policy=policy,
                     logical_observables=np.eye(1, bits, dtype=np.uint8), **check)
    expected = SCALAR if axes == "V" else edge_object_witness()
    ones, zeros = np.ones((2, checks), dtype=np.uint8), np.zeros((1, checks), dtype=np.uint8)
    calls = [lambda rows: decoder.decode(rows[0]), lambda rows: decoder.decode_correction(rows[0])]
    if members > 1:
        calls += [lambda rows: decoder.batch_decode(rows, num_threads=2),
                  lambda rows: decoder.batch_decode(rows, num_threads=members)]
    for call in calls:
        for rows, ran in ((ones[:1], expected), (zeros, SCALAR), (ones, expected)):
            call(rows)
            assert (decoder.counters["selected_backend"], decoder.counters["selected_vector_width"]) == ran


_WIDTHS = """
import sys
import numpy as np
from _helpers import ensemble_native as native, EnsembleBpDecoder
decoder = EnsembleBpDecoder(np.eye(40, dtype=np.uint8), channel_probs=[0.1] * 40, ensemble_size=32, max_iterations=2, seed=1,
    collect_statistics=True, _execution_policy=native.SerialEnsembleExecutionPolicy.PathParallelLatency)
widths = []
for threads in map(int, sys.argv[1:]):
    decoder.batch_decode(np.ones((1, 40), dtype=np.uint8), num_threads=threads)
    widths.append(decoder.counters["effective_workers"])
print(*widths)
"""
_SECTOR_WIDTHS = """
import sys
import stim
from ldpc.sector import SectorModel, _SectorDecoder
model = stim.DetectorErrorModel("error(0.1) D0 L0\\nerror(0.2) D1\\nerror(0.03) D0 D1")
decoder = _SectorDecoder(SectorModel.from_dem(model, partition=[0, 1]), ensemble_size=4)
widths = []
for threads in map(int, sys.argv[1:]):
    decoder.decode([1, 1], num_threads=threads)
    widths.append(decoder.counters["workers_used"])
print(*widths)
"""


@pytest.mark.parametrize("pinned", (False, True), ids=("every cpu", "two cores"))
@pytest.mark.parametrize("script, paths", [(_WIDTHS, 32), (_SECTOR_WIDTHS, 4)], ids=("ensemble", "sector passing"))
def test_a_team_has_no_more_workers_than_cpus(script, paths, pinned):
    """Read in a new process, whose ``OMP_NUM_THREADS`` is larger than the machine: the default and a width past the CPUs
    stop at them, and a smaller width is taken. Sector passing runs one path a core, not one a hyperthread, and a path may
    take one more core."""
    if script is _SECTOR_WIDTHS:
        pytest.importorskip("stim")
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no CPU affinity to read")
    _built(EnsembleBpDecoder, hamming74_pcm(), channel_probs=0.1, ensemble_size=2,
           _execution_policy=POLICY.PathParallelLatency)
    every = sorted(os.sched_getaffinity(0))
    cores = affinity_cores(every) or [[cpu] for cpu in every]
    cpus = sum(cores[:2 if pinned else None], [])
    many = str(2 * len(every) + 64)
    environment = {name: value for name, value in os.environ.items() if not name.startswith("OMP_")} | {"OMP_NUM_THREADS": many}
    asked = 1, 2, int(many), 0
    done = run_ldpc_python(script, args=[str(threads) for threads in asked], env=environment, cpu_affinity=cpus)
    assert done.returncode == 0, done.stderr[-400:]
    room = len(cores[:2 if pinned else None] if script is _SECTOR_WIDTHS else cpus)
    widths, most = [int(width) for width in done.stdout.split()], min(paths, room)
    if script is _SECTOR_WIDTHS and room >= 2 * paths:
        assert {widths.pop(), widths.pop()} <= {*range(most, 2 * paths + 1)}
    assert widths == [min(threads or most, most) for threads in asked][:len(widths)]


@pytest.mark.filterwarnings("ignore:.*duplicate schedule")
@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("mode", (MODE.Off, MODE.Force), ids=("shot by shot", "tiles"))
def test_a_problem_without_bits_is_defined(mode, kind):
    """Without checks too every row is empty and proven. A check without bits leaves the syndrome of one unproven."""
    options = dict(channel_probs=[], correction_limit=1, max_iterations=2, _simd_mode=mode)
    empty = _built(CLASSES[kind], ldpc.PCM(0, 0, [0], []), members=[_member(H, 0)] * 2, **options)
    rows, rounds, proven, selected = batch_info(empty, np.empty((3, 0), dtype=np.uint8), num_threads=2)[:4]
    assert rows.shape == (3, 0) and [list(rounds), list(proven), list(selected)] == [[0] * 3, [1] * 3, [0] * 3]
    if kind == "bare":
        checked = _built(EnsembleBpDecoder, ldpc.PCM(1, 0, [0, 0], []), members=[_member(H, 1)] * 2, **options)
        shots = np.array([[1], [0], [1], [1], [1], [1]], dtype=np.uint8)
        rows, rounds, proven, selected = batch_info(checked, shots, num_threads=2)
        assert rows.shape == (6, 0)
        assert [list(rounds), list(proven), list(selected)] == [[2, 0, 2, 2, 2, 2], [0, 1, 0, 0, 0, 0],
                                                                [-1, 0, -1, -1, -1, -1]]


@pytest.mark.parametrize("members", (1, 3))
def test_decoders_that_share_a_matrix_leave_it_to_each_other(members):
    """One object of the matrix, built upon by the columns and then by the rows."""
    pcm, settings = csr_pcm(hamming74_pcm()), dict(channel_probs=0.05, ensemble_size=members, max_iterations=3, seed=4)
    rows = np.unpackbits(np.arange(1, 8, dtype=np.uint8)[:, None], axis=1)[:, -3:]
    alone = [EnsembleBpDecoder(hamming74_pcm(), axes=[axis], **settings).batch_decode(rows) for axis in (V, H)]
    vertical = EnsembleBpDecoder(pcm, axes=[V], **settings)
    horizontal = EnsembleBpDecoder(pcm, axes=[H], **settings)
    for _ in range(2):
        for decoder, expected in zip((vertical, horizontal), alone):
            np.testing.assert_array_equal(decoder.batch_decode(rows), expected)
