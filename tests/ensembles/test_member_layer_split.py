"""Threads inside a member: where ``num_threads`` gives the member team two or more for each, the rows of a layer are dealt
over them.

Those rows share no bit, so every output is that of one thread a member. The counters name the split and what declined it.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import (
    batch_info, csr_pcm, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    is_capability_refusal, omp_thread_limit, runtime_worker_ceiling, weighted_syndromes, wide_wave_pcm)

#: Rows of 115 bits in a few layers of several thousand edges each, where the split asks for 1,024.
PCM = wide_wave_pcm()
SHOTS = weighted_syndromes(PCM, 10, [3 if shot % 2 else 16 for shot in range(10)], 7)[0]


def _build(cls=EnsembleBpDecoder, members=2, pcm=PCM, **options):
    """A member team whose members run layer after layer."""
    settings = dict(channel_probs=[0.01] * pcm.shape[1], max_iterations=6, collect_statistics=True,
                    _execution_policy=native.SerialEnsembleExecutionPolicy.PathParallelLatency)
    if "ensemble_size" not in options:
        settings["members"] = native.generate_layered_members(csr_pcm(pcm), ensemble_size=members, seed=3)[0]
    return cls(pcm, **settings | options)


def _need_cores(count):
    """The split has vector kernels alone, and one worker on each physical core."""
    if ldpc.simd_backend() == "scalar" or ldpc._core._one_worker_a_core(runtime_worker_ceiling()) < count:
        pytest.skip(f"the layer split needs a vector backend and {count} physical cores")


def _published(decoder, rows, threads):
    """All that each shot publishes, one shot a call."""
    out = []
    for row in rows:
        info = batch_info(decoder, row[None], threads)
        soft = [np.asarray(getattr(decoder, name)).tobytes() for name in ("last_posterior_llrs", "last_aggregate_llrs")
                if hasattr(decoder, name)]
        out.append(([np.asarray(part).tobytes() for part in info], soft, decoder.last_converged_member_mask,
                    decoder.last_candidate_count))
    return out


@pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder), ids=("bare", "lsd", "osd"))
@pytest.mark.parametrize("members, limit", ((2, 1), (4, 2)))
def test_the_split_publishes_the_bytes_of_one_thread_a_member(cls, members, limit):
    """And those of the scalar backend, which never splits."""
    decoder, scalar = (_build(cls, members, correction_limit=limit, backend=backend) for backend in ("auto", "scalar"))
    expected = _published(decoder, SHOTS, members)
    assert decoder.counters["effective_workers"] == min(members, runtime_worker_ceiling(), omp_thread_limit())
    assert _published(scalar, SHOTS, 8 * members) == expected
    for threads in (2 * members, 3 * members, 16):
        assert _published(decoder, SHOTS, threads) == expected
        counters = decoder.counters
        workers, split, reason = (counters[name] for name in ("effective_workers", "member_split_width",
                                                              "node_lane_decline_reason"))
        cores = ldpc._core._one_worker_a_core(min(threads, runtime_worker_ceiling()))
        if ldpc.simd_backend() == "scalar" or cores < 2 * members:
            continue
        if split == 1 and workers == omp_thread_limit() < threads:
            assert reason == "the layer split received a short team and runs one thread per member"
        else:
            assert 2 <= split <= threads // members and workers == members * split
            assert "the layer split runs each member on several threads" in reason


@pytest.mark.parametrize("reason, options", (
    ("contiguously", dict(ensemble_size=2, seed=5, layered=False, axes=[native.SerialEnsembleAxis.HorizontalChecks] * 2)),
    ("checked at the round", dict(convergence_check=native.SerialEnsembleConvergenceCheck.EveryLayer)),
    ("work floor", dict(pcm=wide_wave_pcm(checks=40, bits=96))),
    ("the layer split runs the floating member team only", dict(precision="i16")),
    ("the layer split runs the floating member team only", dict(precision="i8"))), ids=str)
def test_a_team_that_does_not_split_says_why(reason, options):
    _need_cores(4)
    try:
        decoder = _build(**options)
    except RuntimeError as error:
        if not is_capability_refusal(error):
            raise
        pytest.skip(str(error))
    rows = SHOTS[:6] if "pcm" not in options else np.random.default_rng(3).integers(0, 2, size=(4, 40), dtype=np.uint8)
    expected = _published(decoder, rows, 2)
    assert _published(decoder, rows, 8) == expected
    assert decoder.counters["effective_workers"] <= 2 and reason in decoder.counters["auto_fallback_reason"]
    _published(decoder, rows, 3)  # fewer than two threads a member ask for no split
    assert "layer split" not in decoder.counters["auto_fallback_reason"]


def test_the_split_has_no_more_threads_than_physical_cores():
    _need_cores(4)
    logical, physical = (int(value) for value in ldpc._core._runtime_cpu_budget()[:2])
    if logical == physical:
        pytest.skip("no SMT sibling in this process's CPU set")
    decoder, widths = _build(), []
    expected = _published(decoder, SHOTS, 2)
    for threads in (physical, logical):
        assert _published(decoder, SHOTS, threads) == expected
        widths.append(decoder.counters["effective_workers"])
    assert widths[0] == widths[1] and 4 <= widths[0] <= physical and widths[0] % 2 == 0
