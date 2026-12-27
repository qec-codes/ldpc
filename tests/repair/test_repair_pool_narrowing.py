"""The narrowing record of the byte-budgeted repair pools, and their LSD-0 clones' bounded price.

Every repair pool a batch staffs (the standalone LSD-0 and OSD-0 solvers', the BP+LSD-0 and BP+OSD-0 pipelines',
the matrix ensemble's repair pool, ``Vibe(method='full')``) publishes ``last_batch_team_narrowing``: None unless the pool's byte budget admitted
fewer workers than the call asked for, and then a dict of the workers ``requested`` and ``admitted`` (zero clones:
the owner alone), one clone's price ``slot_bytes``, the ``budget_bytes`` it was priced against and the ``reason``.
A narrowed batch publishes the one-worker rows. ``repair_memory`` (verbatim, never the host's share)
forces the narrowing here.

An LSD-0 clone runs under bounded retention (docs/options.md, "Threads and repair memory").
Its price depends on graph shape and lies below the history-aware price. On the packaged
surface d21 circuit one BP+LSD-0 clone (the whole 9,240 x 190,175 matrix, BP scratch included) is priced under 1 GiB,
where the owner's history-aware ceiling is above the 12 GiB pool ceiling. The retained clones' heap stays within
the pool's ceiling after ordinary and dense batches.
"""

from __future__ import annotations


import numpy as np
import pytest
import ldpc
from _helpers import available_cpus
from _circuits import circuit as packaged_circuit
stim = pytest.importorskip("stim")

REASON = "the repair pool byte budget prices fewer clones than the call asked for"
KINDS = ("lsd", "osd", "bp_lsd", "bp_osd", "ensemble_lsd", "ensemble_osd")


def _build(kind: str, circuit, precision: str, **keywords):
    if kind == "lsd":
        return ldpc.LsdDecoder(circuit, precision=precision, **keywords)
    if kind == "osd":
        return ldpc.OsdDecoder(circuit, precision=precision, **keywords)
    if kind == "bp_lsd":
        return ldpc.BpLsdDecoder(circuit, max_iterations=3, precision=precision, **keywords)
    if kind == "bp_osd":
        return ldpc.BpOsdDecoder(circuit, max_iterations=3, precision=precision, **keywords)
    # The matrix ensemble: Vibe(method='full') with its LSD-0 or OSD-0 repair.
    return ldpc.Vibe(circuit, method="full", ensemble_size=4, max_iterations=3, precision=precision,
                      repair=kind.removeprefix("ensemble_"), **keywords)


def _team(most: int) -> int:
    team = min(most, available_cpus())
    if ldpc._core._one_worker_a_core(team) < 2:
        pytest.skip("thread-budget: a process on one physical core has no team to narrow")
    return team


@pytest.fixture(scope="module")
def d7():
    circuit = packaged_circuit("surface_uniform_d7_x_p5e-3")
    rows = np.ascontiguousarray(circuit.compile_detector_sampler(seed=20261208).sample(96), dtype=np.uint8)
    return circuit, rows[rows.any(axis=1)]


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_narrowed_batch_says_why_and_publishes_the_same_rows(d7, kind, precision):
    team = _team(4)
    circuit, rows = d7
    reference = np.asarray(_build(kind, circuit, precision).batch_decode(rows, num_threads=1), dtype=np.uint8)
    starved = _build(kind, circuit, precision, repair_memory=1)
    assert starved.last_batch_team_narrowing is None  # before any batch
    got = np.asarray(starved.batch_decode(rows, num_threads=team), dtype=np.uint8)
    np.testing.assert_array_equal(got, reference)
    record = starved.last_batch_team_narrowing
    assert record is not None, kind
    assert set(record) == {"requested", "admitted", "slot_bytes", "budget_bytes", "reason"}
    assert record["admitted"] == 1 < record["requested"] <= team
    assert record["budget_bytes"] == 1 < record["slot_bytes"] and record["reason"] == REASON
    # A one-worker call is never narrowed, so it carries no record.
    starved.batch_decode(rows[:1], num_threads=1)
    assert starved.last_batch_team_narrowing is None
    roomy = _build(kind, circuit, precision, repair_memory=1 << 40)
    np.testing.assert_array_equal(np.asarray(roomy.batch_decode(rows, num_threads=team), dtype=np.uint8), reference)
    assert roomy.last_batch_team_narrowing is None


@pytest.mark.slow
def test_d21_bp_lsd_clone_is_priced_by_its_bounded_retention():
    team = _team(6)
    circuit = packaged_circuit("surface_uniform_d21_x_p1e-3")
    rng = np.random.default_rng(20261208)
    ordinary = np.ascontiguousarray(circuit.compile_detector_sampler(seed=20261208).sample(48), dtype=np.uint8)
    dense = np.ascontiguousarray(rng.random((6, circuit.num_detectors)) < 0.03, dtype=np.uint8)
    # One clone's price, read off a narrowed call (a budget of one byte admits none).
    probe = ldpc.BpLsdDecoder(circuit, max_iterations=30, repair_memory=1)
    probe.batch_decode(ordinary[:8], num_threads=team)
    slot = probe.last_batch_team_narrowing["slot_bytes"]
    assert 0 < slot < 1 << 30, slot
    # Twelve clones fit the 12 GiB pool ceiling.
    assert 12 * slot <= 12 << 30
    # Under a budget that prices the whole team (verbatim, never the host's share) the requested team is
    # admitted, every retained clone holds what its price allows, and the rows are the one-worker rows.
    decoder = ldpc.BpLsdDecoder(circuit, max_iterations=30, repair_memory=1 << 40)
    reference = np.asarray(ldpc.BpLsdDecoder(circuit, max_iterations=30).batch_decode(
        np.concatenate([ordinary, dense]), num_threads=1), dtype=np.uint8)
    got = np.asarray(decoder.batch_decode(np.concatenate([ordinary, dense]), num_threads=team), dtype=np.uint8)
    np.testing.assert_array_equal(got, reference)
    assert decoder.last_batch_team_narrowing is None
    assert int(decoder._batch_worker_active_workers) == ldpc._core._one_worker_a_core(team)
    if hasattr(decoder, "_batch_worker_retained_bytes"):  # the direct lane's census
        assert int(decoder._batch_worker_retained_bytes) <= int(decoder._batch_worker_retained_byte_ceiling)
