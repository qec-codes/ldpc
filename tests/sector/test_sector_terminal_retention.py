"""The sector decoder's terminal repair pool: what one slot is priced at, what it retains, and why a team narrows.

An additional terminal slot runs its LSD solvers under bounded retention: every solve exit trims the summed capacity
of their cluster slots' member lists and basis descriptors to shape caps, so the pool prices the slot at
``terminal_slot_byte_ceiling``, a function of the sector graphs' shape (the terminal pool gives the
d21 price). What is pinned here:

* on the packaged surface d21 circuit under ``Vibe``'s default recipe, the price stays at the documented one, far
  under the owner's history-aware ceiling;
* the measured heap of every retained slot (``_terminal_retained_bytes``, the solvers' retained-byte census and the
  slot's scratch) stays within that price after ordinary shots and after dense ones, on the batch-one path team and
  on the batch route, and every call publishes the one-thread rows;
* on a simulated repair-pool share (``_core._set_memory_share_for_testing``, never the host's), a team the pool
  narrows runs on the slots it admits, publishes the same rows, and says why in ``counters['team_narrowing']``; an
  unnarrowed call carries no such key;
* the price is linear in the model: 60 rounds of surface d21 cost about the detectors' ratio more, not its square.
"""

from __future__ import annotations


import numpy as np
import pytest

from _circuits import circuit as packaged_circuit, surface_circuit
from _helpers import available_cpus, resolved_team_width

import ldpc
stim = pytest.importorskip("stim")

# The documented d21 price of one additional slot (the terminal pool): 236,870,048 B under a one-worker
# budget and 1,948,960 B more a worker of the runtime CPU budget (each LSD solver's selection scratch is priced a
# worker), with libstdc++. The bound below keeps 1 % for a standard library whose object sizes differ.
D21_SLOT_BYTES_ONE_CPU, D21_SLOT_BYTES_A_CPU = 236_870_048, 1_948_960
REASON = "the repair pool byte budget prices fewer clones than the call asked for"


def _budget_workers() -> int:
    """The runtime CPU budget's recommended workers, the count the slot price is charged by."""
    return max(1, int(ldpc._core._runtime_cpu_budget()[2]))


@pytest.fixture(scope="module")
def d21():
    circuit = packaged_circuit("surface_uniform_d21_x_p1e-3")
    decoder = ldpc.Vibe(circuit)
    rng = np.random.default_rng(20261207)
    ordinary = np.ascontiguousarray(circuit.compile_detector_sampler(seed=20261207).sample(24), dtype=np.uint8)
    # Dense rows: every sector's defects merge into clusters far above an ordinary shot's, the histories whose
    # high-water marks the history-aware price charged to every slot.
    dense = np.ascontiguousarray(rng.random((4, circuit.num_detectors)) < 0.08, dtype=np.uint8)
    return decoder, np.concatenate([ordinary, dense])


def test_d21_terminal_slot_is_priced_by_its_bounded_retention(d21):
    decoder, _ = d21
    price = int(decoder.terminal_slot_byte_ceiling)
    assert 0 < price <= 1.01 * (D21_SLOT_BYTES_ONE_CPU + (_budget_workers() - 1) * D21_SLOT_BYTES_A_CPU), price
    # Twelve slots fit the 12 GiB pool ceiling.
    assert 12 * price <= 12 << 30


def test_d21_retained_slots_stay_within_their_price(d21):
    decoder, rows = d21
    price = int(decoder.terminal_slot_byte_ceiling)
    team = min(6, available_cpus())
    reference = np.asarray(decoder.batch_decode(rows, num_threads=1), dtype=np.uint8)
    for index, row in enumerate(rows):
        got = np.asarray(decoder.batch_decode(row[None, :], num_threads=team), dtype=np.uint8)
        assert np.array_equal(got[0], reference[index]), index
        counters = decoder.counters
        narrowing = counters.get("team_narrowing")
        if narrowing is not None:  # the live share admitted fewer slots than the team asked for
            assert narrowing["reason"] == REASON and narrowing["slot_bytes"] == price
            assert narrowing["admitted"] < narrowing["requested"]
            assert narrowing["admitted"] == counters["path_capacity"]["available"]
        retained = list(decoder._native._terminal_retained_bytes)
        assert len(retained) == int(decoder.terminal_pool_size) + 1
        assert all(bytes_ <= price for bytes_ in retained[1:]), (index, retained, price)
    # The batch route deals the same rows to the same pool.
    got = np.asarray(decoder.batch_decode(rows, num_threads=team), dtype=np.uint8)
    assert np.array_equal(got, reference)
    assert all(bytes_ <= price for bytes_ in list(decoder._native._terminal_retained_bytes)[1:])


def test_a_narrowed_team_says_why():
    team = min(6, available_cpus())
    if ldpc._core._one_worker_a_core(team) < 2:
        pytest.skip("thread-budget: a process on one physical core has no team to narrow")
    circuit = packaged_circuit("surface_uniform_d5_x_p1e-3")
    rows = np.ascontiguousarray(circuit.compile_detector_sampler(seed=5).sample(64), dtype=np.uint8)
    rows = rows[rows.any(axis=1)]
    reference = np.asarray(ldpc.Vibe(circuit).batch_decode(rows, num_threads=1), dtype=np.uint8)
    single, batch = ldpc.Vibe(circuit), ldpc.Vibe(circuit)
    price = int(single.terminal_slot_byte_ceiling)
    try:
        ldpc._core._set_memory_share_for_testing(price - 1)
        got = np.asarray(single.batch_decode(rows[:1], num_threads=team), dtype=np.uint8)
        assert np.array_equal(got[0], reference[0])
        counters = single.counters
        assert counters["team_narrowing"] == {"requested": counters["team_narrowing"]["requested"], "admitted": 1,
                                              "slot_bytes": price, "budget_bytes": price - 1, "reason": REASON}
        assert counters["team_narrowing"]["requested"] > 1 and counters["path_capacity"]["available"] == 1
        assert int(single.terminal_pool_size) == 0
        got = np.asarray(batch.batch_decode(rows, num_threads=team), dtype=np.uint8)
        assert np.array_equal(got, reference)
        # The tile team observes the OpenMP maximum before the pool prices it.
        if resolved_team_width(team) == 1:
            assert "team_narrowing" not in batch.counters
        else:
            narrowing = batch.counters["team_narrowing"]
            assert narrowing["admitted"] == 1 and narrowing["requested"] > 1 and narrowing["reason"] == REASON
        assert batch.counters["workers_used"] == 1
    finally:
        ldpc._core._set_memory_share_for_testing(None)
    # The live share affords the team: no record.
    got = np.asarray(single.batch_decode(rows[:1], num_threads=team), dtype=np.uint8)
    assert np.array_equal(got[0], reference[0]) and "team_narrowing" not in single.counters


@pytest.mark.slow
def test_a_long_round_slot_is_priced_linearly_in_the_model():
    """The slot price grows with the model, not its square: at 60 rounds (26,400 detectors) surface d21's slot costs at
    most 3.2 times its 21-round one (2.9 times the detectors), though every slot a shot materialises holds a
    checks-wide pivot map: the byte allowance bounds the slots kept between shots."""
    d21 = packaged_circuit("surface_uniform_d21_x_p1e-3")
    r60 = surface_circuit(21, 60, basis="x", p=1e-3)
    assert r60.num_detectors == 26_400
    short, long = int(ldpc.Vibe(d21).terminal_slot_byte_ceiling), int(ldpc.Vibe(r60).terminal_slot_byte_ceiling)
    assert long <= 3.2 * short, (short, long)
    assert 8 * long <= 12 << 30  # eight slots fit the pool's 12 GiB ceiling
