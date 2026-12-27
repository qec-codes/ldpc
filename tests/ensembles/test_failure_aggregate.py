"""``failure_aggregate``: the rows that are repaired for a shot that no member proves, and which repair is published.

* ``first_two`` repairs the mean of members 0 and 1, each scaled to unit norm; under ``llr_history='round_minimum'`` it takes
  their least posteriors over the rounds.
* ``combined`` repairs the prior plus what all members have learnt after two rounds, in fixed point.
* ``both``, the default, repairs these two rows, the mean of the last posteriors of members 0 and 1, and that of all members.
  The cheapest repair is published, the first of equal cost.

``repair_each_member`` repairs the row of every member too. At equal cost the lowest member wins, and the rows above come
last. With two members or fewer, or without a repair, each value is ``first_two``. ``test_ensemble_routes.py`` has the
routes.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import (
    ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, owner_plan)
from test_ensemble_rules import _unit

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
CLASSES = (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder)
SOLVERS = {"lsd": (EnsembleBpLsdDecoder, ldpc.LsdDecoder), "osd": (EnsembleBpOsdDecoder, ldpc.OsdDecoder)}
CHECKS, BITS, MEMBERS = 16, 32, 8
#: What ``explain`` calls the resolved values.
POLICY = {"first_two": "first_two_normalised", "combined": "combined_secs", "both": "best_of_four"}
RNG = np.random.default_rng(5)
PCM = np.zeros((CHECKS, BITS), dtype=np.uint8)
for _bit in range(BITS):
    PCM[RNG.choice(CHECKS, size=4, replace=False), _bit] = 1
EQUAL = np.full(BITS, 1.0 / (1.0 + np.exp(2.5)), dtype=np.float32)  # 2.5 LLR, which each integer format holds
SPREAD = RNG.uniform(0.01, 0.15, BITS).astype(np.float32)
#: Syndromes of heavy errors. Most of them no member proves.
SYNDROMES = ((RNG.random((160, BITS)) < 0.16).astype(np.uint8) @ PCM.T % 2).astype(np.uint8)


def _failed(decoder, syndromes=SYNDROMES):
    """The syndromes of the shots that no member proves."""
    return [row for row in syndromes if row.any() and not (decoder.decode(row) is None or decoder.converged)]


class Rows:
    """The oracle: the rows of a failed shot from the posteriors of each member alone, which gets the ensemble's own
    prior."""

    def __init__(self, bare):
        bare.decode(np.zeros(CHECKS, dtype=np.uint8))  # a zero syndrome publishes the prior
        self.llrs = np.array(bare.last_posterior_llrs, dtype=np.float32)
        self.rounds, self.clipped = bare.max_iterations, False
        self.alone = [[EnsembleBpDecoder(PCM, channel_llrs=self.llrs, members=[member], max_iterations=rounds)
                       for rounds in range(1, self.rounds + 1)] for member in bare.members]

    def _posteriors(self, syndrome, rounds):
        for member in self.alone:
            member[rounds - 1].decode(syndrome)
        return [np.array(member[rounds - 1].last_posterior_llrs, dtype=np.float32) for member in self.alone]

    def __call__(self, syndrome, history):
        """The first two, the combined row, the last posteriors of the first two, and those of all members; and each
        member's."""
        planes = [self._posteriors(syndrome, rounds) for rounds in range(1, self.rounds + 1)]
        last, learnt = planes[-1], np.zeros(BITS, dtype=np.int64)
        own = [np.minimum.reduce(rows) for rows in zip(*planes)] if history == "round_minimum" else last
        for posterior in planes[min(2, self.rounds) - 1]:
            self.clipped |= bool((abs(posterior - self.llrs) > 8).any())
            learnt += np.rint(np.clip(posterior - self.llrs, -8, 8) * np.float32(256)).astype(np.int64)
        combined = self.llrs.astype(np.float64) + learnt * (1.5 / (256.0 * len(last)))
        return [self._mean(own[:2]), combined.astype(np.float32), self._mean(last[:2]), self._mean(last)], own

    @staticmethod
    def _mean(posteriors):
        total = np.zeros(BITS)
        for posterior in posteriors:
            total += _unit(posterior)
        return (total * (1.0 / len(posteriors))).astype(np.float32)


@pytest.mark.parametrize("each", (False, True), ids=("", "each member"))
@pytest.mark.parametrize("aggregate", POLICY)
@pytest.mark.parametrize("repair, axis, rounds, history, priors", [
    ("lsd", "H", 1, "final", EQUAL), ("lsd", "H", 4, "round_minimum", EQUAL), ("osd", "H", 4, "final", SPREAD),
    ("lsd", "V", 4, "round_minimum", SPREAD), ("osd", "V", 1, "round_minimum", SPREAD),
    ("osd", "V", 4, "round_minimum", EQUAL), ("lsd", "V", 4, "final", EQUAL)],
    ids=lambda value: value if isinstance(value, (str, int)) else "equal" if value is EQUAL else "spread")
def test_the_published_repair_is_the_cheapest_of_the_rows(repair, axis, rounds, history, priors, aggregate, each):
    """Each row is solved by a solver of its own. Equal rows among the four are one solve. With equal priors the cost is the
    weight, and an integer store has the rows of float32."""
    if aggregate == "combined":
        history = "final"  # the row has no other
    cls, solver = SOLVERS[repair]
    options = dict(channel_probs=priors, ensemble_size=MEMBERS, correction_limit=MEMBERS, max_iterations=rounds, seed=24301,
                   axes=[H if axis == "H" else V])
    if priors is EQUAL and not each:
        options.update(dict(precision="i16", fractional_bits=6) if axis == "H" else dict(precision="i8", fractional_bits=2))
    decoder = cls(PCM, **options, failure_aggregate=aggregate, llr_history=history, repair_each_member=each)
    bare = EnsembleBpDecoder(PCM, **options, failure_aggregate="combined" if aggregate == "combined" else "first_two")
    assert decoder.explain()["failure_aggregation_policy"] == POLICY[aggregate]
    oracle, alone = Rows(bare), solver(PCM)
    weights = np.log((1.0 - priors.astype(np.float64)) / priors)

    def cheapest(repairs):
        """The first of the cheapest, and whether another correction is as cheap."""
        costs = [correction.sum() if priors is EQUAL else weights[correction == 1].sum() for correction in repairs]
        equal = [index for index, cost in enumerate(costs) if abs(cost - min(costs)) < 1e-3]
        return equal[0], any(not np.array_equal(repairs[equal[0]], repairs[index]) for index in equal)

    shots, expected, solves, wins, ties = [], [], 0, [0] * (4 + MEMBERS), 0
    for syndrome in _failed(bare):
        rows, own = oracle(syndrome, history)
        bare.decode(syndrome)
        np.testing.assert_array_equal(bare.last_aggregate_llrs, rows[1 if aggregate == "combined" else 2])
        rows = {"first_two": rows[:1], "combined": rows[1:2], "both": rows}[aggregate]
        repairs = [np.array(alone.decode(syndrome, llrs=row.tolist()), dtype=np.uint8)
                   for row in (*rows, *(own if each else ()))]
        assert all(np.array_equal(PCM @ correction % 2, syndrome) for correction in repairs)
        winner, tie = cheapest(repairs[:len(rows)])
        if each:
            member, other_tie = cheapest([*repairs[len(rows):], repairs[winner]])
            winner, tie = (len(rows) + member if member < MEMBERS else winner), tie or other_tie
        if priors is SPREAD and tie:
            continue  # the rounding of the costs decides
        shots.append(syndrome)
        expected.append(repairs[winner])
        wins[winner] += 1
        ties += tie
        count = len({row.tobytes() for row in rows}) + (MEMBERS if each else 0)
        np.testing.assert_array_equal(decoder.decode(syndrome), expected[-1])
        assert getattr(decoder, f"{repair}_invocations") == count
        solves += count
    rows, details = decoder.batch_decode(np.array(shots + [np.zeros(CHECKS)], dtype=np.uint8), num_threads=3, details=True)
    np.testing.assert_array_equal(rows[:-1], expected)
    assert getattr(decoder, f"{repair}_invocations") == solves
    assert details.selected_member.tolist() == [-1] * len(shots) + [0]
    assert len(shots) > 20
    if aggregate == "both" and not each:
        assert wins[1] and wins[3] and (ties or priors is SPREAD), (wins, ties)
        assert oracle.clipped or rounds == 1
    elif each:
        assert sum(map(bool, wins)) > 3 and (ties or priors is SPREAD), (wins, ties)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("members", (1, 2, 4))
def test_the_values_read_back_and_need_three_members_and_a_repair(cls, members):
    options = dict(channel_probs=EQUAL, ensemble_size=members, correction_limit=members, max_iterations=1, seed=24301)
    reference = cls(PCM, **options, failure_aggregate="first_two")
    batch = np.array(_failed(EnsembleBpDecoder(PCM, **options)), dtype=np.uint8)
    for value in (None, *POLICY):
        decoder = cls(PCM, **options, **({} if value is None else dict(failure_aggregate=value)))
        assert decoder.failure_aggregate == (value or "both")
        resolved = value or "both"
        if members < 3 or (cls is EnsembleBpDecoder and resolved == "both"):
            resolved = "first_two"
            np.testing.assert_array_equal(decoder.batch_decode(batch), reference.batch_decode(batch))
            if cls is EnsembleBpDecoder:
                decoder.decode(batch[0]), reference.decode(batch[0])
                assert decoder.last_aggregate_llrs.tobytes() == reference.last_aggregate_llrs.tobytes()
        assert decoder.explain()["failure_aggregation_policy"] == POLICY[resolved]
    with pytest.raises(ValueError, match="'first_two', 'combined' or 'both'"):
        cls(PCM, **options, failure_aggregate="all")


@pytest.mark.parametrize("cls, count", ((EnsembleBpLsdDecoder, "lsd_invocations"),
                                        (EnsembleBpOsdDecoder, "osd_invocations")))
@pytest.mark.parametrize("history", ("final", "round_minimum"))
def test_members_that_agree_take_one_solve(cls, count, history):
    """Four equal checks give every member the same posteriors, so three of the four rows are one."""
    decoder = cls(np.ones((4, 4), dtype=np.uint8), channel_probs=np.full(4, 0.1), ensemble_size=4, correction_limit=4,
                  max_iterations=1, seed=24301, llr_history=history, backend="scalar")
    assert decoder.decode(np.ones(4, dtype=np.uint8)).sum() % 2 == 1
    assert getattr(decoder, count) == 2


@pytest.mark.parametrize("backend", ("scalar", "cuda"))
def test_every_way_to_build_an_ensemble_takes_the_default(backend):
    """The classes and the plans."""
    if backend == "cuda" and not ldpc._decoder_support_matrix()["LsdDecoder"].get("cuda"):
        pytest.skip("CUDA was not compiled")
    from _helpers import ExecutionProfile

    options = dict(max_iterations=4, ensemble_size=MEMBERS, seed=24301)
    for name, cls in (("ensemble_bp_lsd", EnsembleBpLsdDecoder), ("ensemble_bp_osd", EnsembleBpOsdDecoder)):
        plan = owner_plan(name, options=options).compile(PCM, execution=ExecutionProfile(backend, 1),
                                                         channel_probs=EQUAL)
        default = cls(PCM, channel_probs=EQUAL, backend=backend, **options)
        explicit = cls(PCM, channel_probs=EQUAL, backend=backend, failure_aggregate="both", **options)
        for decoder in (plan._decoder, default):
            assert decoder.explain()["failure_aggregation_policy"] == POLICY["both"]
        rows = np.asarray(explicit.batch_decode(SYNDROMES[:8]))
        np.testing.assert_array_equal(rows @ PCM.T % 2, SYNDROMES[:8])
        np.testing.assert_array_equal(plan.batch_decode(SYNDROMES[:8]), rows)
        np.testing.assert_array_equal(default.batch_decode(SYNDROMES[:8]), rows)


def test_vibe_on_a_matrix_repairs_one_row_of_its_two_members():
    decoder = ldpc.Vibe(PCM, channel_probs=EQUAL)
    assert decoder.failure_aggregate == "both"
    assert decoder.explain()["failure_aggregation_policy"] == POLICY["first_two"]
