"""The prior cost by which an ensemble chooses among the corrections of its members, at the ends of its arithmetic.

``test_ensemble_rules.py`` holds the choice itself on ordinary priors, with ties, and ``test_ensemble_routes.py`` that every
route chooses alike.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest

from _helpers import ensemble_native as native, EnsembleBpDecoder

V = native.SerialEnsembleAxis.VerticalBits


def _members(*orders):
    return [native.SerialEnsembleMember(V, order) for order in orders]


def _two_candidates(llrs, arithmetic="Integer"):
    """The chosen path and its row: fault 2 from the first path, faults 0 and 1 from the second."""
    pcm = np.uint8([[0, 0, 0, 0, 1], [1, 0, 1, 1, 1], [0, 1, 1, 1, 1], [1, 0, 1, 1, 1]])
    decoder = EnsembleBpDecoder(pcm, channel_llrs=llrs, members=_members([3, 2, 4, 1, 0], [0, 2, 1, 3, 4]),
                                correction_limit=1,
                                max_iterations=1, precision="f64",
                                _score_arithmetic=getattr(native.SerialEnsembleScoreArithmetic, arithmetic))
    row = decoder.decode([0, 1, 1, 1]).tolist()
    assert decoder.last_candidate_count == 2
    return decoder.last_selected_member, row


def test_integer_costs_decide_where_a_double_sum_ties():
    """The second path's row costs 2**-44 less than the first one's: four units of the integer costs, and less than a
    sum near 1024 resolves in double."""
    llrs = [2.0**-20 - 2.0**-44, 1024.0, 1024.0 + 2.0**-20, 4000.0, 1300.0]
    assert Fraction(llrs[2]) - Fraction(llrs[0]) - Fraction(llrs[1]) == Fraction(1, 2**44)
    assert llrs[0] + llrs[1] == llrs[2]
    assert _two_candidates(llrs) == (1, [1, 1, 0, 0, 0])
    assert _two_candidates(llrs, "Double") == (0, [0, 0, 1, 0, 0])


def test_equal_integer_costs_go_to_the_first_path():
    """The second path's row costs 2**-60.9 more, far below the unit of 2**-46: the integer costs are equal."""
    llrs = [float.fromhex(value) for value in ("0x1.00000000008cdp-20", "0x1.90000000007d6p-1", "0x1.90002000007d6p-1")]
    assert 0 < Fraction(llrs[0]) + Fraction(llrs[1]) - Fraction(llrs[2]) < Fraction(1, 2**60)
    assert _two_candidates([*llrs, 3.0, 1.0]) == (0, [0, 0, 1, 0, 0])


@pytest.mark.parametrize("arithmetic", ("Integer", "Double"))
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_priors_at_the_ends_of_a_float_have_their_cost(precision, arithmetic):
    """Zeros of both signs cost ln 2 as a zero and as a one, 800 costs nothing or 800, and the least number is a zero. The
    path that proves a round later has the likelier correction, and it wins where the limit waits for it."""
    least = 5e-324 if precision == "f64" else float(np.finfo(np.float32).smallest_subnormal)
    llrs = [1.0, 0.0, 800.0, least, 1.0, 1.5, -0.0, 0.75]
    pcm = np.uint8([[1, 0, 0, 0, 1, 0, 0, 1], [1, 0, 1, 0, 0, 0, 1, 1], [1, 1, 1, 0, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0, 0, 1]])
    orders = [1, 5, 3, 2, 7, 6, 4, 0], [3, 4, 2, 6, 0, 5, 7, 1]
    options = dict(channel_llrs=llrs, max_iterations=2, precision=precision,
                   _score_arithmetic=getattr(native.SerialEnsembleScoreArithmetic, arithmetic))
    rows, rounds, costs = [], [], []
    for order in orders:
        alone = EnsembleBpDecoder(pcm, members=_members(order), **options)
        rows.append(alone.decode([1, 1, 1, 1]).tolist())
        assert alone.converged
        rounds.append(alone.iter)
        costs.append(sum(max(x, 0.0) + math.log1p(math.exp(-abs(x))) for x in (
            llr if bit else -llr for llr, bit in zip(llrs, rows[-1]))))
    assert rows[0] != rows[1] and rounds == [1, 2] and costs[1] < costs[0]
    for limit, winner in ((1, 0), (2, 1)):
        decoder = EnsembleBpDecoder(pcm, members=_members(*orders), correction_limit=limit, **options)
        assert decoder.decode([1, 1, 1, 1]).tolist() == rows[winner]
        assert (decoder.iter, decoder.last_selected_member, decoder.last_candidate_count) == (limit, winner, limit)
