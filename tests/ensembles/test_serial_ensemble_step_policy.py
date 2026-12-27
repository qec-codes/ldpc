"""``convergence_check``: a member tests its syndrome after each round (``RoundBoundary``) or after each layer of commuting
rows or bits (``EveryLayer``).

``test_ensemble_rules.py`` holds the choice among several members to its rule, ``test_ensemble_routes.py`` the routes to each
other, and ``test_ensemble_refusals.py`` who refuses the option.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import ensemble_native as native, EnsembleBpDecoder, random_case, uniform_syndromes

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
ROUND, LAYER = native.SerialEnsembleConvergenceCheck.RoundBoundary, native.SerialEnsembleConvergenceCheck.EveryLayer


def _layers(matrix, order):
    """The rows in their order, cut into layers: each goes one layer after the last row before it that shares a bit."""
    level = {}
    for row in order:
        level[row] = 1 + max((level[other] for other in level if (matrix[row] & matrix[other]).any()), default=0)
    return [[row for row in order if level[row] == layer] for layer in range(1, len(set(level.values())) + 1)]


def _min_sum(matrix, llrs, syndrome, axis, order, every_layer, rounds=8):
    """Oracle: serial min-sum from its definition. A message to a bit is the least magnitude of the check's other bits (100
    for a check of one bit) with their sign and the syndrome's; a value of zero or less counts as a one. The priors are
    quarters, so that every sum is exact in any order. Returns the posteriors, the rounds, the proof and whether it ended
    inside a round."""
    messages = np.zeros(matrix.shape)

    def update(check, bits, posterior):
        values = {bit: posterior[bit] - messages[check, bit] for bit in np.flatnonzero(matrix[check])}
        for bit in bits:
            others = [value for other, value in values.items() if other != bit]
            odd = (syndrome[check] + sum(value <= 0 for value in others)) % 2
            messages[check, bit] = (-1) ** odd * min(map(abs, others), default=100)

    layers = _layers(matrix if axis is H else matrix.T, order)
    for done in range(1, rounds + 1):
        for index, layer in enumerate(layers):
            for unit in layer:
                posterior = llrs + messages.sum(axis=0)
                if axis is H:
                    update(unit, np.flatnonzero(matrix[unit]), posterior)
                else:
                    for check in np.flatnonzero(matrix[:, unit]):
                        update(check, [unit], posterior)
            last, posterior = index + 1 == len(layers), llrs + messages.sum(axis=0)
            if (last or every_layer) and np.array_equal(matrix @ (posterior <= 0) % 2, syndrome):
                return posterior, done, True, not last
    return posterior, rounds, False, False


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("axis", (H, V), ids=("horizontal", "vertical"))
def test_a_member_runs_the_definition_of_min_sum(axis, precision):
    """Under both checks, the posteriors and the round. With a check at every layer no proof comes later, and some come
    earlier. ``serial_step_early_stops`` counts the members that end inside a round, both of two equal ones, and is zero after
    a shot that runs none."""
    rng = np.random.default_rng(20260827)
    earlier, failed, inside = 0, 0, 0
    for _ in range(5):
        matrix = random_case(rng, 7, 15, 0.35)[0]
        llrs = rng.integers(-3, 17, 15) / 4
        decoders = {check: EnsembleBpDecoder(matrix, channel_llrs=llrs, precision=precision, max_iterations=8, seed=1,
                                             ensemble_size=1, axes=[axis], convergence_check=check)
                    for check in (ROUND, LAYER)}
        order = rng.permutation(matrix.shape[0 if axis is H else 1]).tolist()
        pairs = [EnsembleBpDecoder(matrix, channel_llrs=llrs, precision=precision, max_iterations=8, correction_limit=limit,
                                   members=[native.SerialEnsembleMember(axis, order)] * 2, convergence_check=LAYER,
                                   collect_statistics=True) for limit in (1, 2)]
        for syndrome in uniform_syndromes(rng, 7, 16):
            rounds = {}
            for check, decoder in decoders.items():
                posterior, rounds[check], proved, _ = _min_sum(matrix, llrs, syndrome, axis, decoder.members[0].order,
                                                               check is LAYER)
                row = decoder.decode(syndrome)
                np.testing.assert_array_equal(row, posterior <= 0)
                np.testing.assert_array_equal(decoder.last_posterior_llrs, posterior)
                assert (decoder.iter, decoder.converged) == (rounds[check], proved)
            assert rounds[LAYER] <= rounds[ROUND]
            earlier, failed = earlier + (rounds[LAYER] < rounds[ROUND]), failed + (not proved)
            posterior, done, proved, stopped = _min_sum(matrix, llrs, syndrome, axis, order, True)
            for pair in pairs:
                np.testing.assert_array_equal(pair.decode(syndrome), posterior <= 0)
                assert (pair.iter, pair.converged) == (done, proved)
                assert pair.counters["serial_step_early_stops"] == 2 * stopped
            inside += stopped
        ordinary = EnsembleBpDecoder(matrix, channel_probs=[0.1] * 15, precision=precision, axes=[axis], ensemble_size=2,
                                     convergence_check=LAYER, collect_statistics=True)
        for syndrome in (*uniform_syndromes(rng, 7, 16), np.zeros(7, dtype=np.uint8)):
            ordinary.decode(syndrome)
        assert ordinary.counters["serial_step_early_stops"] == 0
    assert earlier and failed and inside


def test_the_metadata_names_the_checks_of_each_store():
    rules = next(row["ensemble_precision_rules"] for row in ldpc._core._decoder_specs()
                 if (row["central_name"], row["dtype"]) == ("EnsembleBpDecoder", "f32"))
    assert {store: list(rule["convergence_checks"]) for store, rule in rules.items()} == {
        "Float": ["RoundBoundary", "EveryLayer"], "Int16": ["RoundBoundary"], "Int8": ["RoundBoundary"]}
    for store in ("Int16", "Int8"):
        assert "EveryLayer is not implemented on the int16/int8" in rules[store]["unsupported_reasons"]["convergence_check"]
