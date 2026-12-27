"""The unit rows of a failed shot stay finite and exact where their squares leave the range of a float.

``test_ensemble_rules.py`` holds the mean of ordinary rows to a reference, bit for bit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ldpc
from _helpers import ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder

MEMBER = native.SerialEnsembleMember(native.SerialEnsembleAxis.HorizontalChecks, [0])
cuda_only = pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["EnsembleBpDecoder"],
                               reason="CUDA was not compiled")
backends = pytest.mark.parametrize("backend", ("scalar", pytest.param("cuda", marks=cuda_only)))
MEAN, COMBINED = dict(ensemble_size=2), dict(ensemble_size=3, failure_aggregate="combined")


def _aggregate(cls, pcm, syndrome, backend, **options):
    """The row that a shot without a proof hands on, and its decoder."""
    decoder = cls(pcm, backend=backend, **options, **(dict(collect_posteriors=True) if backend == "cuda" else {}))
    decoder.decode(np.array(syndrome, dtype=np.uint8))
    assert not decoder.converged and decoder.last_selected_member == -1
    row = decoder.log_prob_ratios if backend == "cuda" else decoder.last_aggregate_llrs
    return np.asarray(row, dtype=np.float64), decoder


@backends
@pytest.mark.parametrize("options, expected", [
    # Each member ends at [2u, u/2] with u = 2^-700, whose squares are zero.
    (dict(channel_llrs=[3 * 2.0 ** -700, 2 * 2.0 ** -700], min_sum_normalization=0.5), np.array([4.0, 1.0]) / math.sqrt(17)),
    # Each stays at [u, u] with the least float, and its norm of 1.41 u is no float.
    (dict(channel_llrs=[2.0 ** -1074] * 2, min_sum_offset=1), np.full(2, math.sqrt(0.5)))], ids=("squares", "norm"))
def test_a_row_of_tiny_posteriors_is_scaled_to_one(backend, options, expected):
    options = dict(precision="f64", members=[MEMBER, MEMBER], max_iterations=1, **options)
    np.testing.assert_allclose(_aggregate(EnsembleBpDecoder, [[1, 1]], [1], backend, **options)[0], expected, rtol=1e-12)
    if backend == "cuda" and "min_sum_offset" not in options:  # the CPU classes with a repair take probabilities alone
        repair = EnsembleBpOsdDecoder([[1, 1]], llr_history="final", backend=backend, **options)
        np.testing.assert_array_equal(repair.decode(np.array([1], dtype=np.uint8)), [0, 1])  # a zero row flips the first bit


@pytest.mark.parametrize("backend, cls, options", [
    ("scalar", EnsembleBpDecoder, MEAN), ("scalar", EnsembleBpDecoder, COMBINED),
    *(pytest.param("cuda", *cell, marks=cuda_only) for cell in (
        (EnsembleBpDecoder, MEAN), (EnsembleBpDecoder, COMBINED), (EnsembleBpLsdDecoder, COMBINED)))])
def test_a_norm_past_the_range_of_a_double_gives_a_finite_row(backend, cls, options):
    """A hundred posteriors near 1e308. A row of the matrix stands twice, and the syndrome asks opposite parities of it."""
    rng = np.random.default_rng(1)
    pcm = np.zeros((40, 100), dtype=np.uint8)
    for column in range(100):
        pcm[rng.choice(40, size=3, replace=False), column] = 1
    row, decoder = _aggregate(cls, np.vstack([pcm, pcm[:1]]), [1] + [0] * 40, backend, precision="f64",
                              channel_llrs=[1e308] * 100, max_iterations=2, **options)
    assert len(row) == 100 and np.isfinite(row).all()
    if cls is EnsembleBpLsdDecoder:
        assert decoder.lsd_invocations == 1


@pytest.mark.parametrize("rows, syndrome, llrs", [(2, [1, 0], [3.4e38, -3.4e38]), (3, [1, 1, 0], [1e38, 1e20])],
                         ids=("sums past the range", "differences of two of them"))
def test_float32_members_that_grow_past_the_range_give_a_finite_row(rows, syndrome, llrs):
    row, _decoder = _aggregate(EnsembleBpDecoder, np.ones((rows, 2), dtype=np.uint8), syndrome, "scalar", channel_llrs=llrs,
                               ensemble_size=2, seed=3, max_iterations=5, correction_limit=2)
    assert len(row) == 2 and np.isfinite(row).all()
