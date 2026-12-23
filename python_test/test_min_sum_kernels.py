"""
The minimum-sum kernels on flat arrays (src_cpp/bp_min_sum.hpp) must give bit-identical results to
the loops over the linked-list matrix that they replace. The reference implementations below are
direct transcriptions of those loops (ldpc 2.4.1, src_cpp/bp.hpp); Python floats are IEEE doubles,
so the same operations in the same order give the same bits.
"""

import math
import sys

import numpy as np
import pytest
import scipy.sparse

from ldpc import BpDecoder

MAX = sys.float_info.max


def _structure(H):
    rows = [list(np.flatnonzero(H[i])) for i in range(H.shape[0])]
    cols = [list(np.flatnonzero(H[:, j])) for j in range(H.shape[1])]
    return rows, cols


def _alpha(scaling, it):
    return 1.0 - 2.0 ** (-1.0 * it) if scaling == 0.0 else scaling


def reference_parallel(H, priors, syndrome, scaling, max_iter):
    m, n = H.shape
    rows, cols = _structure(H)
    init = [math.log((1 - p) / p) for p in priors]
    b2c = {(i, j): init[j] for j in range(n) for i in cols[j]}
    c2b = {}
    decoding, llrs = [0] * n, [0.0] * n
    for it in range(1, max_iter + 1):
        alpha = _alpha(scaling, it)
        candidate = [0] * m
        for i in range(m):
            total_sgn = int(syndrome[i])
            temp = MAX
            for j in rows[i]:
                if b2c[i, j] <= 0:
                    total_sgn += 1
                c2b[i, j] = temp
                if abs(b2c[i, j]) < temp:
                    temp = abs(b2c[i, j])
            temp = MAX
            for j in reversed(rows[i]):
                sgn = total_sgn + (1 if b2c[i, j] <= 0 else 0)
                if temp < c2b[i, j]:
                    c2b[i, j] = temp
                message_sign = 1 if sgn % 2 == 0 else -1
                c2b[i, j] *= message_sign * alpha
                if abs(b2c[i, j]) < temp:
                    temp = abs(b2c[i, j])
        for j in range(n):
            temp = init[j]
            for i in cols[j]:
                b2c[i, j] = temp
                temp += c2b[i, j]
            llrs[j] = temp
            decoding[j] = 1 if temp <= 0 else 0
            if decoding[j]:
                for i in cols[j]:
                    candidate[i] ^= 1
        if candidate == [int(s) for s in syndrome]:
            return decoding, llrs, it, True
        for j in range(n):
            temp = 0.0
            for i in reversed(cols[j]):
                b2c[i, j] += temp
                temp += c2b[i, j]
    return decoding, llrs, max_iter, False


def reference_serial(H, priors, syndrome, scaling, max_iter, order):
    m, n = H.shape
    rows, cols = _structure(H)
    init = [math.log((1 - p) / p) for p in priors]
    b2c = {(i, j): init[j] for j in range(n) for i in cols[j]}
    c2b = {}
    decoding, llrs = [0] * n, [0.0] * n
    for it in range(1, max_iter + 1):
        alpha = _alpha(scaling, it)
        for j in order:
            llrs[j] = math.log((1 - priors[j]) / priors[j])
            for i in cols[j]:
                sgn = int(syndrome[i])
                temp = MAX
                for k in rows[i]:
                    if k != j:
                        if abs(b2c[i, k]) < temp:
                            temp = abs(b2c[i, k])
                        if b2c[i, k] <= 0:
                            sgn += 1
                message_sign = 1.0 if sgn % 2 == 0 else -1.0
                c2b[i, j] = alpha * message_sign * temp
                b2c[i, j] = llrs[j]
                llrs[j] += c2b[i, j]
            decoding[j] = 1 if llrs[j] <= 0 else 0
            temp = 0.0
            for i in reversed(cols[j]):
                b2c[i, j] += temp
                temp += c2b[i, j]
        candidate = (H @ np.array(decoding)) % 2
        if np.array_equal(candidate, syndrome):
            return decoding, llrs, it, True
    return decoding, llrs, max_iter, False


def _problems():
    rng = np.random.default_rng(2024)
    for t in range(16):
        m = int(rng.integers(2, 12))
        n = int(rng.integers(8, 90))
        # dense enough that some instances have average row weight >= 12 (cached-row kernel)
        H = (rng.random((m, n)) < rng.uniform(0.1, 0.5)).astype(np.uint8)
        priors = rng.choice([0.5, 0.1, 0.1, 0.02, 0.3], size=n) if t % 2 else np.full(n, 0.05)
        syndromes = [(H @ (rng.random(n) < 0.1).astype(np.uint8)) % 2 for _ in range(6)]
        syndromes.append(rng.integers(0, 2, m).astype(np.uint8))
        yield t, H, priors, syndromes


PROBLEMS = list(_problems())


def _check(decoder, expected):
    decoding, llrs, iterations, converged = expected
    assert np.array_equal(decoder.decoding, decoding)
    # bit-for-bit equality of the posterior log-likelihood ratios
    assert np.asarray(llrs, dtype=np.float64).tobytes() == decoder.log_prob_ratios.tobytes()
    assert decoder.iter == iterations
    assert decoder.converge == converged


@pytest.mark.parametrize("scaling,max_iter", [(0.625, 25), (0.0, 12), (1.0, 5)])
@pytest.mark.parametrize("t,H,priors,syndromes", PROBLEMS, ids=[f"p{p[0]}" for p in PROBLEMS])
def test_parallel_min_sum_matches_reference(t, H, priors, syndromes, scaling, max_iter):
    decoder = BpDecoder(scipy.sparse.csr_matrix(H), error_channel=list(priors), bp_method="minimum_sum",
                        schedule="parallel", ms_scaling_factor=scaling, max_iter=max_iter)
    for s in syndromes:
        if not s.any():
            continue
        decoder.decode(s)
        _check(decoder, reference_parallel(H, priors, s, scaling, max_iter))


@pytest.mark.parametrize("scaling,max_iter", [(0.625, 25), (0.0, 12), (1.0, 5)])
@pytest.mark.parametrize("t,H,priors,syndromes", PROBLEMS, ids=[f"p{p[0]}" for p in PROBLEMS])
def test_serial_min_sum_matches_reference(t, H, priors, syndromes, scaling, max_iter):
    order = list(np.random.default_rng(t).permutation(H.shape[1]))
    decoder = BpDecoder(scipy.sparse.csr_matrix(H), error_channel=list(priors), bp_method="minimum_sum",
                        schedule="serial", ms_scaling_factor=scaling, max_iter=max_iter,
                        serial_schedule_order=order)
    for s in syndromes:
        if not s.any():
            continue
        decoder.decode(s)
        _check(decoder, reference_serial(H, priors, s, scaling, max_iter, order))


def test_cached_row_kernel_is_exercised():
    # at least a few of the problems above take the cached-row path of the serial kernel
    assert sum(H.sum() >= 12 * H.shape[0] for _, H, _, _ in PROBLEMS) >= 3
    assert sum(H.sum() < 12 * H.shape[0] for _, H, _, _ in PROBLEMS) >= 3


@pytest.mark.parametrize("t,H,priors,syndromes", PROBLEMS[:8], ids=[f"p{p[0]}" for p in PROBLEMS[:8]])
def test_parallel_first_iteration_cache_follows_channel_updates(t, H, priors, syndromes):
    # iteration 1 of the parallel schedule reuses messages computed from the initial log-likelihood
    # ratios; they must be recomputed whenever the channel probabilities or the scaling change
    rng = np.random.default_rng(100 + t)
    decoder = BpDecoder(scipy.sparse.csr_matrix(H), error_channel=list(priors), bp_method="minimum_sum",
                        schedule="parallel", ms_scaling_factor=0.625, max_iter=8)
    channels = [list(priors), list(rng.uniform(0.01, 0.4, H.shape[1])), list(priors),
                [0.5] + list(priors[1:]), list(np.full(H.shape[1], 0.5)), list(priors)]
    for k, channel in enumerate(channels):
        decoder.update_channel_probs(channel)
        scaling = [0.625, 0.0, 1.0][k % 3]
        decoder.ms_scaling_factor = scaling
        for s in syndromes:
            if not s.any():
                continue
            decoder.decode(s)
            _check(decoder, reference_parallel(H, channel, s, scaling, 8))
