"""Two adjacent rows of a member's order that share no bit are computed in one step, with the bytes of one row after the
other.

The matrix has rows of degree 34 and a random order, so that the plan is adopted.
tests/cpp/bp_execution_plan.cpp holds the rules, tests/cpp/serial_ensemble_kernels.cpp every backend.
"""

from __future__ import annotations


import numpy as np
import pytest

from _helpers import ensemble_native, EnsembleBpDecoder, ragged_matrix, skip_without_forced_simd, syndrome_for

import ldpc


_F32_MAX = np.float32(np.finfo(np.float32).max)


def _adopting_fixture(seed=20260820, checks=48, bits=16000, degree=34):
    """Every row draws ``degree`` of ``bits`` columns, so few rows collide and nearly every step pairs. The plan declines
    below degree 32 or with few pairs.
    """
    rng = np.random.default_rng(seed)
    matrix = ragged_matrix([degree] * checks, bits, rng)
    order = rng.permutation(checks).astype(np.int32)
    llrs = rng.normal(0.0, 1.4, size=bits).astype(np.float32)
    return matrix, order, llrs


def _csr(matrix):
    ptr = [0]
    ind = []
    for row in matrix:
        cols = np.flatnonzero(row)
        ind.extend(int(c) for c in cols)
        ptr.append(len(ind))
    return ptr, ind


def _fused_step_fraction(matrix, order):
    """The greedy adjacent commuting pass, written out."""
    ptr, ind = _csr(matrix)
    position = 0
    fused = 0
    steps = 0
    while position < len(order):
        first = int(order[position])
        steps += 1
        if position + 1 >= len(order):
            break
        second = int(order[position + 1])
        left = set(ind[ptr[first]:ptr[first + 1]])
        right = set(ind[ptr[second]:ptr[second + 1]])
        short = min(len(left), len(right)) < 32
        if short or (left & right):
            position += 1
            continue
        fused += 1
        position += 2
    return fused / steps


def _serial_horizontal_min_sum_oracle(matrix, llrs, syndrome, order,
                                      max_iterations, every_step=False):
    """Reference: one row at a time in float32, two passes over its edges, ``v <= 0`` as the sign, the later edge at a
    tie. With ``every_step`` the syndrome is tested after each row.
    """
    ptr, ind = _csr(matrix)
    posterior = np.asarray(llrs, dtype=np.float32).copy()
    c2b = np.zeros(len(ind), dtype=np.float32)
    decoding = (posterior <= np.float32(0)).astype(np.uint8)
    for iteration in range(max_iterations):
        for row in order:
            row = int(row)
            start, end = ptr[row], ptr[row + 1]
            min1 = _F32_MAX
            min2 = _F32_MAX
            argmin = -1
            parity = False
            for edge in range(start, end):
                col = ind[edge]
                message = np.float32(posterior[col] - c2b[edge])
                magnitude = np.float32(abs(message))
                if magnitude <= min1:
                    min2 = min1
                    min1 = magnitude
                    argmin = edge
                elif magnitude <= min2:
                    min2 = magnitude
                parity ^= bool(message <= np.float32(0))
            if syndrome[row]:
                parity = not parity
            for edge in range(start, end):
                col = ind[edge]
                old = c2b[edge]
                magnitude = min2 if edge == argmin else min1
                if end - start <= 1 and edge == argmin:
                    magnitude = _F32_MAX
                incoming = np.float32(posterior[col] - old)
                if parity != bool(incoming <= np.float32(0)):
                    magnitude = np.float32(-magnitude)
                c2b[edge] = magnitude
                posterior[col] = np.float32(
                    posterior[col] + np.float32(magnitude - old))
            if every_step:
                for edge in range(start, end):
                    col = ind[edge]
                    decoding[col] = np.uint8(
                        posterior[col] <= np.float32(0))
                if np.array_equal((matrix @ decoding) & 1, syndrome):
                    return decoding, iteration + 1, posterior, True
        decoding = (posterior <= np.float32(0)).astype(np.uint8)
        if np.array_equal((matrix @ decoding) & 1, syndrome):
            return decoding, iteration + 1, posterior, True
    return decoding, max_iterations, posterior, False


def _cut_to_degree_31(matrix):
    """The same rows cut to degree 31: one below the plan's degree gate."""
    short = matrix.copy()
    for row in range(short.shape[0]):
        cols = np.flatnonzero(short[row])
        short[row, cols[31:]] = 0
    return short


def _nonzero_syndrome(matrix, rng, weight=3):
    """An error on columns that some row contains, else many syndromes would be zero."""
    covered = np.flatnonzero(matrix.sum(axis=0) > 0)
    error = np.zeros(matrix.shape[1], dtype=np.uint8)
    error[rng.choice(covered, size=weight, replace=False)] = 1
    return error, syndrome_for(error, matrix)


def test_adopting_fixture_actually_fuses():
    """Guard against a vacuous suite: the fixture must clear both gates."""
    matrix, order, _llrs = _adopting_fixture()
    assert (matrix.sum(axis=1) >= 32).all()
    assert _fused_step_fraction(matrix, order) >= 0.75
    # And the same matrix with every row cut to degree 31 does not clear them,
    # which is what makes the degree gate a real decision on this shape.
    assert _fused_step_fraction(_cut_to_degree_31(matrix), order) == 0.0


@pytest.mark.parametrize("route", ("default", "paired", "plain"))
@pytest.mark.parametrize("trial", range(4))
def test_fused_iteration_matches_the_unfused_float32_oracle(trial, route):
    """The decoder's own route, the scalar pair kernel and the scalar plain round (on shorter rows) against the
    reference; the readback names the body that ran.
    """
    matrix, order, llrs = _adopting_fixture()
    if route == "plain":
        matrix = _cut_to_degree_31(matrix)
    rng = np.random.default_rng(900 + trial)
    _error, syndrome = _nonzero_syndrome(matrix, rng)
    assert syndrome.any()

    max_iterations = 4
    expected, expected_iterations, expected_posterior, expected_converged = (
        _serial_horizontal_min_sum_oracle(
            matrix, llrs, syndrome, order, max_iterations))

    decoder = ldpc.BpDecoder(
        problem=matrix,
        channel_llrs=llrs,
        max_iterations=max_iterations,
        schedule=ldpc.BpSchedule.SerialHorizontalCheckwise,
        check_update=ldpc.BpCheckUpdate.MinSum,
        layers=[[i] for i in [int(v) for v in order]],
        **({} if route == "default" else {"backend": "scalar"}),
    )
    if route != "default":
        assert not decoder._serial_horizontal_edge_simd_active
        assert not decoder._serial_horizontal_wave_active
        assert (decoder._serial_check_row_pair_steps > 0) == (route == "paired")
    decoding = np.asarray(decoder.decode(syndrome), dtype=np.uint8)
    assert np.array_equal(decoding, expected)
    assert decoder.iter == expected_iterations
    assert bool(decoder.converged) == expected_converged
    # Bit for bit: fusing two commuting rows may not perturb
    # a single posterior mantissa.
    assert np.array_equal(
        np.asarray(decoder.log_prob_ratios, dtype=np.float32).view(np.uint32),
        expected_posterior.view(np.uint32))


def test_every_layer_declines_row_pairing():
    """``EveryLayer`` tests after every row, so it runs without pairs, with equal results."""
    matrix, order, llrs = _adopting_fixture()
    _error, syndrome = _nonzero_syndrome(
        matrix, np.random.default_rng(77), weight=4)
    expected, _iterations, _posterior, converged = (
        _serial_horizontal_min_sum_oracle(
            matrix, llrs, syndrome, order, 4, every_step=True))
    ensemble = EnsembleBpDecoder(
        matrix,
        channel_llrs=llrs,
        members=[
            ensemble_native.SerialEnsembleMember(
                axis=ensemble_native.SerialEnsembleAxis.HorizontalChecks,
                order=[int(v) for v in order],
            )
        ],
        max_iterations=4,
        convergence_check=ensemble_native.SerialEnsembleConvergenceCheck.EveryLayer,
    )
    rows, _iters = ensemble.batch_decode(
        np.ascontiguousarray(syndrome.reshape(1, -1)), num_threads=1, details=True)
    _iters = _iters.iterations
    assert converged
    assert np.array_equal(np.asarray(rows[0], dtype=np.uint8), expected)


def test_scalar_members_and_forced_simd_agree_on_an_adopting_cohort():
    """The scalar members pair rows, the AVX2 cross-shot kernel does not, and the bytes are equal."""
    # The claim is that the two kernels agree, so it needs both of them: a
    # build or CPU with no cross-shot object has one arm to compare and
    # nothing to compare it with.
    skip_without_forced_simd()
    matrix, _order, llrs = _adopting_fixture()
    rng = np.random.default_rng(4242)
    syndromes = []
    for _ in range(12):
        _error, syndrome = _nonzero_syndrome(matrix, rng)
        syndromes.append(syndrome)
    syndromes = np.ascontiguousarray(np.stack(syndromes))

    def run(simd_mode, **options):
        decoder = EnsembleBpDecoder(
            matrix,
            channel_llrs=llrs,
            ensemble_size=4,
            axes=[ensemble_native.SerialEnsembleAxis.HorizontalChecks] * 4,
            seed=11,
            max_iterations=4,
            correction_limit=1,
            _simd_mode=simd_mode,
            collect_statistics=True,
            **options,
        )
        rows, _iterations = decoder.batch_decode(syndromes, num_threads=2, details=True)
        _iterations = _iterations.iterations
        return np.asarray(rows, dtype=np.uint8), decoder.counters

    # The fused arm is the scalar cap: without it the members of the per-shot
    # loop run the edge-as-lane row kernel.
    off_rows, off_counters = run(
        ensemble_native.SerialEnsembleSimdMode.Off, backend="scalar")
    force_rows, force_counters = run(ensemble_native.SerialEnsembleSimdMode.Force)
    assert np.array_equal(off_rows, force_rows)
    # Non-vacuity: the two arms must really be the two different kernels.
    assert off_counters["selected_backend"] == ensemble_native.SerialEnsembleBackend.Scalar
    assert force_counters["selected_backend"] != (
        ensemble_native.SerialEnsembleBackend.Scalar)
    assert force_counters["selected_vector_width"] > 1
