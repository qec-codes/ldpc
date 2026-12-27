"""Correctness and public-surface tests for the maintained CPU LSD-0 family.

Batches, threads and reuse are held by ``test_repair_route_regressions.py`` and the logical output by
``test_decode_output_rule.py``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import ldpc
from _helpers import at_precision, hamming74_pcm, syndrome_for

HAMMING = hamming74_pcm()


DTYPES = [
    ("f32", at_precision(ldpc.LsdDecoder, "f32"), np.float32),
    ("f64", at_precision(ldpc.LsdDecoder, "f64"), np.float64),
]


@pytest.mark.parametrize("name,decoder_cls,dtype", DTYPES)
def test_lsd0_corrects_every_single_bit_error_on_hamming(
    name, decoder_cls, dtype
):
    del name
    decoder = decoder_cls(HAMMING)
    for bit in range(HAMMING.shape[1]):
        error = np.zeros(HAMMING.shape[1], dtype=np.uint8)
        error[bit] = 1
        syndrome = syndrome_for(error, HAMMING)
        llrs = np.full(HAMMING.shape[1], 4.0, dtype=dtype)
        llrs[bit] = -4.0
        correction = np.asarray(decoder.decode(syndrome, llrs=llrs), dtype=np.uint8)
        assert decoder.converged
        assert np.array_equal((HAMMING @ correction) & 1, syndrome)
        assert np.array_equal(correction, error)


def test_lsd0_grows_through_the_least_reliable_bit_first():
    pcm = np.asarray([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)
    syndrome = [1, 0]
    llrs = [2.0, 2.0, -5.0]

    decoder = ldpc.LsdDecoder(pcm)

    assert np.array_equal(decoder.decode(syndrome, llrs=llrs), [0, 0, 1])


def test_lsd0_rejects_invalid_options_and_nonfinite_llrs():
    with pytest.raises(RuntimeError, match="bits_per_step"):
        ldpc.LsdDecoder(HAMMING, bits_per_step=0)
    decoder = ldpc.LsdDecoder(HAMMING)
    with pytest.raises(RuntimeError, match="finite LLR"):
        decoder.decode([1, 0, 0], llrs=[np.nan] * HAMMING.shape[1])
    with pytest.raises(RuntimeError, match="finite"):
        ldpc.LsdDecoder(
            HAMMING,
            channel_llrs=[np.nan] * HAMMING.shape[1],
        )
    with pytest.raises(ValueError, match="from 0 to 1; got nan"):
        ldpc.LsdDecoder(
            HAMMING,
            channel_probs=[np.nan] * HAMMING.shape[1],
        )


@pytest.mark.parametrize("name,decoder_cls,dtype", DTYPES)
def test_lsd0_uses_sparse_adapter_canonical_graph_for_proof_and_logicals(
    name, decoder_cls, dtype
):
    del name
    scipy_sparse = pytest.importorskip("scipy.sparse")
    # The final row contains bit 8 twice. The Python sparse boundary folds the
    # pair over GF(2), leaving one canonical graph for proof and the LSD basis.
    csr_ptr = [0, 2, 4, 7, 10, 17]
    csr_ind = [1, 3, 9, 1, 2, 4, 8, 2, 4, 7, 4, 8, 2, 1, 7, 5, 8]
    row_ind = np.repeat(np.arange(5, dtype=np.int32), np.diff(csr_ptr))
    pcm = scipy_sparse.coo_matrix(
        (np.ones(len(csr_ind), dtype=np.uint8), (row_ind, csr_ind)),
        shape=(5, 10),
    )
    syndrome = [0, 0, 1, 0, 1]
    llrs = np.asarray(
        [
            0.13661835,
            0.54450697,
            0.1831892,
            0.547612,
            0.04192724,
            0.24831708,
            0.14217143,
            0.0,
            -0.0864221,
            0.42821404,
        ],
        dtype=dtype,
    )

    logical = np.zeros((1, 10), dtype=np.uint8)
    logical[0, 5] = 1
    decoder = decoder_cls(pcm, logical_observables=logical)
    correction = np.asarray(decoder.decode_correction(syndrome, llrs=llrs), dtype=np.uint8)
    assert decoder.converged

    observed = [
        int(np.bitwise_xor.reduce(correction[csr_ind[csr_ptr[row] : csr_ptr[row + 1]]]))
        for row in range(5)
    ]
    assert observed == syndrome

    prediction = decoder.decode(syndrome, llrs=llrs)
    assert decoder.converged
    assert prediction == [int(correction[5])]


# ---------------------------------------------------------------------------
# ``candidate_tie_shift`` ranks the columns of equal weight: every shift gives a
# valid correction, and some shift another one. The program
# lsd_solver_parity holds the order itself, in the growth and in the solver of
# all columns.
# ---------------------------------------------------------------------------


SEED = 20260808
SHIFTS = [0, 1, 2, 3]


def _degenerate_cases(count=60):
    """Small matrices with repeated and dependent rows, whose clusters can use up their columns, and with equal columns,
    whose ties the shift decides."""
    rng = np.random.default_rng(SEED)
    cases = []
    style = 0
    while len(cases) < count:
        checks = int(rng.integers(3, 7))
        bits = int(rng.integers(3, 10))
        matrix = (rng.random((checks, bits)) < 0.5).astype(np.uint8)
        style = (style + 1) % 4
        if style == 1 and checks > 1:
            matrix[-1] = matrix[0]                      # rank deficient
        elif style == 2 and bits > 1:
            matrix[:, -1] = matrix[:, 0]                # contested ties
        elif style == 3 and checks > 2 and bits > 1:
            matrix[-1] = matrix[0] ^ matrix[1]          # dependent row
            matrix[:, -1] = matrix[:, 0]
        if not matrix.any(axis=0).all() or not matrix.any(axis=1).all():
            continue
        cases.append(matrix)
    return cases


def _decode_all(matrix, shift):
    checks, bits = matrix.shape
    decoder = ldpc.LsdDecoder(
        matrix,
        channel_probs=[0.1] * bits,
        _candidate_tie_shift=shift,
    )
    out = {}
    for syndrome in itertools.product([0, 1], repeat=checks):
        if any(syndrome):
            out[syndrome] = list(decoder.decode(list(syndrome)))
    return out


def _column_space(matrix):
    """Oracle: every syndrome that some correction has."""
    return {tuple((matrix @ np.asarray(correction, dtype=np.uint8)) % 2)
            for correction in itertools.product([0, 1], repeat=matrix.shape[1])}


def test_every_shift_gives_a_valid_correction():
    """A syndrome in the column space of H is reproduced exactly at every shift."""
    checked = 0
    for matrix in _degenerate_cases():
        reachable = _column_space(matrix)
        for shift in SHIFTS:
            for syndrome, correction in _decode_all(matrix, shift).items():
                if syndrome not in reachable:
                    continue
                product = tuple((matrix @ np.asarray(correction, dtype=np.uint8)) % 2)
                assert product == syndrome, f"shift={shift}: {correction} for {syndrome} on\n{matrix}"
                checked += 1
    assert checked > 500, f"only {checked} satisfiable cases were checked"


def test_the_knob_is_live():
    """A non-default shift must still change something.

    If it did not, every assertion in this file would be satisfiable by an
    implementation that ignores ``candidate_tie_shift`` entirely.
    """
    changed = 0
    for matrix in _degenerate_cases():
        outputs = {
            shift: _decode_all(matrix, shift) for shift in SHIFTS
        }
        if any(outputs[shift] != outputs[0] for shift in SHIFTS[1:]):
            changed += 1
    assert changed > 0, "candidate_tie_shift changed nothing anywhere"


def test_the_shift_is_periodic_in_the_column_count():
    """``tie_rank`` rotates the index, so shift and shift + bit_count agree.

    This is the property that says every call site uses the same ``tie_rank``
    helper.
    """
    for matrix in _degenerate_cases(count=12):
        bits = matrix.shape[1]
        for shift in (0, 1, 2):
            assert _decode_all(matrix, shift) == _decode_all(
                matrix, shift + bits
            ), f"shift {shift} and {shift + bits} disagree on\n{matrix}"


def test_a_negative_shift_is_the_same_rotation_from_the_other_side():
    """``tie_rank`` normalises a negative shift, so -1 must equal n - 1."""
    for matrix in _degenerate_cases(count=12):
        bits = matrix.shape[1]
        assert _decode_all(matrix, -1) == _decode_all(
            matrix, bits - 1
        )


def test_the_standalone_solver_reads_back_its_keywords():
    pcm = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
    default = ldpc.LsdDecoder(pcm, channel_probs=[0.1] * 3)
    assert (default.bits_per_step, default._candidate_tie_shift,
            default._small_cluster_enum_max_bits, default.refinement) == (1, 0, 0, 0)
    named = ldpc.LsdDecoder(pcm, channel_probs=[0.1] * 3, bits_per_step=2, _candidate_tie_shift=1)
    assert (named.bits_per_step, named._candidate_tie_shift) == (2, 1)
    assert ldpc.LsdDecoder(pcm, channel_probs=[0.1] * 3,
                            _small_cluster_enum_max_bits=4)._small_cluster_enum_max_bits == 4


@pytest.mark.parametrize("window", [-1, 31, 64])
def test_small_cluster_enum_window_out_of_range_is_refused(window):
    pcm = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
    with pytest.raises(RuntimeError, match="small_cluster_enum_max_bits"):
        ldpc.LsdDecoder(
            pcm, _small_cluster_enum_max_bits=window, precision="f32"
        )


def test_small_cluster_enum_default_is_off_and_changes_nothing():
    """The option's default is 0, and a decoder built with it stated
    explicitly decodes byte-identically to one that never mentions it."""
    rng = np.random.default_rng(20260822)
    pcm = (rng.random((28, 46)) < 0.14).astype(np.uint8)
    llrs = rng.normal(0.0, 2.0, size=pcm.shape[1]).astype(np.float64)
    implicit = ldpc.LsdDecoder(pcm, precision="f64")
    explicit = ldpc.LsdDecoder(
        pcm, _small_cluster_enum_max_bits=0, precision="f64"
    )
    for _ in range(200):
        syndrome = (rng.random(pcm.shape[0]) < 0.2).astype(np.uint8).tolist()
        assert np.array_equal(implicit.decode(syndrome, llrs=llrs), explicit.decode(syndrome, llrs=llrs))
        assert implicit.converged == explicit.converged


def test_small_cluster_enum_keeps_satisfaction_and_validity():
    """Turning the option on changes which valid correction is emitted, and
    nothing else. Every shot that decoded still decodes, every shot that failed
    still fails, and both arms' corrections satisfy H*x = s exactly."""
    # A shape whose clusters really do carry a nullspace: few enough checks
    # that a growing cluster admits dependent columns, which is exactly when a
    # solution coset has more than one member to choose from.
    rng = np.random.default_rng(7)
    pcm = (rng.random((12, 20)) < 0.25).astype(np.uint8)
    llrs = rng.normal(0.0, 2.0, size=pcm.shape[1]).astype(np.float64)
    plain = ldpc.LsdDecoder(pcm, precision="f64")
    enumerating = ldpc.LsdDecoder(
        pcm, _small_cluster_enum_max_bits=20, precision="f64"
    )
    moved = 0
    for _ in range(400):
        syndrome = (rng.random(pcm.shape[0]) < 0.4).astype(np.uint8)
        plain_out = np.asarray(plain.decode(syndrome.tolist(), llrs=llrs), dtype=np.uint8)
        enum_out = np.asarray(
            enumerating.decode(syndrome.tolist(), llrs=llrs), dtype=np.uint8
        )
        assert plain.converged == enumerating.converged
        if plain.converged:
            assert np.array_equal((pcm @ plain_out) & 1, syndrome)
            assert np.array_equal((pcm @ enum_out) & 1, syndrome)
        moved += int(not np.array_equal(plain_out, enum_out))
    assert moved > 0, "the enumeration never changed a correction on this problem"
