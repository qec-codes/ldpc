"""Owns standalone OSD-0 decoder API contracts.

Direct ``decode`` calls, the refusals and the empty shapes, independently of the BP pipeline. Batches, threads and
reuse are held by ``test_repair_route_regressions.py`` and the logical output by
``test_decode_output_rule.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import OSD_DTYPES, hamming74_pcm, syndrome_for

DTYPES = OSD_DTYPES


@pytest.mark.parametrize("name,cls", DTYPES)
def test_osd0_solve_picks_least_reliable_bit(name, cls):
    # Column 6 participates in all three checks; with an all-ones syndrome and a
    # least-reliable (most-negative LLR) column 6, OSD-0 should select it.
    pcm = hamming74_pcm()
    dec = cls(pcm)
    llrs = [5.0] * 7
    llrs[6] = -5.0
    syndrome = [1, 1, 1]  # column 6 alone explains this syndrome
    out = dec.decode(syndrome, llrs=llrs)
    assert syndrome_for(out, pcm).tolist() == syndrome
    assert out[6] == 1


@pytest.mark.parametrize("name,cls", DTYPES)
@pytest.mark.parametrize("bad_llr", [float("nan"), float("inf"), -float("inf")])
def test_osd0_external_solve_rejects_nonfinite_llrs(
    name, cls, bad_llr
):
    del name
    pcm = hamming74_pcm()
    decoder = cls(pcm)
    llrs = [1.0] * pcm.shape[1]
    llrs[-1] = bad_llr
    with pytest.raises(RuntimeError, match="finite"):
        decoder.decode([0] * pcm.shape[0], llrs=llrs)


@pytest.mark.parametrize("name,cls", DTYPES)
@pytest.mark.parametrize("argument", ["channel_probs", "channel_llrs"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_osd0_constructor_rejects_nonfinite_channels(
    name, cls, argument, bad_value
):
    del name
    pcm = hamming74_pcm()
    values = [0.1] * pcm.shape[1]
    values[-1] = bad_value
    refusal = ((ValueError, "probabilities from 0 to 1; got") if argument == "channel_probs" else
               (RuntimeError, "finite"))
    with pytest.raises(refusal[0], match=refusal[1]):
        cls(pcm, **{argument: values})


@pytest.mark.parametrize("name,cls", DTYPES)
def test_osd0_uses_sparse_adapter_canonical_parity(name, cls):
    del name
    scipy_sparse = pytest.importorskip("scipy.sparse")
    # The Python sparse adapter parity-folds duplicate coordinates before the
    # strict canonical PCM reaches OSD. Bit 0 cancels and only bit 1 remains.
    pcm = scipy_sparse.coo_matrix(
        (
            np.ones(3, dtype=np.uint8),
            (np.zeros(3, dtype=np.int32), np.asarray([0, 0, 1])),
        ),
        shape=(1, 2),
    )
    decoder = cls(pcm)
    correction = decoder.decode([1], llrs=[-10.0, 10.0])

    assert decoder.converged
    assert np.array_equal(correction, [0, 1])


@pytest.mark.parametrize("name,cls", DTYPES)
def test_osd0_zero_dimension_matrices_are_defined(name, cls):
    del name
    empty = ldpc.PCM(0, 0, [0], [])
    decoder = cls(
        empty,
        logical_observables=ldpc.PCM(1, 0, [0, 0], []),
    )
    # decode follows logical_observables, with caller LLRs as with the stored channel.
    assert np.array_equal(decoder.decode([], llrs=[]), [0])
    assert decoder.converged
    assert decoder.batch_decode([[], []], num_threads=2).tolist() == [[0], [0]]

    assert np.array_equal(decoder.decode([], llrs=[]), [0])
    assert decoder.converged

    no_columns = cls(ldpc.PCM(1, 0, [0, 0], []))
    assert np.array_equal(no_columns.decode([0], llrs=[]), np.zeros(0))
    assert no_columns.converged
    assert np.array_equal(no_columns.decode([1], llrs=[]), np.zeros(0))
    assert not no_columns.converged
    assert no_columns.batch_decode([[0], [1]], num_threads=2).tolist() == [
        [],
        [],
    ]


@pytest.mark.parametrize("name,cls", DTYPES)
def test_osd0_zero_rows_over_real_columns_are_decoded(name, cls):
    """No checks, four real bits: the packed row buffers are empty.

    The test above covers the two empty-buffer shapes whose bit count is zero.
    This is the third one, and the only one that publishes a non-empty
    decoding from empty buffers, so it is the shape that pins the per-shot
    reset against an empty packed matrix, on every entry that reaches it.
    """
    del name
    decoder = cls(ldpc.PCM(0, 4, [0], []), channel_probs=[0.1] * 4)
    assert np.array_equal(decoder.decode([], llrs=[0.5, -0.5, 0.5, -0.5]), [0, 0, 0, 0])
    assert decoder.converged
    assert np.array_equal(decoder.decode([]), [0, 0, 0, 0])
    assert decoder.converged
    # Reuse and the batch entry take the prevalidated path, so both run here
    # beside a single `decode`.
    assert decoder.batch_decode([[], [], []], num_threads=2).tolist() == [
        [0, 0, 0, 0]
    ] * 3
    assert np.array_equal(decoder.decode([], llrs=[0.5, -0.5, 0.5, -0.5]), [0, 0, 0, 0])
