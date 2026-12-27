"""The check matrix as a problem: every binary matrix is read as its ones, any other is refused before a value is narrowed, and
a decoder keeps a copy of its own, so nothing done to the matrix or to another decoder of it afterwards changes a row."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import ldpc
from _helpers import decode_info
from _subprocess import run_ldpc_python

NOT_BINARY = "finite binary"


@pytest.mark.parametrize("dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", ">i4", "f4", "f8"])
def test_a_dense_matrix_is_read_by_rows_in_any_layout(dtype: str) -> None:
    data = np.zeros((3, 4099), dtype=dtype)
    data[0, [0, 4095, 4096, -1]] = 1
    data[2, 2::3] = 1
    for matrix in (data, data[::-1, ::-2], np.asfortranarray(data), np.broadcast_to(data[0], (3, 4099))):
        matrix.flags.writeable = False
        pcm = ldpc._core._window_pcm(matrix)
        assert pcm.csr_ptr == [0, *np.cumsum(np.count_nonzero(matrix, axis=1))]
        assert pcm.csr_ind == matrix.nonzero()[1].tolist()


def test_a_wide_or_unaligned_entry_is_checked_before_it_is_narrowed() -> None:
    raw = np.array([[0, 2, 255, 0]], dtype=np.uint8)
    assert ldpc._core._window_pcm(raw.view(bool)).csr_ind == [1, 2]  # any byte but 0 is true
    view = np.ndarray((2, 4098), dtype=np.int64, buffer=bytearray(2 * 4098 * 8 + 1), offset=1)
    view[1, -1] = 1
    assert ldpc._core._window_pcm(view).csr_ind == [4097]
    for wrong in (256, -255, 2**62):
        view[1, -1] = wrong
        with pytest.raises(ValueError, match=NOT_BINARY):
            ldpc._core._window_pcm(view)
    with pytest.raises(ValueError, match=NOT_BINARY):
        ldpc._core._window_pcm(raw)


@pytest.mark.parametrize("form", ["dense", "sparse"])
@pytest.mark.parametrize("value", [2, -1, np.nan, np.inf, -np.inf, 0.5, 1 + 0j, 1 + 1j])
def test_an_entry_other_than_zero_or_one_is_refused(value, form: str) -> None:
    matrix = np.asarray([[1.0, value]])
    if form == "sparse":
        matrix = pytest.importorskip("scipy.sparse").coo_matrix(matrix)
    with pytest.raises(ValueError, match=NOT_BINARY):
        ldpc.BpDecoder(matrix, channel_llrs=[1.0, 1.0], max_iterations=1)


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
@pytest.mark.parametrize("entries, edges", [(2, 0), (3, 1)])
def test_repeated_entries_of_a_sparse_matrix_cancel_in_pairs(entries: int, edges: int, dtype) -> None:
    zeros = np.zeros(entries, np.int32)
    matrix = pytest.importorskip("scipy.sparse").coo_matrix((np.ones(entries, dtype), (zeros, zeros)), shape=(1, 1))
    decoder = ldpc.BpDecoder(matrix, channel_llrs=[-6.0], max_iterations=1)
    row, iterations, converged = decode_info(decoder, [edges])  # the prior says 1, with or without the edge
    assert (decoder.edge_count, row.tolist(), iterations, converged) == (edges, [1], 1, True)


def test_a_matrix_of_row_pointers_is_checked_and_may_have_more_edges_than_sixteen_bits_count() -> None:
    columns = 40_000
    pcm = ldpc.PCM(3, columns, [0, columns, 2 * columns, 2 * columns + 1], [*range(columns), *range(columns), 7])
    assert (pcm.check_count, pcm.bit_count, pcm.edge_count) == (3, columns, 2 * columns + 1)
    for arguments, words in (((1, 1, [0], []), "csr_ptr"), ((1, 1, [0, 1], [2]), "column"), ((1, 2, [0, 3], [0, 0, 1]), "duplicate")):
        with pytest.raises((ValueError, RuntimeError), match=words):
            ldpc.PCM(*arguments)
    assert "csr_ptr" in ldpc.PCM.__doc__ and "Parameters" in ldpc.PCM.__doc__
    for member in ("bit_count", "check_count", "edge_count", "csr_ptr", "csr_ind", "ensure_csc", "has_csc", "clear_csc"):
        assert getattr(ldpc.PCM, member).__doc__, member


#: A matrix shared or freed under a live decoder is a crash or a wrong row, so a process of its own looks for it.
OWNERSHIP = """
import gc, itertools
import numpy as np, ldpc
S = ldpc.BpSchedule
schedules = (S.SerialVerticalBitwise, S.SerialHorizontalCheckwise, S.Flooding, S.SingleScanFlooding)
def make():
    return ldpc.PCM(3, 4, [0, 2, 4, 6], [0, 1, 1, 2, 2, 3])
def build(problem, name="BpDecoder", schedule=schedules[0], **keywords):
    return getattr(ldpc, name)(problem, channel_probs=[0.2, 0.05, 0.05, 0.2], max_iterations=4, schedule=schedule, **keywords)
def right(row, what):  # of the two rows that explain [1, 0, 1] the likelier
    assert row.tolist() == [1, 0, 0, 1], (what, row)
for name, precision in (("BpDecoder", "f32"), ("BpDecoder", "f64"), ("BpLsdDecoder", "f32"), ("BpOsdDecoder", "f32")):
    pcm = make()
    decoder = build(pcm, name, precision=precision)
    right(decoder.decode([1, 0, 1]), name)
    pcm.clear_csc()
    right(decoder.decode([1, 0, 1]), name + " after clear_csc")
    assert (pcm.check_count, pcm.bit_count, list(pcm.csr_ptr), list(pcm.csr_ind)) == (3, 4, [0, 2, 4, 6], [0, 1, 1, 2, 2, 3])
pcm = make()  # forty decoders of one matrix, each with the column order its schedule wants
decoders = [build(pcm, schedule=schedule) for schedule, _ in zip(itertools.cycle(schedules), range(40))]
del pcm
churn = [bytearray(4096) for _ in range(4000)]
for decoder in decoders * 3:
    right(decoder.decode([1, 0, 1]), decoder.schedule)
dense = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
decoder = build(dense)  # no Python object holds the matrix that is read from an array
dense[:] = 0
gc.collect()
churn += [bytearray(4096) for _ in range(4000)]
right(decoder.decode([1, 0, 1]), "dense")
for _ in range(2000):
    build(make()).decode([1, 0, 1])
"""


def test_a_decoder_owns_a_copy_of_its_matrix() -> None:
    done = run_ldpc_python(OWNERSHIP)
    assert done.returncode == 0, (done.returncode, done.stderr[-1500:])


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_an_array_a_call_returned_outlives_later_calls_and_the_decoder(backend: str, precision: str) -> None:
    if backend == "cuda" and "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        pytest.skip("CUDA build required")
    decoder = ldpc.BpDecoder(np.array([[1, 1, 0], [0, 1, 1]], np.uint8), channel_probs=[.1, .2, .3], max_iterations=3,
                             backend=backend, precision=precision, **({"collect_posteriors": True} if backend == "cuda" else {}))
    rows = np.array([[1, 0], [0, 0], [0, 1]], np.uint8)
    iterations = decoder.batch_decode(rows, details=True)[1].iterations
    kept = [iterations] + ([getattr(decoder, name) for name in (
        "batch_converged", "batch_satisfied", "batch_selected_members", "log_prob_ratios", "batch_posteriors")]
        if backend == "cuda" else [decoder.batch_decode(rows, details=True)[1].converged])
    copies = [array.copy() for array in kept]
    other = decoder.batch_decode(rows[::-1], details=True)[1].iterations
    assert not np.shares_memory(other, iterations)
    other[:] = -123
    decoder.batch_decode(np.zeros((40, 2), np.uint8))
    del decoder
    gc.collect()
    for array, copy in zip(kept, copies):
        np.testing.assert_array_equal(array, copy)
