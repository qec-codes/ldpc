"""BP+LSD-0 and BP+OSD-0 run a small batch, and a block of a larger one with few nonzero shots, shot by shot on the object of
a single ``decode()``. The limit is in ``runtime/call_shape.hpp``, and ``explain()`` names the route of a call.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc

from _circuits import sample
from _helpers import decoder_named, ensemble_native

FLOATS = ("f32", "f64")
H, V = ldpc.BpSchedule.SerialHorizontalCheckwise, ldpc.BpSchedule.SerialVerticalBitwise
#: Every public schedule, with the layers that the integer formats refuse.
CELLS = [(precision, dict(schedule=schedule, layered=layered)) for precision in (*FLOATS, "i16", "i8")
         for schedule, layered in ((ldpc.BpSchedule.Flooding, None), (ldpc.BpSchedule.SingleScanFlooding, None), (H, False),
                                   (V, False), (H, True), (V, True)) if precision in FLOATS or not layered]


@pytest.fixture(scope="module")
def problem():
    """The nonzero syndromes in turns, one with the most detection events and one as drawn: a short prefix holds shots that
    BP answers and shots that reach the repair."""
    data = sample("surface_uniform_d5_x_p1e-3")
    rows = data.syndromes[data.syndromes.any(axis=1)]
    most = np.argsort(-rows.sum(axis=1, dtype=np.int64), kind="stable")
    return data, rows[np.stack([most, np.arange(len(rows))], axis=1).ravel()]


def _blocks(rows, counts, size=256):
    """Blocks of as many shots as a thread takes at once, with so many nonzero ones at the start of each."""
    batch = np.zeros((size * len(counts), rows.shape[1]), np.uint8)
    for block, count in enumerate(counts):
        batch[size * block:][:count] = rows[:count]
    return batch


def _publishes(decoder, rows, threads=1):
    corrections, details = decoder.batch_decode_correction(rows, num_threads=threads, details=True)
    failed = decoder.last_batch_bp_failed_shots
    flips = decoder.batch_decode(rows, num_threads=threads)
    assert decoder.last_batch_bp_failed_shots == failed
    return corrections.tobytes(), details.iterations.tobytes(), details.converged.tobytes(), flips.tobytes(), failed


def _limit(decoder):
    """The least batch that shares its vectors among the shots."""
    return next(shots for shots in range(1, 40)
                if decoder.explain(shots, num_threads=1)["routes"]["cross_shot"]["consulted"])


@pytest.mark.parametrize("decoder_class", (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder))
@pytest.mark.parametrize("precision, options", CELLS)
def test_few_shots_run_one_by_one_with_the_rows_of_a_large_batch(problem, decoder_class, precision, options):
    data, rows = problem
    decoder, scalar = (decoder_class(
        data.pcm, channel_probs=data.channel_probs, precision=precision, max_iterations=10, backend=backend,
        logical_observables=data.logical_observables, **{name: value for name, value in options.items() if value is not None})
        for backend in ("auto", "scalar"))
    limit, single = _limit(decoder), decoder.explain(1, "single")["effective_executor"]
    assert all(decoder.explain(shots, num_threads=1)["effective_executor"] == single for shots in range(1, limit))
    assert 0 < _publishes(scalar, rows[:33])[-1] < 33
    few = max(1, limit - 1)
    #: A batch, and whether all of it runs shot by shot.
    calls = [(rows[:shots], shots < limit) for shots in sorted({1, 2, few, limit, limit + 1, 9, 33})]
    calls += [(_blocks(rows, (few, few)), limit > 1), (_blocks(rows, (256, few, 1))[:513], False)]
    for batch, alone in calls:
        expected = _publishes(scalar, batch)
        for threads in (3, 1):
            assert _publishes(decoder, batch, threads) == expected, (len(batch), threads)
        if precision in FLOATS:
            assert decoder._last_flat_batch_used_native is not alone, len(batch)
        elif alone and single == "scalar":
            assert decoder._last_batch_native_vector_bytes == 0, len(batch)


@pytest.mark.parametrize("axis", ("HorizontalChecks", "VerticalBits"))
@pytest.mark.parametrize("precision", FLOATS)
@pytest.mark.parametrize("name", ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"))
def test_the_counters_of_one_path_name_the_object_that_ran(problem, name, precision, axis):
    """An ensemble of one path takes the batches of BP: all its blocks shot by shot here, then a full block."""
    data, rows = problem
    options = dict(channel_probs=data.channel_probs, max_iterations=10, layered=True, precision=precision)
    limit = _limit(ldpc.BpLsdDecoder(data.pcm, schedule=H if axis == "HorizontalChecks" else V, **options))
    if limit == 1:
        pytest.skip("no per-shot route: the process scalar cap runs the scalar engine")
    decoder = decoder_named(name)(data.pcm, ensemble_size=1, collect_statistics=True, seed=7,
                                  axes=[getattr(ensemble_native.SerialEnsembleAxis, axis)], **options,
                                  **({} if name == "EnsembleBpDecoder" else dict(correction_limit=1)))

    def ran(batch):
        decoder.batch_decode(batch, num_threads=1)
        counters = decoder.counters
        return f"{str(counters['selected_backend']).split('.')[-1]} w{int(counters['selected_vector_width'])}"

    few = _blocks(rows, [limit - 1] * 4, 1025)[:4096] if name == "EnsembleBpDecoder" else _blocks(rows, [limit - 1] * 2)
    assert ran(few) == decoder.explain(1, entry_point="single")["effective_executor"]
    assert ran(rows[:512]) != "Scalar w1"
