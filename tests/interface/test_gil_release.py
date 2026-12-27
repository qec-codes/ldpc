"""The native calls release the interpreter's lock, and calls at the same time each return what they return alone.

A second thread counts while a long call runs, at a switch interval of 10 us: a call that held the lock would leave it the
switches around the call alone. No clock is read. The other tests run in a process of their own, whose time limit ends a
deadlock."""

from __future__ import annotations

import itertools
import sys
import threading

import numpy as np
import pytest

import ldpc
from _circuits import circuit_syndromes, raw_matrices, surface_circuit
from _helpers import decoder_named, packed_logical
from _subprocess import run_in_fresh_process

DECODERS = {"BpDecoder": dict(max_iterations=40), "OsdDecoder": {}, "BpOsdDecoder": dict(max_iterations=20), "LsdDecoder": {},
            "BpLsdDecoder": dict(max_iterations=20), "EnsembleBpLsdDecoder": dict(ensemble_size=2, seed=1, max_iterations=12),
            "EnsembleBpOsdDecoder": dict(ensemble_size=2, seed=1, max_iterations=12)}


def problem(distance: int, shots: int, noise: float, **options):
    """The keywords of a surface code's matrix, and shots of it."""
    circuit = surface_circuit(distance, distance, p=noise)
    model = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    given = dict(problem=model.check_matrix, channel_probs=model.channel_probs, precision="f64", **options)
    return given, circuit_syndromes(circuit, shots, 11).astype(np.uint8)


def observables(matrix) -> np.ndarray:
    rows = np.zeros((2, matrix.shape[1]), np.uint8)
    rows[0, ::3] = rows[1, 1::3] = 1
    return rows


def counted_during(call) -> int:
    """How far a second thread counts while ``call()`` runs."""
    count, running = 0, True

    def witness() -> None:
        nonlocal count
        while running:
            count += 1

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    thread = threading.Thread(target=witness, daemon=True)
    try:
        thread.start()
        before = count
        call()
        return count - before
    finally:
        running = False
        thread.join()
        sys.setswitchinterval(interval)


@pytest.mark.parametrize("entry", ["BpDecoder", "OsdDecoder", "EnsembleBpLsdDecoder", "packed predictions", "single shot"])
def test_a_native_call_lets_another_python_thread_run(entry: str) -> None:
    # each call takes about half a second: OSD is the fastest, the ensemble the slowest
    given, rows = problem(5, {"OsdDecoder": 16000, "BpDecoder": 2000}.get(entry, 1000), 0.02)
    if entry == "single shot":
        decoder = ldpc.BpDecoder(**given, max_iterations=20000, _check_syndrome=False)
        call = lambda: decoder.decode(rows[0])  # noqa: E731
    elif entry == "packed predictions":
        decoder = decoder_named("EnsembleBpLsdDecoder")(**given, **DECODERS["EnsembleBpLsdDecoder"],
                                                        logical_observables=observables(given["problem"]))
        packed = np.packbits(rows, axis=1, bitorder="little")
        call = lambda: packed_logical(decoder, packed, num_threads=1)  # noqa: E731
    else:
        decoder = decoder_named(entry)(**given, **DECODERS[entry])
        call = lambda: decoder.batch_decode(rows, num_threads=1)  # noqa: E731
    # The least of three: this thread can be descheduled while the other holds the lock around a call.
    assert min(counted_during(call) for _ in range(3)) > 2_000_000, "the call held the interpreter's lock"


def together(prepare, count: int) -> list:
    """The results of ``prepare(0)()`` to ``prepare(count - 1)()``, a thread each, which call at the same time."""
    start, results, errors = threading.Barrier(count), [None] * count, []

    def worker(index: int) -> None:
        try:
            call = prepare(index)
            start.wait()
            results[index] = call()
        except BaseException as error:  # noqa: BLE001 - raised below, in the thread that joins
            errors.append(error)
            start.abort()

    threads = [threading.Thread(target=worker, args=(index,), daemon=True) for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def check_four_threads(name: str) -> None:
    """Four threads with the shots in an order of their own: on a decoder each, all on one, and by the packed entry."""
    given, shots = problem(3, 512, 0.03)
    orders = [np.random.default_rng(index).permutation(len(shots)) for index in range(4)]

    def rows(decoder, shots, threads):
        return decoder.batch_decode(shots.tolist(), num_threads=threads)

    def singles(decoder, shots, threads):
        return np.array([decoder.decode(shot.tolist()) for shot in shots])

    def packed(decoder, shots, threads):
        return packed_logical(decoder, np.packbits(shots, axis=1, bitorder="little"), num_threads=threads)

    ways = [(False, {}, [rows] * 4), (True, {}, [rows, singles] * 2)]
    if name.startswith("Ensemble"):
        ways.append((False, {"logical_observables": observables(given["problem"])}, [packed] * 4))
    for shared, options, calls in ways:
        def build():
            return decoder_named(name)(**given, **DECODERS[name], **options)  # noqa: B023

        def prepare(index, one=build() if shared else None):
            decoder = one or build()  # noqa: B023
            return lambda: calls[index](decoder, shots[orders[index]], 2)  # noqa: B023

        alone = np.asarray(calls[0](build(), shots, 1))
        assert len({alone[order].tobytes() for order in orders}) == 4  # another thread's rows would show
        for got, order in zip(together(prepare, 4), orders):
            np.testing.assert_array_equal(got, alone[order], err_msg=f"{name}, shared: {shared}")


@pytest.mark.parametrize("name", DECODERS)
def test_each_of_four_threads_gets_the_rows_of_its_own_shots(name: str) -> None:
    run_in_fresh_process(__file__, f"check_four_threads({name!r})")


def check_a_window_and_its_inner_decoder() -> None:
    from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan

    matrix = np.eye(6, 7, dtype=np.uint8) + np.eye(6, 7, 1, dtype=np.uint8)
    probabilities = np.linspace(0.03, 0.21, 7)
    shots = np.repeat(np.array(list(itertools.product((0, 1), repeat=6)), np.uint8), 48, axis=0)
    inner = ldpc.BpLsdDecoder(matrix, channel_probs=probabilities, max_iterations=7, schedule="SerialHorizontalCheckwise")
    window = SlidingWindowDecoder(_SlidingWindowPlan(matrix, range(6), window=6), lambda local, priors: inner,
                                  channel_probs=probabilities)
    calls = [lambda: window.batch_decode_correction(shots, num_threads=2),
             lambda: inner.batch_decode(shots[::-1], num_threads=2)]  # in another order, so that swapped rows show
    alone = [np.array(call()) for call in calls]
    np.testing.assert_array_equal(alone[0] @ matrix.T % 2, shots)
    np.testing.assert_array_equal(alone[0], alone[1][::-1])
    assert not np.array_equal(*alone)
    for _ in range(4):
        assert all(together(lambda index: lambda: all(np.array_equal(calls[index](), alone[index]) for _ in range(250)), 2))


def test_a_window_and_a_caller_of_the_decoder_inside_it_each_get_their_own_rows() -> None:
    run_in_fresh_process(__file__, "check_a_window_and_its_inner_decoder()", timeout=240)


def check_iter_during_a_call(name: str, precision: str) -> None:
    """The rows of a ring of checks add to zero, so a syndrome of odd weight has no solution and BP runs every round."""
    bits, budget = 2000, 20000
    matrix = np.eye(bits, dtype=np.uint8) + np.roll(np.eye(bits, dtype=np.uint8), 1, axis=1)
    decoder = getattr(ldpc, name)(matrix, channel_probs=0.05, max_iterations=budget, precision=precision)
    unsolvable = np.eye(1, bits, dtype=np.uint8)[0]
    for _ in range(10):
        decoder.decode(np.zeros(bits, np.uint8))
        before, seen, done = decoder.iter, set(), threading.Event()

        def read() -> None:
            while not done.is_set():  # noqa: B023
                seen.add(decoder.iter)  # noqa: B023

        def call() -> None:
            try:
                decoder.decode(unsolvable)
            finally:
                done.set()  # noqa: B023

        together(lambda index: (read, call)[index], 2)  # noqa: B023
        assert decoder.iter == budget != before
        assert seen <= {before, budget}, f"read during a call: {sorted(seen - {before, budget})[:8]}"
        if budget in seen:  # a read between the end of the call and the word that it is done
            return
    raise AssertionError("no read of iter reported the finished call")


@pytest.mark.parametrize("name, precision", [("BpDecoder", "f32"), ("BpDecoder", "i16"), ("BpOsdDecoder", "f32")])
def test_iter_read_during_a_call_is_that_of_a_finished_call(name: str, precision: str) -> None:
    run_in_fresh_process(__file__, f"check_iter_during_a_call({name!r}, {precision!r})")
