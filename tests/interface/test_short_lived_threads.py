"""Threads that end right after their first decode on several threads. Each ends a team of workers of its own, some of
which may not have begun to run."""

import pytest

from _subprocess import run_ldpc_python

pytest.importorskip("stim")

SCRIPT = """
import threading, time
import numpy as np, stim, ldpc
circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=5, after_clifford_depolarization=0.01)
decoder = ldpc.Vibe(circuit)
shots = circuit.compile_detector_sampler(seed=5).sample(50).astype(np.uint8)
expected, equal = decoder.batch_decode(shots), []
def decode(shot, threads):   # a decode that raises leaves no entry
    equal.append(np.array_equal(decoder.decode(shots[shot], num_threads=threads), expected[shot]))
for turn in range(200):
    thread = threading.Thread(target=decode, args=(turn % 50, 8 if turn % 2 else 2))
    thread.start()
    thread.join()
assert equal == [True] * 200, (len(equal), equal.count(False))
def decode_on(shot):   # a refused call takes the GIL while its exception is handled
    while True:
        try: decoder.decode(shot)
        except ValueError: pass
for shot in shots[0], shots[0][1:]:   # both still inside a call when the script ends
    threading.Thread(target=decode_on, args=(shot,), daemon=True).start()
time.sleep(0.1)
"""


def test_a_thread_may_end_right_after_its_first_decode():
    done = run_ldpc_python(SCRIPT, timeout=60)  # a thread that cannot end runs into the time limit
    assert done.returncode == 0, done.stderr[-1500:]


# ----------------------------------------------------------------------------
# Threads that build their first decoder at the same time, in a process that has built none
# ----------------------------------------------------------------------------


SCRIPT_CONSTRUCTION = """
import threading
import stim, ldpc
circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.01)
start, built = threading.Barrier(12), []
def build():   # a constructor that raises leaves no entry, and its message on stderr
    start.wait()
    ldpc.Vibe(circuit)
    built.append(True)
threads = [threading.Thread(target=build) for _ in range(12)]
for thread in threads: thread.start()
for thread in threads: thread.join()
assert len(built) == 12, len(built)
"""


def test_the_first_vibe_of_many_threads_builds():
    for _ in range(4):   # threads that wait for each other run into the time limit
        done = run_ldpc_python(SCRIPT_CONSTRUCTION, timeout=20)
        assert done.returncode == 0, done.stderr[-1500:]
