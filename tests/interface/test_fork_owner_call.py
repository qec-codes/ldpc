"""A child forked while another thread is inside a decode refuses that decoder at once and decodes on a new one.

The CPU owner's call lock (`src_python/call/call_state.hpp`, after a fork) poisons, in a forked child, every decoder that
had a call in flight in another thread at the fork: each later call on it raises at once, where it would otherwise
wait for ever on a mutex no thread releases, while a decoder idle at the fork decodes as before. Each case runs in a
fresh process (`tests/_subprocess.py`). A thread there decodes batches of at least 0.2 s in a loop; the process forks
once that thread has been inside its call for a quarter of a call, and a fork counts only when the thread's call
began before it and returned after it (otherwise it is taken again). The child reports through a pipe under a hard
20 s alarm: the busy decoder raises within a second, twice, and a decoder built in the child decodes the parent's
row; after a fork with the thread idle, the same decoder decodes the parent's row.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap

import pytest

from _subprocess import run_ldpc_python
from test_fork_openmp import _FORK_UNDER_SANITIZER
from _circuits import circuit_path

_SCRIPT = textwrap.dedent("""
    import json, os, signal, sys, threading, time, warnings
    import numpy as np
    import ldpc

    warnings.simplefilter("ignore")
    kind = sys.argv[1]
    if kind == "Vibe":
        import stim
        circuit = stim.Circuit.from_file(sys.argv[2])   # the sector route
        rows = circuit.compile_detector_sampler(seed=5).sample(4096).astype(np.uint8)
        build = lambda: ldpc.Vibe(circuit)
    else:
        rng = np.random.default_rng(7)
        pcm = np.zeros((300, 600), dtype=np.uint8)
        for column in range(600):
            pcm[rng.choice(300, size=3, replace=False), column] = 1
        rows = ((rng.random((4096, 600)) < 0.03).astype(np.uint8) @ pcm.T % 2).astype(np.uint8)
        build = lambda: ldpc.BpDecoder(problem=pcm, channel_probs=0.03, max_iterations=30, precision="f32")
    decoder = build()
    want = np.asarray(decoder.decode(rows[7])).tobytes()
    begun = time.monotonic(); decoder.batch_decode(rows, num_threads=1); took = time.monotonic() - begun
    if took < 0.2:
        copies = int(0.2 / max(took, 1e-4)) + 1
        rows = np.ascontiguousarray(np.tile(rows, (copies, 1))); took *= copies

    state = {"inside": False, "started": 0.0, "calls": []}
    gate = threading.Event(); gate.set(); stop = threading.Event()
    def loop():
        while True:
            gate.wait()
            if stop.is_set():
                return
            state["started"] = time.monotonic(); state["inside"] = True
            decoder.batch_decode(rows, num_threads=1)
            state["calls"].append((state["started"], time.monotonic())); state["inside"] = False
    worker = threading.Thread(target=loop, daemon=True); worker.start()

    def child(busy):
        signal.signal(signal.SIGALRM, signal.SIG_DFL); signal.alarm(20)
        report = {}
        if busy:
            for attempt in ("first", "second"):
                begun = time.monotonic()
                try:
                    decoder.decode(rows[7]); report[attempt] = "decoded"
                except RuntimeError as error:
                    report[attempt] = {"seconds": time.monotonic() - begun, "message": str(error)}
            report["new"] = np.asarray(build().decode(rows[7])).tobytes() == want
        else:
            report["same"] = np.asarray(decoder.decode(rows[7])).tobytes() == want
        return report

    def fork(busy):
        read, write = os.pipe()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            before = time.monotonic(); pid = os.fork()
        if pid == 0:
            os.close(read)
            try:
                os.write(write, json.dumps(child(busy)).encode())
            finally:
                os._exit(0)
        after = time.monotonic()
        os.close(write)
        _, status = os.waitpid(pid, 0)
        text = os.read(read, 1 << 16).decode(); os.close(read)
        if os.WIFSIGNALED(status):
            return before, after, {"signal": os.WTERMSIG(status)}
        return before, after, json.loads(text)

    result = {"seconds_per_call": took}
    for trial in range(5):
        while not (state["inside"] and time.monotonic() - state["started"] >= took / 4):
            time.sleep(0.001)
        before, after, report = fork(True)
        while state["inside"] and state["started"] < before:   # the call the fork interrupted, until it returns
            time.sleep(0.001)
        if any(start < before and end > after for start, end in state["calls"]):
            result["busy"] = report; break
    gate.clear()
    while state["inside"]:
        time.sleep(0.001)
    result["idle"] = fork(False)[2]
    stop.set(); gate.set(); worker.join(30)
    print("RESULT " + json.dumps(result))
""")


@_FORK_UNDER_SANITIZER
@pytest.mark.parametrize("kind", ["Vibe", "BpDecoder"])
def test_a_child_refuses_a_decoder_another_thread_was_using_at_the_fork(kind: str) -> None:
    if not hasattr(os, "fork") or not sys.platform.startswith("linux"):
        pytest.skip("needs fork on Linux")
    if kind == "Vibe":
        pytest.importorskip("stim")
    circuit = circuit_path("superdense_uniform_d5_p1e-3")
    completed = run_ldpc_python(_SCRIPT, args=[kind, str(circuit)], timeout=300)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT "))
    result = json.loads(line[len("RESULT "):])
    assert "busy" in result, f"no fork landed inside a call: {result}"
    busy = result["busy"]
    for attempt in ("first", "second"):
        refusal = busy[attempt]
        assert isinstance(refusal, dict), busy
        assert refusal["seconds"] < 1.0, busy
        assert refusal["message"].startswith(
            "this decoder was in use by another thread when the process forked; construct a new decoder in the child"
        ), busy
    assert busy["new"] is True, busy
    assert result["idle"] == {"same": True}, result
