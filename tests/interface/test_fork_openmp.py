"""A forked child decodes on every OpenMP route after its parent has.

GNU libgomp keeps its thread pool in the process that opened it, so a child
forked after its parent opened a team of two or more threads would wait for
ever on its next such team. The library names every region's width through
`runtime::openmp_team`, which resolves every team to one worker in such a
child; the child then publishes the one-worker answer, which is the parent's
answer on every route below. Each call runs once in the parent, then in a
forked child that arms a 20 s alarm, so a hang ends the child by SIGALRM and
fails the test. Unbound and under `OMP_PROC_BIND=close OMP_PLACES=cores`. The
child's counters read the width that ran: one worker on every OpenMP team, and a
persistent team at its full width, which the child forms of its own (its
parent's workers do not exist there): the sector's path team, unbound and on the
places of a close binding, and the float matrix ensemble's batch-one member team
unbound (under a binding it keeps its OpenMP region).
That difference is also the witness of which executor ran a one-shot sector
call under each OpenMP environment (the last test).
"""

from __future__ import annotations

import os
import textwrap

import pytest

from _subprocess import run_ldpc_python


def _sanitizer_runtime_without_fork_handling() -> bool:
    """Whether this process runs under an AddressSanitizer runtime that does not intercept fork.

    Such a runtime (GCC's libasan.so.8 exports no fork interceptor) does not hold its allocator across a fork, so a
    thread that holds an allocator lock at the instant another thread forks leaves it held in the child, and the
    child's first small allocation waits for ever. In this file's probes the stuck child is single-threaded and blocked
    in the runtime's ``SizeClassAllocator64::GetFromAllocator`` under ``runtime::team_cpus()``, in about two runs in a
    hundred. That is the runtime's limitation: every other build keeps the strict tests.
    """
    import ctypes

    try:
        with open("/proc/self/maps", encoding="ascii", errors="replace") as maps:
            paths = {line.split()[-1] for line in maps if "libasan" in line.rsplit("/", 1)[-1]}
    except OSError:
        return False
    for path in sorted(paths):
        try:
            runtime = ctypes.CDLL(path)
        except OSError:
            continue
        return not any(hasattr(runtime, name) for name in ("___interceptor_fork", "__interceptor_fork"))
    return False


_FORK_UNDER_SANITIZER = pytest.mark.skipif(
    _sanitizer_runtime_without_fork_handling(),
    reason="the AddressSanitizer runtime does not intercept fork, so a child forked while another thread holds its "
    "allocator lock can wait for ever",
)

_SCRIPT = textwrap.dedent("""
    import os, signal, sys
    import numpy as np
    import stim
    import ldpc
    from ldpc.sector import SectorModel, _SectorDecoder as SectorDecoder

    rng = np.random.default_rng(71)
    pcm = np.zeros((60, 140), dtype=np.uint8)
    for column in range(140):
        pcm[rng.choice(60, size=3, replace=False), column] = 1
    syndromes = ((rng.random((64, 140)) < 0.05).astype(np.uint8) @ pcm.T % 2).astype(np.uint8)
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.03, before_measure_flip_probability=0.03)
    shots = circuit.compile_detector_sampler(seed=5).sample(64).astype(np.uint8)
    model = SectorModel.from_circuit(circuit)
    rows = lambda x: np.asarray(x[0] if isinstance(x, tuple) else x).tobytes()
    def bp(**kw):
        return ldpc.BpDecoder(problem=pcm, channel_probs=0.05, max_iterations=8, precision="f32", **kw)
    def ensemble(cls, **kw):
        return getattr(ldpc, ("_" if cls.startswith("Ensemble") else "") + cls)(problem=pcm, channel_probs=0.05, max_iterations=8, precision="f32", **kw)
    cases = {
        "BpDecoder.batch_decode T2": (bp, lambda d: rows(d.batch_decode(syndromes, num_threads=2))),
        "EnsembleBpLsdDecoder.decode": (lambda: ensemble("EnsembleBpLsdDecoder"),
                                        lambda d: b"".join(rows(d.decode(s)) for s in syndromes[:8])),
        "EnsembleBpDecoder.decode team": (lambda: ensemble("EnsembleBpDecoder", _execution_policy="PathParallelLatency"),
                                             lambda d: b"".join(rows(d.decode(s)) for s in syndromes[:8])),
        "EnsembleBpLsdDecoder.batch_decode T2": (lambda: ensemble("EnsembleBpLsdDecoder"),
                                                 lambda d: rows(d.batch_decode(syndromes, num_threads=2))),
        "SectorDecoder.decode paths=4": (lambda: SectorDecoder(model, ensemble_size=4),
                                         lambda d: b"".join(rows(d.decode(s, num_threads=4)) for s in shots[:8])),
        "SectorDecoder.batch_decode T2": (lambda: SectorDecoder(model, ensemble_size=4),
                                          lambda d: rows(d.batch_decode(shots, num_threads=2))),
        "BpOsdDecoder osd_order=3 T2": (lambda: ensemble("BpOsdDecoder", osd_method="OSD_CS", osd_order=3),
                                        lambda d: rows(d.batch_decode(syndromes, num_threads=2))),
    }
    bad = []
    for name, (build, call) in cases.items():
        decoder = build()
        want = call(decoder)
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read)
            signal.alarm(20)
            try:
                os.write(write, b"equal" if call(decoder) == want else b"different")
            except BaseException as error:
                os.write(write, repr(error).encode())
            os._exit(0)
        os.close(write)
        _, status = os.waitpid(pid, 0)
        verdict = os.read(read, 1000).decode()
        os.close(read)
        if os.WIFSIGNALED(status):
            verdict = f"signal {os.WTERMSIG(status)}"
        print(name, verdict)
        if verdict != "equal":
            bad.append((name, verdict))
    assert not bad, bad
    # The child's teams read back their width: one worker on every OpenMP team, a persistent team at its own. The
    # member team runs on the persistent team unbound and on an OpenMP region under a binding.
    bound = sys.argv[1] == "bound"
    ensemble = ldpc._EnsembleBpLsdDecoder(problem=pcm, channel_probs=0.05, max_iterations=8, precision="f32",
                                           collect_statistics=True)
    sector = SectorDecoder(model, ensemble_size=4)
    def widths():
        ensemble.decode(syndromes[3])
        member_team = ensemble.counters['effective_workers']
        sector.decode(shots[3], num_threads=4)
        path_team = sector.counters["workers_used"]
        sector.batch_decode(shots, num_threads=2)
        return member_team, path_team, sector.counters["workers_used"]
    parent = widths()
    # The member team forms on two CPUs. The sector's path and batch teams run one worker a physical core, so they form
    # only on two physical cores (a one-core host runs each on one worker, which the child then keeps).
    cores = int(ldpc._core._runtime_cpu_budget()[1])
    assert parent[0] > 1 and (parent[1] > 1) == (parent[2] > 1) == (cores > 1), (parent, cores)
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        signal.alarm(20)
        os.write(write, repr(widths()).encode())
        os._exit(0)
    os.close(write)
    os.waitpid(pid, 0)
    child = os.read(read, 1000).decode()
    assert child == repr((1 if bound else parent[0], parent[1], 1)), (parent, child)
    print("fork children: PASS")
""")


@_FORK_UNDER_SANITIZER
@pytest.mark.parametrize("binding", ["unbound", "bound"])
def test_a_forked_child_decodes_on_every_openmp_route(binding: str) -> None:
    if not hasattr(os, "fork") or not hasattr(os, "sched_getaffinity"):
        pytest.skip("needs fork and a CPU affinity")
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two CPUs for a team")
    pytest.importorskip("stim")
    environment = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_THREAD_LIMIT", "OMP_DYNAMIC"):
        environment.pop(name, None)
    if binding == "bound":
        environment.update(OMP_PROC_BIND="close", OMP_PLACES="cores")
    completed = run_ldpc_python(_SCRIPT, args=[binding], env=environment, timeout=300)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "fork children: PASS" in completed.stdout


_EXECUTOR = textwrap.dedent("""
    import os, signal, sys
    import numpy as np
    import stim
    import ldpc
    from ldpc.sector import SectorModel, _SectorDecoder as SectorDecoder

    width = int(sys.argv[1])
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.03, before_measure_flip_probability=0.03)
    shots = circuit.compile_detector_sampler(seed=5).sample(200).astype(np.uint8)
    shots = shots[shots.any(axis=1)][:24]
    decoder = SectorDecoder(SectorModel.from_circuit(circuit), ensemble_size=4)
    want = [bytes(decoder.decode(s, num_threads=1)) for s in shots]
    before = set(os.listdir("/proc/self/task"))
    def team():
        rows, used = [], set()
        for s in shots:
            rows.append(bytes(decoder.decode(s, num_threads=width)))
            used.add(decoder.counters["workers_used"])
        return rows, used
    rows, used = team()
    assert rows == want, "the team publishes the one-worker bytes"
    # Before any OpenMP team every thread the calls started is a persistent worker; on a close binding's places
    # each pins itself, as it starts, to one CPU of a place of its own, and no call moves it. A worker the open jobs
    # left out may not have run yet: the read is repeated until every pin has taken, for at most 20 s.
    import time
    deadline = time.monotonic() + 20
    while True:
        pins = [tuple(sorted(os.sched_getaffinity(int(t)))) for t in set(os.listdir("/proc/self/task")) - before]
        pinned = len(pins) == width - 1 and all(len(p) == 1 for p in pins) and len(set(pins)) == len(pins)
        if pinned or os.environ.get("OMP_PROC_BIND") != "close" or time.monotonic() > deadline:
            break
        os.sched_yield()
    print("pinned", pinned, pins)
    # An OpenMP team of two through ldpc, then a fork: in the child every OpenMP region runs one worker, while the
    # persistent team runs at its width, so the child's width names the executor.
    decoder.batch_decode(shots, num_threads=2)
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read)
        signal.alarm(20)
        rows, child = team()
        os.write(write, repr((rows == want, max(child))).encode())
        os._exit(0)
    os.close(write)
    os.waitpid(pid, 0)
    equal, child = eval(os.read(read, 1000).decode())
    assert equal, "the child publishes the one-worker bytes"
    print("executor", "team" if child == width else "openmp" if child == 1 else child, max(used))
""")


def _executor_cases():
    # (environment, the executor a one-shot call of `width` takes, given whether its places spread SMT siblings)
    return {
        "unbound": ({}, lambda spreads, width: "team"),
        "close-cores": ({"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}, lambda spreads, width: "team"),
        "places-threads": ({"OMP_PLACES": "threads"}, lambda spreads, width: "openmp" if spreads else "team"),
        "master": ({"OMP_PROC_BIND": "master"}, lambda spreads, width: "openmp"),
        "spread": ({"OMP_PROC_BIND": "spread"}, lambda spreads, width: "openmp"),
        "dynamic": ({"OMP_DYNAMIC": "true"}, lambda spreads, width: "openmp"),
        "thread-limit": (None, lambda spreads, width: "openmp"),
    }


@_FORK_UNDER_SANITIZER
@pytest.mark.parametrize("case", list(_executor_cases()))
def test_the_one_shot_path_team_executor_under_each_openmp_environment(case: str) -> None:
    """A one-shot sector call runs on the thread's persistent team unbound and under a close binding (on its places),
    and on OpenMP regions under every other environment; each publishes the one-worker bytes. A call from inside a
    parallel region runs one worker (``tests/cpp/sector_decoder_probe.cpp``)."""
    if not hasattr(os, "fork") or not hasattr(os, "sched_getaffinity"):
        pytest.skip("needs fork and a CPU affinity")
    pytest.importorskip("stim")
    import ldpc
    from _helpers import resolved_team_width

    cores = int(ldpc._core._runtime_cpu_budget()[1])
    width = min(resolved_team_width(4), cores)
    if width < 2:
        pytest.skip(f"thread budget: a path team needs two physical cores and two workers (budget {width})")
    logical = len(os.sched_getaffinity(0))
    # OMP_PLACES=threads lists SMT siblings as places: a team that fits on distinct cores opens spread.
    spreads = logical > cores and logical >= 2 * width
    environment, expected = _executor_cases()[case]
    if environment is None:
        environment = {"OMP_THREAD_LIMIT": str(width - 1)}
    env = {k: v for k, v in os.environ.items() if not k.startswith("OMP_")}
    env.update(environment)
    completed = run_ldpc_python(_EXECUTOR, args=[str(width)], env=env, timeout=300)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    line = next(l for l in completed.stdout.splitlines() if l.startswith("executor "))
    _, executor, used = line.split()
    assert executor == expected(spreads, width), (case, line)
    if case == "close-cores":
        assert "pinned True" in completed.stdout, completed.stdout
    if case == "thread-limit":
        assert int(used) <= width - 1, line
    elif case == "dynamic":  # the runtime may grant fewer threads
        assert int(used) <= width, line
    else:
        assert int(used) == width, line
