"""How many of a shot's paths run at once: the record ``path_capacity`` and ``ldpc.PathOversubscriptionWarning``.

``explain()`` states the capacity (``available``, the physical cores that the process may use, whatever a call asks for),
``counters`` the team that the last shot ran on: 1 where its paths ran in turn, 0 where none ran. ``rounds`` is how often that
team starts paths. A decoder whose call names more paths than fit warns once, at construction, and runs them all the same.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pytest

import ldpc

pytest.importorskip("stim")

from _circuits import surface_circuit
from _helpers import (affinity_cores, DecodingPlan, EnsembleBpDecoder, ExecutionProfile, hamming74_pcm, is_unavailable_isa_refusal,
                      route_object_runs, SectorDecoder)
from _subprocess import run_ldpc_python
from ldpc import _core
from ldpc._decoders import quantization
from ldpc._runtime import path_capacity
from ldpc.sector import SectorModel
from ldpc.window import detector_rounds_from_coordinates, SlidingWindowDecoder

Warned = ldpc.PathOversubscriptionWarning
CIRCUIT = surface_circuit()
ROUNDS = detector_rounds_from_coordinates(CIRCUIT, time_coordinate=2)


@pytest.fixture(autouse=True)
def unwarned():
    path_capacity._reset_registry()
    yield
    path_capacity._reset_registry()


@pytest.fixture(scope="module")
def model() -> SectorModel:
    return SectorModel.from_circuit(CIRCUIT)


@pytest.fixture(scope="module")
def shots() -> np.ndarray:
    rows = CIRCUIT.compile_detector_sampler(seed=5).sample(512).astype(np.uint8)
    return rows[rows.any(axis=1)]


def capacity(budget) -> int:
    """The threads one shot's paths may run on at once: physical cores within the worker budget."""
    physical, workers = int(budget[1]), int(budget[2])
    return max(1, physical if 0 < physical < workers else workers)


CORES = capacity(_core._runtime_cpu_budget())
MANY = CORES + 1


def record(paths: int, available: int) -> dict:
    return {"paths": paths, "requested": paths, "available": available, "rounds": -(-paths // available) if available else 0,
            "unit": "threads", "task_threads": 0}


@contextmanager
def warned(count: int, start: str = ""):
    """The block emits ``count`` of the warnings, each beginning with ``start``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    found = [entry for entry in caught if issubclass(entry.category, Warned)]
    assert len(found) == count and all(str(entry.message).startswith(start) and entry.filename == __file__ for entry in found), found


def ensemble(size: int, matrix: np.ndarray, **options):
    return EnsembleBpDecoder(matrix, channel_probs=[0.05] * matrix.shape[1], ensemble_size=size, seed=3, max_iterations=4, **options)


def test_the_configuration_states_the_cores_and_never_lowers_the_count(model) -> None:
    for paths in sorted({1, 2, MANY}):
        with warned(int(paths > CORES)):
            decoder = SectorDecoder(model, ensemble_size=paths)
        assert decoder.explain()["path_capacity"] == record(paths, CORES) == decoder._native.path_capacity
        assert decoder.explain()["options"]["ensemble_size"] == paths


@pytest.mark.filterwarnings("ignore::ldpc.PathOversubscriptionWarning")
def test_the_counters_state_the_team_of_the_last_shot(model, shots) -> None:
    decoder = SectorDecoder(model, ensemble_size=4)
    for call, ran in ((lambda: None, record(0, 0)), (lambda: decoder.decode(shots[0], num_threads=1), record(4, 1)),
                      (lambda: decoder.decode(np.zeros_like(shots[0]), num_threads=1), record(4, 0)),
                      (lambda: decoder.batch_decode(shots[:64], num_threads=2), record(4, 1))):  # a tile runs its paths in turn
        call()
        assert decoder.counters["path_capacity"] == ran
    decoder.decode(shots[0])
    team = decoder.counters["workers_used"]
    assert 1 <= team <= min(4, CORES) and decoder.counters["path_capacity"] == record(4, team)
    assert decoder.explain()["path_capacity"] == record(4, CORES)
    members = ensemble(4, hamming74_pcm(), _execution_policy="PathParallelLatency")
    assert members.explain()["path_capacity"] == record(4, CORES) == members._path_capacity
    assert members.counters["path_capacity"] == record(4, 1)
    members.decode(np.array([1, 0, 1], np.uint8))
    team = members.counters["path_capacity"]["available"]
    assert 1 <= team <= 4 and members.counters["path_capacity"] == record(4, team)
    members.batch_decode(np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], np.uint8), num_threads=1)
    assert members.counters["path_capacity"] == record(4, 1)


def test_the_warning_comes_once_for_a_configuration_and_never_from_a_call(model, shots) -> None:
    with pytest.warns(Warned) as caught:
        decoder = SectorDecoder(model, ensemble_size=MANY)
    words = str(caught[0].message)
    assert issubclass(Warned, UserWarning) and caught[0].message.record == record(MANY, CORES)
    assert words.startswith(f"Vibe: decode() is slower here, because the {MANY} paths of a shot ask for {MANY} threads at once")
    assert "take 2 rounds, so one shot takes up to 2 times as long" in words and "The predictions do not change" in words
    with warned(0):
        SectorDecoder(model, ensemble_size=MANY)
        SectorDecoder(model, ensemble_size=min(2, CORES))
        decoder.decode(shots[0])
        decoder.batch_decode(shots[:8])
    path_capacity._reset_registry()
    with warnings.catch_warnings():  # one that raises is not counted as shown
        warnings.simplefilter("error", Warned)
        for _ in range(2):
            with pytest.raises(Warned):
                SectorDecoder(model, ensemble_size=MANY)


@pytest.mark.parametrize("scope", [path_capacity.quiet, quantization.suppressed, quantization.worker_scope])
def test_a_rebuild_a_probe_and_a_sinter_worker_are_silent_and_leave_the_warning_to_come(model, scope) -> None:
    with warned(0), scope():
        decoder = SectorDecoder(model, ensemble_size=MANY)
    assert decoder.explain()["path_capacity"]["rounds"] == 2
    with warned(1):
        SectorDecoder(model, ensemble_size=MANY)


def test_a_build_without_openmp_runs_paths_in_turn_on_any_host_and_does_not_warn(model, monkeypatch) -> None:
    assert _core._HAS_OPENMP is True
    monkeypatch.setattr(_core, "_HAS_OPENMP", False)
    with warned(0):
        decoder = SectorDecoder(model, ensemble_size=MANY)
    assert decoder.explain()["path_capacity"]["rounds"] == 2


def test_a_window_and_a_plan_warn_once_in_the_name_of_the_door(model, shots) -> None:
    with warned(1, "SlidingWindowDecoder: "):
        window = SlidingWindowDecoder._from_sector(model, ROUNDS, window=2, commit=1, ensemble_size=MANY)
    assert window.path_capacity == record(MANY, CORES)
    window.decode(shots[0], num_threads=1)
    ran = window.counters["path_capacity"]
    assert ran["paths"] == MANY and ran["available"] in (0, 1)  # 0 where the last window was empty
    path_capacity._reset_registry()
    with warned(1, "Vibe: "):
        ldpc.Vibe(model, detector_rounds=ROUNDS, window=2, commit=1, ensemble_size=MANY)
    path_capacity._reset_registry()
    with warned(1, "DecodingPlan.compile: "):
        plan = DecodingPlan("vibe", options={"method": "sector_passing", "ensemble_size": MANY}).compile(
            model, execution=ExecutionProfile(num_threads=1))
        plan.decode(shots[0])
    assert plan.explain()["path_capacity"] == record(MANY, CORES)  # the profile's count is a request of its calls
    assert plan.diagnostics["path_capacity"] == record(MANY, 1)


def test_an_ensemble_warns_only_where_a_team_runs_its_members() -> None:
    if MANY > 128:
        pytest.skip("the host holds more cores than an ensemble has members")
    matrix = np.hstack([np.ones((6, 1), np.uint8), np.eye(6, dtype=np.uint8)])  # six checks of one bit: 720 distinct orders
    with warned(0):
        quiet = ensemble(MANY, matrix)  # for throughput, members in turn or as streams
    assert quiet.explain()["path_capacity"]["rounds"] == 2
    with pytest.warns(Warned, match=rf"^EnsembleBpDecoder: decode\(\) is slower here, because the {MANY} members of a shot ask for "
                                    rf"{MANY} threads.* a smaller ensemble_size="):
        assert ensemble(MANY, matrix, _execution_policy="PathParallelLatency").ensemble_size == MANY


# Processes with fewer cores or threads --------------------------------------------------------------------------------


def child(script: str, **options) -> dict:
    done = run_ldpc_python(script, timeout=300, **options)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.slow
def test_a_thread_limit_narrows_the_team_that_the_counters_state() -> None:
    """Four threads asked for and two allowed. The child names its whole thread environment, so no inherited word counts."""
    report = child(r"""
import json, warnings
import numpy as np, ldpc
warnings.simplefilter("ignore")
matrix = np.hstack([np.ones((6, 1), np.uint8), np.eye(6, dtype=np.uint8)])
report = {"workers": int(ldpc._core._runtime_cpu_budget()[2])}
for precision in ("f32", "i16", "i8"):
    try:
        decoder = ldpc._EnsembleBpDecoder(matrix, channel_probs=[0.05] * 7, ensemble_size=4, seed=3, max_iterations=4,
                                          _execution_policy="PathParallelLatency", precision=precision)
    except RuntimeError as error:
        report[precision] = str(error)
        continue
    decoder.decode(np.array([1, 0, 1, 0, 0, 0], np.uint8))
    report[precision] = [decoder.counters["selected_execution_policy"].name, decoder.counters["path_capacity"]]
print(json.dumps(report))
""", env={**os.environ, "OMP_NUM_THREADS": "4", "OMP_THREAD_LIMIT": "2", "OMP_DYNAMIC": "FALSE"})
    granted = min(2, report.pop("workers"))  # one where the child holds a single CPU
    if isinstance(report["i16"], str):  # the one store without a scalar form
        assert not route_object_runs(family="ensemble", precision="i16", route="cross_shot", axis="horizontal")
        assert is_unavailable_isa_refusal(report.pop("i16"))
    assert {"f32", "i8"} <= set(report)
    assert all(entry == ["PathParallelLatency", record(4, granted)] for entry in report.values()), report


@pytest.mark.slow
@pytest.mark.parametrize("smt", [False, True], ids=["two CPUs", "one core's SMT siblings"])
def test_a_narrow_affinity_narrows_the_record_and_warns(smt: bool) -> None:
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("thread-budget: the host has no affinity API")
    cpus = sorted(os.sched_getaffinity(0))
    chosen = next((c[:2] for c in affinity_cores(cpus) if len(c) >= 2), []) if smt else cpus[:2]
    if len(chosen) < 2:
        pytest.skip("thread-budget: the process holds no such pair of CPUs")
    report = child(r"""
import json, warnings
import numpy as np, stim, ldpc
from ldpc.sector import SectorModel, _SectorDecoder
circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=5e-3)
matrix = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], np.uint8)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    built = [_SectorDecoder(SectorModel.from_circuit(circuit), ensemble_size=4),
             ldpc._EnsembleBpDecoder(matrix, channel_probs=[0.05] * 7, ensemble_size=4, seed=3, max_iterations=4,
                                    _execution_policy="PathParallelLatency")]
print(json.dumps({"budget": list(ldpc._core._runtime_cpu_budget()[:3]), "records": [d.explain()["path_capacity"] for d in built],
                  "warnings": [str(e.message) for e in caught if issubclass(e.category, ldpc.PathOversubscriptionWarning)]}))
""", cpu_affinity=chosen)
    available = capacity(report["budget"])
    assert 1 <= available <= 2 and (not smt or report["budget"][1] <= 0 or available == 1)  # two siblings are one core
    assert report["records"] == [record(4, available)] * 2
    assert len(report["warnings"]) == 2 and f"take {-(-4 // available)} rounds" in report["warnings"][0]


def test_vibe_warns_only_of_a_count_that_the_call_names() -> None:
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("thread-budget: the host has no affinity API")
    report = child(r"""
import json, warnings
import stim, ldpc
circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=5e-3)
matrix = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
prior = {"channel_probs": 0.05}
report = []
for problem, keywords in ((circuit, {}), (circuit, {"window": 2}), (matrix, prior),
                          (circuit, {"ensemble_size": 8}), (circuit, {"ensemble_size": 4, "window": 2})):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decoder = ldpc.Vibe(problem, **keywords)
    report.append(["ensemble_size" in keywords, decoder.explain()["path_capacity"]["rounds"],
                   sum(issubclass(entry.category, ldpc.PathOversubscriptionWarning) for entry in caught)])
print(json.dumps(report))
""", cpu_affinity=[min(os.sched_getaffinity(0))])
    assert all(rounds > 1 and count == int(named) for named, rounds, count in report), report


def test_the_cores_of_a_partial_affinity_are_told_apart(monkeypatch) -> None:
    siblings = {"cpu0": "0,4", "cpu1": "1-2,5", "cpu2": "1-2,5", "cpu4": "0,4", "cpu7": "3,7"}
    monkeypatch.setattr(Path, "read_text", lambda path: siblings[path.parents[1].name])
    assert affinity_cores([7, 4, 1, 2, 0]) == [[0, 4], [1, 2], [7]]
