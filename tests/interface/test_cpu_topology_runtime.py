"""Python/native contract for the one CPU-topology authority.

Python captures affinity before importing the OpenMP-linked extension only to
preserve information libgomp may erase. Logical, physical and recommended
worker counts, including fork and later-affinity refresh, are resolved by the
native runtime used by C++ pools.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys

import pytest

import ldpc
from _subprocess import package_environment


def test_l3_domains_unknown_without_affinity(monkeypatch):
    from _helpers import l3_domain_core_counts

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert l3_domain_core_counts() is None


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity")
    or not hasattr(os, "sched_setaffinity")
    or not hasattr(os, "fork")
    or shutil.which("taskset") is None,
    reason="Linux affinity, fork and taskset are required",
)
def test_import_binding_exact_equal_pin_and_fork_use_native_refresh():
    available = sorted(os.sched_getaffinity(0))
    if len(available) < 2:
        pytest.skip("the test process has fewer than two available CPUs")

    # Retain gaps where the host cpuset permits them. This catches
    # scanners that stop at the first missing CPU ID.
    selected = list(dict.fromkeys(
        [available[0], available[min(2, len(available) - 1)], available[-1]]
    ))
    if len(selected) < 2:
        pytest.skip("no distinct affinity IDs are available")

    script = r"""
import json
import os

before = sorted(os.sched_getaffinity(0))
import ldpc
import numpy as np

after_import = sorted(os.sched_getaffinity(0))
initial = tuple(ldpc._core._runtime_cpu_budget())
# Force an actual decoder worker team after configuration. libgomp must not
# silently leave the leader re-pinned when that team joins or exits.
pcm = np.eye(3, dtype=np.uint8)
decoder = ldpc.BpDecoder(
    problem=pcm,
    channel_probs=np.full(3, 0.1, dtype=np.float32),
    max_iterations=2,
)
rows = np.tile(np.asarray([[1, 0, 1]], dtype=np.uint8), (64, 1))
decoder.batch_decode(rows, num_threads=len(before))
team_active_workers = decoder._batch_worker_active_workers
after_team = sorted(os.sched_getaffinity(0))
after_team_budget = tuple(ldpc._core._runtime_cpu_budget())

# The parent supplies an explicit first OpenMP place, rather than relying on
# libgomp's ordering for the `threads` shorthand. Pinning back to that exact
# former place must be a real live restriction, not mistaken for the
# import-time transition.
former_libgomp_place = [int(os.environ["LDPC_TEST_FORMER_OMP_CPU"])]
os.sched_setaffinity(0, set(former_libgomp_place))
after_equal_pin = sorted(os.sched_getaffinity(0))
narrowed = tuple(ldpc._core._runtime_cpu_budget())
decoder.batch_decode(rows, num_threads=len(before))
narrowed_active_workers = decoder._batch_worker_active_workers

child = os.fork()
if child == 0:
    child_budget = tuple(ldpc._core._runtime_cpu_budget())
    ok = (
        child_budget[0] == 1
        and child_budget[2] == 1
        and child_budget[4] == os.getpid()
    )
    os._exit(0 if ok else 17)

_, status = os.waitpid(child, 0)
os.sched_setaffinity(0, set(before))
widened = tuple(ldpc._core._runtime_cpu_budget())
print(json.dumps({
    "before": before,
    "after_import": after_import,
    "after_team": after_team,
    "after_team_budget": after_team_budget,
    "team_active_workers": team_active_workers,
    "former_libgomp_place": former_libgomp_place,
    "after_equal_pin": after_equal_pin,
    "initial": initial,
    "narrowed": narrowed,
    "narrowed_active_workers": narrowed_active_workers,
    "widened": widened,
    "child_ok": os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0,
}))
"""
    env = os.environ.copy()
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = ",".join(f"{{{cpu}}}" for cpu in selected)
    env["LDPC_TEST_FORMER_OMP_CPU"] = str(selected[0])
    completed = subprocess.run(
        [
            shutil.which("taskset") or "taskset",
            "-c",
            ",".join(map(str, selected)),
            sys.executable,
            "-c",
            script,
        ],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["after_import"] == payload["before"]
    assert payload["after_team"] == payload["before"]
    assert payload["team_active_workers"] == payload["initial"][2]
    assert payload["initial"][0] == len(payload["before"])
    assert 1 <= payload["initial"][2] <= len(payload["before"])
    assert 0 <= payload["initial"][1] <= len(payload["before"])
    assert payload["after_team_budget"][0] == len(payload["before"])
    assert payload["after_team_budget"][2] == payload["initial"][2]
    assert payload["after_equal_pin"] == payload["former_libgomp_place"]
    assert payload["narrowed"][0] == 1
    assert payload["narrowed"][2] == 1
    assert payload["narrowed_active_workers"] == 1
    assert payload["child_ok"] is True
    assert payload["widened"][0] == len(payload["before"])
    assert payload["widened"][2] == payload["initial"][2]


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="process affinity is a Linux API")
def test_an_import_in_a_wider_thread_leaves_the_main_thread_on_its_cpu() -> None:
    cpus = sorted(os.sched_getaffinity(0))[:2]
    if len(cpus) < 2:
        pytest.skip("needs two allowed CPUs")
    script = f"""
import os
from concurrent.futures import ThreadPoolExecutor
os.sched_setaffinity(0, {{{cpus[0]}}})
def load():
    os.sched_setaffinity(0, {set(cpus)})
    assert os.sched_getaffinity(0) == {set(cpus)}
    import ldpc
    ldpc._core._runtime_cpu_budget()
    return ldpc.__file__
with ThreadPoolExecutor(1) as worker:
    print(worker.submit(load).result())
print(sorted(os.sched_getaffinity(0)))
"""
    completed = subprocess.run([sys.executable, "-c", script], env=package_environment() | {"OMP_PROC_BIND": "close"},
                               text=True, capture_output=True, check=False, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[:2] == [ldpc.__file__, str(cpus[:1])]
