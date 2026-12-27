"""Child processes that decode with this process's package and extension, however this process found them.

An editable install, an extension built elsewhere or a copy on ``PYTHONPATH`` can lead an ordinary child to other files.
``run_ldpc_python`` holds a script to this process's files, ``run_under_cap`` caps its instruction set and
``run_in_fresh_process`` calls a function of a test file there. ``package_environment`` is for commands that start Python by
themselves.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence

#: What a child runs before its script, without ``site``'s hooks. The CPUs are narrowed before anything loads OpenMP.
_CHILD = """
import importlib.util, json, os, sys
(files, folders, sys.path[:], cpus, script), sys.argv[1:] = json.loads(sys.argv[1]), sys.argv[2:]
if cpus:
    os.sched_setaffinity(0, cpus)
class Finder:
    def find_spec(name, path=None, target=None):
        if name in files:
            return importlib.util.spec_from_file_location(
                name, files[name], submodule_search_locations=folders if name == "ldpc" else None)
sys.meta_path.insert(0, Finder)
exec(compile(script, "<child>", "exec"), {"__name__": "__main__"})
"""

_CALL = """
import importlib.util, sys, ldpc
file, call, backend = sys.argv[1:]
if backend and backend != ldpc.simd_backend():
    raise SystemExit(f"skipped: {backend} asked, {ldpc.simd_backend()} selected")
spec = importlib.util.spec_from_file_location("test_file", file)
spec.loader.exec_module(tests := importlib.util.module_from_spec(spec))
exec(call, vars(tests))
print("RAN")
"""


def package_environment() -> dict[str, str]:
    """The environment of a child process that finds this process's package first."""
    import ldpc

    folder = str(Path(ldpc.__file__).resolve().parents[1])
    return {**os.environ, "PYTHONPATH": os.pathsep.join([folder, *filter(None, [os.environ.get("PYTHONPATH")])])}


def run_ldpc_python(code: str, *, args: Sequence[str] = (), env: Mapping[str, str] | None = None, timeout: float = 60,
                    cwd: str | os.PathLike[str] | None = None, cpu_affinity: Sequence[int] = (),
                    ) -> subprocess.CompletedProcess[str]:
    """Run ``code`` with ``args`` as its ``sys.argv[1:]``; ``env`` is the child's whole environment, as for ``subprocess.run``."""
    import ldpc

    files = {"ldpc": ldpc.__file__, "ldpc._core": ldpc._core.__file__}
    setup = [files, list(ldpc.__path__), [os.path.abspath(path) for path in sys.path], list(cpu_affinity), code]
    return subprocess.run([sys.executable, "-S", "-c", _CHILD, json.dumps(setup), *args], env=env, cwd=cwd,
                          capture_output=True, text=True, timeout=timeout)


def run_under_cap(cap: str | None, code: str, **options) -> subprocess.CompletedProcess[str]:
    """``run_ldpc_python`` with ``LDPC_SIMD_BACKEND=cap``, or without the variable for ``None``."""
    environment = {key: value for key, value in os.environ.items() if key != "LDPC_SIMD_BACKEND"}
    return run_ldpc_python(code, env=environment | ({} if cap is None else {"LDPC_SIMD_BACKEND": cap}), **options)


def run_in_fresh_process(test_file: str, call: str, *, backend: str | None = None, timeout: float = 120) -> None:
    """Run ``call`` with the names of ``test_file`` in a process of its own, which a deadlock cannot outlive.

    A ``backend`` caps that process, and the test is skipped where the build and the CPU select another. ``neon`` is no word
    of ``LDPC_SIMD_BACKEND`` and runs without a cap.
    """
    import pytest

    arguments = dict(args=[os.path.abspath(test_file), call, backend or ""], timeout=timeout)
    done = (run_ldpc_python(_CALL, **arguments) if backend is None
            else run_under_cap(None if backend == "neon" else backend, _CALL, **arguments))
    if done.stderr.startswith("skipped: "):
        pytest.skip(done.stderr.strip())
    assert done.returncode == 0 and done.stdout.endswith("RAN\n"), done.stdout + done.stderr
