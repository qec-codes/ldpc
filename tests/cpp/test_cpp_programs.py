"""The C++ test programs of tests/cpp, built once for the session, with every run that ctest knows as one test.

CMakeLists.txt names the programs and their runs, so ``ctest`` in the build folder makes the same checks without pytest.
What each program holds stands at the top of its file. LDPC_CPP_SUITE_BUILD_DIR keeps the build folder between sessions.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from _circuits import circuit as packaged_circuit
from _helpers import available_cpus

pytestmark = pytest.mark.slow

_ROOT = Path(__file__).resolve().parents[2]
_RUN_TIMEOUT_SECONDS = 900


def _ctest_names() -> list[str]:
    """The names of the ctest runs, read from CMakeLists.txt, since pytest needs them before anything is built."""
    text = (_ROOT / "CMakeLists.txt").read_text()
    table = text[text.index("set(_ldpc_cpp_suites"):text.index("foreach(_ldpc_cpp_suite IN")]
    names = [name.replace("/", "_") for name in re.findall(r'"([\w/]+)(?:\|\w+)*"', table)]
    return names + re.findall(r"^ *ldpc_cpp_run\((\w+) ", text, re.M)


def _run(command: list[str], **keywords) -> subprocess.CompletedProcess[str]:
    # A sanitizer that the caller preloads would load into these programs too, which are not built for one.
    env = {key: value for key, value in os.environ.items() if key != "LD_PRELOAD"} | keywords.pop("env", {})
    return subprocess.run(command, check=False, capture_output=True, text=True, env=env, **keywords)


def _report(completed: subprocess.CompletedProcess[str]) -> str:
    return f"{' '.join(completed.args)}: exit {completed.returncode}\n{completed.stdout}\n{completed.stderr}"


@pytest.fixture(scope="session")
def cpp_programs(tmp_path_factory) -> Path:
    """The folder that holds the built programs."""
    if not any(name and shutil.which(name) for name in (os.environ.get("CXX"), "c++", "g++", "clang++")):
        pytest.skip("no C++ compiler")
    if shutil.which("cmake") is None:
        pytest.skip("no CMake")
    kept = os.environ.get("LDPC_CPP_SUITE_BUILD_DIR")
    folder = Path(kept).expanduser().resolve() if kept else tmp_path_factory.mktemp("ldpc-cpp-programs")
    folder.mkdir(parents=True, exist_ok=True)
    share = available_cpus() // int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", 1))  # every pytest worker builds
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(max(1, share))
    for command in (
        ["cmake", "-S", str(_ROOT), "-B", str(folder), "-DCMAKE_BUILD_TYPE=Release", "-DLDPC_NATIVE_MARCH=OFF",
         "-DLDPC_DISABLE_SIMD=OFF", "-DLDPC_BUILD_CPP_TESTS=ON"],
        ["cmake", "--build", str(folder), "--parallel", jobs],
    ):
        completed = _run(command, timeout=7200)
        assert completed.returncode == 0, _report(completed)
    return folder


@pytest.mark.parametrize("name", _ctest_names())
def test_cpp_program(cpp_programs: Path, name: str) -> None:
    completed = _run(["ctest", "-R", f"^{name}$", "--no-tests=error", "--verbose"], cwd=cpp_programs,
                     timeout=_RUN_TIMEOUT_SECONDS)
    if "***Skipped" in completed.stdout:
        pytest.skip(next((line for line in completed.stdout.splitlines() if "SKIP" in line), name))
    assert completed.returncode == 0, _report(completed)


def test_every_program_of_the_folder_is_built() -> None:
    """Every source file with a ``main`` is a program of CMakeLists.txt, or of cmake/cuda.cmake under ``gpu/``."""
    folder, cuda = _ROOT / "tests/cpp", (_ROOT / "cmake/cuda.cmake").read_text()
    names = set(_ctest_names()) | set(re.findall(r"\w+", cuda[cuda.index("LDPC_BUILD_CPP_TESTS"):]))
    for source in [*folder.glob("*.cpp"), *folder.glob("gpu/*.c*")]:
        if re.search(r"^int main\(", source.read_text(), re.M):
            assert names & {source.stem, "_".join(source.relative_to(folder).with_suffix("").parts)}, source


@pytest.mark.parametrize("name, cap", [
    ("sector_round_minimum_history_probe", "scalar"), ("sector_round_minimum_history_probe", "avx2"),
    ("quantization_report", "scalar"),
    ("node_lane_rounds", "avx2")])
def test_a_cap_runs_no_avx512_instruction(cpp_programs: Path, name: str, cap: str) -> None:
    """valgrind models a CPU without AVX-512 and stops at any such instruction, as a CPU that has none would."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip("only an x86-64 build holds AVX-512 objects")
    if shutil.which("valgrind") is None:
        pytest.skip("valgrind is not installed")
    completed = _run(["valgrind", "-q", str(cpp_programs / f"ldpc_{name}")], timeout=_RUN_TIMEOUT_SECONDS,
                     env={"LDPC_SIMD_BACKEND": cap})
    assert completed.returncode == 0, _report(completed)


@pytest.mark.parametrize("distance,geometries", [(3, ((2, 1),)), (5, ((3, 1), (4, 2)))])
def test_native_hard_reweight_window_install(cpp_programs, distance, geometries):
    """Native sparse/dense parity on each boundary model from the maintained compiler."""
    from ldpc.sector import SectorModel
    from ldpc.window import _prepare_sector_windows, detector_rounds_from_coordinates
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    model = SectorModel.from_circuit(circuit)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    records = []
    count = 0
    for window, commit in geometries:
        plan, local_models, _ = _prepare_sector_windows(model, rounds, window=window, commit=commit, rounds=None)
        assert not plan.full_window and len(local_models) > 1
        for local in local_models:
            records.append(f"{local.detector_count} {local.observable_count} {local.native.logical_sector} {local.parent_count}")
            records.append(" ".join(map(str, local.partition.labels)))
            for parent in local.parents:
                records.append(" ".join(map(str, (parent.probability, len(parent.detectors), *parent.detectors,
                                                  len(parent.observables), *parent.observables))))
            count += 1
    completed = _run([str(cpp_programs / "ldpc_sector_hard_reweight_probe"), "window-models"],
                     input=f"{count}\n" + "\n".join(records) + "\n", timeout=_RUN_TIMEOUT_SECONDS)
    assert completed.returncode == 0, _report(completed)
    assert f"window install models={count}" in completed.stdout
