"""The scripts and notebooks under ``examples/`` run as a user runs them.

Each script runs in a process of its own, from an empty folder, the one of the windows on fewer shots. Each notebook's code
cells run in order in one namespace, as Jupyter's "run all" runs them, in the notebook's own folder, and the error rates are
collected with fewer shots. The GPU notebook runs where this build and host run a CUDA decoder; elsewhere its first code cell
stops with the message that points to the other notebook. The stored outputs name no path of the machine that ran them.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _helpers import cuda_unavailable
from _subprocess import package_environment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
START, GPU = NOTEBOOKS = ("getting_started.ipynb", "getting_started_gpu.ipynb")
#: The optional package that a script needs, what its output holds, and the number that its failures stay below.
SCRIPTS = {
    "decode_circuit.py": ("stim", r"100000 shots are explained by their errors\n(\d+) shots fail by their errors", 100),
    "decode_matrix.py": ("scipy", r"BpOsdDecoder +solved 100\.0%, failed +(\d+\.\d+)%", 1),  # per cent
    "sliding_window.py": ("stim", r"same predictions as in one call: True", None),
}


def _code(name: str) -> list[str]:
    cells = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


def _run(monkeypatch: pytest.MonkeyPatch, name: str, cells: list[str]) -> dict[str, Any]:
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(clear_output=lambda wait: None))  # Jupyter brings it
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for index, cell in enumerate(cells):
        exec(compile(cell, f"{name} code cell {index}", "exec"), namespace)
    return namespace


def _short(name: str) -> list[str]:
    """The code cells, with a collection of at most 300 shots a task."""
    text, count = re.subn(r"max_shots=[\d_]+", "max_shots=300", "\0".join(_code(name)))
    assert count == 1
    return text.split("\0")


@pytest.mark.parametrize("name", SCRIPTS)
def test_a_script_runs_as_a_user_runs_it(name: str, tmp_path: Path) -> None:
    module, output, most = SCRIPTS[name]
    pytest.importorskip(module)
    source = (EXAMPLES / name).read_text(encoding="utf-8")
    (tmp_path / name).write_text(source if most else source.replace("sample(100_000,", "sample(4_000,"), encoding="utf-8")
    result = subprocess.run([sys.executable, name], cwd=tmp_path, env=package_environment(),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    found = re.search(output, result.stdout)
    assert found, result.stdout
    assert all(0 < float(failures) < most for failures in found.groups()), result.stdout


def test_every_example_stands_alone_on_public_names() -> None:
    assert {path.name for path in EXAMPLES.iterdir() if path.is_file()} >= {*SCRIPTS, *NOTEBOOKS}
    assert {path.name for path in EXAMPLES.glob("*.py")} == set(SCRIPTS)
    allowed = {"IPython", "ldpc", "matplotlib", "numpy", "sinter", "stim", *sys.stdlib_module_names}
    for source in [(EXAMPLES / name).read_text(encoding="utf-8") for name in SCRIPTS] + ["\n".join(_code(name)) for name in NOTEBOOKS]:
        tree = list(ast.walk(ast.parse(source)))
        modules = [alias.name for node in tree if isinstance(node, ast.Import) for alias in node.names]
        modules += [node.module or "" for node in tree if isinstance(node, ast.ImportFrom)]
        assert {module.partition(".")[0] for module in modules} <= allowed
        names = [part for module in modules for part in module.split(".")]
        names += [alias.name for node in tree if isinstance(node, ast.ImportFrom) for alias in node.names]
        names += [node.attr for node in tree if isinstance(node, ast.Attribute)]
        assert not [name for name in names if name.startswith("_") and name != "__name__"]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_a_notebook_stores_its_outputs_without_machine_paths(name: str) -> None:
    cells = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))["cells"]
    assert all(not re.match(r"\s*[%!]", line) for source in _code(name) for line in source.splitlines())
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    assert code and all(cell["outputs"] for cell in code if re.search(r"print\(|plt\.show\(", "".join(cell["source"])))
    assert any("image/png" in output.get("data", {}) for cell in code for output in cell["outputs"])
    stored = json.dumps([cell.get("outputs", []) for cell in cells])
    for text in ("/home/", "/tmp/", "/Users/", "site-packages", "ipykernel_"):
        assert text not in stored, text


def test_the_getting_started_notebook_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("stim", "sinter", "matplotlib"):
        pytest.importorskip(module)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(EXAMPLES)
    namespace = _run(monkeypatch, START, _short(START))
    assert 0 < namespace["wrong"] < len(namespace["detectors"]) / 100
    assert {stat.json_metadata["d"] for stat in namespace["stats"]} == {3, 5, 7}
    assert len(namespace["stats"]) == len(namespace["tasks"])
    assert all(stat.shots == 300 or stat.errors >= 100 for stat in namespace["stats"])  # the collection ends at 100 errors


def test_the_gpu_notebook_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("stim", "sinter", "matplotlib"):
        pytest.importorskip(module)
    reason = cuda_unavailable()
    if reason is not None:
        pytest.skip(f"CUDA: {reason}")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(EXAMPLES)
    namespace = _run(monkeypatch, GPU, _short(GPU))
    assert 0 < namespace["wrong"] < len(namespace["detectors"]) / 100
    assert len(namespace["stats"]) == len(namespace["tasks"])


def test_the_gpu_notebook_stops_with_a_message_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("stim", "sinter", "matplotlib"):
        pytest.importorskip(module)
    if cuda_unavailable() is None:
        pytest.skip("CUDA: this host runs the GPU notebook itself")
    monkeypatch.chdir(EXAMPLES)
    with pytest.raises(SystemExit, match=r"getting_started\.ipynb"):
        _run(monkeypatch, GPU, _code(GPU)[:1])
