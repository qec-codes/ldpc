"""Execute the examples of the guides and the API pages from their published sources.

The Python blocks of a page run in page order in one namespace, as a reader pastes them into one session. A block that
needs a CUDA device runs only where this build and host have one. ``recommended.tune`` searches for one second here.
"""

import doctest
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from typing import Any

import numpy as np
import pytest

from _helpers import available_cpus, cuda_unavailable
from _subprocess import package_environment

ROOT = Path(__file__).resolve().parents[2]
README, DOCS = ROOT / "README.md", ROOT / "docs"
GUIDES = sorted(path.name for path in DOCS.glob("*.md") if "```python\n" in path.read_text(encoding="utf-8"))
API_PAGES = sorted(path.stem for path in (DOCS / "sphinx" / "api").glob("*.rst") if path.stem != "index")


def _api_blocks(page: str) -> list[str]:
    text = (DOCS / "sphinx" / "api" / f"{page}.rst").read_text(encoding="utf-8")
    return re.findall(r"^\.\. code-block:: python\n\n((?:   .*\n|\n)+)", text, re.M)


def _blocks(page: Path) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), flags=re.M | re.S)


def _short(text: str) -> str:
    return re.sub(r"\bseconds=\d+", "seconds=1", text)


def _run(page: Path, blocks: list[str]) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for number, block in enumerate(blocks):
        exec(compile(_short(textwrap.dedent(block)), f"{page} python block {number}", "exec"), namespace)
    return namespace


def test_every_guide_opens_with_an_example() -> None:
    """The first block of a guide stands in its opening and imports what it uses, so that it runs when copied alone.
    The page that chooses a decoder opens with its table."""
    for page in GUIDES:
        if page != "choosing.md":
            lines = (DOCS / page).read_text(encoding="utf-8").splitlines()
            assert lines.index("```python") <= 12 and _blocks(DOCS / page)[0].startswith("import "), page
    assert {"usage.md", "choosing.md", "from_v2.md", "results.md", "bp.md", "repair.md", "sector_passing.md", "vibe.md", "windows.md", "sinter.md",
            "gpu.md", "quantization.md", "options.md"} <= set(GUIDES)


def test_the_samples_are_short_and_fit_the_page() -> None:
    """At most twelve lines of code, each of at most 90 characters, the width of the manual's text column."""
    samples = {**{name: _blocks(DOCS / name) for name in GUIDES}, "README.md": _blocks(README)}
    samples |= {page: [textwrap.dedent(block) for block in _api_blocks(page)] for page in API_PAGES}
    long = [(page, line) for page, blocks in samples.items() for block in blocks for line in block.splitlines()
            if len(line) > 90 or sum(map(bool, block.splitlines())) > 12]
    assert not long


@pytest.mark.parametrize("page", [page for page in GUIDES if page not in ("gpu.md", "sinter.md", "windows.md")])
def test_the_guide_examples_run(page: str) -> None:
    blocks = _blocks(DOCS / page)
    if "import stim" in "".join(blocks):
        pytest.importorskip("stim")
    import ldpc

    held = _run(DOCS / page, blocks)
    if page == "usage.md":
        circuit, dets = held["circuit"], held["dets"]
        assert held["predicted"].shape == (len(held["dets"]), circuit.num_observables)
        assert np.array_equal(held["one"], held["predicted"][0]) and held["failures"].mean() < 0.2
        assert held["errors"].tolist() == [1, 0, 0]
        dem = circuit.detector_error_model()
        assert np.array_equal(ldpc.Vibe(dem).batch_decode(dets), held["predicted"])
        assert held["logical"].decode([1, 0]).tolist() == [1]
        assert held["logical"].decode_correction([1, 0]).tolist() == [1, 0, 0]
    elif page == "results.md":
        assert held["details"].converged.mean() > 0.99 and (held["predicted"] != held["actual"]).any(axis=1).mean() < 0.2
    elif page == "from_v2.md":
        assert list(held["correction"]) == [1, 0, 0]
    elif page == "choosing.md":
        assert held["decoder"].batch_decode(held["circuit"].compile_detector_sampler(seed=1).sample(8)).shape == (8, 1)
    elif page == "bp.md":
        assert held["decoder"].converged and list(held["correction"]) == [1, 0, 0]
        assert list(held["first"]) == [0, 1, 0] and list(held["second"]) == [0, 0, 1]
    elif page in ("repair.md", "sector_passing.md"):
        assert held["predicted"].shape == (len(held["dets"]), held["circuit"].num_observables)
    elif page == "vibe.md":
        assert np.array_equal(held["corrections"] @ np.array(held["H"]).T % 2, [[1, 0], [0, 1]])


@pytest.mark.slow
def test_the_program_of_the_cpp_guide_runs(tmp_path: Path) -> None:
    """The page's project builds with this source tree. test_benchmarks.py covers ldpc-decode."""
    if shutil.which("cmake") is None:
        pytest.skip("no CMake")
    if sys.platform == "win32" or not any(name and shutil.which(name) for name in (os.environ.get("CXX"), "c++", "g++", "clang++")):
        pytest.skip("no C++ compiler that CMake finds by itself")
    cmake, matrix = re.findall(r"^```(?:cmake|cpp)\n(.*?)^```", (DOCS / "cpp.md").read_text(encoding="utf-8"), re.M | re.S)
    (tmp_path / "CMakeLists.txt").write_text(cmake.replace("add_subdirectory(ldpc)", f'add_subdirectory("{ROOT.as_posix()}" ldpc)'), encoding="utf-8")
    (tmp_path / "matrix.cpp").write_text(matrix, encoding="utf-8")

    def run(*command: str) -> str:
        done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    run("cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", "build", "--parallel", str(available_cpus()))
    assert run(str(tmp_path / "build/matrix")) == "1 0 0 flips 1\n1\n0\n0\n"


@pytest.mark.parametrize("name", ["Vibe", "BpDecoder", "BpOsdDecoder", "BpLsdDecoder", "OsdDecoder", "LsdDecoder",
                                  "BatchDetails", "recommended", "recommended.batch_size", "recommended.tune",
                                  "sector.SectorModel",
                                  "sector.SectorModel.sector_problem", "sinter_decoder.SinterDecoder", "sinter_decoder.sinter_decoders"])
def test_the_help_examples_run(name: str) -> None:
    """``help()`` of the public names holds an example, which runs on a small circuit named as in the guides."""
    stim = pytest.importorskip("stim")
    if name.startswith("sinter"):
        pytest.importorskip("sinter")
    import importlib

    import ldpc

    for module in ("ldpc.recommended", "ldpc.sector", *(["ldpc.sinter_decoder"] if name.startswith("sinter") else [])):
        importlib.import_module(module)
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.01)
    held = {"ldpc": ldpc, "stim": stim, "circuit": circuit, "decoder": ldpc.Vibe(circuit),
            "model": ldpc.sector.SectorModel.from_circuit(circuit),
            "syndromes": circuit.compile_detector_sampler(seed=1).sample(1000)}
    if name == "Vibe" or name.endswith("Decoder") and "." not in name:
        held = {}   # these examples stand alone
    owner = ldpc
    for part in name.split("."):
        owner = getattr(owner, part)
    test = doctest.DocTestParser().get_doctest(_short(owner.__doc__), held, name, None, 0)
    assert test.examples
    outcome = doctest.DocTestRunner(verbose=False).run(test)
    assert not outcome.failed


def test_the_sinter_guide_example_collects() -> None:
    pytest.importorskip("stim")
    pytest.importorskip("sinter")
    page = DOCS / "sinter.md"
    assert _run(page, _blocks(page)[:-2])["stats"][0].shots >= 1000   # the last two are the script of the next test


def test_the_sinter_guide_samples_beside_the_gpu(tmp_path: Path) -> None:
    """Its two last blocks are one script, which its own processes import again; so it runs as a file."""
    pytest.importorskip("stim")
    script = "\n".join(_blocks(DOCS / "sinter.md")[-2:])
    assert script.startswith("from multiprocessing") and 'backend="cuda"' in script
    reason = cuda_unavailable()
    if reason is not None:
        pytest.skip(f"CUDA: {reason}")
    (tmp_path / "sample.py").write_text(script, encoding="utf-8")
    result = subprocess.run([sys.executable, "sample.py"], cwd=tmp_path, env=package_environment(),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and re.fullmatch(r"\d+ of 4,000,000 shots failed\n", result.stdout), result.stderr


def test_the_cuda_guide_example_runs() -> None:
    pytest.importorskip("stim")
    page = DOCS / "gpu.md"
    blocks = [block for block in _blocks(page) if 'backend="cuda"' in block]
    assert blocks and "ldpc.Vibe(circuit" in blocks[0]
    reason = cuda_unavailable()
    if reason is not None:
        pytest.skip(f"CUDA: {reason}")
    namespace = _run(page, blocks[:1])
    assert namespace["predicted"].shape == (100_000, namespace["circuit"].num_observables)


@pytest.mark.parametrize("page", API_PAGES)
def test_the_api_page_examples_run(page: str) -> None:
    blocks = _api_blocks(page)
    assert blocks
    text = "".join(blocks)
    for module, needed in (("scipy", page == "binary"), ("stim", "import stim" in text), ("sinter", "ldpc.sinter" in text)):
        if needed:
            pytest.importorskip(module)
    _run(DOCS / "sphinx" / "api" / f"{page}.rst", blocks)


def test_the_window_page_examples_run(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stim")
    page = DOCS / "windows.md"
    blocks = _blocks(page)
    assert len(blocks) == 3
    monkeypatch.chdir(ROOT)
    namespace = _run(page, blocks)
    streamed, predicted = namespace["streamed"], namespace["predicted"]
    assert (predicted != namespace["actual"]).any(axis=1).mean() < 0.01
    assert (streamed == predicted[:len(streamed)]).all() and namespace["satisfied"].mean() > 0.99
    assert namespace["osd_predicted"].shape == namespace["predicted"].shape


def test_the_readme_holds_the_quick_examples() -> None:
    joined = "\n".join(_blocks(README))
    for call in ("ldpc.Vibe(circuit)", "ldpc.Vibe(H, channel_probs=", ".batch_decode("):
        assert call in joined, call


def test_the_readme_examples_run() -> None:
    pytest.importorskip("stim")
    namespace = _run(README, _blocks(README))
    assert namespace["failures"].shape == (100_000,)
    assert np.array_equal((namespace["corrections"] @ namespace["H"].T) % 2, namespace["syndromes"])
