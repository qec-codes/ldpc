"""Check that the manual covers the installed package and its source tree."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "docs" / "sphinx"
API = MANUAL / "api"
PACKAGE = ROOT / "python" / "ldpc"
DIRECTIVE = re.compile(r"^\.\. auto(?:class|function|exception|data|attribute|method|property):: ([\w.]+)", re.M)


def public_modules() -> set[str]:
    modules = set()
    for path in [*PACKAGE.glob("*.py"), *PACKAGE.glob("*/__init__.py")]:
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not any(part.startswith("_") for part in parts):
            modules.add(".".join(("ldpc", *parts)))
    return modules


def available(module: str) -> bool:
    return module != "ldpc.sinter_decoder" or importlib.util.find_spec("sinter") is not None


def public_names(module: str) -> set[str]:
    source = ROOT / "python" / Path(*module.split("."))
    path = source / "__init__.py" if source.is_dir() else source.with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if module == "ldpc.dem":
        # The DEM compiler defines its public classes and functions without __all__.
        return {node.name for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_")}
    export, = (node for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets))
    return set(ast.literal_eval(export.value)) - {name.rpartition(".")[2] for name in public_modules()}


def documented_targets() -> set[str]:
    return {name for page in API.glob("*.rst") for name in DIRECTIVE.findall(page.read_text(encoding="utf-8"))}


def coverage() -> dict[str, set[str]]:
    targets = documented_targets()
    missing = {}
    for module in sorted(public_modules()):
        if available(module):
            missing[module] = {name for name in public_names(module) if f"{module}.{name}" not in targets}
    return missing


def test_public_modules_have_entries() -> None:
    modules = {target.rpartition(".")[0] for target in documented_targets()}
    assert not public_modules() - modules


def test_directives_name_real_objects() -> None:
    """A target is a member of a module, or a member of a class in one."""
    for target in sorted(documented_targets()):
        owner, _, name = target.rpartition(".")
        if owner.rpartition(".")[2].lstrip("_")[:1].isupper():
            module, _, cls = owner.rpartition(".")
            assert hasattr(getattr(importlib.import_module(module), cls), name), target
        elif available(owner):
            assert hasattr(importlib.import_module(owner), name), target


def test_every_public_name_is_documented() -> None:
    assert not {key: sorted(names) for key, names in coverage().items() if names}


def test_every_api_page_is_in_the_api_toctree() -> None:
    index = (API / "index.rst").read_text(encoding="utf-8")
    pages = {page.stem for page in API.glob("*.rst")} - {"index"}
    assert pages == set(re.findall(r"^   (?:.* <)?(\w+)>?$", index, re.M))


def test_the_navigation_lists_every_page_once() -> None:
    text = (MANUAL / "conf.py").read_text(encoding="utf-8")
    pages, navigation = (ast.literal_eval(re.search(rf"^{name} = (\{{.*?^\}})", text, re.M | re.S).group(1))
                         for name in ("PAGES", "NAVIGATION"))
    listed = [entry.partition("<")[2].rstrip(">") or entry for group in navigation.values() for entry in group]
    assert sorted(listed) == sorted(["/api/index", "/references", *(f"/{name}" for name in pages if name != "index")])


def test_every_guide_has_one_page_in_the_manual() -> None:
    """The manual's configuration names each guide once. READMEs and the contributor guide may stay outside."""
    pages, = re.findall(r"^PAGES = (\{.*?^\})", (MANUAL / "conf.py").read_text(encoding="utf-8"), re.M | re.S)
    files = list(ast.literal_eval(pages).values())
    assert len(files) == len(set(files))
    assert [name for name in files if not (ROOT / name).is_file()] == []
    guides = {path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").rglob("*.md") if path.name != "README.md"}
    guides -= {"docs/contributing.md"}
    assert guides <= set(files)


@pytest.mark.slow
def test_the_documented_command_builds_the_manual(tmp_path: Path) -> None:
    """The documented command resolves every page, link and heading without a warning."""
    pytest.importorskip("furo")
    pytest.importorskip("myst_parser")
    options, = re.findall(r"^python -m sphinx (.+) build/manual$", (ROOT / "docs/contributing.md").read_text(encoding="utf-8"), re.M)
    done = subprocess.run([sys.executable, "-m", "sphinx", *options.split(), str(tmp_path)], cwd=ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for page in ("index", "guides/usage", "benchmarks/timings", "api/vibe", "api/results", "references"):
        assert (tmp_path / f"{page}.html").is_file(), page


if __name__ == "__main__":
    total = documented = 0
    for module, missing in coverage().items():
        count = len(public_names(module))
        total += count
        documented += count - len(missing)
        print(module, count - len(missing), "/", count, *sorted(missing))
    print("Total", documented, "/", total)
    raise SystemExit(documented != total)
