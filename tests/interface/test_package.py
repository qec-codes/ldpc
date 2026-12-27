"""What the installed package is: its public names and modules, its version, its licences, what an import loads, and the
sentences that a version 2 import ends in."""

import ast
import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import ldpc
from ldpc._runtime import version2 as _version2

from _subprocess import run_ldpc_python

ROOT = Path(__file__).resolve().parents[2]


def test_the_public_names_and_modules() -> None:
    assert len(ldpc.__all__) == len(set(ldpc.__all__)) == 16
    assert set(ldpc._MODULES) == {module.name for module in pkgutil.iter_modules(ldpc.__path__) if module.name[0] != "_"}
    assert {*ldpc._MODULES, *ldpc.__all__, "__version__"} <= set(dir(ldpc))
    source = ast.parse(Path(ldpc.__file__).read_text(encoding="utf-8"))   # what a type checker sees of them
    assert set(ldpc._MODULES) <= {name.asname for node in ast.walk(source) if isinstance(node, ast.ImportFrom) for name in node.names}
    for name in ldpc.__all__:
        assert getattr(ldpc, name) is not None
    for name, inside in (("recommended", ("tune", "batch_size")), ("sector", ("find_partition", "split_detectors"))):
        assert set(inside) <= set(importlib.import_module(f"ldpc.{name}").__all__) and not set(inside) & set(dir(ldpc))
    with pytest.raises(AttributeError, match="^module 'ldpc' has no attribute 'decoders'$"):
        ldpc.decoders


def test_an_import_loads_no_public_module_but_the_recommendations_and_each_on_first_use() -> None:
    pytest.importorskip("sinter")
    done = run_ldpc_python("""
import sys, ldpc
def loaded():
    return {name for name in ldpc._MODULES if f"ldpc.{name}" in sys.modules}
assert loaded() == {"recommended"} and "__version__" not in vars(ldpc), loaded()
for name in ldpc._MODULES:
    assert getattr(ldpc, name) is sys.modules[f"ldpc.{name}"], name
print(ldpc.__version__, ldpc.__file__, ldpc._core.__file__, sep="\\n")
""")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [ldpc.__version__, ldpc.__file__, ldpc._core.__file__]  # the child reads this package


def test_the_package_reads_without_sinter() -> None:
    result = run_ldpc_python("""
import inspect, sys
sys.modules["sinter"] = None
import ldpc
assert not hasattr(ldpc, "sinter_decoder")
assert "sector" in dict(inspect.getmembers(ldpc))  # what help(ldpc) reads
try:
    from ldpc import sinter_decoder
except ImportError as error:
    assert "pip install sinter" in str(error)
else:
    raise AssertionError("sinter_decoder needs sinter")
""")
    assert result.returncode == 0, result.stderr


def test_the_version_is_the_one_of_the_project_file() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ldpc.__version__ == re.search(r'^version = "([^"]+)"$', text[text.index("[project]\n"):], re.M)[1]


def _licence_files() -> set:
    """The notices and the files that they link to."""
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((LICENSE|licenses/[^)]*)\)", notices)
    assert {"LICENSE", "licenses/LLVM-openmp.txt"} <= set(linked)
    return {"THIRD_PARTY_NOTICES.md", *linked}


def test_the_project_file_names_the_notices_and_the_licences_that_they_link_to() -> None:
    names = re.search(r"^license-files = \[(.*)\]$", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    declared = {path.relative_to(ROOT).as_posix()
                for pattern in re.findall(r'"([^"]+)"', names.group(1)) for path in ROOT.glob(pattern)}
    assert declared == _licence_files()   # each file that a wheel carries has a row that needs it


def test_an_installed_wheel_holds_the_notices_and_their_licences() -> None:
    installed = list(Path(ldpc.__file__).resolve().parents[1].glob("ldpc-*.dist-info"))
    if not installed:
        pytest.skip("this package was not installed from a wheel")
    for name in _licence_files():
        held = installed[0] / "licenses" / name
        assert held.read_text(encoding="utf-8") == (ROOT / name).read_text(encoding="utf-8"), name


def test_the_support_matrix_names_the_schedules_repairs_and_precisions_of_each_class() -> None:
    serial = {"SerialVerticalBitwise", "SerialHorizontalCheckwise"}
    every, floats = {*serial, "Flooding", "SingleScanFlooding"}, {"f32", "f64"}
    assert {item.name for item in ldpc.BpSchedule} == every
    matrix = ldpc._decoder_support_matrix()
    read = {name: (set(row["supported_schedules"]), row["supported_postprocess_methods"], set(row["supported_precisions"]))
            for name, row in matrix.items()}
    expected = {"OsdDecoder": (set(), ["osd_0"], floats), "LsdDecoder": (set(), ["lsd_0"], floats)}
    for name, repair in (("BpDecoder", []), ("BpOsdDecoder", ["osd_0"]), ("BpLsdDecoder", ["lsd_0"])):
        expected[name] = every, repair, {*floats, "i16", "i8"}
        expected[f"Ensemble{name}"] = serial, repair, {*floats, "i16", "i8"}
        ensemble = matrix[f"Ensemble{name}"]
        assert (ensemble["supported_axes"], ensemble["supported_message_precisions"], ensemble["int16_axis_rule"]) == (
            ["horizontal", "vertical"], ["Float", "Int16", "Int8"], "single_axis_only")
    assert read == expected and {row["backend"] for row in matrix.values()} == {"cpu"}


@pytest.mark.parametrize("module", sorted(_version2.MODULES))
def test_a_version_2_module_is_refused_with_what_replaces_it(module) -> None:
    """Each form of the import ends in one sentence, and an advised import works."""
    for statement in (f"import ldpc.{module}", f"from ldpc import {module}", f"from ldpc.{module} import anything",
                      f"import ldpc.{module}.inner"):
        with pytest.raises(ImportError) as refused:
            exec(statement, {})
        assert type(refused.value) is ModuleNotFoundError  # caught as a missing module is, by either class
        assert str(refused.value) == (f"ldpc.{module} is a module of ldpc version 2: {_version2.MODULES[module]}. "
                                      f"See {_version2.GUIDE}")
    assert not hasattr(ldpc, module) and module not in dir(ldpc)
    for advised in re.findall(r"'(from ldpc[^']*)'", _version2.MODULES[module]):
        if "sinter" in advised:
            pytest.importorskip("sinter")
        exec(advised, {})
    for name in re.findall(r"\bldpc\.(codes|mod2|dem)\b", _version2.MODULES[module]):
        importlib.import_module(f"ldpc.{name}")


def test_other_failed_imports_keep_pythons_message() -> None:
    for name in ("ldpc.no_such_module", "bposd_decoder", "ldpc.codes.bposd_decoder"):
        with pytest.raises(ModuleNotFoundError, match="No module named"):
            exec(f"import {name}", {})
