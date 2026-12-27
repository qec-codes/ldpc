"""Check that WHEELS contains all wheels for a release and verify each wheel's files.

WHEELS must contain one wheel per Python and platform for this version. Each wheel must include the three compiled
modules and stubs, one OpenMP runtime, the source Python files, the licence files and the programs listed in
pyproject.toml. The script prints all differences and exits with 1 on failure.
"""

from __future__ import annotations

import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
PYTHONS = ("cp310", "cp311", "cp312", "cp313", "cp314", "cp315")
PLATFORMS = (
    "manylinux_2_27_x86_64.manylinux_2_28_x86_64",
    "manylinux_2_27_aarch64.manylinux_2_28_aarch64",
    "macosx_11_0_arm64",
    "macosx_11_0_x86_64",
    "win_amd64",
)


def differences(wheel: Path) -> list[str]:
    """Return files or entries in `wheel` that are missing or differ from the source tree."""
    found = []
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        modules = sorted(m[1] for n in names if (m := re.fullmatch(r"ldpc/(_\w+)\.\S+\.(?:so|pyd)", n)))
        if modules != ["_core", "_mod2", "_order"]:
            found.append(f"compiled modules {modules}")
        found += [stub for stub in ("ldpc/_core.pyi", "ldpc/_mod2.pyi", "ldpc/_order.pyi") if stub not in names]
        runtimes = [n for n in names if re.search(r"omp[^/]*\.(?:so[.\d]*|dylib|dll)$", n)]
        if len(runtimes) != 1:
            found.append(f"OpenMP runtimes {runtimes}")
        package = ROOT / "python"
        kinds = ("*.py", "*.pyi", "py.typed")
        files = {p.relative_to(package).as_posix(): p for kind in kinds for p in package.rglob(kind)}
        licences = [ROOT / "LICENSE", ROOT / "THIRD_PARTY_NOTICES.md", *(ROOT / "licenses").glob("*.txt")]
        info = f"{'-'.join(wheel.name.split('-')[:2])}.dist-info"
        files |= {f"{info}/licenses/{p.relative_to(ROOT).as_posix()}": p for p in licences}
        for name, path in files.items():
            if name not in names or archive.read(name) != path.read_bytes():
                found.append(name)
        programs = "".join(f"{name}={call}" for name, call in PROJECT["scripts"].items())
        points = f"{info}/entry_points.txt"
        if points not in names or "".join(archive.read(points).decode().split()) != f"[console_scripts]{programs}":
            found.append(points)
    return found


def main() -> int:
    folder = Path(sys.argv[1])
    expected = {f"ldpc-{PROJECT['version']}-{python}-{python}-{platform}.whl"
                for platform in PLATFORMS for python in PYTHONS}
    present = {p.name for p in folder.glob("*.whl")}
    wrong = [f"missing: {name}" for name in sorted(expected - present)]
    wrong += [f"not of this release: {name}" for name in sorted(present - expected)]
    for name in sorted(present):
        wrong += [f"{name}: {difference}" for difference in differences(folder / name)]
    print(*wrong, f"{len(present)} wheels, {len(wrong)} differences", sep="\n")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
