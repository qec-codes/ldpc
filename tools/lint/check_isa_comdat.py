#!/usr/bin/env python3
"""Reject non-baseline weak or colliding code symbols in ISA-flagged objects.

A per-ISA translation unit can define local or uniquely suffixed functions,
but any weak code symbol it emits is a COMDAT candidate whose mangled name
does not record the instruction set. If another object defines the same name,
the linker picks one copy arbitrarily. If it picks the ISA-flagged copy, those
instructions run wherever that symbol is called, including on the baseline
fallback route used on hosts without that instruction set. This check inspects
the unlinked object files before the linker merges COMDAT groups.

A weak or shared symbol fails the gate only if its body was compiled with
instructions that the baseline target lacks. `_isa_shaped_bodies` detects those
bodies. Weak or shared symbols that contain only baseline instructions are
reported as residue so they stay visible. If one later gains an extension
instruction, it fails the gate.

`_isa_shaped_bodies` marks a symbol when objdump shows either of two patterns.

  * A VEX- or EVEX-encoded instruction, with first opcode byte 0xC4, 0xC5 or
    0x62, or a `v`-prefixed mnemonic. The byte check tests the encoding and
    the `v` prefix tests the readable disassembly. Searching only for `zmm` or
    mask registers would miss AVX-512VL instructions on xmm or ymm registers,
    whereas the prefix byte and leading `v` still match them.
  * A scalar mnemonic outside baseline x86-64 enabled by this build's flags
    (`-mavx2` enables POPCNT, `-mbmi2` enables the BMI instructions, and
    `-mfma` enables FMA).

Legacy-encoded SSE3 and SSE4 instructions are not decoded. With -mavx2 or any
-mavx512* flag, the compiler emits their VEX forms instead.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

_WIDE_OPERAND = re.compile(r"%(?:y|z)mm[0-9]+|%k[0-7]\b")
_VEX_EVEX_PREFIX = frozenset({"62", "c4", "c5"})
# -mavx2 implies POPCNT and LZCNT, and -mbmi/-mbmi2 enable the shift and
# bitfield instructions. The `v` mnemonics above cover -mfma.
_EXTENSION_MNEMONICS = frozenset({
    "popcnt", "lzcnt", "tzcnt", "andn", "bextr", "blsi", "blsr", "blsmsk",
    "bzhi", "pdep", "pext", "mulx", "rorx", "sarx", "shlx", "shrx",
})
_SYMBOL_HEADER = re.compile(r"^[0-9a-f]+ <(?P<name>.+)>:$")


def _code_symbols(path: Path) -> dict[str, set[str]]:
    proc = subprocess.run(
        ["nm", "-C", "--defined-only", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    result: dict[str, set[str]] = {}
    for line in proc.stdout.splitlines():
        fields = line.split(None, 2)
        if len(fields) != 3:
            continue
        _, kind, name = fields
        if kind in {"T", "W"}:
            result.setdefault(name, set()).add(kind)
    return result


def _isa_shaped_bodies(path: Path) -> set[str]:
    """Return the demangled names in `path` whose bodies use non-baseline x86-64 instructions."""
    proc = subprocess.run(
        ["objdump", "-d", "-C", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    shaped: set[str] = set()
    current = ""
    for line in proc.stdout.splitlines():
        header = _SYMBOL_HEADER.match(line)
        if header:
            current = header.group("name")
            continue
        if not current:
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        first_byte = fields[1].split()[0].lower() if fields[1].split() else ""
        text = fields[2].strip()
        mnemonic = text.split()[0] if text else ""
        if (first_byte in _VEX_EVEX_PREFIX
                or mnemonic.startswith("v")
                or mnemonic in _EXTENSION_MNEMONICS
                or _WIDE_OPERAND.search(text)):
            shaped.add(current)
    return shaped


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--avx2", action="append", type=Path, required=True)
    parser.add_argument("--avx512", action="append", type=Path, required=True)
    parser.add_argument("--baseline", action="append", type=Path, default=[])
    args = parser.parse_args()

    paths = [*args.avx2, *args.avx512, *args.baseline]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("object file(s) missing: " + ", ".join(missing))

    avx2 = {path: _code_symbols(path) for path in args.avx2}
    avx512 = {path: _code_symbols(path) for path in args.avx512}
    baseline = {path: _code_symbols(path) for path in args.baseline}
    flagged = {**avx2, **avx512}
    shaped = {path: _isa_shaped_bodies(path) for path in flagged}

    weak_failures: list[tuple[Path, str]] = []
    weak_residue: list[tuple[Path, str]] = []
    for path, symbols in flagged.items():
        for symbol, kinds in symbols.items():
            if "W" not in kinds:
                continue
            target = (weak_failures if symbol in shaped[path]
                      else weak_residue)
            target.append((path, symbol))

    collision_failures: list[tuple[Path, Path, str]] = []
    collision_residue: list[tuple[Path, Path, str]] = []

    def _record(flagged_path: Path, other_path: Path, symbol: str) -> None:
        target = (collision_failures if symbol in shaped[flagged_path]
                  else collision_residue)
        target.append((flagged_path, other_path, symbol))

    for narrow_path, narrow_symbols in avx2.items():
        for wide_path, wide_symbols in avx512.items():
            for symbol in sorted(narrow_symbols.keys() & wide_symbols.keys()):
                _record(narrow_path, wide_path, symbol)
                _record(wide_path, narrow_path, symbol)
    for flagged_path, flagged_symbols in flagged.items():
        for baseline_path, baseline_symbols in baseline.items():
            for symbol in sorted(flagged_symbols.keys() & baseline_symbols.keys()):
                _record(flagged_path, baseline_path, symbol)

    if weak_residue or collision_residue:
        print(
            "ISA COMDAT gate: baseline-compatible residue "
            f"({len(weak_residue)} weak symbol(s), "
            f"{len(collision_residue)} shared name(s)), kept visible; no "
            "body leaves baseline x86-64"
        )
        for symbol in sorted({symbol for _, symbol in weak_residue}):
            print(f"  residue: {symbol}")

    if weak_failures or collision_failures:
        print("ISA COMDAT gate: FAIL")
        for path, symbol in sorted(weak_failures):
            print(f"  {path.name}: ISA-shaped weak code symbol: {symbol}")
        for flagged_path, other_path, symbol in collision_failures:
            print(
                f"  {flagged_path.name} <-> {other_path.name}: "
                f"ISA-shaped shared code symbol: {symbol}"
            )
        return 1

    print(
        "ISA COMDAT gate: PASS "
        f"avx2_objects={len(avx2)} avx512_objects={len(avx512)} "
        f"baseline_objects={len(baseline)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
