#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
artifact_dir="${LDPC_ISA_COMDAT_DIR:-$(mktemp -d)}"
mkdir -p "${artifact_dir}"

cxx="${CXX:-c++}"
build_dir="${artifact_dir}/build"
inventory="${artifact_dir}/isa-object-inventory.tsv"

# Build with the flags from src_cpp/ldpc/decoders/isa_neutral_std.hpp. At -O2
# and above, the compiler inlines most shared std:: and helper functions into
# their per-ISA callers, hiding whether a module relies on that inlining. At
# -O1 with the sanitisers, they are emitted as out-of-line COMDAT symbols that
# the gate can inspect. Any function kept out of line in the release build is
# caught in both configurations.
#
# Set LDPC_ISA_COMDAT_OPT to check a different optimisation level. The default
# is the one the header describes. tools/ci.sh runs both the default level and
# the release level because each catches cases the other can miss. NDEBUG is set so
# the objects compile the same code as a release build at a different
# optimisation level. Setting CMAKE_BUILD_TYPE=None stops the build from adding
# -O3 after these flags.
opt_flags="${LDPC_ISA_COMDAT_OPT:--O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined}"

cmake -S "${repo_root}" -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=None \
    -DCMAKE_CXX_FLAGS="-DNDEBUG ${opt_flags}" \
    -DCMAKE_CXX_COMPILER="${cxx}" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DLDPC_NATIVE_MARCH=OFF \
    -DLDPC_DISABLE_SIMD=OFF
cmake --build "${build_dir}" --parallel --target ldpc_cpu_kernels

# List objects from compile_commands.json, which records every LSD,
# maintained-BP, direct-BP and ensemble ISA object in the build.
python3 - "${build_dir}/compile_commands.json" "${repo_root}" > "${inventory}" <<'PY'
import json
import pathlib
import shlex
import sys

commands = pathlib.Path(sys.argv[1]).resolve()
repo = pathlib.Path(sys.argv[2]).resolve()
owned = repo / "src_cpp"
entries = json.loads(commands.read_text(encoding="utf-8"))
counts = {"avx2": 0, "avx512": 0, "baseline": 0}


def tokens(entry):
    if isinstance(entry.get("arguments"), list):
        return [str(item) for item in entry["arguments"]]
    return shlex.split(str(entry["command"]))


def resolved(entry, field):
    value = entry.get(field)
    if not isinstance(value, str) or not value:
        raise AssertionError(f"compile entry has no {field}: {entry}")
    path = pathlib.Path(value)
    if not path.is_absolute():
        path = pathlib.Path(entry["directory"]) / path
    return path.resolve()


records = []
for entry in entries:
    source = resolved(entry, "file")
    try:
        relative = source.relative_to(owned).as_posix()
    except ValueError:
        continue
    command = tokens(entry)
    has_avx2 = "-mavx2" in command
    has_avx512 = any(flag.startswith("-mavx512") for flag in command)
    unexpected = [
        flag for flag in command
        if flag.startswith("-mavx")
        and flag != "-mavx2"
        and not flag.startswith("-mavx512")
    ]
    if unexpected:
        raise AssertionError(f"unclassified ISA flags for {relative}: {unexpected}")
    if has_avx2 and has_avx512:
        raise AssertionError(f"mixed AVX2/AVX-512 flags for {relative}")
    kind = "avx512" if has_avx512 else "avx2" if has_avx2 else "baseline"
    object_path = resolved(entry, "output")
    if not object_path.is_file():
        raise AssertionError(f"compiled object is missing: {object_path}")
    counts[kind] += 1
    records.append((kind, str(object_path), relative))

if counts["avx2"] == 0 or counts["avx512"] == 0 or counts["baseline"] == 0:
    raise AssertionError(f"incomplete compile-database inventory: {counts}")
for record in sorted(records):
    print("\t".join(record))
PY

avx2_args=()
avx512_args=()
baseline_args=()
while IFS=$'\t' read -r kind object_path source; do
    test -n "${source}"
    case "${kind}" in
        avx2) avx2_args+=(--avx2 "${object_path}") ;;
        avx512) avx512_args+=(--avx512 "${object_path}") ;;
        baseline) baseline_args+=(--baseline "${object_path}") ;;
        *) echo "unknown ISA inventory class: ${kind}" >&2; exit 2 ;;
    esac
    printf '%-8s %s\n' "${kind}" "${source}"
done < "${inventory}"

test "${#avx2_args[@]}" -gt 0
test "${#avx512_args[@]}" -gt 0
test "${#baseline_args[@]}" -gt 0
python3 "${repo_root}/tools/lint/check_isa_comdat.py" \
    "${avx2_args[@]}" "${avx512_args[@]}" "${baseline_args[@]}"
