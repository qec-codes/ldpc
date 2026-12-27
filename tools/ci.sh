#!/usr/bin/env bash
# Run the checks that a change must pass. .github/workflows/correctness.yml runs this script.
#
#   tools/ci.sh                run all steps
#   tools/ci.sh tests pages    run the named steps
#
# PYTHON is the interpreter with ldpc installed (.venv/bin/python by default). LDPC_CI_CACHE (~/.cache/ldpc-ci by
# default) caches the tests/cpp programs and instruction-set check objects across runs. Later steps still run after a
# failure. The script prints which steps passed and exits with 1 if any step failed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
PY="${PYTHON:-.venv/bin/python}"
CACHE="${LDPC_CI_CACHE:-$HOME/.cache/ldpc-ci}"
export LDPC_CPP_SUITE_BUILD_DIR="$CACHE/cpp" OPENBLAS_NUM_THREADS=1
unset OMP_NUM_THREADS LDPC_SIMD_BACKEND
wanted=" $* " summary=() failed=0

step() {  # step NAME COMMAND...
    local name="$1" start=$SECONDS result=passed
    shift
    [[ "$wanted" == "  " || "$wanted" == *" $name "* ]] || return 0
    printf '\n== %s: %s\n' "$name" "$*"
    "$@" || { result=FAILED; failed=1; }
    summary+=("$(printf '%-18s %s  %d s' "$name" "$result" $((SECONDS - start)))")
}

installed() {  # check that the installed package matches this checkout's Python files
    "$PY" - <<'PY'
import pathlib, sys
import ldpc
tree, package = pathlib.Path("python/ldpc"), pathlib.Path(ldpc.__file__).parent
stale = [str(p) for p in sorted(tree.rglob("*.py")) if (q := package / p.relative_to(tree)) and not (q.is_file() and q.read_bytes() == p.read_bytes())]
sys.exit(f"install this checkout first (pip install -e .); not as installed: {stale}" if stale else 0)
PY
}

pytest=("$PY" -m pytest -q -rs -p no:cacheprovider)  # -rs prints why a test was skipped
step installed        installed
step tests            "${pytest[@]}" -m "not slow" tests
step tests_scalar     env LDPC_SIMD_BACKEND=scalar "${pytest[@]}" -m "not slow" tests
step tests_one_thread env OMP_NUM_THREADS=1 "${pytest[@]}" -m "not slow" tests
step slow             "${pytest[@]}" -m "slow" tests
step slow_scalar      env LDPC_SIMD_BACKEND=scalar "${pytest[@]}" -m "slow" tests
step slow_one_thread  env OMP_NUM_THREADS=1 "${pytest[@]}" -m "slow" tests
step pages            "$PY" tools/lint/check_doc_citations.py
step objects          env LDPC_ISA_COMDAT_DIR="$CACHE/isa" tools/lint/run_isa_comdat_gate.sh
step objects_o3       env LDPC_ISA_COMDAT_DIR="$CACHE/isa-o3" LDPC_ISA_COMDAT_OPT="-O3 -funroll-loops" tools/lint/run_isa_comdat_gate.sh

printf '\n'
printf '%s\n' "${summary[@]:-no step of that name}"
[[ ${#summary[@]} -gt 0 ]] || failed=1
exit $failed
