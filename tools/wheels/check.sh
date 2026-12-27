#!/bin/bash
# check.sh PYTHON WHEELS installs the ldpc wheel from WHEELS in a fresh PYTHON virtual environment, imports it and
# starts its ldpc program with only NumPy, and runs the README and manual examples and the short tests.
#
# pip compiles nothing (only Sinter, pure Python, installs from source), and PATH contains only the environment (plus
# system folders on Windows), so no compiler or library from the build machine is used. If Stim has no wheel, tests
# requiring it are skipped. Set PIP_FIND_LINKS to a folder with a Stim wheel. This script runs on macOS, Linux
# and Windows (Git Bash).
set -euo pipefail
python=$1
wheels=$(cd "$2" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)

cd "$work"
"$python" -m venv env
if [ -d env/Scripts ]; then
    PATH=/c/Windows/System32:/c/Windows
    bin=$work/env/Scripts
else
    PATH=$work/env/bin
    bin=$PATH
fi
unset PYTHONPATH LD_LIBRARY_PATH
export PATH PIP_ONLY_BINARY=:all: PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

"$bin/python" -m pip install --no-index --no-deps "$wheels"/ldpc-*.whl
"$bin/python" -m pip install "numpy>=1.22"
"$bin/python" -I -c "import ldpc; print(ldpc.__version__, ldpc.__file__, ldpc.simd_backend(), ldpc.memory_budget())"
"$bin/ldpc" predict --help

"$bin/python" -m pip install pytest scipy
# Sinter publishes no wheel and is pure Python.
"$bin/python" -m pip install --no-binary sinter "stim>=1.16" "sinter>=1.16" ||
    echo "Stim has no wheel for this Python: the tests that need it are skipped."

cd "$root"
if "$bin/python" -c "import stim" 2> /dev/null; then
    circuit=stim_circuits/superdense_uniform/superdense_uniform_d3_p1e-3.stim
    "$bin/stim" detect --in "$circuit" --shots 10 --out_format b8 | "$bin/ldpc" predict --circuit "$circuit" --in_format b8
fi

# Test public classes, single-shot and multi-threaded batch decoding, narrowed thread teams and short-lived threads.
"$bin/python" -m pytest -p no:cacheprovider -rs -m "not slow" \
    tests/docs/test_docs_examples.py \
    tests/interface/test_accept_set.py tests/repair/test_bp_repair.py \
    tests/interface/test_configuration_record.py tests/interface/test_cpu_topology_runtime.py tests/interface/test_decode_output_rule.py \
    tests/bp/test_direct_backend_registry.py tests/ensembles/test_ensemble_pool_rule.py \
    tests/interface/test_package.py tests/interface/test_matrix_input.py tests/interface/test_syndrome_input.py tests/bp/test_bp_hand_cases.py \
    tests/interface/test_memory_budget.py tests/problems/test_mod2.py tests/sector/test_sector_path_split.py \
    tests/interface/test_short_lived_threads.py tests/sinter_adapter/test_sinter_class_adapter.py tests/sinter_adapter/test_sinter_decoder.py tests/interface/test_vibe.py
