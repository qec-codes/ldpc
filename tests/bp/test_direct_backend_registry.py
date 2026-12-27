"""Fresh-process checks for the direct BP SIMD backend registry."""

from __future__ import annotations

import functools
import json
import os
import subprocess

import numpy as np
import pytest
from _helpers import native_classes, route_object_runs

import ldpc
from _subprocess import run_ldpc_python, run_under_cap


_QUERY = "import ldpc; print(ldpc.simd_backend())"


def test_simd_backend_names_a_known_backend():
    assert ldpc.simd_backend() in {"avx512", "avx2", "neon", "scalar"}


@pytest.mark.parametrize(
    "class_name", ("_BpDecoderI16", "_BpLsdDecoderI16Simd", "_BpOsdDecoderI16Simd"),
)
@pytest.mark.parametrize("logical", (False, True))
def test_direct_batch_private_route_witness_is_call_exact(
    class_name: str, logical: bool,
) -> None:
    pcm = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    logicals = np.array([[1, 0, 1]], dtype=np.uint8)
    syndromes = np.array(
        [[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.uint8,
    )
    cls = getattr(native_classes(ldpc), class_name.lstrip("_"))
    decoder = cls(
        pcm=pcm,
        channel_probs=[0.1, 0.1, 0.1],
        max_iterations=3,
        logical_observables=logicals,
    )
    method = decoder.batch_decode if logical else decoder.batch_decode_correction

    method(syndromes, num_threads=2)

    assert decoder._last_batch_nontrivial_shots == 3
    assert decoder._last_batch_native_vector_bytes in {0, 16, 32, 64}
    assert decoder._last_batch_native_backend in {
        "scalar", "neon", "avx2", "avx512",
    }

    method(np.zeros_like(syndromes), num_threads=2)
    assert decoder._last_batch_nontrivial_shots == 0
    assert decoder._last_batch_native_vector_bytes == 0
    assert decoder._last_batch_native_backend == "no-work"

    method(syndromes, num_threads=2)
    assert decoder._last_batch_nontrivial_shots == 3


_SHRINKING_TEAM_PROBE = r"""
import ctypes, json, sys
import numpy as np
import ldpc
from _helpers import native_classes

runtime = None
if sys.platform == "darwin":
    # No /proc there: dyld lists the loaded images.
    dyld = ctypes.CDLL(None)
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    for index in range(dyld._dyld_image_count()):
        name = dyld._dyld_get_image_name(index).decode()
        if "libgomp" in name or "libomp" in name:
            runtime = ctypes.CDLL(name)
            break
elif sys.platform == "win32":
    from _helpers import openmp_runtime
    runtime = openmp_runtime() if hasattr(openmp_runtime(), "omp_set_dynamic") else None
else:
    with open("/proc/self/maps") as maps:
        for line in maps:
            name = line.split()[-1]
            if "libgomp" in name or "libomp" in name:
                runtime = ctypes.CDLL(name)
                break
if runtime is None:
    print(json.dumps(None))
    sys.exit(0)
rng = np.random.default_rng(12)
pcm = np.zeros((64, 96), dtype=np.uint8)
for bit in range(96):
    pcm[rng.choice(64, size=3, replace=False), bit] = 1
errors = (rng.random((4096, 96)) < 0.08).astype(np.uint8)
rows = np.ascontiguousarray(errors @ pcm.T % 2, dtype=np.uint8)
cls = getattr(native_classes(ldpc), sys.argv[1].lstrip("_"))
decoder = cls(pcm=pcm, channel_probs=[0.1] * 96, max_iterations=2)
readbacks = []
def call(batch, dynamic):
    # A dynamic team capped by a one-thread ICV is granted one worker
    # whatever the num_threads clause asks; a fixed team is granted four.
    runtime.omp_set_dynamic(int(dynamic))
    runtime.omp_set_num_threads(1 if dynamic else 4)
    decoder.batch_decode(batch, num_threads=4)
    readbacks.append([decoder._last_batch_nontrivial_shots,
                      decoder._last_batch_native_vector_bytes,
                      decoder._last_batch_native_backend])
call(rows, False)
call(np.zeros_like(rows), True)
call(rows, False)
call(rows[:1024], True)
print(json.dumps([int(rows.any(axis=1).sum()),
                  int(rows[:1024].any(axis=1).sum()), readbacks]))
"""


@pytest.mark.parametrize(
    "class_name", ("_BpDecoderI16", "_BpLsdDecoderI16Simd", "_BpOsdDecoderI16Simd"),
)
@pytest.mark.parametrize("thread_limit", (None, "1", "2"))
def test_direct_batch_witness_resets_every_requested_worker(
    class_name: str, thread_limit: str | None,
) -> None:
    """A team smaller than the previous call's publishes no stale witness."""
    environment = os.environ.copy()
    environment.pop("OMP_THREAD_LIMIT", None)
    if thread_limit is not None:
        environment["OMP_THREAD_LIMIT"] = thread_limit
    completed = run_ldpc_python(
        _SHRINKING_TEAM_PROBE, args=[class_name], env=environment, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    if report is None:
        pytest.skip("no OpenMP runtime is mapped into the process")
    nonzero, nonzero_prefix, readbacks = report
    assert [shots for shots, _, _ in readbacks] == [
        nonzero, 0, nonzero, nonzero_prefix,
    ]
    assert readbacks[1][1:] == [0, "no-work"]
    # A build or process with no int16 vector object publishes the scalar
    # witness, which a call after an empty one must still refresh.
    vector = route_object_runs(family="bp", precision="i16", route="cross_shot")
    for shots, vector_bytes, backend in (readbacks[0], readbacks[2], readbacks[3]):
        assert backend != "no-work"
        assert vector_bytes in ({16, 32, 64} if vector else {0})


_ENSEMBLE_CAP = """
import ldpc.utils
from _helpers import ensemble_native
resolved = ldpc._core.serial_ensemble_resolved_levers()
print(
    resolved["selected_backend"] == ensemble_native.SerialEnsembleBackend.Scalar,
    resolved["avx2_runtime"],
    resolved["avx512_runtime"],
)
"""

_CONSTRUCTION = """
import numpy as np
import ldpc
ldpc.{name}(problem=np.array([[1]], dtype=np.uint8), channel_probs=[0.1], {options})
"""


# Every request the cells below put to the resolver.
_RESOLVER_REQUESTS = ("scalar", "neon", "avx2", "avx512", "auto", "sve")


@functools.lru_cache(maxsize=None)
def _resolutions_under_cap(cap: str) -> tuple[subprocess.CompletedProcess[str], dict]:
    """One fresh process per cap answers every request in ``_RESOLVER_REQUESTS``.

    The process cap is read once per process, so each cap is tested in a fresh
    process.
    The resolver reads only the cap and the CPU, so one such process answers
    each request as a process of its own would.
    """
    code = f"""
import json
import ldpc
for request in {_RESOLVER_REQUESTS!r}:
    try:
        line = "ok " + ldpc._native_core._resolve_backend_request(request)
    except Exception as error:
        line = f"refused {{type(error).__name__}} {{error}}"
    print(json.dumps([request, line]))
"""
    completed = run_under_cap(cap, code)
    answers = dict(json.loads(row) for row in completed.stdout.splitlines() if row.startswith("["))
    return completed, answers


def _resolve_backend_under_cap(cap: str, request: str) -> subprocess.CompletedProcess[str]:
    """The answer to ``request`` from a fresh process started under ``cap``."""
    completed, answers = _resolutions_under_cap(cap)
    return subprocess.CompletedProcess(
        completed.args, completed.returncode,
        answers.get(request, completed.stdout), completed.stderr)


@pytest.mark.parametrize("cap", ["avx512", "avx2", "scalar", "off"])
@pytest.mark.parametrize("request_backend", ["scalar", "neon", "avx2"])
def test_a_narrower_forced_backend_is_always_constructible(
    cap: str, request_backend: str
) -> None:
    """A cap narrows, and a process can always run narrower than its CPU.

    A named backend narrows availability like the process cap and keeps the
    capability check, which ``scalar``, ``neon`` and ``avx2`` pass.
    """
    result = _resolve_backend_under_cap(cap, request_backend)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["ok", request_backend], result.stdout


@pytest.mark.parametrize("cap", ["avx2", "scalar", "off"])
def test_a_forced_avx512_above_the_process_cap_is_refused_by_name(
    cap: str,
) -> None:
    """The one value that is a claim about the hardware, and its two refusals."""
    result = _resolve_backend_under_cap(cap, "avx512")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("refused"), result.stdout
    assert "backend='avx512'" in result.stdout
    assert (
        "LDPC_SIMD_BACKEND" in result.stdout
        or "this CPU does not provide" in result.stdout
    ), result.stdout


def test_auto_answers_with_the_registrys_own_selection() -> None:
    """``'auto'`` is never refused and never invents a name of its own."""
    for cap in ("avx512", "avx2", "scalar", "off"):
        result = _resolve_backend_under_cap(cap, "auto")
        assert result.returncode == 0, result.stderr
        answer = result.stdout.split()
        assert answer[0] == "ok", result.stdout
        # 'neon' is the AArch64 answer: the 128-bit object is narrower than
        # either x86 width, so both x86 caps admit it and only 'scalar'/'off'
        # withhold it. It is an answer and no request (the next test).
        assert answer[1] in {"scalar", "neon", "avx2", "avx512"}, result.stdout
        if cap in {"scalar", "off"}:
            assert answer[1] == "scalar", result.stdout


def test_the_resolver_rejects_an_unknown_backend_name() -> None:
    result = _resolve_backend_under_cap("avx512", "sve")
    assert result.returncode == 0, result.stderr
    assert "backend must be one of" in result.stdout, result.stdout


def test_the_resolver_reports_a_malformed_process_cap_first() -> None:
    """Even ``'scalar'``, which no capability can refuse, waits behind it."""
    result = _resolve_backend_under_cap("unknown-backend", "scalar")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("refused"), result.stdout
    assert (
        "LDPC_SIMD_BACKEND must be one of: avx512, avx2, scalar, off"
        in result.stdout
    )


@pytest.mark.parametrize("value", ["scalar", "off"])
def test_direct_backend_scalar_caps_are_exact(value: str) -> None:
    result = run_under_cap(value, _QUERY)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "scalar"


@pytest.mark.parametrize("value", ["scalar", "off"])
def test_process_scalar_cap_disables_ensemble_simd(value: str) -> None:
    result = run_under_cap(value, _ENSEMBLE_CAP)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True False False"


@pytest.mark.parametrize("code", [
    pytest.param(_QUERY, id="simd_backend"),
    pytest.param(_CONSTRUCTION.format(name="_EnsembleBpDecoder", options="ensemble_size=1, correction_limit=1, "
                                      "max_iterations=1"), id="ensemble"),
    pytest.param(_CONSTRUCTION.format(name="BpDecoder", options="max_iterations=1, "
                                      "schedule=ldpc.BpSchedule.SerialHorizontalCheckwise"), id="BpDecoder"),
    pytest.param(_CONSTRUCTION.format(name="LsdDecoder", options="precision='f32'"), id="LsdDecoder"),
    pytest.param(_CONSTRUCTION.format(name="OsdDecoder", options="precision='f32'"), id="OsdDecoder"),
])
def test_an_unknown_process_backend_is_refused(code: str) -> None:
    result = run_under_cap("unknown-backend", code)
    assert result.returncode != 0
    assert "LDPC_SIMD_BACKEND must be one of: avx512, avx2, scalar, off" in result.stderr


# ----------------------------------------------------------------------------
# Packed native capacity is distinct from node staging and runtime adoption
# ----------------------------------------------------------------------------


def test_native_storage_capacities_are_precision_scaled():
    shapes = ldpc._native_core._simd_kernel_storage_shapes()
    assert len(shapes) == 4
    for shape in shapes:
        size = shape["register_bytes"]
        assert size in (16, 32, 64)
        assert shape["packed_message_lanes"] == {
            "f64": size // 8, "f32": size // 4, "i16": size // 2, "i8": size,
        }
    assert sorted(s["register_bytes"] for s in shapes) == [16, 32, 32, 64]
