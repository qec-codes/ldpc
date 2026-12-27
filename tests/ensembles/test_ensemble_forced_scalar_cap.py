"""A named scalar cap constructs and refuses exactly as the process cap does."""

import json
import os
import platform
from pathlib import Path

import numpy as np
import pytest
import ldpc
from _helpers import batch_info, decoder_named, ensemble_native, is_capability_refusal, process_scalar_capped
from _subprocess import run_ldpc_python

_NAMES = ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")
_PRECISIONS = ("f32", "f64", "i16")
_SCHEDULES = ("SerialHorizontalCheckwise", "SerialVerticalBitwise", "mixed")
_MODES = ("Force", "Auto", "Off")
_PCM = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)


def _kwargs(precision, schedule, mode):
    axis = ensemble_native.SerialEnsembleAxis
    shape = (dict(axes=[axis.HorizontalChecks, axis.VerticalBits]) if schedule == "mixed"
             else dict(schedule=getattr(ldpc.BpSchedule, schedule)))
    return dict(channel_probs=[0.1] * 3, max_iterations=3, ensemble_size=2, precision=precision,
                _simd_mode=getattr(ensemble_native.SerialEnsembleSimdMode, mode), **shape)


def _outcome(name, precision, schedule, mode, **extra):
    try:
        decoder_named(name)(_PCM, **_kwargs(precision, schedule, mode), **extra)
    except (ValueError, RuntimeError) as error:
        # A refusal is an outcome; any other exception fails the test.
        return [type(error).__name__, str(error)]
    return ["OK", ""]


_PROCESS_CAP_OUTCOMES = """
import itertools, json, sys
sys.path.insert(0, sys.argv[1])
from test_ensemble_forced_scalar_cap import _MODES, _NAMES, _PRECISIONS, _SCHEDULES, _outcome
print(json.dumps({"/".join(cell): _outcome(*cell)
                  for cell in itertools.product(_NAMES, _PRECISIONS, _SCHEDULES, _MODES)}))
"""


@pytest.fixture(scope="module")
def process_cap_outcomes():
    """What ``LDPC_SIMD_BACKEND=scalar`` constructs or raises, per cell."""
    completed = run_ldpc_python(
        _PROCESS_CAP_OUTCOMES, args=[str(Path(__file__).parent)],
        env=dict(os.environ, LDPC_SIMD_BACKEND="scalar"))
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("precision", _PRECISIONS)
@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize("mode", _MODES)
def test_a_named_scalar_cap_constructs_and_refuses_as_the_process_cap(
        name, precision, schedule, mode, process_cap_outcomes):
    # backend='scalar' narrows availability as LDPC_SIMD_BACKEND=scalar does:
    # the same cells construct (the int16 store on its scalar oracle) and the
    # rest are refused in the same type and words.
    outcome = process_cap_outcomes[f"{name}/{precision}/{schedule}/{mode}"]
    assert _outcome(name, precision, schedule, mode, backend="scalar") == outcome
    if outcome[0] == "OK" or mode != "Force":
        return
    # A refused cap change on a prepared decoder changes nothing.
    rows = np.ones((33, 2), dtype=np.uint8)
    try:
        decoder = decoder_named(name)(_PCM, **_kwargs(precision, schedule, mode))
    except (ValueError, RuntimeError) as error:
        if is_capability_refusal(error):
            pytest.skip(str(error))
        # Refused whatever the cap (a mixed int16 set): nothing to change.
        assert [type(error).__name__, str(error)] == outcome
        return
    expected = batch_info(decoder, rows, num_threads=1)
    before = decoder._backend_request
    with pytest.raises(RuntimeError) as changed:
        decoder._set_backend_request("scalar")
    assert str(changed.value) == outcome[1]
    assert decoder._backend_request == before
    for actual, reference in zip(
        batch_info(decoder, rows, num_threads=1), expected, strict=True
    ):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64"),
                    reason="off x86 a named neon cap admits the NEON objects")
def test_a_named_neon_cap_on_x86_refuses_force_as_the_scalar_cap():
    # On x86 'neon' admits nothing but the scalar reference.
    cell = ("EnsembleBpDecoder", "f32", "SerialHorizontalCheckwise", "Force")
    assert _outcome(*cell, backend="neon") == _outcome(*cell, backend="scalar")
    int16 = ("EnsembleBpDecoder", "i16", "SerialHorizontalCheckwise", "Force")
    if process_scalar_capped():
        # The effective cap is the narrower of the two: every int16
        # configuration constructs on the scalar oracle.
        assert _outcome(*int16, backend="neon") == ["OK", ""]
        return
    # The int16 store refuses it and names the spelling that reaches its oracle,
    # also where the build or CPU has no int16 vector object (its refusal comes first).
    refused = _outcome(*int16, backend="neon")
    assert refused[0] == "RuntimeError" and "backend='scalar'" in refused[1]
