"""Every CUDA single-shot door reads a syndrome as the CPU's single-shot doors do.

A row of integers or booleans (a uint8, int or bool array, a strided one, a list or tuple of ints, of NumPy integer
or bool scalars) decodes as its uint8 row does. A row of floats or complex numbers (an array of any float or
complex dtype, a list or tuple of such scalars) is refused with the CPU's ValueError and never read as its integer
part, on every CUDA lane of the central classes (BP, OSD-0, LSD-0, BP+OSD-0, BP+LSD-0 and the matrix ensembles):
a float32 0.75 is no 0, a complex 1+0j is no 1, and a float64 row raises no RuntimeError(std::bad_cast). Every door's
``decode`` and ``decode_correction`` is held to it, and a standalone solver's ``decode(syndrome, llrs=...)``; the
sector route refuses in its own words (``syndrome must have ...``), so the refusal is matched on their common part, or
on the words for a list of anything but integers and floats.
The central classes' reader imports an array once, so a DLPack capsule, which its first import consumes, is read as
the array it holds.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder

pytestmark = pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
                                reason="CUDA build required")
stim = pytest.importorskip("stim")

#: A ring of eight checks with two per column.
_RING = (np.eye(8, dtype=np.uint8) + np.roll(np.eye(8, dtype=np.uint8), 1, axis=0)) % 2
_PRIORS = [0.1] * 8
_CIRCUIT = "surface_uniform_d3_x_p1e-3"
_REFUSAL = "must have an integer or boolean dtype$|^syndrome must be a one-dimensional array of zeros and ones$"


def _matrix(cls: Callable[..., Any], **keywords: Any) -> Callable[[], Any]:
    return lambda: cls(_RING, channel_probs=_PRIORS, backend="cuda", **keywords)


def _circuit(cls: Callable[..., Any], **keywords: Any) -> Callable[[], Any]:
    return lambda: cls(packaged_circuit(_CIRCUIT), backend="cuda", **keywords)


#: Each CUDA door: its constructor and the single-shot calls it offers.
DOORS: dict[str, tuple[Callable[[], Any], tuple[str, ...]]] = {
    "BpDecoder": (_matrix(ldpc.BpDecoder, max_iterations=4), ("decode", "decode_correction")),
    "BpDecoder i16": (_matrix(ldpc.BpDecoder, max_iterations=4, precision="i16"), ("decode", "decode_correction")),
    "BpOsdDecoder": (_matrix(ldpc.BpOsdDecoder, max_iterations=4), ("decode", "decode_correction")),
    "BpLsdDecoder": (_matrix(ldpc.BpLsdDecoder, max_iterations=4), ("decode", "decode_correction")),
    "OsdDecoder": (_matrix(ldpc.OsdDecoder), ("decode", "decode_correction", "decode llrs=")),
    "LsdDecoder": (_matrix(ldpc.LsdDecoder), ("decode", "decode_correction", "decode llrs=")),
    "EnsembleBpDecoder": (_matrix(EnsembleBpDecoder, max_iterations=4), ("decode", "decode_correction")),
    "EnsembleBpOsdDecoder": (_matrix(EnsembleBpOsdDecoder, max_iterations=4), ("decode", "decode_correction")),
    "EnsembleBpLsdDecoder": (_matrix(EnsembleBpLsdDecoder, max_iterations=4), ("decode", "decode_correction")),
    "Vibe(circuit)": (_circuit(ldpc.Vibe), ("decode",)),
}
_BUILT: dict[str, Any] = {}


def _door(name: str) -> Any:
    if name not in _BUILT:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the integer lane's quantisation report
            _BUILT[name] = DOORS[name][0]()
    return _BUILT[name]


def _width(name: str) -> int:
    return int(packaged_circuit(_CIRCUIT).num_detectors) if "(circuit)" in name else _RING.shape[0]


def _call(decoder: Any, call: str, syndrome: Any) -> np.ndarray:
    if call == "decode llrs=":
        return np.asarray(decoder.decode(syndrome, llrs=[2.0] * _RING.shape[1])).copy()
    return np.asarray(getattr(decoder, call)(syndrome)).copy()


def _bits(width: int) -> np.ndarray:
    row = np.zeros(width, np.uint8)
    row[:2] = 1
    return row


#: Each row a door must refuse, made from the uint8 row's bits (a 1 read as 0.75 where truncation would hide it).
REFUSED: dict[str, Callable[[np.ndarray], Any]] = {
    "float32 0.75": lambda b: b.astype(np.float32) * np.float32(0.75),
    "float32 ones": lambda b: b.astype(np.float32),
    "float64": lambda b: b.astype(np.float64),
    "float16": lambda b: b.astype(np.float16),
    "complex64": lambda b: b.astype(np.complex64),
    "complex128": lambda b: b.astype(np.complex128),
    "list of float": lambda b: [float(v) for v in b],
    "tuple of float": lambda b: tuple(float(v) for v in b),
    "list of np.float32": lambda b: [np.float32(v) * np.float32(0.75) for v in b],
    "list of complex": lambda b: [complex(v) for v in b],
}
#: Each row a door must decode as the uint8 row.
ACCEPTED: dict[str, Callable[[np.ndarray], Any]] = {
    "int64": lambda b: b.astype(np.int64),
    "int8": lambda b: b.astype(np.int8),
    "uint16": lambda b: b.astype(np.uint16),
    "bool": lambda b: b.astype(np.bool_),
    "strided uint8": lambda b: np.repeat(b, 2)[::2],
    "list": lambda b: b.tolist(),
    "tuple": lambda b: tuple(b.tolist()),
    "list of np.bool_": lambda b: [np.bool_(v) for v in b],
    "list of np.int64": lambda b: [np.int64(v) for v in b],
}
_CALLS = [(name, call) for name, (_, calls) in DOORS.items() for call in calls]
#: The central classes' CUDA doors: one single-shot reader, which imports an array once.
_CENTRAL = [(name, call) for name, call in _CALLS if name.startswith(("Bp", "Osd", "Lsd", "Ensemble"))]


@pytest.mark.parametrize("name,call", _CALLS, ids=[f"{n}-{c}" for n, c in _CALLS])
@pytest.mark.parametrize("form", list(REFUSED))
def test_a_float_or_complex_syndrome_is_refused_never_truncated(name: str, call: str, form: str) -> None:
    decoder = _door(name)
    with pytest.raises(ValueError, match=_REFUSAL):
        _call(decoder, call, REFUSED[form](_bits(_width(name))))


@pytest.mark.parametrize("name,call", _CALLS, ids=[f"{n}-{c}" for n, c in _CALLS])
def test_an_integer_or_bool_syndrome_decodes_as_its_uint8_row(name: str, call: str) -> None:
    decoder = _door(name)
    bits = _bits(_width(name))
    want = _call(decoder, call, bits)
    for form, make in ACCEPTED.items():
        np.testing.assert_array_equal(_call(decoder, call, make(bits)), want, err_msg=form)


@pytest.mark.parametrize("name,call", _CENTRAL, ids=[f"{n}-{c}" for n, c in _CENTRAL])
def test_a_dlpack_capsule_is_read_once(name: str, call: str) -> None:
    # A DLPack capsule is consumed by its first import: an int64 or strided capsule, which the reader narrows, decodes
    # as its uint8 row (the CPU's decode takes it), and a float32 capsule is refused in the CPU's words.
    decoder = _door(name)
    bits = _bits(_width(name))
    want = _call(decoder, call, bits)
    for form, make in {"int64": lambda: bits.astype(np.int64).__dlpack__(),
                       "strided uint8": lambda: np.repeat(bits, 2)[::2].__dlpack__(),
                       "uint8": lambda: bits.copy().__dlpack__()}.items():
        np.testing.assert_array_equal(_call(decoder, call, make()), want, err_msg=form)
    with pytest.raises(ValueError, match="^syndrome array must have an integer or boolean dtype$"):
        _call(decoder, call, bits.astype(np.float32).__dlpack__())
