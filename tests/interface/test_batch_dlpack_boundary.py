"""``batch_decode`` on an object with ``__dlpack__`` that is no NumPy array: its memory is held until the call has decoded, and
a tensor of another device is refused, because its pointer would be read as host memory."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from ldpc.sector import SectorModel
from _circuits import surface_circuit
from _helpers import decoder_named, SectorDecoder


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8),
                ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice),
                ("ndim", ctypes.c_int32), ("dtype", _DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor),
                             ("manager_ctx", ctypes.c_void_p),
                             ("deleter", _DELETER)]

_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.restype = ctypes.py_object
_capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

KDLCPU = 1
KDLCUDA = 2

UINT8 = _DLDataType(1, 8, 1)


class Producer:
    """A producer that counts its exports and releases, and fills its storage with ``poison`` at the first; ``None`` leaves it."""

    def __init__(self, rows, device_type=KDLCPU, poison=None):
        rows = np.ascontiguousarray(rows, dtype=np.uint8)
        self.shots, self.width = rows.shape
        self.storage = (ctypes.c_uint8 * rows.size)(
            *rows.reshape(-1).tolist())
        self.poison = poison
        self.exports = self.released = 0
        self._shape = (ctypes.c_int64 * 2)(self.shots, self.width)
        self._strides = (ctypes.c_int64 * 2)(self.width, 1)
        self._mt = _DLManagedTensor()
        self._mt.dl_tensor.data = ctypes.cast(self.storage, ctypes.c_void_p)
        self._mt.dl_tensor.device = _DLDevice(device_type, 0)
        self._mt.dl_tensor.ndim = 2
        self._mt.dl_tensor.dtype = UINT8
        self._mt.dl_tensor.shape = self._shape
        self._mt.dl_tensor.strides = self._strides
        self._mt.dl_tensor.byte_offset = 0
        self._mt.manager_ctx = None
        # The callback object has to outlive the tensor that points at it.
        self._deleter = _DELETER(self._on_release)
        self._mt.deleter = self._deleter

    def _on_release(self, _mt):
        self.released += 1
        if self.poison is not None:
            for index in range(len(self.storage)):
                self.storage[index] = self.poison

    def storage_bytes(self):
        return np.frombuffer(bytes(self.storage), dtype=np.uint8).reshape(
            self.shots, self.width)

    def __dlpack_device__(self):
        return (int(self._mt.dl_tensor.device.device_type), 0)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None,
                   copy=None):
        self.exports += 1
        return _capsule_new(ctypes.addressof(self._mt), b"dltensor", None)


MATRIX = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], np.uint8)
_ENSEMBLE = dict(max_iterations=3, ensemble_size=3, seed=4)
ROUTES = {f"{name}@{precision}": keywords for name, keywords in (
    ("BpDecoder", dict(max_iterations=3)), ("LsdDecoder", {}), ("EnsembleBpDecoder", _ENSEMBLE),
    ("EnsembleBpLsdDecoder", _ENSEMBLE), ("EnsembleBpOsdDecoder", _ENSEMBLE), ("SectorDecoder", {}))
    for precision in ("f32", "f64")}


def _route(route: str, bit_packed: bool):
    """The batch call of a route, and thirty rows for it."""
    name, precision = route.split("@")
    if name == "SectorDecoder":
        circuit = surface_circuit()
        decoder, checks = SectorDecoder(SectorModel.from_circuit(circuit), precision=precision), circuit.num_detectors
    else:
        decoder = decoder_named(route)(MATRIX, channel_probs=0.1, logical_observables=np.eye(5, dtype=np.uint8), **ROUTES[route])
        checks = len(MATRIX)

    def decode(rows):
        return decoder.batch_decode(rows, num_threads=1, bit_packed=bit_packed)

    return decode, np.random.default_rng(5).integers(0, 2, (30, checks), dtype=np.uint8)


@pytest.mark.parametrize("bit_packed", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_a_call_holds_the_memory_of_its_rows_until_it_has_decoded_them(route: str, bit_packed: bool) -> None:
    """The producer overwrites the memory once it is released, so an early release changes the answer."""
    decode, rows = _route(route, bit_packed)
    given = np.packbits(rows, axis=1, bitorder="little") if bit_packed else rows
    expected = decode(given)
    assert not np.array_equal(expected, decode(np.ones_like(given)))
    producer = Producer(given, poison=1)
    np.testing.assert_array_equal(decode(producer), expected)
    assert producer.exports == producer.released == 1 and (producer.storage_bytes() == 1).all()
    np.testing.assert_array_equal(decode(Producer(given, poison=1)), expected)  # nobody else holds this one


@pytest.mark.parametrize("bit_packed", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_a_tensor_of_another_device_is_refused(route: str, bit_packed: bool) -> None:
    decode, rows = _route(route, bit_packed)
    given = np.packbits(rows, axis=1, bitorder="little") if bit_packed else rows
    with pytest.raises(ValueError, match="CPU memory|uint8 array or nested sequence"):
        decode(Producer(given, device_type=KDLCUDA))
