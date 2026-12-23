"""
BpDecoder.decode and BpOsdDecoder.decode copy their input and output through typed memoryviews;
the results must equal those of the element-wise conversion they replace.
"""

import numpy as np
import pytest

from ldpc import BpDecoder, BpOsdDecoder


H_SMALL = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])


@pytest.mark.parametrize("cls", [BpDecoder, BpOsdDecoder])
@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.int8, np.int64, np.uint16, np.float32, np.float64])
def test_decode_input_and_output_dtypes(cls, dtype):
    decoder = cls(H_SMALL, error_rate=0.1, max_iter=5)
    expected = decoder.decode(np.array([1, 0, 1], dtype=np.uint8))
    out = decoder.decode(np.array([1, 0, 1]).astype(dtype))
    assert out.dtype == np.dtype(dtype)
    assert np.array_equal(out, expected.astype(dtype))


@pytest.mark.parametrize("cls", [BpDecoder, BpOsdDecoder])
def test_decode_input_conversion_matches_elementwise(cls):
    decoder = cls(H_SMALL, error_rate=0.1, max_iter=5)
    # floats are truncated towards zero, as by int()
    assert np.array_equal(decoder.decode(np.array([1.7, 0.2, 1.0])), decoder.decode(np.array([1.0, 0.0, 1.0])))
    # strided and read-only inputs
    strided = np.array([1, 9, 0, 9, 1, 9], dtype=np.uint8)[::2]
    readonly = np.frombuffer(bytes([1, 0, 1]), dtype=np.uint8)
    assert np.array_equal(decoder.decode(strided), decoder.decode(readonly))
    # values outside the range of uint8 raise as before
    with pytest.raises(OverflowError):
        decoder.decode(np.array([-1, 0, 1]))
    with pytest.raises(OverflowError):
        decoder.decode(np.array([256, 0, 1]))
    with pytest.raises(ValueError):
        decoder.decode(np.array([np.nan, 0, 1]))
