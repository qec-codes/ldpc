"""Direct CUDA integer BP (int8 and int16) ranks original double priors and
reads them back unnarrowed, and direct integer LSD/OSD repair restores their
quantisation remainder; ensembles retain f32 inputs."""
import numpy as np
import pytest
import ldpc
from _helpers import decoder_named

pytestmark = pytest.mark.skipif(
    'cuda' not in ldpc._decoder_support_matrix()['BpDecoder'],
    reason='optional CUDA build is disabled',
)
H = np.array([[1, 1], [1, 1]], np.uint8)
S = np.array([1, 1], np.uint8)
OPTIONS = dict(precision='i8', fractional_bits=1, max_iterations=1,
               schedule='SerialHorizontalCheckwise', layered=False)
CHANNELS = [
    ('channel_llrs', [.2, .2000000001]),
    ('channel_llrs', [.25, .2500000001]),
    ('channel_llrs', [1e40, 1.0000000001e40]),
    ('channel_llrs', [1e300, -1e300]),
    ('channel_probs', [.2, .2000000001]),
    ('channel_probs', [.4, .4000000001]),
    ('channel_probs', [.6, .6000000001]),
]
# int16 clips a master beyond float32 in double (its repair stage restores the
# prior in float32), so two masters that differ only above float32 tie there.
GRID = [(key, values, precision, bits) for key, values in CHANNELS
        for precision, bits in (('i8', 1), ('i16', 6))
        if not (precision == 'i16' and values[0] == 1e40)]


@pytest.mark.parametrize('key,values,precision,fractional_bits', GRID)
def test_direct_master_priors_and_updates(key, values, precision, fractional_bits):
    options = dict(OPTIONS, precision=precision, fractional_bits=fractional_bits)
    expected = ldpc.BpDecoder(H, backend='scalar', **options, **{key: values})
    correction = expected.decode(S)
    posterior = np.asarray(expected.log_prob_ratios)
    gpu = ldpc.BpDecoder(H, backend='cuda', collect_posteriors=True, **options, **{key: values})
    # The caller's doubles read back unnarrowed, after construction and after
    # every update; each update moves the answer.
    assert gpu.explain()[key] == values
    np.testing.assert_array_equal(gpu.decode(S), correction)
    np.testing.assert_array_equal(gpu.log_prob_ratios, posterior)
    rows = []
    for channel in ([.02, .4], [.4, .02], values):
        (gpu.update_channel_probs if key == 'channel_probs' else gpu.update_llrs)(channel)
        fresh = ldpc.BpDecoder(H, backend='scalar', **options, **{key: channel})
        rows.append(np.asarray(fresh.decode(S)).tolist())
        assert gpu.explain()[key] == channel
        np.testing.assert_array_equal(gpu.decode(S), rows[-1])
        np.testing.assert_array_equal(gpu.log_prob_ratios, fresh.log_prob_ratios)
    assert rows[0] != rows[1]
    batch, details = gpu.batch_decode(np.tile(S, (3, 1)), details=True)
    np.testing.assert_array_equal(batch, np.tile(correction, (3, 1)))
    assert np.all(details.iterations == 1)


@pytest.mark.parametrize('values,clamped', [([0., .2], [1e-12, .2]), ([1., .2], [.5 - 1e-12, .2])])
def test_direct_i8_probability_endpoints_take_the_float_clamp(values, clamped):
    for backend in ('scalar', 'cuda'):
        edge = ldpc.BpDecoder(H, backend=backend, **OPTIONS, channel_probs=values)
        inner = ldpc.BpDecoder(H, backend=backend, **OPTIONS, channel_probs=clamped)
        np.testing.assert_array_equal(edge.decode(S), inner.decode(S))
    gpu = ldpc.BpDecoder(H, backend='cuda', collect_posteriors=True, **OPTIONS, channel_probs=clamped)
    expected = gpu.decode(S).copy(), np.asarray(gpu.log_prob_ratios).copy()
    gpu.update_channel_probs([.1, .2])
    fresh = ldpc.BpDecoder(H, backend='scalar', **OPTIONS, channel_probs=[.1, .2])
    np.testing.assert_array_equal(gpu.decode(S), fresh.decode(S))
    np.testing.assert_array_equal(gpu.log_prob_ratios, fresh.log_prob_ratios)
    assert not np.array_equal(gpu.log_prob_ratios, expected[1])
    gpu.update_channel_probs(values)
    np.testing.assert_array_equal(gpu.decode(S), expected[0])
    np.testing.assert_array_equal(gpu.log_prob_ratios, expected[1])


@pytest.mark.parametrize('family', ['BpDecoder', 'BpLsdDecoder', 'BpOsdDecoder'])
@pytest.mark.parametrize('precision,fractional_bits', [('i8', 1), ('i16', 6)])
def test_direct_integer_probability_beyond_float32_takes_the_double_clamp(family, precision, fractional_bits,
                                                                          monkeypatch):
    # The constructor refuses 1e39; this is the rule of the native lane behind it.
    monkeypatch.setattr(ldpc._decoders.resolve, 'refuse_non_probability', lambda *_: None)
    # The caller's double probability is clamped by the prior rule in double and its float32 copy is the clamped
    # tail, never an unchecked narrowing: 1e39 decodes as 1 does, at construction and on update, and reads back as
    # given.
    options = dict(OPTIONS, precision=precision, fractional_bits=fractional_bits)
    big = decoder_named(family)(H, backend='cuda', **options, channel_probs=[1e39, .2])
    one = decoder_named(family)(H, backend='cuda', **options, channel_probs=[1., .2])
    expected = one.decode(S).copy()
    np.testing.assert_array_equal(big.decode(S), expected)
    assert big.explain()['channel_probs'] == [1e39, .2]
    one.update_channel_probs([.1, .2])
    assert not np.array_equal(one.decode(S), expected)
    one.update_channel_probs([1e39, .2])
    np.testing.assert_array_equal(one.decode(S), expected)
    assert one.explain()['channel_probs'] == [1e39, .2]


def test_direct_i8_non_finite_probability_rejects():
    values = [np.nan, .2]
    for backend in ('scalar', 'cuda'):
        with pytest.raises((RuntimeError, ValueError)):
            ldpc.BpDecoder(H, backend=backend, **OPTIONS, channel_probs=values)
    gpu = ldpc.BpDecoder(H, backend='cuda', **OPTIONS, channel_probs=[.1, .2])
    original = gpu.decode(S).copy()
    for setter in ('update_channel_probs',):
        with pytest.raises((RuntimeError, ValueError)):
            getattr(gpu, setter)(values)
        np.testing.assert_array_equal(gpu.decode(S), original)


# Columns 0 and 1 share one quantised code; column 1's master prior is the
# lower one. Repair through it is [0, 1, 1]; the shared code alone ties the two
# and repairs through column 0, [1, 0, 0].
REPAIR_H = np.array([[1, 0, 1], [0, 1, 1]], np.uint8)
REPAIR_S = np.array([1, 0], np.uint8)


def _probs(llrs):
    return [float(1 / (1 + np.exp(value))) for value in llrs]


def _repair(family, backend, precision, frac, llrs, **extra):
    return decoder_named(family)(
        REPAIR_H, backend=backend, precision=precision, fractional_bits=frac,
        max_iterations=1, schedule='SerialHorizontalCheckwise', layered=False,
        channel_probs=_probs(llrs), **extra)


@pytest.mark.parametrize('family', ['BpLsdDecoder', 'BpOsdDecoder'])
@pytest.mark.parametrize('precision,frac', [('i8', 1), ('i16', 6)])
def test_integer_repair_restores_the_prior_remainder(family, precision, frac):
    # Five shots in chunks of two take the gathered repair queue; one shot the
    # immediate hand-off.
    # The middle channel swaps the remainders of the tied codes, so its repair is the other one.
    first = (2.005, 2.0, 1.0)
    gpu = _repair(family, 'cuda', precision, frac, first, chunk_shots=2)
    for llrs, want in ((first, [0, 1, 1]), ((3.0, 3.005, 1.5), [1, 0, 0]), ((3.005, 3.0, 1.5), [0, 1, 1])):
        if llrs is not first:
            gpu.update_channel_probs(_probs(llrs))
        expected = _repair(family, 'scalar', precision, frac, llrs).decode(REPAIR_S)
        assert list(expected) == want
        np.testing.assert_array_equal(gpu.decode(REPAIR_S), expected)
        np.testing.assert_array_equal(gpu.batch_decode(np.tile(REPAIR_S, (5, 1))),
                                      np.tile(expected, (5, 1)))


@pytest.mark.parametrize('family', ['BpLsdDecoder', 'BpOsdDecoder'])
def test_integer_repair_near_ties_follow_the_float_tail(family):
    # Master priors 2**-30 apart: one float32 value, two doubles. The CPU's
    # float64 reliabilities separate them; CUDA's restored row is float32, so
    # its integer lanes tie them in column order exactly as its f32 owner does.
    llrs = (2.0 + 2.0 ** -30, 2.0, 1.0)
    cpu = _repair(family, 'scalar', 'i8', 1, llrs).decode(REPAIR_S)
    f32 = decoder_named(family)(
        REPAIR_H, backend='cuda', precision='f32', max_iterations=1,
        schedule='SerialHorizontalCheckwise', layered=False,
        channel_probs=_probs(llrs)).decode(REPAIR_S)
    assert list(cpu) == [0, 1, 1]
    assert list(f32) == [1, 0, 0]
    np.testing.assert_array_equal(_repair(family, 'cuda', 'i8', 1, llrs).decode(REPAIR_S), f32)
