"""The numeric boundary of BP and its pipelines: the message transform band,
the one channel prior contract, the sign of a sub-step prior code, and the
refusals that keep a non-finite value out of every route.

Each cell names the rule it pins; CUDA cells skip without a CUDA build.
"""
import ctypes

import numpy as np
import pytest

import ldpc
from _helpers import (
    decoder_named, ensemble_native, EnsembleBpDecoder, four_checks_a_bit, posteriors_of, shared_bit_matrix)

CUDA = 'cuda' in ldpc._decoder_support_matrix()['BpDecoder']
needs_cuda = pytest.mark.skipif(not CUDA, reason='optional CUDA build is disabled')
CPU_BACKENDS = ['scalar', 'auto']
BACKENDS = CPU_BACKENDS + (['cuda'] if CUDA else [])
CHAIN = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)


# ---------------------------------------------------------------------------
# The message transform band: normalisation in (0, 1] on every float route.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend,name', [
    *((backend, name) for backend in BACKENDS
      for name in ('BpDecoder', 'BpLsdDecoder', 'BpOsdDecoder', 'EnsembleBpDecoder')),
    *((backend, 'EnsembleBpLsdDecoder') for backend in CPU_BACKENDS)])
@pytest.mark.parametrize('precision,alpha', [('f32', 1.0000001), ('f32', 1e37), ('f64', 1e308)])
def test_min_sum_normalization_above_one_is_refused(backend, name, precision, alpha):
    options = dict(precision=precision, max_iterations=5, channel_probs=[0.1] * 4,
                   min_sum_normalization=alpha, backend=backend, **posteriors_of(backend))
    if name.startswith('Ensemble'):
        options.update(ensemble_size=2)
    with pytest.raises((ValueError, RuntimeError), match='min_sum_normalization must not exceed 1'):
        decoder_named(name)(CHAIN, **options)


@pytest.mark.parametrize('backend', BACKENDS)
def test_unit_normalization_stays_the_identity(backend):
    d = ldpc.BpDecoder(CHAIN, max_iterations=5, channel_probs=[0.1] * 4, min_sum_normalization=1.0,
                        backend=backend, **posteriors_of(backend))
    assert list(d.decode(np.array([1, 0, 0], np.uint8))) == [1, 0, 0, 0]


def test_min_sum_normalization_is_read_only():
    d = ldpc.BpDecoder(CHAIN, max_iterations=5, channel_probs=[0.1] * 4, backend='scalar')
    with pytest.raises(AttributeError):
        d.min_sum_normalization = 0.5
    assert d.min_sum_normalization == 1.0


# ---------------------------------------------------------------------------
# The product-sum transforms take the same band as the min-sum ones.
# ---------------------------------------------------------------------------

PRODUCT_SUM_REFUSALS = [
    ('product_sum_normalization', float('nan'), 'must be finite and positive'),
    ('product_sum_normalization', float('inf'), 'must be finite and positive'),
    ('product_sum_normalization', -1.0, 'must be finite and positive'),
    ('product_sum_normalization', 2.0, 'must not exceed 1'),
    ('product_sum_offset', float('nan'), 'must be finite and non-negative'),
    ('product_sum_offset', -5.0, 'must be finite and non-negative'),
    ('product_sum_clamp', float('nan'), 'must be finite and non-negative'),
    ('product_sum_clamp', -1.0, 'must be finite and non-negative'),
]


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('update,schedule', [('ProductSum', 'Flooding'),
                                             ('ProductSum', 'SerialHorizontalCheckwise'),
                                             ('ProductSumProbabilityRatios', 'Flooding')])
@pytest.mark.parametrize('key,value,sentence', PRODUCT_SUM_REFUSALS)
def test_product_sum_transforms_are_validated(backend, update, schedule, key, value, sentence):
    extra = dict(allow_approximate_math=True) if backend == 'cuda' and update == 'ProductSum' else {}
    with pytest.raises((ValueError, RuntimeError), match=f'{key} {sentence}'):
        ldpc.BpDecoder(CHAIN, precision='f32', schedule=schedule, max_iterations=5, channel_probs=[0.1] * 4,
                        check_update=getattr(ldpc.BpCheckUpdate, update), backend=backend,
                        **{'_' + key: value}, **extra, **posteriors_of(backend))


# ---------------------------------------------------------------------------
# The repair stages receive finite rows: bounded posteriors, the hand-off
# sanitise (tests/cpp/repair_handoff_sanitize.cpp) and the public refusals.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('name', ['BpOsdDecoder', 'BpLsdDecoder'])
def test_a_repair_receives_finite_posteriors_from_a_growing_run(backend, name):
    # Float min-sum growth on an ordinary graph is bounded, so the repair stage
    # receives a finite posterior and satisfies the syndrome. Its refusal of a
    # non-finite one is pinned directly (test_osd_soft_input_refusal_names_the_posterior).
    d = decoder_named(name)(four_checks_a_bit(), precision='f32', schedule='SerialVerticalBitwise', layered=False,
                            max_iterations=100, channel_probs=np.full(16, 0.01), backend=backend,
                            **posteriors_of(backend))
    syndrome = np.ones(8, np.uint8)
    correction = d.decode(syndrome)
    if hasattr(d, 'log_prob_ratios'):
        assert np.isfinite(np.asarray(d.log_prob_ratios, np.float64)).all()
    np.testing.assert_array_equal((np.asarray(correction) @ four_checks_a_bit().T) & 1, syndrome)


@pytest.mark.parametrize('precision', ['f32', 'f64'])
def test_osd_soft_input_refusal_names_the_posterior(precision):
    d = ldpc.OsdDecoder(CHAIN, precision=precision, channel_probs=[0.1] * 4)
    with pytest.raises(RuntimeError, match='OSD soft input \\(a BP posterior or channel LLR values\\) must be finite'):
        d.decode(np.array([1, 0, 1], np.uint8), llrs=np.array([1.0, np.nan, 1.0, 1.0]))


# ---------------------------------------------------------------------------
# One channel prior contract: p is clamped into [p_min, 1/2) on every
# non-sector route, the integer masters included.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('precision', ['f32', 'i8', 'i16'])
@pytest.mark.parametrize('keyword', ['channel_llrs', 'channel_probs'])
def test_channel_conversion_reads_the_sequence_once_at_most(backend, precision, keyword):
    # NumPy can inspect the shape and copy the storage without iterating. Count
    # the binding's reads, including on a malformed element and on CUDA where
    # the integer lane keeps both the caller's doubles and a float channel.
    class Prior(np.ndarray):
        reads = 0

        def __iter__(self):
            self.reads += 1
            return super().__iter__()

    options = dict(backend=backend, precision=precision, max_iterations=3)
    values = [.2, .2000000001, .1, .4]
    prior = np.array(values).view(Prior)
    decoder = ldpc.BpDecoder(CHAIN, **options, **{keyword: prior})
    assert prior.reads <= 1  # none where the memory of the array is read
    if backend == 'cuda' and precision in ('i8', 'i16'):
        prior[:] = 0
        assert decoder.explain()[keyword] == values
    invalid = np.array([*values[:-1], None], dtype=object).view(Prior)
    kind = TypeError if backend == 'cuda' and precision == 'f32' else RuntimeError
    with pytest.raises(kind, match=keyword + r'.*numeric vector of shape \(bit_count,\)'):
        ldpc.BpDecoder(CHAIN, **options, **{keyword: invalid})
    assert invalid.reads == 1
    if (precision, keyword) == ('f32', 'channel_llrs'):
        class Pointer(ctypes.POINTER(ctypes.c_double)):  # another pointer has no end
            _type_ = ctypes.c_double
            __getitem__ = lambda self, index: values[index]

        with pytest.raises(kind, match=keyword + r'.*numeric vector of shape \(bit_count,\)'):
            ldpc.BpDecoder(CHAIN, **options, channel_llrs=Pointer())


def test_python_checks_a_list_of_probabilities_in_one_conversion():
    """The binding then reads the caller's list itself."""
    from ldpc._decoders.resolve import per_bit_prior

    class Prior(list):
        reads = 0

        def __iter__(self):
            self.reads += 1
            return super().__iter__()

    once, prior = Prior([.2, .3, .1, .4]), Prior([.2, .3, .1, .4])
    np.asarray(once, dtype=float)
    assert per_bit_prior("BpDecoder", "channel_probs", prior, CHAIN) is prior
    assert prior.reads == once.reads


def _prior_codes(precision, probability, backend='scalar'):
    d = ldpc.BpDecoder(CHAIN, precision=precision, schedule='SerialHorizontalCheckwise', layered=False,
                        max_iterations=0, channel_probs=[probability, 0.1, 0.1, 0.1], backend=backend,
                        **posteriors_of(backend))
    d.decode(np.array([1, 0, 0], np.uint8))
    return np.asarray(d.log_prob_ratios, np.float64)[0]


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('precision', ['i8', 'i16'])
@pytest.mark.parametrize('probability,clamped', [(0.0, 1e-12), (1e-300, 1e-12), (1.0, 0.5 - 1e-12),
                                                 (0.9, 0.5 - 1e-12), (0.5, 0.5 - 1e-12)])
def test_integer_priors_take_the_float_clamp(backend, precision, probability, clamped):
    assert _prior_codes(precision, probability, backend) == _prior_codes(precision, clamped, backend)


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('name', ['BpLsdDecoder', 'BpOsdDecoder'])
@pytest.mark.parametrize('precision', ['i8', 'i16'])
def test_integer_repair_masters_accept_the_endpoints(backend, name, precision):
    options = dict(precision=precision, schedule='SerialHorizontalCheckwise', layered=False, max_iterations=2,
                   backend=backend)
    edge = decoder_named(name)(CHAIN, channel_probs=[0.0, 1.0, 0.1, 0.1], **options)
    inner = decoder_named(name)(CHAIN, channel_probs=[1e-12, 0.5 - 1e-12, 0.1, 0.1], **options)
    for syndrome in ([1, 0, 0], [0, 1, 1], [1, 1, 1]):
        np.testing.assert_array_equal(edge.decode(np.array(syndrome, np.uint8)),
                                      inner.decode(np.array(syndrome, np.uint8)))


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('precision', ['f32', 'i8', 'i16'])
def test_a_prior_above_one_half_never_flips_a_bit(backend, precision):
    # Column 2 has no check and carries p = 0.9: its bit is its prior's, and
    # every route reads that prior as "not more likely flipped".
    h = np.array([[1, 1, 0], [0, 1, 0]], np.uint8)
    d = ldpc.BpDecoder(h, precision=precision, schedule='SerialHorizontalCheckwise', layered=False,
                        max_iterations=3, channel_probs=[0.1, 0.1, 0.9], backend=backend)
    assert int(np.asarray(d.decode(np.array([1, 1], np.uint8)))[2]) == 0


@needs_cuda
@pytest.mark.parametrize('key,values', [('channel_probs', [0.7, 0.1]), ('channel_probs', [0.9, 0.1]),
                                        ('channel_probs', [1e-300, 0.1]), ('channel_probs', [.4, .4000000001]),
                                        ('channel_llrs', [.2, .2000000001]), ('channel_llrs', [2.5, 2.5000001])])
def test_cuda_i16_bp_quantises_the_double_master(key, values):
    h = np.array([[1, 1], [1, 1]], np.uint8)
    options = dict(precision='i16', fractional_bits=6, max_iterations=1, schedule='SerialHorizontalCheckwise',
                   layered=False, **{key: values})
    syndrome = np.array([1, 1], np.uint8)
    cpu = ldpc.BpDecoder(h, backend='scalar', **options)
    gpu = ldpc.BpDecoder(h, backend='cuda', collect_posteriors=True, **options)
    np.testing.assert_array_equal(gpu.decode(syndrome), cpu.decode(syndrome))
    np.testing.assert_array_equal(gpu.log_prob_ratios, cpu.log_prob_ratios)


@needs_cuda
@pytest.mark.parametrize('name', ['BpDecoder', 'BpLsdDecoder', 'BpOsdDecoder'])
def test_i16_channel_llrs_beyond_float_are_clipped_on_both_backends(name):
    # The double master is clipped into float range before narrowing, as the
    # CPU clips at load: both backends accept and decode alike.
    h = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    options = dict(precision='i16', max_iterations=3, channel_llrs=[1e39, -1e300, 2.0])
    cpu = decoder_named(name)(h, backend='scalar', **options)
    gpu = decoder_named(name)(h, backend='cuda', **options,
                              **(dict(collect_posteriors=True) if name == 'BpDecoder' else {}))
    for syndrome in ([1, 0], [0, 1], [1, 1]):
        syndrome = np.array(syndrome, np.uint8)
        np.testing.assert_array_equal(gpu.decode(syndrome), cpu.decode(syndrome))
        if name == 'BpDecoder':
            np.testing.assert_array_equal(gpu.log_prob_ratios, cpu.log_prob_ratios)


# ---------------------------------------------------------------------------
# A nonzero prior below half a step keeps its sign.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('precision', ['i8', 'i16'])
def test_a_sub_step_prior_keeps_its_sign_on_an_ensemble(precision):
    h = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], np.uint8)  # column 4 has no check
    kw = dict(_simd_mode=ensemble_native.SerialEnsembleSimdMode.Force) if precision == 'i16' else {}
    d = EnsembleBpDecoder(h, precision=precision, schedule='SerialHorizontalCheckwise', ensemble_size=2,
                          max_iterations=5, channel_probs=[0.05] * 4 + [0.5], backend='scalar', **kw)
    assert int(np.asarray(d.decode(np.array([1, 0, 0], np.uint8)))[4]) == 0


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('precision', ['i8', 'i16'])
@pytest.mark.parametrize('llr', [1e-3, -1e-3])
def test_a_sub_step_prior_keeps_its_sign_on_the_direct_lane(backend, precision, llr):
    h = np.array([[1, 1, 0], [0, 1, 0]], np.uint8)  # column 2 has no check
    d = ldpc.BpDecoder(h, precision=precision, max_iterations=0, channel_llrs=[2.0, 2.0, llr],
                        schedule='SerialHorizontalCheckwise', layered=False, backend=backend, **posteriors_of(backend))
    d.decode(np.array([1, 1], np.uint8))
    assert np.sign(np.asarray(d.log_prob_ratios, np.float64)[2]) == np.sign(llr)


@pytest.mark.parametrize('llrs', [[1e-4, 2e-4, 3e-4], [-2e-4, -1e-4, 1e-4], [-3e-4, -2e-4, -1e-4]])
def test_a_rank_split_group_keeps_every_sign(llrs):
    # Three identical columns whose distinct priors all round to code zero:
    # the split codes stay strictly increasing and keep each prior's sign.
    h = np.array([[1, 1, 1], [1, 1, 1]], np.uint8)
    d = ldpc.BpDecoder(h, precision='i16', max_iterations=1, channel_llrs=llrs, backend='scalar')
    codes = np.asarray(d._quantised_priors)
    assert np.all(np.diff(codes) > 0)
    np.testing.assert_array_equal(np.sign(codes), np.sign(llrs))


# ---------------------------------------------------------------------------
# A float-tail integer repair owner holds no master beyond float32.
# ---------------------------------------------------------------------------

@needs_cuda
@pytest.mark.parametrize('name', ['BpLsdDecoder', 'BpOsdDecoder'])
def test_cuda_i8_repair_refuses_a_master_beyond_float32(name):
    h = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 0, 1, 1]], np.uint8)
    with pytest.raises((ValueError, RuntimeError), match='finite'):
        decoder_named(name)(h, backend='cuda', precision='i8', max_iterations=3,
                            channel_llrs=[1e300, -1e300, 2.0, 1e300])


# ---------------------------------------------------------------------------
# Options a route does not run are refused by name.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('precision', ['i8', 'i16'])
def test_cpu_integer_lane_names_its_missing_clamp(precision):
    with pytest.raises(ValueError, match='direct integer BP runs no min_sum_clamp'):
        ldpc.BpDecoder(CHAIN, precision=precision, max_iterations=3, channel_probs=[0.1] * 4,
                        _min_sum_clamp=1.0, backend='scalar')


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
def test_int8_ensemble_store_refuses_a_clamp(backend):
    with pytest.raises((ValueError, RuntimeError), match='int8 message precision runs no min_sum_clamp'):
        EnsembleBpDecoder(CHAIN, precision='i8', ensemble_size=2, max_iterations=3,
                          channel_probs=[0.1] * 4, min_sum_clamp=1.0, backend=backend)


def test_int8_sector_store_names_integer_precision():
    stim = pytest.importorskip('stim')
    from ldpc.sector import SectorModel
    from _helpers import SectorDecoder
    model = SectorModel.from_dem(stim.DetectorErrorModel('error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1'),
                                 partition=[0, 1])
    with pytest.raises((ValueError, RuntimeError), match='integer message precision requires min_sum_normalization'):
        SectorDecoder(model, precision='i8', fractional_bits=2, interface_rule='minsum',
                      min_sum_normalization=1.5, backend='scalar')


# ---------------------------------------------------------------------------
# The sector float sums stay finite.
# ---------------------------------------------------------------------------

def _sector_model():
    from ldpc._sector.model import _ParentRecord
    from ldpc.sector import SectorModel
    records = [_ParentRecord(.1, (0, 1, 2), ()), _ParentRecord(.2, (0, 1, 2), ())]
    return SectorModel._from_parent_records(records, detector_count=3, observable_count=0, labels=[0, 0, 0],
                                            source={'kind': 't'}, decomposition='parent')


def test_sector_refuses_an_llr_cap_its_float_sums_cannot_hold():
    from _helpers import SectorDecoder
    big = float(np.finfo(np.float32).max)
    with pytest.raises((ValueError, RuntimeError), match='llr_cap is too large for this model'):
        SectorDecoder(_sector_model(), precision='f32', interface_rule='minsum', repair=None,
                      stop_at_first_valid=False, passes=2, iterations_per_pass=[1, 1], llr_cap=big / 2,
                      backend='scalar').decode_correction(np.array([1, 0, 0], np.uint8))


def test_sector_huge_transforms_are_refused_or_decode_finite():
    from _helpers import SectorDecoder
    big = float(np.finfo(np.float32).max)
    with pytest.raises((ValueError, RuntimeError), match='llr_cap|non-finite|must not exceed 1'):
        SectorDecoder(_sector_model(), precision='f32', interface_rule='minsum', repair=None,
                      stop_at_first_valid=False, passes=2, iterations_per_pass=[1, 1], llr_cap=big, min_sum_normalization=big,
                      backend='scalar').decode_correction(np.array([1, 0, 0], np.uint8))


@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
@pytest.mark.parametrize('precision', ['f32', 'f64'])
@pytest.mark.parametrize('options,sentence', [
    (dict(min_sum_normalization=1.0000001), 'sector: min_sum_normalization must not exceed 1'),
    (dict(ensemble_size=2, min_sum_normalization=[1.0, 1.5]), 'sector: path min_sum_normalization must not exceed 1'),
])
def test_sector_float_normalization_above_one_is_refused(backend, precision, options, sentence):
    from _helpers import SectorDecoder
    with pytest.raises((ValueError, RuntimeError), match=sentence):
        SectorDecoder(_sector_model(), precision=precision, interface_rule='minsum', backend=backend, **options)
    unit = dict(options, **{k: [1.0] * 2 for k in options if k == 'min_sum_normalization'})
    unit.update({k: 1.0 for k in options if k == 'min_sum_normalization'})
    SectorDecoder(_sector_model(), precision=precision, interface_rule='minsum', backend=backend, **unit)


@pytest.mark.parametrize('key,value,sentence', [('llr_cap', 1e39, 'is outside the decoder precision'),
                                                ('min_sum_offset', 1e-50, 'narrows to zero')])
def test_sector_options_are_checked_before_narrowing(key, value, sentence):
    from _helpers import SectorDecoder
    with pytest.raises(ValueError, match=f'{key} {sentence}'):
        SectorDecoder(_sector_model(), precision='f32', interface_rule='minsum', backend='scalar', **{key: value})


# ---------------------------------------------------------------------------
# The ensemble L2 norm of large finite posteriors.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', ['scalar'] + (['cuda'] if CUDA else []))
def test_l2_aggregate_of_large_finite_posteriors_is_finite(backend):
    # Posteriors near 1e200 are finite in float64 and their squares are not:
    # the norm scales by the largest magnitude.
    d = EnsembleBpDecoder(shared_bit_matrix(3), precision='f64', ensemble_size=2, max_iterations=1,
                          channel_llrs=[1e200] * 4, schedule='SerialHorizontalCheckwise', backend=backend,
                          **posteriors_of(backend))
    d.decode(np.array([1, 0, 1], np.uint8))
    assert not d.converged
    aggregate = np.asarray(d.log_prob_ratios if backend == 'cuda' else d.last_aggregate_llrs, np.float64)
    assert aggregate.size == 4 and np.isfinite(aggregate).all()
