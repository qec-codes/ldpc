"""Public CUDA API against the maintained CPU surface, on identical problems."""
import numpy as np
import pytest
import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import (  # noqa: E402
    builder_named, decoder_named, dense_pcm, ensemble_native, EnsembleBpDecoder, EnsembleBpLsdDecoder, packed_logical)

pytestmark = pytest.mark.skipif(
    'cuda' not in ldpc._decoder_support_matrix()['BpDecoder'],
    reason='optional CUDA build is disabled',
)
NAMES = ('BpDecoder', 'BpOsdDecoder', 'BpLsdDecoder', 'OsdDecoder', 'LsdDecoder',
         'EnsembleBpDecoder', 'EnsembleBpOsdDecoder', 'EnsembleBpLsdDecoder')
H = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], dtype=np.uint8)
L = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 1, 1]], dtype=np.uint8)
S = np.array([[int(c) for c in f'{i:03b}'] for i in range(8)], dtype=np.uint8)


def make(name, backend, precision='f32', **extra):
    options = dict(channel_probs=[.1, .2, .05, .3, .15], backend=backend,
                   precision=precision, logical_observables=L)
    if name not in ('OsdDecoder', 'LsdDecoder'):
        options.update(max_iterations=3, schedule='SerialHorizontalCheckwise', layered=False)
    if name.startswith('Ensemble'):
        options.update(ensemble_size=2, correction_limit=2, seed=69)
    if backend == 'cuda':
        options.update(chunk_shots=3)
    options.update(extra)
    return builder_named(name)(H, **options)


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('precision', ('f32', 'f64'))
@pytest.mark.parametrize('graphs', (False, True))
def test_cpu_parity_reuse_and_logical(name, precision, graphs):
    cpu = make(name, 'scalar', precision)
    gpu = make(name, 'cuda', precision, use_cuda_graph=graphs)
    for syndromes in (S, S[1:6], S[:0], S[::-1], S):
        expected, details = cpu.batch_decode_correction(syndromes, details=True)
        actual = gpu.batch_decode_correction(syndromes)
        assert isinstance(actual, np.ndarray)
        np.testing.assert_array_equal(actual, expected)
        rows, gpu_details = gpu.batch_decode_correction(syndromes, details=True)
        np.testing.assert_array_equal(rows, expected)
        if name not in ('OsdDecoder', 'LsdDecoder'):
            np.testing.assert_array_equal(gpu_details.iterations, details.iterations)
        expected_logical = (expected @ L.T) % 2
        np.testing.assert_array_equal(gpu.batch_decode(syndromes), expected_logical)
    for syndrome in S:
        correction, logical = gpu.decode_correction(syndrome), gpu.decode(syndrome)
        for value in (correction, logical):
            assert isinstance(value, np.ndarray) and value.dtype == np.uint8
        np.testing.assert_array_equal(correction, cpu.decode_correction(syndrome))
        np.testing.assert_array_equal(logical, cpu.decode(syndrome))
    assert isinstance(gpu, decoder_named(name))
    assert gpu.backend == 'cuda'
    assert gpu.precision == precision
    if graphs:
        assert gpu.graph_launches > 0


@pytest.mark.parametrize('members', (2, 3, 4, 8, 12))
@pytest.mark.parametrize('axis', ('SerialHorizontalCheckwise', 'SerialVerticalBitwise'))
@pytest.mark.parametrize('precision', ('f32', 'i8'))
def test_single_shot_below_the_cohort_floor_matches_cpu(
        members, axis, precision):
    """One shot under sixteen members spreads over member blocks.

    Every configured width answers as the CPU twin does: ``cooperative_threads``
    of 64 or 512 sets no member width.
    """
    # Twelve distinct check orders need more than the three checks of H.
    pcm = np.array([[1, 1, 0, 0, 0, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0, 0, 1, 0, 0],
                    [0, 0, 1, 1, 0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 1, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1, 0, 1, 0, 0], [1, 0, 0, 0, 0, 1, 0, 0, 1, 1]],
                   dtype=np.uint8)
    syndromes = np.array([[int(c) for c in f'{i:06b}'] for i in range(16)], dtype=np.uint8)
    shared_options = dict(channel_probs=[.05 + .02 * i for i in range(10)],
                          precision=precision, max_iterations=3, schedule=axis, layered=False,
                          ensemble_size=members, correction_limit=1, seed=69)
    if precision == 'i8':
        shared_options['fractional_bits'] = 2
    cpu = EnsembleBpDecoder(pcm, backend='scalar', **shared_options)
    device = dict(backend='cuda', chunk_shots=1, **shared_options)
    arms = [EnsembleBpDecoder(pcm, **device),
            EnsembleBpDecoder(pcm, cooperative_threads=64, **device),
            EnsembleBpDecoder(pcm, cooperative_threads=512, **device)]
    for syndrome in syndromes:
        row = syndrome[None, :]
        expected = cpu.batch_decode(row)
        for arm in arms:
            np.testing.assert_array_equal(arm.batch_decode(row), expected)


@pytest.mark.parametrize('name', NAMES)
def test_implicit_logical_policy_matches_cpu(name):
    extra = dict(channel_probs=[.1] * 5, logical_observables=L)
    if name not in ('OsdDecoder', 'LsdDecoder'):
        extra.update(max_iterations=3, layered=False)
    cpu = decoder_named(name)(H, backend='scalar', **extra)
    gpu = decoder_named(name)(H, backend='cuda', **extra)
    assert gpu.batch_decode(S).shape == cpu.batch_decode(S).shape
    np.testing.assert_array_equal(gpu.decode(S[1]), cpu.decode(S[1]))


@pytest.mark.parametrize('schedule', list(ldpc.BpSchedule))
def test_bp_schedules_probabilities_and_zero_budget(schedule):
    for budget in (0, 1, 4):
        for probabilities in ([.05] * 5, [0., 1., .5, .4999999, .001]):
            options = dict(channel_probs=probabilities, max_iterations=budget,
                           schedule=schedule, min_sum_normalization=.75, layered=False)
            cpu = ldpc.BpDecoder(H, backend='scalar', **options)
            gpu = ldpc.BpDecoder(H, backend='cuda', **options)
            a, details = cpu.batch_decode(S, details=True)
            b, gpu_details = gpu.batch_decode(S, details=True)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(details.iterations, gpu_details.iterations)


@pytest.mark.parametrize('name', NAMES)
def test_invalid_inputs_and_configuration_are_not_silently_coerced(name):
    gpu = make(name, 'cuda')
    for invalid in (np.array([[256, 0, 0]]), np.array([[-1, 0, 0]]),
                    np.array([[2, 0, 0]], np.uint8), np.zeros((1, 4), np.uint8)):
        with pytest.raises((ValueError, RuntimeError, TypeError)):
            gpu.batch_decode_correction(invalid)
    config = gpu.explain()
    config['device_id'] = 10**6
    if 'members' in config:
        config['members'].clear()
    assert gpu.device_id == 0
    if name.startswith('Ensemble'):
        assert gpu.ensemble_size == 2
    with pytest.raises((ValueError, RuntimeError)):
        gpu.update_llrs([np.nan] * 5)
    np.testing.assert_array_equal(gpu.batch_decode_correction(S), make(name, 'scalar').batch_decode_correction(S))


@pytest.mark.parametrize('name', NAMES)
def test_binary_check_in_any_chunk_and_bool_is_binary_by_type(name):
    # chunk_shots=3 runs S in three chunks: a byte above 1 in any of them is refused, while a bool view of
    # such bytes is binary by type and decodes as its 0/1 truth values, in batch and single shot alike.
    gpu = make(name, 'cuda')
    want = gpu.batch_decode_correction(S)
    for shot in (0, 4, 7):
        bad = S.copy()
        bad[shot, 1] = 2
        with pytest.raises(ValueError, match='syndrome entries must be binary'):
            gpu.batch_decode_correction(bad)
    garbage = (S * np.uint8(255)).view(bool)
    np.testing.assert_array_equal(gpu.batch_decode_correction(garbage), want)
    for row, expected in zip(garbage, want):
        np.testing.assert_array_equal(gpu.decode_correction(row), expected)


@pytest.mark.parametrize('name', ('OsdDecoder', 'LsdDecoder'))
def test_solve_preserves_configured_channel_and_supports_graphs(name):
    cpu, gpu = make(name, 'scalar'), make(name, 'cuda', use_cuda_graph=True)
    for llrs in ([2., -1., .5, .75, .125], [0.] * 5):
        for syndrome in S:
            correction = gpu.decode_correction(syndrome, llrs=llrs)
            logical = gpu.decode(syndrome, llrs=llrs)
            for value in (correction, logical):
                assert isinstance(value, np.ndarray) and value.dtype == np.uint8
            np.testing.assert_array_equal(correction, cpu.decode_correction(syndrome, llrs=llrs))
            np.testing.assert_array_equal(logical, (correction @ L.T) % 2)
            np.testing.assert_array_equal(gpu.decode_correction(syndrome), cpu.decode_correction(syndrome))
    gpu.update_llrs([1.] * 5)
    assert gpu.explain()['channel_llrs'] == [1.] * 5
    # A solve's runtime LLRs reach the inference record when it is next read.
    configured = gpu.inference_record['fields']['channel_llrs.fnv1a64']
    gpu.decode_correction(S[1], llrs=[2., -1., .5, .75, .125])
    fields = gpu.inference_record['fields']
    assert fields['current_channel_source'] == 'runtime-llrs'
    gpu.update_llrs([2., -1., .5, .75, .125])
    assert fields['channel_llrs.fnv1a64'] == gpu.inference_record['fields']['channel_llrs.fnv1a64'] != configured


def test_product_sum_requires_explicit_numeric_approximation():
    with pytest.raises((ValueError, RuntimeError), match='allow_approximate_math'):
        make('BpDecoder', 'cuda', check_update=ldpc.BpCheckUpdate.ProductSum)
    gpu = make('BpDecoder', 'cuda', check_update=ldpc.BpCheckUpdate.ProductSum,
               allow_approximate_math=True)
    out = gpu.batch_decode_correction(S)
    proved = gpu.batch_converged.astype(bool)
    np.testing.assert_array_equal((out[proved] @ H.T) % 2, S[proved])


@pytest.mark.parametrize('precision', ('i16', 'i8'))
def test_integer_formats_are_explicit_and_saturating(precision):
    gpu = make('BpDecoder', 'cuda', precision=precision,
               fractional_bits=6 if precision == 'i16' else 1, collect_posteriors=True)
    assert gpu.precision == precision
    correction = gpu.batch_decode_correction(S)
    proved = gpu.batch_converged.astype(bool)
    np.testing.assert_array_equal((correction[proved] @ H.T) % 2, S[proved])
    assert np.all(np.isfinite(gpu.log_prob_ratios))


@pytest.mark.parametrize('name', NAMES)
def test_packed_logical_matches_byte_path(name):
    gpu = make(name, 'cuda', use_cuda_graph=True)
    for rows in (S, S[:1], S[:0], S[1:6]):
        packed = np.packbits(rows, axis=1, bitorder='little')
        actual = packed_logical(gpu, packed)
        expected = np.packbits(gpu.batch_decode(rows), axis=1, bitorder='little')
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('precision', ('f32', 'f64', 'i16', 'i8'))
def test_cuda_capability_report_and_validation(precision):
    report = ldpc._decoder_support_matrix()['BpDecoder']['cuda']
    assert precision in report['supported_precisions']


@pytest.mark.parametrize('schedule', ('SerialHorizontalCheckwise', 'SerialVerticalBitwise'))
@pytest.mark.parametrize('clamp,scale', ((.1, 1.), (0., 1e100)))
def test_f64_transform_bounds_preserve_precision(schedule, clamp, scale):
    matrix = [[1, 1, 0], [0, 1, 1], [0, 0, 0]]
    options = dict(channel_llrs=np.array([1., -2., 3.]) * scale,
                   precision='f64', schedule=schedule, max_iterations=2, layered=False,
                   min_sum_clamp=clamp)
    cpu = builder_named('BpDecoder')(matrix, backend='scalar', **options)
    gpu = builder_named('BpDecoder')(matrix, backend='cuda', collect_posteriors=True, **options)
    for syndrome in ([1, 1, 1], [0, 1, 1], [1, 0, 1]):
        np.testing.assert_array_equal(gpu.decode(syndrome), cpu.decode(syndrome))
        np.testing.assert_array_equal(gpu.log_prob_ratios, cpu.log_prob_ratios)
        assert gpu.iter == cpu.iter


@pytest.mark.parametrize('precision,alpha', (('f32', 1e37), ('f64', 1e307)))
@pytest.mark.parametrize('clamp', (0., 10.))
def test_ensemble_normalization_above_one_is_refused_as_on_cpu(precision, alpha, clamp):
    # A normalisation above one overflows a degree-one message before any
    # clamp; both backends refuse it at construction with one sentence.
    matrix = np.eye(5, dtype=np.uint8)
    matrix[:, 0] = 1
    options = dict(precision=precision, channel_llrs=[1.] * 5, schedule='SerialHorizontalCheckwise',
                   layered=True, seed=69, max_iterations=1, ensemble_size=16, correction_limit=1,
                   min_sum_normalization=alpha, min_sum_clamp=clamp)
    for backend, extra in (('scalar', {}), ('cuda', dict(chunk_shots=1))):
        with pytest.raises((RuntimeError, ValueError), match='min_sum_normalization must not exceed 1'):
            EnsembleBpDecoder(matrix, backend=backend, **options, **extra)


@pytest.mark.parametrize('shape', ('short', 'long', 'mixed'))
@pytest.mark.parametrize('graphs', (False, True))
def test_direct_vertical_window_batch_replay(shape, graphs):
    matrix = np.ones((10 if shape != 'short' else 9, 32), dtype=np.uint8)
    if shape == 'mixed':
        matrix[-1, :16] = 0
    options = dict(backend='cuda', precision='f32', channel_llrs=[2.] * 32,
                   max_iterations=4, min_sum_normalization=.875,
                   schedule='SerialVerticalBitwise', layered=True,
                   collect_posteriors=True)
    oracle = ldpc.BpDecoder(matrix, chunk_shots=1, **options)
    batch = ldpc.BpDecoder(matrix, chunk_shots=4, _use_cuda_graph=graphs, **options)
    targets = np.zeros((5, matrix.shape[0]), dtype=np.uint8)
    targets[0, 0] = targets[2, 0] = targets[4, 0] = 1
    expected, oracle_details = oracle.batch_decode(targets, details=True)
    rounds = oracle_details.iterations
    posterior = np.array(oracle.batch_posteriors, copy=True)
    for rows in (targets, targets[:1], targets[:0], targets):
        output, details = batch.batch_decode(rows, details=True)
        np.testing.assert_array_equal(output, expected[:len(rows)])
        np.testing.assert_array_equal(details.iterations, rounds[:len(rows)])
        np.testing.assert_array_equal(np.asarray(batch.batch_posteriors).view(np.uint32),
                                      posterior[:len(rows) * matrix.shape[1]].view(np.uint32))
    np.testing.assert_array_equal(batch.decode(targets[0]), oracle.decode(targets[0]))


@pytest.mark.parametrize('shape', ((0, 3), (2, 3), (2, 0), (0, 0)))
def test_ensemble_on_a_graph_without_edges_matches_cpu(shape):
    h = np.zeros(shape, np.uint8)
    member = ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, list(range(shape[0])))
    options = dict(channel_llrs=[1.] * shape[1], members=[member, member], max_iterations=2,
                   correction_limit=1, member_cutoff="complete_round")
    cpu = EnsembleBpDecoder(h, backend='scalar', **options)
    gpu = EnsembleBpDecoder(h, backend='cuda', use_cuda_graph=True, **options)
    for value in (0, 1, 0):
        rows = np.full((3, shape[0]), value, np.uint8)
        corrections, details = cpu.batch_decode(rows, details=True)
        gpu_rows, gpu_details = gpu.batch_decode(rows, details=True)
        for expected, actual in zip((corrections, details.iterations), (gpu_rows, gpu_details.iterations),
                                    strict=True):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('precision', ['f32', 'f64', 'i16', 'i8'])
@pytest.mark.parametrize('axis', ['horizontal', 'vertical'])
def test_negative_prior_zero_target_uses_evidence(precision, axis):
    # The two negative detected bits form an even correction; the last negative
    # bit is detectorless but logical. Satisfaction alone cannot detect 000.
    h = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    logical = np.array([[1, 0, 1], [0, 0, 1]], dtype=np.uint8)
    kind = (ensemble_native.SerialEnsembleAxis.HorizontalChecks if axis == 'horizontal'
            else ensemble_native.SerialEnsembleAxis.VerticalBits)
    order = list(range(2 if axis == 'horizontal' else 3))
    members = [ensemble_native.SerialEnsembleMember(kind, order),
               ensemble_native.SerialEnsembleMember(kind, order[::-1])]
    options = dict(backend='cuda', precision=precision, members=members,
                   channel_llrs=[-2., -2., -2.], max_iterations=5,
                   logical_observables=logical,
                   correction_limit=2, chunk_shots=33)
    if precision in ('i16', 'i8'):
        options['fractional_bits'] = 6 if precision == 'i16' else 1
    decoder = EnsembleBpDecoder(h, **options)
    for count in (1, 65, 33, 1):
        targets = np.zeros((count, 2), dtype=np.uint8)
        actual = decoder.batch_decode_correction(targets)
        np.testing.assert_array_equal(actual, np.ones((count, 3), dtype=np.uint8))
        assert np.all(decoder.batch_converged)
        assert np.all(decoder.iter > 0)
        np.testing.assert_array_equal(decoder.batch_decode(targets), actual @ logical.T % 2)


@pytest.mark.parametrize('keyword,value', [('member_execution', 'async'), ('member_refill', True),
                                           ('member_refill_slots', 1), ('shot_refill', True),
                                           ('shot_refill_slots', 1)])
def test_ensemble_executor_names_are_no_keywords(keyword, value):
    """The executor and the members' width follow each call; no keyword selects them."""
    from _helpers import ExecutionProfile
    for family in ('EnsembleBpDecoder', 'BpDecoder'):
        with pytest.raises(ValueError, match=f"^unsupported CUDA option: \\{{'{keyword}': "):
            make(family, 'cuda', **{keyword: value})
    with pytest.raises(ValueError, match=f"^options \\['{keyword}'\\] belong in DecodingPlan.options$"):
        ExecutionProfile(backend='cuda', options={keyword: value})



def _superdense_d3():
    """4,000 superdense d3 shots at 3e-3 and the circuit's matrices: on some shots both members prove."""
    from ldpc.dem import compile_dem
    circuit = packaged_circuit("superdense_uniform_d3_p3e-3")
    shots = np.ascontiguousarray(circuit.compile_detector_sampler(seed=95_000).sample(4000), np.uint8)
    return shots, compile_dem(circuit.detector_error_model())


def test_a_complete_round_ensemble_publishes_the_same_rows_on_every_call():
    # Under the complete round the published rows and the selected member are the same on every call, on one owner
    # and on a fresh one.
    shots, matrices = _superdense_d3()

    def owner():
        return EnsembleBpLsdDecoder(matrices.check_matrix, channel_probs=matrices.channel_probs,
                                    ensemble_size=2, max_iterations=5, backend='cuda',
                                    member_cutoff='complete_round')

    def singles(decoder):
        return [(bytes(np.asarray(decoder.decode(row))), decoder.last_selected_member) for row in shots[:1000]]

    decoder = owner()
    rows = decoder.batch_decode(shots)
    for again in (decoder, decoder, decoder, owner()):
        np.testing.assert_array_equal(again.batch_decode(shots), rows)
    selected = singles(decoder)
    assert singles(decoder) == selected and singles(owner()) == selected


@pytest.mark.parametrize('name', ('EnsembleBpLsdDecoder', 'EnsembleBpOsdDecoder'))
def test_an_arrival_repair_pipeline_satisfies_every_syndrome_on_every_call(name):
    # The arrival cutoff admits members in completion order, so a repeat may publish another proven row;
    # every row it publishes satisfies its syndrome.
    shots, matrices = _superdense_d3()
    h = dense_pcm(matrices.check_matrix).astype(np.int64)
    decoder = decoder_named(name)(matrices.check_matrix, channel_probs=matrices.channel_probs, ensemble_size=2,
                                  max_iterations=5, backend='cuda', member_cutoff='arrival')
    for _ in range(4):
        corrections = np.asarray(decoder.batch_decode(shots), np.int64)
        np.testing.assert_array_equal((corrections @ h.T) % 2, shots)
