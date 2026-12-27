"""Paths whose orders, axes and passes are given one by one (the private ``_explicit_orders``, ``_explicit_axes`` and
``_path_visit_options``), and the soft exchange between the passes against exact marginals."""
import numpy as np
import pytest

from _circuits import format_model, four_detector_model
from _helpers import all_syndromes, mixed_paths, rows_and_routes, SectorDecoder, skip_without_cuda
from ldpc.sector import SECTOR_ROUTES, SectorModel


def five_parent_model():
    stim = pytest.importorskip('stim')
    # A fixed five-parent model: an original H, its priors and one logical.
    return SectorModel._from_dem(stim.DetectorErrorModel(
        'error(0.10) D0 D2 L0\nerror(0.08) D0\nerror(0.15) D0 D1 D2\n'
        'error(0.06) D0\nerror(0.04) D1'), partition=[0, 0, 1], merge_duplicate_mechanisms=False)


def assert_same_rows(decoder, reference, shots, threads=1):
    for entry in ('batch_decode_correction', 'batch_decode'):
        actual, expected = (rows_and_routes(getattr(owner, entry)(shots, num_threads=count, details=True))
                            for owner, count in ((decoder, threads), (reference, 1)))
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('backend', ['auto', 'cuda'])
@pytest.mark.parametrize('precision, rule', [('f32', 'minsum'), ('f64', 'minsum'), ('i16', 'minsum'), ('i8', 'minsum'),
                                             ('f32', 'exact')])
def test_paths_with_plans_of_their_own_decode_as_the_scalar_kernels(precision, rule, backend):
    skip_without_cuda(backend)
    model, shots = four_detector_model([1, 0, 1, 0]), np.tile(all_syndromes(), (3, 1))[:33]
    options = dict(mixed_paths(model), precision=precision, interface_rule=rule)
    # Against CUDA the CPU twin (the CUDA owner's repair rules, without the first-stage repair).
    twin = dict(_cuda_twin=True) if backend == 'cuda' else {}
    for first in (False, True):
        refill = dict(path_refill=True) if first and backend != 'cuda' else {}  # later paths take the lanes of solved shots
        decoder = SectorDecoder(model, backend=backend, stop_at_first_valid_path=first, **options, **refill)
        reference = SectorDecoder(model, backend='scalar', stop_at_first_valid_path=first, **options, **twin)
        for threads in (1, 3):
            assert_same_rows(decoder, reference, shots, threads)
        for shot in all_syndromes():
            np.testing.assert_array_equal(decoder.decode_correction(shot), reference.decode_correction(shot))
            for key in ('route', 'valid', 'cost', 'path', 'cycle'):
                assert decoder.last_result[key] == reference.last_result[key]
            assert decoder.counters['sector_repairs'] == reference.counters['sector_repairs']


@pytest.mark.parametrize('backend', ['auto', 'cuda'])
@pytest.mark.parametrize('policy, generations', [(dict(prior_policy='feedback'), [0, 0, 1, 2, 2]),
                                                 (dict(_prior_policy='fixed_marginals'), [0] * 5)], ids=str)
def test_a_path_keeps_the_plan_that_it_has_alone_and_the_options_give_the_decoder_again(policy, generations, backend):
    skip_without_cuda(backend)
    model = five_parent_model()
    paths, options = mixed_paths(model), dict(policy, backend=backend, interface_rule='minsum', stop_at_first_valid_path=False)
    decoder = SectorDecoder(model, **paths, **options)
    for path, limits in enumerate(([2, 3, 2, 3, 2], [3, 3, 2, 2], [2, 4, 2])):
        alone = SectorDecoder(model, ensemble_size=1, passes=len(limits), iterations_per_pass=limits,
                              direction=f'sector_{path % 2}_first', **options,
                              **{key: paths[key][2 * path:2 * path + 2] for key in ('_explicit_orders', '_explicit_axes')})
        assert decoder.pass_plan(path) == alone.pass_plan()
    assert decoder.pass_plan(0)['source_generation'] == generations
    read = decoder.explain()["options"]
    again = SectorDecoder(model, **read)
    read['_explicit_orders'][0].reverse()  # the caller's own copy
    assert again.explain()["options"] == decoder.explain()["options"]
    assert_same_rows(again, decoder, all_syndromes(3))


@pytest.mark.parametrize('backend', ['auto', 'cuda'])
def test_equal_plans_of_every_path_are_the_plan_of_the_decoder(backend):
    skip_without_cuda(backend)
    model = format_model("surface_d3")
    shots = (np.random.default_rng(5).random((256, model.detector_count)) < .1).astype(np.uint8)
    options = dict(backend=backend, ensemble_size=4, interface_rule='minsum')
    listed = SectorDecoder(model, _path_visit_options=[[3, 4, 0]] * 4, **options)
    named = SectorDecoder(model, passes=3, iterations_per_pass=[2, 4, 2], direction='sector_0_first', **options)
    assert_same_rows(listed, named, shots)


@pytest.mark.parametrize('backend', ['auto', 'cuda'])
@pytest.mark.parametrize('changes, reason', [
    *((changes, 'explicit orders conflict') for changes in (dict(seed=0), dict(layered=False), dict(_layered_colouring='Dsatur'))),
    *(({key: value}, f'_path_visit_options already specifies {key}')
      for key, value in (('passes', 3), ('direction', 'alternate'), ('iterations_per_pass', [1, 2, 1]))),
    *((dict(_path_visit_options=[[3, 5, 0], [3, 5, 0], record]), 'three fields') for record in ([], [3], [3, 5], [3, 5, 0, 0]))],
    ids=str)
def test_given_orders_and_plans_refuse_a_second_source_and_a_wrong_record(changes, reason, backend):
    model = four_detector_model([1, 0, 1, 0])
    skip_without_cuda(backend)
    for build in (SectorDecoder, SectorDecoder._validate_preparation):
        with pytest.raises((ValueError, RuntimeError), match=reason):
            build(model, backend=backend, **{**mixed_paths(model), **changes})


def test_mixed_path_shared_feedback_and_check_interval_constraints():
    model = five_parent_model()
    valid = dict(backend='scalar', ensemble_size=2, local_check_interval=2, _min_feedback_visits=2,
                 _path_visit_options=[[5, 4, 0], [6, 6, 1]])
    SectorDecoder._validate_preparation(model, **valid)
    for changes, reason in [
        ({'local_check_interval': 3}, 'longest pass'),
        ({'_min_feedback_visits': 4}, 'consuming visits'),
        ({'_prior_policy': 'fixed_marginals'}, 'fixed_marginals'),
        ({'_path_visit_options': [[5, 4, 0], [2, 1, 0]]}, 'consuming visits|longest pass'),
    ]:
        with pytest.raises((ValueError, RuntimeError), match=reason):
            SectorDecoder._validate_preparation(model, **dict(valid, **changes))


@pytest.mark.parametrize('cooperative_threads', [32, 64, 128])
@pytest.mark.parametrize('precision', ['f32', 'i16', 'i8'])
@pytest.mark.parametrize('interface_rule', ['minsum', 'exact'])
def test_cuda_degree_two_pair_tail_publication(cooperative_threads, precision, interface_rule):
    skip_without_cuda()
    stim = pytest.importorskip('stim')
    # Seventeen X factors leave one active two-lane subgroup on the final
    # iteration; thirty-four Z factors leave two. Private Z parents exercise
    # publication ownership alongside shared physical parents.
    lines = []
    columns = []
    for group in range(17):
        for side in (0, 1):
            z = 17 + 2 * group + side
            lines.append(f'error({.03 + .01 * side}) D{group} D{z}' + (' L0' if group == 0 else ''))
            columns.append((group, z))
            lines.append(f'error(0.11) D{z}')
            columns.append((z,))
    model = SectorModel.from_dem(stim.DetectorErrorModel('\n'.join(lines)),
                                 partition=[0] * 17 + [1] * 34)
    for sector, expected in ((0, 17), (1, 34)):
        ptr, parents = model.interface(sector)
        assert np.count_nonzero(np.diff(ptr) == 2) == expected
        assert len(np.unique(parents)) == len(parents)
    h = np.zeros((51, len(columns)), np.uint8)
    for col, rows in enumerate(columns):
        h[list(rows), col] = 1
    physical = (np.random.default_rng(611).random((23, len(columns))) < .12).astype(np.uint8)
    targets = physical @ h.T % 2
    options = dict(precision=precision, ensemble_size=3, warm=True, local_check_interval=0,
        interface_rule=interface_rule, repair='lsd',
        _path_visit_options=[[5, 4, 0], [6, 6, 1], [6, 6, 0]])
    cpu = SectorDecoder(model, backend='scalar', _cuda_twin=True, **options)  # the CUDA owner's CPU twin
    gpu = SectorDecoder(model, backend='cuda', cooperative_threads=cooperative_threads,
        chunk_shots=7, **options)
    assert gpu.explain()["options"]['cooperative_threads'] == cooperative_threads
    for count in (23, 1, 9):
        for method in ('batch_decode_correction', 'batch_decode'):
            actual, routes = getattr(gpu, method)(targets[:count], details=True)
            routes = routes.route
            expected, expected_routes = getattr(cpu, method)(targets[:count], details=True)
            expected_routes = expected_routes.route
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(routes, expected_routes)


# ----------------------------------------------------------------------------
# The soft exchange between sector passes is the exact extrinsic (cavity) message
# ----------------------------------------------------------------------------


# Detectors 0-3, 8, 9, 12 are X (sector 0), 4-7, 10, 11 Z (sector 1); D12 has no parent. Every detector has
# at most two parents and parents 10 and 11 share the X projection {D9}, a two-member group.
PARENTS = [[0], [0, 1], [1, 4], [4, 5], [5, 2, 8], [2, 3], [3, 6], [6, 7], [7], [8, 10], [10, 9], [9, 11], [11]]
PARTITION = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0]
H = np.zeros((len(PARTITION), len(PARENTS)), dtype=np.uint8)
for column, detectors in enumerate(PARENTS):
    H[detectors, column] = 1
CONFIGURATIONS = all_syndromes(len(PARENTS))
SYNDROMES = CONFIGURATIONS @ H.T % 2
# Sign agreement is asserted where the reference magnitude exceeds the format's bound: float32 rounding, or
# half an integer step for each of the 13 parent priors rounded along a tree path (i16 Q9.6, i8 Q4.3; the
# i8 ceiling of 15.875 can clip a long agreeing chain, which the 8 x 32 shots here never turn into a flip).
BOUNDS = {"f32": (None, 1e-3), "i16": (6, 13 * 2.0**-7), "i8": (3, 13 * 2.0**-4)}


def references(p, syndrome):
    """Exact marginal and min-marginal LLRs (log P(0)/P(1)) of every parent given the syndrome."""
    cost = CONFIGURATIONS @ np.log((1 - p) / p)
    match = (SYNDROMES[:, :-1] == syndrome[:-1]).all(axis=1)
    bits, cost = CONFIGURATIONS[match], cost[match]
    weight = np.exp(cost.min() - cost)[:, None]
    exact = np.log((weight * (1 - bits)).sum(axis=0) / (weight * bits).sum(axis=0))
    minimum = [np.where(bits == value, cost[:, None], np.inf).min(axis=0) for value in (0, 1)]
    return exact, minimum[1] - minimum[0]


@pytest.mark.parametrize("precision", list(BOUNDS))
@pytest.mark.parametrize("interface", ["exact", "minsum"])
@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_soft_exchange_converges_to_the_exact_tree_marginals(backend, interface, precision):
    stim = pytest.importorskip("stim")
    options = dict(passes=9, iterations_per_pass=[8] * 9, local_check_interval=0, repair=None, layered=False, ensemble_size=1,
                   interface_rule=interface, precision=precision)
    bits, bound = BOUNDS[precision]
    if bits is not None:
        options["fractional_bits"] = bits
    if backend == "cuda":
        skip_without_cuda()
    asserted = compared = against_prior = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        p = rng.uniform(0.1, 0.45, len(PARENTS))
        dem = "\n".join(f"error({q}) " + " ".join(f"D{d}" for d in detectors)
                        for q, detectors in zip(p, PARENTS)) + "\ndetector D12"
        model = SectorModel.from_dem(stim.DetectorErrorModel(dem), partition=PARTITION)
        shots = np.ones((32, len(PARTITION)), dtype=np.uint8)
        shots[:, :-1] = rng.integers(0, 2, (32, len(PARTITION) - 1))
        decoder = SectorDecoder(model, backend=backend, **options)
        physical, routes = decoder.batch_decode_correction(shots, details=True)
        routes = routes.route
        assert (np.asarray(routes) == SECTOR_ROUTES.index("unresolved")).all()
        if backend == "scalar":
            assert decoder.counters["passes_run"] == 9 * len(shots)
        for syndrome, decided in zip(shots, np.asarray(physical)):
            reference = references(p, syndrome)[interface == "minsum"]
            resolved = np.abs(reference) > bound
            np.testing.assert_array_equal(decided[resolved], (reference[resolved] < 0).astype(np.uint8))
            asserted += int(resolved.sum())
            compared += resolved.size
            against_prior += int((reference[resolved] < 0).sum())
    # Every prior favours 0, so a publication of priors alone fails the asserted ones.
    assert 2 * asserted > compared and against_prior > 0
