"""Independent small-graph colouring and exact-order contracts."""
import numpy as np
import pytest
import ldpc
from ldpc.utils import colouring
from ldpc.schedules import AxisScheduleSpec
from _circuits import format_model, four_detector_model
from _helpers import dense_pcm, ensemble_native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, SectorDecoder

STRATEGIES = ('Dsatur', 'WeightAscending')


def graph():
    return ldpc.PCM(6, 7, [0, 3, 5, 7, 9, 11, 11], [4, 0, 2, 1, 3, 2, 3, 4, 5, 5, 0])


def supports(pcm, axis):
    rows = [set(pcm.csr_ind[pcm.csr_ptr[i]:pcm.csr_ptr[i + 1]]) for i in range(pcm.check_count)]
    if axis == 'vertical':
        rows = [{i for i, row in enumerate(rows) if j in row} for j in range(pcm.bit_count)]
    return rows


def conflicts(pcm, axis):
    units = supports(pcm, axis)
    return [{j for j, right in enumerate(units) if i != j and left & right}
            for i, left in enumerate(units)]


def reference(pcm, axis, strategy):
    # Materialise only tiny test conflict graphs. Production
    # works on incidence and does not use these pair sets or Python ordering.
    assert strategy == 'WeightAscending'  # DSATUR is pinned by its frozen layers
    edges = conflicts(pcm, axis)
    n = len(edges)
    weight = [len(unit) for unit in supports(pcm, axis)]
    order = sorted(range(n), key=lambda i: (weight[i], i))
    assigned = {}
    for unit in order:
        used = {assigned[j] for j in edges[unit] if j in assigned}
        color = 0
        while color in used:
            color += 1
        assigned[unit] = color
    # Classes in creation order, each in visiting order.
    return tuple(tuple(i for i in order if assigned[i] == c) for c in range(len(set(assigned.values()))))


@pytest.mark.parametrize('axis', ['horizontal', 'vertical'])
@pytest.mark.parametrize('strategy', STRATEGIES)
def test_literal_order_conflicts_and_prefix(axis, strategy):
    pcm = graph()
    layers = colouring(pcm, axis=axis, strategy=strategy)
    if strategy != 'Dsatur':
        assert layers == reference(pcm, axis, strategy)
    else:
        assert layers == (((0, 1, 5), (2, 3), (4,)) if axis == 'horizontal'
                          else ((0, 3, 6), (1, 2, 5), (4,)))  # the frozen default
    edges = conflicts(pcm, axis)
    assert sorted(i for layer in layers for i in layer) == list(range(len(edges)))
    for layer in layers:
        assert all(not edges[i].intersection(layer) for i in layer)
    kwargs = dict(seed=17, axis=axis, layered=True, colouring=strategy)
    cohort = AxisScheduleSpec.generated(pcm, count=7, **kwargs)
    assert cohort[:3] == AxisScheduleSpec.generated(pcm, count=3, **kwargs)
    assert cohort == AxisScheduleSpec.generated(pcm, count=7, **kwargs)
    for schedule in cohort:
        position = {u: p for p, u in enumerate(schedule.order)}
        wave = {u: w for w, group in enumerate(schedule.waves) for u in group}
        for i, adjacent in enumerate(edges):
            for j in adjacent:
                assert (position[i] < position[j]) == (wave[i] < wave[j])
        assert schedule.provenance_fingerprint == schedule.inspect()['provenance_fingerprint']
    native, count = ensemble_native.generate_layered_members(pcm, ensemble_size=2, seed=17,
        axis=getattr(ensemble_native.SerialEnsembleAxis, 'HorizontalChecks' if axis == 'horizontal' else 'VerticalBits'),
        colouring=getattr(ensemble_native.SerialEnsembleColouring, strategy))
    assert count == len(layers)
    # Both visit whole colour blocks: the ensemble's member zero in canonical order, the path generator's
    # path zero in its lead block order, and its path one the same blocks backwards.
    of = {u: k for k, layer in enumerate(layers) for u in layer}

    def blocks(order):
        seq = [of[u] for u in order]
        return [k for i, k in enumerate(seq) if i == 0 or seq[i - 1] != k]
    assert blocks(native[0].order) == list(range(len(layers)))
    assert sorted(blocks(cohort[0].order)) == list(range(len(layers)))
    assert blocks(cohort[1].order) == blocks(cohort[0].order)[::-1]
    more, _ = ensemble_native.generate_layered_members(pcm, ensemble_size=3, seed=17,
        axis=getattr(ensemble_native.SerialEnsembleAxis, 'HorizontalChecks' if axis == 'horizontal' else 'VerticalBits'),
        colouring=getattr(ensemble_native.SerialEnsembleColouring, strategy))
    assert [m.order for m in native] == [m.order for m in more[:2]]


def test_effective_identity_does_not_count_seed_provenance():
    pcm = ldpc.PCM(8, 8, [0] * 9, [])
    a = AxisScheduleSpec.generated(pcm, count=4, seed=1, layered=True)
    b = AxisScheduleSpec.generated(pcm, count=4, seed=2, layered=True)
    assert len({s.fingerprint for s in a + b}) == 1
    assert a[0].provenance_fingerprint != b[0].provenance_fingerprint
    assert a[0].waves == (tuple(range(8)),)


@pytest.mark.parametrize('axis', ['horizontal', 'vertical'])
@pytest.mark.parametrize('colours', [None, *STRATEGIES])
def test_a_generated_schedule_is_the_order_of_a_path(colours, axis):
    model, layered = format_model("surface_d3"), colours is not None
    decoder = SectorDecoder(model, ensemble_size=3, seed=17, axes=axis, layered=layered,
                            **({"_layered_colouring": colours} if layered else {}))
    for sector in (0, 1):
        specs = AxisScheduleSpec.generated(model._sector_matrix(sector, rewritten=True, format="pcm"), count=3, seed=17,
                                           axis=axis, stream=sector, layered=layered, colouring=colours or "Dsatur")
        assert [spec.order for spec in specs] == [tuple(decoder.path_order(path, sector)) for path in range(3)]
    assert 'colouring_seed' not in decoder.explain()["options"]


@pytest.mark.parametrize('kwargs', [{'strategy': 'bad'}, {'strategy': 'SeededGreedy'}])
def test_invalid_python_controls(kwargs):
    with pytest.raises((TypeError, ValueError)):
        colouring(graph(), **kwargs)


def test_generation_conflicts_and_options():
    strategy = ensemble_native.SerialEnsembleColouring.WeightAscending
    for cls in (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder):
        owner = cls(graph(), channel_probs=[.1]*7, ensemble_size=2, layered=True,
                    _layered_colouring=strategy, max_iterations=3)
        assert owner._layered_colouring == strategy
        with pytest.raises((TypeError, ValueError, RuntimeError), match='colouring'):
            cls(graph(), channel_probs=[.1]*7, ensemble_size=2, layered=False,
                _layered_colouring=strategy, max_iterations=3)
    with pytest.raises((ValueError, RuntimeError), match='conflict'):
        ensemble_native.layered_layer_count(graph(), layers=[[0,1,2,3,4,5]], colouring=strategy)
    from ldpc.sinter_decoder import SinterDecoder
    adapter = SinterDecoder(ldpc.Vibe, method='full', ensemble_size=2, layered=True, max_iterations=3,
                            _layered_colouring='WeightAscending')
    assert 'colouring_seed' not in adapter.configuration()
    assert adapter.configuration()['_layered_colouring'] == 'WeightAscending'


@pytest.mark.parametrize('axis', ['horizontal', 'vertical'])
@pytest.mark.parametrize('strategy', STRATEGIES)
def test_cuda_generated_cohorts_match_explicit(axis, strategy):
    if 'cuda' not in ldpc._decoder_support_matrix()['BpDecoder']:
        pytest.skip('optional CUDA build disabled')
    pcm = graph()
    enum = getattr(ensemble_native.SerialEnsembleColouring, strategy)
    native_axis = getattr(ensemble_native.SerialEnsembleAxis,
        'HorizontalChecks' if axis == 'horizontal' else 'VerticalBits')
    members, _ = ensemble_native.generate_layered_members(pcm, ensemble_size=3, seed=17,
        axis=native_axis, colouring=enum)
    common = dict(channel_probs=[.1]*7, max_iterations=4, backend='cuda',
                  logical_observables=ldpc.PCM(1,7,[0,3],[0,3,6]))
    for cls in (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder):
        generated = cls(pcm, **common, ensemble_size=3, axes=[native_axis], seed=17,
                        layered=True, _layered_colouring=enum)
        explicit = cls(pcm, **common, members=members)
        assert [m.order for m in generated.members] == [m.order for m in members]
        assert generated._layered_colouring == enum
        errors = ((np.arange(33)[:,None] >> np.arange(7)) & 1).astype(np.uint8)
        targets = errors @ dense_pcm(pcm).T % 2
        for actual, expected in zip(generated.batch_decode(targets), explicit.batch_decode(targets)):
            np.testing.assert_array_equal(actual, expected)
        if strategy == 'Dsatur':
            continue  # naming the default colouring is omitting it
        for bad in (dict(members=members, _layered_colouring=enum),
                    dict(layered=False, _layered_colouring=enum),
                    dict(layered=True, layers=[[0,1,2,3,4,5]], _layered_colouring=enum)):
            with pytest.raises((ValueError, RuntimeError), match='colouring'):
                cls(pcm, **common, **bad)


VERTICAL = ensemble_native.SerialEnsembleAxis.VerticalBits
HORIZONTAL = ensemble_native.SerialEnsembleAxis.HorizontalChecks
COLOURING = ensemble_native.SerialEnsembleColouring


def flat(groups):
    return [unit for group in groups for unit in group]


def decoder(schedule, **options):
    return ldpc.BpDecoder(graph(), channel_probs=[.1] * 7, max_iterations=3, schedule=schedule, backend='scalar', **options)


def lone_member(**options):
    return EnsembleBpDecoder(graph(), channel_probs=[.1] * 7, max_iterations=3, ensemble_size=1, axes=[VERTICAL],
                             layered=True, **options).members[0].order


def cohort(axis, count, **options):
    return [m.order for m in ensemble_native.generate_layered_members(graph(), ensemble_size=count, seed=17, axis=axis, **options)[0]]


def test_auto_colours_a_single_vertical_path_by_weight():
    by_weight = flat(reference(graph(), 'vertical', 'WeightAscending'))
    assert by_weight != flat(colouring(graph(), axis='vertical'))  # the fixture tells the two orders apart
    assert list(decoder('SerialVerticalBitwise', layered=True).serial_schedule_order) == by_weight
    assert cohort(VERTICAL, 1) == [by_weight] and lone_member() == by_weight


def test_auto_keeps_dsatur_for_horizontal_iterations_and_multi_member_cohorts():
    for axis in ('horizontal', 'vertical'):  # weight order differs from DSATUR on both axes, so a leak shows
        assert flat(reference(graph(), axis, 'WeightAscending')) != flat(colouring(graph(), axis=axis))
    assert list(decoder('SerialHorizontalCheckwise', layered=True).serial_schedule_order) == flat(colouring(graph(), axis='horizontal'))
    for axis, counts in ((HORIZONTAL, (1, 2, 3)), (VERTICAL, (2, 3))):
        for count in counts:
            assert cohort(axis, count) == cohort(axis, count, colouring=COLOURING.Dsatur)


def test_auto_keeps_dsatur_for_the_helpers_and_the_sector_path_orders():
    for axis in ('horizontal', 'vertical'):
        assert colouring(graph(), axis=axis) == colouring(graph(), axis=axis, strategy='Dsatur')
        paths = [AxisScheduleSpec.generated(graph(), count=3, seed=17, axis=axis, layered=True, **named)
                 for named in ({}, dict(colouring='Dsatur'))]
        assert [s.order for s in paths[0]] == [s.order for s in paths[1]]
    assert ensemble_native.layered_layer_count(graph(), axis=VERTICAL) == len(colouring(graph(), axis='vertical'))


def test_explicit_dsatur_reproduces_the_previous_single_vertical_order():
    previous = flat(colouring(graph(), axis='vertical', strategy='Dsatur'))
    assert cohort(VERTICAL, 1, colouring=COLOURING.Dsatur) == [previous]
    assert lone_member(_layered_colouring=COLOURING.Dsatur) == previous
    cover = [list(group) for group in colouring(graph(), axis='vertical')]  # the direct decoder has no keyword: layers= does it
    assert list(decoder('SerialVerticalBitwise', layers=cover).serial_schedule_order) == previous


def test_a_named_dsatur_stays_accepted_where_any_other_named_strategy_is_refused():
    cover = [list(group) for group in colouring(graph(), axis='vertical')]
    shapes = [lambda s: cohort(VERTICAL, 2, colouring=s, layers=cover),
              lambda s: AxisScheduleSpec.generated(graph(), count=2, seed=1, layered=False, colouring=s.name),
              lambda s: SectorDecoder(four_detector_model([1, 0, 1, 0]), backend='scalar', layered=False,
                                      _layered_colouring=s.name)]
    for extra in (dict(ensemble_size=2, layered=False), dict(ensemble_size=2, axes=[VERTICAL], layered=True, layers=cover),
                  dict(members=[ensemble_native.SerialEnsembleMember(HORIZONTAL, list(range(6)))])):
        shapes.append(lambda s, extra=extra: EnsembleBpDecoder(
            graph(), channel_probs=[.1] * 7, max_iterations=3, _layered_colouring=s, **extra))
    for build in shapes:
        build(COLOURING.Dsatur)  # accepted alongside non-layered shapes
        with pytest.raises((ValueError, RuntimeError)):  # any other strategy names a colouring
            build(COLOURING.WeightAscending)


def test_weight_ascending_refuses_layer_balance():
    with pytest.raises((ValueError, RuntimeError), match='WeightAscending'):
        colouring(graph(), strategy='WeightAscending', balance='nodes')


@pytest.mark.parametrize('backend', ['auto', 'cuda'])
def test_layered_colouring_by_name_is_the_enum(backend):
    if backend == 'cuda' and 'cuda' not in ldpc._decoder_support_matrix()['BpDecoder']:
        pytest.skip('optional CUDA build disabled')
    common = dict(channel_probs=[.1] * 7, ensemble_size=2, layered=True,
                  max_iterations=3, backend=backend)
    for cls in (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder):
        named = cls(graph(), _layered_colouring='WeightAscending', **common)
        enum = cls(graph(), _layered_colouring=COLOURING.WeightAscending, **common)
        assert named._layered_colouring == COLOURING.WeightAscending
        assert [m.order for m in named.members] == [m.order for m in enum.members]
        with pytest.raises(ValueError, match="layered_colouring must name a SerialEnsembleColouring"):
            cls(graph(), _layered_colouring='Nonsense', **common)


def test_colouring_seed_is_no_keyword():
    with pytest.raises(TypeError, match="^EnsembleBpDecoder\\(\\) got an unexpected keyword 'colouring_seed'$"):
        EnsembleBpDecoder(graph(), channel_probs=[.1] * 7, ensemble_size=2, layered=True, colouring_seed=1,
                          max_iterations=3)
    with pytest.raises(TypeError, match="colouring_seed"):
        colouring(graph(), colouring_seed=1)
