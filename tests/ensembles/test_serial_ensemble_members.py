"""How an ensemble makes its members, which of them count as different schedules, and when it warns.

A member is an axis and an order of its rows or columns. Two orders that differ only by exchanging units without a common
neighbour are one schedule. ``docs/options.md`` has the rules.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

import ldpc
from _circuits import bb144_dem_pcm
from _helpers import (
    batch_info, dsatur_layers, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    hamming74_pcm, layered_pcm, nested_member_pcm, row_weight_four_pcm, syndrome_for, wave_decomposition)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
DSATUR = native.SerialEnsembleColouring.Dsatur
MATRIX = row_weight_four_pcm()
TWO_DISJOINT_ROWS = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)

every_class = pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))
each_axis = pytest.mark.parametrize("axis", (H, V), ids=("horizontal", "vertical"))


def _build(cls=EnsembleBpDecoder, pcm=MATRIX, **options):
    return cls(pcm, **dict(channel_probs=0.05, max_iterations=3) | options)


def _orders(decoder):
    return [(member.axis, tuple(member.order)) for member in decoder.members]


def _waves(pcm, member):
    """The order's normal form, which is the same for two orders of one schedule."""
    waves = wave_decomposition(pcm, member.order, horizontal=member.axis == H)
    return member.axis, tuple(tuple(sorted(wave)) for wave in waves)


def _layer_sequence(order, layers):
    """The layers that an order runs through, one whole layer after the other."""
    sequence, position = [], 0
    while position < len(order):
        layer = next(index for index, units in enumerate(layers) if list(order[position:position + len(units)]) ==
                     list(units))
        sequence.append(layer)
        position += len(layers[layer])
    return tuple(sequence)


# ---------------------------------------------------------------------------
# The orders
# ---------------------------------------------------------------------------


@every_class
def test_a_seed_gives_these_orders_and_fingerprints(cls):
    """Recorded, because a published result names its members by the seed."""
    decoder = _build(cls, hamming74_pcm(), ensemble_size=4, axes=[V], seed=0xA55A)
    assert [member.order for member in decoder.members] == [
        [0, 1, 2, 3, 4, 5, 6], [1, 4, 0, 5, 6, 2, 3], [2, 5, 1, 4, 0, 6, 3], [6, 1, 3, 2, 4, 0, 5]]
    assert [(value.low, value.high) for value in decoder._fingerprints] == [
        (17014912648260067037, 345140317733842007), (6781078839276988286, 6421696857162246436),
        (9622795160050965076, 15613427969526458799), (12142113296640610719, 7252421598872281362)]


@pytest.mark.parametrize("axes, layered", (([H], False), ([V], False), ([H, V] * 4, False), ([H], True), ([V], True)),
                         ids=("horizontal", "vertical", "both", "layered horizontal", "layered vertical"))
def test_members_are_different_permutations_and_the_seed_draws_all_but_the_first(axes, layered):
    """Sets of 1, 2 and 4 are the first members of the set of 8, and decoding leaves them as they are. A layered member runs
    through whole layers, each in ascending order; the layers are those of an independent colouring."""
    options = dict(layered=layered, axes=axes, seed=24301)
    if layered:
        options.update(_layered_colouring=DSATUR)  # 'Auto' colours a single vertical member by the weights of its bits
    decoder = _build(**options, ensemble_size=8)
    orders = _orders(decoder)
    assert [axis for axis, _order in orders] == (axes * 8)[:8]
    layers = {axis: dsatur_layers(MATRIX, horizontal=axis == H) for axis in axes}
    for axis, order in orders:
        assert sorted(order) == list(range(MATRIX.shape[axis == V]))
        if layered:
            assert sorted(_layer_sequence(order, layers[axis])) == list(range(len(layers[axis])))
    assert len(set(orders)) == decoder._distinct_member_orders == decoder._effective_distinct_schedules == 8
    assert len({(value.low, value.high) for value in decoder._fingerprints}) == 8
    for count in (1, 2, 4):
        assert _orders(_build(**options | dict(axes=axes[:count]), ensemble_size=count)) == orders[:count]
    other = _orders(_build(**options | dict(seed=24302), ensemble_size=8))
    assert other[0] == orders[0] and other != orders
    if not layered:
        assert orders[0][1] == tuple(range(MATRIX.shape[axes[0] == V]))
    decoder.batch_decode(np.eye(len(MATRIX), dtype=np.uint8), num_threads=2)
    assert _orders(decoder) == orders


@every_class
def test_layered_members_are_those_of_the_generator(cls):
    """An explicit list stands in for a drawn one and names neither seed nor layers."""
    generated, layer_count = native.generate_layered_members(MATRIX, ensemble_size=4, seed=13, axis=H, colouring=DSATUR)
    assert layer_count == native.layered_layer_count(MATRIX, axis=H) == len(dsatur_layers(MATRIX))
    drawn, listed = _build(cls, layered=True, ensemble_size=4, seed=13), _build(cls, members=generated)
    assert _orders(drawn) == _orders(listed)
    assert (drawn.layered, drawn.seed, drawn._layered_colouring) == (True, 13, native.SerialEnsembleColouring.Auto)
    assert (listed.layered, listed.seed) == (False, 0)
    assert _build(cls).layered is False


@each_axis
def test_the_caller_s_layers_are_permuted_whole(axis):
    """A single path runs through them as given."""
    layers = list(reversed(dsatur_layers(MATRIX, horizontal=axis == H)))
    decoder = _build(ensemble_size=4, axes=[axis], layers=layers)
    assert decoder.layered is True
    sequences = [_layer_sequence(member.order, layers) for member in decoder.members]
    assert sequences[0] == tuple(range(len(layers)))
    assert len(set(sequences)) == 4 and all(sorted(sequence) == list(sequences[0]) for sequence in sequences)
    schedule = ldpc.BpSchedule.SerialHorizontalCheckwise if axis == H else ldpc.BpSchedule.SerialVerticalBitwise
    single = ldpc.BpDecoder(MATRIX, channel_probs=0.05, schedule=schedule, layers=layers)
    assert single.serial_schedule_order == [unit for units in layers for unit in units]


@pytest.mark.parametrize("pcm", (layered_pcm(), hamming74_pcm(), nested_member_pcm()), ids=("layered", "hamming", "nested"))
@each_axis
def test_the_layer_count_is_an_independent_colouring_s(pcm, axis):
    assert native.layered_layer_count(pcm, axis=axis) == len(dsatur_layers(pcm, horizontal=axis == H))


def test_the_colouring_of_bb144_walks_the_edges():
    """1728 rows of 69984 bits have 31 layers; the product of the matrix with its transpose would take about 42 GB."""
    pcm, _probs, shape = bb144_dem_pcm()
    assert shape == (1728, 69984)
    members, layers = native.generate_layered_members(pcm, ensemble_size=8, seed=24301)
    assert (len(members), layers) == (8, 31)


# ---------------------------------------------------------------------------
# Small spaces of orders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", (0, 1, 7, 0xA55A))
def test_random_members_use_up_a_small_space(seed):
    decoder = _build(pcm=np.eye(3, dtype=np.uint8), ensemble_size=6, axes=[H], seed=seed)
    assert {order for _axis, order in _orders(decoder)} == set(itertools.permutations(range(3)))


def test_more_members_than_orders_are_refused_with_both_counts():
    with pytest.raises(ValueError, match=r"ensemble_size 7 asks for 7 distinct serial schedules on the horizontal axis; "
                                         r"the model's 3 checks admit 6 \(3!\)"):
        _build(pcm=np.eye(3, dtype=np.uint8), ensemble_size=7, axes=[H])
    # Each two rows of the Hamming code share a column, so it has three layers.
    members, layers = native.generate_layered_members(hamming74_pcm(), ensemble_size=6, seed=7)
    assert (len({tuple(member.order) for member in members}), layers) == (6, 3)
    with pytest.raises(RuntimeError, match="exceeds the 6 distinct layer orders"):
        native.generate_layered_members(hamming74_pcm(), ensemble_size=7, seed=7)
    with pytest.raises(RuntimeError, match=r"ensemble_size must be in \[1, 128\]"):
        native.generate_layered_members(hamming74_pcm(), ensemble_size=129, seed=7)


# ---------------------------------------------------------------------------
# Equal schedules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pcm, axes, size, seed, distinct", [
    (hamming74_pcm(), [V], 64, 33, 63), (np.eye(3, dtype=np.uint8), [H], 6, 0, 1), (layered_pcm(), [H], 8, 24301, 8),
    (MATRIX[:4], [H, V], 8, 5, None)], ids=("hamming", "commuting", "layered", "both axes"))
def test_the_count_of_schedules_is_the_count_of_normal_forms(pcm, axes, size, seed, distinct):
    """The recorded orders that differ and mean one schedule give the same correction and posterior on every syndrome."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        decoder = _build(pcm=pcm, ensemble_size=size, axes=(axes * size)[:size], seed=seed)
    forms = [_waves(pcm, member) for member in decoder.members]
    assert decoder._distinct_member_orders == size and decoder._explicit_duplicate_count == 0
    assert decoder._effective_distinct_schedules == len(set(forms)) == (distinct or len(set(forms)))
    pairs = [(left, right) for left, right in itertools.combinations(range(size), 2) if forms[left] == forms[right]]
    for pair in pairs[:3]:
        twins = [_build(pcm=pcm, members=[decoder.members[member]], max_iterations=8) for member in pair]
        for syndrome in itertools.product((0, 1), repeat=min(len(pcm), 4)):
            row = np.array(syndrome + (0,) * (len(pcm) - len(syndrome)), dtype=np.uint8)
            published = [(twin.decode(row).tolist(), twin.iter, twin.last_posterior_llrs.tobytes()) for twin in twins]
            assert published[0] == published[1]


@each_axis
def test_the_units_of_a_wave_commute(axis):
    """Any order inside a wave gives the bytes of the given order, although it changes which of two equal magnitudes comes
    last. The waves in another order do not."""
    rng = np.random.default_rng(5)
    pcm = np.zeros((36, 72), dtype=np.uint8)
    for bit in range(72):
        pcm[rng.choice(36, 3, replace=False), bit] = 1
    given = rng.permutation(pcm.shape[axis == V]).tolist()
    waves = wave_decomposition(pcm, given, horizontal=axis == H)
    assert max(map(len, waves)) > 2 and len(waves) > 2
    syndromes = (rng.random((48, 72)) < 0.06).astype(np.uint8) @ pcm.T % 2

    def published(order):
        assert sorted(order) == sorted(given)
        decoder = _build(pcm=pcm, members=[native.SerialEnsembleMember(axis, order)], max_iterations=8)
        return [(decoder.decode(row).tolist(), decoder.iter, decoder.last_posterior_llrs.tobytes()) for row in syndromes]

    expected = published(given)
    for order in (waves, [wave[::-1] for wave in waves], [rng.permutation(wave).tolist() for wave in waves]):
        assert published([int(unit) for wave in order for unit in wave]) == expected
    assert published([int(unit) for wave in reversed(waves) for unit in wave]) != expected


def _both_orders(pcm, repeat=False):
    rows = list(range(len(pcm)))
    return [native.SerialEnsembleMember(H, rows), native.SerialEnsembleMember(H, rows if repeat else rows[::-1])]


@every_class
@pytest.mark.parametrize("options, warning, duplicates", [
    (dict(pcm=hamming74_pcm(), members=_both_orders(hamming74_pcm(), repeat=True)), "duplicate schedule", 1),
    (dict(pcm=TWO_DISJOINT_ROWS, members=_both_orders(TWO_DISJOINT_ROWS)),
     "only 1 distinct schedule", 0),
    (dict(pcm=TWO_DISJOINT_ROWS, ensemble_size=2, seed=3), "only 1 distinct schedule", 0),
    (dict(pcm=hamming74_pcm(), ensemble_size=1), None, 0), (dict(pcm=hamming74_pcm(), ensemble_size=4, seed=17), None, 0)],
    ids=("repeated", "reversed", "drawn", "one", "four"))
def test_equal_schedules_warn_once(cls, options, warning, duplicates):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decoder = _build(cls, **options)
    messages = [str(entry.message) for entry in caught]
    assert len(messages) == (warning is not None)
    assert all(warning in message for message in messages)
    assert decoder._explicit_duplicate_count == duplicates
    assert decoder._effective_distinct_schedules == (1 if warning else decoder.ensemble_size)


@every_class
def test_required_diversity_refuses_equal_schedules_and_reads_back(cls):
    """The axis is part of a schedule: the same order on the other axis is another one."""
    strict = dict(pcm=np.eye(4, dtype=np.uint8), _require_schedule_diversity=True)
    with pytest.raises(RuntimeError, match="effective_distinct_schedules=1, ensemble_size=4"):
        _build(cls, **strict, ensemble_size=4, seed=13)
    across = [native.SerialEnsembleMember(axis, [0, 1, 2, 3]) for axis in (H, V)]
    with pytest.raises(RuntimeError, match="effective_distinct_schedules=2, ensemble_size=3"):
        _build(cls, **strict, members=[*across, native.SerialEnsembleMember(H, [3, 2, 1, 0])])
    for decoder in (_build(cls, **strict, members=across), _build(cls, layered=True, ensemble_size=4,
                                                                  _require_schedule_diversity=True)):
        assert decoder._require_schedule_diversity is True
        assert decoder._effective_distinct_schedules == decoder.ensemble_size


@each_axis
def test_more_members_lose_no_proof(axis):
    """On every syndrome of a small code, for the first 1, 4 and 8 members of one set."""
    pcm = nested_member_pcm()
    syndromes = np.unique(syndrome_for(list(itertools.product((0, 1), repeat=pcm.shape[1])), pcm), axis=0)
    proved = [np.asarray(batch_info(_build(pcm=pcm, ensemble_size=count, axes=[axis], seed=24301), syndromes, 1)[2],
                         dtype=bool)
              for count in (1, 4, 8)]
    assert not (proved[0] & ~proved[1]).any() and not (proved[1] & ~proved[2]).any()
    assert proved[0].sum() < proved[2].sum()


# ---------------------------------------------------------------------------
# The keywords
# ---------------------------------------------------------------------------


@every_class
@pytest.mark.parametrize("beside", (dict(layered=True), dict(seed=13), dict(seed=0), dict(ensemble_size=1)), ids=str)
def test_a_list_of_members_takes_no_word_on_how_to_draw_them(cls, beside):
    members, _layers = native.generate_layered_members(MATRIX, ensemble_size=4, seed=13)
    with pytest.raises(ValueError) as error:
        _build(cls, members=members, **beside)
    assert str(error.value) == ("explicit members cannot be combined with ensemble_size, axes, seed, schedule, a layered request, "
                                "or layers")


@every_class
def test_layered_members_need_one_axis(cls):
    with pytest.raises(ValueError, match="a layered cohort colours one conflict graph, so it needs a uniform axis"):
        _build(cls, layered=True, ensemble_size=2, axes=[H, V])


@every_class
def test_the_axes_are_a_list_or_one_axis_and_a_count(cls):
    """A list that repeats one axis is that axis and the count of members; a list of both draws random members. An array is
    read as its list."""
    listed = _build(cls, seed=13, layered=True, axes=[H] * 4)
    assert (listed.ensemble_size, listed.layered) == (4, True)
    assert _orders(listed) == _orders(_build(cls, seed=13, layered=True, axes=[H], ensemble_size=4))
    with pytest.raises(RuntimeError, match="axes must contain one entry or one entry per member"):
        _build(cls, seed=13, axes=[H] * 5, ensemble_size=4)
    axes = [H, H, V, V]
    both = _build(cls, seed=13, ensemble_size=4, axes=axes)
    assert both.layered is False and [axis for axis, _order in _orders(both)] == axes
    for same in (dict(layered=False, axes=axes), dict(axes=np.array(axes, dtype=object))):
        assert _orders(_build(cls, seed=13, ensemble_size=4, **same)) == _orders(both)


@pytest.mark.parametrize("axes", ["vertical", V, "mixed", 1, [1], pytest.param({H, V}, id="set"),
                                  pytest.param({H: 0, V: 1}, id="dict")])
def test_axes_are_a_sequence_of_axes(axes):
    with pytest.raises(ValueError, match=r"axes must be a sequence of axis strings \('horizontal', 'vertical'\)"):
        _build(ensemble_size=2, axes=axes)
