"""The sector recipe's halves: ``Vibe`` where the observables sit on both sectors, each of them on one.

The reference is two calls of ``Vibe``, each on the same mechanisms with one sector's observables, at the half's path
count: their predictions XOR to the decoder's, the later of their routes is the shot's, and it converged where both did.
"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

import ldpc
import ldpc.sector
from _circuits import both_sides_dem
from _helpers import (
    cuda_unavailable, is_unavailable_isa_refusal, omp_thread_limit, resolved_team_width)
from ldpc import recommended

stim = pytest.importorskip("stim")

pytestmark = [pytest.mark.filterwarnings("ignore::ldpc.recommended.RefinementWarning"),
              pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning"),
              pytest.mark.filterwarnings("ignore::ldpc.PathOversubscriptionWarning")]

SMALLEST = 5  #: the fewest paths the recipe deals to halves


def _half_dem(dem, kept):
    """``dem`` with the observables in ``kept`` alone, every index kept."""
    half = stim.DetectorErrorModel()
    for item in dem.flattened():
        if item.type == "error":
            half.append("error", item.args_copy(), [target for target in item.targets_copy()
                                                    if not target.is_logical_observable_id() or target.val in kept])
        elif item.type == "detector":
            half.append(item)
    for observable in range(dem.num_observables):
        half.append("logical_observable", [], [stim.target_logical_observable_id(observable)])
    return half


def _shots(dem, count, seed=20261219):
    return np.ascontiguousarray(dem.compile_sampler(seed=seed).sample(count)[0], np.uint8)


def _halves(decoder):
    return decoder.explain().get("halves")


def _stock(dem, paths, **keywords):
    return [ldpc.Vibe(_half_dem(dem, {side}), ensemble_size=count, **keywords)
            for side, count in ((0, (paths + 1) // 2), (1, paths // 2))]


def _reference(dem, paths, shots, **keywords):
    """The rows, routes and flags of the two calls."""
    (a, first), (b, second) = (half.batch_decode(shots, num_threads=1, details=True)
                               for half in _stock(dem, paths, **keywords))
    return np.asarray(a) ^ np.asarray(b), np.maximum(first.route, second.route), first.converged & second.converged


@pytest.mark.parametrize("backend", ["auto", "scalar", "avx2", "avx512"])
@pytest.mark.parametrize("keywords", [{}, dict(precision="f32"), dict(precision="i8", min_sum_normalization=0.8), dict(repair=None),
                                      dict(repair="osd", iterations_per_pass=[2, 4, 8]), dict(refinement=0, seed=7)], ids=str)
def test_the_predictions_routes_and_flags_are_those_of_the_two_calls(keywords, backend):
    """One shot at every team width, an explicit batch and the automatic one, at even, odd and large path counts."""
    dem = both_sides_dem(1.2e-2)
    shots = _shots(dem, 160)
    for paths in (SMALLEST, 7, 8, 16):
        try:
            rows, routes, converged = _reference(dem, paths, shots, backend=backend, **keywords)
        except (ValueError, RuntimeError) as error:
            if not is_unavailable_isa_refusal(str(error)):
                raise
            pytest.skip(str(error))
        decoder = ldpc.Vibe(dem, ensemble_size=paths, backend=backend, **keywords)
        assert [half["paths"] for half in _halves(decoder)] == [(paths + 1) // 2, paths // 2]
        assert len(set(routes.tolist())) > 1 and rows.any()  # the shots reach more than one route and flip observables
        for threads in (1, 4, 0):
            got, details = decoder.batch_decode(shots, num_threads=threads, details=True)
            np.testing.assert_array_equal(got, rows)
            np.testing.assert_array_equal(details.route, routes)
            np.testing.assert_array_equal(details.converged, converged)
            assert decoder.counters["shots"] == len(shots)
        small, details = decoder.batch_decode(shots[:6], details=True)
        np.testing.assert_array_equal(small, rows[:6])
        np.testing.assert_array_equal(details.route, routes[:6])
        for threads in (1, 2, 3, 4, 8):
            for index in range(0, 160, 10):
                np.testing.assert_array_equal(decoder.decode(shots[index], num_threads=threads), rows[index])
                result = decoder.last_result
                assert ldpc.sector.SECTOR_ROUTES[routes[index]] == result["route"] and result["valid"] == converged[index]


def test_a_shot_converged_only_where_both_halves_proved():
    """With no repair and one iteration a pass many shots are proved by one half alone; none of those converged."""
    dem = both_sides_dem(3e-2)
    shots = _shots(dem, 400)
    flags = [half.batch_decode(shots, details=True)[1].converged for half in _stock(dem, 8, repair=None)]
    assert (flags[0] & ~flags[1]).any() and (flags[1] & ~flags[0]).any() and (flags[0] & flags[1]).any()
    details = ldpc.Vibe(dem, repair=None).batch_decode(shots, details=True)[1]
    np.testing.assert_array_equal(details.converged, flags[0] & flags[1])


@pytest.mark.parametrize("kept", [{0, 1}, {0}], ids=["halves", "one sector"])
def test_a_shot_whose_sectors_have_no_common_correction_counts_as_unresolved(kept):
    """Where nearly every fault flips both sectors, some solutions of the two do not join."""
    dem = _half_dem(both_sides_dem(6e-2, pure_y=True), kept)
    shots, decoder = _shots(dem, 300), ldpc.Vibe(dem)
    assert bool(_halves(decoder)) == (len(kept) == 2)
    for threads in (1, 2):
        converged = decoder.batch_decode_correction(shots, num_threads=threads, details=True)[1].converged
        assert 0 < converged.sum() < len(shots) and decoder.counters["unresolved"] == (~converged).sum()
    for shot, joined in zip(shots[:40], converged):
        decoder.decode_correction(shot)
        assert decoder.converged == joined == (decoder.counters["unresolved"] == 0)


def test_one_shot_runs_both_halves_on_one_team_and_every_result_reads_both():
    """At one worker a path the two halves' paths run at once, and the results are those of the two calls. The read-backs
    hold both halves' work, one shot: on one worker, since on a team the paths a settled shot starts depend on which
    paths end first."""
    dem = both_sides_dem(1.2e-2)
    shots = _shots(dem, 40)
    decoder, stock = ldpc.Vibe(dem), _stock(dem, 8)
    widest = 0
    for shot in shots[shots.any(axis=1)]:
        for threads in (1, 8):
            decoder.decode(shot, num_threads=threads)
            for half in stock:
                half.decode(shot, num_threads=threads)
            counters, result = decoder.counters, decoder.last_result
            assert counters["shots"] == 1
            for key in ("paths_started", "passes_run", "candidates_proven") if threads == 1 else ():
                assert counters[key] == sum(half.counters[key] for half in stock), key
            for key in ("cost", "path", "cycle"):
                assert result[key] == tuple(half.last_result[key] for half in stock), (key, threads)
        widest = max(widest, counters["workers_used"])
    capacity = decoder.explain()["path_capacity"]["available"]
    assert widest == 8 or min(capacity, resolved_team_width(8), omp_thread_limit()) < 8


#: The keywords beside which the recipe deals its paths to halves, and some that keep the joint form.
_HALVES = [{}, dict(ensemble_size=SMALLEST), dict(ensemble_size=12), dict(seed=3), dict(precision="f64"),
           dict(precision="i8", fractional_bits="auto"), dict(precision="i16", fractional_bits=5), dict(repair="osd"),
           dict(repair=None), dict(refinement=0), dict(ensemble_size=6),
           dict(method="sector_passing"), dict(backend="scalar"),
           dict(member_cutoff="complete_round"), dict(max_iterations=5), dict(layered=None, member_cutoff=None),
           dict(iterations_per_pass=[2, 4, 8]), dict(min_sum_normalization=0.8, iterations_per_pass=[1, 2, 4])]
_JOINT = [dict(ensemble_size=1), dict(ensemble_size=2), dict(ensemble_size=SMALLEST - 1), dict(passes=3),
          dict(passes=4, iterations_per_pass=[1, 2, 4, 2]), dict(min_sum_normalization=[0.875] * 8),
          dict(_direction="alternate"), dict(proof="syndrome"), dict(prior_policy="feedback"), dict(layered=True),
          dict(stop_at_first_valid_path=True),
          dict(correction_limit=2, _stop_at_first_valid=True, member_cutoff="arrival")]


def test_the_halves_run_where_every_observable_sits_on_one_of_two_sectors():
    """Elsewhere, and beside every named sector keyword, the recipe keeps its joint form or its one-sided one."""
    split, joined = both_sides_dem(), both_sides_dem(joined=True)
    for keywords in _HALVES:
        decoder = ldpc.Vibe(split, **keywords)
        paths = keywords.get("ensemble_size", 8)
        assert _halves(decoder) == [{"sector": 0, "paths": (paths + 1) // 2, "observables": [0]},
                                    {"sector": 1, "paths": paths // 2, "observables": [1]}], keywords
        assert decoder.explain()['options']['proof'] == "logical_sector" and decoder.explain()['options']['passes'] == 3, keywords
        assert decoder.explain()["note"].startswith("sector passing: both sectors carry observables"), keywords
        assert _halves(ldpc.Vibe(joined, **keywords)) is None, keywords
        assert _halves(ldpc.Vibe(_half_dem(split, {1}), **keywords)) is None, keywords
    for keywords in _JOINT:
        decoder = ldpc.Vibe(split, **keywords)
        assert _halves(decoder) is None and decoder.explain()['options']['proof'] == "syndrome", keywords
    assert _halves(ldpc.Vibe(split, ensemble_size=1)) is None


def test_a_named_sector_keyword_outside_the_list_keeps_the_joint_form():
    """The rule is an allowlist: every other keyword of the sector-passing decoder keeps the joint form, except the
    store, the seed, the count of paths, the repair and the backend, which ``Vibe`` reads before the recipe."""
    from ldpc import sector
    from ldpc._sector import halves as _sector_halves, keywords as _sector_keywords

    model = sector.SectorModel.from_dem(both_sides_dem())
    assert _sector_halves.observable_sectors(model, 8, {}) == [0, 1]
    keywords = _sector_keywords._keywords()
    assert _sector_halves.PLAIN_KEYWORDS <= keywords | {"max_iterations"} and len(keywords) > 30
    assert _sector_halves.observable_sectors(model, 8, {"member_cutoff": "complete_round"}) == [0, 1]
    assert _sector_halves.observable_sectors(model, 8, {"member_cutoff": "arrival"}) is None
    for keyword in keywords - _sector_halves.PLAIN_KEYWORDS:
        assert _sector_halves.observable_sectors(model, 8, {keyword: None}) is None, keyword


def test_every_entry_of_the_sector_passing_decoder_answers_for_both_halves():
    """Each public name of the sector-passing decoder is either answered here for both halves or inherited by name, so
    a new one is read before it ships; the signatures agree."""
    from ldpc._sector import halves as _sector_halves
    from ldpc.sector import _SectorDecoder

    inherited = {
        "batch_decode", "configuration", "converged", "counters", "decode",  # through the native pair and the recorded keywords
        "batch_decode_correction", "decode_correction",
        "update_channel_probs", "update_llrs",  # reach both halves
        "fractional_bits", "model", "precision",  # the halves' one store, and the whole problem
        "device_bytes_held", "memory_budget", "trim",  # the CPU's answers
    }
    own = {name for name in vars(_sector_halves._SectorHalvesDecoder) if not name.startswith("_")}
    assert own | inherited == {name for name in dir(_SectorDecoder) if not name.startswith("_")}
    assert not own & inherited
    for name in own:
        ours, theirs = (inspect.getattr_static(cls, name) for cls in (_sector_halves._SectorHalvesDecoder, _SectorDecoder))
        assert type(ours) is type(theirs), name
        if callable(ours):
            assert inspect.signature(ours) == inspect.signature(theirs), name


def test_the_read_backs_number_the_paths_through_both_halves():
    dem = both_sides_dem()
    decoder, stock = ldpc.Vibe(dem, ensemble_size=7), _stock(dem, 7)
    assert type(decoder).__name__ == "_SectorHalvesDecoder" and isinstance(decoder, ldpc.Vibe)
    assert decoder.ensemble_size == 7 and decoder.explain()["options"]["ensemble_size"] == 7 and decoder.refinement == 32
    assert decoder.explain()["options"]["prior_policy"] == ["feedback", "hard_reweight"] * 2 + ["feedback", "hard_reweight", "feedback"]
    shared = {key: value for key, value in stock[0].explain()["options"].items()
              if key not in ("ensemble_size", "prior_policy", "interface_rule")}
    assert {key: decoder.explain()["options"][key] for key in shared} == shared
    assert {key: stock[1].explain()["options"][key] for key in shared} == shared
    flat = [(half, index) for half in stock for index in range(half.ensemble_size)]
    for path, (half, index) in enumerate(flat):
        assert decoder.pass_plan(path) == half.pass_plan(index)
        for sector in (0, 1):
            np.testing.assert_array_equal(decoder.path_order(path, sector), half.path_order(index, sector))
        assert decoder.path_quantization[path] == half.path_quantization[index]
    assert [decoder.pass_plan(path)["sectors"][-1] for path in range(7)] == [0] * 4 + [1] * 3
    for path in (-1, 7):
        with pytest.raises(ValueError, match="out of range"):
            decoder.pass_plan(path)
        with pytest.raises(ValueError, match="out of range"):
            decoder.path_order(path, 0)
    assert decoder.quantization == stock[0].quantization == stock[1].quantization
    assert (decoder.precision, decoder.fractional_bits) == ("i16", 6)
    assert decoder.workspace_bytes == sum(half.workspace_bytes for half in stock)
    assert decoder.terminal_slot_byte_ceiling == max(half.terminal_slot_byte_ceiling for half in stock)
    assert decoder.lane_width == stock[0].lane_width and decoder.kernel_name == stock[0].kernel_name
    with pytest.raises(ValueError, match="runs on the CPU"):
        decoder.trim()
    for shots, entry in ((0, "batch"), (3, "batch"), (5000, "batch"), (1, "single")):
        record, parts = decoder.explain(shots, entry_point=entry), [half.explain(shots, entry_point=entry) for half in stock]
        assert set(record) - {"halves", "note"} == set(parts[0])
        assert record["ensemble_size"] == record["path_capacity"]["paths"] == 7
        for key in ("tasks_per_shot", "full_chunk_tasks", "tail_tasks"):
            assert record[key] == parts[0][key] + parts[1][key]
        assert len(record["numerical_policy"]["prior_policy"]) == 7
        single = entry == "single" or (shots and decoder._native.batch_uses_single_route(shots))
        assert record["batch_route"] == ("empty" if not shots else
                                         "single_shot_path_route" if single else "tiled_batch_route")
    text = decoder.explain()["description"]
    assert "half 0: 4 paths decode observables [0] through sector 0" in text
    assert "half 1: 3 paths decode observables [1] through sector 1" in text


def test_refused_input_names_the_fault_and_leaves_no_counters():
    dem = both_sides_dem()
    decoder, half = ldpc.Vibe(dem), _stock(dem, 8)[0]
    good = _shots(dem, 4)
    above, narrow = good.copy(), good[:, :-1]
    above[2, 5] = 2
    for bad in (above, narrow):
        for name, argument in (("decode", bad[2]), ("batch_decode", bad), ("batch_decode_correction", bad)):
            messages = []
            for owner in (decoder, half):
                with pytest.raises(ValueError) as caught:
                    getattr(owner, name)(argument)
                messages.append(str(caught.value))
            assert messages[0] == messages[1]
            assert decoder.counters["shots"] == 0
    with pytest.raises(ValueError, match="num_threads"):
        decoder.batch_decode(good, num_threads=-1)
    assert np.asarray(decoder.batch_decode(good[:0])).shape == (0, 2)


def test_observables_of_both_sectors_keep_their_own_order():
    """Four observables, two a sector and interleaved: each prediction is that of the half that holds it."""
    pair = both_sides_dem(1.2e-2)
    text = str(pair.flattened()).replace(" L1", " L1 L3").replace(" L0", " L0 L2")
    dem = stim.DetectorErrorModel(text)
    shots = _shots(dem, 200)
    decoder = ldpc.Vibe(dem)
    assert [half["observables"] for half in _halves(decoder)] == [[0, 2], [1, 3]]
    rows = np.asarray(decoder.batch_decode(shots))
    reference = np.asarray(ldpc.Vibe(pair).batch_decode(shots))
    np.testing.assert_array_equal(rows, reference[:, [0, 1, 0, 1]])
    assert (reference[:, 0] != reference[:, 1]).any()


def test_an_observable_that_needs_both_sectors_decodes_as_the_named_four_passes():
    dem = both_sides_dem(8e-3, joined=True)
    shots = _shots(dem, 200)
    named = ldpc.Vibe(dem, passes=4, iterations_per_pass=[1, 2, 4, 2])
    np.testing.assert_array_equal(np.asarray(ldpc.Vibe(dem).batch_decode(shots)), np.asarray(named.batch_decode(shots)))


@pytest.mark.parametrize("error", ["error(1) D0 L0", "error(1) D0", "error(1) L0", "error(0.75) D0"])
def test_an_error_likelier_than_not_keeps_the_joint_form(error):
    """A half's hard paths refuse such an error, and the joint form's soft paths decode it."""
    stim = pytest.importorskip("stim")
    dem = both_sides_dem() + stim.DetectorErrorModel(error)
    decoder = ldpc.Vibe(dem)
    assert _halves(decoder) is None and decoder.explain()["options"]["iterations_per_pass"] == [1, 2, 4, 2]
    shots = _shots(dem, 64)
    named = ldpc.Vibe(dem, passes=4, iterations_per_pass=[1, 2, 4, 2])
    np.testing.assert_array_equal(np.asarray(decoder.batch_decode(shots)), np.asarray(named.batch_decode(shots)))


def test_windows_run_the_joint_form_and_sinter_takes_vibes_route():
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    dem = both_sides_dem(8e-3)
    shots = _shots(dem, 96)
    packed = np.packbits(shots, axis=1, bitorder="little")
    times = dem.get_detector_coordinates()
    window = dict(detector_rounds=[int(times[d][2]) for d in range(dem.num_detectors)], window=2)
    windowed = ldpc.Vibe(dem, **window)
    assert all(inner.explain()["options"]["passes"] == 4 and _halves(inner) is None for inner in windowed._decoder._inners)
    for keywords, reference in (({}, ldpc.Vibe(dem)), (dict(method="sector_passing"), ldpc.Vibe(dem)),
                                (dict(ensemble_size=6), ldpc.Vibe(dem, ensemble_size=6)),
                                (dict(window=2), windowed)):
        worker = SinterDecoder(ldpc.Vibe, **keywords).compile_decoder_for_dem(dem=dem)
        predicted = worker.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        np.testing.assert_array_equal(np.unpackbits(predicted, axis=1, bitorder="little")[:, :2],
                                      np.asarray(reference.batch_decode(shots)), err_msg=str(keywords))
        if "window" not in keywords:
            assert _halves(worker._decoder) == _halves(reference) is not None


def test_a_named_split_decides_which_half_holds_an_observable():
    """With the labels of the two sectors swapped, sector 0 holds observable 1; the labels alone move the halves."""
    dem = both_sides_dem(8e-3)
    shots = _shots(dem, 64)
    labels = np.asarray(ldpc.sector.SectorModel.from_dem(dem).partition.labels)
    for given, held in ((labels, [[0], [1]]), (1 - labels, [[1], [0]])):
        model = ldpc.sector.SectorModel.from_dem(dem, partition=given)
        decoder = ldpc.Vibe(model)
        assert [half["observables"] for half in _halves(decoder)] == held
        half = [ldpc.Vibe(ldpc.sector.SectorModel.from_dem(_half_dem(dem, {side}), partition=given),
                           ensemble_size=4) for side in (0, 1)]
        np.testing.assert_array_equal(np.asarray(decoder.batch_decode(shots)),
                                      np.asarray(half[0].batch_decode(shots)) ^ np.asarray(half[1].batch_decode(shots)))
    np.testing.assert_array_equal(np.asarray(ldpc.Vibe(dem, partition=labels).batch_decode(shots)),
                                  np.asarray(ldpc.Vibe(dem).batch_decode(shots)))


def test_a_record_builds_the_same_halves_again():
    dem = both_sides_dem(8e-3)
    shots = _shots(dem, 64)
    for keywords in ({}, dict(seed=5), dict(ensemble_size=6, precision="i8")):
        decoder = ldpc.Vibe(dem, **keywords)
        record = json.loads(json.dumps(decoder.configuration()))
        assert set(record) == set(keywords)
        again = ldpc.Vibe.from_configuration(dem, record)
        assert _halves(again) == _halves(decoder) is not None and again.explain()["options"] == decoder.explain()["options"]
        np.testing.assert_array_equal(again.batch_decode(shots), decoder.batch_decode(shots))


def test_the_rule_names_the_smallest_path_count(monkeypatch):
    assert recommended._SECTOR_HALVES == {"paths": SMALLEST}
    monkeypatch.setitem(recommended._SECTOR_HALVES, "paths", SMALLEST + 1)
    assert _halves(ldpc.Vibe(both_sides_dem(), ensemble_size=SMALLEST)) is None


def test_one_construction_warns_once_for_the_whole_decoder():
    """The halves warn for neither their own path capacity nor their own store: one record names every path."""
    from ldpc._decoders import quantization as _quantization
    from ldpc._runtime import path_capacity as _path_capacity

    dem = both_sides_dem()
    with _path_capacity.collecting() as capacity, _quantization.collecting() as stores:
        decoder = ldpc.Vibe(dem, ensemble_size=64)
    assert [record["paths"] for record, _noun in capacity] in ([64], [])  # no record where 64 cores serve it
    assert len(capacity) == (decoder.explain()["path_capacity"]["rounds"] > 1)
    assert len({item.owner_type for item in stores}) == 1
    assert [owner.quantization["token"] for owner in _quantization._owners(decoder)] == ["i16f6", "i16f6"]


def test_cuda_runs_the_joint_form():
    reason = cuda_unavailable()
    if reason is not None:
        pytest.skip(reason)
    decoder = ldpc.Vibe(both_sides_dem(), backend="cuda")
    assert _halves(decoder) is None and decoder.explain()['options']['passes'] == 4 and decoder.explain()['options']['proof'] == "syndrome"
