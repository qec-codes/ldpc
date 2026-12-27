"""``ldpc.recommended.tune``: the search on planted problems, the statistics, and the call on circuits of every route."""
from __future__ import annotations

from functools import lru_cache
import json
import math
import time

import numpy as np
import pytest

import ldpc
from _circuits import s_gate_circuit
from ldpc._recommend import stats as _stats, tune as _tune
from ldpc.recommended import tune


@lru_cache(maxsize=64)
def uniforms(*key, chunks):
    """The draws that every setting of a planted problem shares, as settings share their shots."""
    return np.concatenate([np.random.default_rng([*key, number]).random(_tune._CHUNK) for number in range(chunks)])


class Planted:
    """Settings x and y in 0..9 (defaults 1 and 8): failures are fewest at x = 6, y = 3, and time grows with x. Shots
    share their uniforms across settings, as common shots do. ``spent`` is a clock that the counted shots advance."""

    space = {"x": (tuple(range(10)), 1), "y": (tuple(range(10)), 8)}

    def __init__(self, base=0.01, slope=0.15, refused=()):
        self.base, self.slope, self.refused, self.spent, self.decoded = base, slope, refused, 0.0, 0
        self.held: dict = {}

    def left(self, share=1.0):
        return share * 1000.0 - self.spent

    def decoder(self, setting):
        return None if setting in self.refused else object()

    def time(self, setting, stage):
        return (1 + 0.25 * dict(setting).get("x", 1)) / 1.25

    def cost(self, settings, chunks):
        return 0.01 * chunks * len(settings)

    def fails(self, setting, stage, chunks):
        assert setting not in self.refused
        self.spent += 0.01 * max(0, chunks - self.held.get((setting, stage), 0))
        self.held[setting, stage] = max(chunks, self.held.get((setting, stage), 0))
        x, y = dict(setting).get("x", 1), dict(setting).get("y", 8)
        return uniforms(stage, chunks=chunks) < self.base * (1 + self.slope * ((x - 6) ** 2 + (y - 3) ** 2))


def test_the_search_finds_a_planted_optimum_and_fresh_shots_confirm_it():
    bench = Planted()
    picks, searched, chunks, failures = _tune._search(bench, bench.space, 1 << 18, 4.0)
    assert picks and len(picks) <= _tune._CONFIRMED and searched < 100
    assert {stage for _, stage in bench.held} == {0}
    drawn = bench.held.copy()
    front, shots = _tune._confirm(bench, picks, 1 << 18)
    fresh = {key: held for key, held in bench.held.items() if key not in drawn}
    assert fresh.keys() == {(setting, 1) for setting in ((), *picks)} and drawn.items() <= bench.held.items()
    base = bench.fails((), 1, shots // _tune._CHUNK)
    for row in front:  # counted again on the shots of the second stage
        fails = bench.fails(tuple(row.keywords.items()), 1, shots // _tune._CHUNK)
        assert (row.failures, row.only_this, row.only_defaults) == (
            fails.sum(), (fails & ~base).sum(), (base & ~fails).sum()), row.keywords
    keywords, reason = _tune._choose(front, shots, 4.0)
    assert abs(keywords["x"] - 6) <= 1 and abs(keywords["y"] - 3) <= 1, reason
    assert reason.startswith("Fewer failures")
    assert [row.time for row in front] == sorted(row.time for row in front)
    late = Planted()  # what the fresh shots cost does not move their number
    late.fails = lambda *asked: setattr(late, "spent", late.spent + 50) or Planted.fails(late, *asked)
    assert _tune._confirm(late, picks, 1 << 18)[1] == shots


class Trade(Planted):
    """x = 1 fails 0.92 times as often in 1.25 times the time; y = 1 fails as often in 0.7 times the time."""

    space = {"x": ((0, 1), 0), "y": ((0, 1), 0)}

    def time(self, setting, stage):
        return 1.25 ** dict(setting).get("x", 0) * 0.7 ** dict(setting).get("y", 0)

    def fails(self, setting, stage, chunks):
        return uniforms(self.seed, stage, chunks=chunks) < 0.04 * 0.92 ** dict(setting).get("x", 0)


def test_a_slower_better_setting_joins_a_faster_equal_one():
    for seed in range(10):
        bench = Trade()
        bench.seed = seed
        picks, *_ = _tune._search(bench, bench.space, 1 << 19, 2.0)
        keywords, _ = _tune._choose(*_tune._confirm(bench, picks, 1 << 19), 2.0)
        assert dict(keywords) == {"x": 1, "y": 1}, seed


def test_no_setting_slower_than_the_limit_is_returned():
    bench = Planted()
    picks, *_ = _tune._search(bench, bench.space, 1 << 18, 1.5)
    front, shots = _tune._confirm(bench, picks, 1 << 18)
    keywords, _ = _tune._choose(front, shots, 1.5)
    assert keywords and bench.time(tuple(keywords.items()), 1) <= 1.5


def test_equal_settings_return_the_faster_one_and_equal_times_the_defaults():
    bench = Planted(slope=0.0)
    picks, *_ = _tune._search(bench, bench.space, 1 << 18, 2.0)
    keywords, reason = _tune._choose(*_tune._confirm(bench, picks, 1 << 18), 2.0)
    assert dict(keywords) == {"x": 0} and reason.startswith("Faster")
    bench.time = lambda setting, stage: 1.0  # every setting stays in the race, so fewer shots
    picks, *_ = _tune._search(bench, bench.space, 1 << 14, 2.0)
    keywords, reason = _tune._choose(*_tune._confirm(bench, picks, 1 << 14), 2.0)
    assert not keywords and reason.startswith("Nothing beats the defaults")


def test_a_faster_setting_that_is_shown_to_fail_more_is_not_returned():
    def row(keywords, time, failures, p_value, ratio):
        return _tune.TunedSetting(keywords, time, failures, 0, 0, p_value, ratio)

    base = row({}, 1.0, 1543, 1.0, (1.0, 1.0, 1.0))
    worse, equal = row({"x": 1}, 0.57, 1601, 0.019, (1.04, 1.01, 1.07)), row({"x": 2}, 0.8, 1550, 0.7, (1.0, 0.97, 1.04))
    assert _tune._choose([worse, base], 1 << 20, 2.0)[0] == {}
    assert _tune._choose([worse, equal, base], 1 << 20, 2.0)[0] == {"x": 2}
    assert _tune._choose([worse, equal, base], 1 << 20, equal.time / 2)[0] == {}


def test_the_first_settings_change_each_keyword_once():
    space = {"x": ((1, 2, 3, 4), 3), "y": ((False, True), True), "z": (((1, 2), (2, 4)), (1, 2))}
    assert _tune._first_settings(space) == [(("x", 2),), (("y", False),), (("z", (2, 4)),), (("x", 4),), (("x", 1),)]


def test_a_search_with_few_failures_tries_no_setting():
    bench = Planted(base=1e-6)
    assert _tune._search(bench, bench.space, 1 << 18, 2.0)[:2] == ([], 0)


def test_a_refused_setting_is_passed_over():
    refused = tuple((("x", value),) for value in (0, 2))
    picks, *_ = _tune._search(Planted(refused=refused), Planted.space, 1 << 16, 4.0)
    assert picks and not set(refused) & set(picks)


def test_the_paired_ratio_holds_the_shots_that_both_fail():
    ratio, low, high = _stats.paired_ratio(100, 5, 25)
    (few, many), (least, most) = _stats.clopper_pearson(30, 130, 0.975), _stats.clopper_pearson(5, 30, 0.975)
    assert ratio == 105 / 125  # each interval has half of the error
    assert low == pytest.approx((1 - many + many * least) / (1 - many * least))
    assert high == pytest.approx((1 - few + few * most) / (1 - few * most))
    ratio, low, high = _stats.paired_ratio(20, 0, 0)  # the same shots fail: 20 failures leave a share of 20 % open
    assert ratio == 1.0 and low == pytest.approx(0.0125 ** (1 / 20)) and high == pytest.approx(1 / low)
    assert _stats.paired_ratio(40, 3, 0)[2] > 1.125  # three shots that the setting alone fails among 43
    assert _stats.paired_ratio(0, 0, 0) == (1.0, 0.0, math.inf) and _stats.paired_ratio(0, 3, 0)[0] == math.inf
    ratio, low, high = _stats.paired_ratio(0, 100, 0)  # the defaults fail none of the shots that the setting fails
    share = _stats.clopper_pearson(100, 100, 0.975)[0]
    assert ratio == high == math.inf and low == pytest.approx((1 - share + share**2) / (1 - share**2)) and low > 10


def test_the_binomial_tail_holds_at_its_ends():
    assert _stats.binom_cdf(-1, 1, 0.0) == 0.0 and _stats.binom_cdf(1, 1, 1.0) == 1.0
    assert _stats.binom_cdf(0, 1, 1e-320) == 1.0 and _stats.binom_cdf(0, 3, 0.5) == pytest.approx(1 / 8)


def test_the_exact_statistics_of_many_discordant_shots_take_no_time():
    begin = time.perf_counter()
    assert _stats.mcnemar_exact(10_000, 10_100)["p_value"] == pytest.approx(0.4846, abs=1e-3)
    assert 0 < _stats.mcnemar_exact(60_000, 61_000)["p_value"] < 0.01
    ratio, low, high = _stats.paired_ratio(100_000, 60_000, 61_000)
    assert low < ratio < high < 1
    assert time.perf_counter() - begin < 2


def _tuned(problem, seconds, **keywords):
    """``tune`` with a small budget, four times larger while a busy machine leaves no time to try a setting."""
    while not (result := tune(problem, seconds=seconds, **keywords)).front and seconds < 60:
        seconds *= 4
    return result


def _surface(noise=0.01):
    stim = pytest.importorskip("stim")
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=noise)


@pytest.mark.parametrize("name", ["two sectors", "one sector", "whole matrix", "error model"])
def test_the_result_builds_a_decoder_on_every_route(name):
    stim = pytest.importorskip("stim")
    problem = {"two sectors": _surface, "whole matrix": lambda: s_gate_circuit(1e-2),
               "one sector": lambda: stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3,
                                                            after_clifford_depolarization=0.03),
               "error model": lambda: _surface().detector_error_model()}[name]()
    result = _tuned(problem, 0.4, shots=1 << 14, num_threads=1)
    assert result.searched > 0 and 0 < result.shots <= 1 << 14
    assert result.reason in str(result)
    json.dumps([dict(row.keywords) for row in result.front])
    base = next(row for row in result.front if not row.keywords)
    rows, flips = _tune._Bench(problem, {}, 1, 0, 1.0).rows(1, range(result.shots // _tune._CHUNK))
    assert int((ldpc.Vibe(problem).batch_decode(rows) != flips).any(axis=1).sum()) == base.failures
    for row in result.front:
        predicted = ldpc.Vibe(problem, **row.keywords).batch_decode(rows)
        assert int((predicted != flips).any(axis=1).sum()) == row.failures


@pytest.mark.parametrize("fixed", [{}, {"passes": 3}, {"passes": 4, "iterations_per_pass": [1, 2, 4, 2]},
                                   {"max_iterations": 2}, {"method": "full"}])
def test_vibe_takes_every_value_that_the_search_tries(fixed):
    bench = _tune._Bench(_surface(), fixed, 1, 0, 1.0)
    space = _tune._space(bench)
    assert space and not set(space) & set(fixed)
    for key, (values, own) in space.items():
        assert own in values and len(values) > 1
        for value in values:
            assert bench.decoder(((key, value),)) is not None, (key, value)
    if not fixed:
        plans = space["iterations_per_pass"][0]
        assert {len(plan) for plan in plans} == {3, 4, 5}
        for plan in plans:
            built = bench.decoder((("iterations_per_pass", plan),)).explain()["options"]
            assert (tuple(built["iterations_per_pass"]), built["passes"]) == (plan, len(plan))


@pytest.mark.parametrize("split", [False, True])
def test_the_model_of_the_defaults_serves_every_setting(split):
    from ldpc.sector import SectorModel, find_partition

    circuit = _surface()
    fixed = {"partition": find_partition(circuit)["labels"]} if split else {}
    bench = _tune._Bench(circuit, fixed, 1, 0, 1.0)
    space = _tune._space(bench)
    assert isinstance(bench._source, SectorModel)
    rows = bench.rows(0, range(1))[0][:200]
    for key, (values, _) in space.items():
        setting = ((key, values[0]),)
        ours, theirs = bench.decoder(setting), ldpc.Vibe(circuit, **fixed, **_tune._keywords(setting))
        assert ours.explain()["options"] == theirs.explain()["options"]
        assert np.array_equal(ours.batch_decode(rows), theirs.batch_decode(rows))


def test_a_named_keyword_is_kept_and_not_searched():
    result = tune(_surface(), seconds=0.3, shots=1 << 13, refinement=0, precision="f32")
    assert result.keywords["refinement"] == 0 and result.keywords["precision"] == "f32"
    assert all((row.keywords["refinement"], row.keywords["precision"]) == (0, "f32") for row in result.front)
    assert "defaults" in str(result) and "precision" not in str(result)


def test_too_few_failures_are_said_with_their_counts():
    result = tune(_surface(1e-5), seconds=1, shots=1 << 13)
    assert not result.keywords and not result.front and result.searched == 0
    assert result.reason.startswith("Not enough failures to decide: the defaults fail ") and "8,192 shots" in result.reason


def test_a_budget_that_tries_no_setting_says_so():
    result = tune(_surface(0.05), seconds=1e-6, shots=1 << 13)
    assert not result.keywords and not result.front and (result.searched, result.shots) == (0, 0)
    assert result.reason.startswith("No setting was tried: counting the defaults' failures took") and str(result) == result.reason


def test_the_decoder_inside_a_window_is_searched():
    space = _tune._space(_tune._Bench(_surface(), {"window": 2}, 1, 0, 1.0))
    whole = _tune._space(_tune._Bench(_surface(), {}, 1, 0, 1.0))
    assert {key: space[key] for key in ("ensemble_size", "iterations_per_pass", "refinement")} == {
        key: whole[key] for key in ("ensemble_size", "iterations_per_pass", "refinement")}
    result = _tuned(_surface(0.03), 0.6, window=2, shots=1 << 13, num_threads=1)
    assert result.searched > 0 and all(row.keywords["window"] == 2 for row in result.front)
    rows, flips = _tune._Bench(_surface(0.03), {}, 1, 0, 1.0).rows(1, range(result.shots // _tune._CHUNK))
    for row in result.front:
        predicted = ldpc.Vibe(_surface(0.03), **row.keywords).batch_decode(rows)
        assert int((predicted != flips).any(axis=1).sum()) == row.failures


@pytest.mark.parametrize("name, fixed, searched", [
    ("BpLsdDecoder", {}, {"max_iterations", "refinement", "min_sum_normalization"}),
    ("BpOsdDecoder", {}, {"max_iterations", "refinement", "min_sum_normalization"}),
    ("BpDecoder", {}, {"max_iterations", "min_sum_normalization"}),
    ("BpLsdDecoder", {"check_update": "ProductSum"}, {"max_iterations", "refinement"}),
    ("BpLsdDecoder", {"method": "sector_passing"}, {"iterations_per_pass", "refinement", "min_sum_normalization"}),
])
def test_a_class_of_one_path_is_searched_on_its_own_keywords(name, fixed, searched):
    build = getattr(ldpc, name)
    bench = _tune._Bench(_surface(), fixed, 1, 0, 1.0, build)
    space = _tune._space(bench)
    assert set(space) == searched
    for key, (values, own) in space.items():
        assert own in values and all(bench.decoder(((key, value),)) is not None for value in values)
    result = _tuned(_surface(), 0.4, decoder=build, shots=1 << 14, num_threads=1, **fixed)
    assert result.searched > 0 and all(set(row.keywords) <= {*searched, *fixed} for row in result.front)
    rows, flips = bench.rows(1, range(result.shots // _tune._CHUNK))
    for row in result.front:
        assert int((build(_surface(), **row.keywords).batch_decode(rows) != flips).any(axis=1).sum()) == row.failures


def test_vary_searches_the_scale_alone():
    space = _tune._space(_tune._Bench(_surface(), {}, 1, 0, 1.0))
    assert set(_tune._SCALES) <= set(space["min_sum_normalization"][0])
    read = _tune._space(_tune._Bench(_surface(), {}, 1, 0, 1.0, ldpc.BpLsdDecoder))["min_sum_normalization"]
    assert read == (_tune._SCALES, 1.0)
    for decoder, vary in ((None, "min_sum_normalization"), (ldpc.BpLsdDecoder, ["min_sum_normalization"])):
        result = tune(_surface(0.02), decoder=decoder, vary=vary, seconds=30, shots=1 << 13, num_threads=1)
        assert result.searched == len(_tune._SCALES) - 1
        assert all(set(row.keywords) <= {"min_sum_normalization"} for row in result.front)


def test_vary_takes_values_of_your_own():
    result = tune(_surface(0.02), vary={"min_sum_normalization": [0.7, 0.9], "iterations_per_pass": [[1, 2, 4, 2, 4]]}, seconds=30,
                  shots=1 << 13, num_threads=1)
    assert 3 <= result.searched <= 5
    for row in result.front:
        assert row.keywords.get("min_sum_normalization", 0.7) in (0.7, 0.9)
        assert row.keywords.get("iterations_per_pass", [1, 2, 4, 2, 4]) == [1, 2, 4, 2, 4]
    for values in (0.7, ["0.7"]):
        with pytest.raises(ValueError, match=r"^vary\['min_sum_normalization'\] takes a list of values to try; got"):
            tune(_surface(), vary={"min_sum_normalization": values})
    with pytest.raises(ValueError, match="^vary gives only the defaults, refinement=32: name other values to try beside them$"):
        tune(_surface(), vary={"refinement": [32]})


def test_vary_takes_one_value_a_path_and_names_the_values_that_are_refused():
    values = [[0.75, 0.875] * 4, *np.linspace(0.7, 0.9, 3), [2.0] * 8]
    assert repr(_tune._ordered(values[1:4], 0.875)) == "(0.7, 0.8, 0.875, 0.9)"
    result = tune(_surface(0.02), vary={"min_sum_normalization": values}, seconds=30, shots=1 << 13, num_threads=1)
    assert result.searched == 4
    assert result.reason.endswith(f" Vibe refuses min_sum_normalization={[2.0] * 8} (sector: path min_sum_normalization must "
                                  "not exceed 1).")


def test_a_warning_given_once_stays_for_the_decoder_of_the_caller(fresh_quantization_registry):
    named = dict(precision="i8", fractional_bits=6)
    tune(_surface(), decoder=ldpc.BpDecoder, seconds=0.3, shots=1 << 11, **named)
    with pytest.warns(ldpc.QuantizationWarning):
        ldpc.BpDecoder(_surface(), **named)


def test_a_scale_that_a_float32_store_rounds_is_read_as_given():
    build = lambda problem, **keywords: ldpc.BpLsdDecoder(problem, min_sum_normalization=0.8, **keywords)  # noqa: E731
    build.__name__ = "BpLsdDecoder"
    assert _tune._space(_tune._Bench(_surface(), {}, 1, 0, 1.0, build))["min_sum_normalization"] == (
        _tune._SCALES, 0.8)


def test_nothing_to_vary_is_refused():
    with pytest.raises(ValueError, match="nothing to vary beside method=, window=; inside windows it varies sector passing alone"):
        tune(_surface(), window=2, method="full")
    with pytest.raises(ValueError, match="nothing to vary beside ensemble_size=, max_iterations=, method=, "
                                         "min_sum_normalization=, refinement="):
        tune(_surface(), method="full", ensemble_size=2, max_iterations=3, refinement=0, min_sum_normalization=0.8)
    for vary, beside in ((["max_iterations"], {}), ([], {}), (["refinement"], {"refinement": 0})):
        with pytest.raises(ValueError, match="^vary names one or more of ensemble_size, iterations_per_pass, "):
            tune(_surface(), vary=vary, **beside)


def test_the_refusals():
    stim = pytest.importorskip("stim")
    with pytest.raises(TypeError, match="tune samples a stim.Circuit or a stim.DetectorErrorModel; got list"):
        tune([[1, 1]])
    with pytest.raises(ValueError, match="needs a detector and an observable"):
        tune(stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"))
    for name in ("seconds", "shots", "max_slowdown"):
        with pytest.raises(ValueError, match=f"{name} must be positive"):
            tune(_surface(), **{name: 0})
    with pytest.raises(TypeError, match=r"tune takes decoder=ldpc.Vibe, .* or ldpc.BpDecoder; got <class 'list'>"):
        tune(_surface(), decoder=list)
    with pytest.raises(TypeError, match="no_such_keyword"):
        tune(_surface(), no_such_keyword=1)
    with pytest.raises(ValueError, match="num_threads must be non-negative"):
        tune(_surface(1e-5), num_threads=-1)
    with pytest.raises(ValueError, match="^tune counts the observables of the circuit or detector error model: omit"):
        tune(_surface(), decoder=ldpc.BpLsdDecoder, logical_observables=[[1]])
