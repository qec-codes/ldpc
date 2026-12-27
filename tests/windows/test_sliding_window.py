"""Windows on the CPU against the rule of their commitments, their inner decoders and the decoder of the whole problem.

A window decodes the rounds it sees with an inner decoder, commits the columns of its first rounds and hands the rest of the
syndrome on. ``window_reference`` replays that rule in NumPy. A window over every round is its inner decoder.
``test_window_causality.py`` holds that a commitment reads no later round, and ``tests/interface/test_class_windows.py`` the
window keywords of the classes.
"""
import itertools

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit, parent_matrices
from _helpers import builder_named, ensemble_native, patch_sector_decoder, rows_and_flags, skip_without_cuda
from ldpc._decoders.plan_options import WindowOptions
from ldpc.window import _SlidingWindowPlan, SlidingWindowDecoder, detector_rounds_from_coordinates

#: The first windows of a small problem hold too few checks for two orders.
pytestmark = pytest.mark.filterwarnings("ignore:serial ensemble members trace only")
FAMILIES = ("BpDecoder", "OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
            "EnsembleBpDecoder", "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder")
INTEGERS = [(name, precision) for name in ("BpOsdDecoder", "BpLsdDecoder") for precision in ("i16", "i8")]


def chain():
    h = np.zeros((6, 7), dtype=np.uint8)
    for r in range(6):
        h[r, r:r + 2] = 1
    syndromes = np.array(list(itertools.product((0, 1), repeat=6)), dtype=np.uint8)
    return h, syndromes


def factory(name, precision="f32", backend="scalar", **extra):
    options = dict(precision=precision, backend=backend)
    if name not in ("OsdDecoder", "LsdDecoder"):
        options.update(max_iterations=7, schedule="SerialHorizontalCheckwise")
    if name.startswith("Ensemble"):
        options.update(ensemble_size=2, correction_limit=1, member_cutoff="complete_round")
    options.update(extra)
    return lambda pcm, p: builder_named(name)(pcm, channel_probs=p, **options)


def surface(distance, rounds):
    """The Z checks of a rotated surface-code memory, one label a round, with data and measurement errors."""
    stabilisers = []
    for i in range(-1, distance):
        for j in range(-1, distance):
            corners = [(a, b) for a in (i, i + 1) for b in (j, j + 1) if 0 <= a < distance and 0 <= b < distance]
            if (i + j) % 2 == 0 and (len(corners) == 4 or (len(corners) == 2 and i in (-1, distance - 1))):
                stabilisers.append(corners)
    detectors = len(stabilisers)
    data = np.array([[(a, b) in corners for a in range(distance) for b in range(distance)] for corners in stabilisers])
    one = np.hstack([data, np.eye(detectors)])
    after = np.hstack([np.zeros_like(data), np.eye(detectors)])
    h = np.kron(np.eye(rounds), one) + np.kron(np.eye(rounds, k=-1), after)
    return h.astype(np.uint8), np.repeat(np.arange(rounds), detectors)


# The rule of the commitments ------------------------------------------------------------------------------------------


def _quiet():
    """Ten rounds of two detectors, of which rounds 3 to 6 have no fault: some windows have rows and no column."""
    noisy = [0, 1, 2, 7, 8, 9]
    columns = [[2 * t + s, *([2 * t + 2 + s] if more else [])] for t in noisy for s in (0, 1)
               for more in ((False, True) if t + 1 in noisy else (False,))]
    h = np.zeros((20, len(columns)), np.uint8)
    for column, rows in enumerate(columns):
        h[rows, column] = 1
    return h, np.repeat(np.arange(10), 2)


#: Matrix and labels, the keywords of the plan, and the begin, the end and the end of the commitment of each window.
PLANS = {
    "rounds past the last label": (lambda: surface(3, 6), dict(window=3, commit=1, rounds=40),
                                   [(0, 3, 1), (1, 4, 2), (2, 5, 3), (3, 6, 4), (4, 7, 5), (5, 8, 6)]),
    "a last window of two rounds": (lambda: surface(3, 8), dict(window=4, commit=3), [(0, 4, 3), (3, 7, 6), (6, 8, 8)]),
    "windows that share no round": (lambda: (np.kron(np.eye(4, dtype=np.uint8), chain()[0]), np.repeat(np.arange(4), 6)),
                                    dict(window=2, commit=2), [(0, 2, 2), (2, 4, 4)]),
    "rounds without a fault": (_quiet, dict(window=3, commit=1), None),
    "rows in any order": (lambda: (chain()[0][[3, 1, 5, 0, 4, 2]], [3, 1, 5, 0, 4, 2]), dict(window=3, commit=2), None),
    # columns 0 and 1 look the same in the first window, and the last one tells them apart; column 3 touches no detector
    "equal columns": (lambda: (np.array([[0, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], np.uint8), [0, 1, 2, 2]),
                      dict(window=2, commit=1), [(0, 2, 1), (1, 3, 3)]),
}


def hold_slices(plan, h):
    """No slice is empty; every column commits and every row retires once."""
    committed, retired = [], []
    for w in plan.windows:
        assert w["rows"] or w["columns"], (w["begin"], w["end"])
        committed.extend(w["columns"][j] for j in w["commit_local_columns"])
        retired.extend(w["rows"][j] for j in w["retire_local_rows"])
    assert sorted(committed) == list(range(h.shape[1]))
    assert sorted(retired) == list(range(h.shape[0]))


def window_reference(plan, make, p, h, s):
    residual, corrections = s.copy(), np.zeros((len(s), h.shape[1]), dtype=np.uint8)
    for w in plan.windows:
        local = make(w["pcm"], p[w["columns"]].copy()).batch_decode_correction(
            np.ascontiguousarray(residual[:, w["rows"]]), num_threads=1)
        columns = np.asarray(w["columns"], dtype=np.intp)[w["commit_local_columns"]]
        corrections[:, columns] = local[:, w["commit_local_columns"]]
        residual ^= (corrections[:, columns].astype(np.int64) @ h[:, columns].T % 2).astype(np.uint8)
    return corrections, ~residual.any(axis=1)


@pytest.mark.parametrize("name, precision", [*((name, "f32") for name in FAMILIES), *INTEGERS])
@pytest.mark.parametrize("case", PLANS)
def test_a_window_commits_what_the_rule_commits(case, name, precision):
    """Corrections, proofs and observables of drawn errors and of rows that no error gives, whatever the shape of the call."""
    make_problem, keywords, windows = PLANS[case]
    h, labels = make_problem()
    rng = np.random.default_rng(40)
    p, logical = rng.choice((.02, .05, .08), h.shape[1]), (rng.random((2, h.shape[1])) < .4).astype(np.uint8)
    s = ((rng.random((48, h.shape[1])) < 2 * p).astype(np.int64) @ h.T % 2).astype(np.uint8)
    s[::5] = rng.integers(0, 2, s[::5].shape)
    plan = _SlidingWindowPlan(h, labels, **keywords)
    assert windows is None or [(w["begin"], w["end"], w["commit_end"]) for w in plan.windows] == windows
    hold_slices(plan, h)
    owner = SlidingWindowDecoder(plan, factory(name, precision, logical_observables=None), channel_probs=p,
                                 logical_observables=logical)
    expected, proved = window_reference(plan, factory(name, precision), p, h, s)
    np.testing.assert_array_equal(proved, np.all(expected @ h.T % 2 == s, axis=1))
    for shots, threads in ((48, 1), (1, 1), (17, 4), (0, 1), (48, 4)):
        corrections, flags = rows_and_flags(owner.batch_decode_correction(s[:shots], num_threads=threads, details=True))
        np.testing.assert_array_equal(corrections, expected[:shots])
        np.testing.assert_array_equal(flags, proved[:shots])
        flips, flags = rows_and_flags(owner.batch_decode(s[:shots], num_threads=threads, details=True))
        np.testing.assert_array_equal(flips, expected[:shots] @ logical.T % 2)
        np.testing.assert_array_equal(flags, proved[:shots])
        assert owner.counters["unresolved"] == np.count_nonzero(~proved[:shots])
        assert (owner.counters["window_calls"], owner.counters["full_window_bypass"]) == (len(plan.windows) * (shots > 0), False)
    for shot in range(0, 48, 11):
        np.testing.assert_array_equal(owner.decode(s[shot]), expected[shot] @ logical.T % 2)
        assert owner.converged == proved[shot]
        np.testing.assert_array_equal(owner.decode_correction(s[shot]), expected[shot])


@pytest.mark.parametrize("distance", (3, 5))
def test_plan_slices_are_never_empty(distance):
    h, labels = surface(distance, 6)
    for window, commit in ((2, 1), (3, 1), (3, 2), (4, 3), (5, 1)):
        for rounds in (6, 7, 8, 11, 40, 2**31 - 1):
            hold_slices(_SlidingWindowPlan(h, labels, window=window, commit=commit, rounds=rounds), h)
    rng = np.random.default_rng(distance)
    for _ in range(40):
        checks, bits, top = rng.integers(1, 9), rng.integers(1, 12), int(rng.integers(1, 10))
        g, rows = (rng.random((checks, bits)) < .3).astype(np.uint8), np.sort(rng.integers(0, top, checks))
        first = np.where(g.any(axis=0), rows[g.argmax(axis=0)], 0)
        g[rows[:, None] - first > 1] = 0  # a fault spans two rounds at most
        for window, commit in ((2, 1), (3, 2), (4, 1)):
            for rounds in (top, top + 1, top + 5, 64):
                hold_slices(_SlidingWindowPlan(g, rows, window=window, commit=commit, rounds=rounds), g)


def test_what_a_plan_and_a_decoder_refuse():
    h, _ = chain()
    for kwargs in ({"window": 1}, {"window": 3, "commit": 0}, {"window": 3, "commit": 4},
                   {"window": 0}, {"window": 2.5}, {"window": True}):
        with pytest.raises((ValueError, RuntimeError)):
            _SlidingWindowPlan(h, range(6), **kwargs)
    for labels in ([0] * 5, [-1] + list(range(5)), [0.0] * 6):
        with pytest.raises((ValueError, RuntimeError)):
            _SlidingWindowPlan(h, labels, window=3)
    for p in ([.1] * 6, [float("nan")] * 7, [1.1] * 7):
        with pytest.raises(ValueError):
            SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3), factory("LsdDecoder"), channel_probs=p)
    # a measurement error spans two rounds, so two windows share one
    h, labels = surface(3, 6)
    with pytest.raises(RuntimeError, match="a fault spans 2 rounds, so window=3 takes a commit region of at most 2"):
        _SlidingWindowPlan(h, labels, window=3, commit=3)
    with pytest.raises(RuntimeError, match="a fault spans 2 rounds, so window must be at least 2, got 1"):
        _SlidingWindowPlan(h, labels, window=1, commit=1)
    with pytest.raises(RuntimeError, match="overlap must cover"):
        ldpc.BpOsdDecoder(h, channel_probs=.02, max_iterations=4, detector_rounds=labels, window=3, commit=3)
    assert _SlidingWindowPlan(h, labels, window=6, commit=6).full_window  # one window over every round needs no overlap


@pytest.mark.parametrize("window", (1, 2, 3, 4, 5, 6))
def test_an_omitted_stride_commits_half_the_window(window):
    """At least one round, on the plan and on the classes; a named commit region is kept."""
    half = max(1, window // 2)
    assert WindowOptions(window).commit == half
    if window == 1:  # the columns of the chain span two rounds
        return
    h, _ = chain()
    assert _SlidingWindowPlan(h, range(6), window=window).commit == half
    assert _SlidingWindowPlan(h, range(6), window=window, commit=1).commit == 1
    for cls in (ldpc.BpOsdDecoder, ldpc.Vibe):
        for commit in ({}, {"commit": None}):
            decoder = cls(h, channel_probs=[.1] * 7, max_iterations=4, detector_rounds=range(6), window=window, **commit)
            assert decoder.explain()["window"]["commit"] == half


def test_the_time_coordinate_is_named_and_present():
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("detector(12, 4, 7) D0\ndetector(2, 3, 1) D1")
    np.testing.assert_array_equal(detector_rounds_from_coordinates(dem, time_coordinate=2), [1, 0])
    with pytest.raises(ValueError, match="lacks"):
        detector_rounds_from_coordinates(dem, time_coordinate=3)
    with pytest.raises(TypeError):
        detector_rounds_from_coordinates(dem)


# The inner decoders ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, precision", [*itertools.product(FAMILIES, ("f32", "f64")), *INTEGERS])
def test_a_window_of_every_round_is_its_inner_decoder(name, precision):
    """On a cycle, half of whose syndromes no error gives. The call is the inner decoder's own where its flags are the proof
    and it takes the observables."""
    cycle = np.eye(7, dtype=np.uint8) | np.roll(np.eye(7, dtype=np.uint8), 1, axis=1)
    targets = np.array(list(itertools.product((0, 1), repeat=7)), dtype=np.uint8)
    logical = np.array([[1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 0, 1]], dtype=np.uint8)
    p = np.linspace(.03, .21, 7)
    expected = factory(name, precision)(cycle, p).batch_decode_correction(targets, num_threads=1)
    proof = np.all(expected @ cycle.T % 2 == targets, axis=1)
    assert 0 < np.count_nonzero(proof) <= 64
    for width in (7, 9):
        d = SlidingWindowDecoder(_SlidingWindowPlan(cycle, range(7), window=width),
                                 factory(name, precision, logical_observables=logical), channel_probs=p,
                                 logical_observables=logical)
        for call, rows in ((d.batch_decode_correction, expected), (d.batch_decode, expected @ logical.T % 2)):
            actual, valid = rows_and_flags(call(targets, num_threads=1, details=True))
            np.testing.assert_array_equal(actual, rows)
            np.testing.assert_array_equal(valid, proof)
        assert d.counters["full_window_bypass"] == (name not in ("OsdDecoder", "LsdDecoder", "EnsembleBpDecoder"))
        if name in ("BpDecoder", "BpLsdDecoder"):  # the rows of a call live for that call
            d.batch_decode(targets[:1])
            few = d.workspace_bytes
            d.batch_decode(np.tile(targets, (8, 1)), num_threads=1)
            d.batch_decode(targets[:1])
            assert d.workspace_bytes == few


@pytest.mark.parametrize("name", FAMILIES)
def test_a_factory_returns_a_decoder_of_the_window_s_own_matrix(name):
    make = factory(name)
    for wrong in ([[0, 1], [1, 0]], [[1, 1], [0, 1]]):  # columns in another order, and another matrix of the same shape
        with pytest.raises(RuntimeError, match="exact correction matrix and column order"):
            SlidingWindowDecoder(_SlidingWindowPlan(np.eye(2, dtype=np.uint8), [0, 1], window=2),
                                 lambda pcm, p: make(np.array(wrong, dtype=np.uint8), p), channel_probs=[.1, .2])


@pytest.mark.parametrize("backend", ("scalar", "cuda"))
def test_results_outlive_the_next_call_and_the_decoder(backend):
    skip_without_cuda(backend)
    h, rows = chain()
    logical = np.array([[1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
    decoder = SlidingWindowDecoder(h, factory("BpLsdDecoder", backend=backend), detector_rounds=range(6), window=3,
                                   channel_probs=[.1] * 7, logical_observables=logical)
    assert decoder.configuration() == {
        "decoder_class": "SlidingWindowDecoder", "detector_rounds": list(range(6)), "window": 3}
    physical, valid = rows_and_flags(decoder.batch_decode_correction(rows, details=True))
    flips, flags = rows_and_flags(decoder.batch_decode(rows, details=True))
    with pytest.raises((ValueError, RuntimeError), match="binary"):
        decoder.batch_decode_correction(np.full_like(rows, 2))
    if backend == "cuda":
        with pytest.raises(ValueError, match="num_threads=4 is unsupported on a CUDA window"):
            decoder.batch_decode_correction(rows, num_threads=4)
    decoder.batch_decode_correction(np.zeros_like(rows))
    del decoder
    np.testing.assert_array_equal(valid, np.all(physical @ h.T % 2 == rows, axis=1))
    np.testing.assert_array_equal(flags, valid)
    np.testing.assert_array_equal(flips, physical @ logical.T % 2)
    assert valid.all() and physical.any()


@pytest.mark.parametrize("family", ("Lsd", "Osd"))
def test_a_call_counts_its_own_repairs(family):
    native = getattr(ldpc._native_core, f"_EnsembleBp{family}DecoderF32")
    try:
        owner = SlidingWindowDecoder(
            _SlidingWindowPlan(np.ones((2, 2), dtype=np.uint8), [0, 1], window=2),
            lambda pcm, p: native(pcm=pcm, channel_probs=p, ensemble_size=2, max_iterations=1,
                                  execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.PathParallelLatency),
            channel_probs=[.1, .1])
    except RuntimeError as error:
        if "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise
    for shots in (1, 2, 1):  # no error gives the row [1, 0]
        _, good = rows_and_flags(owner.batch_decode(np.repeat([[1, 0]], shots, axis=0).astype(np.uint8), details=True))
        assert not good.any() and owner.counters[f"{family.lower()}_invocations"] == shots


def test_a_call_during_a_call_is_refused():
    from test_batch_dlpack_boundary import Producer

    h, target = chain()
    owner = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3), factory("OsdDecoder"), channel_probs=[.1] * 7)
    expected, valid = rows_and_flags(owner.batch_decode(target, num_threads=1, details=True))
    counters, messages = owner.counters, []

    class Reentrant(Producer):
        """The input is imported inside the native call, while the owner is busy."""

        def __dlpack__(self, **kwargs):
            for action in (lambda: owner.batch_decode_correction(target[:1]), lambda: owner.batch_decode(target[:1]),
                           lambda: owner.counters, lambda: owner.workspace_bytes):
                with pytest.raises(RuntimeError) as error:
                    action()
                messages.append(str(error.value))
            return super().__dlpack__(**kwargs)

    for rows in (Reentrant(target), target):
        actual, flags = rows_and_flags(owner.batch_decode(rows, num_threads=1, details=True))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(flags, valid)
        assert owner.counters == counters
    assert messages == ["decoder is already in use"] * 4


# Sector passing in windows --------------------------------------------------------------------------------------------

SECTOR = [dict(passes=passes, ensemble_size=paths, iterations_per_pass=[4] * passes) for passes in (2, 4) for paths in (1, 2)]
SECTOR += [dict(ensemble_size=2, prior_policy=["feedback", "hard_reweight"], proof="syndrome", member_cutoff="complete_round")]


@pytest.mark.parametrize("options", SECTOR, ids=("2 passes", "2 passes, 2 paths", "4 passes", "4 passes, 2 paths", "reweighted"))
def test_a_sector_window_proves_its_rows_and_a_full_one_is_the_whole_decoder(options):
    from _helpers import SectorDecoder
    from ldpc.sector import SectorModel

    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    model, rounds = SectorModel.from_circuit(circuit), detector_rounds_from_coordinates(circuit, time_coordinate=2)
    shots, (h, logical) = circuit.compile_detector_sampler(seed=7319).sample(65), parent_matrices(model)
    expected, details = SectorDecoder(model, **options).batch_decode_correction(shots, num_threads=1, details=True)
    top = int(rounds.max()) + 1
    for window, commit in ((top, None), (top + 2, None), (3, 1), (4, 2)):
        decoder = SlidingWindowDecoder._from_sector(model, rounds, window=window, commit=commit, **options)
        physical, satisfied = rows_and_flags(decoder.batch_decode_correction(shots, num_threads=1, details=True))
        np.testing.assert_array_equal(satisfied, np.all(physical @ h.T % 2 == shots, axis=1))
        flips, flags = rows_and_flags(decoder.batch_decode(shots, num_threads=1, details=True))
        np.testing.assert_array_equal(flips, physical @ logical.T % 2)
        np.testing.assert_array_equal(flags, satisfied)
        if window >= top:
            np.testing.assert_array_equal(physical, expected)
            np.testing.assert_array_equal(satisfied, details.route != 5)
    assert shots.any() and satisfied.any()


def test_a_sector_without_an_answer_leaves_its_shot_unproved():
    stim = pytest.importorskip("stim")
    from ldpc.sector import SectorModel

    model = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) L0"), partition=[0, 1])
    decoder = SlidingWindowDecoder._from_sector(model, [0, 1], window=2, passes=4, ensemble_size=2,
                                                iterations_per_pass=[3] * 4, repair="lsd", backend="scalar")
    _, flags = rows_and_flags(decoder.batch_decode_correction(np.array([[1, 0], [0, 0]], np.uint8), num_threads=1, details=True))
    np.testing.assert_array_equal(flags, [False, True])


@pytest.mark.parametrize("keywords", (dict(window=2, commit=1), dict(window=3, commit=1), dict(window=4), dict(window=4, commit=3)),
                         ids=("2-1", "3-1", "4", "4-3"))
def test_a_vibe_window_answers_each_shot_whatever_the_batch_and_the_threads(keywords):
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    dets = circuit.compile_detector_sampler(seed=5).sample(48).astype(np.uint8)
    keywords = dict(keywords, detector_rounds=detector_rounds_from_coordinates(circuit, time_coordinate=2))
    decoder, scalar = ldpc.Vibe(circuit, **keywords), ldpc.Vibe(circuit, backend="scalar", **keywords)
    assert not decoder.explain()["window"]["full"]
    rows, flags = rows_and_flags(decoder.batch_decode(dets, num_threads=1, details=True))
    np.testing.assert_array_equal(scalar.batch_decode(dets, num_threads=2), rows)
    np.testing.assert_array_equal([scalar.decode(shot, num_threads=1) for shot in dets[:12]], rows[:12])
    for size, threads in ((48, 2), (48, 8), (1, 2), (5, 2), (17, 4)):
        parts = [rows_and_flags(decoder.batch_decode(dets[i:i + size], num_threads=threads, details=True))
                 for i in range(0, 48, size)]
        np.testing.assert_array_equal(np.vstack([part for part, _ in parts]), rows, err_msg=f"{size} on {threads}")
        np.testing.assert_array_equal(np.concatenate([part for _, part in parts]), flags, err_msg=f"{size} on {threads}")
    for shot in range(0, 48, 7):
        for threads in (0, 8):
            np.testing.assert_array_equal(decoder.decode(dets[shot], num_threads=threads), rows[shot])


def test_a_cuda_sector_window_shares_its_named_device_budgets(monkeypatch):
    """Each distinct inner decoder takes an equal share of a named ``memory_budget``; 'auto', an omitted budget and a full
    window, which has one, keep it as given, and ``repair_workspace_budget_bytes`` stays each repair's own. The inner decoders
    are only recorded, so no device is needed."""
    from ldpc import sector

    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    model = sector.SectorModel.from_circuit(circuit)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    built, budget, repair = [], 3 << 30, 768 << 20
    patch_sector_decoder(monkeypatch, lambda local, precision=None, **options: built.append(options))
    monkeypatch.setattr(SlidingWindowDecoder, "_initialise", lambda self, *args, **kwargs: None)
    for window, memory in ((3, budget), (3, 0.6), (3, "auto"), (5, budget), (3, None)):
        built.clear()
        named = {} if memory is None else dict(memory_budget=memory, repair_workspace_budget_bytes=repair)
        SlidingWindowDecoder._from_sector(model, rounds, window=window, commit=1, backend="cuda", **named)
        owners = len(built)
        assert (owners > 1) == (window < 5)
        share = memory if isinstance(memory, str) else memory and (memory // owners if isinstance(memory, int) else memory / owners)
        assert [options.get("memory_budget") for options in built] == [share] * owners
        assert not named or [options["repair_workspace_budget_bytes"] for options in built] == [repair] * owners


# Streams --------------------------------------------------------------------------------------------------------------


def test_a_session_counts_its_own_shots_and_a_closed_one_closes_no_other():
    h = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    target = np.array([[1, 0], [0, 0], [0, 1], [1, 0], [0, 0]], dtype=np.uint8)
    decoder = SlidingWindowDecoder(_SlidingWindowPlan(h, [0, 1], window=2), factory("BpDecoder"), channel_probs=[.1, .1])
    decoder.batch_decode(target, num_threads=1)
    batch = decoder.counters
    assert (batch["shots"], batch["unresolved"], batch["window_calls"]) == (5, 3, 1)
    with decoder.start_stream(2, num_threads=1) as session:
        assert (decoder.counters["shots"], decoder.counters["unresolved"]) == (2, 0)
        while session.next_round is not None:
            session.push_round(session.next_round, np.ascontiguousarray(target[:2, session.next_rows]))
        assert session.decode_ready() and session.pop_committed()["final"]
        np.testing.assert_array_equal(session.finish()[1], [False, True])
    live = decoder.counters
    assert (live["shots"], live["unresolved"], live["window_calls"]) == (2, 1, 1)
    with decoder.start_stream(2) as successor:
        session.close()
        decoder._native.stream_close(session._generation)  # as a second thread's late close of that session
        assert successor.next_round == 0
    decoder.batch_decode(target, num_threads=1)
    assert decoder.counters == batch


@pytest.mark.parametrize("chunk_shots", (None, 1100))
def test_a_cpu_stream_admits_its_call_s_chunk(chunk_shots):
    """``resolved_chunk_shots`` is the configured per-call chunk, 1,024 when ``chunk_shots`` is omitted. A live CPU
    session admits the chunk a call at its width stages: a named chunk exactly, an omitted one the larger of 1,024
    and 256 shots a worker (this model stages far below 64 MiB), so five workers admit 1,280 shots and refuse
    1,281. The admitted cohort and one shot more are tried at one, five and the default number of workers, and a
    1,280-shot batch's window calls are the windows times its chunks."""
    h, _ = chain()
    owner = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3, commit=2), factory("BpDecoder"),
                                 channel_probs=[.1] * 7, chunk_shots=chunk_shots)
    readback = owner.resolved_chunk_shots
    assert readback == (1024 if chunk_shots is None else chunk_shots)
    more = r" \(on more than four cores up to 256 for each\)" if chunk_shots is None else ""
    for threads in (1, 5, 0):
        with owner.start_stream(1, num_threads=threads):
            width = owner.counters["threads"]
        chunk = readback if chunk_shots is not None else max(readback, 256 * width)
        assert chunk == 1280 or chunk_shots is not None or width != 5
        with owner.start_stream(chunk, num_threads=threads) as session:
            assert session.shots == chunk
        with pytest.raises(RuntimeError, match=rf"^a stream of {chunk + 1:,} shots is more than this decoder takes: open "
                                               rf"a stream for at most {readback:,} shots{more}, or "
                                               rf"decode the record with batch_decode$"):
            owner.start_stream(chunk + 1, num_threads=threads)
        if threads:
            owner.batch_decode(np.zeros((1280, 6), np.uint8), num_threads=threads)
            assert owner.counters["window_calls"] == owner.plan.window_count * -(-1280 // chunk), (threads, width)


def test_a_round_reads_the_same_in_every_layout_and_step_by_step():
    """A round as uint8, bool or wider integers, by rows, by columns or with a stride: the same results, in new arrays of
    the same types, and an entry of 2 is refused in each."""
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                     after_clifford_depolarization=.01, before_measure_flip_probability=.01)
    dets = circuit.compile_detector_sampler(seed=5).sample(16).astype(np.uint8)
    decoder = ldpc.BpLsdDecoder(circuit, window=3, commit=1)

    def strided(rows):
        wide = np.full((2 * len(rows), 2 * rows.shape[1]), 7, np.uint8)
        wide[::2, ::2] = rows
        return wide[::2, ::2]

    def steps(stream, rows):
        stream.push_round(stream.next_round, rows)
        while stream.decode_ready():
            yield stream.pop_committed()

    layouts = {"rows": np.ascontiguousarray, "columns": np.asfortranarray, "strided": strided, "list": np.ndarray.tolist,
               "reversed": lambda rows: rows[::-1, ::-1].copy()[::-1, ::-1],
               "int64": lambda rows: rows.astype(np.int64), "int8": lambda rows: rows.astype(np.int8)}
    truths = {"bool": lambda rows: rows != 0, "bool columns": lambda rows: np.asfortranarray(rows != 0),
              "bool of other bytes": lambda rows: (rows * np.uint8(6)).view(np.bool_)}
    results = {}
    for name, layout in {**layouts, **truths, "steps": np.asarray}.items():
        with decoder.start_stream(len(dets)) as stream:
            packets = []
            while stream.next_round is not None:
                rows = np.ascontiguousarray(dets[:, stream.next_rows])
                if name in layouts:
                    two = rows.copy()
                    two[-1, -1] = 2
                    with pytest.raises(ValueError, match="^syndrome entries must be binary$"):
                        stream.push(layout(two))
                packets += steps(stream, rows) if name == "steps" else stream.push(layout(rows))
            results[name] = [*packets, dict(zip(("flips", "proved"), stream.finish()))]
    shapes = {"columns": (np.int32, 1), "corrections": (np.uint8, 2), "logical_delta": (np.uint8, 2), "satisfied": (np.bool_, 1),
              "flips": (np.uint8, 2), "proved": (np.bool_, 1)}
    for name, packets in results.items():
        assert len(packets) == len(results["rows"]) > 2, name
        for packet, expected in zip(packets, results["rows"]):
            assert packet.keys() == expected.keys()
            for key, value in packet.items():
                np.testing.assert_array_equal(value, expected[key], err_msg=f"{name}: {key}")
                if key in shapes:
                    assert (value.dtype, value.ndim) == shapes[key] and value.flags.writeable and value.flags.c_contiguous
    for layout in {**layouts, **truths}.values():
        np.testing.assert_array_equal(results["rows"][-1]["flips"], decoder.batch_decode(layout(dets)))


def check_push(name, backend):
    """``push`` over a whole record: the batch's predictions and proofs, each window from the push of its last round,
    and refused rounds not taken."""
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=8,
                                     after_clifford_depolarization=.004, before_measure_flip_probability=.004)
    dets = circuit.compile_detector_sampler(seed=7).sample(64)
    times = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    decoder = getattr(ldpc, name)(circuit, window=4, commit=2, backend=backend)
    predicted, proved = rows_and_flags(decoder.batch_decode(dets, details=True))
    windows = decoder._decoder.plan.windows
    with decoder.start_stream(len(dets)) as stream:
        commits, pushes = [], 0
        while (number := stream.next_round) is not None:
            stream.next_rows[:] = -1  # each read is the caller's own copy
            np.testing.assert_array_equal(stream.next_rows, np.flatnonzero(times == number))
            rows = dets[:, stream.next_rows]
            two = rows.astype(np.uint8)
            two[0, 0] = 2
            for refused in (rows[:, 1:], rows[1:], two):  # a refused round is not taken
                with pytest.raises(ValueError):
                    stream.push(refused)
                assert stream.next_round == number
            packets = stream.push(rows)
            assert [(packet["window"], packet["final"]) for packet in packets] == [
                (index, index == len(windows) - 1) for index, window in enumerate(windows) if window["end"] == number + 1]
            commits += packets
            pushes += 1
        assert stream.next_rows.shape == (0,) and stream.next_rows.dtype == np.int32
        with pytest.raises(ValueError, match=r"^every round is in; finish\(\) returns the predictions$"):
            stream.push(rows)
        streamed, flags = stream.finish()
    assert 1 < len(commits) == len(windows) < pushes
    np.testing.assert_array_equal(streamed, predicted)
    np.testing.assert_array_equal(flags, proved)
    np.testing.assert_array_equal(np.bitwise_xor.reduce([commit["logical_delta"] for commit in commits]), predicted)


@pytest.mark.parametrize("name", ("Vibe", "BpLsdDecoder"))
def test_push_gives_a_round_and_returns_the_windows_it_completes(name):
    check_push(name, "auto")


@pytest.mark.parametrize("make", (list, lambda s: s.astype(bool), lambda s: s.astype(np.int64), lambda s: np.repeat(s, 2)[::2]))
def test_one_shot_takes_every_form_of_a_row(make):
    h, s = chain()
    decoder = ldpc.BpLsdDecoder(h, detector_rounds=range(6), window=4, commit=2, channel_probs=np.linspace(.03, .21, 7),
                                logical_observables=np.ones((1, 7), np.uint8))
    rows, details = decoder.batch_decode(s, details=True)
    corrections = decoder.batch_decode_correction(s)
    for k, shot in enumerate(s):
        np.testing.assert_array_equal(decoder.decode(make(shot), num_threads=k % 3), rows[k])
        assert decoder.converged is bool(details.converged[k])
        np.testing.assert_array_equal(decoder.decode_correction(make(shot)), corrections[k])
    for call in (decoder.decode, decoder.decode_correction):
        for wrong in (s, 1):
            with pytest.raises(ValueError, match="^syndrome must be a one-dimensional array$"):
                call(wrong)
        for wrong, sentence in [(-1, "num_threads must be non-negative"), (2**31, r"num_threads must be in \[.*2147483647\]"),
                                *((value, "num_threads must be an integer") for value in (None, True, 1.5, "2"))]:
            with pytest.raises(ValueError, match=f"^{sentence}$"):
                call(s[9], num_threads=wrong)
