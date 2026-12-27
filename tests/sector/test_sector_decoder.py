"""The sector decoder (``ldpc.sector``): its compiled model, the proof of every correction on every route, its options with
their read-backs and refusals, its numeric stores, and its repair of the shots that no path proves.

``test_sector_classification.py`` holds the split of the detectors, ``test_sector_pass_plans.py`` the visits and budgets.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import sys
import warnings

import numpy as np
import pytest

import ldpc
stim = pytest.importorskip("stim")

from ldpc import _core  # noqa: E402
from ldpc.dem import compile_dem  # noqa: E402
from ldpc.schedules import AxisScheduleSpec  # noqa: E402
from ldpc.sector import SECTOR_ROUTES, SectorModel  # noqa: E402
from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates  # noqa: E402
from _circuits import circuit as packaged_circuit, circuit_syndromes, parent_matrices, surface_circuit  # noqa: E402
from _helpers import (  # noqa: E402
    all_syndromes, dense_pcm, SectorDecoder, skip_unless_frozen_stim_inputs_hold, skip_without_cuda)

ZERO, THRESHOLD, LIFT, REPAIR, FALLBACK, UNRESOLVED = range(6)


@pytest.fixture(scope="module")
def surface() -> SectorModel:
    return SectorModel.from_circuit(surface_circuit(p=5e-3))


def _sample(circuit: stim.Circuit, shots: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    dets, obs = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return dets.astype(np.uint8), obs.astype(np.uint8)


# ---------------------------------------------------------------------------
# the compiled model
# ---------------------------------------------------------------------------
def test_the_model_keeps_each_error_and_projects_it_on_its_sectors() -> None:
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3")
    model, whole = SectorModel.from_circuit(circuit), compile_dem(circuit)
    labels, census = model.partition.labels, model.census
    # The errors that flip a detector are the columns of the whole matrix, in its order.
    touching = [index for index, parent in enumerate(model.parents) if parent.detectors]
    np.testing.assert_array_equal(parent_matrices(model)[0][:, touching], dense_pcm(whole.check_matrix))
    np.testing.assert_allclose([model.parents[index].probability for index in touching], whole.channel_probs)
    sides = [{int(labels[detector]) for detector in parent.detectors} for parent in model.parents]
    assert census["single_sector_parents"] == [sides.count({0}), sides.count({1})] and census["mixed_parents"] == sides.count({0, 1}) > 0
    assert census["detector_silent_parents"] == sides.count(set()) and census["stochastic_parents"] == len(sides)
    for sector in (0, 1):
        matrix, rows = model.sector_matrix(sector, dense=True), model.sector_detectors(sector)
        ends, members = model.interface(sector)
        assert matrix.shape == ((12, 6)[sector], model.native.group_counts[sector])
        for group in range(matrix.shape[1]):
            for member in members[ends[group]:ends[group + 1]]:
                flips = model.parents[model.native.original_index[member]].detectors
                assert rows[np.flatnonzero(matrix[:, group])].tolist() == sorted(d for d in flips if labels[d] == sector)
                assert model.parent_groups()[sector][member] == group
        assert f"\n  sector {sector}: " in model.describe()
    assert repr(model).startswith("SectorModel(")


# ---------------------------------------------------------------------------
# every correction proves its syndrome, on every route
# ---------------------------------------------------------------------------
_FOUR = dict(passes=4, ensemble_size=2, iterations_per_pass=[6, 6, 6, 6])
_FIRST = dict(passes=4, ensemble_size=4, interface_rule="minsum", stop_at_first_valid_path=True)
_ROUTES = {
    "exact": _FOUR,
    "exact vertical": dict(_FOUR, axes="vertical"),
    "minsum": dict(_FOUR, interface_rule="minsum", repair="osd", _fallback="full_osd"),
    "minsum vertical": dict(_FOUR, axes="vertical", interface_rule="minsum", repair="osd", _fallback="full_osd"),
    "whole LSD": dict(_FIRST, iterations_per_pass=[1, 1, 1, 1], repair=None, _fallback="full_lsd"),
    "no repair": dict(_FIRST, iterations_per_pass=[1, 1, 1, 1], repair=None),
    "own visits": dict(ensemble_size=2, _path_visit_options=[[2, 4, 0], [4, 4, 1]], precision="f32"),
    "first path": _FIRST,
    "i8": dict(precision="i8"),
    "i8 minsum vertical": dict(precision="i8", interface_rule="minsum", axes="vertical"),
    "cold": dict(warm=False),
    "first valid pass": dict(passes=4, stop_at_first_valid=True),
    "f64 flat": dict(precision="f64", ensemble_size=3, layered=False),
    "f64 minsum": dict(precision="f64", interface_rule="minsum"),
    "f64 minsum vertical": dict(precision="f64", interface_rule="minsum", axes="vertical"),
    "f64 cold vertical": dict(precision="f64", axes="vertical", passes=4, warm=False),
}


@pytest.mark.parametrize("name", _ROUTES)
def test_every_correction_proves_its_syndrome_on_every_route(surface: SectorModel, name: str) -> None:
    """The scalar body, the lanes, a team of two and a single shot in any binary form give one row and one route."""
    dets, obs = map(np.concatenate, zip(_sample(surface_circuit(p=5e-3), 200, seed=52), _sample(surface_circuit(p=3e-2), 200, seed=53)))
    decoder = SectorDecoder(surface, **_ROUTES[name])
    bits, details = decoder.batch_decode_correction(dets, num_threads=2, details=True)
    counters, solved, routes = decoder.counters, details.converged, details.route
    h, logical = parent_matrices(surface)
    np.testing.assert_array_equal(bits[solved] @ h.T % 2, dets[solved])
    np.testing.assert_array_equal(solved, routes != UNRESOLVED)
    # These count shots; sector_repair_valid and full_fallback_valid count the valid solves.
    shots = np.bincount(routes, minlength=6)
    assert [counters[key] for key in ("shots", "zero_syndrome", "threshold_valid", "lift_valid", "sector_repair_routes",
                                      "full_fallback_routes", "unresolved")] == [400, *shots]
    last = {"whole LSD": FALLBACK, "no repair": UNRESOLVED}.get(name, REPAIR)  # where a shot that no path proves ends
    assert shots[last] > 4 and shots[[THRESHOLD, LIFT]].min() > 50 and shots[[ZERO, THRESHOLD, LIFT, last]].sum() == 400
    predicted, again = decoder.batch_decode(dets, num_threads=2, details=True)
    np.testing.assert_array_equal(again.route, routes)
    np.testing.assert_array_equal(predicted, bits @ logical.T % 2)
    assert np.any(predicted != obs, axis=1)[:200].mean() < 0.06  # 0.016 on average, 0.10 without a decoder
    scalar = SectorDecoder(surface, backend="scalar", **_ROUTES[name])
    assert scalar.lane_width == 1 and scalar.kernel_name == "scalar"
    for one, given in ((scalar, dets), (decoder, dets.astype(bool)), (decoder, (2 * dets).view(bool))):
        rows, again = one.batch_decode_correction(given, num_threads=1, details=True)
        np.testing.assert_array_equal(rows, bits)
        np.testing.assert_array_equal(again.route, routes)
    forms = (np.asarray, lambda row: np.repeat(row, 2)[::2], lambda row: row.astype(bool), lambda row: row.astype(np.int64), list)
    for shot in range(0, 400, 13):
        given = forms[shot % len(forms)](dets[shot])
        np.testing.assert_array_equal(decoder.decode_correction(given, num_threads=1), bits[shot])
        assert decoder.last_result["route"] == SECTOR_ROUTES[routes[shot]]
        np.testing.assert_array_equal(decoder.decode_correction(given, num_threads=2), bits[shot])
        np.testing.assert_array_equal(decoder.decode(given), predicted[shot])


def test_a_syndrome_that_is_not_binary_or_has_another_length_is_refused(surface: SectorModel) -> None:
    """By its value where NumPy reads integers and by its type elsewhere, before a cast could make 256 a 0."""
    decoder, checks = SectorDecoder(surface), surface.detector_count
    for value in (2, 256, -256, 2**63, 0.5, np.nan, np.inf):
        row = np.asarray([0, value] + [0] * (checks - 2))
        words = "^syndrome entries must be binary$" if row.dtype.kind in "iu" else "must have an integer or boolean dtype$"
        for given in (row, np.repeat(row, 2)[::2], row.tolist(), *([row.astype(np.uint8)] if value == 2 else [])):
            for call, shot in ((decoder.decode, given), (decoder.decode_correction, given), (decoder.batch_decode, [given]),
                               (decoder.batch_decode_correction, np.asarray(given)[None])):
                with pytest.raises(ValueError, match=words):
                    call(shot)
    for given in (np.zeros(checks + 1, np.uint8), np.zeros(2 * checks + 2, np.uint8)[::2], [0] * (checks + 1)):
        for call in (decoder.decode, decoder.decode_correction):
            with pytest.raises(ValueError, match="syndrome length does not match the model's detector count"):
                call(given)


def test_four_passes_decode_as_well_as_the_whole_matrix() -> None:
    circuit = surface_circuit(p=2e-3)
    dets, obs = _sample(circuit, 3000, seed=5)
    model = SectorModel.from_circuit(circuit)

    def failures(decoder) -> tuple[float, float]:
        """The share of shots with a wrong flip or no proof, and that of the shots without a proof."""
        rows, details = decoder.batch_decode(dets, num_threads=2, details=True)
        return np.mean(np.any(rows != obs, axis=1) | ~details.converged), np.mean(~details.converged)

    whole, open_whole = failures(ldpc.BpLsdDecoder(circuit, max_iterations=30))
    separate, _ = failures(SectorDecoder(model, passes=2, iterations_per_pass=[10, 10]))
    assert whole < 0.1 and open_whole == 0
    for fallback in ("none", "full_lsd"):
        four, unresolved = failures(SectorDecoder(model, passes=4, iterations_per_pass=[10] * 4, _fallback=fallback))
        assert four < 3 * whole + 0.02 and four <= separate + 0.01 and unresolved < 0.02


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_the_paths_keep_their_orders(axis: str) -> None:
    """A path is the same in a larger ensemble. The first of an unlayered one visits in the matrix's order; each odd path of
    a layered one visits its partner's colour blocks backwards, the units of a block ascending."""
    model = SectorModel.from_circuit(surface_circuit(5, p=1e-3))
    options = dict(precision="f32", axes=axis)
    flat, more, layered = (SectorDecoder(model, ensemble_size=paths, layered=layers, **options)
                           for paths, layers in ((3, False), (5, False), (6, True)))
    for sector in (0, 1):
        matrix = model._sector_matrix(sector, rewritten=True, format="pcm")
        units = matrix.check_count if axis == "horizontal" else matrix.bit_count
        assert flat.path_order(0, sector).tolist() == list(range(units))
        assert sorted(flat.path_order(2, sector)) == list(range(units)) != flat.path_order(2, sector).tolist()
        np.testing.assert_array_equal(more.path_order(2, sector), flat.path_order(2, sector))
        layers = AxisScheduleSpec.coloured(matrix, axis=axis).layers
        for path in (0, 2, 4):
            order, partner = (layered.path_order(index, sector).tolist() for index in (path, path + 1))
            blocks = sorted(layers, key=lambda layer: order.index(min(layer)))
            assert order == [unit for layer in blocks for unit in sorted(layer)]
            assert partner == [unit for layer in reversed(blocks) for unit in sorted(layer)]
    with pytest.raises(ValueError):
        flat.path_order(3, 0)


def test_a_zero_syndrome_is_answered_at_once_unless_an_error_is_likelier_than_not() -> None:
    """There flipping nothing is a worse proof of the zero syndrome than that error itself."""
    text = "error(0.01) D0\nerror(0.01) D1\ndetector(0, 0, 0, 0) D0\ndetector(1, 0, 0, 3) D1"
    for more, route, bits, words in (("", "zero_syndrome", [0, 0], "answered as f = 0"),
                                     ("\nerror(0.9) L0", "threshold", [0, 0, 1], "not short-cut")):
        model = SectorModel.from_dem(stim.DetectorErrorModel(text + more))
        decoder = SectorDecoder(model)
        assert decoder.decode_correction([0, 0]).tolist() == bits and decoder.last_result["route"] == route
        assert decoder.last_result["valid"] and (decoder.last_result["cost"] < 0) == bool(more)
        assert model.census["negative_llr_parents"] == bool(more) and words in decoder.explain()["description"]


def test_the_lift_takes_the_cheaper_of_two_twin_parents() -> None:
    """Two parents with one detector set and different observable flips sit in one group; the lift takes the cheaper,
    so a whole-syndrome correction through that group follows the likelier parent, whichever the model lists first."""
    dem = stim.DetectorErrorModel("error(0.01) D0 D1 L0\nerror(0.1) D0 D1\nerror(0.05) D1 D2\nerror(0.05) D2\nerror(0.05) D0")
    model = SectorModel.from_dem(dem, partition=np.zeros(3, np.uint8))
    decoder = ldpc.Vibe(model, proof="syndrome", prior_policy=["feedback"] * 8, _stop_at_first_valid=False)
    # D0 D2: the likelier twin with D1 D2 (0.005) outweighs the two single faults (0.0025) and the unlikely twin.
    np.testing.assert_array_equal(decoder.decode([1, 0, 1]), [0])


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------
_OPTIONS = (
    dict(ensemble_size=2, seed=3, _layered_colouring="Dsatur", correction_limit=1, stop_at_first_valid=True),
    dict(passes=6, ensemble_size=2, axes="vertical", interface_rule="minsum", repair=None, _fallback="full_lsd",
         backend="scalar", direction="sector_1_first"),
    dict(repair="osd", _fallback="full_lsd", bits_per_step=2, _candidate_tie_shift=3),
    dict(repair="lsd", _prior_policy="fixed_marginals", passes=3, direction="alternate"),
    dict(ensemble_size=2, stop_at_first_valid_path=True, _min_feedback_visits=1, failure_aggregate="first_two"),
    dict(ensemble_size=2, _path_visit_options=[[3, 5, 0], [2, 4, 1]], stop_at_first_valid_path=True, failure_aggregate="combined"),
    dict(llr_history="round_minimum", direction="sector_0_first", passes=2),
    dict(precision="i8", fractional_bits="auto", direction="logical_support"),
)


@pytest.mark.parametrize("given", _OPTIONS, ids=range(len(_OPTIONS)))
def test_the_options_read_back_and_build_the_same_decoder_in_any_case(surface: SectorModel, given: dict) -> None:
    read = SectorDecoder(surface, **given).explain()["options"]
    assert {key: read[key] for key in given if given[key] != "auto"} == {key: value for key, value in given.items() if value != "auto"}
    assert given.get("fractional_bits") != "auto" or type(read["fractional_bits"]) is int
    assert SectorDecoder(surface, **read).explain()["options"] == read
    spelled = {key: value.upper() if isinstance(value, str) and key not in ("precision", "fractional_bits", "backend") else value
               for key, value in given.items()}
    assert SectorDecoder(surface, **spelled).explain()["options"] == read
    if "llr_history" in given:  # a native enum member names its word
        spelled["llr_history"] = _core.LlrHistoryMode.RoundMinimum
        assert SectorDecoder(surface, **spelled).explain()["options"] == read


def test_the_defaults(surface: SectorModel) -> None:
    decoder = SectorDecoder(surface)
    options = decoder.explain()["options"]
    default = dict(ensemble_size=8, layered=True, axes="horizontal", passes=3, interface_rule="exact", prior_policy="feedback",
                   stop_at_first_valid_path=False, repair="lsd", refinement=0, failure_aggregate="both", bits_per_step=1,
                   _candidate_tie_shift=0, _repair_prior_residual=False)
    assert {key: options[key] for key in default} == default
    assert decoder.explain()["repair"] == "every_path" and SectorDecoder(surface, repair=None).explain()["repair"] == "none"
    assert SectorDecoder(surface, _path_visit_options=[[3, 5, 0], [3, 5, 1]]).ensemble_size == 2


CUDA_OPTIONS = dict(device_id=0, chunk_shots=256, repair_workspace_budget_bytes=1 << 20, use_cuda_graph=False, node_lane_mode="force",
                    cooperative_threads=32, stream_chunks=False, collect_statistics=True, memory_budget=1 << 30)
_LSD = r"^sector: LSD options \(bits_per_step, candidate_tie_shift, refinement\) require repair='lsd' or the full_lsd fallback$"
_ROWS = "failure_aggregate chooses the repair rows"


@pytest.mark.parametrize("options,words", [
    (dict(passes=1), "passes must be >= 2"), (dict(ensemble_size=0), "ensemble_size|paths"), (dict(axes="diagonal"), "axis|axes"),
    (dict(interface_rule="lut"), "interface_rule"), (dict(repair="sector_osd"), "repair"), (dict(_fallback="lsd"), "fallback"),
    (dict(backend="gpu"), "backend"), (dict(min_sum_clamp=31.0), "clamp"), (dict(precision="i16", fractional_bits=4), "fractional"),
    (dict(iterations_per_pass=[1, 2, 1], local_check_interval=3), "local_check_interval"),
    (dict(failure_aggregate="combined"), _ROWS), (dict(stop_at_first_valid_path=True, ensemble_size=1, failure_aggregate="first_two"), _ROWS),
    (dict(repair=None, stop_at_first_valid_path=True, ensemble_size=2, failure_aggregate="first_two"), _ROWS),
    (dict(stop_at_first_valid=True, correction_limit=2, failure_aggregate="combined"), _ROWS),
    (dict(stop_at_first_valid_path=True, failure_aggregate="mean"), "failure_aggregate must be 'first_two', 'combined' or 'both'"),
    (dict(llr_history="minimum"), "llr_history must be 'final' or 'round_minimum'"),
    (dict(llr_history="round_minimum", _fallback="full_lsd"), "does not combine with fallback"),
    # Two passes from both marginals read no message of the other sector.
    (dict(passes=2, warm=False), "warm = False has no effect in the no-exchange mode"),
    (dict(passes=2, stop_at_first_valid=True), "stop_at_first_valid has no effect in the no-exchange mode"),
    (dict(repair="osd", bits_per_step=2), _LSD), (dict(repair=None, bits_per_step=2), _LSD), (dict(repair="osd", _candidate_tie_shift=1), _LSD),
    (dict(bits_per_step=0), "bits_per_step must be at least 1"),
    (dict(precision="f64", _force_lane_width=8), "lane widths 1 and 4"), (dict(_force_lane_width=3), "lane"),
    (dict(precision="f64", backend="scalar", _force_lane_width=4), "float64 lane width 4"),
    *((dict([option]), f"^CUDA execution options require backend='cuda': {option[0]}$") for option in CUDA_OPTIONS.items()),
    (dict(stream_chunks=True, device_id=0, backend="scalar"), "^CUDA execution options require backend='cuda': device_id, stream_chunks$"),
    *((dict(backend="cuda", cooperative_threads=threads), "cooperative_threads must be one of") for threads in (48, 32.0, True)),
    (dict(prior_policy="fixed_marginals"), "^SectorDecoder: prior_policy='fixed_marginals' is not a public value$"),
], ids=str)
def test_an_option_without_a_meaning_is_refused(surface: SectorModel, options: dict, words: str) -> None:
    assert tuple(CUDA_OPTIONS) == ldpc._sector.keywords._CUDA_OPTIONS
    for door in (SectorDecoder, SectorDecoder._validate_preparation):
        with pytest.raises(ValueError, match=words):
            door(surface, **options)


def test_an_unknown_keyword_is_refused_at_every_door(surface: SectorModel) -> None:
    unknown = "^SectorDecoder got an unexpected keyword argument 'nonsense'$"
    rounds = detector_rounds_from_coordinates(surface_circuit(), time_coordinate=2)
    native = [getattr(_core, name) for name in ("_SectorDecoderF32", "_SectorDecoderF64", "_SectorDecoderCuda", "_SectorDecoderCudaF64")
              if hasattr(_core, name)]
    for door in (lambda **more: SectorDecoder(surface, **more),
                 lambda **more: SlidingWindowDecoder._from_sector(surface, rounds, window=2, **more),
                 *(lambda build=build, **more: build(surface.native, ensemble_size=2, stop_at_first_valid_path=False, **more)
                   for one in native for build in (one, one._validate))):
        with pytest.raises(ValueError, match=unknown):
            door(nonsense=1)
    for hook in ("fallback", "min_feedback_visits", "explicit_orders"):  # private: known by its underscore alone
        with pytest.raises(TypeError, match=rf"^SectorDecoder\(\) got an unexpected keyword '{hook}'$"):
            SectorDecoder(surface, **{hook: 1})
    with pytest.raises(TypeError):
        SectorDecoder(object())  # type: ignore[arg-type]
    assert not hasattr(ldpc, "SectorDecoder")


# ---------------------------------------------------------------------------
# numeric stores
# ---------------------------------------------------------------------------
def test_an_omitted_precision_resolves_the_cpu_store(surface: SectorModel) -> None:
    """A soft path runs int16 and a hard path float; the round-minimum history keeps float unless a store is named."""
    dets, _ = _sample(surface_circuit(p=5e-3), 64, seed=9)
    mixed, minimum = dict(prior_policy=["feedback", "hard_reweight"] * 2), dict(llr_history="round_minimum")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The eight default paths against the host's cores: a host fact, pinned in test_path_capacity.py.
        warnings.simplefilter("ignore", ldpc.PathOversubscriptionWarning)
        for options, precision, stores in (({}, "i16", "i16"), (dict(prior_policy="hard_reweight"), "f32", "f32"),
                                           (mixed, "f32", ["i16", "f32"] * 2), (minimum, "f32", "f32"), ({**mixed, **minimum}, "f32", "f32")):
            omitted, named = SectorDecoder(surface, **options), SectorDecoder(surface, precision=stores, **options)
            assert omitted.precision == named.precision == precision
            assert omitted.explain()["options"]["precision"] == stores or stores == precision
            assert omitted.explain()["precision_default"] and named.explain()["precision_default"] is None
            (rows, details), (want, wanted) = (one.batch_decode_correction(dets, num_threads=1, details=True) for one in (omitted, named))
            np.testing.assert_array_equal(rows, want)
            np.testing.assert_array_equal(details.route, wanted.route)
    assert SectorDecoder(surface).fractional_bits == 6
    assert SectorDecoder(surface, precision="i16", **minimum).precision == "i16"
    assert SectorDecoder(surface, precision="f32").quantization is None


def test_float64_runs_four_avx2_lanes_or_two_neon_lanes_and_a_single_shot_in_the_scalar_body(surface: SectorModel) -> None:
    lanes = {"neon": (2, "neon"), "avx2": (4, "avx2"), "avx512": (4, "avx2")}.get(SectorDecoder(surface).kernel_name, (1, "scalar"))
    decoder = SectorDecoder(surface, precision="f64")
    assert (decoder.lane_width, decoder.kernel_name) == lanes and decoder.explain(4096)["lane_width"] == lanes[0]
    assert (decoder.explain(1)["effective_executor"], decoder.explain(1)["lane_width"]) == ("scalar", 1)
    decoder.decode_correction(np.ones(surface.detector_count, np.uint8))
    assert (decoder.counters["kernel"], decoder.counters["lane_width"]) == ("scalar", 1)


def test_the_precision_decides_the_exact_arithmetic(surface: SectorModel) -> None:
    """float32 with the exact interface and llr_cap <= 60 runs the lane form wherever a visit consumes a publication, and
    the double form elsewhere."""
    for form, cases in (("lane", ({}, dict(precision="i16"), dict(ensemble_size=3, passes=4),
                                  dict(ensemble_size=2, _path_visit_options=[[2, 4, 0], [4, 4, 1]]))),
                        ("double", (dict(precision="f64"), dict(interface_rule="minsum"), dict(passes=2),
                                    dict(_prior_policy="fixed_marginals"), dict(llr_cap=80.0),
                                    dict(ensemble_size=2, _path_visit_options=[[2, 4, 0], [2, 4, 1]])))):
        for options in cases:
            decoder = SectorDecoder(surface, **{"precision": "f32", **options})
            assert decoder.explain()["numerical_policy"]["exact_math"] == form, options


# ---------------------------------------------------------------------------
# the repair of the shots no path proves
# ---------------------------------------------------------------------------
def test_one_worker_holds_what_the_workspace_reports(surface: SectorModel) -> None:
    decoder = SectorDecoder(surface)
    if decoder.worker_cap < 2:
        pytest.skip("one worker cannot tell one worker's bytes from a sum over workers")
    dets, _ = _sample(surface_circuit(p=5e-3), 512)
    held = [(decoder.batch_decode_correction(dets, num_threads=threads), decoder.workspace_bytes)[1] for threads in (1, 4)]
    assert held[0] == held[1] > 0


# The bytes of the default route (cost selection, a repair of every path that proves nothing, and on a shot no path proves
# of each path's first checkpoint too).
@pytest.mark.parametrize("options,digest", [({}, "2e8742fff1aece86"),
                                            (dict(interface_rule="minsum", ensemble_size=4, repair="osd"), "6e85120ac16ba70c")],
                         ids=["exact", "minsum_osd"])
def test_cost_selection_keeps_its_bytes(options: dict, digest: str) -> None:
    skip_unless_frozen_stim_inputs_hold()
    circuit = surface_circuit(5, p=3e-3)
    decoder = SectorDecoder(SectorModel.from_circuit(circuit), precision="f32", **options)
    bits, details = decoder.batch_decode_correction(_sample(circuit, 600, seed=5)[0], num_threads=4, details=True)
    assert decoder.explain()["repair"] == "every_path" and REPAIR in details.route
    assert hashlib.sha256(np.ascontiguousarray(bits).tobytes() + details.route.tobytes()).hexdigest()[:16] == digest


#: Two paths of one iteration a sector, whose failed rows OSD repairs: the row of the first two joins both.
_ONE_ROW = dict(precision="f64", axes="horizontal", interface_rule="minsum", ensemble_size=2, passes=2, iterations_per_pass=[1, 1],
                stop_at_first_valid_path=True, stop_at_first_valid=False, failure_aggregate="first_two", repair="osd", layered=False)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_a_row_repair_normalises_a_path_of_huge_and_of_subnormal_entries(backend: str) -> None:
    skip_without_cuda(backend)
    # Both failed paths read about [1e200, log 11, 0, 0]: normalised, parent 1 keeps a positive weight, so OSD
    # flips parent 2 and predicts [1, 0]. A norm that overflows would zero the row and flip parent 1.
    huge = SectorModel._from_dem(stim.DetectorErrorModel("error(0.1) D0\nerror(0.01) D1\nerror(0.1) D1 L0\nerror(0.1) D1 L1"),
                                 partition=[0, 0], decomposition="parent")
    decoder = SectorDecoder(huge, llr_cap=1e200, backend=backend, **_ONE_ROW)
    np.testing.assert_array_equal(decoder.batch_decode(np.array([[0, 1]], np.uint8)), [[1, 0]])
    # Under a cap of 1e-310 every failed path's posteriors are subnormal, too small for their inverse norm:
    # divided by their scaled norm, the rows are the 1e-300 cap's rows, so OSD repairs the same correction.
    tiny = SectorModel._from_dem(stim.DetectorErrorModel(
        "error(0.1) D1 D2 D0 L0\nerror(0.2) D0 D2 D1\nerror(0.05) D2 D1\nerror(0.2) D1 L0\nerror(0.2) D0 D1\nerror(0.2) D1"),
        partition=[0, 0, 0], decomposition="parent")
    (subnormal, _), (normal, details) = (
        SectorDecoder(tiny, llr_cap=cap, min_sum_offset=0, backend=backend, **_ONE_ROW).batch_decode_correction(
            np.array([[0, 0, 1]], np.uint8), details=True) for cap in (1e-310, 1e-300))
    assert details.route.tolist() == [REPAIR]
    np.testing.assert_array_equal(subnormal, normal)


def test_a_row_repair_of_an_all_zero_path_raises_no_invalid_operation() -> None:
    # Both degree-two checks send zero messages, so each path's row is all zero: its L2 normalisation keeps the
    # row as it reads without dividing zero by zero, and leaves FE_INVALID clear on the calling thread.
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "aarch64"):
        pytest.skip("reads glibc's floating-point flags")
    libc, fe_invalid = ctypes.CDLL(None), 0x01
    libc.feclearexcept.argtypes = libc.fetestexcept.argtypes = [ctypes.c_int]
    model = SectorModel._from_dem(stim.DetectorErrorModel("error(0.5) D0 L0\nerror(0.5) D0 D1\nerror(0.5) D1"),
                                  partition=[0, 0], decomposition="parent")
    decoder = SectorDecoder(model, min_sum_offset=1, **_ONE_ROW)
    libc.feclearexcept(fe_invalid)
    _, details = decoder.batch_decode_correction(np.array([[1, 0]], np.uint8), num_threads=1, details=True)
    assert libc.fetestexcept(fe_invalid) == 0 and details.route.tolist() == [REPAIR]


def test_two_passes_repair_their_one_checkpoint_once() -> None:
    circuit = surface_circuit(p=0.03)
    dets, _ = _sample(circuit, 128, seed=415)
    for repair in ("lsd", "osd"):
        decoder = ldpc.Vibe(circuit, passes=2, iterations_per_pass=[1, 1], proof="syndrome", _stop_at_first_valid=False,
                            prior_policy=["feedback"] * 4, repair=repair)
        for threads in (1, 4):
            decoder.batch_decode_correction(dets, num_threads=threads)
            counters = decoder.counters
            assert counters["sector_repairs"] > 0 == counters["checkpoint0_repairs"]
            assert counters["passes_run"] == 2 * counters["paths_started"]


def test_a_shot_without_an_end_keeps_the_repair_of_its_first_stages() -> None:
    """Every data error here is a Y, which sets a group of both sectors at once, so what a path ends with can stand for no
    set of errors. The first stages are then repaired, with the joint repair as without it."""
    circuit = stim.Circuit(str(stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=5, rounds=5, before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.01)).replace("DEPOLARIZE1", "Y_ERROR"))
    shot = np.zeros(circuit.num_detectors, np.uint8)
    shot[[47, 51, 57, 76, 81]] = 1
    decoder = ldpc.Vibe(circuit, proof="syndrome")
    assert decoder.batch_decode(shot[None], details=True)[1].converged.all()
    for threads in (1, 4):
        decoder.decode(shot, num_threads=threads)
        assert decoder.last_result["valid"], threads


@pytest.mark.parametrize("rows,solves", (("both", 4), ("combined", 2), ("first_two", 2)))
def test_a_shot_no_path_proves_is_repaired_once_a_row_and_reads_back_as_path_0(rows: str, solves: int) -> None:
    circuit = surface_circuit(5, p=6e-3)
    model = SectorModel.from_circuit(circuit)
    dets, _ = _sample(circuit, 200, seed=11)
    decoder = SectorDecoder(model, failure_aggregate=rows, **_FIRST)
    assert decoder.explain()["repair"] == ("rows: first_two" if rows == "first_two" else f"rows: {rows}, secs")
    bits, details = decoder.batch_decode_correction(dets, num_threads=4, details=True)
    assert np.count_nonzero(details.route == REPAIR) > 5
    np.testing.assert_array_equal(bits @ parent_matrices(model)[0].T % 2, dets)
    for shot, route in enumerate(details.route):
        np.testing.assert_array_equal(decoder.decode_correction(dets[shot]), bits[shot])
        result, repairs = decoder.last_result, decoder.counters["sector_repairs"]
        assert result["route"] == SECTOR_ROUTES[route] and repairs <= (solves if route == REPAIR else 0)
        assert route != REPAIR or result["path"] == 0


# A toy model on which many shots stay unresolved under first-valid selection over two paths.
_TIE_MODEL = ("error(0.155) D3 L0\nerror(0.350) D0\nerror(0.341) D1 D2 D3\nerror(0.183) D0 D3 D6\n"
              "error(0.110) D0 D7\nerror(0.244) D0 D1\nerror(0.308) D1 D4 L0\nerror(0.186) D5 D6\n"
              "error(0.127) D7\nerror(0.069) D1\nerror(0.284) D4 L0\nerror(0.284) D0 D2\nerror(0.098) D4 L0",
              [0, 1, 0, 1, 1, 0, 1, 0])


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_an_unresolved_shot_publishes_the_strict_majority_of_an_even_path_count(backend: str) -> None:
    """Two paths: a parent is published only where both paths' thresholds hold it (2 * votes > paths). An
    unresolved shot's bits therefore lie inside path 0's own (a one-path decoder's: paths are prefix-stable),
    and differ from them where path 1 disagrees; a tie read as a vote for 1 would break one of the two."""
    skip_without_cuda(backend)
    model = SectorModel.from_dem(stim.DetectorErrorModel(_TIE_MODEL[0]), partition=_TIE_MODEL[1])
    options = dict(layered=False, interface_rule="minsum", passes=3, iterations_per_pass=[2, 3, 1],
                   stop_at_first_valid_path=True, backend=backend)
    (two, pair), (one, single) = (SectorDecoder(model, ensemble_size=paths, **options).batch_decode_correction(
        all_syndromes(model.detector_count), num_threads=1, details=True) for paths in (2, 1))
    both = ~pair.converged & ~single.converged
    assert both.sum() > 20 and not np.any(two[both] > one[both]) and np.any(two[both] != one[both])


# Two separate sectors with equal priors, so that ties occur. An offset at the LLR limit makes every message zero, so
# both sectors reach the repair with exactly their priors.
_DECOUPLED = """
error(0.02) D0 D1
error(0.02) D1 D2
error(0.02) D2 D3
error(0.02) D0 D3
error(0.08) D0 D2
error(0.03) D1 D3 L0
error(0.05) D0 D1 D2
error(0.02) D4 D5
error(0.02) D5 D6
error(0.02) D6 D7
error(0.02) D4 D7 L0
error(0.09) D4 D6
error(0.04) D5 D7
error(0.06) D4 D5 D6
"""


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_every_lsd_option_reaches_the_repair(precision: str) -> None:
    """Each correction is that of a standalone LSD-0 decoder with the same options on each sector's own solver matrix, from
    its priors."""
    model = SectorModel.from_dem(stim.DetectorErrorModel(_DECOUPLED), partition=[0] * 4 + [1] * 4)
    targets, answers = all_syndromes(model.detector_count), []
    for options in ({}, {"bits_per_step": 2}, {"_candidate_tie_shift": 1}, {"bits_per_step": 3, "_candidate_tie_shift": 2}):
        want = np.zeros((len(targets), len(model.parents)), np.uint8)
        for sector in (0, 1):
            # The rewritten local matrix is the projected solver matrix; its columns are the (singleton) groups, in order.
            ends, members = model.interface(sector)
            columns, rows = np.asarray(members)[np.asarray(ends)[:-1]], model.sector_detectors(sector)
            # The native solver takes a private hook under its bare name.
            solver = getattr(_core, "_LsdDecoder" + precision.upper())(
                model.sector_matrix(sector, dense=True, rewritten=True), **{key.lstrip("_"): value for key, value in options.items()})
            llrs = np.asarray(model.llr)[columns].astype({"f32": np.float32, "f64": np.float64}[precision]).tolist()
            for shot in np.flatnonzero(targets[:, rows].any(axis=1)):
                want[shot, columns] = solver.decode(targets[shot, rows].tolist(), llrs=llrs)
        decoder = SectorDecoder(model, precision=precision, repair="lsd", passes=2, iterations_per_pass=[1, 1], min_sum_offset=30.0,
                                **options)
        bits, details = decoder.batch_decode_correction(targets, num_threads=2, details=True)
        assert set(details.route) == {ZERO, REPAIR}
        np.testing.assert_array_equal(bits, want)
        answers.append(bits)
    assert not np.array_equal(answers[0], answers[1])


def test_lsd_and_osd_of_order_zero_agree_on_a_graph() -> None:
    """Both take the most likely independent columns, so on sectors that are graphs their corrections are equal."""
    circuit = surface_circuit(5)
    model, syndromes = SectorModel.from_circuit(circuit), circuit_syndromes(circuit, 1500, seed=9)
    decoders = [SectorDecoder(model, passes=4, iterations_per_pass=[2, 2, 1, 1], repair=word) for word in ("lsd", "osd")]
    (one, first), (other, second) = (decoder.batch_decode_correction(syndromes, details=True) for decoder in decoders)
    assert decoders[0].counters["sector_repairs"] == decoders[1].counters["sector_repairs"] > 0
    np.testing.assert_array_equal(one, other)
    np.testing.assert_array_equal(first.route, second.route)
