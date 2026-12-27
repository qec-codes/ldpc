"""``SinterDecoder(Cls, **keywords)`` in a worker of Sinter: the class itself, called on the task's problem.

``ROUTES`` holds one configuration of each kind with its name in Sinter. Each is pickled as Sinter pickles it, compiled
on a task and held to the class called by hand, and to a task whose answer is known. The splits of a circuit, the
refusals of a worker and the tasks without observables follow. ``test_sinter_decoder.py`` holds what needs no task.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import pickle

import numpy as np
import pytest

sinter = pytest.importorskip("sinter")
stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc.dem import DemPolicy, compile_dem  # noqa: E402
from ldpc.sector import SectorModel  # noqa: E402
from ldpc.sinter_decoder import SinterDecoder, sinter_decoders  # noqa: E402
from ldpc.window import detector_rounds_from_coordinates  # noqa: E402
from _circuits import (  # noqa: E402
    circuit as packaged_circuit, cycle_circuit, recoordinate, sample_detectors, temporal_dem, unclassified_circuit,
    with_colour_coordinate)
from _helpers import is_capability_refusal, pack_rows, skip_without_cuda, unpack_rows  # noqa: E402

FULL, SECTOR = dict(method="full"), dict(method="sector_passing")
#: A split of one's own that the observables cross: the whole syndrome is the proof, and the priors feed back.
CROSSED = dict(**SECTOR, proof="syndrome", prior_policy="feedback")
FORCED = dict(ensemble_size=4, _simd_mode="Force", _execution_policy="ShotParallel", _node_lane_mode="Off")
HOOKS = ("_max_batch_shots", "_merge_duplicate_mechanisms", "_process_count", "_total_budget_bytes", "num_threads")

#: configuration -> (the class, its name in Sinter without an alias, the keywords).
ROUTES = {
    "bp": ("BpDecoder", "ldpc_bp", {}),
    "bp_f64": ("BpDecoder", "ldpc_bp", dict(precision="f64", max_iterations=6, schedule="Flooding")),
    "bp_i16": ("BpDecoder", "ldpc_bp", dict(precision="i16", max_iterations=6, fractional_bits=10)),
    "bp_i8": ("BpDecoder", "ldpc_bp", dict(precision="i8", max_iterations=6)),
    "bp_layered": ("BpDecoder", "ldpc_bp", dict(max_iterations=6, layered=True, schedule="SerialHorizontalCheckwise")),
    "bp_lsd": ("BpLsdDecoder", "ldpc_bp_lsd", dict(method="full")),
    "bp_lsd_f64": ("BpLsdDecoder", "ldpc_bp_lsd", dict(precision="f64", max_iterations=3, bits_per_step=2)),
    "bp_lsd_i16": ("BpLsdDecoder", "ldpc_bp_lsd", dict(precision="i16", max_iterations=3, fractional_bits="auto")),
    "bp_lsd_i8": ("BpLsdDecoder", "ldpc_bp_lsd", dict(precision="i8", max_iterations=3, fractional_bits=2)),
    "bp_lsd_order": ("BpLsdDecoder", None, dict(max_iterations=3, lsd_method="LSD_CS", lsd_order=4)),
    "bp_lsd_budget": ("BpLsdDecoder", "ldpc_bp_lsd",
                      dict(max_iterations=3, _process_count=2, _total_budget_bytes=1 << 30)),
    "bp_osd": ("BpOsdDecoder", "ldpc_bp_osd", {}),
    "bp_osd_f64": ("BpOsdDecoder", "ldpc_bp_osd", dict(precision="f64", max_iterations=3)),
    "bp_osd_i16": ("BpOsdDecoder", "ldpc_bp_osd", dict(precision="i16", max_iterations=3)),
    "bp_osd_i8": ("BpOsdDecoder", "ldpc_bp_osd", dict(precision="i8", max_iterations=3, _max_batch_shots=1)),
    "osd": ("OsdDecoder", None, {}),
    "lsd": ("LsdDecoder", None, {}),
    "bp_window": ("BpDecoder", None, dict(max_iterations=6, window=2, precision="i8")),
    "bp_lsd_window": ("BpLsdDecoder", None, dict(max_iterations=6, window=2, commit=1, precision="i16")),
    "osd_window": ("OsdDecoder", None, dict(window=2)),
    "bp_lsd_backend": ("BpLsdDecoder", None, dict(max_iterations=3, backend="scalar")),
    "bp_sector": ("BpDecoder", "ldpc_bp_4_pass", dict(**SECTOR, passes=4, max_iterations=2)),
    "bp_lsd_sector": ("BpLsdDecoder", "ldpc_bp_lsd_sector", SECTOR),
    "bp_osd_sector": ("BpOsdDecoder", "ldpc_bp_osd_sector", dict(**SECTOR, schedule="SerialVerticalBitwise")),
    "full": ("Vibe", "ldpc_vibe_full", FULL),
    "full_osd": ("Vibe", "ldpc_vibe_full_osd", dict(**FULL, repair="osd", max_iterations=2, precision="f64")),
    "full_bp": ("Vibe", "ldpc_vibe_full_bp", dict(**FULL, repair=None, max_iterations=5, axes=["vertical"] * 4,
                                                  _convergence_check="EveryLayer")),
    "full_i8": ("Vibe", "ldpc_vibe_full_bp", dict(**FULL, repair=None, max_iterations=6, precision="i8")),
    "full_one_member": ("Vibe", "ldpc_vibe_full", dict(**FULL, ensemble_size=1, max_iterations=3)),
    "full_mixed": ("Vibe", "ldpc_vibe_full", dict(**FULL, axes=["horizontal", "vertical", "vertical"], seed=5,
                                                  max_iterations=2, num_threads=2)),
    "full_layered": ("Vibe", "ldpc_vibe_full", dict(**FULL, layered=True, axes=["vertical"], ensemble_size=4, seed=5,
                                                    max_iterations=2, _layered_colouring="Dsatur")),
    "full_i16": ("Vibe", "ldpc_vibe_full", dict(**FULL, **FORCED, precision="i16", fractional_bits=6)),
    "full_i16_osd": ("Vibe", "ldpc_vibe_full_osd", dict(**FULL, **FORCED, precision="i16", axes=["vertical"],
                                                        max_iterations=2, repair="osd")),
    "full_team": ("Vibe", "ldpc_vibe_full", dict(**FULL, _execution_policy="PathParallelLatency", num_threads=2,
                                                 repair_memory=4 << 30)),
    "full_backend": ("Vibe", None, dict(**FULL, backend="auto", max_iterations=5)),
    "full_window": ("Vibe", None, dict(**FULL, window=2, _window_chunk_shots=3, layered=True, axes=["horizontal"])),
    "vibe": ("Vibe", "ldpc_vibe", {}),
    "vibe_osd": ("Vibe", "ldpc_vibe_osd", dict(repair="osd")),
    "vibe_bp": ("Vibe", "ldpc_vibe_bp", dict(repair=None)),
    "vibe_four_paths": ("Vibe", "ldpc_vibe", dict(ensemble_size=4)),
    "vibe_arrival": ("Vibe", "ldpc_vibe", dict(member_cutoff="arrival")),
    "vibe_i16": ("Vibe", "ldpc_vibe", dict(precision="i16", ensemble_size=2, fractional_bits="auto")),
    "vibe_backend": ("Vibe", None, dict(backend="scalar")),
    "vibe_window": ("Vibe", None, dict(window=2, commit=1)),
    "sector": ("Vibe", "ldpc_vibe_sector", SECTOR),
    "sector_limits": ("Vibe", "ldpc_vibe_sector", dict(**SECTOR, max_iterations=5, ensemble_size=2)),
    "sector_four": ("Vibe", "ldpc_vibe_4_pass", dict(**SECTOR, passes=np.int64(4), iterations_per_pass=[1, 1, 2, 2])),
    "sector_osd": ("Vibe", None, dict(**SECTOR, repair="osd")),
    "sector_i8": ("Vibe", "ldpc_vibe_sector", dict(**SECTOR, precision="i8", fractional_bits=3, axes="vertical",
                                                   ensemble_size=3, layered=True, prior_policy="feedback",
                                                   _path_refill=True, _interface_rule="minsum")),
    "sector_split": ("Vibe", "ldpc_vibe_sector", dict(**CROSSED, partition="halves", bits_per_step=2)),
    "sector_split_i16": ("Vibe", "ldpc_vibe_sector", dict(**CROSSED, partition="halves", precision="i16",
                                                          fractional_bits=[5, 6])),
    "sector_split_window": ("Vibe", None, dict(**CROSSED, partition="halves", window=2, _window_chunk_shots=3,
                                               iterations_per_pass=[2, 4, 2], _warm=True)),
}

pytestmark = pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")


def _route(route: str, dem) -> tuple:
    """The class, its name in Sinter and its keywords, with the labels of a split into alternate detectors."""
    cls, name, keywords = ROUTES[route]
    if "partition" in keywords:
        keywords = {**keywords, "partition": [detector % 2 for detector in range(dem.num_detectors)]}
    return getattr(ldpc, cls), name, keywords


def _by_hand(cls, keywords: dict, dem) -> tuple:
    """The class called on the task's problem, and its answer to rows: ``Vibe`` and the sector route take the model or
    the sectors of a split, every other route the matrix, whose flips of errors above probability 1/2 are applied here."""
    options = {key: value for key, value in keywords.items() if key not in HOOKS}
    if "window" in options:
        options["detector_rounds"] = detector_rounds_from_coordinates(dem, time_coordinate=2)
    if cls is ldpc.Vibe:
        options.setdefault("member_cutoff", "complete_round")
    if options.get("method") == "sector_passing" or (cls is ldpc.Vibe and "method" not in options):
        labels = options.pop("partition", None)
        decoder = cls(dem if labels is None else SectorModel.from_dem(dem, partition=labels), **options)
        return decoder, decoder.batch_decode
    matrices = compile_dem(dem)
    decoder = cls(matrices.check_matrix, channel_probs=matrices.channel_probs,
                  logical_observables=matrices.logical_observables, **options)
    return decoder, lambda rows: decoder.batch_decode(rows ^ matrices.detector_offset) ^ matrices.logical_offset


def _refusal(build) -> tuple[type, str] | None:
    try:
        build()
    except (TypeError, ValueError, RuntimeError) as error:
        return type(error), str(error)
    return None


def _worker(decoder: SinterDecoder, dem):
    return pickle.loads(pickle.dumps(decoder)).compile_decoder_for_dem(dem=dem)


def _predictions(worker, dem, rows: np.ndarray) -> np.ndarray:
    """What a worker of Sinter publishes for these detector rows, a byte an observable."""
    packed = worker.decode_shots_bit_packed(bit_packed_detection_event_data=pack_rows(rows))
    assert packed.dtype == np.uint8 and packed.shape == (len(rows), (dem.num_observables + 7) // 8)
    return unpack_rows(packed, dem.num_observables)


def _model(name: str = "superdense_uniform_d3_p3e-3"):
    return packaged_circuit(name).detector_error_model()


def _rows(dem, shots: int = 100, seed: int = 3) -> np.ndarray:
    """Sampled shots, and as many random ones, which few decoders answer alike."""
    random = np.random.default_rng(seed).integers(0, 2, (shots, dem.num_detectors), dtype=np.uint8)
    return np.concatenate([sample_detectors(dem, shots, seed), random])


#: The tasks: a memory, and three detectors whose faults have offsets on both sides, with every one of their shots.
TASKS = {"superdense": _model, "offsets": temporal_dem}
#: Four layered paths ask for more orders than a few errors have, and a refill for errors below probability 1/2.
ON_THE_MEMORY_ALONE = ("full_layered", "sector_i8")


@pytest.mark.parametrize("route,task", [(route, task) for route in ROUTES for task in TASKS
                                        if task == "superdense" or route not in ON_THE_MEMORY_ALONE])
def test_a_worker_decodes_as_the_class_does_on_the_tasks_problem(route, task) -> None:
    dem = TASKS[task]()
    cls, _, keywords = _route(route, dem)
    rows = _rows(dem) if task == "superdense" else np.arange(8, dtype=np.uint8)[:, None] >> np.arange(3) & 1
    refused = _refusal(lambda: _by_hand(cls, keywords, dem))
    if refused is not None:  # an engine that this machine lacks: the worker says it in the words of the class
        assert is_capability_refusal(RuntimeError(refused[1])), refused
        assert _refusal(lambda: _worker(SinterDecoder(cls, **keywords), dem)) == refused
        return
    decoder, answer = _by_hand(cls, keywords, dem)
    worker = _worker(SinterDecoder(cls, **keywords), dem)
    built = worker._decoder
    assert type(built).__name__ == type(decoder).__name__
    if hasattr(decoder, "explain"):
        assert built.explain() == decoder.explain()
    else:
        assert built.precision == decoder.precision
    np.testing.assert_array_equal(_predictions(worker, dem, rows), answer(rows))


#: A window of lone errors has one order, too few for the two paths of ``full_window``.
@pytest.mark.parametrize("route", [route for route in ROUTES if route not in (*ON_THE_MEMORY_ALONE, "full_window")])
def test_every_route_answers_a_task_whose_answer_is_known(route) -> None:
    """Each of nine errors flips a detector and an observable of its own, the first error at 0.9. The rows are
    read-only, with bytes between them and unused bits that hold anything, and are decoded seven at a time."""
    dem = stim.DetectorErrorModel("\n".join(f"error({0.9 if bit == 0 else 0.1}) D{bit} L{(bit + 3) % 9}\n"
                                            f"detector(0, 0, {bit // 3}) D{bit}" for bit in range(9)))
    cls, _, keywords = _route(route, dem)
    try:
        compiled = _worker(SinterDecoder(cls, **{**keywords, "_max_batch_shots": 7}), dem)
    except (ValueError, RuntimeError) as error:
        if not is_capability_refusal(error):
            raise
        pytest.skip(str(error))
    bits = np.random.default_rng(7).integers(0, 2, (65, 9), dtype=np.uint8)
    storage = np.full((65, 5), 173, dtype=np.uint8)
    storage[:, :2] = pack_rows(bits)
    storage[:, 1] |= 0xFE
    before, rows = storage.copy(), storage[:, :2]
    rows.flags.writeable = False
    np.testing.assert_array_equal(compiled.decode_shots_bit_packed(bit_packed_detection_event_data=rows),
                                  pack_rows(np.roll(bits, 3, axis=1)))
    np.testing.assert_array_equal(storage, before)
    assert compiled.decode_shots_bit_packed(bit_packed_detection_event_data=rows[:0]).shape == (0, 2)


@pytest.mark.parametrize("route", ROUTES)
def test_the_name_and_the_record_of_each_route(route) -> None:
    """The record is the keywords as they were given, with the name where the route has one, and loads again. A split is
    recorded by its digest, which no decoder can be built from."""
    cls, name, keywords = _route(route, temporal_dem())
    decoder = SinterDecoder(cls, **keywords)
    assert isinstance(decoder, sinter.Decoder) and decoder.name == name
    if name is None:
        with pytest.raises(ValueError, match="file it under an alias"):
            sinter_decoders(decoder)
    else:
        assert sinter_decoders(decoder) == {name: decoder}
    assert sinter_decoders(aliases={"mine": decoder}) == {"mine": decoder}
    again = pickle.loads(pickle.dumps(decoder))
    in_another_order = SinterDecoder(cls, **dict(reversed(keywords.items())))
    for same in (again, in_another_order):
        assert same == decoder and hash(same) == hash(decoder) and repr(same) == repr(decoder)
    record = decoder.configuration()
    assert again.configuration() == record and record.pop("decoder", None) == name
    given = {key: int(value) if isinstance(value, np.integer) else value for key, value in keywords.items()}
    if cls is not ldpc.Vibe:
        assert record.pop("decoder_class") == cls.__name__
        assert record.pop("num_threads") == given.pop("num_threads", 1)
        assert [record.pop(key) for key in ("detector_rounds", "partition", "circuit")] == [None] * 3
        record.update(record.pop("keywords"))
    if "partition" in given:
        assert record["partition"].startswith("sha256:")
        given["partition"] = record["partition"]
    assert record == given
    written = json.loads(json.dumps(decoder.configuration(), allow_nan=False))
    if "partition" in given:
        assert _refusal(lambda: SinterDecoder.from_configuration(written))[0] is ValueError
    else:
        assert SinterDecoder.from_configuration(written) == decoder


def test_duplicate_errors_are_merged_unless_the_transport_says_otherwise() -> None:
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 L0\nerror(0.1) D1")
    for merge, bits in ((True, 2), (False, 3)):
        decoder = _worker(SinterDecoder(ldpc.BpLsdDecoder, _merge_duplicate_mechanisms=merge), dem)._decoder
        assert decoder.bit_count == bits == compile_dem(dem, policy=DemPolicy(merge_duplicates=merge)).error_count


# The splits of a circuit -----------------------------------------------------------------------------------------------


def _without_coordinates():
    return recoordinate(packaged_circuit("surface_uniform_d5_z_p1e-3"), lambda values, index: [])


#: A task -> its circuit, which no schema classifies or whose observables the schema's split cuts.
SPLIT = {"twins": lambda: packaged_circuit("surface_twins_d3"), "no coordinates": _without_coordinates,
         "periodic": lambda: cycle_circuit(5), "colour": lambda: with_colour_coordinate(cycle_circuit(3, twins=True)),
         **{name: lambda name=name: unclassified_circuit(name) for name in
            ("time_split_three", "time_split_four", "time_split_wide", "greedy")}}


@pytest.mark.parametrize("keywords", [{}, SECTOR, dict(**SECTOR, ensemble_size=1, max_iterations=5)], ids=str)
@pytest.mark.parametrize("task", SPLIT)
def test_a_split_is_the_one_that_the_class_finds(task, keywords) -> None:
    """On the task's model, and on the circuit where the adapter is given it, which classifies the detectors and
    changes nothing else."""
    circuit = SPLIT[task]()
    dem = circuit.detector_error_model()
    rows = _rows(dem, 500)
    for given, problem in (({}, dem), ({"circuit": circuit}, circuit)):
        options = dict(keywords, member_cutoff="complete_round")
        refused = _refusal(lambda: ldpc.Vibe(problem, **options))
        decoder = SinterDecoder(ldpc.Vibe, **keywords, **given)
        if refused is not None:  # one observable that no split leaves whole
            assert task == "colour" and _refusal(lambda: _worker(decoder, dem))[0] is refused[0]
            continue
        direct, worker = ldpc.Vibe(problem, **options), _worker(decoder, dem)
        built = worker._decoder
        assert type(built).__name__ == type(direct).__name__
        if hasattr(direct, "model"):
            np.testing.assert_array_equal(built.model.partition.labels, direct.model.partition.labels)
        np.testing.assert_array_equal(_predictions(worker, dem, rows), direct.batch_decode(rows))


def parity_split(detector, coordinates):
    """A rule of a module, as a worker imports it: alternate columns of checks."""
    return int(coordinates[0]) // 2 % 2


def test_the_forms_of_a_partition() -> None:
    """Labels, a mapping, the package's own object and a rule name one split; the first three have one record."""
    from ldpc._sector.partition import _DetectorPartition

    dem = _model()
    labels = [parity_split(detector, at) for detector, at in sorted(dem.get_detector_coordinates().items())]
    assert 0 < sum(labels) < len(labels)
    listed, mapped, held, ruled = (SinterDecoder(ldpc.Vibe, **CROSSED, partition=form) for form in (
        labels, dict(enumerate(labels)), _DetectorPartition(np.array(labels, dtype=np.uint8), "explicit", {}), parity_split))
    assert listed == mapped == held != ruled
    assert ruled.configuration()["partition"] == f"rule:{parity_split.__module__}.parity_split"
    assert listed.configuration() != SinterDecoder(ldpc.Vibe, **CROSSED, partition=labels[::-1]).configuration()
    rows = _rows(dem)
    expected = ldpc.Vibe(SectorModel.from_dem(dem, partition=labels), **CROSSED,
                         member_cutoff="complete_round").batch_decode(rows)
    for decoder in (listed, ruled):
        np.testing.assert_array_equal(_predictions(_worker(decoder, dem), dem, rows), expected)


def test_a_task_that_no_split_serves_names_the_search_and_takes_labels(monkeypatch) -> None:
    from ldpc._sector import split

    circuit = unclassified_circuit("greedy")
    dem = circuit.detector_error_model()
    monkeypatch.setattr(split, "_mechanism_split", lambda records, detectors, observables: {
        "labels": np.zeros(detectors, dtype=np.uint8), "method": "one_sector", "reason": "held off"})
    with pytest.raises(ValueError, match=r"SinterDecoder\(Vibe\).*automatic split.*partition="):
        _worker(SinterDecoder(ldpc.Vibe, **SECTOR), dem)
    labels = [int(detector not in (0, 2, 5, 7, 9, 10)) for detector in range(circuit.num_detectors)]
    built = _worker(SinterDecoder(ldpc.Vibe, **SECTOR, partition=labels), dem)._decoder
    np.testing.assert_array_equal(built.model.partition.labels, labels)


@pytest.mark.parametrize("keywords", [{}, SECTOR], ids=str)
@pytest.mark.parametrize("extra", ["DETECTOR rec[-1]", "OBSERVABLE_INCLUDE(1) rec[-1]"])
def test_a_circuit_of_another_size_than_the_task_is_refused(extra, keywords) -> None:
    small = packaged_circuit("superdense_uniform_d3_p3e-3")
    large = small + stim.Circuit(extra)
    for task, other in ((small, large), (large, small)):
        with pytest.raises(ValueError) as refusal:
            _worker(SinterDecoder(ldpc.Vibe, circuit=other, **keywords), task.detector_error_model())
        assert str(refusal.value) == (
            f"SinterDecoder(Vibe): circuit= has {other.num_detectors} detectors and {other.num_observables} "
            f"observables, and the task's detector error model has {task.num_detectors} and {task.num_observables}: "
            f"pass the task's own circuit")


def _workers_counted(dem: str) -> list[int]:
    """The worker processes that this process tells the lane rule of when it compiles a task on the matrix route."""
    core, counted = ldpc._native_core, []
    held, core._set_worker_processes = core._set_worker_processes, counted.append
    try:
        SinterDecoder(ldpc.BpLsdDecoder).compile_decoder_for_dem(dem=stim.DetectorErrorModel(dem))
    finally:
        core._set_worker_processes = held
    return counted


def test_a_worker_on_the_matrix_route_counts_the_workers_beside_it() -> None:
    """The workers of a parent share the L3 cache, and a one-thread batch picks its lanes for its part of it
    (``runtime::wide_lanes_fit``): a worker counts them when it compiles a task, and a process on its own counts nothing."""
    dem = str(_model())
    assert _workers_counted(dem) == []
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        counts = pool.map(_workers_counted, [dem] * 4)
    assert all(len(count) == 1 and count[0] >= min(2, os.cpu_count() or 1) for count in counts), counts


# What a worker refuses, warns of and leaves undecoded -------------------------------------------------------------------


@pytest.mark.parametrize("cls,keywords,task", [
    ("Vibe", dict(passes=3), "greedy"), ("Vibe", dict(repair="osd"), "greedy"), ("Vibe", dict(repair=None), "greedy"),
    ("Vibe", dict(window=2, commit=1), "greedy"),
    ("Vibe", dict(**FULL, fractional_bits="auto"), None), ("Vibe", dict(**FULL, layered="nested"), None),
    ("Vibe", dict(**FULL, layered=True, axes=["horizontal", "vertical"]), None),
    ("Vibe", dict(**FULL, axes=["horizontal", "vertical"], precision="i8"), None),
    ("Vibe", dict(**FULL, ensemble_size=1, _execution_policy="PathParallelLatency"), None),
    ("Vibe", dict(**FULL, _sticky_posterior=False), None),
    ("BpDecoder", dict(precision="f16"), None), ("BpDecoder", dict(precision="i8", fractional_bits=7), None),
    ("BpLsdDecoder", dict(precision="i16", fractional_bits=15), None),
    ("BpDecoder", dict(precision="i8", layered=True, schedule="SerialHorizontalCheckwise"), None),
], ids=str)
@pytest.mark.filterwarnings("ignore:.*split")
def test_a_keyword_that_only_the_problem_refuses_is_refused_by_the_worker_as_by_the_class(cls, keywords, task) -> None:
    """The parent takes it. ``greedy`` is a task on which ``Vibe`` finds no sectors."""
    dem = _model() if task is None else unclassified_circuit(task).detector_error_model()
    cls = getattr(ldpc, cls)
    decoder = SinterDecoder(cls, **keywords)
    refused = _refusal(lambda: _by_hand(cls, keywords, dem))
    assert refused is not None and _refusal(lambda: _worker(decoder, dem)) == refused


def test_a_matrix_with_nothing_to_decode_is_refused() -> None:
    for cls, keywords in ((ldpc.BpDecoder, {}), (ldpc.Vibe, FULL)):
        with pytest.raises(ValueError, match="no decodable error mechanism"):
            _worker(SinterDecoder(cls, **keywords), stim.DetectorErrorModel("error(0.9) L0\ndetector D0"))


@pytest.mark.parametrize("cls,keywords", [("BpOsdDecoder", {}), ("Vibe", FULL), ("Vibe", {}), ("Vibe", SECTOR)], ids=str)
def test_a_task_without_observables_needs_no_decoder_and_still_reads_the_keywords(cls, keywords) -> None:
    """One empty prediction a shot. A keyword that the class does not take, which the parent cannot know of ``Vibe``'s
    matrix route, is refused as on a task with observables."""
    circuit = packaged_circuit("superdense_uniform_d3_p3e-3")
    bare = stim.Circuit("\n".join(line for line in str(circuit).splitlines() if "OBSERVABLE_INCLUDE" not in line))
    whole, dem = circuit.detector_error_model(), bare.detector_error_model()
    rows = np.zeros((2, (dem.num_detectors + 7) // 8), dtype=np.uint8)
    empty = _worker(SinterDecoder(getattr(ldpc, cls), **keywords), dem)
    assert empty.decode_shots_bit_packed(bit_packed_detection_event_data=rows).shape == (2, 0)
    refusals = [_refusal(lambda: _worker(SinterDecoder(getattr(ldpc, cls), **keywords, logical_only=False), task))
                for task in (whole, dem)]
    assert refusals[0] == refusals[1] and refusals[0][0] is TypeError and "logical_only" in refusals[0][1]


def test_a_shot_without_a_solution_reaches_sinter_as_the_best_prediction() -> None:
    """D0 alone has no correction."""
    dem, rows = stim.DetectorErrorModel("error(0.1) D0 D1 L0"), np.array([[1, 0], [1, 1]], dtype=np.uint8)
    direct, details = ldpc.Vibe(SectorModel.from_dem(dem, partition=[0, 1]), **CROSSED).batch_decode(rows, details=True)
    assert details.converged.tolist() == [False, True]
    worker = _worker(SinterDecoder(ldpc.Vibe, **CROSSED, partition=[0, 1]), dem)
    np.testing.assert_array_equal(_predictions(worker, dem, rows), direct)


@pytest.mark.parametrize("keywords", [dict(precision="i8", fractional_bits=2, axes="vertical", ensemble_size=3,
                                           prior_policy="feedback", _interface_rule="minsum", chunk_shots=19,
                                           _cooperative_threads=64, _use_cuda_graph=False, stream_chunks=False),
                                      dict(repair_memory=1 << 20, bits_per_step=2, ensemble_size=2)], ids=str)
def test_a_gpu_worker_decodes_as_the_class_does(keywords) -> None:
    skip_without_cuda()
    dem, keywords = _model(), dict(**SECTOR, backend="cuda", **keywords)
    rows = _rows(dem)
    decoder = SinterDecoder(ldpc.Vibe, **keywords)
    assert decoder.configuration()["member_cutoff"] == "complete_round"
    np.testing.assert_array_equal(_predictions(_worker(decoder, dem), dem, rows), _by_hand(ldpc.Vibe, keywords, dem)[1](rows))
