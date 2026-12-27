"""Which route a call of the sector-passing decoder takes, and that every route gives the rows of one worker."""
import multiprocessing
import os
from pathlib import Path
import threading

import numpy as np
import pytest

stim = pytest.importorskip("stim")
import ldpc
from ldpc._sector import decoder as sector
from ldpc.sector import SectorModel
from ldpc.window import detector_rounds_from_coordinates, SlidingWindowDecoder

from _circuits import circuit as packaged_circuit, circuit_model, long_superdense, surface_circuit
from _helpers import (
    all_syndromes, is_neon_build, resolved_team_width, rows_and_flags, sector_batch_deals_shots, sector_batch_lanes,
    sector_few_shots_run_whole, sector_in_turn_shots, sector_tiles, SectorDecoder, single_shot_workers,
    skip_below_worker_floor, skip_without_route_object)
from _subprocess import run_ldpc_python


def model_of(dem, partition=(0, 1)):
    return SectorModel.from_dem(stim.DetectorErrorModel(dem), partition=list(partition))


#: Faults of equal cost, two pairs of them on the same detectors, and three in a ring, whose paths end in different corrections.
TWINS = ("error(0.1) D0 L0\nerror(0.1) D0 L1\nerror(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D2 D0\nerror(0.1) D1\n"
         "error(0.1) D2\nerror(0.4) D3\nerror(0.07) D1 D3\nerror(0.07) D1 D3 L0")
FORMS = {"f32": dict(precision="f32"), "f64, a prior above one half": dict(precision="f64"), "i16": dict(precision="i16"),
         "one sector": dict(), "logical_sector": dict(proof="logical_sector", layered=True)}


@pytest.mark.parametrize("stop", [False, True])  # every path's repair, then the rows
@pytest.mark.parametrize("form", FORMS)
def test_every_route_of_a_call_gives_the_rows_of_one_worker(form, stop):
    """One shot runs on the path team. Where a batch names no count, so does each of its shots in turn while it has at
    most ``sector_in_turn_shots`` rows or no more shots to decode than the team has workers. Any other batch deals its
    shots to the workers, in tiles, or whole where they are too few to fill the tiles."""
    circuit = surface_circuit(p=0.03)
    if form == "logical_sector":
        model, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=3).sample(200).astype(np.uint8)
    else:
        model = model_of(TWINS.replace("0.4", "0.6" if "above" in form else "0.4"), [0, 0, 0, 0] if form == "one sector" else [0, 0, 0, 1])
        shots = all_syndromes(4)[::-1]
    decoder = SectorDecoder(model, ensemble_size=4, stop_at_first_valid_path=stop, **FORMS[form])
    free = decoder.explain()["zero_syndrome_shortcut"]  # a zero syndrome takes no worker
    shots = shots[shots.any(axis=1)] if free else shots
    teams = {}
    for threads in (0, 1, 4):
        decoder.decode(shots[0], num_threads=threads)
        teams[threads] = decoder.counters["workers_used"]
    assert teams[1] == 1 and teams[4] in single_shot_workers(ldpc._core._one_worker_a_core(4)) | {teams[0]}
    # every detector in one sector: the shots run in turn only while they are no more than the workers
    bound = 0 if teams[0] < 2 else teams[0] if form == "one sector" and stop else sector_in_turn_shots(decoder, teams[0])
    staffed = max(1, 3 * decoder.lane_width // 4)
    batches = {(rows, rows) for rows in (0, 1, staffed - 1, staffed, bound, bound + 1, 300)}
    if free:
        batches |= {(4, 3), (bound + 1, min(bound, teams[0]) + 1), (bound + 1, teams[0])}
    calls = [(decoder.decode, decoder.batch_decode)]
    if form != "logical_sector":  # its proof gives no correction
        calls += [(decoder.decode_correction, decoder.batch_decode_correction)]
    for single, batch in calls:
        want, records = [], []
        for shot in shots:
            for threads in (1, 0, 4):
                row = single(shot, num_threads=threads).tolist()
                record = [decoder.last_result[key] for key in ("route", "valid", "cost", "path", "cycle")]
                if threads == 1:
                    want.append(row)
                    records.append(record)
                assert (row, record) == (want[-1], records[-1])
                if decoder.counters["workers_used"] > 1:  # a zero syndrome holds a valid answer: with ``stop`` it runs path 0 alone
                    paths = 1 if stop and not shot.any() else 4
                    assert decoder.counters["paths_started"] + decoder.counters["paths_skipped"] == paths
        for rows, count in sorted(batches):
            given, order = np.zeros((rows, shots.shape[1]), np.uint8), np.arange(count) % len(shots)
            given[:count] = shots[order]
            in_turn = teams[0] > 1 and (rows <= bound or count <= teams[0])
            if rows == count > 1:
                assert decoder.explain(rows)["batch_route"] == ("single_shot_path_route" if in_turn else "tiled_batch_route")
            for threads, team in teams.items():
                got, details = batch(given, num_threads=threads, details=True)
                assert got[:count].tolist() == [want[k] for k in order]
                assert [sector.SECTOR_ROUTES[code] for code in details.route[:count]] == [records[k][0] for k in order]
                counters = decoder.counters
                assert (counters["shots"], counters["zero_syndrome"]) == (rows, np.count_nonzero(~given.any(axis=1)))
                if rows == count and not threads:
                    assert not count or decoder.explain(rows)["effective_executor"] == counters["kernel"], (rows, counters["kernel"])
                if rows == count == 1 or count and in_turn and not threads:
                    assert (counters["workers_used"], counters["lane_width"]) == (team, 1)
                elif count > 1:  # the workers of a batch, not the path team's: one alone in a build without teams
                    whole = sector_few_shots_run_whole(decoder, count, threads if team > 1 else 1)
                    assert counters["lane_width"] == (1 if whole else sector_batch_lanes(decoder))


def test_a_call_that_names_no_count_keeps_omp_num_threads():
    """One shot and a small batch take the threads of ``OMP_NUM_THREADS``, as every batch does; a named count stands."""
    skip_below_worker_floor(4, needs="a four-worker path team")
    child = run_ldpc_python("""
from ldpc.sector import SectorModel, _SectorDecoder
import numpy as np, stim
dem = stim.DetectorErrorModel("error(0.1) D0 L0\\nerror(0.2) D1\\nerror(0.03) D0 D1")
decoder, shots = _SectorDecoder(SectorModel.from_dem(dem, partition=[0, 1]), ensemble_size=4), np.ones((3, 2), np.uint8)
for call in (lambda: decoder.decode(shots[0]), lambda: decoder.batch_decode(shots), lambda: decoder.decode(shots[0], num_threads=4)):
    call()
    print(decoder.counters["workers_used"])
""", env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert child.stdout.split() in [["1", "1", cores] for cores in "234"], child.stderr  # one worker a core


@pytest.mark.parametrize("partition,options", [
    ((0, 1), {}), ((0, 0), dict(stop_at_first_valid_path=True)), ((0, 0), dict(stop_at_first_valid_path=True, proof="logical_sector"))])
@pytest.mark.parametrize("width", [1, 2])
def test_a_window_hands_its_decoders_the_width_it_resolves(partition, options, width):
    """A window resolves its width before it calls the decoders of its windows: a batch and a stream without a named
    count give the rows of the resolved count with the same path teams, those of a decoder called alone. One named thread
    is one for every decoder."""
    window = SlidingWindowDecoder._from_sector(model_of("error(0.1) D0 L0\nerror(0.2) D1", partition), [0, 1], window=width, commit=1,
                                               ensemble_size=4, passes=3, **options)
    shot, corrections = np.ones((1, 2), dtype=np.uint8), "proof" not in options
    batch = window.batch_decode_correction if corrections else window.batch_decode

    def live(threads):
        with window.start_stream(1, num_threads=threads, publish_corrections=corrections) as session:
            while session.next_round is not None:
                session.push_round(session.next_round, shot[:, session.next_rows])
                while session.decode_ready():
                    session.pop_committed()
            return session.finish()

    for call, answer in ((lambda threads: rows_and_flags(batch(shot, num_threads=threads, details=True)), [[1, 1]] if corrections else [[1]]),
                         (live, [[1]])):
        teams = []
        for threads in (1, 0, None):
            rows, flags = call(window.counters["threads"] if threads is None else threads)
            assert (np.asarray(rows).tolist(), np.asarray(flags).tolist()) == (answer, [True])
            teams.append([inner.counters["workers_used"] for inner in window._inners])
        assert set(teams[0]) == {1} and teams[1] == teams[2]
    if corrections:
        for inner, workers in zip(window._inners, teams[2]):
            alone = SectorDecoder(inner.model, **inner.explain()["options"])
            alone.decode_correction(np.ones(inner.model.detector_count, np.uint8), num_threads=window.counters["threads"])
            assert (inner.counters["lane_width"], workers) == (1, alone.counters["workers_used"])


UNIQUE = "error(0.1) D0 D1\nerror(0.01) D0 L0\nerror(0.01) D1"  # D0 D1 costs far less than the pair


@pytest.mark.parametrize("name,syndrome,ends", [("unique", [1, 1], True), ("tie", [1, 0], False), ("252 detectors", [1, 1], True),
                                                ("253 detectors", [1, 1], False)])
def test_a_certified_unique_optimum_ends_a_shot_on_one_worker(name, syndrome, ends):
    """Where the cheapest correction decides, the certificate that no other costs as little ends a shot after the path
    that finds it, on one worker and on a model of at most 252 detectors: in a call, in a batch of whole shots and in the
    window of a sliding window. The row is that of every path (``correction_limit``)."""
    dem = {"tie": "error(0.1) D0 L0\nerror(0.1) D0\nerror(0.2) D1"}.get(name, UNIQUE)  # D0 alone: two faults of equal cost
    detectors = int(name.split()[0]) if "detectors" in name else 2
    model = model_of(dem + "".join(f"\nerror(0.01) D{d}" for d in range(2, detectors)), [d % 2 for d in range(detectors)])
    shot = np.zeros((1, detectors), np.uint8)
    shot[0, :2] = syndrome
    options = dict(ensemble_size=16, stop_at_first_valid_path=False, stop_at_first_valid=True)
    rounds = [int(d > 0) for d in range(detectors)]
    for build in (SectorDecoder, lambda model, **options: SlidingWindowDecoder._from_sector(model, rounds, window=2, **options)):
        decoder, complete = build(model, **options), build(model, **options, correction_limit=16)
        started = lambda decoder: [inner.counters["paths_started"] for inner in getattr(decoder, "_inners", [decoder])]
        for shots, paths in ((shot, 1 if ends else 16), (np.tile(shot, (2, 1)), None)):
            want, got = (owner.batch_decode_correction(shots, num_threads=1, details=True) for owner in (complete, decoder))
            np.testing.assert_array_equal(got[0], want[0])
            np.testing.assert_array_equal(got[1].converged, want[1].converged)
            assert started(complete) == [16 * len(shots)]
            if paths is None:  # a tile runs every path of its shots
                paths = 2 if ends and sector_few_shots_run_whole(complete if build is SectorDecoder else complete._inners[0], 2, 1) else 32
            assert started(decoder) == [paths]


@pytest.mark.parametrize("precision", ["f32", "i16"])
@pytest.mark.parametrize("proof", ["syndrome", "logical_sector"])
def test_a_batch_refills_tiles_with_the_shots_the_unique_optimum_exit_leaves(precision, proof):
    """From six tiles a worker (``sector_detail::tiles_run_twice``) the shots a tile's certified lanes leave behind fill
    tiles of a second round, or run whole where they are few: every batch size and team publishes the row and proof of
    every path (correction_limit=paths) and counts each shot and its route once, and the large batch starts fewer paths."""
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=5,
                                     after_clifford_depolarization=0.006, before_measure_flip_probability=0.006)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=5).sample(600).astype(np.uint8)
    options = dict(ensemble_size=8, stop_at_first_valid_path=False, stop_at_first_valid=True, proof=proof,
                   precision=precision)
    if sector_batch_deals_shots(precision):  # its batches take tiles at an explicit lane width alone
        options.update(sector_tiles(precision))
    decoder, complete = SectorDecoder(model, **options), SectorDecoder(model, **options, correction_limit=8)
    want, details = complete.batch_decode(shots, num_threads=1, details=True)
    routes = ("zero_syndrome", "threshold_valid", "lift_valid", "sector_repair_routes", "full_fallback_routes",
              "unresolved")
    for count in (1, 2, 5, 16, 17, 33, 100, 600):
        for threads in (4, 1):
            rows, got = decoder.batch_decode(shots[:count], num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, want[:count])
            np.testing.assert_array_equal(got.converged, details.converged[:count])
            assert decoder.counters["shots"] == count == sum(decoder.counters[route] for route in routes)
    if decoder.lane_width > 1:  # the scalar body's one-lane tiles have no lanes to move
        assert decoder.counters["paths_started"] < 0.8 * complete.counters["paths_started"]


def test_the_early_end_keeps_the_unique_optimum_exit_only_where_its_check_is_light():
    """Beside the votes that end a shot early a certificate saves one path. On a surface code few faults join two
    detectors, and a certified shot ends at path 0; on a superdense colour code many do, and no shot ends before path 1.
    The rows are those of the votes alone, which a tile of several shots counts."""
    surface = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.01)
    for circuit, light in ((surface, True), (long_superdense(5)[0], False)):
        model = SectorModel.from_circuit(circuit)
        shots = circuit.compile_detector_sampler(seed=31).sample(300).astype(np.uint8)
        shots = shots[shots.any(1)]
        votes = dict(ensemble_size=8, stop_at_first_valid_path=False, _commit_columns=bytes([1]) * len(model.parents))
        decoder, first = SectorDecoder(model, **votes), []
        rows = decoder.batch_decode_correction(shots)
        for shot, row in zip(shots, rows):
            np.testing.assert_array_equal(decoder.decode_correction(shot, num_threads=1), row)
            first.append(decoder.counters["paths_started"])
        assert min(first) == (1 if light else 2), np.bincount(first)


def test_a_logical_sector_window_inner_arms_the_unique_optimum_exit():
    """The window's proven logical call too: a full-width logical_sector window decodes through its whole-model inner,
    which ends a shot where a one-worker decode_logical call certifies it, with that call's logical row."""
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.01)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=3).sample(400).astype(np.uint8)
    options = dict(ensemble_size=16, stop_at_first_valid_path=False, stop_at_first_valid=True, proof="logical_sector")
    direct = SectorDecoder(model, **options)
    certified = None
    for shot in shots[shots.any(axis=1)]:
        direct.decode(shot, num_threads=1)
        if direct.counters["paths_started"] < 16:
            certified = shot
            break
    assert certified is not None
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    window = SlidingWindowDecoder._from_sector(model, rounds, window=int(max(rounds)) + 1, **options)
    expected = direct.decode(certified, num_threads=1)
    started = direct.counters["paths_started"]
    logical, flags = window.batch_decode(certified[None, :], num_threads=1, details=True)
    flags = flags.converged
    assert window.counters["full_window_bypass"]
    np.testing.assert_array_equal(logical[0], expected)
    assert flags.all()
    assert [inner.counters["paths_started"] for inner in window._inners] == [started] * len(window._inners)


@pytest.mark.parametrize("circuit", ["bb144_uniform_d12_p1e-3_xz",
                                     "superdense_uniform_d9_p1e-3"])
def test_the_whole_shot_set_publishes_the_single_shot_rows(circuit):
    """Where a round of its tiles outgrows a core's second-level cache, each batch worker decodes whole shots on the
    single-shot route, on a workspace and repair state of its own, and the counters read back width 1 and that route's
    kernel. The batch rows equal the single-shot rows."""
    skip_below_worker_floor(8, needs="an eight-worker batch team")
    circuit = packaged_circuit(circuit)
    decoder = ldpc.Vibe(circuit)
    # enough shots that the team staffs all eight workers (the team follows the tile count at up to 16 lanes a tile)
    shots = circuit.compile_detector_sampler(seed=11).sample(256).astype(np.uint8)
    batch = decoder.batch_decode(shots, num_threads=8)
    counters = decoder.counters
    singles = np.array([decoder.decode(row, num_threads=1) for row in shots], dtype=batch.dtype)
    np.testing.assert_array_equal(batch, singles)
    assert counters["shots"] == len(shots) and counters["lane_width"] in (1, decoder.lane_width)
    if counters["lane_width"] == 1:
        assert counters["kernel"] == decoder.counters["kernel"]   # the single-shot route's own table


@pytest.mark.parametrize("axes, first_valid, lanes", [
    ("vertical", False, 4), ("vertical", True, 4), (["horizontal", "vertical"] * 4, False, 4),
    (["horizontal"] * 6 + ["vertical"] * 2, False, 8), (["horizontal"] * 7 + ["vertical"], False, 16),
    (["horizontal", "vertical"] * 4, True, None)])
def test_vertical_paths_keep_their_tiles(axes, first_valid, lanes):
    """One int16 shot of a vertical path leaves most vector lanes empty, so a batch runs full tiles, even where its workspace is
    many times the cache of one worker (BB144 with both check types, a worker beside as many as the host has cores), where
    the vertical share of its paths times the lanes is two or more. Fewer vertical paths, or some behind a first path that
    ends most shots, leave it on whole shots on NEON, and elsewhere where its tiles outgrow a worker's part of the caches.
    Two shots for two workers run whole. The rows are the single-shot rows."""
    skip_without_route_object("the tile rule", "avx512", "avx2", "neon")
    circuit = packaged_circuit("bb144_uniform_d12_p1e-3_xz")
    shots = circuit.compile_detector_sampler(seed=5).sample(40).astype(np.uint8)
    decoder = ldpc.Vibe(circuit_model("bb144_uniform_d12_p1e-3_xz"), axes=axes, stop_at_first_valid_path=first_valid)
    sector._core._set_worker_processes(4096)
    try:
        batch = decoder.batch_decode(shots, num_threads=1)
    finally:
        sector._core._set_worker_processes(1)
    tiles = lanes is not None and decoder.lane_width >= lanes
    widths = {decoder.lane_width if tiles else 1}
    if not is_neon_build():  # there the tiles may fit a worker's part of the caches
        widths.add(decoder.lane_width)
    assert decoder.lane_width > 1 and decoder.counters["lane_width"] in widths
    np.testing.assert_array_equal(batch, [decoder.decode(row, num_threads=1) for row in shots])
    if resolved_team_width(2) == 2:
        fired = shots.any(axis=1)
        np.testing.assert_array_equal(decoder.batch_decode(shots[fired][:2], num_threads=2), batch[fired][:2])
        assert decoder.counters["lane_width"] == 1


@pytest.mark.parametrize("name, options, sparse", [
    ("surface_uniform_d9_x_p1e-3", {}, True),
    ("surface_uniform_d9_x_p1e-3", {"ensemble_size": 1}, True),
    ("surface_uniform_d9_x_p1e-3", {"stop_at_first_valid_path": True}, True),
    ("surface_uniform_d9_x_p1e-3", {"precision": "f32"}, False),
    ("surface_uniform_d5_x_p1e-3", {}, False),
    ("bb72_uniform_d6_p1e-3_xz", {}, True),
    ("bb72_uniform_d6_p1e-3_xz", {"axes": "vertical"}, False),
    ("bb72_uniform_d6_p1e-3_xz", {"_local_check_interval": 4}, False),
    ("bb72_uniform_d6_p1e-3_xz", {"prior_policy": "hard_reweight"}, False),
    ("bb72_uniform_d6_p1e-3_xz", {"prior_policy": "feedback", "_interface_rule": "minsum"}, False),
    ("bb72_uniform_d6_p1e-3_xz", {"fractional_bits": 8}, False),
    ("bb72_uniform_d6_p3e-3_xz", {}, False),
    ("bb72_uniform_d6_p1e-3_x", {}, False),
])
def test_sparse_shots_leave_half_filled_tiles_past_the_l2(name, options, sparse):
    """Eight int16 lanes fill half an AVX2 vector. Where the priors fire few detectors, a batch of a model with two sectors
    runs whole shots once a round of its tiles outgrows the core's L2 (1.6 MB here at least; a larger L2 keeps them).
    Smaller rounds, denser shots, one sector alone, paths without an exchange or with the min-sum one, vertical paths,
    rarer checks, codes without headroom and float tiles keep eight lanes on one worker. The rows are the tiles' either
    way."""
    skip_without_route_object("the eight-lane tile rule", "avx2")
    circuit = packaged_circuit(name)
    shots = circuit.compile_detector_sampler(seed=11).sample(96).astype(np.uint8)
    model = circuit_model(name)
    decoder = ldpc.Vibe(model, backend="avx2", **options)
    tiles = ldpc.Vibe(model, backend="avx2", _force_lane_width=8, **options)
    np.testing.assert_array_equal(decoder.batch_decode(shots, num_threads=1), tiles.batch_decode(shots, num_threads=1))
    assert tiles.counters["lane_width"] == 8
    if sparse and decoder.counters["lane_width"] == 8:
        pytest.skip("a round of the tiles fits in this host's L2")
    assert decoder.counters["lane_width"] == (1 if sparse else 8)


def _worker_count(_):
    counted = []
    held, sector._core._set_worker_processes = sector._core._set_worker_processes, counted.append
    try:
        sector._note_worker_processes()
    finally:
        sector._core._set_worker_processes = held
    return counted


@pytest.mark.parametrize("from_a_thread", [False, True])
def test_a_multiprocessing_worker_counts_the_workers_of_its_parent(from_a_thread):
    """A process on its own counts nothing; one that ``multiprocessing`` started counts its parent's workers, whichever
    thread of the parent started them, where the system lists them, and one a core where it does not."""
    assert _worker_count(None) == []
    listed = [thread / "children" for thread in Path(f"/proc/{os.getpid()}/task").glob("*") if (thread / "children").exists()]
    before = sum(len(children.read_text().split()) for children in listed)
    counts = []

    def count():
        with multiprocessing.get_context("spawn").Pool(3) as pool:
            counts.extend(pool.map(_worker_count, range(6)))

    if from_a_thread:
        thread = threading.Thread(target=count)
        thread.start()
        thread.join()
    else:
        count()
    assert len(counts) == 6 and counts == counts[:1] * 6
    assert counts[0][0] in (range(3, 4 + before) if listed else [os.cpu_count()])
