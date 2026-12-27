"""``correction_limit``: the complete-round (k-converged) rule over a sector path ensemble.

A path converges at the first checkpoint that may stop it (``stop_at_first_valid`` with
``min_feedback_visits``) at or after its first proof of the original syndrome. The shot's cutoff
is the earliest checkpoint by which K paths converged: every path converging at or before it
competes on (cost, content, path) and later ones are cut; with fewer than K converging, every
path completes and the proven ones compete. The oracle below runs each path alone (one-path
decoders built from the ensemble's own local orders) and applies that definition literally.
"""


import numpy as np
import pytest

import ldpc
from ldpc.sector import SECTOR_ROUTES, SectorModel
from _helpers import (
    l3_domain_core_counts, omp_thread_limit, openmp_runtime, rows_and_routes, sector_cuda_owner as cuda_owner,
    SectorDecoder)
from _circuits import numpy_shots, raw_matrices, surface_circuit, three_bit_split_model as _small_model

stim = pytest.importorskip("stim")

INF = 10**9
PATHS = 4
# A build without OpenMP runs every single-shot path on one worker.
OPENMP = hasattr(openmp_runtime(), "omp_get_max_threads")
def recipe(**changes):
    # The complete-round rule named: CUDA defaults to arrival under a K rule.
    options = dict(passes=6, ensemble_size=PATHS, interface_rule="minsum", direction="sector_0_first",
                   stop_at_first_valid=True, stop_at_first_valid_path=False, layered=False,
                   member_cutoff="complete_round")
    return {**options, **changes}


def _noisy(drawn, kept):
    """A d=3 memory where paths converge at different checkpoints (the oracle test checks it), and `kept` shots with
    defects of `drawn`."""
    circuit = surface_circuit(p=0.03)
    shots, _ = numpy_shots(raw_matrices(circuit.detector_error_model()), drawn)
    return SectorModel.from_circuit(circuit), shots[shots.any(axis=1)][:kept]


@pytest.fixture(scope="module")
def noisy():
    return _noisy(400, 150)


def path_records(model, shots, first_stage=False, **options):
    """Per shot and path: (convergence checkpoint or INF, cost, correction, repaired) of that path run alone; a path
    that proves nothing is repaired from its own state, as the ensemble repairs it. With `first_stage`, also per shot
    and path the (cost, correction) of its repaired checkpoint-0 state (the same path stopped after its first two
    visits and repaired there), or None."""
    ensemble = SectorDecoder(model, backend="scalar", **options)
    solo_options = {key: value for key, value in options.items()
                    if key not in ("ensemble_size", "stop_at_first_valid_path", "layered")}
    orders = [[ensemble.path_order(k, 0).tolist(), ensemble.path_order(k, 1).tolist()] for k in range(options["ensemble_size"])]
    solo = [SectorDecoder(model, backend="scalar", ensemble_size=1, _explicit_orders=orders[k], **solo_options)
            for k in range(options["ensemble_size"])]
    pair_options = {key: value for key, value in solo_options.items()
                    if key not in ("passes", "iterations_per_pass", "stop_at_first_valid", "_min_feedback_visits")}
    pair = [SectorDecoder(model, backend="scalar", ensemble_size=1, _explicit_orders=orders[k], passes=2,
                          iterations_per_pass=ensemble.pass_plan(k)["iterations_per_pass"][:2], **pair_options)
            for k in range(options["ensemble_size"])] if first_stage else []
    records, firsts = [], []
    for syndrome in shots:
        row = []
        for decoder in solo:
            bits = bytes(decoder.decode_correction(syndrome))
            # A converged path stopped where it converged, so it evaluated checkpoints 0..conv.
            route, conv = decoder.last_result["route"], decoder.counters["checkpoints_run"] - 1
            proven = route in ("threshold", "lift")
            repaired = route == "sector_repair"
            row.append((conv if proven else INF, decoder.last_result["cost"] if proven or repaired else None, bits, repaired))
        records.append(row)
        first = []
        for decoder in pair:
            bits = bytes(decoder.decode_correction(syndrome))
            repaired = decoder.last_result["route"] == "sector_repair"
            first.append((decoder.last_result["cost"], bits) if repaired else None)
        firsts.append(first)
    return (records, firsts) if first_stage else records


def expected_selection(row, k, first=None):
    """The cutoff, and the (cost, content, path) minimum over the paths converging at or before it; with no cutoff
    (fewer than K converged) every proven or repaired path competes. Given `first` (a shot's first-stage records),
    a shot no path proved also competes every path's repaired checkpoint-0 state, after every terminal repair."""
    cutoff = sorted(conv for conv, _, _, _ in row)[k - 1]
    admitted = [(cost, bits, path, repaired) for path, (conv, cost, bits, repaired) in enumerate(row)
                if (conv < INF and conv <= cutoff) or (cutoff == INF and repaired)]
    if first is not None and all(conv == INF for conv, _, _, _ in row):
        admitted += [(record[0], record[1], len(row) + path, True) for path, record in enumerate(first) if record]
    return cutoff, min(admitted) if admitted else None


@pytest.mark.parametrize("profile", [{}, {"iterations_per_pass": [1, 2, 2, 1, 2, 1]}], ids=["even", "iterations_per_pass"])
@pytest.mark.parametrize("min_feedback_visits", [0, 1])
@pytest.mark.parametrize("backend", ["cpu", "cpu_team", "cpu_split", "cuda"])
def test_correction_limit_selects_the_literal_complete_round_winner(noisy, backend, min_feedback_visits, profile):
    model, shots = noisy
    options = recipe(_min_feedback_visits=min_feedback_visits, **profile)
    # CUDA keeps float by default, so its CPU records name the same store; the CPU backends run the default route.
    # The CPU also competes the first-stage repairs on a shot no path proved; the CUDA owner does not.
    records, firsts = path_records(model, shots, first_stage=True, **options,
                                   **({"precision": "f32"} if backend == "cuda" else {}))
    if backend == "cuda":
        firsts = [None] * len(records)
    threads = {"cpu_team": 4, "cpu_split": 2 * PATHS}.get(backend, 1)
    limit = omp_thread_limit()
    # A shot no path proved ran every path in full and repaired each, as cost selection does on the same backend.
    unlimited = (cuda_owner(model, chunk_shots=64, **options) if backend == "cuda"
                 else SectorDecoder(model, **options))
    for k in (1, 2):
        decoder = (cuda_owner(model, correction_limit=k, chunk_shots=64, **options) if backend == "cuda"
                   else SectorDecoder(model, correction_limit=k, **options))
        cut = deep = repairs = 0
        for syndrome, row, first in zip(shots, records, firsts, strict=True):
            cutoff, winner = expected_selection(row, k, first)
            actual = bytes(decoder.decode_correction(syndrome, num_threads=threads))
            if threads > 1 and OPENMP:  # the path team the host cap admits (one worker a physical core) and its helpers
                cores = min(int(ldpc._core._runtime_cpu_budget()[1]), decoder.worker_cap)
                team = min(threads, decoder.worker_cap, PATHS, cores)
                split = team > 1 and threads >= 2 * team and cores >= 2 * team
                # the split needs every worker pair in the caller's L3 domain (either answer across domains of
                # different sizes)
                domains = l3_domain_core_counts() or [2 * team]
                assert decoder.counters["workers_used"] in {
                    min(limit, 2 * team if split and domain >= 2 * team else team) for domain in domains}
            if winner is None:  # no path proved and no repair succeeded: cost selection's answer
                assert actual == bytes(unlimited.decode_correction(syndrome, num_threads=threads))
                assert decoder.last_result == unlimited.last_result
                continue
            cost, bits, path, repaired = winner
            assert actual == bits and decoder.last_result["cost"] == cost
            if repaired:  # a repaired candidate reads back path 0 at its last checkpoint
                assert decoder.last_result["route"] == "sector_repair"
                repairs += 1
                continue
            assert decoder.last_result["path"] == path
            assert decoder.last_result["route"] in ("threshold", "lift")
            deep += 0 < cutoff < INF
            cut += any(conv < INF and conv > cutoff for conv, _, _, _ in row)
        # Fail loudly when the fixture stops separating K from first-valid selection.
        assert deep > 0 and cut > 0 and repairs > 0, (backend, k, deep, cut, repairs)
        batch_bits, batch_routes = decoder.batch_decode_correction(shots, details=True)
        batch_routes = batch_routes.route
        for syndrome, bits, route in zip(shots, batch_bits, batch_routes, strict=True):
            np.testing.assert_array_equal(bits, decoder.decode_correction(syndrome, num_threads=1))
            assert SECTOR_ROUTES[route] == decoder.last_result["route"]


@pytest.mark.parametrize("backend", ["cpu", "cpu_team"])
def test_a_shot_no_path_proved_competes_every_first_stage_repair(backend):
    """Cost selection repairs every path that proves nothing. On a shot no path proved, each path's repaired
    checkpoint-0 state competes too: the cheapest correction by configuration cost wins, a first-stage one on some
    shots. A proved shot keeps the cost-selection answer."""
    model, shots = _noisy(5000, 2000)  # a first-stage correction wins about one shot in 170
    options = {key: value for key, value in recipe().items() if key != "member_cutoff"}
    records, firsts = path_records(model, shots, first_stage=True, **options)
    decoder = SectorDecoder(model, **options)
    threads = 4 if backend == "cpu_team" else 1
    first_stage = proved = 0
    for syndrome, row, first in zip(shots, records, firsts, strict=True):
        _, winner = expected_selection(row, PATHS, first)  # K = paths: every proven or repaired path competes
        actual = bytes(decoder.decode_correction(syndrome, num_threads=threads))
        if winner is None:
            assert decoder.last_result["route"] == "unresolved"
            continue
        cost, bits, path, repaired = winner
        assert actual == bits and decoder.last_result["cost"] == cost
        assert decoder.last_result["route"] == ("sector_repair" if repaired else decoder.last_result["route"])
        first_stage += path >= len(row)
        proved += not repaired
    assert first_stage > 0 and proved > 0, (first_stage, proved)


# With repair too: a shot with fewer than K converged paths competes every path, repaired ones included.
@pytest.mark.parametrize("repair", ["lsd", None])
@pytest.mark.parametrize("min_feedback_visits", [0, 1])
def test_a_limit_of_every_path_is_the_unlimited_decoder_on_cpu(noisy, min_feedback_visits, repair):
    model, shots = noisy
    options = recipe(_min_feedback_visits=min_feedback_visits, repair=repair)
    plain = SectorDecoder(model, **options)
    full = SectorDecoder(model, correction_limit=PATHS, **options)
    for expected, actual in zip(rows_and_routes(plain.batch_decode_correction(shots, details=True)), rows_and_routes(full.batch_decode_correction(shots, details=True)), strict=True):
        np.testing.assert_array_equal(actual, expected)
    for syndrome in shots[:40]:
        for threads in (1, 4):
            np.testing.assert_array_equal(full.decode_correction(syndrome, num_threads=threads),
                                          plain.decode_correction(syndrome, num_threads=threads))
            assert full.last_result == plain.last_result


@pytest.mark.parametrize("repair", ["lsd", None])
@pytest.mark.parametrize("use_cuda_graph", [True, False])
def test_a_limit_of_every_path_is_the_unlimited_decoder_on_cuda(noisy, use_cuda_graph, repair):
    model, shots = noisy
    options = recipe(chunk_shots=3, use_cuda_graph=use_cuda_graph, repair=repair)
    plain = cuda_owner(model, **options)
    full = cuda_owner(model, correction_limit=PATHS, **options)
    for expected, actual in zip(rows_and_routes(plain.batch_decode_correction(shots, details=True)), rows_and_routes(full.batch_decode_correction(shots, details=True)), strict=True):
        np.testing.assert_array_equal(actual, expected)
    for syndrome in shots[:12]:
        np.testing.assert_array_equal(full.decode_correction(syndrome), plain.decode_correction(syndrome))
        assert full.last_result == plain.last_result


def test_a_small_limit_runs_fewer_visits_than_the_unlimited_decoder(noisy):
    model, shots = noisy
    work = {}
    for k in (0, 1, PATHS):
        decoder = SectorDecoder(model, backend="scalar", correction_limit=k, **recipe())
        decoder.batch_decode_correction(shots, num_threads=1)
        work[k] = decoder.counters["passes_run"]
    assert work[0] == work[PATHS] and work[1] < work[PATHS]


def test_a_limit_of_one_stops_the_path_team_at_the_shared_bound(noisy):
    # Two workers over eight paths: on this shot path 0 converges at checkpoint 0, path 1 never converges and
    # paths 2-7 converge later or never, so a path dealt after path 0 stops at checkpoint 0; a limit of every
    # path runs each path to its own convergence.
    model, _ = noisy
    options = recipe(ensemble_size=8)
    pinned = np.zeros(model.detector_count, dtype=np.uint8)
    pinned[[2, 3, 4, 5, 6, 12, 13, 17, 21]] = 1
    (row,) = path_records(model, [pinned], **options)
    assert row[0][0] == 0 and row[1][0] == INF and all(0 < conv for conv, _, _, _ in row[2:])
    passes = {}
    for k in (1, 8):
        decoder = SectorDecoder(model, correction_limit=k, **options)
        runs = []
        for _ in range(3 if k == 1 else 1):  # the fewest of three K = 1 calls: one preemption cannot hide the bound
            decoder.decode_correction(pinned, num_threads=2)
            runs.append(decoder.counters["passes_run"])
        passes[k] = min(runs)
    assert passes[1] < passes[8]


@pytest.mark.parametrize("changes,message", [
    (dict(correction_limit=-1), "sector: correction_limit must"),
    (dict(correction_limit=PATHS + 1), "sector: correction_limit must"),
    (dict(stop_at_first_valid_path=True), "stop_at_first_valid_path"),
    (dict(stop_at_first_valid=False), "stop_at_first_valid"),
    (dict(ensemble_size=2, _path_visit_options=[[3, 2, 0], [3, 2, 1]], correction_limit=1), "per-path visit plans"),
    (dict(passes=2), "stop_at_first_valid"),  # the no-exchange mode refuses stop_at_first_valid itself
    (dict(member_cutoff="first"), "member_cutoff must be complete_round or arrival"),
])
def test_correction_limit_refusals(changes, message):
    model = SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\nerror(0.07) D2\nerror(0.04) D1 D2"),
        partition=[0, 1, 0])
    options = {**recipe(correction_limit=2), **changes}
    if "_path_visit_options" in changes:
        # The per-path records supply both fields. Reach the cutoff refusal on that plan.
        del options["passes"], options["direction"]
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, backend="scalar", **options)
    if hasattr(ldpc._core, "_SectorDecoderCuda"):  # the shared validator refuses before any device work
        with pytest.raises(ValueError, match=message):
            SectorDecoder._validate_preparation(model, backend="cuda", **options)


def test_a_limit_repairs_each_path_that_proves_nothing():
    model = SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\nerror(0.07) D2\nerror(0.04) D1 D2"),
        partition=[0, 1, 0])
    assert SectorDecoder(model, backend="scalar", **recipe(correction_limit=2)).explain()["repair"] == "every_path"


def _assert_one_answer(cpu, model, shots, backend, options):
    """The CPU lanes answer as the CPU path team does, or as CUDA."""
    bits, routes = cpu.batch_decode_correction(shots, num_threads=1, details=True)
    routes = routes.route
    assert SECTOR_ROUTES.index("sector_repair") in routes
    if backend == "cuda":
        gpu = cuda_owner(model, chunk_shots=64, **options)
        for expected, actual in zip((bits, routes), rows_and_routes(gpu.batch_decode_correction(shots, details=True)), strict=True):
            np.testing.assert_array_equal(actual, expected)
        return
    for syndrome, row, route in zip(shots, bits, routes, strict=True):
        np.testing.assert_array_equal(cpu.decode_correction(syndrome, num_threads=4), row)
        assert cpu.last_result["route"] == SECTOR_ROUTES[route]


@pytest.mark.parametrize("backend", ["cpu_team", "cuda"])
@pytest.mark.parametrize("k", [1, 2])
def test_a_limit_with_every_visit_repair_is_one_answer_on_every_route(noisy, backend, k):
    """Per-visit repair under a limit: the CPU lanes, the CPU path team and CUDA publish one answer."""
    model, shots = noisy
    options = recipe(correction_limit=k, repair="lsd", intervisit_repair="every_visit")
    cpu = SectorDecoder(model, **options, **({"precision": "f32"} if backend == "cuda" else {}))
    _assert_one_answer(cpu, model, shots, backend, options)


@pytest.fixture(scope="module")
def noisier():
    """A d=3 memory at 5 % where K paths often converge only at the last checkpoint after a path was repaired."""
    circuit = surface_circuit(p=0.05)
    shots = circuit.compile_detector_sampler(seed=11).sample(1000).astype(np.uint8)
    return SectorModel.from_circuit(circuit), shots[shots.any(axis=1)]


@pytest.mark.parametrize("backend", ["cpu_team", "cuda"])
@pytest.mark.parametrize("k", [2, 3])
def test_a_limit_repairs_paths_into_one_answer_on_every_route(noisier, backend, k):
    """Each path that proves nothing is repaired; a repaired candidate competes only on a shot with no cutoff."""
    model, shots = noisier
    options = recipe(correction_limit=k)
    # Against CUDA the CPU twin (the CUDA owner's repair rules, without the first-stage repair).
    cpu = SectorDecoder(model, **options, **({"precision": "f32", "_cuda_twin": True} if backend == "cuda" else {}))
    _assert_one_answer(cpu, model, shots, backend, options)


def test_the_sector_only_mode_admits_a_limit_without_stop_at_first_valid(noisy):
    """At passes=2 every proven path converges at the one checkpoint: any K is the K = paths answer."""
    model, shots = noisy
    options = recipe(passes=2, stop_at_first_valid=False, repair=None)
    full = rows_and_routes(SectorDecoder(model, correction_limit=PATHS, **options).batch_decode_correction(shots, details=True))
    for decoder in (SectorDecoder(model, correction_limit=2, **options),
                    SectorDecoder(model, correction_limit=0, **options)):
        for expected, actual in zip(full, rows_and_routes(decoder.batch_decode_correction(shots, details=True)), strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_member_cutoff_reads_back_and_defaults_by_backend():
    model = _small_model()
    options = {key: value for key, value in recipe(correction_limit=2).items() if key != "member_cutoff"}
    assert SectorDecoder(model, **options).explain()['options']['member_cutoff'] == "complete_round"
    arrival = SectorDecoder(model, member_cutoff="arrival", **options)
    assert arrival.explain()['options']['member_cutoff'] == "arrival"
    if hasattr(ldpc._core, "_SectorDecoderCuda") and ldpc._decoder_support_matrix()["BpDecoder"].get("cuda"):
        # CUDA races a K rule's paths when member_cutoff is omitted; without a K rule it reads complete_round.
        assert cuda_owner(model, **options).explain()['options']['member_cutoff'] == "arrival"
        unlimited = {**options, "correction_limit": 0}
        assert cuda_owner(model, **unlimited).explain()['options']['member_cutoff'] == "complete_round"


def test_arrival_at_every_path_is_the_complete_round_answer_on_the_tiled_route(noisy):
    """K = paths: arrival admits every proven path, the complete round's candidates."""
    model, shots = noisy
    options = recipe(correction_limit=PATHS, repair=None)
    complete = SectorDecoder(model, **options)
    arrival = SectorDecoder(model, **{**options, "member_cutoff": "arrival"})
    for expected, actual in zip(rows_and_routes(complete.batch_decode_correction(shots, num_threads=1, details=True)),
                                rows_and_routes(arrival.batch_decode_correction(shots, num_threads=1, details=True)), strict=True):
        np.testing.assert_array_equal(actual, expected)
