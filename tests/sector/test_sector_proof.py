"""``proof='logical_sector'``: the sector decoder's one-basis proof.

A proof of the rows of the sector ``s`` the observables factor through also counts (tier 2), publishing the
canonical lift of ``u_s`` (pinned by property in ``tests/cpp/sector_decoder_probe.cpp``); it ranks after every
whole-syndrome proof, the stops and the selection count it, and repair solves sector ``s`` only. A correction call
solves the other sector on the path that won. These cells hold the refusals, the corrections, the read-back, the tier
order, the stops, the repair counts and route identity.
"""

import hashlib
import re

import numpy as np
import pytest

from _helpers import (
    drain, frozen_stim_inputs_hold, NO_CORRECTION, row_and_flag, rows_and_flags, rows_and_routes, sector_cuda_owner as cuda_owner, SectorDecoder,
    skip_unless_frozen_stim_inputs_hold)
from ldpc.sector import SECTOR_ROUTES, SectorModel
from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates
import ldpc
from _circuits import both_sides_dem, surface_circuit, three_bit_split_model as split

stim = pytest.importorskip("stim")

SELECTIONS = {
    "cost": dict(stop_at_first_valid_path=False),
    "first_valid": dict(stop_at_first_valid_path=True),
    "k1": dict(stop_at_first_valid=True, stop_at_first_valid_path=False, correction_limit=1,
               member_cutoff="complete_round"),  # named: CUDA defaults to arrival under a K rule
}
PROOF = ("route", "valid", "cost", "path", "cycle")
REFUSAL = (
    "sector: proof='logical_sector' needs window_proof_model (_window_proof_model in Python) for a window's model: "
    "its proof scope is certified at construction against the enclosing whole SectorModel; "
    "supply that model to construct or revalidate"
)


def recipe(selection="cost", **changes):
    return {**dict(ensemble_size=8, layered=True), **SELECTIONS[selection], **changes}


def memory(count, seed=11, basis="z"):
    """A noisy d=3 memory (a Z memory's observables factor through sector 1) and its non-zero shots."""
    circuit = surface_circuit(basis=basis, p=0.03)
    shots = circuit.compile_detector_sampler(seed=seed).sample(count).astype(np.uint8)
    return circuit, SectorModel.from_circuit(circuit), shots[shots.any(axis=1)]


@pytest.fixture(scope="module")
def noisy():
    _, model, shots = memory(400)
    return model, shots


@pytest.mark.parametrize("changes,message", [
    (dict(passes=2), r"passes > 2"),
    (dict(_prior_policy="fixed_marginals"), r"fixed_marginals"),
    (dict(ensemble_size=2, _path_visit_options=[[3, 5, 0], [3, 5, 1]]), r"refuses path_visit_options"),
    (dict(_fallback="full_lsd"), r"full-matrix fallback"),
    (dict(model="split"), r"factor through exactly one sector"),
    (dict(model="window"), "^" + re.escape(REFUSAL) + "$"),
    (dict(proof="logical"), r"proof must be 'syndrome' or 'logical_sector'"),
])
def test_logical_sector_refusals(noisy, changes, message):
    model = noisy[0]
    changes = dict(changes)
    model_kind = changes.pop("model", None)
    if model_kind == "split":
        model = split()
    elif model_kind == "window":
        model = SectorModel._from_parent_records(model.parents, detector_count=model.detector_count,
            observable_count=model.observable_count, labels=model.partition.labels, source=dict(model._source),
            logical_sector=1)
    options = {**recipe(), "proof": "logical_sector", **changes}
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, **options)
    with pytest.raises(ValueError, match=message):
        SectorDecoder._validate_preparation(model, **options)


@pytest.mark.parametrize("keywords", [{}, dict(precision="i8", min_sum_normalization=0.8), dict(precision="f32"),
                                      dict(refinement=0), dict(repair="osd"), dict(repair=None)], ids=str)
@pytest.mark.parametrize("sides", ["one", "both"])
def test_a_correction_has_the_flips_of_decode_and_explains_every_detector(sides, keywords):
    # One decoder takes prediction and correction calls in turn, one shot and batches, before and after new priors.
    dem = surface_circuit(p=0.02).detector_error_model() if sides == "one" else both_sides_dem(2e-2)
    decoder = ldpc.Vibe(dem, **keywords)
    explained = decoder.explain()
    assert explained["options"]["proof"] == "logical_sector" and ("halves" in explained) == (sides == "both")
    checks, observables = (np.array([np.isin(np.arange(count), getattr(parent, name)) for parent in decoder.model.parents])
                           for name, count in (("detectors", dem.num_detectors), ("observables", dem.num_observables)))
    shots = dem.compile_sampler(seed=5).sample(300)[0].astype(np.uint8)
    for priors in (None, np.random.default_rng(1).uniform(1e-3, 5e-2, len(checks))):
        if priors is not None:
            decoder.update_channel_probs(priors)
        flips, solved = rows_and_flags(decoder.batch_decode(shots, num_threads=1, details=True))
        rows, proved = rows_and_flags(decoder.batch_decode_correction(shots, num_threads=1, details=True))
        np.testing.assert_array_equal(rows @ observables % 2, flips)
        np.testing.assert_array_equal((rows @ checks % 2 == shots).all(axis=1), proved)
        assert solved.all() and proved.all() if keywords.get("repair", "lsd") else 0 < proved.sum() <= solved.sum() < len(shots)
        for threads in (2, 8, 0):
            for got, want in zip(rows_and_flags(decoder.batch_decode_correction(shots, num_threads=threads, details=True)), (rows, proved)):
                np.testing.assert_array_equal(got, want)
        for threads, count in ((1, 1), (8, 1), (0, 3), (2, 0)):
            np.testing.assert_array_equal(decoder.batch_decode_correction(shots[:count], num_threads=threads), rows[:count])
        packed = decoder._native.batch_decode(np.packbits(shots, axis=1, bitorder="little"), 2, False, True)[0]
        np.testing.assert_array_equal(packed, np.packbits(rows, axis=1, bitorder="little"))
        for threads in (1, 2, 8):
            for shot in range(0, 300, 10):
                np.testing.assert_array_equal(decoder.decode_correction(shots[shot], num_threads=threads), rows[shot])
                assert decoder.converged == proved[shot]
                np.testing.assert_array_equal(decoder.decode(shots[shot], num_threads=threads), flips[shot])
                assert decoder.converged == solved[shot]


def test_a_window_of_the_logical_sector_gives_no_correction(noisy):
    model, shots = noisy
    rounds = detector_rounds_from_coordinates(memory(1)[0], time_coordinate=2)
    for width in (2, 3, 4, 10):  # partial and full-width windows alike publish logical calls only
        window = SlidingWindowDecoder._from_sector(model, rounds, window=width, proof="logical_sector", **recipe())
        for call in (lambda: rows_and_flags(window.batch_decode_correction(shots[:4], details=True)), lambda: row_and_flag(window.batch_decode_correction, shots[0], num_threads=1)):
            with pytest.raises(ValueError, match=NO_CORRECTION):
                call()
        with pytest.raises(ValueError, match="publish_corrections=False"):
            window.start_stream(1)


@pytest.mark.parametrize("basis", ["z", "x"])
def test_logical_sector_windows(basis):
    # A window certifies the whole model's logical sector (a Z memory's is sector 1, an X memory's sector 0): full
    # width is the whole decoder byte for byte; partial windows prove that sector's rows of the original syndrome,
    # and their logical rows are the projection of the committed parents (the live stream's deltas XOR to the same
    # prediction).
    circuit, model, shots = memory(400, basis=basis)
    assert model.native.logical_sector == (1 if basis == "z" else 0)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    whole = SectorDecoder(model, **recipe(), proof="logical_sector")
    want, routes = whole.batch_decode(shots, num_threads=1, details=True)
    routes = routes.route
    full = SlidingWindowDecoder._from_sector(model, rounds, window=10, proof="logical_sector", **recipe())
    assert full.proof_scope == "logical_sector"
    got, got_ok = full.batch_decode(shots, num_threads=1, details=True)
    got_ok = got_ok.converged
    assert np.array_equal(got, want)
    assert np.array_equal(got_ok, routes != SECTOR_ROUTES.index("unresolved"))
    assert full.counters["full_window_bypass"]
    logical_rows = np.asarray(model.partition.labels) == model.native.logical_sector
    for width, commit in ((2, 1), (3, 1), (3, 2)):
        window = SlidingWindowDecoder._from_sector(model, rounds, window=width, commit=commit,
                                                  proof="logical_sector", **recipe())
        logical, satisfied = window.batch_decode(shots, num_threads=1, details=True)
        satisfied = satisfied.converged
        assert logical.shape == want.shape and satisfied.dtype == np.bool_
        assert satisfied.mean() > 0.9
        with window.start_stream(len(shots), publish_corrections=False) as session:
            final, final_ok, live = drain(session, shots, window.plan, rounds)
        assert np.array_equal(final, logical) and np.array_equal(live, logical)
        assert np.array_equal(final_ok, satisfied)
        assert logical_rows.any() and not logical_rows.all()


def test_logical_sector_windows_take_hard_paths():
    # The mixed feedback and hard_reweight cohort through logical-sector windows: every local model
    # prepares its own hard-path rules, the full width is the whole decoder byte for byte and a partial window's
    # live stream publishes its batch logical rows and flags.
    circuit, model, shots = memory(200)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    options = {**recipe(), "proof": "logical_sector", "precision": "f32",
               "prior_policy": ["feedback", "hard_reweight"] * 4}
    want, routes = SectorDecoder(model, **options).batch_decode(shots, num_threads=1, details=True)
    routes = routes.route
    full = SlidingWindowDecoder._from_sector(model, rounds, window=10, **options)
    got, ok = full.batch_decode(shots, num_threads=1, details=True)
    ok = ok.converged
    assert np.array_equal(got, want) and np.array_equal(ok, routes != SECTOR_ROUTES.index("unresolved"))
    window = SlidingWindowDecoder._from_sector(model, rounds, window=2, **options)
    logical, satisfied = window.batch_decode(shots, num_threads=1, details=True)
    satisfied = satisfied.converged
    assert satisfied.mean() > 0.9
    with window.start_stream(len(shots), publish_corrections=False) as session:
        while True:
            while session.decode_ready():
                session.pop_committed()
            if session.next_round is None:
                break
            session.push_round(session.next_round, shots[:, session.next_rows])
        final, final_ok = session.finish()
    assert np.array_equal(final, logical) and np.array_equal(final_ok, satisfied)


def marked(model, sector=1):
    # The model's own parents behind a window's marker, as a window's local model carries it.
    return SectorModel._from_parent_records(model.parents, detector_count=model.detector_count,
        observable_count=model.observable_count, labels=model.partition.labels, source=dict(model._source),
        logical_sector=sector)


def test_window_models_decode_through_their_window_only(noisy):
    # A decoder on a window's model, prepared with its enclosing whole model (the window's private certificate),
    # refuses every call of its own: only its window, which certifies the sector on the whole model, reads its
    # candidates.
    model, shots = noisy
    inner = SectorDecoder(marked(model), **recipe(), proof="logical_sector", _window_proof_model=model.native)
    for call in (lambda: inner.decode(shots[0]), lambda: rows_and_routes(inner.batch_decode(shots[:4], details=True)),
                 lambda: inner.decode_correction(shots[0]), lambda: inner.batch_decode_correction(shots[:4])):
        with pytest.raises(ValueError, match="certifies through its window only"):
            call()


def test_window_models_prepare_only_with_their_enclosing_model(noisy):
    # A window's model takes proof = logical_sector only with an enclosing whole model that certifies the window's
    # marked sector: without one, with a marked model in its place or with a marker naming the other sector, the
    # preparation refuses; a whole model refuses the certificate.
    model, _ = noisy
    options = dict(recipe(), proof="logical_sector")
    with pytest.raises(ValueError, match="^" + re.escape(REFUSAL) + "$"):
        SectorDecoder(marked(model), **options)
    with pytest.raises(ValueError, match="certifies a whole SectorModel only"):
        SectorDecoder(marked(model), **options, _window_proof_model=marked(model).native)
    with pytest.raises(ValueError, match="certifies another sector"):
        SectorDecoder(marked(model, sector=0), **options, _window_proof_model=model.native)
    with pytest.raises(ValueError, match="certifies a window's model only"):
        SectorDecoder(model, **options, _window_proof_model=model.native)


def test_window_proof_scope_is_certified_on_the_whole_model(noisy):
    # The native window certifies the proof sector and its rows on the model it is handed: a marked model, a model
    # whose observables split over both sectors, or another model's matrices refuse; proof_scope reads the scope.
    from ldpc import _core
    from ldpc._sector.model import original_parent_matrices
    model, shots = noisy
    rounds = detector_rounds_from_coordinates(memory(1)[0], time_coordinate=2)
    window = SlidingWindowDecoder._from_sector(model, rounds, window=2, proof="logical_sector", **recipe())
    assert window.proof_scope == "logical_sector"
    assert SlidingWindowDecoder._from_sector(model, rounds, window=2, **recipe()).proof_scope == "syndrome"
    with pytest.raises(ValueError, match="certifies a whole SectorModel only"):
        SlidingWindowDecoder._from_sector(marked(model), rounds, window=2, proof="logical_sector", **recipe())
    logical = _core._window_pcm(original_parent_matrices(model)[2])
    natives = [inner._native for inner in window._inners]
    other = SectorModel.from_circuit(stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2, after_clifford_depolarization=0.03))
    for proof_model, message in ((marked(model).native, "certifies a whole SectorModel only"),
                                 (split().native, "factor through exactly one sector"),
                                 (other.native, "must be its enclosing model's")):
        with pytest.raises(ValueError, match=message):
            _core._WindowDecoder(window._plan._native, natives, logical, 0, proof_model)


@pytest.mark.parametrize("basis", ["z", "x"])
def test_cuda_logical_sector_windows(basis):
    # The CUDA sector window certifies the whole model's logical sector as the CPU one does: at full width it
    # publishes the whole CUDA owner's logical bytes and flags (shots 1, 63, 64, 65 against a 64-shot chunk), its
    # physical calls and a correction-publishing stream refuse, and a partial window's live stream publishes its
    # batch logical rows and flags with no corrections. A window on the card has no joint repair, also at full width.
    circuit, model, shots = memory(200, basis=basis)
    options = {**recipe(iterations_per_pass=[1, 2, 1], prior_policy=["feedback", "hard_reweight"] * 4),
               "proof": "logical_sector", "chunk_shots": 64}
    whole = cuda_owner(model, _joint_repair=False, **options)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    full = SlidingWindowDecoder._from_sector(model, rounds, window=10, backend="cuda", **options)
    assert full.proof_scope == "logical_sector"
    host = {name: value for name, value in options.items() if name != "chunk_shots"}
    twin = SlidingWindowDecoder._from_sector(model, rounds, window=10, precision="f32", _cuda_twin=True, **host)
    for count in (1, 63, 64, 65):
        want, routes = whole.batch_decode(shots[:count], details=True)
        routes = routes.route
        got, ok = full.batch_decode(shots[:count], details=True)
        ok = ok.converged
        assert np.array_equal(got, want) and np.array_equal(got, twin.batch_decode(shots[:count]))
        assert np.array_equal(ok, routes != SECTOR_ROUTES.index("unresolved"))
    with pytest.raises(ValueError, match=NO_CORRECTION):
        full.batch_decode_correction(shots[:4])
    window = SlidingWindowDecoder._from_sector(model, rounds, window=2, backend="cuda", **options)
    with pytest.raises(ValueError, match="publish_corrections=False"):
        window.start_stream(1)
    logical, satisfied = window.batch_decode(shots[:64], details=True)
    satisfied = satisfied.converged
    with window.start_stream(64, publish_corrections=False) as session:
        final, final_ok, live = drain(session, shots[:64], window.plan, rounds)
    assert np.array_equal(final, logical) and np.array_equal(live, logical) and np.array_equal(final_ok, satisfied)


@pytest.mark.parametrize("selection", sorted(SELECTIONS))
def test_cuda_equals_cpu(noisy, selection):
    # The CUDA owner and its CPU twin agree on predictions, routes and physical call refusals.
    model, shots = noisy
    options = {**recipe(selection, iterations_per_pass=[1, 2, 1]), "proof": "logical_sector"}
    gpu = cuda_owner(model, chunk_shots=64, **options)
    want = rows_and_routes(SectorDecoder(model, precision="f32", _cuda_twin=True, **options).batch_decode(shots, num_threads=1, details=True))
    got = rows_and_routes(gpu.batch_decode(shots, details=True))
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match=NO_CORRECTION):
        gpu.batch_decode_correction(shots[:4])


def _non_solver_bytes(owner):
    return owner._native.device_workspace_bytes - sum(owner.counters["repair_workspace_bytes"])


@pytest.mark.parametrize("history", ["final", "round_minimum"])
def test_cuda_reserves_repair_io_for_the_logical_sector_only(noisy, history):
    # A sector-1 proof replaces sector 0's solver I/O with a second sector-1 bank.
    # Outside the solvers it also keeps the checkpoint posterior, saved flag, price and publication, and the second
    # bank's place in the list of the rows to solve.
    model, shots = noisy
    chunk, owners = 64, []
    options = recipe(iterations_per_pass=[1, 2, 1], llr_history=history)
    for proof in ("syndrome", "logical_sector"):
        gpu = cuda_owner(model, chunk_shots=chunk, **options, proof=proof)
        gpu.batch_decode(shots[:chunk])
        owners.append(_non_solver_bytes(gpu))
    assert gpu.counters["repair_workspace_bytes"][0] == 0
    shapes = [model.sector_matrix(s, rewritten=True).shape for s in (0, 1)]
    io = [rows + 5 * cols + 2 for rows, cols in shapes]  # target, bits, f32 LLRs and two flags
    problems = chunk * options["ensemble_size"]
    posterior = 4 * shapes[1][1] * (2 if history == "round_minimum" else 1)
    checkpoint = posterior + 1 + 8 + 4 * model.census["stochastic_parents"]
    assert owners[1] - owners[0] == problems * (io[1] - io[0] + checkpoint + 4)


@pytest.mark.parametrize("iterations,frames", [([1, 2, 1], 0), ([1, 2, 1, 1], 1)])
def test_cuda_prices_only_soft_publications_in_path_order(noisy, iterations, frames):
    """The price reads the other sector's publication of the first checkpoint. A soft path that visits that sector
    again keeps a frame of it; without a later visit the publication itself still holds it."""
    model, shots = noisy
    chunk = 17
    hard, soft = "hard_reweight", "feedback"
    sizes = []
    for policies in ([hard] * 4, [hard, hard, hard, soft], [hard, soft, hard, soft], [hard, soft, soft, soft]):
        options = recipe(
            passes=len(iterations), iterations_per_pass=iterations, ensemble_size=len(policies), proof="logical_sector",
            prior_policy=policies)
        gpu = cuda_owner(model, chunk_shots=chunk, _joint_repair=False, **options)  # as the CPU twin
        cpu = SectorDecoder(model, precision="f32", _cuda_twin=True, **options)
        want, reference = cpu.batch_decode(shots, details=True, num_threads=1)
        got, status = gpu.batch_decode(shots, details=True)
        np.testing.assert_array_equal(got, want)
        for field in ("route", "converged", "selected_member"):
            np.testing.assert_array_equal(getattr(status, field), getattr(reference, field))
        # The same policies under syndrome proof share the device's exact scratch layout and keep no checkpoint bank.
        control = cuda_owner(model, chunk_shots=chunk, **(options | {"proof": "syndrome"}))
        control.batch_decode(shots[:chunk])
        sizes.append(_non_solver_bytes(gpu) - _non_solver_bytes(control))
    frame = chunk * model.census["stochastic_parents"] * 4
    assert np.all(np.diff(sizes) == frames * frame)


def test_cuda_equals_cpu_on_unresolved_rows():
    # A parent-free sector-1 detector leaves half the shots unsolvable: the row repair of logical sector 1 runs
    # alone and an unresolved shot publishes the paths' majority seed, which that sector's gather writes.
    circuit = surface_circuit(5, p=0.02)
    dem = circuit.detector_error_model(decompose_errors=False)
    dem.append(stim.DemInstruction("detector", [], [stim.target_relative_detector_id(dem.num_detectors)]))
    labels = list(np.asarray(SectorModel.from_circuit(circuit).partition.labels)) + [1]
    model = SectorModel.from_dem(dem, partition=labels)
    shots = circuit.compile_detector_sampler(seed=5).sample(400).astype(np.uint8)
    shots = np.ascontiguousarray(np.hstack([shots, (np.arange(400) % 2).astype(np.uint8)[:, None]]))
    options = dict(proof="logical_sector", repair="lsd", stop_at_first_valid=True, stop_at_first_valid_path=True)
    gpu = cuda_owner(model, chunk_shots=64, **options)
    want = rows_and_routes(SectorDecoder(model, precision="f32", **options).batch_decode(shots, num_threads=1, details=True))
    assert np.count_nonzero(want[1] == SECTOR_ROUTES.index("unresolved")) > 0
    for a, b in zip(rows_and_routes(gpu.batch_decode(shots, details=True)), want):
        np.testing.assert_array_equal(a, b)


def test_proof_reads_back(noisy):
    model = noisy[0]
    decoder = SectorDecoder(model, **recipe(), proof="logical_sector")
    assert decoder.explain()['options']['proof'] == "logical_sector"
    assert SectorDecoder(model, **decoder.explain()["options"]).explain()["options"] == decoder.explain()["options"]
    assert "proof logical_sector: a proof of sector 1's rows" in decoder.explain()["description"]
    assert SectorDecoder(model, **recipe()).explain()['options']['proof'] == "syndrome"
    pytest.importorskip("sinter")
    import ldpc
    from ldpc.sinter_decoder import SinterDecoder
    assert SinterDecoder(ldpc.Vibe, method="sector_passing", proof="logical_sector").configuration()["proof"] == \
        "logical_sector"


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_paths_on_two_axes_take_the_limits_of_the_passes_and_the_logical_proof(noisy, backend):
    model, shots = noisy
    axes = ["horizontal", "vertical", "vertical"]
    lead = dict(axes=axes, iterations_per_pass=(1, 2, 4), proof="logical_sector", stop_at_first_valid=True)
    decoder = cuda_owner(model, **lead) if backend == "cuda" else SectorDecoder(model, **lead)
    assert [decoder.pass_plan(p)["iterations_per_pass"] for p in range(3)] == [[1, 2, 4]] * 3
    assert decoder.explain()["axes"] == axes
    assert decoder.batch_decode(shots).shape == (len(shots), model.observable_count)


def test_a_whole_syndrome_proof_outranks_a_cheaper_sector_proof(noisy):
    # Fixed budget and no repair: both proofs see the same trajectories, so wherever a whole-syndrome proof
    # exists the answer is the syndrome rule's, although the sector proofs' alpha0 costs are lower.
    model, shots = noisy
    options = recipe(ensemble_size=4, iterations_per_pass=[1, 2, 1], stop_at_first_valid=False, repair=None)
    syndrome, sector = (SectorDecoder(model, **options, proof=p) for p in ("syndrome", "logical_sector"))
    want, want_routes = syndrome.batch_decode(shots, num_threads=1, details=True)
    want_routes = want_routes.route
    got, got_routes = sector.batch_decode(shots, num_threads=1, details=True)
    got_routes = got_routes.route
    proven = want_routes != SECTOR_ROUTES.index("unresolved")
    np.testing.assert_array_equal(got[proven], want[proven])
    np.testing.assert_array_equal(got_routes[proven], want_routes[proven])
    if frozen_stim_inputs_hold():  # whether the draws hold a shot that a sector proof alone settles
        assert np.count_nonzero(got_routes[~proven] != SECTOR_ROUTES.index("unresolved")) > 0
    for syndrome_row in shots[proven][:40]:
        syndrome.decode(syndrome_row, num_threads=1)
        sector.decode(syndrome_row, num_threads=1)
        assert [sector.last_result[k] for k in PROOF] == [syndrome.last_result[k] for k in PROOF]


@pytest.mark.parametrize("changes,solves", [
    (dict(ensemble_size=1, iterations_per_pass=[1, 2, 1]), 1),
    # Visits Z X Z X: every visit of the logical sector (2), never one of the other.
    (dict(ensemble_size=1, passes=4, iterations_per_pass=[2, 2, 1, 1], intervisit_repair="every_visit"), 2),
])
def test_repair_solves_the_logical_sector_only(noisy, changes, solves):
    # A path that proves nothing is repaired in sector 1 alone: never more solves for a shot than sector 1
    # gets, while the syndrome rule exceeds that on some shots and the sector proof spares every solve on others.
    model, shots = noisy
    options = recipe(**changes)
    syndrome, sector = (SectorDecoder(model, **options, proof=p) for p in ("syndrome", "logical_sector"))
    exceeded = spared = 0
    for row in shots:
        syndrome.decode(row, num_threads=1)
        sector.decode(row, num_threads=1)
        assert sector.counters["sector_repairs"] <= solves
        exceeded += syndrome.counters["sector_repairs"] > solves
        spared += syndrome.counters["sector_repairs"] > 0 and sector.counters["sector_repairs"] == 0 and \
            sector.last_result["valid"]
    assert exceeded > 0 and spared > 0


def test_a_sector_proof_stops_path_zero(noisy):
    # First-valid: a shot whose path 0 proves only sector 1 runs no later path.
    skip_unless_frozen_stim_inputs_hold()  # whether the draws hold such a shot
    model, shots = noisy
    options = recipe("first_valid")
    syndrome, sector = (SectorDecoder(model, **options, proof=p) for p in ("syndrome", "logical_sector"))
    stopped = 0
    for row in shots:
        syndrome.decode(row, num_threads=1)
        sector.decode(row, num_threads=1)
        if syndrome.counters["paths_started"] > 1 and sector.last_result["path"] == 0 and \
                sector.last_result["route"] != "sector_repair":
            stopped += 1
            assert sector.counters["paths_started"] == 1
    assert stopped > 0


# Pinned for these shots and this recipe (two iterations): sector_repairs under proof='syndrome' and 'logical_sector',
# and the prefix of the sha256 digest of the logical_sector logicals and routes. Under cost selection the
# logical_sector count is the path-order rule's: no repair is solved for a path below which the shot already holds
# a whole-syndrome proof.
REPAIRS = {"cost": (1104, 604, "350c0aa7d9dbb2a3"), "first_valid": (61, 47, "29d8ab10ae4ac6d9"),
           "k1": (637, 587, "53a21d69e4988676")}


def test_the_cuda_twin_runs_first_stage_repair_where_the_cuda_owner_does(noisy):
    """The private CPU twin of the CUDA owner (`_cuda_twin=True`) runs the first-stage repair and takes the
    group price where the CUDA owner does, under proof='logical_sector' (there it decodes as the CPU does on these
    recipes); under proof='syndrome' it runs none and keeps the terminal repairs' pins. It reads back under its
    private spelling only."""
    model, shots = noisy

    def run(selection, proof, twin):
        decoder = SectorDecoder(model, precision="f32", **recipe(selection, iterations_per_pass=[1, 2, 1]), proof=proof, _cuda_twin=twin)
        lanes, routes = decoder.batch_decode(shots, num_threads=1, details=True)
        routes = routes.route
        digest = hashlib.sha256(np.ascontiguousarray(lanes).tobytes() + np.ascontiguousarray(routes).tobytes())
        return decoder, decoder.counters["sector_repairs"], digest.hexdigest()[:16]

    for selection, pinned in (("cost", (908, "adf6382ec50a5380")), ("k1", (441, "b01d76c560e69dd0"))):
        if frozen_stim_inputs_hold():
            assert run(selection, "syndrome", True)[1:] == pinned
        twin, repairs, digest = run(selection, "logical_sector", True)
        assert (repairs, digest) == run(selection, "logical_sector", False)[1:]
        assert twin.explain()["options"]["_cuda_twin"] is True and SectorDecoder(model, **twin.explain()["options"]).explain()["options"] == twin.explain()["options"]
    with pytest.raises(TypeError, match="unexpected keyword 'cuda_twin'"):
        SectorDecoder(model, cuda_twin=True)


def test_no_route_solves_a_repair_a_whole_syndrome_proof_outranks(noisy):
    # Cost selection under proof='logical_sector': a repaired candidate certifies sector 1 alone and ranks after
    # every whole-syndrome proof, so no repair is solved for a path below which the shot already holds one. The
    # rule is in path order on every CPU route: a batch's tiles, a one-shot call on one worker and the path team
    # publish one solve count, the same logical row and the same route. On the team a solve that ran before a
    # lower path's proof arrived is not counted, so the count does not follow the arrival order.
    model, shots = noisy
    decoder = SectorDecoder(model, precision="f32", **recipe("cost", iterations_per_pass=[1, 2, 1]), proof="logical_sector")
    rows = shots[:200]
    lanes, routes = decoder.batch_decode(rows, num_threads=1, details=True)
    routes = routes.route
    tiles = {key: decoder.counters[key] for key in ("sector_repairs", "sector_repair_valid")}
    calls = {threads: dict.fromkeys(tiles, 0) for threads in (1, 2, 4)}
    for row, want, route in zip(rows, lanes, routes):
        for threads, count in calls.items():
            np.testing.assert_array_equal(decoder.decode(row, num_threads=threads), want)
            assert decoder.last_result["route"] == SECTOR_ROUTES[route]
            for key in count:
                count[key] += decoder.counters[key]
    assert tiles["sector_repairs"] > 0
    assert calls[1] == calls[2] == calls[4] == tiles


@pytest.mark.parametrize("selection", sorted(REPAIRS))
def test_repair_counts_and_route_identity(noisy, selection):
    # Tiled lanes = the single-shot route = the path team, on logicals and routes; the pinned repair counts and
    # payload digest hold for each selection rule, correction_limit=1 included.
    model, shots = noisy
    counts = []
    for proof in ("syndrome", "logical_sector"):
        decoder = SectorDecoder(model, precision="f32", **recipe(selection, iterations_per_pass=[1, 2, 1]), proof=proof)
        lanes, routes = decoder.batch_decode(shots, num_threads=1, details=True)
        routes = routes.route
        counts.append(decoder.counters["sector_repairs"])
        for row, want, route in zip(shots[:120], lanes, routes):
            for threads in (1, 4):
                np.testing.assert_array_equal(decoder.decode(row, num_threads=threads), want)
                assert decoder.last_result["route"] == SECTOR_ROUTES[route]
    digest = hashlib.sha256(np.ascontiguousarray(lanes).tobytes() + np.ascontiguousarray(routes).tobytes())
    if frozen_stim_inputs_hold():
        whole, certified, payload = REPAIRS[selection]
        assert (counts[1], digest.hexdigest()[:16]) == (certified, payload)
        # Under cost selection a shot whose first whole-syndrome proof is its one cheapest correction runs no later path,
        # so up to a few of the pinned repairs are not solved: how many follows the tiles (the ISA's lanes).
        assert whole - 8 <= counts[0] <= whole if selection == "cost" else counts[0] == whole
