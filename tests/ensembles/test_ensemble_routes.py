"""Every route of an ensemble publishes the bytes of the scalar route.

A route is how the work is done: tiles of shots, the asynchronous cohort, a team of members, node lanes, or one shot after
the other on the members' own kernels. The oracle is ``backend='scalar'`` on one thread, whose rules
``test_ensemble_rules.py`` holds to independent references. ``test_serial_ensemble_route_policy.py`` holds which route a call
takes.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

import ldpc
from _helpers import (
    batch_info, builder_named, cross_shot_widths, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder,
    EnsembleBpOsdDecoder, fixed_degree_matrix, is_unavailable_isa_refusal, node_lane_backends, pack_rows, packed_logical,
    ragged_matrix, unpack_rows)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
NODE_LANE = native.SerialEnsembleNodeLaneMode
CLASSES = {"bare": EnsembleBpDecoder, "lsd": EnsembleBpLsdDecoder, "osd": EnsembleBpOsdDecoder}

STORES = ("f32", "f64", "i16", "i8")
AXES = {"H": [H], "V": [V], "HV": [H, V]}
#: The integer stores refuse members on both axes.
CELLS = [(store, axes) for store in STORES for axes in AXES if axes != "HV" or store.startswith("f")]

SCALAR = dict(backend="scalar", _simd_mode=MODE.Off, _node_lane_mode=NODE_LANE.Off, _execution_policy=POLICY.ShotParallel)
BATCH_ROUTES = {
    "as built": {},
    "shot by shot": dict(_simd_mode=MODE.Off, _execution_policy=POLICY.ShotParallel),
    "tiles": dict(_simd_mode=MODE.Force, _execution_policy=POLICY.ShotParallel),
    "cohort": dict(_simd_mode=MODE.Force, _execution_policy=POLICY.AsyncMemberCohort),
}
#: The 128-bit node lane of the float stores runs by name alone.
NODE_LANES = dict(backend="neon") if ldpc.simd_backend() == "neon" else {}
SHOT_ROUTES = {
    "node lanes": dict(_execution_policy=POLICY.ShotParallel, **NODE_LANES),
    "member kernels": dict(_execution_policy=POLICY.ShotParallel, _node_lane_mode=NODE_LANE.Off),
    "team on node lanes": dict(_execution_policy=POLICY.PathParallelLatency, **NODE_LANES),
    "team": dict(_execution_policy=POLICY.PathParallelLatency, _node_lane_mode=NODE_LANE.Off),
}
#: The routes with the stores and axes that have them. The int16 store has no scalar loop beside its tiles.
BATCH_CELLS = [(*cell, route) for cell in CELLS for route in BATCH_ROUTES if (cell[0], route) != ("i16", "shot by shot")]
ALL_CELLS = BATCH_CELLS + [(*cell, route) for cell in CELLS for route in SHOT_ROUTES]
#: Counts of fractional bits, the least and the most of an int16 store among them.
FRACTIONS = {"i16": (5, 6, 7, 8), "i8": (1, 3, 6, 2)}
#: The process's own instruction set and, where that is AVX-512, the 256-bit objects too.
BACKENDS = ("auto", *(("avx2",) if ldpc.simd_backend() == "avx512" else ()))


@functools.cache
def _problem(graph: str):
    """``(matrix, probabilities, observables, syndromes)``: zero, solved and failed shots in turn, tied and zero priors.

    ``ragged`` has rows of 0 to 20 bits, on both sides of the least row length of each edge kernel, and a number of checks
    that is no multiple of eight. ``layered`` has four layers of 126 disjoint rows of 3 to 5 bits, wide enough for node lanes
    and waves, with a last tile that is not full. ``long`` has six rows of 129 bits, more than any kernel holds in a fixed
    frame, and the last bit alone has no preference. ``wide`` has a row of more bits than a word counts, the least sure
    of them the last, ``tied`` equal rows and one prior, and ``empty`` no check.
    """
    rng = np.random.default_rng(29)
    if graph == "ragged":
        matrix = ragged_matrix([0, 1, 2, 3, 4, 5, 6, 8, 11, 17, 20] * 3, 64, rng)
    elif graph == "long":
        matrix = ragged_matrix([129] * 6, 300, rng)
    elif graph == "wide":
        matrix = ragged_matrix([65_600, *[6] * 7], 66_000, rng)
    elif graph == "tied":
        matrix = fixed_degree_matrix(24, 48, 6, 29)
    elif graph == "empty":
        matrix = np.zeros((0, 5), dtype=np.uint8)
    else:
        matrix, rows = np.zeros((504, 504), dtype=np.uint8), np.repeat(np.arange(126), [3, 5, 4] * 42)
        for layer in range(4):
            matrix[layer * 126 + rows, rng.permutation(504)] = 1
    checks, bits = matrix.shape
    choices = dict(layered=[0.05, 0.05, 0.1, 0.5], tied=[0.05], long=[0.02, 0.05, 0.1], wide=[0.05])
    probabilities = rng.choice(choices.get(graph, [0.5, 0.32, 0.18, 0.18, 0.05, 0.77]), size=bits)
    probabilities[-1] = 0.5 if graph == "long" else probabilities[-1]
    if graph == "wide":
        probabilities[np.flatnonzero(matrix[0])[-1]] = 0.3
    rate = dict(ragged=0.05, layered=0.03, long=0.01, wide=1e-4, tied=0.05, empty=0.05)[graph]
    errors = rng.random((61 if graph == "wide" else 620, bits)) < rate
    syndromes = (errors @ matrix.T % 2).astype(np.uint8)
    syndromes[::3] = rng.integers(0, 2, size=syndromes[::3].shape)
    syndromes[1::5] = 0
    syndromes[30:40] = 0
    return matrix, probabilities, (rng.random((3, bits)) < 0.3).astype(np.uint8), np.ascontiguousarray(syndromes)


def _skip_without_tiles(store):
    if store == "i16" and ldpc.simd_backend() == "scalar":
        pytest.skip("Force builds an int16 store under a scalar cap too, and runs it without tiles")


def _build(kind, graph, store, axes, members, limit, **options):
    """An ensemble of the cell, or a skip where this build, CPU or process has no object for the route."""
    matrix, probabilities, observables, _ = _problem(graph)
    schedule = AXES[axes] * (members // 2) if axes == "HV" and members > 1 else AXES[axes][:1]
    if store == "i16":
        options.setdefault("_simd_mode", MODE.Force)  # its one spelling, whichever route then runs
    settings = dict(channel_probs=probabilities, logical_observables=observables, precision=store, axes=schedule,
                    ensemble_size=members, correction_limit=limit, max_iterations=7, seed=17, layered=graph == "layered",
                    collect_statistics=True)
    try:
        return CLASSES[kind](matrix, **{name: value for name, value in {**settings, **options}.items() if value is not None})
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


def _batch(decoder, rows, threads):
    """All that a batch publishes, flips and corrections with their details and the packed flips, and its count of
    repairs."""
    garbage = pack_rows(rows)
    if rows.shape[1] % 8:
        garbage[:, -1] |= (0xFF << (rows.shape[1] % 8)) & 0xFF
    flips = batch_info(decoder, rows, threads)
    solves = [getattr(decoder, name) for name in ("lsd_invocations", "osd_invocations") if hasattr(decoder, name)]
    return [np.asarray(part) for part in (*flips, *batch_info(decoder, rows, threads, correction=True),
                                          unpack_rows(packed_logical(decoder, garbage, threads), flips[0].shape[1]))], solves


def _shot(decoder, row):
    """All that a single shot publishes, its soft rows as bytes."""
    correction = decoder.decode_correction(row)
    fields = ("iter", "converged", "bp_converged", "last_selected_member", "last_selected_axis", "last_candidate_count",
              "last_converged_member_mask", "last_used_lsd", "last_used_osd", "lsd_invocations", "osd_invocations")
    soft = [np.asarray(getattr(decoder, name)).tobytes() for name in ("last_posterior_llrs", "last_aggregate_llrs",
                                                                      "log_prob_ratios")
            if hasattr(decoder, name)]
    state = [getattr(decoder, name) for name in fields if hasattr(decoder, name)]
    return np.asarray(correction).tobytes(), np.asarray(decoder.decode(row)).tobytes(), state, soft


#: Members and correction limit: one member, the first proof, a cutoff inside the set, all members, and more than a word of
#: them.
COHORTS = ((1, 1), (2, 1), (4, 2), (4, 4), (16, 3), (70, 2))
#: The start, the size and the threads of the batches that one decoder takes in this order: below, at and above one tile of
#: each width, no shot, and zero shots alone. Each is of other shots than the one before, so what a call leaves behind shows
#: in the next.
BATCHES = ((0, 61, 3), (7, 1, 1), (31, 2, 3), (0, 0, 1), (12, 3, 1), (40, 7, 3), (3, 8, 1), (20, 9, 3), (30, 10, 1),
           (5, 16, 1),
           (42, 17, 3), (10, 33, 1), (0, 61, 1))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("store, axes, route", BATCH_CELLS)
def test_a_batch_publishes_the_scalar_bytes(store, axes, route, backend):
    for kind, graph, members, limit in (
            *(("bare", "ragged", *cohort) for cohort in COHORTS), ("lsd", "ragged", 1, 1), ("lsd", "ragged", 2, 1),
            ("lsd", "ragged", 4, 2), ("osd", "ragged", 1, 1), ("osd", "ragged", 4, 2), ("bare", "long", 2, 1),
            ("bare", "tied", 4, 2), *([("bare", "wide", 2, 1)] if (store, axes, route) == ("i16", "V", "tiles") else [])):
        if members == 1 and (axes == "HV" or route == "cohort"):
            continue  # one member has one axis, and the cohort needs several
        cell = (kind, graph, store, axes, members, limit)
        decoder = _build(*cell, backend=backend, **BATCH_ROUTES[route])
        for start, shots, threads in BATCHES if graph == "ragged" and members < 20 else BATCHES[-4:-1]:
            _hold_batch(decoder, cell, slice(start, start + shots), threads)


def _hold_batch(decoder, cell, shots, threads, **options):
    """The batch publishes the scalar rows of its shots, and counts as many solves for each repaired shot as the scalar
    route."""
    published, solves = _batch(decoder, _problem(cell[1])[3][shots], threads)
    expected, all_solves = _reference(cell, **options)
    for field, (left, right) in enumerate(zip(published, expected, strict=True)):
        np.testing.assert_array_equal(left, right[shots], err_msg=f"{cell}, {shots=}, {threads=}, {field=}")
    if solves:
        assert solves[0] * expected[4].sum() == all_solves[0] * expected[4][shots].sum(), (cell, shots, threads)


@functools.cache
def _reference(cell, size=61, **options):
    return _batch(_build(*cell, **SCALAR, **options), _problem(cell[1])[3][:size], 1)


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("store, axes", CELLS)
def test_a_scalar_batch_publishes_the_scalar_shots(store, axes, kind):
    """This joins the oracle of the batches to that of the single shots."""
    for graph, limit in (("ragged", 1), ("ragged", 4), ("tied", 2)):
        cell = (kind, graph, store, axes, 4, limit)
        decoder, rows = _build(*cell, **SCALAR), _problem(graph)[3][:61]
        flips, rounds, converged, member, *_repaired = batch_info(decoder, rows, 1)
        corrections = decoder.batch_decode_correction(rows, num_threads=1)
        for shot, row in enumerate(rows):
            assert decoder.decode(row).tolist() == flips[shot].tolist()
            assert decoder.decode_correction(row).tolist() == corrections[shot].tolist()
            proved = decoder.bp_converged if kind != "bare" else decoder.converged
            assert (decoder.iter, proved) == (rounds[shot], converged[shot])
            assert kind != "bare" or decoder.last_selected_member == member[shot]


@pytest.mark.parametrize("route", ("tiles", "cohort"))
@pytest.mark.parametrize("store, axes", [cell for cell in CELLS if cell[0] != "i8"])  # its chunk holds far more shots
def test_a_batch_of_several_chunks_publishes_the_scalar_bytes(store, axes, route):
    """620 shots past the chunk of one worker (512 at int16, 256 at float32) under the budget of 64 MiB."""
    _skip_without_tiles(store)
    cell = ("osd", "ragged", store, axes, 4, 2)
    decoder = _build(*cell, _chunk_byte_budget=native.SerialEnsembleChunkByteBudget.Default, **BATCH_ROUTES[route])
    for threads in (1, 3):
        _hold_batch(decoder, cell, slice(0, 620), threads, size=620)
        assert threads > 1 or decoder.counters["executed_chunks"] > 1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("route", SHOT_ROUTES)
@pytest.mark.parametrize("store, axes", CELLS)
def test_a_single_shot_publishes_the_scalar_state(store, axes, route, backend):
    """The correction, the flips, the selection and the soft rows, by ``decode`` and by a batch of one, and of an integer
    store at several counts of fractional bits."""
    for graph in ("ragged", "layered", "long", *(("empty",) if axes == "V" else ())):  # one order at most of no checks
        syndromes = _problem(graph)[3][:12]
        for index, (kind, members, limit) in enumerate((("bare", 2, 1), ("bare", 4, 2), ("bare", 4, 4), ("lsd", 4, 1),
                                                        ("osd", 4, 2))):
            if (axes == "HV" and graph == "layered") or (graph == "long" and index):
                continue  # a layered family has one axis; two paths are enough for the length of a row
            cell = (kind, graph, store, axes, members, limit)
            options = dict(fractional_bits=FRACTIONS[store][index % 4]) if store in FRACTIONS else {}
            decoder = _build(*cell, **{"backend": backend, **SHOT_ROUTES[route], **options})
            for shot, expected in enumerate(_scalar_shots(cell, **options)):
                assert _shot(decoder, syndromes[shot]) == expected, (cell, shot)
                for threads in (1, 3):
                    _hold_batch(decoder, cell, slice(shot, shot + 1), threads, **options)


@functools.cache
def _scalar_shots(cell, **options):
    decoder = _build(*cell, **SCALAR, **options)
    return [_shot(decoder, row) for row in _problem(cell[1])[3][:12]]


@pytest.mark.parametrize("limit", (1, 5, 16))
@pytest.mark.parametrize("store, axes", [("f64", "HV"), ("f32", "V"), ("i16", "H")])
def test_a_team_of_any_size_publishes_the_scalar_state(store, axes, limit):
    """Sixteen members in teams that divide them, leave a rest, or outnumber them."""
    cell = ("osd", "ragged", store, axes, 16, limit)
    decoder = _build(*cell, **SHOT_ROUTES["team"])
    for threads in (1, 2, 3, 5, 8, 16, 19):
        for shot in range(8):
            _hold_batch(decoder, cell, slice(shot, shot + 1), threads)


@pytest.mark.parametrize("store, axes, route", [cell for cell in ALL_CELLS if cell[1] != "HV"])
def test_an_option_that_changes_the_cost_of_a_call_changes_no_byte(store, axes, route):
    """No statistics, which is a user's default, and larger chunks."""
    cell = ("osd", "layered" if route in SHOT_ROUTES else "ragged", store, axes, 4, 2)  # layers wide enough for node lanes
    decoder = _build(*cell, **{**SHOT_ROUTES, **BATCH_ROUTES}[route], collect_statistics=False,
                     _chunk_byte_budget=native.SerialEnsembleChunkByteBudget.Throughput)
    for shot in range(6):
        assert _shot(decoder, _problem(cell[1])[3][shot]) == _scalar_shots(cell)[shot]
    _hold_batch(decoder, cell, slice(0, 61), 3)


#: What a failed shot hands to its repair, by the rules of ``test_failure_aggregate.py``. A route may stage the rows late or
#: run a shot again for them.
HANDOFFS = {"first two": dict(failure_aggregate="first_two"), "combined": dict(failure_aggregate="combined"),
            "last posteriors": dict(llr_history="final"), "each member": dict(repair_each_member=True)}


@pytest.mark.parametrize("handoff, store, axes, route", [
    (handoff, *cell) for handoff in HANDOFFS for cell in ALL_CELLS
    if handoff != "each member" or (cell[0].startswith("f") and cell[2] not in ("tiles", "cohort"))])  # refused there
def test_each_handoff_to_a_repair_publishes_the_scalar_bytes(store, axes, route, handoff):
    options = HANDOFFS[handoff]
    cell = ("lsd", "ragged", store, axes, 4, 2)
    decoder = _build(*cell, **{**SHOT_ROUTES, **BATCH_ROUTES}[route], **options)
    for shot, expected in enumerate(_scalar_shots(cell, **options)[:6]):
        assert _shot(decoder, _problem("ragged")[3][shot]) == expected
    for threads in (1, 3):
        _hold_batch(decoder, cell, slice(0, 61), threads, **options)


@pytest.mark.parametrize("route", ("as built", "shot by shot", *SHOT_ROUTES))
@pytest.mark.parametrize("axes", AXES)
@pytest.mark.parametrize("store", ("f32", "f64"))
def test_a_check_at_every_layer_publishes_the_scalar_bytes(store, axes, route):
    """``Force`` and the integer stores refuse it."""
    check = dict(convergence_check=native.SerialEnsembleConvergenceCheck.EveryLayer)
    for graph in ("ragged", "layered"):
        if axes == "HV" and graph == "layered":
            continue  # a layered family has one axis
        cell = ("osd", graph, store, axes, 4, 2)
        decoder = _build(*cell, **{**SHOT_ROUTES, **BATCH_ROUTES}[route], **check)
        for shot, expected in enumerate(_scalar_shots(cell, **check)):
            assert _shot(decoder, _problem(graph)[3][shot]) == expected
        for threads in (1, 3):
            _hold_batch(decoder, cell, slice(0, 61), threads, **check)


TRANSFORMS = [dict(min_sum_clamp=clamp, min_sum_offset=offset, min_sum_normalization=factor)
              for clamp in (0.0, 30.0, 7.5) for offset in (0.0, 0.5) for factor in (1.0, 0.75, 0.5)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("store, axes", CELLS)
def test_every_min_sum_transform_publishes_the_scalar_bytes(store, axes, backend):
    """Clamp, offset and factor at every kernel, on ordinary priors and on priors at the ends of the integer formats with
    zeros of both signs. No two offsets and factors publish the same soft rows."""
    bits, syndromes = _problem("ragged")[0].shape[1], _problem("ragged")[3]
    ends = np.where(np.arange(bits) % 2, 900.0, -900.0)
    ends[[5, 11, 17]], ends[[6, 12]] = 0.0, -0.0
    transforms = [transform for transform in TRANSFORMS if store != "i8" or not transform["min_sum_clamp"]]  # it takes none
    published = set()
    for index, transform in enumerate(transforms):
        members, limit = ((1, 1), (2, 1), (4, 4))[index // 3 % 3] if axes != "HV" else ((2, 1), (4, 4))[index // 3 % 2]
        fraction = dict(fractional_bits=FRACTIONS[store][index % 4]) if store in FRACTIONS else {}
        for priors in ({}, dict(channel_probs=None, channel_llrs=ends)):
            for budget in (1, 3, 20):
                options = dict(max_iterations=budget, **priors, **transform, **fraction)
                cell = ("bare", "ragged", store, axes, members, limit)
                scalar, tiles, shots = (_build(*cell, **route, **options) for route in (
                    SCALAR, dict(BATCH_ROUTES["tiles"], backend=backend),
                    dict(SHOT_ROUTES["member kernels"], backend=backend)))
                for left, right in zip(batch_info(tiles, syndromes[:67], 1), batch_info(scalar, syndromes[:67], 1),
                                       strict=True):
                    np.testing.assert_array_equal(left, right, err_msg=f"{cell}, {options}")
                for row in syndromes[:4]:
                    assert _shot(shots, row) == _shot(scalar, row), (cell, transform, budget)
                if transform["min_sum_clamp"] == 0.0 and not priors and budget == 1:
                    published.add(np.asarray(scalar.last_posterior_llrs).tobytes())
    assert len(published) == 6


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("store, axes", CELLS)
def test_a_full_tile_runs_the_vector_object(store, axes, backend):
    """The witness of the comparisons above: ``Force`` runs the store's object at one of its widths on every nonzero shot,
    and a lane that is done takes the next shot. The counters name the instruction set of that width, never one above the
    ``backend`` given. A repair class runs the route of the bare one."""
    _skip_without_tiles(store)
    ran = native.SerialEnsembleBackend
    syndromes = _problem("ragged")[3]
    witness = {}
    for kind, members in (("bare", 4), ("lsd", 4), ("osd", 4), ("bare", 8), *([("lsd", 1)] if axes != "HV" else [])):
        decoder = _build(kind, "ragged", store, axes, members, min(2, members), backend=backend, **BATCH_ROUTES["tiles"])
        decoder.batch_decode(syndromes, num_threads=1)
        counters = witness[kind, members] = decoder.counters
        assert counters["selected_backend"] is ran.Avx2 if backend == "avx2" else counters["selected_backend"] is not ran.Scalar
        width = counters["selected_vector_width"]
        widths = (decoder._int8_cross_shot_width,) if store == "i8" else cross_shot_widths(store)
        assert width in widths and (len(widths) == 1 or (counters["selected_backend"] is ran.Avx512) == (width == widths[1]))
        assert counters["adopted_shots"] == np.count_nonzero(syndromes.any(axis=1))
        assert 0 < counters["refill_events"] < counters["adopted_shots"] * members
    same = ("selected_backend", "selected_vector_width", "adopted_shots", "refill_events", "all_members_failed_shots")
    for kind in ("lsd", "osd"):
        assert [witness[kind, 4][name] for name in same] == [witness["bare", 4][name] for name in same]


@pytest.mark.skipif(ldpc.simd_backend() == "scalar", reason="LDPC_SIMD_BACKEND caps this process to the scalar kernels")
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_single_shot_runs_the_rows_of_a_layer_side_by_side(backend):
    """The witness of the single shots above, and on the vertical axis the columns of an int16 store. An int8 decoder times its
    node lanes against its members' own kernel as it is built, and takes the faster."""
    for store, axes in (*((store, "H") for store in STORES), ("i16", "V")):
        decoder = _build("bare", "layered", store, axes, 4, 2, **{"backend": backend, **SHOT_ROUTES["node lanes"]})
        decoder.decode(_problem("layered")[3][3])
        counters = decoder.counters
        isa = ldpc.simd_backend() if backend == "auto" else backend
        if axes == "H" and (store, isa) != ("f64", "avx2"):  # there is no 256-bit node lane of doubles
            assert counters["selected_backend"] in node_lane_backends() or (
                store == "i8" and "calibration" in counters["node_lane_decline_reason"]), store
        assert counters["selected_vector_width"] > 1, (store, axes)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "SerialVerticalBitwise"))
@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"))
def test_a_decoder_of_one_path_publishes_the_scalar_bytes(name, store, schedule, backend):
    """The kernels of an edge row serve these decoders too."""
    cls = builder_named(name)
    for graph in ("ragged", "layered"):
        matrix, probabilities, _, syndromes = _problem(graph)
        for transform in (TRANSFORMS[0], TRANSFORMS[1], TRANSFORMS[3], *(TRANSFORMS[-1:] if store.startswith("f") else ())):
            shared = dict(channel_probs=probabilities, precision=store, schedule=getattr(ldpc.BpSchedule, schedule),
                          max_iterations=7, **{name: value for name, value in transform.items() if value})
            if store.startswith("f"):
                shared["layered"] = graph == "layered"
            lanes = NODE_LANES if graph == "layered" else {}
            decoder, scalar = cls(matrix, **{"backend": backend, **lanes}, **shared), cls(matrix, backend="scalar", **shared)
            expected = [_shot(scalar, row) for row in syndromes[:12]]
            assert [_shot(decoder, row) for row in syndromes[:12]] == expected
            for shots in (0, 1, 7, 17, 61):
                for left, right in zip(batch_info(decoder, syndromes[:shots], 3), batch_info(scalar, syndromes[:shots], 1),
                                       strict=True):
                    np.testing.assert_array_equal(left, right)
