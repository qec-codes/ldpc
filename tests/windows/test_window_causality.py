"""A window's commitment never reads a later round or an earlier call.

For each window ``w`` that ends at round ``e_w`` the shots are changed in rounds from ``e_w`` on: every bit, one bit,
or about one in eight. The commitments of windows ``0..w`` (columns, corrections where published, logical delta, proof
flag) must stay the same, with the changed shots beside the others in one session, in a later one, or in reverse
order. The first shots decoded again give their first answers. Each case also shows that some change moves a later
commitment and that some commitment before a cut is not empty.

``batch_decode`` equals the XOR of the live deltas, and its physical columns do not move either. In a logical total
two wrong deltas could cancel; ``tests/cpp/window_decoder_probe.cpp`` therefore records what each window's decoder is
given on the CPU. On CUDA a logical finite call has no such record.

All cases use the complete-round cutoff, because ``member_cutoff='arrival'`` may differ between two calls. A packet
that comes later than its last round is reported too. Two decoders with a fault, one that reads a future bit and one
that commits late, show that the checker finds them.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from ldpc.recommended import _sector_options
from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan

from _circuits import parent_matrices, circuit as packaged_circuit, long_superdense
from _helpers import (
    _CUDA_UNAVAILABLE, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, frozen_stim_inputs_hold,
    live_packets, rows_and_flags, skip_without_cuda)

stim = pytest.importorskip("stim")

_ITERATIONS = 20
_GEOMETRIES = [(3, 1), (5, 2)]
_COHORTS = {"one": (1, None), "seventy": (70, None), "chunked": (70, 32)}  # 70 rows cross a 64-lane tile
_MASKS = ("full", "one", "sparse")
#: Sector passing of eight paths, of four, and of eight that prove the whole syndrome.
_SECTOR_RECIPES = {"vibe": {}, "four_paths": {"size": 4}, "vibe_syndrome": {}}
_INNER_RECIPES = ("bp_lsd", "bp_osd", "ensemble_lsd")
_CIRCUITS = {}


def _rows(circuit, labels):
    """34 dense rows (the XOR of three natural shots), 34 natural rows, an all-zero row and a boundary row."""
    natural = circuit.compile_detector_sampler(seed=20261112).sample(34).astype(np.uint8)
    dense = natural ^ np.roll(natural, 1, axis=0) ^ np.roll(natural, 2, axis=0)
    boundary = np.isin(labels, (0, labels.max())).astype(np.uint8)
    return np.vstack([dense, natural, np.zeros_like(boundary), boundary])


def _circuit(name):
    """(SectorModel, round labels, base cohort of 70 rows) of a circuit, built once a process."""
    if name not in _CIRCUITS:
        from ldpc.sector import SectorModel
        if name == "sd5":
            circuit, labels = long_superdense(12)
        else:
            circuit = packaged_circuit("bb72_uniform_d6_p1e-3_x")
            labels = (np.arange(circuit.num_detectors) // 36).astype(np.int32)
        _CIRCUITS[name] = (SectorModel.from_circuit(circuit), labels, _rows(circuit, labels))
    return _CIRCUITS[name]


def _cuda_or_skip(make):
    """Build a CUDA owner, or skip where this build or host has no CUDA device."""
    skip_without_cuda()
    try:
        return make()
    except (RuntimeError, ValueError) as error:
        if any(text in str(error).lower() for text in _CUDA_UNAVAILABLE):
            pytest.skip(str(error))
        raise


def _build(make, backend):
    return _cuda_or_skip(make) if backend == "cuda" else make()


def _matrix_window(model, labels, window, commit, inner, chunk_shots=None):
    """A window over the model's parent matrix, one ``inner(pcm, probabilities)`` a window."""
    h, logical = parent_matrices(model)
    probabilities = np.array([parent.probability for parent in model.parents])
    return SlidingWindowDecoder(_SlidingWindowPlan(h, labels, window=window, commit=commit), inner,
                                channel_probs=probabilities, logical_observables=logical, chunk_shots=chunk_shots)


def _decoder(recipe, circuit, window, commit, backend, chunk_shots=None, keywords=None):
    """(window decoder, whether it publishes physical rows) of one recipe, with `keywords` on its inner owners."""
    model, labels, _ = _circuit(circuit)
    cuda = {"backend": "cuda"} if backend == "cuda" else {}
    keywords = dict(keywords or {})
    if recipe in _SECTOR_RECIPES:
        syndrome = recipe == "vibe_syndrome"
        options = _sector_options(model, True, backend == "cuda", **_SECTOR_RECIPES[recipe])[0]
        if backend != "cuda" and circuit == "bb72":
            options["stop_at_first_valid_path"] = True  # the recipe of one sector
        if syndrome:
            options["proof"] = "syndrome"
        options.update(keywords)
        return _build(lambda: SlidingWindowDecoder._from_sector(
            model, labels, window=window, commit=commit, chunk_shots=chunk_shots, **options, **cuda),
            backend), syndrome
    family = {"bp_lsd": ldpc.BpLsdDecoder, "bp_osd": ldpc.BpOsdDecoder,
              "ensemble_lsd": EnsembleBpLsdDecoder}[recipe]
    extra = dict(ensemble_size=2, member_cutoff="complete_round", correction_limit=2) \
        if recipe == "ensemble_lsd" else {}
    inner = lambda pcm, p: family(pcm, channel_probs=p, max_iterations=_ITERATIONS, **extra, **keywords, **cuda)
    return _build(lambda: _matrix_window(model, labels, window, commit, inner, chunk_shots), backend), True


def _session(decoder, labels, cohort, publish, call, faults=None):
    with decoder.start_stream(len(cohort), publish_corrections=publish, **call) as session:
        out, found = live_packets(session, cohort, decoder.plan, labels)
        final, flags = session.finish()
    assert faults is not None or not found, found
    if faults is not None:
        faults += [fault for fault in found if fault not in faults]
    return out, final, flags


def _commitments(decoder, labels, cohort, publish, call, faults=None, together=1):
    """Every commitment of the live sessions over ``cohort`` (one a staging chunk), and the final rows and flags. A
    packet that breaks the plan goes into ``faults``, or fails here where none is given. ``together`` rows at a time
    share a session."""
    step = decoder.resolved_chunk_shots // together * together
    assert step, f"a session of {decoder.resolved_chunk_shots} shots holds no {together} rows"
    parts = [_session(decoder, labels, cohort[i:i + step], publish, call, faults) for i in range(0, len(cohort), step)]
    merged = [dict(parts[0][0][w], **{key: np.concatenate([p[0][w][key] for p in parts])
                                      for key in ("corrections", "logical_delta", "satisfied")})
              for w in range(len(parts[0][0]))]
    return merged, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def _differences(x, y, rows_x, rows_y, upto, where):
    """The (comparison, window, field) of every commitment 0..upto that differs on the paired rows."""
    bad = []
    for w in range(upto + 1):
        if not np.array_equal(x[w]["columns"], y[w]["columns"]):
            bad.append((where, w, "columns"))
        for key in ("corrections", "logical_delta", "satisfied"):
            vx, vy = np.asarray(x[w][key]), np.asarray(y[w][key])
            if vx.size == 0 and vy.size == 0:
                continue  # corrections withheld by the session
            if not np.array_equal(vx[rows_x], vy[rows_y]):
                bad.append((where, w, key))
    return bad


def perturb(base, labels, end, mask, seed):
    """``base`` changed only in the rounds at or after ``end``, under one of the masks; ``random`` puts random bits there."""
    labels = np.asarray(labels)
    future = np.flatnonzero(labels >= end)
    out = base.copy()
    if mask == "full":
        out[:, future] ^= 1
    elif mask == "one":
        out[:, future[np.argmin(labels[future])]] ^= 1
    elif mask == "random":
        out[:, future] = np.random.default_rng(seed).integers(0, 2, (len(base), len(future)), dtype=np.uint8)
    else:
        out[:, future] ^= (np.random.default_rng(seed).random((len(base), len(future))) < .125).astype(np.uint8)
    return out


def causality_report(decoder, labels, base, publish, call, masks=_MASKS, every_cut=False):
    """Run the comparisons at each mask and cut (three cuts, or every one); return the cuts with their violations and the
    vacuity counts."""
    windows = decoder.plan.windows
    count = len(windows)
    n = len(base)
    rows, faults = np.arange(n), []
    single = _commitments(decoder, labels, base[:1], publish, call, faults)
    reference, final, flags = _commitments(decoder, labels, base, publish, call, faults)
    finite, finite_flags = rows_and_flags(decoder.batch_decode(base, **call, details=True))
    live = np.bitwise_xor.reduce([np.asarray(c["logical_delta"]) for c in reference])
    physical = decoder.batch_decode_correction(base, **call) if publish else None
    report = []
    if not (np.array_equal(finite, live) and np.array_equal(finite, final) and np.array_equal(finite_flags, flags)):
        report.append({"cut": None, "violations": [("finite call", count - 1, "base")]})
    for mask in masks:
        for cut in range(count - 1) if every_cut else sorted({0, count // 2, count - 2}):
            if not 0 <= cut < count - 1:
                continue
            perturbed = perturb(base, labels, windows[cut]["end"], mask, 1009 * cut + 17)
            # Each base row and its perturbed row are neighbours and share a session.
            pairs = np.stack([base, perturbed], axis=1).reshape(2 * n, -1)
            both, _, _ = _commitments(decoder, labels, pairs, publish, call, faults, together=2)
            alone, alone_final, alone_flags = _commitments(decoder, labels, perturbed, publish, call, faults)
            reverse, _, _ = _commitments(decoder, labels, perturbed[::-1].copy(), publish, call, faults)
            bad = (_differences(reference, both, rows, 2 * rows + 1, cut, "one cohort")
                   + _differences(reference, both, rows, 2 * rows, count - 1, "one cohort, base rows")
                   + _differences(reference, alone, rows, rows, cut, "later session")
                   + _differences(reference, reverse, rows, rows[::-1], cut, "order"))
            finite_p, finite_flags = rows_and_flags(decoder.batch_decode(perturbed, **call, details=True))
            deltas = np.bitwise_xor.reduce([np.asarray(c["logical_delta"]) for c in alone])
            if not (np.array_equal(finite_p, deltas) and np.array_equal(finite_p, alone_final)
                    and np.array_equal(finite_flags, alone_flags)):
                bad.append(("finite call", count - 1, "perturbed"))
            if publish:
                committed = np.concatenate([np.asarray(c["columns"]) for c in reference[:cut + 1]])
                if not np.array_equal(physical[:, committed], decoder.batch_decode_correction(perturbed, **call)[:, committed]):
                    bad.append(("finite call", cut, "corrections"))
            moved = sum(not np.array_equal(np.asarray(reference[w][k]), np.asarray(alone[w][k]))
                        for w in range(cut + 1, count) for k in ("corrections", "logical_delta", "satisfied"))
            exercised = sum(int(np.asarray(reference[w][k]).any())
                            for w in range(cut + 1) for k in ("corrections", "logical_delta"))
            report.append({"mask": mask, "cut": cut, "violations": bad, "moved_after": moved,
                           "exercised_before": exercised})
    # One shot, the cohort, one shot again, after every perturbed session: no session leaves a residue.
    again, again_final, again_flags = _commitments(decoder, labels, base, publish, call, faults)
    single_again = _commitments(decoder, labels, base[:1], publish, call, faults)
    residue = (_differences(reference, again, rows, rows, count - 1, "no residue")
               + _differences(single[0], single_again[0], [0], [0], count - 1, "no residue, one shot")
               + _differences(single[0], reference, [0], [0], count - 1, "one shot in the cohort"))
    if not (np.array_equal(again_final, final) and np.array_equal(again_flags, flags)):
        residue.append(("no residue", count - 1, "finish"))
    report.append({"cut": None, "violations": residue + faults})
    return report


def assert_causal(name, report):
    """No violation, and a cell that exercises the decoder."""
    for cut in report:
        assert not cut["violations"], f"{name}, mask {cut.get('mask')}, cut {cut['cut']}: {cut['violations']}"
    cuts = [c for c in report if c["cut"] is not None]
    assert any(c["moved_after"] for c in cuts), f"{name}: no perturbation moves a later commitment"
    assert any(c["exercised_before"] for c in cuts), f"{name}: no shot commits anything before a cut"


def _early_row(decoder, labels, base, publish, call):
    """The first base row that commits a non-empty correction or logical delta before the last window, as a
    one-row cohort. Stim's seeded sample is not the same on every host or release, so where the frozen Stim inputs
    do not hold (``frozen_stim_inputs_hold``) the row is searched for."""
    reference, _, _ = _commitments(decoder, labels, base, publish, call)
    for row in range(len(base)):
        if any(np.asarray(c[key])[row].any() for c in reference[:-1] for key in ("corrections", "logical_delta")
               if np.asarray(c[key]).size):
            return base[row:row + 1]
    return base[:1]


def _check(recipe, circuit, window, commit, backend, cohort, threads, masks=_MASKS, keywords=None):
    shots, chunk = _COHORTS[cohort]
    decoder, publish = _decoder(recipe, circuit, window, commit, backend, chunk, keywords)
    if chunk is not None:
        assert decoder.resolved_chunk_shots == chunk and shots % chunk, "the call must end in a short chunk"
    _, labels, base = _circuit(circuit)
    call = {} if backend == "cuda" else {"num_threads": threads}
    # Where the frozen Stim inputs hold, the one-row cohort is row 0 of the base, which commits before a cut there.
    rows = (base[:shots] if shots != 1 or frozen_stim_inputs_hold()
            else _early_row(decoder, labels, base, publish, call))
    assert_causal(f"{recipe} on {circuit} window {window} commit {commit} {backend} {cohort} {keywords or ''}",
                  causality_report(decoder, labels, rows, publish, call, masks))


_GEOMETRY = pytest.mark.parametrize("window, commit", _GEOMETRIES, ids=lambda v: str(v))


# The physical-proof twin's 70-row cells cost the most on the CPU; they run with the slow cells.
@_GEOMETRY
@pytest.mark.parametrize("recipe, backend, cohort", [
    pytest.param(recipe, backend, cohort, id=f"{recipe}-{backend}-{cohort}",
                 marks=[pytest.mark.slow] if (recipe, backend, cohort) == ("vibe_syndrome", "cpu", "seventy") else [])
    for recipe in _SECTOR_RECIPES for backend in ("cpu", "cuda") for cohort in ("one", "seventy")])
def test_a_sector_window_commitment_never_reads_a_later_round(recipe, backend, cohort, window, commit):
    _check(recipe, "sd5", window, commit, backend, cohort, 1)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("recipe", ["vibe", "bp_lsd", "ensemble_lsd"])
def test_the_refinement_keeps_a_window_commitment_causal(recipe, backend):
    """Each window decoder with an LSD repair, on rows its refinement acts on: the 64 base rows and up to six natural shots
    on which it moves the logical flips, of the finite call and of the stream."""
    window, commit = _GEOMETRIES[0]
    options = {"refinement": 32 if recipe in _SECTOR_RECIPES else 16}
    model, labels, base = _circuit("sd5")
    on, publish = _decoder(recipe, "sd5", window, commit, backend, keywords=options)
    off, _ = _decoder(recipe, "sd5", window, commit, backend, keywords={"refinement": 0})
    assert {inner.refinement for inner in on._inners} == {options["refinement"]}
    assert {inner.refinement for inner in off._inners} == {0}
    circuit, _ = long_superdense(12)
    batch = {} if backend == "cuda" else {"num_threads": 4}
    for seed in range(1155, 1165):  # 3,000 shots a seed, up to ten: any platform's seeded sample finds a moved one
        natural = circuit.compile_detector_sampler(seed=seed).sample(3000).astype(np.uint8)
        moved = np.flatnonzero(np.any(on.batch_decode(natural, **batch) !=
                                      off.batch_decode(natural, **batch), axis=1))
        if moved.size:
            break
    assert moved.size, f"{recipe} with {options}: the keyword moved no shot of the window owner"
    rows = np.vstack([base[:64], natural[moved[:6]]])
    call = {} if backend == "cuda" else {"num_threads": 1}
    streamed = []
    for decoder in (on, off):
        commits, _, _ = _commitments(decoder, labels, rows[64:], publish, call)
        streamed.append(np.bitwise_xor.reduce([np.asarray(commit["logical_delta"]) for commit in commits]))
        np.testing.assert_array_equal(decoder.batch_decode(rows[64:], **call), streamed[-1])
    assert np.any(streamed[0] != streamed[1], axis=1).all()
    assert_causal(f"{recipe} on sd5 window {window} commit {commit} {backend} {options}",
                  causality_report(on, labels, rows, publish, call, ("sparse",)))


def _slow_cells():
    for recipe in (*_SECTOR_RECIPES, *_INNER_RECIPES):
        for circuit in ("sd5", "bb72"):
            for backend, threads in (("cpu", 1), ("cpu", 4), ("cuda", 0)):
                for cohort in _COHORTS:
                    if recipe in _SECTOR_RECIPES and circuit == "sd5" and threads <= 1 and cohort != "chunked":
                        continue  # the fast cells
                    yield pytest.param(recipe, circuit, backend, threads, cohort, marks=pytest.mark.slow,
                                       id=f"{recipe}-{circuit}-{backend}-{threads}-{cohort}")


@_GEOMETRY
@pytest.mark.parametrize("recipe, circuit, backend, threads, cohort", list(_slow_cells()))
def test_every_window_recipe_commitment_never_reads_a_later_round(recipe, circuit, backend, threads, cohort,
                                                                  window, commit):
    _check(recipe, circuit, window, commit, backend, cohort, threads)


# What `window=` builds on each public class, with the window sizes of docs/windows.md at distance 5.
_DOORS = {
    "vibe": lambda circuit, **window: ldpc.Vibe(circuit, **window),
    "vibe_four_paths": lambda circuit, **window: ldpc.Vibe(circuit, ensemble_size=4, **window),
    "vibe_full": lambda circuit, **window: ldpc.Vibe(circuit, method="full", **window),
    "lsd_sector_passing": lambda circuit, **window: ldpc.BpLsdDecoder(circuit, method="sector_passing", **window),
    "osd_sector_passing": lambda circuit, **window: ldpc.BpOsdDecoder(circuit, method="sector_passing", **window),
    "lsd": lambda circuit, **window: ldpc.BpLsdDecoder(circuit, **window),
    "osd": lambda circuit, **window: ldpc.BpOsdDecoder(circuit, **window),
}


@pytest.mark.parametrize("window, commit", [(8, 5), (5, 2)], ids=lambda v: str(v))
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("door", _DOORS)
def test_a_public_window_decoder_is_strictly_causal_and_answers_alike_everywhere(door, backend, window, commit):
    """Random bits in every round from any window's end on move nothing that is committed by then, and the batch, one shot
    at a time and the streams give the same rows and flags at one and at four threads."""
    circuit, labels = long_superdense(12)
    decoder = _build(lambda: _DOORS[door](circuit, window=window, commit=commit, backend="cuda" if backend == "cuda" else "auto"), backend)
    base = _circuit("sd5")[2][[0, 1, 2, 3, 34, 35, 36, 37, 68, 69]]
    inner, publish = decoder._decoder, decoder._decoder.proof_scope != "logical_sector"
    calls = [{}] if backend == "cuda" else [{"num_threads": 1}, {"num_threads": 4}]
    assert_causal(f"{door} window {window} commit {commit} {backend}",
                  causality_report(inner, labels, base, publish, calls[0], ("random",), every_cut=True))
    shots = np.vstack([base] + [perturb(base, labels, w["end"], "random", w["end"]) for w in inner.plan.windows[:-1]])
    _, final, flags = _commitments(inner, labels, shots, publish, calls[0])
    for call in calls:
        rows, satisfied = rows_and_flags(decoder.batch_decode(shots, **call, details=True))
        assert np.array_equal(rows, final) and np.array_equal(satisfied, flags), call
        one = [rows_and_flags(decoder.batch_decode(row[None], **call, details=True)) for row in shots]
        assert np.array_equal(np.vstack([x[0] for x in one]), final) and np.array_equal(np.concatenate([x[1] for x in one]), flags), call
        assert np.array_equal(np.vstack([decoder.decode(row, **call) for row in base]), final[:len(base)]), call


def _row_map_problem():
    """A phenomenological repetition code whose rows are shuffled, whose rounds 5 and 6 hold no row, with a
    detectorless logical column: the window plan's row maps, not a sorted layout, place every row."""
    data, checks, rounds = 4, 3, 12
    columns, logical = [], []
    for r in range(rounds):
        for q in range(data):
            columns.append([r * checks + c for c in (q - 1, q) if 0 <= c < checks])
            logical.append(q == 0)
        for c in range(checks):
            columns.append([r * checks + c] + ([(r + 1) * checks + c] if r + 1 < rounds else []))
            logical.append(False)
    columns.append([])
    logical.append(True)
    h = np.zeros((rounds * checks, len(columns)), np.uint8)
    for b, support in enumerate(columns):
        h[support, b] = 1
    labels = np.repeat(np.arange(rounds), checks)
    labels = np.where(labels < 5, labels, labels + 2).astype(np.int32)
    order = np.random.default_rng(5).permutation(len(h))
    h, labels = h[order], labels[order]
    errors = np.random.default_rng(6).random((40, h.shape[1])) < .06
    return h, labels, np.array([logical], np.uint8), (errors.astype(np.uint8) @ h.T % 2).astype(np.uint8)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_a_row_mapped_window_commitment_never_reads_a_later_round(backend):
    h, labels, logical, base = _row_map_problem()
    cuda = {"backend": "cuda"} if backend == "cuda" else {}
    decoder = _build(lambda: SlidingWindowDecoder(
        _SlidingWindowPlan(h, labels, window=4, commit=1),
        lambda pcm, p: ldpc.BpOsdDecoder(pcm, channel_probs=p, max_iterations=_ITERATIONS, **cuda),
        channel_probs=np.full(h.shape[1], .05), logical_observables=logical), backend)
    assert len(decoder.plan.windows) > 8
    call = {} if backend == "cuda" else {"num_threads": 1}
    assert_causal(f"row-mapped BP+OSD-0 {backend}", causality_report(decoder, labels, base, True, call, ("one",)))


def test_a_cuda_zero_row_answer_is_the_same_cold_and_warm():
    # A one-shot all-zero finite call is answered from a row the owner keeps: cold, after other calls, and live.
    model, labels, base = _circuit("sd5")
    options = _sector_options(model, True, True)[0]
    decoder = _cuda_or_skip(lambda: SlidingWindowDecoder._from_sector(model, labels, window=3, commit=1,
                                                                     backend="cuda", **options))
    zero = np.zeros((1, base.shape[1]), np.uint8)
    cold = rows_and_flags(decoder.batch_decode(zero, details=True))
    _commitments(decoder, labels, base, False, {})
    _commitments(decoder, labels, perturb(base, labels, decoder.plan.windows[0]["end"], "full", 1), False, {})
    warm = rows_and_flags(decoder.batch_decode(zero, details=True))
    _, live, live_flags = _commitments(decoder, labels, zero, False, {})
    for got in (warm, (live, live_flags)):
        np.testing.assert_array_equal(got[0], cold[0])
        np.testing.assert_array_equal(got[1], cold[1])


def _other_owner(name):
    """The window owners the recipe matrix does not reach, on the CPU: the sector stores on sd5, the matrix inners
    on the row-mapped repetition code."""
    if name in ("sector_i8", "sector_mixed"):
        model, labels, _ = _circuit("sd5")
        options = dict(ensemble_size=2, precision="i8") if name == "sector_i8" else \
            dict(ensemble_size=2, precision=["f32", "i16"])
        return SlidingWindowDecoder._from_sector(model, labels, window=3, commit=1, **options)
    if name == "ensemble":
        inner = lambda pcm, p: EnsembleBpDecoder(pcm, channel_probs=p, max_iterations=_ITERATIONS,
                                                 ensemble_size=2, member_cutoff="complete_round")
    else:
        inner = lambda pcm, p: EnsembleBpOsdDecoder(pcm, channel_probs=p, max_iterations=_ITERATIONS,
                                                    ensemble_size=2, member_cutoff="complete_round",
                                                    correction_limit=2)
    h, labels, logical, _ = _row_map_problem()
    return SlidingWindowDecoder(_SlidingWindowPlan(h, labels, window=4, commit=1), inner,
                                channel_probs=np.full(h.shape[1], .05), logical_observables=logical)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["sector_i8", "sector_mixed", "ensemble", "ensemble_osd"])
def test_another_window_owner_answers_a_shot_whatever_came_before(name):
    base = _circuit("sd5")[2] if name.startswith("sector") else _row_map_problem()[3]
    owner = lambda: _other_owner(name)
    decoder = owner()
    shot = base[[np.flatnonzero(base.any(axis=1))[0]]]
    zero = np.zeros_like(shot)
    first = rows_and_flags(decoder.batch_decode_correction(shot, num_threads=1, details=True))
    after = rows_and_flags(decoder.batch_decode_correction(zero, num_threads=1, details=True))
    again = rows_and_flags(decoder.batch_decode_correction(shot, num_threads=1, details=True))
    fresh = rows_and_flags(owner().batch_decode_correction(zero, num_threads=1, details=True))
    assert first[0].any()
    for got, want in ((again, first), (after, fresh)):
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])


class _AcausalSession:
    """A session that publishes nothing before its last round, its first packet's logical delta one chosen bit of each
    shot."""

    def __init__(self, owner, shots):
        self._owner, self._rows, self._round, self._pending = owner, [], 0, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    @property
    def next_round(self):
        return self._round if self._round < self._owner.rounds else None

    @property
    def next_rows(self):
        return np.flatnonzero(self._owner.labels == self._round).astype(np.int32)

    def push_round(self, round, values):
        self._rows.append(np.asarray(values, np.uint8))
        self._round += 1

    def decode_ready(self):
        if self._pending is None and self.next_round is None:
            leak = np.concatenate(self._rows, axis=1)[:, [self._owner.leak]]
            shots, count = len(leak), len(self._owner.plan.windows)
            self._pending = [{"window": w, "columns": np.zeros(0, np.int32),
                              "corrections": np.zeros((shots, 0), np.uint8),
                              "logical_delta": leak if w == 0 else np.zeros_like(leak),
                              "satisfied": np.ones(shots, bool), "final": w == count - 1} for w in range(count)]
            self._final = leak
        return bool(self._pending)

    def pop_committed(self):
        return self._pending.pop(0)

    def finish(self):
        return self._final.copy(), np.ones(len(self._final), bool)


class _AcausalWindow:
    """The session interface over three detectors a round, six rounds, window 2, commit 1; window 0 publishes row
    ``leak``: row 6 is the first of round 2, its end, and row 0 one it may read."""

    labels = np.repeat(np.arange(6), 3).astype(np.int32)
    rounds = 6
    resolved_chunk_shots = 1024

    class plan:  # noqa: N801 - the decoder's attribute name
        windows = tuple({"end": end, "columns": [], "commit_local_columns": []} for end in (2, 3, 4, 5, 6))

    def __init__(self, leak):
        self.leak = leak

    def start_stream(self, shots, publish_corrections=True, **call):
        return _AcausalSession(self, shots)

    def batch_decode(self, syndromes, details=False, **call):
        leak = np.asarray(syndromes, np.uint8)[:, [self.leak]]
        return (leak, ldpc._core.BatchDetails(converged=np.ones(len(leak), bool))) if details else leak


def test_the_checker_reports_a_window_that_reads_one_future_bit():
    base = np.random.default_rng(3).integers(0, 2, (16, 18)).astype(np.uint8)
    report = causality_report(_AcausalWindow(6), _AcausalWindow.labels, base, False, {})
    assert ("deadline", 0, "round") in report[-1]["violations"]
    for mask in _MASKS:
        first = next(c for c in report if c["cut"] == 0 and c.get("mask") == mask)
        assert (perturb(base, _AcausalWindow.labels, 2, mask, 17)[:, 6] != base[:, 6]).any(), mask
        for where in ("later session", "order", "one cohort"):
            assert (where, 0, "logical_delta") in first["violations"], (mask, where)


def test_the_checker_reports_a_window_that_only_publishes_late():
    base = np.random.default_rng(3).integers(0, 2, (16, 18)).astype(np.uint8)
    report = causality_report(_AcausalWindow(0), _AcausalWindow.labels, base, False, {})
    assert {violation for cut in report for violation in cut["violations"]} == {("deadline", 0, "round")}


def _priced_witness():
    """A window of two rounds over seven parents, three of them above one half, and three first targets. ``a0 XOR a1``
    factors through X, whose group of ``a0, a1`` keeps both set at a zero correction. ``P`` and ``N`` are repaired at
    costs of opposite sign on window 0; ``Z`` leaves it a zero target that no path proves.
    """
    from ldpc.sector import SectorModel
    llrs = {"a0": -5, "a1": -6, "b": -3, "c": 1, "d": 4, "e": 20, "f": 2}
    detectors = {"a0": (0, 5), "a1": (1, 5), "b": (2, 4), "c": (2, 3, 5, 6), "d": (3, 4), "e": (0, 6), "f": (7,)}
    lines = [f"error({1 / (1 + float(np.exp(llr)))!r}) " + " ".join(f"D{d}" for d in detectors[name])
             + (" L0" if name in ("a0", "a1") else "") for name, llr in llrs.items()]
    model = SectorModel._from_dem(stim.DetectorErrorModel("\n".join(lines)), partition=[1, 1, 0, 0, 0, 0, 0, 0],
                                 merge_duplicate_mechanisms=False)
    rounds = np.array([0, 1, 1, 1, 1, 1, 1, 2], np.int32)
    rows = {name: np.array([[0, 0, *x, 1]], np.uint8)
            for name, x in (("P", [1, 1, 0, 1, 1]), ("N", [0, 1, 1, 1, 1]), ("Z", [0, 0, 0, 0, 0]))}
    return model, rounds, rows


def _priced_window(backend, **execution):
    # The priced recipe: logical-sector proof, two paths, per-path OSD repair.
    model, rounds, _ = _priced_witness()
    cuda = {"backend": "cuda"} if backend == "cuda" else {}
    return _build(lambda: SlidingWindowDecoder._from_sector(
        model, rounds, window=2, commit=1, ensemble_size=2, passes=3, direction="sector_0_first", iterations_per_pass=[1, 1, 1],
        layered=False, interface_rule="minsum", min_sum_clamp=0.001, stop_at_first_valid_path=False,
        proof="logical_sector", repair="osd", **cuda, **execution), backend)


def _earlier_call_differences(backend, **execution):
    """Z's commitments on a fresh owner against Z's after P and after N, in a later session and in the next chunk of
    one finite call."""
    _, rounds, rows = _priced_witness()
    fresh = _session(_priced_window(backend, **execution), rounds, rows["Z"], False, {})
    bad = []
    for earlier in ("P", "N"):
        decoder = _priced_window(backend, **execution)
        _session(decoder, rounds, rows[earlier], False, {})
        later = _session(decoder, rounds, rows["Z"], False, {})
        bad += _differences(fresh[0], later[0], [0], [0], len(fresh[0]) - 1, f"later session after {earlier}")
        if not (np.array_equal(fresh[1], later[1]) and np.array_equal(fresh[2], later[2])):
            bad.append((f"later session after {earlier}", len(fresh[0]) - 1, "finish"))
        chunked = _priced_window(backend, chunk_shots=1, **execution)
        both = rows_and_flags(chunked.batch_decode(np.vstack([rows[earlier], rows["Z"]]), details=True))
        if not (np.array_equal(both[0][1:], fresh[1]) and np.array_equal(both[1][1:], fresh[2])):
            bad.append((f"next chunk after {earlier}", len(fresh[0]) - 1, "finish"))
    return bad


def test_a_cpu_priced_window_commitment_never_reads_an_earlier_call():
    bad = _earlier_call_differences("cpu")
    assert not bad, bad


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graphs"])
def test_a_cuda_priced_window_commitment_never_reads_an_earlier_call(graphs):
    bad = _earlier_call_differences("cuda", use_cuda_graph=graphs)
    assert not bad, bad
