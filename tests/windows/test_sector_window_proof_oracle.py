"""Windows that prove the logical sector, against an independent proof oracle.

A ``proof='logical_sector'`` window's flag proves the original rows of the sector ``s`` the observables factor
through (``proof_scope``), and its logical rows project the committed parents ``c``, which it withholds. On a real
memory model that flag cannot certify the logical: the undetectable logical chains lie in ``ker A_s`` (``A_s`` the
sector's original detector rows), so ``O`` is not in the row space of ``A_s`` and every logical value is consistent
with the proved rows. The models here therefore keep a memory's parents, probabilities and sampled syndromes and
replace its observables by ``O = M A_s`` for a fixed ``M`` (each round's sector-``s`` rows, and two seeded subsets):
these observables factor through sector ``s``'s groups by construction, any ``c`` with ``A_s c = s_s`` has
``O c = M s_s``, and so every flag-true shot must publish exactly ``M s_s``. ``M`` is solved back from ``O`` and
``A_s`` by the GF(2) solver below, so the oracle does not read the construction.
"""

import numpy as np
import pytest

from _circuits import surface_circuit
from _helpers import sector_cuda_owner as cuda_owner, SectorDecoder, dense_pcm
from ldpc._sector.model import _ParentRecord
from ldpc.sector import SECTOR_ROUTES, SectorModel
from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan, detector_rounds_from_coordinates
from ldpc._sector.model import original_parent_matrices

stim = pytest.importorskip("stim")

COHORTS = {  # soft alpha-spread and mixed feedback/hard_reweight cohorts, logical-sector proof
    "soft": dict(layered=True, ensemble_size=8, proof="logical_sector",
                 stop_at_first_valid=True, iterations_per_pass=[1, 2, 4],
                 min_sum_normalization=[0.625, 0.75, 0.875, 1.0] * 2),
    "mixed": dict(layered=True, min_sum_normalization=0.875, ensemble_size=8, proof="logical_sector",
                  stop_at_first_valid=True, iterations_per_pass=[1, 2, 4],
                  prior_policy=["feedback", "hard_reweight"] * 4, hard_reweight_weight=0.75),
}
PRECISIONS = ("f32", "f64", "i16", "i8")
# The hard-path rules combine probabilities of at most 1/2 and hold no fixed offset.
EDGE_REFUSALS = {("mixed", "fixed"): "refuses deterministic", ("mixed", "signed_prior"): "refuses signed priors"}
GEOMETRIES = ((2, 1), (3, 1), (10, 1))  # partial windows and the full width (three rounds)


def solve_left(a, o):
    """M with M a = o over GF(2) (a: r x n, o: k x n), or None when a row of o is outside a's row space."""
    r = a.shape[0]
    system = np.concatenate([a.T, o.T], axis=1).astype(np.uint8)  # a^T M^T = o^T
    pivots, row = [], 0
    for col in range(r):
        hit = np.nonzero(system[row:, col])[0]
        if not len(hit):
            continue
        system[[row, row + hit[0]]] = system[[row + hit[0], row]]
        below = np.nonzero(system[:, col])[0]
        system[below[below != row]] ^= system[row]
        pivots.append(col)
        row += 1
        if row == system.shape[0]:
            break
    if system[row:, r:].any():
        return None
    m_t = np.zeros((r, o.shape[0]), np.uint8)
    for k, col in enumerate(pivots):
        m_t[col] = system[k, r:]
    return m_t.T


def memory(count, seed=11, basis="z", rounds=3):
    """A noisy d=3 memory, its detector rounds and all its shots (zero rows kept)."""
    circuit = surface_circuit(3, rounds, basis=basis, p=0.03)
    shots = circuit.compile_detector_sampler(seed=seed).sample(count).astype(np.uint8)
    return SectorModel.from_circuit(circuit), detector_rounds_from_coordinates(circuit, time_coordinate=2), shots


def constructed(model, rounds, extra=(), labels=None, sector=None, seed=5):
    """The memory's parents (plus `extra` records) with observables O = M A_s."""
    labels = np.asarray(model.partition.labels if labels is None else labels, np.uint8)
    sector = int(model.native.logical_sector) if sector is None else sector
    rounds = np.asarray(rounds)
    selected = labels == sector
    rows = [np.nonzero(selected & (rounds == t))[0] for t in range(rounds.max() + 1)]
    picks = np.random.default_rng(seed).random((2, len(labels))) < 0.5
    rows += [np.nonzero(selected & pick)[0] for pick in picks]
    m = np.zeros((len(rows), len(labels)), np.uint8)
    for k, r in enumerate(rows):
        m[k, r] = 1
    records = []
    for parent in tuple(model.parents) + tuple(extra):
        parity = np.zeros(len(labels), np.uint8)
        for d in parent.detectors:
            parity[d] ^= 1
        observables = tuple(int(k) for k in np.nonzero(m @ parity % 2)[0])
        records.append(_ParentRecord(parent.probability, tuple(parent.detectors), observables))
    built = SectorModel._from_parent_records(records, detector_count=len(labels), observable_count=len(rows),
                                             labels=labels, source=dict(model._source))
    assert int(built.native.logical_sector) == sector
    return built


def oracle(model):
    """M solved from the model's own original matrices: O = M A_s, A_s the logical sector's detector rows."""
    detectors, _, observables = original_parent_matrices(model)
    h, o = dense_pcm(detectors), dense_pcm(observables)
    selected = np.asarray(model.partition.labels) == int(model.native.logical_sector)
    m = solve_left(h[selected], o)
    assert m is not None, "the observables are outside the logical sector's row space"
    full = np.zeros((o.shape[0], h.shape[0]), np.uint8)
    full[:, selected] = m
    return full


def window(model, rounds, width, commit=1, **options):
    return SlidingWindowDecoder._from_sector(model, rounds, window=width, commit=commit, **options)


def check_oracle(model, rounds, shots, width, commit=1, **options):
    logical, satisfied = window(model, rounds, width, commit, **options).batch_decode(
        shots, num_threads=1, details=True)
    satisfied = satisfied.converged
    want = shots.astype(np.int64) @ oracle(model).T.astype(np.int64) % 2
    assert (satisfied & want.any(axis=1)).any()  # a shot whose logicals are not all zero is proved
    assert np.array_equal(logical[satisfied], want[satisfied].astype(np.uint8))
    return logical, satisfied


@pytest.mark.parametrize("basis", ["z", "x"])
@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_flagged_shots_publish_the_proved_rows_projection(basis, cohort):
    # Every precision of the CPU window, partial and full width: a flag-true shot publishes M s_s. Zero syndromes stay
    # in the batch: an explicit one heads it, since whether the sampled shots hold one depends on the host's sampler,
    # and every later row is checked in its place behind it.
    source, rounds, shots = memory(300, basis=basis)
    shots = np.vstack([np.zeros_like(shots[:1]), shots])
    model = constructed(source, rounds)
    for precision in PRECISIONS:
        for width, commit in GEOMETRIES:
            check_oracle(model, rounds, shots, width, commit, precision=precision, **COHORTS[cohort])


def test_committed_columns_touch_active_rows_of_both_sectors():
    # With window=2 and commit=1 a window before the last commits some column whose detectors include a row it does not retire, in each
    # sector: the later windows decode against residuals the commit changed on both sides.
    source, rounds, _ = memory(1)
    detectors, _, _ = original_parent_matrices(source)
    h = dense_pcm(detectors)
    labels = np.asarray(source.partition.labels)
    plan = _SlidingWindowPlan(detectors, rounds, window=2, commit=1)
    touched = set()
    for w in plan.windows[:-1]:
        rows = np.asarray(w["rows"])
        active = np.setdiff1d(rows, rows[np.asarray(w["retire_local_rows"], int)])
        committed = np.asarray(w["columns"])[np.asarray(w["commit_local_columns"], int)]
        hit = active[h[np.ix_(active, committed)].any(axis=1)]
        touched |= set(labels[hit].tolist())
    assert touched == {0, 1}


def edge_models():
    source, rounds, shots = memory(300)
    sector = int(source.native.logical_sector)
    labels = np.asarray(source.partition.labels)
    a = int(np.nonzero(labels == sector)[0][0])
    b = int(np.nonzero(labels != sector)[0][0])
    fixed = _ParentRecord(1.0, (a, b), ())
    yield "fixed", constructed(source, rounds, [fixed, _ParentRecord(0.0, (a,), ())]), rounds, shots ^ (
        (np.arange(len(labels)) == a) | (np.arange(len(labels)) == b)).astype(np.uint8)
    yield "signed_prior", constructed(source, rounds, [_ParentRecord(0.7, source.parents[0].detectors, ())]), \
        rounds, shots
    twin = _ParentRecord(0.05, (a, b), ())
    yield "duplicate_column", constructed(source, rounds, [twin, twin]), rounds, shots
    yield "detectorless", constructed(source, rounds, [_ParentRecord(0.05, (), ())]), rounds, shots
    yield "one_sector", constructed(source, rounds, labels=np.zeros_like(labels), sector=0), rounds, shots


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_basis_edges_through_windows(cohort):
    # Fixed parents (the always-on one shifts every sampled syndrome), a parent with p > 1/2 (the hard-path cohort
    # refuses both: EDGE_REFUSALS), a duplicated column, a detectorless column and a one-sector model: the full width
    # is the whole decoder byte for byte, and a partial window's flagged shots publish M s_s.
    options = {**COHORTS[cohort], "precision": "f32"}
    for name, model, rounds, shots in edge_models():
        if (cohort, name) in EDGE_REFUSALS:
            with pytest.raises(ValueError, match=EDGE_REFUSALS[cohort, name]):
                window(model, rounds, 2, **options)
            continue
        want, routes = SectorDecoder(model, **options).batch_decode(shots, num_threads=1, details=True)
        routes = routes.route
        got, ok = window(model, rounds, 10, **options).batch_decode(shots, num_threads=1, details=True)
        ok = ok.converged
        assert np.array_equal(got, want), name
        assert np.array_equal(ok, routes != SECTOR_ROUTES.index("unresolved")), name
        check_oracle(model, rounds, shots, 2, **options)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cuda_logical_sector_windows_meet_the_oracle(precision):
    # CUDA: the full width is the whole CUDA owner byte for byte (cost selection, first valid, and complete-round
    # K = 3, graphs off and on), and partial windows of the soft and the hard-path cohort publish M s_s on every
    # flagged shot.
    source, rounds, shots = memory(128)
    model = constructed(source, rounds)
    base = {**COHORTS["soft"], "precision": precision, "chunk_shots": 64}
    selections = {
        "cost": dict(stop_at_first_valid_path=False),
        "first_valid": dict(stop_at_first_valid_path=True),
        "k3": dict(stop_at_first_valid_path=False, correction_limit=3, member_cutoff="complete_round"),
    }
    for (selection, graph) in ((s, g) for s in selections.values() for g in (False, True)):
        options = {**base, **selection, "use_cuda_graph": graph}
        want, routes = cuda_owner(model, **options).batch_decode(shots, details=True)
        routes = routes.route
        got, ok = window(model, rounds, 10, backend="cuda", **options).batch_decode(shots, details=True)
        ok = ok.converged
        assert np.array_equal(got, want)
        assert np.array_equal(ok, routes != SECTOR_ROUTES.index("unresolved"))
    for cohort in sorted(COHORTS):
        options = {**COHORTS[cohort], "precision": precision, "chunk_shots": 64}
        for width in (2, 3):
            check_oracle(model, rounds, shots, width, backend="cuda", **options)
