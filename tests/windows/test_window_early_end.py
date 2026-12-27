"""The early end of a window's paths: a shot stops at the first path by which two proofs commit the same.

``SectorOptions::commit_votes`` states the rule. The oracle here works it out a second time from decoders of one path
each: whether the path proves a correction before any repair at its end, what it costs, whether it satisfies every
detector or the logical sector alone, and what its committed columns flip. A decoder that knows its committed columns
must then answer as a decoder of the first paths alone does, up to the path at which the rule ends the shot. The priors
are random numbers, so no two corrections cost the same.
"""

import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from _circuits import circuit as packaged_circuit, long_superdense
from _helpers import rows_and_flags, rows_and_routes, sector_cuda_owner, SectorDecoder, skip_without_cuda

stim = pytest.importorskip("stim")

PATHS = 6
MIXED, SOFT = ["feedback", "hard_reweight"] * (PATHS // 2), ["feedback"] * PATHS
# The logical sector goes first and last, so what a hard path solves in between is the other sector.
RECIPE = dict(passes=3, iterations_per_pass=[1, 2, 4], direction="sector_1_first", stop_at_first_valid=True,
              stop_at_first_valid_path=False, repair="lsd", refinement=8)


def problem(proof, signed=False, seed=17):
    """A surface-code memory with random priors, ``signed`` with one above one half; the columns that touch its first
    three rounds; shots; and what the answer of a decoder commits.

    Under ``syndrome`` the correction says it. Under ``logical_sector`` there is none: more observables, one for each
    detector of that sector, watch the committed columns, which these detectors alone then name."""
    noise = dict.fromkeys(("after_clifford_depolarization", "before_measure_flip_probability",
                           "after_reset_flip_probability"), 0.02)
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=6, **noise)
    base = SectorModel.from_circuit(circuit)
    labels = np.asarray(base.partition.labels)
    rounds = [circuit.get_detector_coordinates([d])[d][2] for d in range(len(labels))]
    scale = np.random.default_rng(5).uniform(0.6, 1.5, len(base.parents))
    lines, mask, flips = [], [], np.zeros((len(base.parents), len(labels) + 1), np.uint8)
    for j, (parent, factor) in enumerate(zip(base.parents, scale)):
        seen = [d for d in parent.detectors if proof == "syndrome" or labels[d] == base.native.logical_sector]
        commit = bool(seen) and min(rounds[d] for d in seen) < 3
        if commit:
            flips[j, [*seen, *(-1 for _ in parent.observables)]] = 1
        watch = [1] * len(parent.observables) + [2 + d for d in seen] if commit and proof != "syndrome" else []
        lines.append(f"error({0.7 if signed and j == 40 else parent.probability * factor}) " +
                     " ".join([f"D{d}" for d in parent.detectors] + [f"L{o}" for o in [0] * len(parent.observables) + watch]))
        mask.append(commit)
    model = SectorModel.from_dem(stim.DetectorErrorModel("\n".join(lines)), partition=labels.tolist())
    assert len(model.parents) == len(mask) and mask[40] and base.native.logical_sector == 1
    shots = circuit.compile_detector_sampler(seed=seed).sample(700).astype(np.uint8)

    def commit(decoder, shot):
        if proof == "syndrome":
            return (np.asarray(decoder.decode_correction(shot), int) @ flips % 2).tobytes()
        return np.asarray(decoder.decode(shot))[1:].tobytes()
    return model, bytes(mask), shots[shots.any(axis=1)][:512], commit


def paths(model, count, proof, precision, policies=MIXED, **more):
    # Without the joint repair every shot has the answer of the paths that count.
    return SectorDecoder(model, ensemble_size=count, prior_policy=policies[:count], proof=proof, precision=precision,
                         _joint_repair=False, **RECIPE, **more)


def proved(decoder):
    """Whether the call's one path took no repair at its end. A hard path's solve of the other sector is none."""
    counters = decoder.counters
    return counters["sector_repairs"] == counters["auxiliary_repairs"]


def the_rule(model, shots, commit, proof, precision, policies=MIXED, settles=lambda votes, ran: votes >= 2):
    """Per shot the paths that count, 0 where no two agree and every path does, from the paths one by one. ``settles``
    reads the votes that agree with the cheapest and the paths so far."""
    whole = paths(model, PATHS, proof, precision, policies)
    cast = [[] for _ in shots]  # the votes of each shot's paths so far: (tier, cost, commit)
    ran = np.zeros(len(shots), int)
    for k in range(PATHS):
        order = [whole.path_order(k, sector).tolist() for sector in (0, 1)]
        alone, *every = (SectorDecoder(model, ensemble_size=1, prior_policy=policies[k], proof=p, precision=precision,
                                       _explicit_orders=order, **RECIPE)
                         for p in ((proof, "syndrome") if proof == "logical_sector" else (proof,)))
        for i in np.flatnonzero(ran == 0):
            flipped, last = commit(alone, shots[i]), alone.last_result
            if not proved(alone):
                continue
            tier = 0
            for whole_proof in every:  # whether the path satisfies every detector as early as the logical sector
                whole_proof.decode(shots[i])
                tier = int(not (proved(whole_proof) and whole_proof.last_result["cycle"] == last["cycle"]))
            cast[i].append((tier, last["cost"], flipped))
            if settles(sum(vote[2] == min(cast[i])[2] for vote in cast[i]), k + 1):
                ran[i] = k + 1
    return ran


@pytest.mark.parametrize("precision", ["i16", "f32"])
@pytest.mark.parametrize("proof, policies", [("syndrome", MIXED), ("logical_sector", MIXED), ("syndrome", SOFT)],
                         ids=["syndrome", "logical_sector", "signed"])
def test_a_shot_ends_at_the_first_path_by_which_two_proofs_commit_the_same(proof, policies, precision):
    # Stim draws other shots from a seed on another platform, and some draws hold no shot that tells the faults apart.
    assert any(held_to_the_rule(proof, policies, precision, seed) for seed in range(17, 22)), "no draw tells the faults apart"


def held_to_the_rule(proof, policies, precision, seed):
    """Asserts the rule on the shots of one draw. Returns whether they tell two faults from it: another count of votes,
    and other columns."""
    model, mask, shots, commit = problem(proof, signed=policies is SOFT, seed=seed)
    ran = the_rule(model, shots, commit, proof, precision, policies)
    assert (ran == 2).any() and (ran > 2).any() and (ran == 0).any(), np.bincount(ran)
    entry = "_correction" if proof == "syndrome" else ""  # whole corrections where there are any
    batch = lambda decoder, threads: getattr(decoder, "batch_decode" + entry)(shots, num_threads=threads)  # noqa: E731
    rows = {m: batch(paths(model, m, proof, precision, policies), 1) for m in range(2, PATHS + 1)}
    want = np.stack([rows[m or PATHS][i] for i, m in enumerate(ran)])
    assert not np.array_equal(want, rows[PATHS]), "no shot tells the rule from running every path"
    decoder = paths(model, PATHS, proof, precision, policies, _commit_columns=mask)
    for threads in (1, 4, 0):
        assert np.array_equal(batch(decoder, threads), want), f"batch on {threads} threads"
    for threads in (1, 4):
        single = [getattr(decoder, "decode" + entry)(shot, num_threads=threads) for shot in shots]
        assert np.array_equal(np.stack(single), want), f"single shots on {threads} threads"
    faults = dict(_commit_columns=mask, _commit_votes=3), dict(_commit_columns=bytes(len(mask)))
    return not any(np.array_equal(batch(paths(model, PATHS, proof, precision, policies, **fault), 1), want) for fault in faults)


@pytest.mark.parametrize("proof, policies, whole", [("syndrome", MIXED, False), ("logical_sector", MIXED, False), ("syndrome", SOFT, False),
                                                    ("syndrome", MIXED * 6, False), ("syndrome", MIXED, True)],
                         ids=["syndrome", "logical_sector", "soft", "many_paths", "whole_record"])
def test_a_card_ends_a_shot_at_the_same_path(proof, policies, whole):
    """The CUDA owner against its CPU twin in any order: on up to ``limit`` shots, whose paths all run at once, and on more,
    whose first two paths run before the others. Both launches repair the same paths. A whole record names no committed
    columns."""
    model, mask, shots, _ = problem(proof)
    mask = b"" if whole else mask
    options = dict(ensemble_size=len(policies), prior_policy=policies, proof=proof, precision="f32", **RECIPE)
    entry = "batch_decode_correction" if proof == "syndrome" else "batch_decode"
    decode = lambda decoder, some: rows_and_routes(getattr(decoder, entry)(some, details=True))  # noqa: E731
    card = sector_cuda_owner(model, _commit_columns=mask, _joint_repair=False, **options)  # as the CPU twin
    rows, routes = decode(SectorDecoder(model, _commit_columns=mask, _cuda_twin=True, **options), shots)
    limit = 8 * (card._native._bounded_exchange_tasks or 4096) // (len(policies) - 2)  # voting_paths
    many = np.random.default_rng(7).permutation(np.tile(np.arange(len(shots)), 1 + limit // len(shots)))
    solves = {}
    for some in (np.arange(1), np.arange(9), np.arange(len(shots))[:limit], many[:limit], many[:limit + 1], many):
        got, ways = decode(card, shots[some])
        assert np.array_equal(got, rows[some]) and np.array_equal(ways, routes[some]), len(some)
        solves[len(some)] = card.counters["sector_repairs"] / len(some)
    assert solves[limit + 1] > 0 and (limit < len(shots) or solves[len(shots)] == solves[len(many)])
    for fault in (0, 3):
        assert not np.array_equal(decode(sector_cuda_owner(model, _commit_columns=mask, _commit_votes=fault, **options), shots)[0], rows), fault


def test_a_settled_shot_starts_no_later_path():
    model, mask, shots, commit = problem("syndrome")
    ran = the_rule(model, shots, commit, "syndrome", "i16")
    decoder = paths(model, PATHS, "syndrome", "i16", _commit_columns=mask)
    for shot, count in zip(shots, ran):
        decoder.decode(shot, num_threads=1)
        assert decoder.counters["paths_started"] <= (count or PATHS)


def test_a_partial_window_alone_names_the_columns_it_commits(monkeypatch):
    """Each partial window of several paths hands its inner the columns that its stream then commits. A window of the whole
    record, one path, first-valid selection and a cutoff keep every path."""
    from ldpc._sector import decoder as sector

    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=9, after_clifford_depolarization=0.01)
    shots = circuit.compile_detector_sampler(seed=3).sample(64).astype(np.uint8)
    named, native = {}, sector._SectorDecoder

    class Recorded(native):
        def __init__(self, model, **options):
            super().__init__(model, **options)
            named[id(self)] = options.get("_commit_columns")

    monkeypatch.setattr(sector, "_SectorDecoder", Recorded)
    window = ldpc.Vibe(circuit, window=4, commit=2, proof="syndrome")._decoder
    assert window.plan.window_count > 3
    with window.start_stream(len(shots)) as stream:
        seen = []
        while stream.next_round is not None:
            stream.push_round(stream.next_round, shots[:, stream.next_rows])
            while stream.decode_ready():
                seen.append(np.asarray(stream.pop_committed()["columns"]))
    for inner, view, columns in zip(window._inners, window.plan.windows, seen, strict=True):
        mask = np.frombuffer(named[id(inner)], np.uint8)
        assert np.array_equal(np.asarray(view["columns"])[mask == 1], np.sort(columns))
        assert inner._native.options["commit_votes"] == 2 and "commit the same" in inner.explain()["description"]
    votes = lambda **options: {inner._native.options.get("commit_votes", 0) for inner in  # noqa: E731
                               ldpc.Vibe(circuit, **options)._decoder._inners}
    assert votes(window=4) == votes(window=4, ensemble_size=4) == {2}
    assert votes(window=10) == votes(window=4, ensemble_size=1) == votes(window=4, _commit_votes=0) == {0}
    assert votes(window=4, stop_at_first_valid_path=True) == votes(window=4, correction_limit=2) == {0}
    assert votes(window=4, stop_at_first_valid_path=None) == {2} and votes(window=4, stop_at_first_valid_path=False) == {0}


def test_the_votes_need_cost_selection_over_enough_paths():
    model, mask, *_ = problem("syndrome")
    for options in (dict(stop_at_first_valid_path=True), dict(correction_limit=2)):
        with pytest.raises((ValueError, RuntimeError), match="commit_votes needs cost selection"):
            SectorDecoder(model, **{**RECIPE, "ensemble_size": 4, **options}, _commit_columns=mask, _commit_votes=2)
    with pytest.raises((ValueError, RuntimeError), match="commit_votes needs cost selection"):
        paths(model, 2, "syndrome", "i16", _commit_columns=mask, _commit_votes=3)
    with pytest.raises((ValueError, RuntimeError), match="one entry per column"):
        paths(model, 4, "syndrome", "i16", _commit_columns=mask[1:])


@pytest.mark.parametrize("options", [{}, {"ensemble_size": 4}, {"proof": "syndrome"}], ids=["vibe", "four paths", "syndrome"])
def test_batches_streams_and_single_shots_end_alike(options):
    """Enough shots that a batch fills its tiles again between two paths, at any lane width and thread count."""
    circuit, labels = long_superdense(12)
    shots = circuit.compile_detector_sampler(seed=29).sample(640).astype(np.uint8)
    decoder = ldpc.Vibe(circuit, window=8, commit=5, **options)
    rows, flags = rows_and_flags(decoder.batch_decode(shots, num_threads=1, details=True))
    scalar = ldpc.Vibe(circuit, window=8, commit=5, backend="scalar", **options)
    again, satisfied = rows_and_flags(scalar.batch_decode(shots[:160], num_threads=1, details=True))
    assert np.array_equal(again, rows[:160]) and np.array_equal(satisfied, flags[:160])
    for threads in (2, 5, 0):
        again, satisfied = rows_and_flags(decoder.batch_decode(shots, num_threads=threads, details=True))
        assert np.array_equal(again, rows) and np.array_equal(satisfied, flags), threads
    for threads in (1, 3, 8):
        assert np.array_equal(np.vstack([decoder.decode(shot, num_threads=threads) for shot in shots[:160]]), rows[:160]), threads
    for size in (1, 7, 100):
        assert np.array_equal(np.vstack([decoder.batch_decode(shots[i:i + size]) for i in range(0, 160, size)]), rows[:160 + (-160) % size]), size
    with decoder.start_stream(len(shots)) as stream:
        while stream.next_round is not None:
            stream.push_round(stream.next_round, shots[:, stream.next_rows])
            while stream.decode_ready():
                stream.pop_committed()
        streamed, satisfied = stream.finish()
    assert np.array_equal(streamed, rows) and np.array_equal(satisfied, flags)


@pytest.mark.parametrize("window, proof, repairs", [(8, "logical_sector", False), (8, "syndrome", True), (20, "logical_sector", True)],
                         ids=["one_sector", "both_sectors", "whole_record"])
def test_a_window_that_commits_one_sector_has_no_joint_repair(window, proof, repairs):
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3", rounds=12)
    shots = circuit.compile_detector_sampler(seed=37).sample(1000).astype(np.uint8)
    decoder, without = (ldpc.Vibe(circuit, window=window, commit=5, proof=proof, **choice) for choice in ({}, {"_joint_repair": False}))
    assert {inner._native.joint_repair for inner in decoder._decoder._inners} == {repairs}
    assert np.array_equal(decoder.batch_decode(shots), without.batch_decode(shots)) != repairs


@pytest.mark.parametrize("where", [{}, {"backend": "cuda"}], ids=["cpu", "card"])
@pytest.mark.parametrize("options", [{}, {"proof": "syndrome"}], ids=["vibe", "syndrome"])
def test_a_named_false_runs_every_path_of_a_window(options, where):
    """An omitted value lets two proofs end a shot; a named False gives its windows no votes. Each shot is the sum of four,
    so that the paths disagree more often."""
    if where:
        skip_without_cuda()
    circuit, labels = long_superdense(12)
    drawn = circuit.compile_detector_sampler(seed=31).sample(12000).astype(np.uint8)
    shots = np.bitwise_xor.reduce(drawn.reshape(4, 3000, -1))
    default, named, every = (ldpc.Vibe(circuit, window=8, commit=5, **where, **options, **choice).batch_decode(shots)
                             for choice in ({}, {"stop_at_first_valid_path": False}, {"_commit_votes": 0}))
    assert np.array_equal(named, every) and not np.array_equal(default, every)


@pytest.mark.parametrize("options", [{}, {"ensemble_size": 4}, {"proof": "syndrome"}], ids=["vibe", "four paths", "syndrome"])
def test_a_card_ends_windows_where_the_cpu_does(options):
    skip_without_cuda()
    circuit, labels = long_superdense(12)
    shots = circuit.compile_detector_sampler(seed=31).sample(6000).astype(np.uint8)
    cpu, card = (ldpc.Vibe(circuit, window=8, commit=5, **where, **options)
                 for where in (dict(precision="f32", _cuda_twin=True), dict(backend="cuda")))
    rows, flags = rows_and_flags(cpu.batch_decode(shots, details=True))
    for size in (1, 7, 300, len(shots)):
        got, satisfied = rows_and_flags(card.batch_decode(shots[:size], details=True))
        assert np.array_equal(got, rows[:size]) and np.array_equal(satisfied, flags[:size]), size
