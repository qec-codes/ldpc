"""The workers of a batch: their number, the memory they keep, and the byte budget of the pool of repair clones.

A pool admits as many clones of the requested width as the budget holds, at the largest size a clone of this shape can
reach. The default budget (``runtime/worker_pool.hpp``, ``scaled_expensive_worker_pool_budget``) is what the requested
width needs, at least 256 MiB and at most 12 GiB, and then at most the process's share of the free memory
(``runtime/memory_budget.hpp``). ``repair_memory`` replaces it, never reads the share, and bounds the pool in both
directions; a pool that falls short says why.

Four shapes, two above 256 MiB a clone and two below, both precisions, and every owner of a pool: LSD, OSD, BP+LSD,
BP+OSD and the two ensembles. The size depends only on the numbers of checks and bits, so the matrices are made here.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, omp_worker_budget, openmp_runtime

import ldpc

#: (check_count, bit_count) of the four census shapes.
SHAPES = {
    "bb144": (1728, 67824),
    "bb72_full": (432, 16164),
    "surface_d7": (336, 6287),
    "superdense_d7": (252, 9941),
}

#: Ascending, and run on one decoder per shape: the pool is grow-only, so an
#: ascending ladder is the shape that would expose a prefix that grew and then
#: failed to activate.
THREADS = (1, 2, 4, 8, 16)

_SHOTS = 16
_MEMBERS = 4

# : Every owner of a pool that has a public option.
_KINDS = ("lsd", "osd", "bp_lsd", "bp_osd", "ensemble_lsd", "ensemble_osd")

_BUDGET_DECLINE = (
    "the repair pool byte budget prices fewer clones than the call asked for"
)

# : ``kScaledExpensiveWorkerPoolBudgetCeilingBytes`` in ``runtime/worker_pool.hpp``.
# : An explicit budget of this figure admits what the default rule would admit
# : without the memory share.
_SCALED_CEILING_BYTES = 12 << 30


def _pcm(check_count: int, bit_count: int):
    """A matrix of this shape on which a solve is trivial: bits in pairs, each in one check, so every syndrome has a
    solution. Two equal bits in a check are a tie that one iteration does not resolve, so the ensemble reaches its
    repair.
    """
    per_check = (np.arange(bit_count) // 2) % check_count
    order = np.argsort(per_check, kind="stable")
    counts = np.bincount(per_check, minlength=check_count)
    indices: list[int] = []
    pointers = [0]
    cursor = 0
    for check in range(check_count):
        block = order[cursor:cursor + counts[check]]
        cursor += counts[check]
        indices.extend(int(bit) for bit in sorted(block))
        pointers.append(len(indices))
    return ldpc.PCM(check_count, bit_count, pointers, indices), counts


def _syndromes(check_count: int, counts):
    """One violated check per shot, always an even-degree one (see `_pcm`)."""
    even = [
        check for check in range(check_count)
        if counts[check] and counts[check] % 2 == 0
    ]
    assert even, "no even-degree check to violate"
    rows = np.zeros((_SHOTS, check_count), dtype=np.uint8)
    for shot in range(_SHOTS):
        rows[shot, even[shot % len(even)]] = 1
    return rows


def _build(kind: str, pcm, probs, precision: str, budget,
           ensemble_size: int = _MEMBERS):
    keywords = dict(problem=pcm, channel_probs=probs, precision=precision)
    if budget is not None:
        # The ensembles are built at their private names, which keep the native word.
        keywords["repair_pool_budget_bytes" if _is_ensemble(kind) else "repair_memory"] = budget
    if kind == "lsd":
        return ldpc.LsdDecoder(**keywords)
    if kind == "osd":
        return ldpc.OsdDecoder(**keywords)
    if kind == "bp_lsd":
        return ldpc.BpLsdDecoder(max_iterations=1, **keywords)
    if kind == "bp_osd":
        return ldpc.BpOsdDecoder(max_iterations=1, **keywords)
    # One iteration on a fresh prior leaves every member unconverged, so every
    # shot reaches the repair stage and the pool is what bounds the width.
    cohort = dict(ensemble_size=ensemble_size, max_iterations=1,
                  collect_statistics=True, **keywords)
    if kind == "ensemble_osd":
        return EnsembleBpOsdDecoder(**cohort)
    return EnsembleBpLsdDecoder(**cohort)


def _is_ensemble(kind: str) -> bool:
    return kind.startswith("ensemble_")


def _team(decoder, kind: str, threads: int) -> int:
    """The team asking the repair budget for slots after the first stage."""
    if _is_ensemble(kind):
        # A multi-worker stream caps the repair team. A serial stream opens no team.
        workers = decoder.counters["effective_workers"]
        return min(threads, workers) if workers > 1 else threads
    return ldpc._core._one_worker_a_core(threads) if kind in ("bp_lsd", "bp_osd") else threads


def _active(decoder, kind: str) -> int:
    if _is_ensemble(kind):
        return int(decoder.counters['repair_active_workers'])
    return int(decoder._batch_worker_active_workers)


def _decline(decoder, kind: str) -> str:
    if _is_ensemble(kind):
        return str(decoder.counters['repair_budget_decline_reason'])
    return str(decoder._batch_worker_budget_decline_reason)


def _cap(decoder, kind: str) -> int:
    if _is_ensemble(kind):
        # The ensemble publishes no cap accessor; its pool is frozen from the
        # same machine budget as the other two, so read it off one of them.
        return int(ldpc.LsdDecoder(
            problem=_pcm(4, 8)[0], channel_probs=[0.05] * 8
        )._batch_worker_pool_cap)
    return int(decoder._batch_worker_pool_cap)


def _admitted_at(kind: str, pcm, probs, precision: str, rows, threads: int,
                 budget: int) -> int:
    """The width a fresh decoder admits at one call under a verbatim budget."""
    decoder = _build(kind, pcm, probs, precision, budget)
    decoder.batch_decode(rows, num_threads=threads)
    return _active(decoder, kind)


def _assert_history_capped_default(kind, pcm, probs, precision, rows, decoder, cap):
    """A clone of BB144's LSD solver can be so large that 12 GiB hold fewer than sixteen. A decoder with that budget
    stated gives the width to expect; a larger budget admits the requested one.
    """
    cap_priced = _admitted_at(kind, pcm, probs, precision, rows, THREADS[-1],
                             _SCALED_CEILING_BYTES)

    def retained_size():
        return int(decoder.counters['repair_pool_size'] if _is_ensemble(kind)
                   else decoder._batch_worker_pool_size)

    def growth_count():
        return int(decoder.counters['repair_pool_growth_count'] if _is_ensemble(kind)
                   else decoder._batch_worker_pool_growth_count)

    for threads in THREADS:
        retained = retained_size()
        before = int(ldpc.memory_budget()["share_bytes"])
        output, details = decoder.batch_decode(rows, num_threads=threads, details=True)
        after = int(ldpc.memory_budget()["share_bytes"])
        width = min(_team(decoder, kind, threads), cap)
        scaled_width = min(width, cap_priced)
        active = _active(decoder, kind)
        message = (f"history-capped {precision} {kind} at num_threads={threads}: "
                   f"admitted {active} of {width}, cap prices {scaled_width}")
        assert 0 <= active <= scaled_width, message
        assert retained_size() >= retained and active <= retained_size(), message
        assert _decline(decoder, kind) == ("" if active == width else _BUDGET_DECLINE), message
        if active < scaled_width:
            # The cold twin uses the same complete owner and budget policy.
            # A warm default may retain a wider already-constructed prefix.
            share = max(1, min(before, after, _SCALED_CEILING_BYTES))
            priced = _admitted_at(kind, pcm, probs, precision, rows, threads, share)
            assert priced < scaled_width, f"{message}; live share prices the cap width"
            assert active >= priced, f"{message}; default narrowed beyond the live share"
    # Check both explicit budgets against the team at the largest request.
    assert 0 <= cap_priced <= width
    assert _admitted_at(kind, pcm, probs, precision, rows, THREADS[-1],
                        1 << 40) == width
    retained = retained_size()
    growth = growth_count()
    if retained:
        warmed, warm_details = decoder.batch_decode(rows, num_threads=1, details=True)
        np.testing.assert_array_equal(warmed, output)
        if kind == "lsd":
            assert warm_details.iterations is None and details.iterations is None
        else:
            np.testing.assert_array_equal(warm_details.iterations, details.iterations)
        assert _active(decoder, kind) == 1
        assert retained_size() == retained and growth_count() == growth
        assert _decline(decoder, kind) == ""


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("shape", sorted(SHAPES), ids=sorted(SHAPES))
def test_the_default_budget_admits_one_clone_per_requested_thread(
    shape: str, precision: str, kind: str,
) -> None:
    """The pool admits the smaller of its budget and the team that repairs. The share of the memory may narrow it, and
    then two decoders with stated budgets must confirm it: at 12 GiB the width is admitted, at the share seen around
    the call it is not, and the default admits at least what the share does.
    """
    check_count, bit_count = SHAPES[shape]
    pcm, counts = _pcm(check_count, bit_count)
    probs = [0.05] * bit_count
    rows = _syndromes(check_count, counts)
    decoder = _build(kind, pcm, probs, precision, None)
    cap = _cap(decoder, kind)

    if shape == "bb144" and kind.endswith("lsd"):
        _assert_history_capped_default(kind, pcm, probs, precision, rows, decoder, cap)
        return

    for threads in THREADS:
        before = int(ldpc.memory_budget()["share_bytes"])
        decoder.batch_decode(rows, num_threads=threads)
        after = int(ldpc.memory_budget()["share_bytes"])
        width = min(_team(decoder, kind, threads), cap)
        active = _active(decoder, kind)
        message = (
            f"{shape} {precision} {kind} at num_threads={threads}: "
            f"admitted {active} of {width} clones, "
            f"declining by {_decline(decoder, kind)!r}"
        )
        if active == width:
            assert _decline(decoder, kind) == "", message
            continue
        assert active < width, message
        assert _decline(decoder, kind) == _BUDGET_DECLINE, message
        assert _admitted_at(kind, pcm, probs, precision, rows, threads,
                            _SCALED_CEILING_BYTES) == width, (
            f"{message}; the scaled rule's own ceiling cannot price the width"
        )
        # The native read lies between the two snapshots; the smaller one is
        # the conservative witness. Zero would request the default, and one
        # byte prices no clone, so an empty share stays an empty share.
        share = max(1, min(before, after))
        priced = _admitted_at(kind, pcm, probs, precision, rows, threads,
                              share)
        assert priced < width, (
            f"{message}; the live share of {share} bytes prices the full "
            "width, so it did not narrow this default"
        )
        assert active >= priced, (
            f"{message}; the live share of {share} bytes prices {priced} "
            "clones, so something narrower than it priced this default"
        )


@pytest.mark.parametrize("kind", _KINDS)
def test_an_explicit_budget_still_bounds_the_pool_and_says_so(
    kind: str,
) -> None:
    """One byte admits no clone at any thread count, and the reason is the library's own sentence."""
    check_count, bit_count = SHAPES["bb72_full"]
    pcm, counts = _pcm(check_count, bit_count)
    probs = [0.05] * bit_count
    rows = _syndromes(check_count, counts)

    bounded = _build(kind, pcm, probs, "f32", 1)
    bounded.batch_decode(rows, num_threads=8)
    assert _active(bounded, kind) == 0
    assert _decline(bounded, kind) == _BUDGET_DECLINE

    # ...and the same call under the default is not bounded, so the assertion
    # above is about the budget and not about this shape or this thread count.
    default = _build(kind, pcm, probs, "f32", None)
    default.batch_decode(rows, num_threads=8)
    assert _active(default, kind) == min(_team(default, kind, 8), _cap(default, kind))
    assert _decline(default, kind) == ""


@pytest.mark.parametrize("kind", _KINDS)
def test_a_generous_explicit_budget_is_used_verbatim(kind: str) -> None:
    """A budget above 12 GiB is used as stated. ``0`` and ``None`` mean the default."""
    check_count, bit_count = SHAPES["surface_d7"]
    pcm, counts = _pcm(check_count, bit_count)
    probs = [0.05] * bit_count
    rows = _syndromes(check_count, counts)

    for budget in (None, 0, 1 << 40):
        decoder = _build(kind, pcm, probs, "f32", budget)
        decoder.batch_decode(rows, num_threads=4)
        assert _active(decoder, kind) == min(_team(decoder, kind, 4), _cap(decoder, kind))
        assert _decline(decoder, kind) == ""


@pytest.mark.parametrize("kind", ("ensemble_lsd", "ensemble_osd"))
def test_the_one_member_bypass_publishes_the_budget_it_declined_by(
    kind: str,
) -> None:
    """A repair class of one member owns no pool; the budget reaches the ``Bp*Decoder`` behind it, whose reason it
    reports. ``postprocess_pool_size == 0`` shows that route.
    """
    check_count, bit_count = SHAPES["bb72_full"]
    pcm, counts = _pcm(check_count, bit_count)
    probs = [0.05] * bit_count
    rows = _syndromes(check_count, counts)

    bounded = _build(kind, pcm, probs, "f32", 1, ensemble_size=1)
    bounded.batch_decode(rows, num_threads=16)
    assert int(bounded.counters['repair_pool_size']) == 0
    assert _decline(bounded, kind) == _BUDGET_DECLINE

    # ...and the same shape at the default budget is silent, so the assertion
    # above is about the budget and not about the bypass route itself.
    default = _build(kind, pcm, probs, "f32", None, ensemble_size=1)
    default.batch_decode(rows, num_threads=16)
    assert int(default.counters['repair_pool_size']) == 0
    assert _decline(default, kind) == ""


@pytest.mark.parametrize("kind", _KINDS)
def test_a_negative_budget_is_refused_rather_than_wrapped(kind: str) -> None:
    """A negative figure would otherwise become an enormous unsigned budget."""
    pcm = _pcm(8, 16)[0]
    with pytest.raises(ValueError, match="repair_pool_budget_bytes" if _is_ensemble(kind) else "repair_memory= takes"):
        _build(kind, pcm, [0.05] * 16, "f32", -1)


@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"))
def test_the_workers_grow_to_one_a_core_and_keep_at_most_what_the_shape_allows(name: str) -> None:
    decoder = getattr(ldpc, name)([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, max_iterations=5, precision="i16")
    claim = 128  # the most shots of one worker of a repair pipeline, so `count` workers need `count` claims
    target = min(ldpc._core._one_worker_a_core(1_000_000), decoder._batch_worker_pool_cap)
    rows = np.random.default_rng(9341).integers(0, 2, (target * claim, 2), dtype=np.uint8)
    ceiling, sizes = decoder._batch_worker_retained_byte_ceiling, []
    for count in (1, min(4, target), 1, target, 1):
        decoder.batch_decode(rows[:count * claim], num_threads=1_000_000)
        sizes.append(decoder._batch_worker_pool_size)
        held = decoder._batch_worker_retained_bytes
        assert held <= ceiling == decoder._batch_worker_retained_byte_ceiling
        decoder.batch_decode(rows[:count * claim], num_threads=1_000_000)
        assert (decoder._batch_worker_pool_size, decoder._batch_worker_retained_bytes) == (sizes[-1], held)
    assert sizes[-1] == target and sizes == sorted(sizes)


@pytest.mark.skipif(not hasattr(openmp_runtime(), "omp_set_num_threads"), reason="this build links no OpenMP runtime")
@pytest.mark.parametrize("name", ("BpDecoder", "LsdDecoder", "OsdDecoder", "BpLsdDecoder", "BpOsdDecoder"))
def test_a_call_that_names_no_thread_count_takes_that_of_openmp(name: str) -> None:
    decoder, rows = getattr(ldpc, name)([[1, 1, 0], [0, 1, 1]], channel_probs=0.1), np.zeros((8, 2), np.uint8)
    # The pipelines run one worker a core, the other classes as many as asked for.
    workers = ldpc._core._one_worker_a_core if name in ("BpLsdDecoder", "BpOsdDecoder") else int
    before = omp_worker_budget()
    try:
        for count in (1, 2):
            openmp_runtime().omp_set_num_threads(count)
            for asked, given in ((count, {}), (4, {"num_threads": 4})):
                decoder.batch_decode(rows, **given)
                assert decoder._batch_worker_active_workers == min(workers(asked), decoder._batch_worker_pool_cap)
    finally:
        openmp_runtime().omp_set_num_threads(before)
