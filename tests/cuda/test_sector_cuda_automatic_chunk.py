"""The CUDA sector automatic chunk on superdense d9, standalone and in a sector window.

An omitted chunk is max(floor, c*): the floor is one resident wave, c* the largest chunk up to that of the
full rate whose complete owner fits the device allowance. A sector window prices its
distinct inners and outer buffers together against one allowance. Every assertion reads
the owners' own records and prices, so no number depends on the host's memory, and no window
grows with the memory the card has free: one names its budget (WINDOW_BUDGET), the others a
chunk cap (WINDOW_CAP).
"""

import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates
from _circuits import circuit as packaged_circuit
from _helpers import rows_and_flags, SectorDecoder, skip_without_cuda

stim = pytest.importorskip("stim")

SECTOR8 = dict(passes=3, iterations_per_pass=[3, 5, 2], ensemble_size=8, layered=True, stop_at_first_valid_path=True,
               interface_rule="minsum")
K1 = dict(SECTOR8, stop_at_first_valid=True, stop_at_first_valid_path=False, correction_limit=1,
          member_cutoff="complete_round")
CELLS = {"sector8": SECTOR8, "k1": K1}
# A named window budget: the window prices its outer buffers and distinct inners together within it.
WINDOW_BUDGET = 3 << 30
# The window cap: the composed chunk is the largest within [floor, WINDOW_CAP] that fits the allowance, so a window
# holds at most its WINDOW_CAP-shot price (3.4 GiB on superdense d9) whatever the card has free.
WINDOW_CAP = 2048


@pytest.fixture(scope="module")
def d9():
    skip_without_cuda()
    circuit = packaged_circuit("superdense_uniform_d9_p1e-3")
    model = SectorModel.from_circuit(circuit)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    syndromes = circuit.compile_detector_sampler(seed=20261005).sample(8192).astype(np.uint8)
    return model, rounds, np.ascontiguousarray(syndromes)


def inner_bytes(window):
    return sum(inner._native.device_workspace_bytes for inner in window._distinct_inners())


@pytest.mark.parametrize("cell", list(CELLS))
def test_sector_cuda_automatic_chunk_is_the_largest_the_budget_admits(d9, cell):
    decoder = SectorDecoder(d9[0], backend="cuda", **CELLS[cell])
    native, options = decoder._native, decoder.explain()["options"]
    record, chunk = native.automatic_chunk_record, native.options["chunk_shots"]
    assert record["chunk"] == chunk
    assert 1 <= record["floor"] <= chunk <= record["pre_cap"] <= 65535

    def price(shots):
        return native.growth_bytes(shots, host=True, streaming=options["stream_chunks"])

    assert chunk == record["floor"] or price(chunk) <= record["owner_budget"]
    assert chunk == record["pre_cap"] or price(chunk + 1) > record["owner_budget"]


def test_the_automatic_chunk_takes_no_more_memory_than_the_full_rate_needs():
    """Superdense d5 reaches the full rate at 192 resident waves or 16 GiB of trajectory frames, below 65,535 shots."""
    skip_without_cuda()
    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    decoder = ldpc.Vibe(circuit, backend="cuda")
    native, counters = decoder._native, decoder.counters
    chunk, record = native.options["chunk_shots"], native.automatic_chunk_record
    tasks = max(counters["multiprocessors"] * counters["active_blocks_per_sm"], native._bounded_exchange_tasks)
    assert chunk <= record["pre_cap"] < 65535
    if chunk > 192 * tasks // decoder.ensemble_size:
        # Frames are at least two thirds of what the owner holds.
        assert native.growth_bytes(chunk, host=False) < 24 << 30


def test_a_named_chunk_above_the_limit_is_refused(d9):
    with pytest.raises(ValueError, match="chunk_shots must be at most 65,535"):
        SectorDecoder(d9[0], backend="cuda", chunk_shots=65536, **SECTOR8)


@pytest.mark.parametrize("storage", [dict(precision="i8"), dict(precision="i16"),
                                     dict(precision=["i8", "i16"] * 4, fractional_bits=[2, 6] * 4)])
def test_integer_exact_needs_no_extra_sum_frames(d9, storage):
    # A complete integer sum lets each path remove one parent without a prefix array.
    def growth(rule):
        options = dict(K1, interface_rule=rule, **storage)
        owner = SectorDecoder(d9[0], backend="cuda", chunk_shots=17, **options)
        return owner._native.growth_bytes(17)

    assert growth("exact") <= growth("minsum")


@pytest.mark.parametrize(("precision", "width"), [("f32", 4), ("f64", 8)])
def test_only_soft_paths_reserve_feedback_frames(d9, precision, width):
    def growth(hard):
        policies = ["hard_reweight"] * hard + ["feedback"] * (8 - hard)
        # The native constructor takes the launch rule and the hard paths' exact rule separately.
        rules = ["exact"] * hard + ["minsum"] * (8 - hard)
        native = ldpc._core._SectorDecoderCuda if precision == "f32" else ldpc._core._SectorDecoderCudaF64
        owner = native(d9[0].native, chunk_shots=17, ensemble_size=8, passes=3, layered=True,
                       stop_at_first_valid_path=False, interface_rule="minsum",
                       path_prior_policies=policies, path_interface_rules=rules)
        return owner.growth_bytes(17)

    # Three soft paths add a cavity and two publications each.
    cost = 3 * 3 * width * 17 * d9[0].census["stochastic_parents"]
    single, four, seven = growth(7), growth(4), growth(1)
    assert four - single == seven - four == cost


def test_sector_cuda_window_prices_its_inners_together(d9):
    model, rounds, syndromes = d9
    window = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda",
                                              memory_budget=WINDOW_BUDGET, **SECTOR8)
    record, chunk = window._native.composed_chunk_record, window.resolved_chunk_shots
    inners = window._distinct_inners()
    assert len(inners) > 1 and record["chunk"] == chunk and record["lo"] <= chunk <= record["hi"]
    assert record["hi"] == min(inner._native.options["chunk_shots"] for inner in inners)
    # The distinct inners and the outer buffers are priced together against the named budget.
    assert record["budget"] <= WINDOW_BUDGET
    priced = sum(inner._native.growth_bytes(chunk) for inner in inners)
    assert priced <= record["growth"] <= record["budget"]
    batch = np.ascontiguousarray(np.resize(syndromes, (chunk + 3, syndromes.shape[1])))
    before = inner_bytes(window)
    actual = rows_and_flags(window.batch_decode_correction(batch, details=True))
    assert inner_bytes(window) - before <= priced and window.device_bytes_held <= WINDOW_BUDGET
    explicit = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda",
                                                inner_chunk_shots=512, **SECTOR8)
    expected = rows_and_flags(explicit.batch_decode_correction(batch, details=True))
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    capped = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda",
                                              chunk_shots=64, **SECTOR8)
    assert capped.resolved_chunk_shots == 64 == capped._native.composed_chunk_record["lo"]


def test_sector_cuda_window_prices_warm_borrowed_inners_by_their_remaining_growth(d9):
    model, rounds, syndromes = d9
    # Both windows capped below what the device allowance holds, so neither chunk depends on the memory free.
    cold = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda",
                                            chunk_shots=WINDOW_CAP, **SECTOR8)
    inners = cold._distinct_inners()
    cold_chunk = cold.resolved_chunk_shots
    cold_price = sum(inner._native.growth_bytes(cold_chunk) for inner in inners)
    cold.batch_decode_correction(syndromes[:512])  # the inners' device entry grows them to 512 shots
    assert sum(inner._native.growth_bytes(cold_chunk) for inner in inners) < cold_price
    owners = iter(cold._inners)
    probabilities = np.array([parent.probability for parent in model.parents])
    warm = SlidingWindowDecoder(cold._plan, lambda pcm, probs: next(owners), channel_probs=probabilities,
                                chunk_shots=WINDOW_CAP)
    record, chunk = warm._native.composed_chunk_record, warm.resolved_chunk_shots
    assert chunk >= cold_chunk
    priced = sum(inner._native.growth_bytes(chunk) for inner in inners)
    assert priced <= record["growth"]
    before = inner_bytes(warm)
    warm.batch_decode(np.ascontiguousarray(np.resize(syndromes, (chunk + 3, syndromes.shape[1]))))
    assert inner_bytes(warm) - before <= priced


def test_i16_code_interface_reserves_a_narrower_cavity(d9):
    # Above the code interface's cap, the same int16 messages use a floating cavity.
    def growth(cap):
        decoder = SectorDecoder(d9[0], backend="cuda", precision="i16", llr_cap=cap, chunk_shots=17, **K1)
        return decoder._native.growth_bytes(17)

    assert growth(60) < growth(61)
