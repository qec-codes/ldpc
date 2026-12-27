"""The CUDA sector owner's memory_budget, trim() and the window leases (superdense d5).

memory_budget replaces the automatic chunk's device allowance; trim() returns every
mutable device and pinned byte and the next call sizes the chunk again. A window composing an
owner, or a live stream over it, keeps it from trimming itself. Bytes are read from the owners'
own records, so no number depends on the host's memory.
"""
import ctypes
import ctypes.util

import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates
from _circuits import circuit as packaged_circuit, five_detector_dem
from _helpers import rows_and_routes, SectorDecoder, skip_without_cuda

stim = pytest.importorskip("stim")

CIRCUIT = "superdense_uniform_d5_p1e-3"
SECTOR8 = dict(passes=3, iterations_per_pass=[3, 5, 2], ensemble_size=8, layered=True, stop_at_first_valid_path=True,
               interface_rule="minsum")


@pytest.fixture(scope="module")
def d5():
    skip_without_cuda()
    circuit = packaged_circuit(CIRCUIT)
    model = SectorModel.from_circuit(circuit)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    syndromes = circuit.compile_detector_sampler(seed=20261006).sample(2048).astype(np.uint8)
    return model, rounds, np.ascontiguousarray(syndromes)


@pytest.mark.parametrize("budget", [None, True, False, float("nan"), 0, -1, 2**64, 0.0, 1.5, "half", [1]])
def test_sector_memory_budget_rejects_invalid_values(d5, budget):
    with pytest.raises(ValueError, match="memory_budget must be"):
        SectorDecoder._validate_preparation(d5[0], backend="cuda", memory_budget=budget, **SECTOR8)


def test_sector_memory_budget_refusal_table(d5):
    model = d5[0]
    for budget in ("auto", 1 << 30, 0.5, 1.0):
        SectorDecoder._validate_preparation(model, backend="cuda", memory_budget=budget, **SECTOR8)
    with pytest.raises(ValueError, match="memory_budget or chunk_shots, not both"):
        SectorDecoder._validate_preparation(model, backend="cuda", chunk_shots=256, memory_budget=1 << 30,
                                            **SECTOR8)
    SectorDecoder._validate_preparation(model, backend="cuda", chunk_shots=256, memory_budget="auto", **SECTOR8)
    with pytest.raises(ValueError, match="memory_budget"):
        SectorDecoder(model, memory_budget=1 << 30, **SECTOR8)  # CPU refuses the CUDA keyword
    with pytest.raises(ValueError, match="one shot of this decoder takes .* MB, more than the memory_budget of 0 MB"):
        SectorDecoder(model, backend="cuda", memory_budget=4096, **SECTOR8)


@pytest.mark.parametrize("budget", [64 << 20, 4 << 30, 0.05, "auto"])
def test_sector_memory_budget_bounds_the_retained_bytes(d5, budget):
    model, _, syndromes = d5
    decoder = SectorDecoder(model, backend="cuda", memory_budget=budget, **SECTOR8)
    native, options = decoder._native, decoder.explain()["options"]
    record, chunk = native.automatic_chunk_record, native.options["chunk_shots"]
    if budget == "auto":
        # One decoder simulation per card: 'auto' is the device allowance, never under half the memory free.
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        cuda = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so.13")
        assert cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        assert record["owner_budget"] >= free.value // 2
    assert decoder.memory_budget == options["memory_budget"] == budget
    assert SectorDecoder(model, **options).explain()["options"] == options
    if isinstance(budget, int):
        assert record["owner_budget"] == budget
        assert options["repair_workspace_budget_bytes"] == max(512 << 20, budget // 4)
    assert chunk == record["chunk"] and native.growth_bytes(chunk, host=True) <= record["owner_budget"]
    assert chunk == record["pre_cap"] or native.growth_bytes(chunk + 1, host=True) > record["owner_budget"]
    expected = rows_and_routes(decoder.batch_decode_correction(syndromes, details=True))
    assert decoder.device_bytes_held == native.device_workspace_bytes <= record["owner_budget"]
    assert native.pinned_workspace_bytes > 0
    decoder.trim()
    assert decoder.device_bytes_held == native.pinned_workspace_bytes == 0
    for actual, wanted in zip(rows_and_routes(decoder.batch_decode_correction(syndromes, details=True)), expected):
        np.testing.assert_array_equal(actual, wanted)
    assert decoder.explain(len(syndromes))["head.chunk_shots"] == min(len(syndromes), native.options["chunk_shots"])


@pytest.mark.parametrize("threads", [64, 128])
def test_exchange_scratch_stops_with_the_wide_tasks(d5, threads):
    """Beyond the wide launch limit, exact exchange needs the same extra bytes as MinSum."""
    model, _, shots = d5
    kwargs = dict(backend="cuda", _cooperative_threads=threads, prior_policy=["feedback"] * 8,
                  chunk_shots=256, precision="f32")
    exact, minimum = (ldpc.Vibe(model, _interface_rule=rule, **kwargs)
                      for rule in ("exact", "minsum"))

    def marginal(owner):
        growth = owner._native.growth_bytes
        return growth(256, host=True) - growth(128, host=True)

    assert exact.explain()["numerical_policy"]["exact_math"] == "lane"
    assert marginal(exact) == marginal(minimum)
    reference = ldpc.Vibe(model, precision="f32", prior_policy=["feedback"] * 8, backend="scalar")
    for n in (1, 257, 9, 256):
        expected = rows_and_routes(reference.batch_decode(shots[:n], num_threads=1, details=True))
        actual = rows_and_routes(exact.batch_decode(shots[:n], details=True))
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
    exact.trim()
    assert exact.device_bytes_held == 0
    assert marginal(exact) == marginal(minimum)


def test_sector_trim_refuses_under_a_window_and_a_live_stream(d5):
    model, rounds, syndromes = d5
    window = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda", **SECTOR8)
    inners = list({id(inner): inner for inner in window._inners}.values())
    window.batch_decode_correction(syndromes[:256])
    with pytest.raises(RuntimeError, match="trim the window"):
        inners[0].trim()
    assert window.device_bytes_held > 0
    window.trim()
    assert window.device_bytes_held == 0
    assert all(inner.device_bytes_held == 0 for inner in inners)
    stream = window.start_stream(4)
    with pytest.raises(RuntimeError, match="live CUDA window stream"):
        window.trim()
    stream.close()
    window.trim()
    with pytest.raises(ValueError, match="CUDA storage"):
        SectorDecoder(model, **SECTOR8).trim()


def test_sector_window_prices_the_outer_buffers_with_the_budgeted_inners(d5):
    model, rounds, syndromes = d5
    budget = 32 << 20
    window = SlidingWindowDecoder._from_sector(model, rounds, window=4, commit=1, backend="cuda",
                                              memory_budget=budget, **SECTOR8)
    record = window._native.composed_chunk_record
    inners = list({id(inner): inner for inner in window._inners}.values())
    assert 1 <= window.resolved_chunk_shots <= record["hi"] == min(inner._native.options["chunk_shots"]
                                                                  for inner in inners)
    assert record["growth"] <= record["budget"] <= budget
    window.batch_decode_correction(syndromes[:512])
    assert 0 < window.device_bytes_held <= budget
    assert all(inner.device_bytes_held <= inner.memory_budget for inner in inners)


# ----------------------------------------------------------------------------
# Owned CUDA payload accounting and exact packed row-record capacity savings
# ----------------------------------------------------------------------------


def storage_model():
    import ldpc
    if "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        pytest.skip("CUDA build unavailable")
    return SectorModel.from_dem(five_detector_dem(), partition=[0, 0, 0, 1, 1])


@pytest.mark.parametrize("repair", [None, "lsd", "osd"])
def test_owned_payload_and_cache_records(repair):
    model = storage_model()
    formats = [("f32", None, 4, 12), ("i16", 6, 2, 8), ("i8", 2, 1, 4)]
    cache_bytes = []
    for precision, fraction, code_bytes, record_bytes in formats:
        try:
            decoder = SectorDecoder(model, backend="cuda", precision=precision,
                fractional_bits=fraction, axes="vertical", node_lane_mode="force",
                interface_rule="minsum", repair=repair, ensemble_size=3, passes=3, iterations_per_pass=[2, 4, 2],
                stop_at_first_valid_path=False, chunk_shots=5, use_cuda_graph=True)
        except (ValueError, RuntimeError) as error:
            if any(phrase in str(error).lower() for phrase in (
                    "no cuda-capable device", "driver version is insufficient", "cuda build")):
                pytest.skip(str(error))
            raise
        native = decoder._native
        immutable = native.device_immutable_bytes
        assert immutable > 0
        assert native.device_owned_bytes == immutable + native.device_workspace_bytes
        targets = np.ones((5, model.detector_count), np.uint8)
        expected = rows_and_routes(decoder.batch_decode_correction(targets, details=True))
        storage = (native.device_owned_bytes, native.pinned_workspace_bytes)
        assert native.device_immutable_bytes == immutable
        assert native.device_owned_bytes == immutable + native.device_workspace_bytes
        assert 0 < native.local_message_storage_bytes < native.device_workspace_bytes
        assert 0 < native.device_transport_bytes < native.device_workspace_bytes
        assert native.workspace_bytes == native.device_workspace_bytes + native.pinned_workspace_bytes
        # Explicitly count the actual local P/R dimensions, with 3 concurrent paths.
        matrices = [model.sector_matrix(s, rewritten=True) for s in (0, 1)]
        local_values = sum(h.shape[1] + np.count_nonzero(h.toarray() if hasattr(h, "toarray") else h) for h in matrices)
        assert native.local_message_storage_bytes == 5 * 3 * local_values * code_bytes
        cache_bytes.append((record_bytes, code_bytes, native.counters["vertical_workspace_bytes"]))
        for actual, reference in zip(rows_and_routes(decoder.batch_decode_correction(targets, details=True)), expected):
            np.testing.assert_array_equal(actual, reference)
        decoder.batch_decode_correction(targets[:1])
        assert storage == (native.device_owned_bytes, native.pinned_workspace_bytes)
    # Vertical frame = row records + dirty bytes + old-message codes. Differences
    # across stores must obey both independent widths.
    f32, i16, i8 = (x[2] for x in cache_bytes)
    assert f32 > i16 > i8
    assert f32 - i16 >= i16 - i8  # 4 bytes/row each; saved codes save 2 then 1.


@pytest.mark.parametrize("node_lanes", ["off", "force"])
def test_vertical_frames_are_reserved_whatever_node_lane_mode(node_lanes):
    # Vertical paths run cached column waves under Off too, so an Off owner prices and
    # reserves their frames: per (shot, path) task one record and one dirty byte a row
    # plus one saved code a tile incidence (at most one per row), format by format.
    model = storage_model()
    rows = max(model.sector_matrix(s, rewritten=True).shape[0] for s in (0, 1))
    saved = set()
    for precision, fraction, code_bytes, record_bytes in (
            ("f32", None, 4, 12), ("i16", 6, 2, 8), ("i8", 2, 1, 4)):
        decoder = SectorDecoder(model, backend="cuda", precision=precision,
            fractional_bits=fraction, axes="vertical", node_lane_mode=node_lanes,
            interface_rule="minsum", repair=None, ensemble_size=3, passes=3, iterations_per_pass=[2, 4, 2],
            stop_at_first_valid_path=False, chunk_shots=5, use_cuda_graph=True)
        decoder.batch_decode_correction(np.ones((5, model.detector_count), np.uint8))
        vertical = decoder._native.counters["vertical_workspace_bytes"]
        assert 0 < vertical <= decoder._native.device_workspace_bytes
        frame, remainder = divmod(vertical, 5 * 3)
        assert remainder == 0
        codes, remainder = divmod(frame - rows * (record_bytes + 1), code_bytes)
        assert remainder == 0
        saved.add(codes)
    assert len(saved) == 1 and 0 < saved.pop() <= rows
