"""Caller memory allowances are resolved in task workers, without global state."""

import pickle

import numpy as np
import pytest

import ldpc


def test_native_snapshot_is_bounded_by_caller_allowance():
    snapshot = ldpc.memory_budget(total_budget_bytes=4096, process_count=4)
    assert 0 <= snapshot["share_bytes"] <= 1024
    assert snapshot["process_count"] == 4
    assert isinstance(snapshot["known"], bool)
    assert snapshot["reason"]


@pytest.mark.parametrize("value", [-1, True, 2.5, "4", 1 << 100])
@pytest.mark.parametrize("name", ["process_count", "total_budget_bytes"])
def test_native_snapshot_rejects_non_integer_or_overflow(name, value):
    with pytest.raises(ValueError, match="non-negative integer"):
        ldpc.memory_budget(**{name: value})


@pytest.mark.parametrize("ensemble", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_sinter_budget_is_applied_when_worker_compiles(monkeypatch, ensemble, explicit):
    stim = pytest.importorskip("stim")
    pytest.importorskip("sinter")
    from ldpc._sinter import compiled as _sinter_compiled
    from ldpc.sinter_decoder import SinterDecoder

    options = dict(max_iterations=2,
                   _process_count=4, _total_budget_bytes=4096)
    if explicit:
        options["repair_memory"] = 64
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        return dict(available_bytes=0, process_count=4, share_bytes=0,
                    known=True, reason="test_empty_share")

    monkeypatch.setattr(_sinter_compiled._native_core, "memory_budget", snapshot)
    built = (SinterDecoder(ldpc.Vibe, method="full", **options) if ensemble
             else SinterDecoder(ldpc.BpLsdDecoder, **options))
    adapter = pickle.loads(pickle.dumps(built))
    assert not calls
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D1\nerror(0.1) D0 D1")
    compiled = adapter.compile_decoder_for_dem(dem=dem)
    assert compiled._decoder.repair_pool_budget_bytes == (64 if explicit else 1)
    assert compiled.memory_budget["share_bytes"] == (64 if explicit else 0)
    assert calls == ([] if explicit else [{"process_count": 4, "total_budget_bytes": 4096}])
    assert adapter.configuration()["_process_count"] == 4
    output = compiled.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.array([[0], [1]], dtype=np.uint8))
    np.testing.assert_array_equal(output, [[0], [1]])


@pytest.mark.parametrize("value", [0, -1, True, 2.5, 1 << 100])
def test_sinter_rejects_bad_process_count_in_parent(value):
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    with pytest.raises(ValueError, match="positive integer"):
        SinterDecoder(ldpc.BpLsdDecoder, max_iterations=2, _process_count=value)
