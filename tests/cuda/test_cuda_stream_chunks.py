"""Chunk refill must preserve the complete ordinary CUDA publication."""
import gc

import numpy as np
import pytest

from test_cuda_profiles import CASES, NAMES, H, L, S, make, pytestmark as pytestmark


@pytest.mark.parametrize("name,precision", CASES + [(name, "f64") for name in NAMES])
@pytest.mark.parametrize("graphs,posteriors", ((False, False), (False, True), (True, False), (True, True)))
def test_streamed_chunks_replay_and_own_complete_results(name, precision, graphs, posteriors):
    saved = _published(name, precision, graphs, posteriors)
    starts = [actual.ctypes.data for actual, _ in saved if actual.size]
    assert len(set(starts)) == len(starts)  # no call writes into the arrays of an earlier one
    gc.collect()  # both decoders are gone
    for actual, expected in saved:
        np.testing.assert_array_equal(actual, expected)


def _published(name, precision, graphs, posteriors):
    """Every array the streamed decoder returns, each with a copy taken at once; checks each call against the ordinary
    decoder's."""
    ordinary, streamed = [make(name, precision, chunk_shots=7,
        use_cuda_graph=graphs, stream_chunks=enabled, collect_posteriors=posteriors)
        for enabled in (False, True)]
    assert ordinary.stream_chunks is False and streamed.stream_chunks is True
    saved = []
    peak = None
    fields = ("batch_posteriors", "batch_converged", "batch_satisfied", "batch_selected_members")
    # First fill only slot 0, then activate slot 1 at unchanged capacity. Every
    # subsequent size exercises either graph-key changes, a tail or slot reuse.
    for count in (0, 1, 7, 14, 21, 37, 37, 8, 0, 1):
        rows = S[(np.arange(count) + count) % len(S)].copy()
        for logical in (False, True):
            method = "batch_decode" if logical else "batch_decode_correction"
            expected, expected_details = getattr(ordinary, method)(rows, details=True)
            actual, actual_details = getattr(streamed, method)(rows, details=True)
            np.testing.assert_array_equal(actual, expected)
            saved.append((actual, actual.copy()))
            for field in ("iterations", "converged", "selected_member", "route"):
                got, want = getattr(actual_details, field), getattr(expected_details, field)
                assert (got is None) == (want is None), field
                if want is not None:
                    np.testing.assert_array_equal(got, want, err_msg=field)
                    saved.append((got, got.copy()))
            for field in fields:
                np.testing.assert_array_equal(getattr(streamed, field), getattr(ordinary, field))
            assert streamed.osd_invocations == ordinary.osd_invocations
            assert streamed.lsd_invocations == ordinary.lsd_invocations
            if not logical:
                physical = actual.copy()
            proof = np.all(physical @ H.T % 2 == rows, axis=1)
            np.testing.assert_array_equal(actual_details.converged, proof)
            np.testing.assert_array_equal(streamed.batch_satisfied, proof)
            if logical:
                np.testing.assert_array_equal(actual, physical @ L.T % 2)
        if count == 37:
            size = (streamed.device_workspace_bytes, streamed.pinned_workspace_bytes)
            if peak is not None:
                assert size == peak
            peak = size
    # Only transport storage doubles: each transport slot holds as many device
    # as pinned bytes. Message, ensemble and repair workspaces retain the
    # ordinary cap and never grow with the number of host chunks. A BP+repair
    # pipeline's planned cross-chunk queue is sized for its call and follows
    # the transport depth, so its own bytes, priced by the execution record,
    # come off both sides first.
    def transport(owner, shots):
        fields = owner.execution_record(shots)["fields"]
        return (owner.device_workspace_bytes - int(fields.get("host_repair_staging_device_bytes", "0")),
                owner.pinned_workspace_bytes - int(fields.get("host_repair_staging_pinned_bytes", "0")))
    (ordinary_device, ordinary_pinned), (streamed_device, streamed_pinned) = (
        transport(ordinary, 37), transport(streamed, 37))
    assert streamed_pinned == 2 * ordinary_pinned
    assert streamed_device - ordinary_device == ordinary_pinned
    longer = np.tile(S, (50, 1))
    for owner in (ordinary, streamed):
        owner.batch_decode_correction(longer)
    (device, pinned), (streamed_device, streamed_pinned_after) = (
        transport(ordinary, len(longer)), transport(streamed, len(longer)))
    assert (pinned, streamed_pinned_after) == (ordinary_pinned, streamed_pinned)
    assert streamed_device - device == ordinary_pinned
    with pytest.raises((ValueError, RuntimeError), match="binary"):
        streamed.batch_decode_correction(np.full((8, H.shape[0]), 2, np.uint8))
    np.testing.assert_array_equal(streamed.batch_decode_correction(S), ordinary.batch_decode_correction(S))
    return saved


@pytest.mark.parametrize("width", (1, 67))
def test_streamed_logical_narrow_and_wide_shapes(width):
    logical = L[np.arange(width) % len(L)].copy()
    rows = np.tile(S, (4, 1))
    ordinary, streamed = [make("EnsembleBpLsdDecoder", chunk_shots=7,
        stream_chunks=enabled, logical_observables=logical) for enabled in (False, True)]
    for _ in range(2):
        actual = streamed.batch_decode(rows)
        np.testing.assert_array_equal(actual, ordinary.batch_decode(rows))
        assert actual.shape == (len(rows), width)
