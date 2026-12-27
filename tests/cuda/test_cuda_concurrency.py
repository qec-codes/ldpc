"""The documented CUDA single-owner rule rejects overlap without a GIL wait."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import ldpc
import numpy as np
import pytest
from _helpers import packed_logical, builder_named  # noqa: E402

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build is disabled",
)


@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder",
                                 "EnsembleBpDecoder", "EnsembleBpLsdDecoder",
                                 "EnsembleBpOsdDecoder", "LsdDecoder", "OsdDecoder"))
@pytest.mark.parametrize("graphs", (False, True))
def test_same_owner_overlap_is_rejected_and_guard_recovers(name, graphs):
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(backend="cuda", channel_llrs=[1., 2., 3.],
                   logical_observables=[[1, 0, 1]], use_cuda_graph=graphs)
    standalone = name in ("LsdDecoder", "OsdDecoder")
    if not standalone:
        options["max_iterations"] = 3
    if name.startswith("Ensemble"):
        options["member_cutoff"] = "complete_round"
    decoder = builder_named(name)(h, **options)
    other = builder_named(name)(h, **options)
    target = np.array([[1, 0]], dtype=np.uint8)
    entered, release = Event(), Event()

    class PausedRows:
        # Nanobind's nested-vector caster requires a sequence; an iterable does
        # not do. Keep the pause inside conversion after guard acquisition.
        def __len__(self):
            return len(target)

        def __getitem__(self, index):
            return target.tolist()[index]

        def __iter__(self):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test input conversion was not released")
            return iter(target.tolist())

    def busy(call):
        with pytest.raises(RuntimeError, match="CUDA decoder is already in use"):
            call()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(decoder.batch_decode, PausedRows())
        try:
            assert entered.wait(10), "input converter did not enter the guarded call"
            for call in (lambda: decoder.decode(target[0]),
                         lambda: decoder.decode_correction(target[0]),
                         lambda: decoder.batch_decode(target),
                         lambda: decoder.batch_decode_correction(target),
                         lambda: packed_logical(decoder, np.array([[1]], dtype=np.uint8)),
                         lambda: decoder.update_llrs([1., 2., 3.]),
                         lambda: decoder.update_channel_probs([.1, .2, .3])):
                busy(call)
            for field in ("batch_posteriors", "batch_converged", "batch_satisfied",
                          "batch_selected_members", "iter", "graph_launches",
                          "graph_captures", "device_workspace_bytes", "pinned_workspace_bytes",
                          "bp_converged", "converged", "lsd_invocations", "osd_invocations"):
                # Unused repair counters are constant and need no engine access;
                # the standalone and BP-bearing kinds name the last outcome apart.
                if field == "lsd_invocations" and "Lsd" not in name:
                    continue
                if field == "osd_invocations" and "Osd" not in name:
                    continue
                if not hasattr(type(decoder), field):
                    continue
                busy(lambda: getattr(decoder, field))
            if standalone:
                busy(lambda: decoder.decode(target[0], llrs=[1., 2., 3.]))
                busy(lambda: decoder.decode_correction(target[0], llrs=[1., 2., 3.]))
            # The guard belongs to one decoder.
            other.batch_decode(target)
        finally:
            release.set()
        first = pending.result(timeout=10)
    second = decoder.batch_decode(target)
    assert isinstance(first, np.ndarray) and isinstance(second, np.ndarray)
    np.testing.assert_array_equal(first, second)
    with pytest.raises((ValueError, RuntimeError)):
        decoder.batch_decode(np.array([[2, 0]], dtype=np.uint8))
    decoder.update_llrs([1., 2., 3.])
    decoder.batch_decode(target)
