"""A CUDA status other code leaves on the thread is not reported by the next healthy call.

A refused ``cudaMalloc`` made through the CUDA runtime by other code (what a recoverable out-of-memory in
another library on the same runtime leaves behind) sets the thread's last-error slot. Every entry point below
was built, warmed and checked first; after the refusal its next call publishes the same bytes, raises nothing,
and leaves the slot empty. An open live window session survives it.
"""
import ctypes as ct

import numpy as np
import pytest

import ldpc
from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan
from _helpers import EnsembleBpDecoder

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


@pytest.fixture(scope="module")
def runtime():
    for name in ("libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ct.CDLL(name)
            break
        except OSError:
            pass
    else:
        pytest.skip("CUDA runtime unavailable")
    lib.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
    lib.cudaMalloc.restype = lib.cudaPeekAtLastError.restype = lib.cudaGetLastError.restype = ct.c_int
    return lib


def _problem():
    rng = np.random.default_rng(1)
    h = np.zeros((30, 60), np.uint8)
    for j in range(60):
        h[rng.choice(30, 3, replace=False), j] = 1
    p = np.full(60, 0.03)
    s = ((rng.random((40, 60)) < 0.03).astype(np.uint8) @ h.T % 2).astype(np.uint8)
    return h, p, s


def _rows(result):
    return np.asarray(result).copy()


def _batch():
    h, p, s = _problem()
    d = ldpc.BpLsdDecoder(h, channel_probs=p, backend="cuda", max_iterations=5)
    return lambda: _rows(d.batch_decode(s))


def _single():
    h, p, s = _problem()
    d = ldpc.BpLsdDecoder(h, channel_probs=p, backend="cuda", max_iterations=5)
    return lambda: np.asarray(d.decode(s[3])).copy()


def _construct():
    h, p, s = _problem()
    return lambda: _rows(ldpc.BpLsdDecoder(h, channel_probs=p, backend="cuda", max_iterations=5).batch_decode(s))


def _ensemble():
    h, p, s = _problem()
    d = EnsembleBpDecoder(h, channel_probs=p, backend="cuda", max_iterations=5, ensemble_size=2,
                          member_cutoff="complete_round")
    return lambda: _rows(d.batch_decode(s))


def _window_problem():
    rng = np.random.default_rng(2)
    rounds, per = 8, 4
    cols = []
    for r in range(rounds):
        for _ in range(3 * per):
            col = np.zeros(rounds * per, np.uint8)
            rows = list(rng.choice(np.arange(r * per, (r + 1) * per), size=2, replace=False))
            if r + 1 < rounds:
                rows.append(int(rng.integers((r + 1) * per, (r + 2) * per)))
            col[rows] = 1
            cols.append(col)
    h = np.stack(cols, axis=1)
    s = ((rng.random((6, h.shape[1])) < 0.03).astype(np.uint8) @ h.T % 2).astype(np.uint8)
    plan = _SlidingWindowPlan(h, np.repeat(np.arange(rounds), per).astype(np.int32), window=3)
    inner = lambda pcm, prior: ldpc.BpLsdDecoder(pcm, channel_probs=prior, backend="cuda", max_iterations=5)
    return SlidingWindowDecoder(plan, inner, channel_probs=np.full(h.shape[1], 0.03)), s, h.shape[1]


def _window_batch():
    d, s, _ = _window_problem()
    return lambda: d.batch_decode(s).copy()


def _live_window():
    d, s, bits = _window_problem()
    session = d.start_stream(len(s))

    def call():   # each call ends by opening the session the next call runs, so it is open across the refusal
        nonlocal session
        out = np.zeros((len(s), bits), np.uint8)
        while True:
            if session.decode_ready():
                block = session.pop_committed()
                out[:, block["columns"]] = block["corrections"]
                continue
            if session.next_round is None:
                break
            session.push_round(session.next_round, s[:, session.next_rows])
        session.finish()
        session.close()
        session = d.start_stream(len(s))
        return out
    return call


def _sector():
    stim = pytest.importorskip("stim")
    from ldpc.sector import SectorModel
    from _helpers import SectorDecoder
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                               after_clifford_depolarization=0.006)
    model = SectorModel.from_dem(c.detector_error_model(decompose_errors=False))
    rows = c.compile_detector_sampler(seed=1).sample(40).astype(np.uint8)
    d = SectorDecoder(model, backend="cuda")
    return lambda: d.batch_decode_correction(rows).copy()


ENTRIES = dict(batch_decode=_batch, single_decode=_single, construct_and_decode=_construct,
               ensemble_batch=_ensemble, window_batch=_window_batch,
               open_live_window_session=_live_window, sector_batch=_sector)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_foreign_refused_request_is_not_the_next_call_s_failure(runtime, entry):
    runtime.cudaGetLastError()
    call = ENTRIES[entry]()
    expected = call()
    assert runtime.cudaPeekAtLastError() == 0
    pointer = ct.c_void_p()
    assert runtime.cudaMalloc(ct.byref(pointer), 1 << 46) == 2  # 64 TiB: refused at once
    assert runtime.cudaPeekAtLastError() == 2
    np.testing.assert_array_equal(call(), expected)
    assert runtime.cudaPeekAtLastError() == 0
    np.testing.assert_array_equal(call(), expected)
