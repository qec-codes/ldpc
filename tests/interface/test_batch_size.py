"""``ldpc.recommended.batch_size`` and ``SinterSampler``: the search for the batch, the shots it takes and their counts.

The search reads a clock. Here a stand-in decoder sets the clock by a rate that the test chooses, so the batch to find is
known and nothing is timed.
"""
from __future__ import annotations

import collections
import pickle
import types

import numpy as np
import pytest

import ldpc
from ldpc._recommend import batch_size as _search
from ldpc._recommend.batch_size import Climb
from ldpc.recommended import batch_size
from _circuits import circuit as packaged_circuit, surface_circuit
from _helpers import skip_without_cuda

stim = pytest.importorskip("stim")


class Timed:
    """Passes a batch to ``decode``, and a clock on by the time that ``rate(shots)`` shots a second take for it."""

    def __init__(self, rate, decode=lambda batch, **_: batch) -> None:
        self.rate, self.decode, self.now, self.batches = rate, decode, 0.0, []
        self.clock = types.SimpleNamespace(perf_counter=lambda: self.now, monotonic=lambda: self.now)

    def batch_decode(self, batch, **keywords):
        self.now += len(batch) / self.rate(len(batch))
        self.batches.append((batch, keywords))
        return self.decode(batch, **keywords)

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        """A decoder of Sinter that predicts no flip."""
        self.batch_decode(bit_packed_detection_event_data)
        return np.zeros((len(bit_packed_detection_event_data), 1), np.uint8)


def _climb(rate) -> Climb:
    climb = Climb(10)
    for _ in range(10_000):
        if climb.settled:
            return climb
        climb.record(climb.size / rate(climb.size))
    raise AssertionError("the search did not settle")


@pytest.mark.parametrize("rate,size", [
    # the rate grows up to a number of shots, as threads or a device fill up: the smallest batch at the full rate
    *((lambda shots, full=full: 1e5 * min(shots, full) / full, size)
      for full, size in ((16, 16), (100, 128), (1000, 1024), (30_000, 32_768))),
    (lambda shots: 1e5 * (0.5 if shots > 512 else shots / 512), 512),  # and falls beyond it
    # calls of 0.95, 2.6 and 192 seconds at 128 shots, where no smaller batch is much faster: a call takes a second at most
    (lambda shots: shots / (0.05 + 0.007 * shots), 128), (lambda shots: shots / (0.05 + 0.02 * shots), 32),
    (lambda shots: 1 / 1.5, 1)])
def test_the_search_finds_the_smallest_batch_at_the_full_rate(rate, size) -> None:
    assert _climb(rate).size == size


def test_the_syndromes_of_a_batch_stay_in_memory() -> None:
    assert Climb(1 << 28)._largest == 128


@pytest.mark.parametrize("form", ["circuit", "rows"])
def test_batch_size_measures_the_calls_of_a_decoder(monkeypatch, form: str) -> None:
    circuit = surface_circuit()
    timed = Timed(lambda shots: 1e5 * min(shots, 1000) / 1000, ldpc.Vibe(circuit).batch_decode)
    monkeypatch.setattr(_search, "time", timed.clock)
    few = circuit.compile_detector_sampler(seed=5).sample(50)
    found = batch_size(timed, circuit if form == "circuit" else few, num_threads=1)
    assert found.shots == 1024 and found.shots_per_second == found.measured[1024] == pytest.approx(1e5)
    assert list(found.measured) == [128 << step for step in range(len(found.measured))]
    assert all(keywords == {"num_threads": 1} for _, keywords in timed.batches)
    drawn = np.concatenate([batch for batch, _ in timed.batches])
    if form == "rows":  # a few syndromes repeat in their order
        np.testing.assert_array_equal(drawn, np.resize(few, drawn.shape))
    else:
        assert len(np.unique(drawn, axis=0)) > 50
        assert batch_size(timed, circuit, bit_packed=True).shots == 1024
        assert timed.batches[-1][0].shape[1] == (circuit.num_detectors + 7) // 8


@pytest.mark.parametrize("shots, start", [(np.zeros((0, 4), np.uint8), 128), (np.zeros(4, np.uint8), 128),
                                          (np.zeros((2, 4), np.uint8), 0), (np.zeros((2, 4), np.uint8), 1.5)])
def test_batch_size_refuses_what_it_cannot_measure(shots, start) -> None:
    with pytest.raises(ValueError):
        batch_size(None, shots, start=start)


# ``SinterSampler`` -----------------------------------------------------------------------------------------------------


@pytest.fixture
def sampler_module(monkeypatch):
    """``ldpc._sinter.sampler`` where no process has the device yet."""
    pytest.importorskip("sinter")
    from ldpc._sinter import sampler

    monkeypatch.setattr(sampler, "_device", None)
    return sampler


def _task(circuit, **masks):
    import sinter

    return sinter.Task(circuit=circuit, detector_error_model=circuit.detector_error_model(),
                       **{key: np.array([mask], np.uint8) for key, mask in masks.items()})


def test_the_sampler_counts_shots_as_sinter_does(sampler_module, monkeypatch) -> None:
    """One detector and one observable, each flipped in half of the shots, and a decoder that predicts no flip."""
    timed = Timed(lambda shots: 1e5 * min(shots, 1000) / 1000)
    monkeypatch.setattr(sampler_module, "time", timed.clock)
    circuit = stim.Circuit("X_ERROR(0.5) 0 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    plain = sampler_module._Sampling(_task(circuit), timed, False)
    first = plain.sample(10_000)
    assert first.shots == 128 and first.discards == 0 and 0 < first.errors < 128 and not first.custom_counts
    while not plain._climb.settled:  # Sinter's offer bounds a call, and only a call of the search's size counts
        assert plain.sample(100).shots == 100
        plain.sample(1 << 40)
    assert plain.sample(1 << 40).shots == 1024 and 100 not in plain._climb.rates
    detector = sampler_module._Sampling(_task(circuit, postselection_mask=1), timed, True).sample(100)
    assert detector.shots == 100 and 0 < detector.discards < 100 and 0 < detector.errors <= 100 - detector.discards
    assert detector.custom_counts == collections.Counter(cuda_shots=100, cuda_errors=detector.errors)
    flips = sampler_module._Sampling(_task(circuit, postselected_observables_mask=1), timed, False).sample(100)
    assert flips.errors == 0 and 0 < flips.discards < 100


def test_a_collection_with_the_sampler_agrees_with_the_decoder() -> None:
    sinter = pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder, SinterSampler, sinter_decoders

    task, rates = _task(surface_circuit(p=0.02)), []
    for adapter in (SinterDecoder, SinterSampler):
        stats, = sinter.collect(num_workers=2, tasks=[task], decoders=["ldpc_vibe"], max_shots=10_000,
                                custom_decoders=sinter_decoders(adapter(ldpc.Vibe)))
        assert stats.shots >= 10_000 and stats.errors > 100
        rates.append((stats.errors, stats.shots))
    (a, n), (b, m) = rates
    assert abs(a / n - b / m) < 5 * np.sqrt((a + b) / min(n, m) ** 2)


def test_the_sampler_has_the_name_and_the_record_of_the_decoder(sampler_module) -> None:
    from ldpc.sinter_decoder import SinterDecoder, SinterSampler, sinter_decoders

    sampler = SinterSampler(ldpc.Vibe, ensemble_size=2, num_threads=3)
    assert (sampler.name, sampler.decoder_class) == ("ldpc_vibe", "Vibe")
    assert sampler.configuration() == SinterDecoder(ldpc.Vibe, ensemble_size=2, num_threads=3).configuration()
    assert pickle.loads(pickle.dumps(sampler)).configuration() == sampler.configuration()
    registry = sinter_decoders(aliases={"both": sampler, "cpu": SinterDecoder(ldpc.Vibe)})
    assert registry["both"].configuration()["decoder"] == registry["cpu"].configuration()["decoder"]


def test_one_worker_takes_the_device_unless_a_keyword_or_the_machine_keeps_it_from_there(sampler_module, monkeypatch, tmp_path) -> None:
    from ldpc.sinter_decoder import SinterSampler

    monkeypatch.setattr(sampler_module, "_cuda_built", lambda: True)
    sampler = SinterSampler(ldpc.Vibe)
    assert sampler._cuda is not None
    assert SinterSampler(ldpc.Vibe, backend="scalar")._cuda is None  # a named backend takes every worker
    assert SinterSampler(ldpc.Vibe, method="full", _merge_duplicate_mechanisms=True)._cuda is None  # the CPU's alone

    class Refusing:
        def compile_decoder_for_dem(self, *, dem):
            raise TypeError("a keyword CUDA does not take")

    sampler._cuda = Refusing()
    for taken in (False, True):
        monkeypatch.setattr(sampler_module, "_take_device", lambda: taken)
        assert not sampler.compiled_sampler_for_task(_task(surface_circuit())).sample(64).custom_counts
    monkeypatch.undo()
    monkeypatch.setattr(sampler_module, "_device", None)
    monkeypatch.setattr(sampler_module.tempfile, "gettempdir", lambda: str(tmp_path / "missing"))
    assert not sampler_module._take_device()


def test_one_collection_uses_the_cpu_and_the_device() -> None:
    sinter = pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterSampler

    skip_without_cuda()
    task = _task(packaged_circuit("superdense_uniform_d3_p3e-3"))
    device, = sinter.collect(num_workers=1, tasks=[task], decoders=["d"], max_shots=100_000,
                             custom_decoders={"d": SinterSampler(ldpc.Vibe, backend="cuda")})
    assert device.custom_counts["cuda_shots"] == device.shots and device.custom_counts["cuda_errors"] == device.errors
    both, = sinter.collect(num_workers=3, tasks=[task], decoders=["d"], max_shots=20_000_000,
                           custom_decoders={"d": SinterSampler(ldpc.Vibe)})
    shots, errors = both.custom_counts["cuda_shots"], both.custom_counts["cuda_errors"]
    assert 0 < shots < both.shots and 0 < errors < both.errors
    rest, wrong = both.shots - shots, both.errors - errors
    assert abs(errors / shots - wrong / rest) < 5 * np.sqrt(errors / shots ** 2 + wrong / rest ** 2)
