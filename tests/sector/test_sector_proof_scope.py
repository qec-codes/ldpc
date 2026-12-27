"""A window that proves the logical sector reads the whole model at its construction and does not keep it.

What the decoder answers afterwards, its rows, its explanation and its integer reports, is what a decoder beside a live
model answers. ``tests/cpp/sector_proof_scope.cpp`` holds the native decoders to the same.
"""

import copy
import gc
import re
import weakref

import numpy as np
import pytest

from ldpc import _core
from ldpc._decoders import quantization
from ldpc.window import detector_rounds_from_coordinates, SlidingWindowDecoder
from _helpers import DecodingPlan, ExecutionProfile, rows_and_flags, SectorDecoder, skip_without_cuda, WindowOptions
from test_sector_proof import memory, REFUSAL

OPTIONS = dict(proof="logical_sector", passes=3, ensemble_size=4, iterations_per_pass=[1, 2, 1], layered=True, interface_rule="minsum",
               stop_at_first_valid_path=False)


def build(kind, backend, options):
    """The model, a decoder of windows of two rounds, the sliding window in it and the integer problems of its windows."""
    circuit, whole, shots = memory(96)
    rounds, options = detector_rounds_from_coordinates(circuit, time_coordinate=2), {**OPTIONS, **options}
    with quantization.suppressed(), quantization.collecting() as outcomes:
        if kind == "plan":
            owner = DecodingPlan("vibe", precision=options.pop("precision"), options={**options, "method": "sector_passing"},
                                 window=WindowOptions(2)).compile(whole, detector_rounds=rounds,
                                                                 execution=ExecutionProfile(backend=backend, num_threads=1))
            window, outcomes = owner._decoder, owner._quantization_warning._outcomes if owner._quantization_warning else []
        else:
            window = owner = SlidingWindowDecoder._from_sector(whole, rounds, window=2, backend=backend, **options,
                                                               **({"inner_chunk_shots": 8} if backend == "cuda" else {}))
    problems = [(inner, item._problem) for inner in window._inners for item in outcomes if item.owner_id == id(inner) and item._problem]
    return whole, shots, owner, window, problems


def outcome(call):
    """A value of its own, or the sentence of the refusal."""
    try:
        return copy.deepcopy(call())
    except ValueError as error:
        return str(error)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
@pytest.mark.parametrize("kind", ["window", "plan"])
@pytest.mark.parametrize("options", [
    dict(precision="f32"), dict(precision="i16"), dict(precision="i16", interface_rule="exact"), dict(precision="i8", fractional_bits="auto"),
    dict(precision="i8", min_sum_offset=0.1, fractional_bits=3), dict(precision=["i16", "i8", "f32", "f32"])], ids=str)
def test_a_window_answers_without_the_model_that_it_was_built_on(backend, kind, options):
    skip_without_cuda(backend)

    def answers(shots, owner, window, reports):
        """The explanation comes before the first call, and the last batch is long enough for more workers to repair."""
        rows = [explanation := copy.deepcopy(owner.explain() if kind == "plan" else window._inners[0].explain())]
        rows += [[outcome(lambda: report(count)) for count in counts] for report in reports]
        rows += [rows_and_flags(window.batch_decode(given, num_threads=threads, details=True))
                 for given, threads in ((shots, 1), (np.tile(shots, (16, 1)), 1 if backend == "cuda" else 4))]
        assert "window_proof_model" not in str(explanation)
        return rows

    # Beside the live model the native reports take the certificate itself.
    whole, shots, owner, window, problems = build(kind, backend, options)
    # The native reporter knows the counts that a mixed decoder runs from the decoder alone.
    counts = [count for count in range(10) if isinstance(options["precision"], str) or all(count not in p._reports for _, p in problems)]
    want = answers(shots, owner, window, [
        lambda count, inner=inner, problem=problem: _core._sector_quantization_report(inner.model.native, dtype=problem.dtype, **{
            **problem.keywords, "proof": "logical_sector", "window_proof_model": whole.native, "message_frac_bits": count})
        for inner, problem in problems])
    # A CUDA decoder reports on no paths of several precisions.
    without = options["precision"] == "f32" or backend == "cuda" and isinstance(options["precision"], list)
    assert without == (not problems) and len(counts) > 5
    model, shots, owner, window, problems = build(kind, backend, options)
    alive = weakref.ref(model.native)
    assert alive() is not None
    del model
    gc.collect()
    assert alive() is None
    got = answers(shots, owner, window, [problem.report_at for _, problem in problems])
    assert got[:-2] == want[:-2]
    for (rows, flags), (expected, proven) in zip(got[-2:], want[-2:]):
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(flags, proven)
    gc.collect()
    assert alive() is None


@pytest.mark.parametrize("backend", ["auto", "cuda"])
@pytest.mark.parametrize("precision", ["f32", "f64", "i8"])
def test_the_options_of_a_windows_decoder_build_another_beside_the_whole_model_alone(backend, precision):
    skip_without_cuda(backend)
    whole, _, _, window, _ = build("window", backend, dict(precision=precision))
    inner, equal = window._inners[0], memory(96)[1]
    options = inner.explain()["options"]
    for call in (SectorDecoder, SectorDecoder._validate_preparation):
        with pytest.raises(ValueError, match="^" + re.escape(REFUSAL) + "$"):
            call(inner.model, **options)
        for model in (whole, equal):
            call(inner.model, **options, _window_proof_model=model.native)
    with pytest.raises((TypeError, ValueError, RuntimeError), match="window_proof_model|SectorModel|bad_cast"):
        SectorDecoder(inner.model, **options, _window_proof_model=1)
