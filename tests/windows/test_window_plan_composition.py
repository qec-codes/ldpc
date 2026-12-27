"""Quantised local trajectories retain their graph, cold window state and proof."""
from dataclasses import replace

import numpy as np
import pytest

from ldpc._decoders.repair import from_sector_keywords
from _helpers import DecodingPlan, ExecutionProfile, WindowOptions
from ldpc.schedules import AxisScheduleSpec
from ldpc.utils import colouring
from test_sector_window_ensembles import problem, project


FORMATS = [("f32", None), ("f64", None)] + [
    (precision, fraction)
    for precision, fractions in (("i8", range(4)), ("i16", range(5, 9)))
    for fraction in fractions
]
CASES = [(precision, fraction, axis, "lsd" if index % 2 else None)
         for index, (precision, fraction) in enumerate(FORMATS)
         for axis in ("horizontal", "vertical")]


def compile_or_refuse(plan, model, rounds, *, backend="auto", threads=1):
    return plan.compile(model, detector_rounds=rounds,
                        execution=ExecutionProfile(backend, threads))


@pytest.mark.parametrize("precision,fraction,axis,repair", CASES)
def test_quantised_sector_passing_windows_reset_and_preserve_original_proof(precision, fraction, axis, repair):
    model, rounds, samples = problem()
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=5, iterations_per_pass=[2, 2, 1, 2, 1], ensemble_size=3,
        fractional_bits=fraction, axes=axis, layered=True,
        warm=True, interface_rule="minsum",
        stop_at_first_valid=False, stop_at_first_valid_path=False), precision=precision,
            repair=from_sector_keywords(repair=repair), window=WindowOptions(2, chunk_shots=3))
    reference = compile_or_refuse(plan, model, rounds, backend="scalar")
    expected, good = reference.batch_decode_correction(samples, details=True)
    good = good.converged
    check, logical = project(model, expected)
    np.testing.assert_array_equal(good, np.all(check == samples, axis=1))
    actual = compile_or_refuse(plan, model, rounds, threads=2)
    original = samples.copy()
    # Alternate target shape and order, including an impossible target. A
    # previous path/window's publication must not become a fresh prior.
    for selected in ([2, 1, 0], [3], [0, 1, 2, 3], [1, 1]):
        output, status = actual.batch_decode_correction(samples[selected], details=True)
        status = status.converged
        np.testing.assert_array_equal(output, expected[selected])
        np.testing.assert_array_equal(status, good[selected])
        projected, proof = actual.batch_decode(samples[selected], details=True)
        proof = proof.converged
        np.testing.assert_array_equal(projected, logical[selected])
        np.testing.assert_array_equal(proof, good[selected])
    np.testing.assert_array_equal(samples, original)
    for index, inner in enumerate(actual._decoder._inners):
        assert inner.precision == precision and inner.fractional_bits == fraction
        assert actual.pass_plan(0, window=index) == inner.pass_plan(0)
    full = compile_or_refuse(replace(plan, window=WindowOptions(3)), model, rounds)
    direct = replace(plan, window=None).compile(model,
        execution=ExecutionProfile("auto", 1))
    np.testing.assert_array_equal(full.batch_decode_correction(samples), direct.batch_decode_correction(samples))


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_colouring_uses_each_rewritten_window_graph(axis):
    model, rounds, _ = problem()
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[2, 3, 1], ensemble_size=3, axes=axis,
        layered=True, _layered_colouring="WeightAscending"),
        window=WindowOptions(2))
    compiled = compile_or_refuse(plan, model, rounds)
    assert compiled._decoder.plan.window_count > 1
    for window, inner in zip(compiled._decoder.plan.windows, compiled._decoder._inners):
        assert inner.model.detector_count == len(window["rows"])
        for sector in (0, 1):
            matrix = inner.model._sector_matrix(sector, rewritten=True, format="pcm")
            dense = inner.model.sector_matrix(sector, rewritten=True, dense=True)
            support = dense if axis == "horizontal" else dense.T
            groups = colouring(matrix, axis=axis, strategy="WeightAscending")
            assert sorted(node for group in groups for node in group) == list(range(len(support)))
            for group in groups:
                assert np.all(support[list(group)].sum(axis=0) <= 1)
            group_for = {node: group for group in groups for node in group}
            for path in range(3):
                order = inner.path_order(path, sector)
                assert sorted(order) == list(range(len(support)))
                # Native layered paths permute complete canonical blocks.
                # A same-sized parent colouring can still be a permutation,
                # so verify each executed block belongs to this local graph.
                cursor = 0
                while cursor < len(order):
                    group = group_for[order[cursor]]
                    assert tuple(order[cursor:cursor + len(group)]) == tuple(group)
                    cursor += len(group)
                # Every executed order is checked against the exact local
                # incidence: a parent graph of the same size does not pass.
                for wave in AxisScheduleSpec(matrix, axis=axis, order=order).waves:
                    assert np.all(support[list(wave)].sum(axis=0) <= 1)


@pytest.mark.parametrize("repair,fallback,key", [
    ("lsd", "none", "lsd_invocations"),
    ("osd", "none", "osd_invocations"),
    ("lsd", "full_lsd", "lsd_invocations"),
    ("osd", "full_osd", "osd_invocations"),
])
def test_window_repair_totals_cover_sector_passing_and_every_chunk(repair, fallback, key):
    model, rounds, samples = problem()
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", fractional_bits=6,
        passes=5, iterations_per_pass=[2, 2, 1, 2, 1], ensemble_size=3,
        stop_at_first_valid=False, stop_at_first_valid_path=False), precision="i16",
            repair=from_sector_keywords(repair=repair, _fallback=fallback), window=WindowOptions(2, chunk_shots=3))
    actual = compile_or_refuse(plan, model, rounds)
    reference = compile_or_refuse(plan, model, rounds)
    targets = samples[[2, 1, 2, 3, 2, 1, 2, 0]]
    expected = 0
    for begin in range(0, len(targets), 3):
        reference.batch_decode_correction(targets[begin:begin + 3])
        # Each owner ran exactly once in this reference call. Its native census
        # includes every path solve and the separate full fallback.
        expected += sum(owner.counters["sector_repairs"] + owner.counters["full_fallbacks"]
                        for owner in reference._decoder._inners)
    assert expected > 0
    actual.batch_decode_correction(targets)
    totals = actual.diagnostics["window_repair_invocations"]
    assert totals[key] == expected
    assert totals[{"lsd_invocations", "osd_invocations"}.difference({key}).pop()] == 0
    actual.batch_decode_correction(samples[[0]])
    assert actual.diagnostics["window_repair_invocations"] == {
        "lsd_invocations": 0, "osd_invocations": 0}
    actual.batch_decode_correction(targets[:0])
    assert actual.diagnostics["window_repair_invocations"] == {
        "lsd_invocations": 0, "osd_invocations": 0}
