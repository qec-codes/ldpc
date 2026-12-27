"""Bounded local algebra remains execution-only through Python's flat boundary."""
import numpy as np
import pytest
import ldpc
import ldpc._decoders.plan_options
from _helpers import (  # noqa: E402
    builder_named, decoder_named, DecodingPlan, ExecutionProfile, packed_logical, rows_and_flags)

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


def equal(actual, expected):
    if isinstance(actual, tuple):
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("family,precision", [
    (family, precision) for family in ("LsdDecoder", "BpLsdDecoder", "EnsembleBpLsdDecoder")
    for precision in ("f32", "f64", "i8", "i16")
    if family != "LsdDecoder" or precision in ("f32", "f64")])
@pytest.mark.parametrize("rows,pool", [(0, 1), (1, 3), (2, 3)])
def test_arena_readback_growth_packed_and_metadata(family, precision, rows, pool):
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(channel_llrs=[1., 2., 3.], logical_observables=[[1, 0, 1]],
                   backend="cuda", precision=precision, use_cuda_graph=True,
                   chunk_shots=7, stream_chunks=True, collect_posteriors=False)
    if precision == "i8":
        options["fractional_bits"] = 2
    if family != "LsdDecoder":
        options.update(max_iterations=1, schedule="SerialHorizontalCheckwise",
                       min_sum_normalization=.001)
    if family.startswith("Ensemble"):
        options["member_cutoff"] = "complete_round"
    ctor = builder_named(family)
    dense = ctor(h, **options)
    compact = ctor(h, lsd_local_columns=1, lsd_local_rows=rows, lsd_overflow_slots=pool, **options)
    assert (compact.lsd_local_columns, compact.lsd_local_rows, compact.lsd_overflow_slots) == (1, rows, pool)
    assert (dense.lsd_local_columns, dense.lsd_local_rows, dense.lsd_overflow_slots) == (0, 0, 1)
    assert compact.inference_record == dense.inference_record
    for name, value in (("lsd_local_columns", 1), ("lsd_local_rows", rows), ("lsd_overflow_slots", pool)):
        assert compact.execution_record(19)["fields"][name] == str(value)
    targets = np.tile(np.array([[1, 1], [0, 0], [0, 1], [1, 0]], dtype=np.uint8), (6, 1))
    for count in (1, 19, 3, 0, 24, 19):
        part = targets[:count]
        (got, got_details), (want, want_details) = (compact.batch_decode(part, details=True),
                                                    dense.batch_decode(part, details=True))
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got_details.converged, want_details.converged)
        if want_details.iterations is not None:
            np.testing.assert_array_equal(got_details.iterations, want_details.iterations)
        packed = np.packbits(part, axis=1, bitorder="little")
        np.testing.assert_array_equal(packed_logical(compact, packed), packed_logical(dense, packed))


@pytest.mark.parametrize("options,reason", [
    ({"_lsd_local_columns": 4}, "lsd_local_columns"),
    ({"_lsd_local_rows": 1}, "lsd_local_rows"),
    ({"_lsd_local_columns": 1, "_lsd_local_rows": 3}, "lsd_local_rows"),
    ({"_lsd_local_columns": 1, "_lsd_overflow_slots": 0}, "lsd_overflow_slots"),
    ({"_lsd_overflow_slots": 2}, "lsd_overflow_slots"),
    ({"_lsd_local_columns": 1, "repair_memory": 1}, "repair_memory"),
])
def test_invalid_arena_admission_is_named(options, reason):
    with pytest.raises(ValueError, match=reason):
        ldpc.LsdDecoder([[1, 1, 0], [0, 1, 1]], backend="cuda", **options)


def test_compiled_plan_keeps_compact_storage_out_of_inference():
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    plan = DecodingPlan("vibe", options={"max_iterations": 1, "ensemble_size": 2, "member_cutoff": "complete_round"},
                        repair=ldpc._decoders.plan_options.RepairOptions("lsd"))
    common = dict(backend="cuda", options={"chunk_shots": 7, "use_cuda_graph": True})
    a = plan.compile(h, channel_llrs=[1., 2., 3.], execution=ExecutionProfile(**common))
    common["options"].update(lsd_local_columns=1, lsd_local_rows=1, lsd_overflow_slots=3)
    b = plan.compile(h, channel_llrs=[1., 2., 3.], execution=ExecutionProfile(**common))
    records = [compiled.explain(3) for compiled in (a, b)]
    assert records[0]["inference_record"] == records[1]["inference_record"]
    fields = [record["execution_record"]["fields"] for record in records]
    assert [tuple(field[name] for name in ("lsd_local_columns", "lsd_local_rows", "lsd_overflow_slots"))
            for field in fields] == [("0", "0", "1"), ("1", "1", "3")]
    targets = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.uint8)
    equal(rows_and_flags(a.batch_decode(targets, details=True)), rows_and_flags(b.batch_decode(targets, details=True)))


@pytest.mark.parametrize("family", ["LsdDecoder", "BpLsdDecoder", "EnsembleBpLsdDecoder"])
def test_small_cluster_enumeration_accepts_zero_and_refuses_nonzero(family):
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(channel_llrs=[1., 2., 3.], backend="cuda")
    if family != "LsdDecoder":
        options.update(max_iterations=1)
    ctor = decoder_named(family)
    assert ctor(h, _small_cluster_enum_max_bits=0, **options)._small_cluster_enum_max_bits == 0
    with pytest.raises(ValueError, match="small_cluster_enum_max_bits runs on the CPU only; 0 \\(the default\\) is accepted"):
        ctor(h, _small_cluster_enum_max_bits=4, **options)
