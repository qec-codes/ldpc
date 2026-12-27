"""The one default BP schedule and its named refusal.

With no schedule named, every BP-bearing owner resolves
``SerialHorizontalCheckwise`` from the one C++ constant ``kDefaultBpSchedule``,
whatever the precision or repair. ``ProductSumProbabilityRatios`` runs
only on the flooding schedules, so it needs a named schedule and is refused
by name without one.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import ldpc
from ldpc import _core
from ldpc._decoders import capabilities
from _circuits import sampled_problem
from _helpers import decoder_named, hamming74_pcm, owner_plan


_DEFAULT = "SerialHorizontalCheckwise"
_FLOOD = "SingleScanFlooding"
_RATIOS = ldpc.BpCheckUpdate.ProductSumProbabilityRatios
_OWNERS = ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder")
_PRECISIONS = ("f32", "f64", "i16", "i8")


def _problem():
    return sampled_problem("surface_uniform_d5_x_p1e-3")[:2]


def _hamming():
    return hamming74_pcm(), [0.05] * 7


def _name(schedule) -> str:
    return str(schedule).split(".")[-1]


# --- every owner resolves the one default -----------------------------


@pytest.mark.parametrize("precision", _PRECISIONS)
@pytest.mark.parametrize("owner", _OWNERS)
def test_central_classes_resolve_the_default(owner, precision):
    pcm, probs = _hamming()
    decoder = decoder_named(owner)(pcm, channel_probs=probs, max_iterations=4,
                                   precision=precision)
    assert decoder.explain(1, "single")["schedule"] == _DEFAULT
    if hasattr(decoder, "schedule"):
        assert _name(decoder.schedule) == _DEFAULT


def test_native_classes_and_registry_rows_carry_the_default():
    pcm, probs = _hamming()
    for name in ("_BpDecoderF32", "_BpDecoderF64"):
        decoder = getattr(_core, name)(pcm=pcm, channel_probs=probs, max_iterations=4)
        assert _name(decoder.schedule) == _DEFAULT
    rows = [row for row in _core._decoder_specs() if row.get("available", True)]
    assert rows and {row["default_schedule"] for row in rows} == {_DEFAULT}
    parsed = capabilities.available_decoder_capabilities(_core)
    assert {row.default_schedule for row in parsed} == {_DEFAULT}


@pytest.mark.parametrize("precision", _PRECISIONS)
@pytest.mark.parametrize("family", ("bp", "bp_lsd", "bp_osd"))
def test_plan_families_resolve_the_default(family, precision):
    pcm, probs = _hamming()
    compiled = owner_plan(family, precision, options=dict(max_iterations=3)).compile(
        pcm, channel_probs=np.asarray(probs))
    readback = compiled.explain(8)
    assert readback["inference"]["resolved_schedule"] == _DEFAULT
    assert readback["executors"][0]["schedule"] == _DEFAULT


# --- ProbabilityRatios needs a named schedule --------------------------------


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("owner", _OWNERS)
def test_probability_ratios_without_a_schedule_is_refused_by_name(owner, precision):
    pcm, probs = _hamming()
    cls = decoder_named(owner)
    with pytest.raises(Exception, match=_FLOOD) as refused:
        cls(pcm, channel_probs=probs, max_iterations=4, precision=precision,
            check_update=_RATIOS)
    assert "ProductSumProbabilityRatios runs on the flooding schedules only" in str(refused.value)
    named = cls(pcm, channel_probs=probs, max_iterations=4, precision=precision,
                check_update=_RATIOS, schedule=ldpc.BpSchedule.SingleScanFlooding)
    assert named.explain(1, "single")["schedule"] == _FLOOD


# --- the default takes the AVX2 edge route at batch one ----------------------


def test_f32_batch_one_default_takes_the_edge_object():
    if os.environ.get("LDPC_SIMD_BACKEND", "").lower() == "scalar":
        pytest.skip("scalar cap: the batch-one edge object is capped off")
    if ldpc.simd_backend() not in ("avx2", "avx512"):
        pytest.skip("no x86 vector process: the edge object is AVX2")
    pcm, probs = _problem()
    decoder = ldpc.BpDecoder(pcm, channel_probs=probs.tolist(), max_iterations=20,
                              precision="f32")
    assert decoder.explain(1, "single")["effective_executor"] == "horizontal_edge_avx2"


# --- runtime docstrings -------------------------------------------------------


@pytest.mark.parametrize("owner", _OWNERS)
def test_runtime_docstrings_central_classes(owner):
    doc = decoder_named(owner).__doc__
    assert f"``'{_DEFAULT}'``, default" in " ".join(doc.split())
    assert doc.count(f"``'{_FLOOD}'``") == 1  # named among the schedules, never as the default
