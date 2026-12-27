"""Every constructor keyword of the ensemble classes is read back by a property, and the guide's counters exist.

``test_ensemble_refusals.py`` holds the combinations that are refused and ``test_ensemble_routes.py`` what the accepted ones
publish.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ldpc
from _helpers import (
    at_precision, ensemble_native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, fixed_degree_matrix,
    is_unavailable_isa_refusal, native_class)

HORIZONTAL, VERTICAL = ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits
CHECK = ensemble_native.SerialEnsembleConvergenceCheck
CLASSES = {"bp": EnsembleBpDecoder, "bp_lsd": EnsembleBpLsdDecoder, "bp_osd": EnsembleBpOsdDecoder}
PCM = fixed_degree_matrix(60, 120, 6, seed=20260816)
PROBLEM = dict(problem=PCM, channel_probs=0.05)

every_class = pytest.mark.parametrize("pipeline", CLASSES)
both_widths = pytest.mark.parametrize("dtype", ("f32", "f64"))


@pytest.mark.parametrize("axes", ([HORIZONTAL], [VERTICAL], [HORIZONTAL, VERTICAL] * 2),
                         ids=("horizontal", "vertical", "both"))
def test_a_check_at_every_layer_stops_inside_a_round(axes) -> None:
    errors = np.random.default_rng(1).random((24, PCM.shape[1])) < 0.04
    early = {}
    for check in (CHECK.RoundBoundary, CHECK.EveryLayer):
        decoder = EnsembleBpDecoder(**PROBLEM, ensemble_size=4, axes=axes, max_iterations=4, convergence_check=check,
                                    collect_statistics=True)
        decoder.batch_decode((errors @ PCM.T % 2).astype(np.uint8), num_threads=1)
        early[check] = decoder.counters["serial_step_early_stops"]
    assert early[CHECK.RoundBoundary] == 0 < early[CHECK.EveryLayer]


@every_class
@pytest.mark.parametrize("precision", ("f32", "f64", "i16"))
def test_one_member_takes_the_forced_tiles(pipeline: str, precision: str) -> None:
    force = ensemble_native.SerialEnsembleSimdMode.Force
    try:
        decoder = CLASSES[pipeline](**PROBLEM, ensemble_size=1, max_iterations=4, precision=precision, _simd_mode=force)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)):
            pytest.skip(str(error))
        raise
    assert (decoder.ensemble_size, decoder._simd_mode) == (1, force)


def test_one_member_runs_without_a_team() -> None:
    decoder = EnsembleBpLsdDecoder(**PROBLEM, ensemble_size=1, layered=True, max_iterations=4)
    assert decoder._execution_policy is ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel


# Constructor keyword -> property that reports it, by the same name, by the underscore name of a private hook, or by
# another name.
READABLE_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("ensemble_size", "ensemble_size", "every class"),
    ("members", "members", "every class"),
    ("axes", "members[i].axis", "every class"),
    ("seed", "seed", "every class"),
    ("correction_limit", "correction_limit", "every class"),
    ("max_iterations", "max_iterations", "every class"),
    ("min_sum_offset", "min_sum_offset", "every class"),
    ("min_sum_normalization", "min_sum_normalization", "every class"),
    ("min_sum_clamp", "min_sum_clamp", "every class"),
    ("failure_aggregate", "failure_aggregate", "every class"),
    ("score_arithmetic", "_score_arithmetic", "every class"),
    ("convergence_check", "convergence_check", "every class"),
    ("collect_statistics", "collect_statistics", "every class"),
    ("require_schedule_diversity", "_require_schedule_diversity",
     "every class"),
    ("simd_mode", "_simd_mode", "every class"),
    ("execution_policy", "_execution_policy", "every class"),
    ("node_lane_mode", "_node_lane_mode", "every class"),
    ("vertical_wave_mode", "_vertical_wave_mode", "every class"),
    ("chunk_byte_budget", "_chunk_byte_budget", "every class"),
    # The store's format reads back through the central pair, as on the
    # central classes; `fractional_bits` is None at a float store.
    ("message_precision", "precision", "every class"),
    ("message_frac_bits", "fractional_bits", "every class"),
    ("sticky_posterior", "_sticky_posterior", "every class"),
    ("member_cutoff", "member_cutoff", "every class"),
    ("member_family", "layered", "every class"),
    # Member zero's order is the supplied layers, one after another.
    ("layers", "members[0].order", "every class"),
    ("layered_colouring", "_layered_colouring", "every class"),
    ("llr_history", "llr_history", "the two repair pipelines"),
    ("tail_solver", "_tail_solver", "the two repair pipelines"),
    ("repair_each_member", "repair_each_member", "the two repair pipelines"),
    ("bits_per_step", "bits_per_step", "EnsembleLsdDecoder"),
    ("candidate_tie_shift", "_candidate_tie_shift", "EnsembleLsdDecoder"),
    ("refinement", "refinement", "EnsembleLsdDecoder"),
    ("refinement", "refinement", "EnsembleOsdDecoder"),
    ("repair_pool_budget_bytes", "repair_pool_budget_bytes",
     "the two repair pipelines"),
    # The matrix itself is not handed back (the decoder owns a copy), so
    # what reports it is the pair that says whether one is installed and how
    # wide it is. Same shape as `axes`: answered through another property.
    ("logical_observables", "has_logical_observables / logical_count",
     "every class"),
    ("backend", "_backend_request", "every class"),
)

#: Keywords that are the decoding problem. They are excluded from the partition:
#: `pcm` and the channel are what a decoder is asked to decode, they are copied
#: at construction, and `bit_count` / `check_count` are their reporting surface.
PROBLEM_KEYWORDS: tuple[str, ...] = ("pcm", "channel_probs", "channel_llrs")


def _constructor_keywords(decoder_class: Any) -> tuple[str, ...]:
    """The keyword-only parameters of the bound signature, which nanobind writes as the first line of
    ``__init__.__doc__``.
    """
    signature = (decoder_class.__init__.__doc__ or "").splitlines()[0]
    assert signature.startswith("__init__("), signature[:60]
    names = re.findall(r"[(,]\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", signature)
    assert names, signature
    return tuple(names)


def _keyword_applies(scope: str, pipeline: str) -> bool:
    """Whether a table row's scope covers this post-processor."""
    if scope == "every class":
        return True
    if scope == "the two repair pipelines":
        return pipeline != "bp"
    if scope == "EnsembleLsdDecoder":
        return pipeline == "bp_lsd"
    if scope == "EnsembleOsdDecoder":
        return pipeline == "bp_osd"
    raise AssertionError(f"unknown scope {scope!r}")


#: A value other than the default for each keyword that a property hands back unchanged.
GIVEN: dict[str, Any] = dict(
    ensemble_size=4, seed=20260816, correction_limit=2, max_iterations=4, min_sum_offset=0.25, min_sum_normalization=0.75,
    min_sum_clamp=6.0, failure_aggregate="combined", convergence_check=CHECK.EveryLayer, collect_statistics=True,
    member_cutoff="arrival", _require_schedule_diversity=False, _simd_mode=ensemble_native.SerialEnsembleSimdMode.Auto,
    _execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel,
    _node_lane_mode=ensemble_native.SerialEnsembleNodeLaneMode.Off,
    _chunk_byte_budget=ensemble_native.SerialEnsembleChunkByteBudget.Throughput)
GIVEN_TO: dict[str, dict[str, Any]] = {
    "bp": {}, "bp_lsd": dict(bits_per_step=3, _candidate_tie_shift=2, refinement=8), "bp_osd": dict(refinement=8)}


@every_class
@both_widths
def test_a_property_hands_back_what_the_keyword_was_given(pipeline: str, dtype: str) -> None:
    cls, given = CLASSES[pipeline], GIVEN | GIVEN_TO[pipeline]
    axes = [HORIZONTAL, VERTICAL, HORIZONTAL, VERTICAL]
    decoder = cls(**PROBLEM, **given, axes=axes, precision=dtype,
                  logical_observables=np.eye(3, PCM.shape[1], dtype=np.uint8))
    assert {name: getattr(decoder, name) for name in given} == given
    assert [member.axis for member in decoder.members] == axes
    assert (decoder.check_count, decoder.bit_count) == PCM.shape
    assert (decoder.has_logical_observables, decoder.logical_count) == (True, 3)
    # The generator joins the caller's layers in the caller's order to make member zero.
    layers = [[0, 2], [1], [3, 4]] + [[unit] for unit in range(5, len(PCM))]
    layered = cls(**PROBLEM, ensemble_size=1, axes=[HORIZONTAL], max_iterations=4, layers=layers, precision=dtype)
    assert layered.layered is True and layered.has_logical_observables is False
    assert list(layered.members[0].order) == [unit for layer in layers for unit in layer]


@every_class
@both_widths
def test_every_constructor_keyword_has_its_property(pipeline: str, dtype: str) -> None:
    """The table holds exactly the keywords of the bound signature, so a new keyword fails here until it is read back."""
    cls = native_class(at_precision(CLASSES[pipeline], dtype))
    rows = [(keyword, name) for keyword, name, scope in READABLE_OPTIONS if _keyword_applies(scope, pipeline)]
    assert {keyword for keyword, _name in rows} == set(_constructor_keywords(cls)) - {"self", *PROBLEM_KEYWORDS}
    assert [name for keyword, name in rows if name in (keyword, "_" + keyword) and not hasattr(cls, name)] == []


def test_the_guides_counters_exist() -> None:
    """The rows for a matrix in the table of ``docs/results.md``."""
    text = (Path(__file__).resolve().parents[2] / "docs" / "results.md").read_text(encoding="utf-8")
    body = text[text.index("### Counters"):]
    rows = {line.split("|")[1].strip(): line.split("|")[3] for line in body[:body.index("\n## ")].splitlines()
            if line.startswith("| ") and not line.startswith("| ---")}
    counters = re.findall(r'`counters\["([a-z_]+)"\]`', rows["`Vibe` on a matrix"])
    repair = re.findall(r"`(last_[a-z_]+)`", rows["BP+LSD-0 and BP+OSD-0"])
    assert len(counters) == 3 and len(repair) == 2
    held = EnsembleBpLsdDecoder(**PROBLEM, ensemble_size=2, max_iterations=2).counters
    assert [name for name in counters if name not in held] == []
    for cls in (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder):
        decoder = cls(np.eye(3, dtype=np.uint8), channel_probs=0.1)
        assert [name for name in repair if not hasattr(decoder, name)] == []
