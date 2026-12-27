"""The native tables that say which classes, precisions, schedules and keywords there are, held to the classes themselves.

Every list is read from the tables or from a constructor, so a new registration is checked here without an edit.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import ldpc
from ldpc import _core
from ldpc._decoders import capabilities as _capabilities, construct as _construct
from ldpc._sector.keywords import _CUDA_OPTIONS
from _helpers import constructor_keywords, decoder_named, is_capability_refusal

ROWS = _capabilities.available_decoder_capabilities(_core)
MATRIX = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)


def test_every_class_is_registered_once_and_belongs_to_its_public_name() -> None:
    stems = tuple({row.central_name for row in ROWS})
    assert {name for name in dir(_core) if name.lstrip("_").startswith(stems)} == {
        *(row.bound_name for row in ROWS), *(row.cuda_bound_name for row in ROWS if row.cuda_bound_name)}
    support = ldpc._decoder_support_matrix()
    assert list(support) == list(dict.fromkeys(row.central_name for row in ROWS))
    for row in ROWS:
        assert row.bound_name == f"_{row.id}" and row.dtype in support[row.central_name]["supported_precisions"]
        assert (row.central_name in ldpc.__all__) != row.central_name.startswith("Ensemble")
        for native in filter(None, (row.bound_name, row.cuda_bound_name)):
            assert issubclass(getattr(_core, native), decoder_named(row.central_name))
        # A backend caps what has a vector route, and an exact solver has none.
        assert hasattr(getattr(_core, row.bound_name), "_set_backend_request") == (row.pipeline is not None)
    for name in ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"):
        assert set(support[name]["supported_precisions"]) >= {"f32", "f64", "i16", "i8"}
    support["BpDecoder"]["supported_schedules"].clear()  # a copy
    assert ldpc._decoder_support_matrix()["BpDecoder"]["supported_schedules"]


@pytest.mark.parametrize("name,precision", [(row.central_name, precision) for row in ROWS if row.pipeline is not None
                                            for precision in ((row.dtype, "i16", "i8") if row.implementation == "ensemble"
                                                              and row.dtype == "f32" else (row.dtype,))])
def test_a_class_builds_its_registered_schedules_and_checks_and_no_other(name: str, precision: str) -> None:
    """An integer precision of an ensemble is a member store of its float32 class. Each built decoder solves every syndrome."""
    row = next(row for row in ROWS if row.central_name == name
               and row.dtype == ("f32" if name.startswith("Ensemble") and precision[0] == "i" else precision))
    pairs, syndromes = dict(row.schedule_check_updates), np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint8)
    for schedule in _core.BpSchedule.__members__:
        for update in _core.BpCheckUpdate.__members__:
            # an ensemble has the one rule and no keyword for it
            rule = {} if name.startswith("Ensemble") and update == "MinSum" else {"check_update": update}

            def build():
                return decoder_named(name)(MATRIX, channel_probs=0.1, max_iterations=5, precision=precision, schedule=schedule, **rule)

            if update not in pairs.get(schedule, ()):
                with pytest.raises((TypeError, ValueError, RuntimeError)):
                    build()
                continue
            try:
                decoder = build()
            except RuntimeError as error:
                if is_capability_refusal(error):
                    pytest.skip(str(error))
                raise
            assert decoder.precision == precision and type(decoder).__name__ == row.bound_name
            np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=1) @ MATRIX.T % 2, syndromes)


def test_the_members_of_an_integer_ensemble_share_an_axis_and_those_of_a_float_one_need_not() -> None:
    for row in _core._decoder_specs():
        if row["ensemble_shape"]:
            rules = row["ensemble_precision_rules"]
            assert {store: rule["member_axis_rule"] for store, rule in rules.items()} == {
                "Float": "mixed_or_uniform", "Int16": "uniform", "Int8": "uniform"}
            assert rules["Int16"]["unsupported_reasons"]["member_axis_rule"] and rules["Int8"]["unsupported_reasons"]["member_axis_rule"]


def test_a_cap_is_not_dropped_in_silence() -> None:
    """A class with a vector route and no way to cap it is refused; ``'auto'`` is no cap, and a solver has no route."""
    decoder = object()
    with pytest.raises(RuntimeError, match="backend cap setter"):
        _construct._apply_backend_cap(ldpc.BpLsdDecoder._ldpc_spec, decoder, "scalar", "scalar")
    _construct._apply_backend_cap(ldpc.BpLsdDecoder._ldpc_spec, decoder, "auto", "auto")
    _construct._apply_backend_cap(ldpc.LsdDecoder._ldpc_spec, decoder, "scalar", "scalar")


def _owner_classes(owner: str) -> dict[str, type]:
    """The native CPU classes of an owner of the plan's table, by precision; a window or a stream has none."""
    central = getattr(ldpc, owner, None) or getattr(ldpc, f"_{owner}", None)  # an engine is private
    spec = getattr(central, "_ldpc_spec", None)
    if spec is not None:
        return {precision: _construct.resolved_native_class(central, precision) for precision in spec.lanes}
    names = {precision: f"_{owner}{precision.upper()}" for precision in {row.dtype for row in ROWS}}
    return {precision: getattr(_core, name) for precision, name in names.items() if hasattr(_core, name)}


def test_the_plans_table_routes_each_execution_keyword_that_a_class_takes_and_no_other() -> None:
    table = _capabilities.plan_owner_capabilities(_core)
    execution = {word.name for row in table.values() for word in row.keywords.values()
                 if word.scope == "execution" and not word.field}
    without = {family for family, row in table.items() if not _owner_classes(row.owner)}
    assert without and without < set(table)
    for family, row in table.items():
        for precision, native in _owner_classes(row.owner).items():
            declared = {key for key in execution if row.accepts(key, "cpu", precision)}
            # A private hook is declared with its underscore.
            taken = {"_" + key if "_" + key in declared else key for key in constructor_keywords(native)}
            if family == "sector":  # the CPU class reads node_lane_mode too, which is CUDA's
                taken -= set(_CUDA_OPTIONS)
            assert declared == taken & execution, (family, precision)
        if family in without:
            assert not any(row.accepts(key, device, "f32") for key in execution for device in ("cpu", "cuda"))
        assert row.backends[0] == "auto" and set(row.backends) <= {"auto", "scalar", "neon", "avx2", "avx512", "cuda"}
        assert {"precision", "backend", "num_threads"} <= {
            name for name, word in row.keywords.items() if word.field}


def test_the_processor_is_asked_for_every_instruction_set_that_a_unit_is_compiled_for() -> None:
    """A compiler may use any instruction of the sets that a flag or a target attribute names, so a set without a question
    stops the module on a processor that lacks it.
    """
    root = Path(__file__).resolve().parents[2]
    named = re.findall(r'(?<!\w)-m(?!arch)(\w+)', (root / "CMakeLists.txt").read_text())
    for source in (*(root / "src_cpp").rglob("*.[chit]*"), *(root / "src_python").rglob("*.[chi]*")):
        named += re.findall(r'\btarget\("([^"]+)"\)', source.read_text())
    sets = {word.removeprefix("-m") for names in named for word in re.split("[;,]", names) if not word.startswith("-f")}
    asked = re.findall(r'= __builtin_cpu_supports\("(\w+)"\)', (root / "src_cpp/ldpc/runtime/backend_registry.cpp").read_text())
    assert {"avx2", "avx512f", "avx512dq"} <= sets <= set(asked)
