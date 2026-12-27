"""One table, ``keywords._KEYWORDS``, holds every public keyword of the decoder classes and writes their docstrings.

Each keyword that a native class takes has a row, each row a class that takes it, each docstring the rows of its class, and
a class takes its own rows and nothing else. A control of the engines alone is a hook: it has no row, and a public class takes
it with an underscore only.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import ldpc
from ldpc._decoders import classes as _classes, construct as _construct, keywords as _keywords, resolve as _resolve
from ldpc._decoders.keywords import PUBLIC_CLASSES
from ldpc._runtime.side_modules import order_module
from _circuits import surface_circuit
from _helpers import decoder_named, ensemble_native

SPECS = _classes.central_decoder_specs(ldpc._core)
SINGLES = [spec for spec in SPECS if not spec.is_ensemble]
ROWS = {row.name: row for row in _keywords._KEYWORDS}
#: The CUDA lanes' keywords, for a build without them.
CUDA_TABLE = Path(__file__).resolve().parents[2] / "src_python" / "gpu" / "cuda_bindings.hpp"


def _lanes(spec):
    order = [getattr(order_module(), f"_{spec.name[:5]}HigherOrder{dtype}") for dtype in ("F32", "F64")
             if spec.name in _keywords.ORDER_KEYWORDS]
    return [*order, *(lane for cuda in (False, True)
                      for lane in _construct._backend_lanes(spec, cuda).values())]


def _signature_keywords(cls) -> set[str]:
    return set(inspect.signature(cls).parameters) - {"options"}


def _native_keywords() -> set[str]:
    """Every keyword a native class takes on either backend: of the loaded classes, and of the CUDA ones by their table."""
    names = {name for spec in SPECS for lane in _lanes(spec) for name in (_resolve._lane_keywords(lane) or {})}
    if not any(_construct._backend_lanes(spec, True) for spec in SPECS):
        text = CUDA_TABLE.read_text(encoding="utf-8")
        table = text[text.index("kCudaKeywords[] = {"):]
        # A row with a null fallback is a readback.
        names |= set(re.findall(r'\{"(\w+)", k\w+Kinds, "[^"]*", "', table[:table.index("};")]))
    return names - {"pcm"}


def test_the_rows_are_the_keywords_that_the_classes_take() -> None:
    assert len(ROWS) == len(_keywords._KEYWORDS) and {row.tier for row in ROWS.values()} == {1, 2}
    elsewhere = set(_keywords._DUPLICATE_SPELLINGS) | _keywords._PRIVATE_KEYWORDS | _keywords._HOOKS
    native = _native_keywords()
    signatures = set().union(*(_signature_keywords(getattr(ldpc, spec.name)) for spec in SINGLES))
    assert not set(ROWS) & elsewhere
    assert native - set(ROWS) - elsewhere <= set(inspect.signature(ldpc.Vibe).parameters)  # which its own docstring lists
    assert set(ROWS) - native - signatures == {"repair_memory"}  # the engines' two limits, one a backend
    assert {ROWS[name].tier for name in signatures} == {1}


def test_the_route_keywords_belong_to_the_bp_classes() -> None:
    for spec in SPECS:
        cls = decoder_named(spec.name)
        for key in ("method", *_keywords._ROUTE_KEYWORDS):
            assert (key in cls._ldpc_keywords) == (f"\n{key} :" in cls.__doc__) == (spec.name in _keywords.SINGLE_REPAIRS)


def _entries(doc: str, section: str) -> list[str]:
    """The keyword names a docstring section lists, in order."""
    lines = doc.splitlines()
    if section not in lines:
        return []
    names = []
    for i in range(lines.index(section) + 2, len(lines)):
        if i + 1 < len(lines) and lines[i + 1] and set(lines[i + 1]) == {"-"}:
            break  # the next section's title
        match = re.match(r"(\w+) : ", lines[i])
        if match:
            names.append(match.group(1))
    return names


@pytest.mark.parametrize("spec", SINGLES, ids=lambda spec: spec.name)
def test_the_docstring_is_generated_from_the_table(spec) -> None:
    cls = getattr(ldpc, spec.name)
    doc = cls.__doc__
    assert cls.__init__.__doc__ == doc
    summary = " ".join(doc.split("\n\n", 1)[0].split())
    assert all(problem in summary for problem in ("matrix", "Stim circuit", "detector error model", "SectorModel"))
    assert all(lane.__name__ not in doc for lane in _lanes(spec))
    assert not any(word in doc for word in ("ensemble", "``axes``", "``members``", "member_cutoff", "lsd_refine_counters"))
    named = _signature_keywords(cls)
    if not spec.has_bp:
        named -= set(_keywords._SOLVER_REFUSED)
    sections = ("Parameters", "Other Parameters")
    listed = {title: _entries(doc, title) for title in sections}
    order = [row.name for row in _keywords._KEYWORDS]
    for tier, title in enumerate(sections, start=1):
        assert all(ROWS[name].tier == tier for name in listed[title]), title
        assert listed[title] == sorted(listed[title], key=order.index), title
    documented = {name for names in listed.values() for name in names}
    assert named <= set(listed["Parameters"])
    taken = {name for lane in _lanes(spec) for name in (_resolve._lane_keywords(lane) or {})}
    if taken & _classes._MEMORY_LIMITS:
        taken.add("repair_memory")
    assert documented == cls._ldpc_keywords == named | (
        taken - {"pcm"} - set(_keywords._DUPLICATE_SPELLINGS) - _keywords._PRIVATE_KEYWORDS - _keywords._HOOKS
        - (set() if spec.has_bp else set(_keywords._SOLVER_REFUSED)))


def test_vibe_documents_its_rows_and_the_keywords_of_its_routes() -> None:
    listed = _entries(inspect.getdoc(ldpc.Vibe), "Other Parameters")
    assert len(listed) == len(set(listed))
    assert {"proof", "layered", "correction_limit", "member_cutoff", "llr_history",
            "repair_each_member", "memory_budget", "chunk_shots", "stream_chunks",
            "stop_at_first_valid_path"} <= set(listed)
    assert set(listed) & ROWS.keys() == {row.name for row in ROWS.values() if row.vibe is not None}


def test_the_options_page_names_real_keywords() -> None:
    """Every keyword of the page's table is one that ``Vibe`` or a single class documents, or a call takes."""
    page = (Path(__file__).resolve().parents[2] / "docs" / "options.md").read_text(encoding="utf-8")
    table = page[page.index("| Keyword |"):page.index("## Notes")]
    listed = [name for line in table.splitlines()[2:] if line for name in re.findall(r"`(\w+)`", line.split("|")[1])]
    documented = {name for cls in (ldpc.Vibe, *(getattr(ldpc, spec.name) for spec in SINGLES))
                  for section in re.findall(r"^([\w, ]+) : ", inspect.getdoc(cls), re.M) for name in section.split(", ")}
    assert len(listed) == len(set(listed)) > 20
    assert set(listed) - documented == {"num_threads"}


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.name)
def test_a_class_refuses_every_native_keyword_but_its_own(spec) -> None:
    cls = decoder_named(spec.name)
    for backend, cuda in (("scalar", False), ("cuda", True)):
        for precision in _construct._backend_lanes(spec, cuda):
            def build(**keywords):
                return cls([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, backend=backend, precision=precision, **keywords)

            build()  # so each refusal below is the key's
            for value in (1, [0]):
                for key in _native_keywords() - cls._ldpc_keywords:
                    with pytest.raises((TypeError, ValueError)):
                        build(**{key: value})
                error, sentence = ((ValueError, r"^unsupported CUDA option: \{'no_such_option': ") if cuda
                                   else (TypeError, rf"^{spec.name}\(\) got an unexpected keyword 'no_such_option'$"))
                with pytest.raises(error, match=sentence):
                    build(no_such_option=value)


def _refused(name: str, key: str, call) -> None:
    with pytest.raises(TypeError, match=rf"^{name}\(\) got an unexpected keyword '{key}'$"):
        call()


def test_an_ensemble_takes_a_private_keyword_with_its_underscore_alone() -> None:
    for key in _keywords._PRIVATE_KEYWORDS:
        _refused("EnsembleBpDecoder", key, lambda: decoder_named("EnsembleBpDecoder")([[1, 1]], channel_probs=0.1, **{key: None}))
    decoder = decoder_named("EnsembleBpDecoder")([[1, 1]], channel_probs=0.1, _simd_mode="Off")
    assert decoder._simd_mode == ensemble_native.SerialEnsembleSimdMode.Off


def test_a_native_keyword_that_no_table_names_never_reaches_the_lane(monkeypatch) -> None:
    monkeypatch.delitem(_keywords._DUPLICATE_SPELLINGS, "quant_mag_bits")
    _refused("BpDecoder", "quant_mag_bits",
             lambda: ldpc.BpDecoder([[1, 1]], channel_probs=0.1, precision="i8", quant_mag_bits=4))


@pytest.mark.parametrize("name", PUBLIC_CLASSES)
def test_a_hook_without_its_underscore_is_an_unknown_keyword_at_every_door(name: str) -> None:
    """The class on a matrix, on a circuit, in a window and on each route, its Sinter form and a saved record that
    holds the name all give the sentence of an unknown keyword."""
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    cls, circuit = getattr(ldpc, name), surface_circuit()
    routes = [{}, dict(window=2)]
    if name not in ("OsdDecoder", "LsdDecoder"):
        routes += [dict(method="full"), dict(method="sector_passing")]
    record = SinterDecoder(cls).configuration()
    for key in sorted(_keywords._HOOKS):
        _refused(name, key, lambda: cls([[1, 1]], channel_probs=0.1, **{key: 1}))
        for route in routes:
            _refused(name, key, lambda: cls(circuit, **route, **{key: 1}))
        _refused(name, key, lambda: SinterDecoder(cls, **{key: 1}))
        nested = {"keywords": {**record["keywords"], key: 1}} if "keywords" in record else {key: 1}
        _refused(name, key, lambda: SinterDecoder.from_configuration({**record, **nested}))
        if name == "Vibe":
            _refused(name, key, lambda: ldpc.Vibe.from_configuration(circuit, {key: 1}))


def test_a_record_names_a_hook_only_where_the_call_does() -> None:
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    for name in PUBLIC_CLASSES:
        cls = getattr(ldpc, name)
        for keywords in ({}, dict(window=2)):
            record = SinterDecoder(cls, **keywords).configuration()
            assert not [key for key in (*record, *record.get("keywords", ())) if key.startswith("_")]
    assert SinterDecoder(ldpc.Vibe, _warm=False).configuration()["_warm"] is False
    full = dict(method="full", max_iterations=5)
    assert SinterDecoder(ldpc.Vibe, **full, _max_batch_shots=8).configuration()["_max_batch_shots"] == 8
    for key in ("max_batch_shots", "merge_duplicate_mechanisms", "process_count", "total_budget_bytes"):
        _refused("SinterDecoder", key, lambda: SinterDecoder(ldpc.Vibe, **full, **{key: 1}))
        _refused("SinterDecoder", key, lambda: SinterDecoder.from_configuration({"decoder_class": "Vibe", **full, key: 1}))


@pytest.mark.parametrize("name", ("OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder", "Vibe"))
def test_repair_memory_is_the_backends_own_limit(name) -> None:
    cls, options = getattr(ldpc, name), {"repair_memory": 4096}
    decoder = cls([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, **options)
    assert decoder.repair_pool_budget_bytes == decoder.configuration()["repair_memory"] == 4096
    for value in (-1, True, "4096", 0.5):
        with pytest.raises(ValueError, match=rf"^{name}: repair_memory= takes a number of bytes"):
            cls([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, repair_memory=value)
    _keywords.take_repair_memory(name, options, "cuda")
    assert options == {"_repair_workspace_budget_bytes": 4096}


def test_repair_memory_without_a_repair_to_limit_is_refused() -> None:
    circuit, matrix, sector = surface_circuit(), [[1, 1]], "repair_memory= limits sector passing with backend='cuda' alone"
    for name, problem, keywords, error, words in (
            ("BpDecoder", matrix, {}, TypeError, "unexpected keyword 'repair_memory'"),
            *(("Vibe", problem, dict(repair=None, **more), ValueError, "^Vibe: repair_memory= limits a repair, and repair=None leaves none")
              for problem in (circuit, matrix) for more in ({}, dict(backend="cuda"))),
            ("Vibe", circuit, {}, ValueError, f"^Vibe: {sector}"), ("Vibe", circuit, dict(window=2), ValueError, f"^Vibe: {sector}"),
            ("BpLsdDecoder", circuit, dict(method="sector_passing"), ValueError, f"^BpLsdDecoder: {sector}"),
            # the engine refuses here, and the caller reads his own word
            *((name, matrix, dict(precision="i8"), TypeError, f"^{name}.*'repair_memory' is an option of precision 'f32', 'f64'$")
              for name in ("BpLsdDecoder", "BpOsdDecoder"))):
        given = keywords if problem is circuit else dict(keywords, channel_probs=0.1)
        with pytest.raises(error, match=words):
            getattr(ldpc, name)(problem, repair_memory=4096, **given)
