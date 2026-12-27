"""Read each native registration table once.

``DecoderCapability`` holds one row of the decoder class table. ``PlanOwnerCapability`` holds one row of the table of
decoders that a plan builds.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from types import MappingProxyType, ModuleType
from typing import Any, Mapping


@dataclass(frozen=True)
class DecoderCapability:
    """Describe one native decoder class, its central class and precision, and its CUDA binding when present."""

    id: str
    bound_name: str
    central_name: str
    kind: str
    dtype: str
    implementation: str
    pipeline: str | None
    postprocess_methods: tuple[str, ...]
    schedule_check_updates: tuple[tuple[str, tuple[str, ...]], ...]
    report_supported_pairs: bool
    ensemble_shape: bool
    default_schedule: str
    ensemble_precision_rules: Mapping[str, Mapping[str, Any]]
    cuda_bound_name: str | None
    cuda_precisions: tuple[str, ...]
    cuda_precision_rules: Mapping[str, Mapping[str, Any]]

    @property
    def schedules(self) -> tuple[str, ...]:
        return tuple(schedule for schedule, _ in self.schedule_check_updates)


@cache
def available_decoder_capabilities(native_core: ModuleType) -> tuple[DecoderCapability, ...]:
    """Return every native decoder binding."""
    return tuple(DecoderCapability(
        id=row["id"], bound_name=row["bound_name"], central_name=row["central_name"], kind=row["kind"],
        dtype=row["dtype"], implementation=row["implementation"], pipeline=row["pipeline"] or None,
        postprocess_methods=(row["postprocess"],) if row["postprocess"] else (),
        schedule_check_updates=tuple((pair["schedule"], tuple(pair["check_updates"])) for pair in row["supported_pairs"]),
        report_supported_pairs=row["report_supported_pairs"], ensemble_shape=row["ensemble_shape"],
        default_schedule=row["default_schedule"], ensemble_precision_rules=row["ensemble_precision_rules"],
        cuda_bound_name=row.get("cuda_bound_name"), cuda_precisions=tuple(row.get("cuda_precisions", ())),
        cuda_precision_rules=row.get("cuda_precision_rules", {})) for row in native_core._decoder_specs())


@dataclass(frozen=True)
class PlanKeywordCapability:
    """Describe one keyword that a plan decoder accepts in the native table."""

    name: str
    scope: str
    field: bool
    devices: tuple[str, ...]
    precisions: tuple[str, ...]


@dataclass(frozen=True)
class PlanOwnerCapability:
    """Hold one row of the native plan table (``_plan_owner_specs()``).

    ``family`` names the family a plan compiles to (``'bp'``, ``'bp_lsd'``,
    ``'sector'``, ``'window'``, ...). ``owner`` names its class. ``backends``
    lists the ``ExecutionProfile.backend`` values it accepts, and ``keywords``
    holds every keyword the plan layer passes to it.
    """

    family: str
    owner: str
    backends: tuple[str, ...]
    keywords: Mapping[str, PlanKeywordCapability]

    def accepts(self, key: str, device: str, precision: str, scope: str = "execution") -> bool:
        """Return whether this decoder accepts *key* in *scope*.

        ``'execution'`` is for ExecutionProfile options. ``'inference'`` is for
        ``DecodingPlan.options`` keys listed because a backend restricts them.
        """
        keyword = self.keywords.get(key)
        return (keyword is not None and keyword.scope == scope and not keyword.field and device in keyword.devices
                and (not keyword.precisions or precision in keyword.precisions))


@cache
def plan_owner_capabilities(native_core: ModuleType) -> Mapping[str, PlanOwnerCapability]:
    """Return the native plan table, keyed by family."""
    return MappingProxyType({row["family"]: PlanOwnerCapability(row["family"], row["owner"], row["backends"], MappingProxyType({
        name: PlanKeywordCapability(name, entry["scope"], entry["field"], entry["devices"], entry["precisions"])
        for name, entry in row["keywords"].items()})) for row in native_core._plan_owner_specs()})
