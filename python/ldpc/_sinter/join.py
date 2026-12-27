"""Join the errors that Sinter splits.

When a task has no detector error model, Sinter builds one with ``decompose_errors=True`` for matching decoders.
``SinterDecoder`` joins the parts again. The decoders themselves read a model as given.
"""

from __future__ import annotations

from typing import Any

from ..dem import _xor_probability


def join_errors(dem: Any) -> Any:
    """Return ``dem`` with the parts of each split error joined, or ``dem`` unchanged if none is split.

    Identical errors in a run are merged and each run is sorted in Stim's order, matching the columns of
    ``circuit.detector_error_model()``.
    """
    if "^" not in str(dem):  # a tag may hold one as well: the targets decide
        return dem
    from stim import DemRepeatBlock, DemTarget

    split = False

    def join(block: Any) -> Any:
        nonlocal split
        whole = type(dem)()
        run: dict[tuple[tuple[bool, int], ...], float] = {}  # an error's targets, detectors first: its probability

        def write_run() -> None:
            for targets, probability in sorted(run.items()):
                whole.append("error", probability, [
                    DemTarget.logical_observable_id(index) if observable else DemTarget.relative_detector_id(index)
                    for observable, index in targets])
            run.clear()

        for instruction in block:
            if instruction.type == "error":
                odd: set[tuple[bool, int]] = set()
                for target in instruction.targets_copy():
                    if target.is_separator():
                        split = True
                    else:
                        odd ^= {(target.is_logical_observable_id(), target.val)}
                key = tuple(sorted(odd))
                run[key] = _xor_probability(run.get(key, 0.0), instruction.args_copy()[0])
                continue
            write_run()
            if instruction.type == "repeat":
                instruction = DemRepeatBlock(instruction.repeat_count, join(instruction.body_copy()))
            whole.append(instruction)
        write_run()
        return whole

    joined = join(dem)
    if not split:
        return dem
    # A detector or an observable that cancels in every error still counts.
    declared = [f"{name}{count - 1}" for name, count, left in (
        ("detector D", dem.num_detectors, joined.num_detectors),
        ("logical_observable L", dem.num_observables, joined.num_observables)) if left < count]
    return type(dem)("\n".join(declared)) + joined
