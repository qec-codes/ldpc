"""Suggest the version 3 replacement when a version 2 module is imported.

Python calls the finder below only after normal lookup finds nothing, so other
imports are unaffected and old names still fail.
"""
from __future__ import annotations

import sys

GUIDE = "https://qec.codes/ldpc/guides/from_v2.html"

#: What replaces each module of version 2 that version 3 does not have.
MODULES = {
    "bp_decoder": "write 'from ldpc import BpDecoder'",
    "bposd_decoder": "write 'from ldpc import BpOsdDecoder'",
    "bplsd_decoder": "write 'from ldpc import BpLsdDecoder'",
    "lsd_decoder": "write 'from ldpc import LsdDecoder'",
    "sinter_decoders": "write 'from ldpc.sinter_decoder import SinterDecoder' and, for example, "
                       "SinterDecoder(ldpc.BpOsdDecoder)",
    "ckt_noise": "pass window= and commit= to a decoder for sliding windows, and use ldpc.dem.compile_dem for "
                 "detector_error_model_to_check_matrices",
    "alist": "use save_alist and load_alist of ldpc.codes",
    "code_util": "use ldpc.codes and ldpc.mod2; search_cycles is ldpc.codes.count_cycles",
    "helpers": "pass NumPy arrays and SciPy matrices as they are",
    "noise_models": "draw the errors with NumPy",
    **dict.fromkeys(("belief_find_decoder", "union_find_decoder", "bp_flip", "monte_carlo_simulation"),
                    "it has no replacement yet"),
}


class _Version2Modules:
    """Trailing ``sys.meta_path`` finder that loads nothing and raises hints for ``MODULES``."""

    @staticmethod
    def find_spec(fullname: str, path: object = None, target: object = None) -> None:
        package, _, module = fullname.partition(".")
        if package == "ldpc" and module in MODULES:
            # Without name=: "from ldpc import X" drops an error that carries X's name and prints its own.
            raise ModuleNotFoundError(f"{fullname} is a module of ldpc version 2: {MODULES[module]}. See {GUIDE}")


sys.meta_path.append(_Version2Modules)  # type: ignore[arg-type]
