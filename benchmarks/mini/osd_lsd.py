#!/usr/bin/env python3
"""OSD and LSD after one iteration of BP: the default, refinement, higher orders, and both.

    python benchmarks/mini/osd_lsd.py [--quick]

Each decoder runs one iteration of BP, then repairs the shots that it does not solve; the times hold both. ``refinement=N``
flips loops of errors while that lowers the score of the correction. ``OSD_CS`` and ``OSD_E`` with an order, and the same options
of LSD, try more solutions of the checks (``docs/repair.md``). The shots, clocks and columns are those of ``benchmarks/run.py``.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402

SETTINGS = ("", ", refinement=32", ", refinement=512", ", {k}_method='{K}_CS', {k}_order=10", ", {k}_method='{K}_E', {k}_order=10",
            ", {k}_method='{K}_CS', {k}_order=10, refinement=32")
CALLS = [f"--call=ldpc.Bp{k.title()}Decoder(circuit, max_iterations=1{setting.format(k=k, K=k.upper())})"
         for k in ("osd", "lsd") for setting in SETTINGS]

if __name__ == "__main__":
    shots = "2000" if "--quick" in sys.argv[1:] else "20000"
    sys.exit(run.main(["--circuits", "superdense", "bb", "--distances", "5", "6", "--shots", shots, "--seconds", "1", *CALLS,
                       *sys.argv[1:]]))
