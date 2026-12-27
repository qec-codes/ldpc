#!/usr/bin/env python3
"""The same decoders on each SIMD instruction set of this processor: AVX-512, AVX2 or NEON, and scalar code.

    python benchmarks/mini/simd.py [--quick] [--out simd.csv]

``backend=`` names the widest set a decoder may use; a part that has no code for it runs the next narrower one. To compare
processors, run the script on each of them with the same ``--out`` file: rows of other hardware stay. The shots, clocks and
columns are those of ``benchmarks/run.py``.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run.main(["--distances", "7", "12", "--shots", "2000", "--seconds", "1", "--decoders", "vibe", "bp_lsd",
                       "--backend", "avx512", "avx2", "neon", "scalar", *sys.argv[1:]]))
