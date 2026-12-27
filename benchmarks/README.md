# Benchmarks

`run.py` times the `ldpc` decoders and counts their failures on the circuits in
[`stim_circuits/`](../stim_circuits/README.md), on Stim's surface code, or on your own circuit with detectors and
observables.

```bash
python benchmarks/run.py --quick                                    # the smallest circuits, a minute or two
python benchmarks/run.py                                            # the rows of data/results.csv
python benchmarks/run.py --circuits superdense --distances 13 15    # one family, other distances
python benchmarks/run.py --circuit my_code.stim --rounds 8          # any circuit
python benchmarks/run.py --out mine.csv                             # keep the rows
```

The first run builds the C++ timing program, which requires a compiler and CMake (`brew install cmake libomp` on macOS) and
takes a few minutes. On Windows, put CMake, Ninja and the `bin` folder of
[llvm-mingw](https://github.com/mstorsjo/llvm-mingw/releases) (Clang) on the `PATH` and set `CMAKE_GENERATOR=Ninja`. GPU runs
need a CUDA build of `ldpc` and a separate program. Its first build takes much longer. Leave the machine idle during the run.

GPU runs use up to 95 % of free GPU memory. If other programs share the GPU, decode fewer shots at once. Pass
`--call "ldpc.Vibe(circuit, backend='cuda', chunk_shots=2048)"` to stay below 24 GB on the circuits in `results.csv`.

## Choosing decoders

| Option | Values | Example |
| --- | --- | --- |
| `--decoders` | `vibe`, `bp_lsd`, `bp_osd`, `bp` (no repair) | `--decoders bp_lsd bp_osd` |
| `--schedules` | `horizontal`, `vertical`, `flooding`, `single_scan_flooding` | `--decoders bp --schedules horizontal vertical flooding` |
| `--methods` | `whole_matrix`, `sector_passing`, `uncorrelated` | `--decoders bp_lsd --methods uncorrelated sector_passing` |
| `--backend` | `auto`, `cuda`, `avx512`, `avx2`, `neon`, `scalar` | `--decoders vibe --backend cuda` |

`uncorrelated` decodes only the sector containing the observables. Schedule and method options do not apply to `vibe`. Pass
`--call` for other settings, such as `--call "ldpc.Vibe(circuit, refinement=0)"`.

## Output columns

See the [Benchmarks page](../docs/benchmarks.md) for the main results.

- **One shot** is the mean time of one decode call on one thread, in µs per circuit round. Shots without detection events are
  included.
- **Batch** is the rounds decoded per second on batches of shots, using all CPU cores (eight in `results.csv`) or the full
  GPU.
- **Failures** is the number of shots with a wrong logical flip, plus the exact 95 % rate interval. On each circuit, all
  decoders get the same shots. Rows with fewer than ten failures are for comparing speed only.

[`data/results.csv`](data/results.csv) has all rows. [`data/settings.csv`](data/settings.csv) has the rows that the guides
compare. `shot_low`, `shot_high`, `batch_low` and `batch_high` are the fastest and slowest of three parts of the measurement,
not an interval. `shot_p99` is the 99th percentile of single-shot times when 1,000 or more shots are timed. A row's time and
failures may come from two runs of the same call. A short run measures time and a long run counts failures.

## Benchmarking your decoder

A decoder file defines `build`, which takes a circuit and returns a function from shots to predicted flips. Both arrays use
one row per shot and one byte (0 or 1) per detector or observable:

```python
import my_package

NAME, VERSION = "My decoder", my_package.__version__

def build(circuit):
    decoder = my_package.Decoder(circuit.detector_error_model())
    return decoder.decode_batch
```

```bash
python benchmarks/run.py --decoder my_decoder.py
```

`run.py` times this function in Python and notes that in the row. To let a program time itself, set
`COMMAND = "my_program options"`. `run.py` adds the options
`--circuit C.stim --in SHOTS.b8 --out PREDICTIONS.b8 --mode one|batch --warm SHOTS.b8 --threads N --repeats R`. The program
decodes the `--warm` shots first, decodes the `--in` shots `R` times, writes the predictions, and prints
`{"seconds": [the time of each repeat], "median_us": the median call, "p99_us": the 99th percentile}`. `THREADS` sets the
thread count for batches.

A `sinter.Decoder` expects bit-packed rows. Pack the shots with `np.packbits(shots, axis=1, bitorder="little")` and unpack
the output.

## Checking results on another machine

```bash
python benchmarks/run.py --check benchmarks/data/results.csv
```

This runs the circuits and calls from a table and compares the results. Packaged circuits are sampled using the seed and shot
count in the table. Use `--shots` to change the shot count. `--quick` runs only the 3-round and 6-round rows, with 20,000
shots unless `--shots` is set. Rows counted over several seeds and circuits passed with `--circuit` are sampled as without
`--check`. Identical shots must produce the same failures. A different Stim version or processor type can sample different
shots from the same seed. When the shots differ, the 95 % intervals must overlap. When the hardware, rounds and clock match,
the single-shot time ratio is also printed. This ratio does not affect whether the check passes.

## Small benchmarks

| Script | Question |
| --- | --- |
| [`mini/osd_lsd.py`](mini/osd_lsd.py) | How do refinement and higher OSD or LSD orders affect failures and runtime? |
| [`mini/simd.py`](mini/simd.py) | How much faster are AVX-512, AVX2 or NEON than scalar code? |
| [`mini/mod2.py`](mini/mod2.py) | How long do rank, kernel, row reduction and logical operators take? |

Each prints a table. `--quick` shortens the run and uses fewer or smaller codes. To compare processors, run
`mini/simd.py --out simd.csv` on each using the same file. Rows from other hardware are kept.
[`data/simd.csv`](data/simd.csv) has an x86 and two Arm processors. The three parts of each measurement lie within 6 % of
each other, with a median spread within 0.5 % on each processor. The Neoverse-V2 in the NVIDIA GH200 shares a power limit
with the GPU. When the GPU computes, the CPU clock drops from 3.3 to 1.9 GHz for tenths of a second, so its times come only
from passes at 3.3 GHz.
