# Benchmarks

Compare decoders by speed and failure count, or run the benchmarks on your own machine:

```bash
python benchmarks/run.py --quick                            # the smallest circuits, a minute or two
python benchmarks/run.py                                    # every circuit below
python benchmarks/run.py --circuit my_code.stim --rounds 8  # a circuit of yours
```

The script times the `ldpc` decoders on these circuits and counts their failures. The first run builds a small C++ program
that times only the decoding calls, so the times below contain no Python overhead. For each circuit, all decoders decode the
same shots.

![Time of one shot and speed of a batch per round by code distance](figures/benchmarks.svg)

The times below were measured on an AMD Ryzen 9 9950X and an NVIDIA GeForce RTX 5090. BP+OSD and BP+LSD run with
`method='sector_passing'`.

<!-- results.csv -->

| One shot, µs per round | BP+OSD | BP+LSD | `Vibe`, 1 thread | `Vibe`, 8 threads |
| --- | --: | --: | --: | --: |
| Superdense colour code, d = 5 | 0.291 | 0.292 | 0.816 | 0.452 |
| Superdense colour code, d = 7 | 0.746 | 0.769 | 2.08 | 0.949 |
| Superdense colour code, d = 9 | 1.38 | 1.43 | 4.20 | 1.64 |
| Superdense colour code, d = 11 | 2.30 | 2.37 | 8.30 | 2.62 |
| Rotated surface code, d = 5 | 0.140 | 0.140 | 0.225 | 0.211 |
| Rotated surface code, d = 7 | 0.287 | 0.288 | 0.539 | 0.382 |
| Rotated surface code, d = 9 | 0.510 | 0.512 | 0.983 | 0.568 |
| BB code [[72,12,6]] | 1.05 | 1.05 | 1.96 | 1.12 |
| BB code [[90,8,10]] | 1.65 | 1.68 | 3.08 | 1.70 |
| BB code [[144,12,12]] | 3.12 | 3.14 | 5.96 | 3.15 |

| Batch, rounds/s | BP+OSD, 8 cores | BP+LSD, 8 cores | `Vibe`, 8 cores | `Vibe`, GPU |
| --- | --: | --: | --: | --: |
| Superdense colour code, d = 5 | 22.4M | 21.8M | 9.96M | 23.7M |
| Superdense colour code, d = 7 | 10.3M | 10.0M | 3.67M | 9.13M |
| Superdense colour code, d = 9 | 5.56M | 5.38M | 1.83M | 3.24M |
| Superdense colour code, d = 11 | 3.37M | 3.22M | 944k | 1.22M |
| Rotated surface code, d = 5 | 61.9M | 61.4M | 36.5M | 43.0M |
| Rotated surface code, d = 7 | 26.1M | 26.0M | 14.2M | 24.6M |
| Rotated surface code, d = 9 | 15.0M | 14.7M | 7.78M | 13.6M |
| BB code [[72,12,6]] | 7.27M | 7.25M | 3.89M | 6.66M |
| BB code [[90,8,10]] | 4.63M | 4.65M | 2.47M | 3.01M |
| BB code [[144,12,12]] | 2.46M | 2.46M | 1.30M | 1.20M |

| Failures / shots | BP+OSD | BP+LSD | `Vibe` |
| --- | --: | --: | --: |
| Superdense colour code, d = 5 | 1,899 / 745,000 | 1,669 / 745,000 | 854 / 745,000 |
| Superdense colour code, d = 7 | 223 / 266,000 | 141 / 266,000 | 45 / 266,000 |
| Superdense colour code, d = 9 | 31 / 124,000 | 20 / 124,000 | 8 / 124,000 |
| Superdense colour code, d = 11 | 6 / 67,000 | 5 / 67,000 | 0 / 67,000 |
| Rotated surface code, d = 5 | 49 / 559,000 | 49 / 559,000 | 30 / 559,000 |
| Rotated surface code, d = 7 | 0 / 199,000 | 0 / 199,000 | 0 / 199,000 |
| Rotated surface code, d = 9 | 0 / 93,000 | 0 / 93,000 | 0 / 93,000 |
| BB code [[72,12,6]] | 5 / 155,000 | 4 / 155,000 | 2 / 155,000 |
| BB code [[90,8,10]] | 1 / 74,000 | 0 / 74,000 | 0 / 74,000 |
| BB code [[144,12,12]] | 0 / 38,000 | 0 / 38,000 | 0 / 38,000 |

<!-- end -->

One shot is the mean time of single calls on a warm decoder, on one thread (and eight for `Vibe`). A batch runs on eight CPU
cores or on the GPU. A shot fails when a predicted logical flip is wrong. Rows with fewer than ten failures compare only
speed. Every circuit is a memory circuit with uniform noise at p = 0.001 and d rounds at distance d. [[72,12,6]] uses the Z
basis, and the others use the X basis. Times vary across machines.

[`data/results.csv`](../benchmarks/data/results.csv) contains every row with its interval, seed and hardware.
[`benchmarks/`](../benchmarks/README.md) covers the options and the small benchmarks for BP, OSD, LSD and linear algebra.
