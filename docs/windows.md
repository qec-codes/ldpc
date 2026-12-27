# Sliding windows (WIP)

**Work in progress:** the options, defaults and speed of windows may change in later versions.

Decode a long memory experiment in overlapping pieces, so that the early rounds are settled before the last one is measured.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=12,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
windowed = ldpc.Vibe(circuit, window=5, commit=3)
predicted = windowed.batch_decode(dets)
print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")
```

The sizes follow the [rule](#choosing-the-window-size) for distance 3.
Pass the same sizes to [`ldpc predict`](usage.md#decoding-a-file-from-the-command-line) for a file of shots.

## Window and commit regions

Each step decodes `window` rounds (the window region), keeps the faults that start in the first `commit` rounds (the commit
region), and advances by `commit` rounds. The last window keeps everything. The idea goes back to [Dennis and
others](sphinx/references.rst#circuits-and-windows).

![Rounds 0 to 12 in four windows: three of five rounds that keep three each, and a last one of four that keeps all](figures/windows.svg)

*Four windows cover the example above. Its 12 measurement rounds produce 13 detector rounds, 0 to 12.*

| Keyword | Default | Meaning |
| --- | --- | --- |
| `window` | None | Rounds decoded in each window |
| `commit` | Half the window | Rounds kept in each window |
| `detector_rounds` | The third detector coordinate | The round of each detector |

If detectors lack a third coordinate, as in Stim's repetition codes, pass `detector_rounds` with one round number per
detector, in order. [`detector_rounds_from_coordinates`](sphinx/api/window.rst) reads them from another coordinate.

## Choosing the window size

At distance `d`, use `window=(3 * d + 1) // 2, commit=d`. Each step keeps `d` rounds and looks half that far ahead. Decode
shorter circuits, and recorded experiments at p = 1e-3, without a window. Decoding all rounds at once then fails less often.

Below are `Vibe` failures in windows per failure on the whole circuit, on the same shots (CPU, uniform noise, 95 % interval).

| Circuit | p | Rounds | These sizes | With `proof="syndrome"` |
| --- | --- | --- | --- | --- |
| Surface d5 | 1e-3 | 50 | 1.34 (1.30 to 1.38) | 1.12 (1.09 to 1.14) |
| Superdense d5 | 1e-3 | 50 | 1.33 (1.29 to 1.36) | 1.08 (1.06 to 1.11) |
| Superdense d9 | 1e-3 | 90 | 1.64 (1.43 to 1.87) | 1.15 (1.02 to 1.30) |
| Superdense d9 | 3e-3 | 45 | 1.06 (1.02 to 1.10) | 0.79 (0.76 to 0.82) |
| Superdense d13 | 3e-3 | 130 | 0.50 (0.47 to 0.53) | 0.43 (0.41 to 0.47) |
| BB72 | 1e-3 | 60 | 1.54 (1.36 to 1.74) | 1.19 (1.05 to 1.34) |
| BB72 | 4e-3 | 30 | 1.77 (1.67 to 1.87) | 1.02 (0.97 to 1.08) |
| BB144 | 5e-3 | 60 | 0.81 (0.75 to 0.87) | 1.16 (1.08 to 1.25) |

On the CPU, `proof="syndrome"` enables [joint repair](sector_passing.md#joint-repair) in each window. It fails less often
than these sizes without it on every row except BB144 at 5e-3, and takes up to 1.5 times as long.

At these sizes, a shot on one core takes 0.5 to 1.1 times as long as the whole circuit at p = 1e-3 and 0.8 to 1.3 times above
that. More cores speed up the whole circuit more than windows. Time both on multiple cores and on CUDA.

BP+LSD and BP+OSD with one path (`method="sector_passing"`) fail 1.05 to 1.25 times as often in windows as on the whole
circuit at 1e-3 (d5, d7, BB72), and 1.03 to 1.19 times with `window=(5 * d + 1) // 2, commit=2 * d`.

## Windows with BP+LSD and BP+OSD

Each window runs the chosen class. `BpDecoder`, `BpLsdDecoder`, `BpOsdDecoder`, `LsdDecoder` and `OsdDecoder` accept the same
window keywords.

```python
osd = ldpc.BpOsdDecoder(circuit, window=5, commit=3)
osd_predicted = osd.batch_decode(dets)
```

## Streaming

Use a stream when detectors arrive while the experiment runs. For recorded shots, use `batch_decode`. Push each round as it
arrives.

```python
with windowed.start_stream(500) as stream:
    while stream.next_round is not None:
        for commit in stream.push(dets[:500, stream.next_rows]):
            print(commit["window"], commit["logical_delta"].shape)
    streamed, satisfied = stream.finish()
```

`push` decodes any windows completed by that round (often none) and returns their results. `commit["logical_delta"]` gives
the logical flips added by a window. The final predictions match `batch_decode`. At the last round only the final window
remains, and `push` decodes it.

On the CPU, a stream accepts up to 1,024 shots, or [more on many cores](sphinx/api/window.rst).
`start_stream(shots, num_threads=2)` sets the number of threads. While a stream is open, `batch_decode` raises an error.

## Options and backends

- `ensemble_size=4` uses four paths per window, with 1.04 times the failures of eight on superdense d5.
- A window stops early once two paths pass a [test](sector_passing.md#passes-and-options) with corrections that have the same
  effect on its committed rounds, if one has the lowest weight so far. `stop_at_first_valid_path=False` runs every path.
- On a circuit with one check type, decoding all rounds takes the first valid path. `stop_at_first_valid_path=True` does the
  same in windows, running faster with more failures.
- Pass `method="full"` to decode each window's whole matrix.
- On CUDA, pass `backend="cuda"`. Narrow windows underuse a GPU because each window waits for the previous one.
- In Sinter, pass `window=` to `SinterDecoder` and [register it under a custom name](sinter.md#decoder-names).

See [windows and streams](sphinx/api/window.rst) for every method.
