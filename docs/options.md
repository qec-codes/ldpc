# Options

Look up the common keywords and their defaults. See [each class](sphinx/api/index.rst) for its full list. Passing an
unsupported keyword raises an error naming it.

```python
import ldpc

decoder = ldpc.BpLsdDecoder([[1, 1, 0], [0, 1, 1]], channel_probs=0.05, max_iterations=20)
print(decoder.max_iterations, decoder.min_sum_normalization, decoder.precision)
```

Active values are decoder attributes. In sector passing see `decoder.explain()["options"]`, and with `window=` see
`decoder.explain()["inference"]`.

| Keyword | Default | Purpose |
| --- | --- | --- |
| `channel_probs` | From the circuit | Required for a matrix (one probability or one per column) |
| `channel_llrs` | None | Pass `log((1 - p) / p)` instead ([limits](usage.md#decoding-a-matrix)) |
| `logical_observables` | From the circuit | Return logical flips instead of errors on a matrix |
| `method` | Automatic in `Vibe`, otherwise `"full"` | `"sector_passing"` or `"full"` (whole matrix) |
| `ensemble_size` | 8 on sectors, 2 on a matrix (1 with one check) | Paths or members (1 runs one decoder) |
| `max_iterations` | 30 on a matrix, 5 in `Vibe(circuit)` if the circuit does not split | [BP limit](#notes) |
| `passes` | 3, or [4](sector_passing.md#observables-in-one-or-both-sectors) if both sectors have logicals and run together | 3+ (2 with logicals in both) |
| `iterations_per_pass` | `[1, 2, 4]`, or `[1, 2, 4, 2]` when four passes is default | BP limit of each pass (its length sets `passes`) |
| `repair` | `"lsd"` | `"osd"`, or `None` for BP only |
| `refinement` | 32 in `Vibe(circuit)` and sector passing with LSD, otherwise 0 | [Improve accuracy](repair.md#refinement) after LSD or OSD (0 disables) |
| `osd_method`, `osd_order` | Order 0 | [Higher orders](repair.md#higher-orders) in `BpOsdDecoder` (`lsd_...` in `BpLsdDecoder`) |
| `schedule` (Vibe: `axes`), `layered`, `layers` (BP classes) | Serial over checks | [Update order](bp.md#schedules) and [layers](layers.md) |
| `check_update` | `"MinSum"` | `"ProductSum"` for the exact rule |
| `min_sum_normalization` | 0.875 in `Vibe(circuit)` and sector passing, otherwise 1.0 | Use [0.875](bp.md#check-update) on circuit and classical matrices |
| `precision`, `fractional_bits` | `"f32"`, or `"i16"` on sectors (CPU) | [Number format](quantization.md) of the messages |
| `window`, `commit`, `detector_rounds` | None | [Sliding windows](windows.md) |
| `prior_policy`, `hard_reweight_weight` | `"feedback"` (`Vibe` alternates both), 0.75 | [Soft and hard paths](sector_passing.md#soft-and-hard-paths) |
| `partition` | Automatic | [Custom split](sector_passing.md#assigning-detectors-to-sectors) into sectors |
| `correction_limit` | 1 for up to two members, otherwise all | Valid matrix members to [compare](#choosing-the-correction) |
| `stop_at_first_valid_path` | True on one sector (CPU) | Set False to [compare all paths](#choosing-the-correction) |
| `proof` | `"logical_sector"` if sufficient, otherwise `"syndrome"` | Use `"syndrome"` for [corrections](results.md#full-corrections) in windows and on CUDA |
| `backend` | `"auto"` (CPU) | Pass `"cuda"` for the [GPU](gpu.md) |
| `memory_budget`, `chunk_shots` | Automatic | [GPU memory](gpu.md#memory) |
| `num_threads` (on the call) | 0 (automatic) | Limit CPU threads |

## Notes

`max_iterations` defaults to 30 on a matrix. With a repair, 20 is usually enough. In sector passing it sets each pass's
limit instead of `iterations_per_pass`.

## Choosing the correction

The decoder keeps the lowest-weight result for your probabilities.

- **On a matrix,** a shot stops once `correction_limit` members find a valid correction (by default 1 for up to two members,
  otherwise all). Ties go to the lower member index. By default, `member_cutoff="complete_round"` lets all members finish
  that iteration so repeated calls match. `"arrival"` takes the first to finish.
- **In sector passing,** paths run in order, and each path passing a [test](sector_passing.md#passes-and-options) votes for
  its logical flips. The shot stops once the paths that vote for the flips of the best result so far outnumber all other
  paths run so far by two. A path without a vote counts as one of the others. If the shot does not stop early and paths
  disagree, the decoder runs a [joint repair](sector_passing.md#joint-repair). The number of threads does not change the
  result, except with `member_cutoff="arrival"`. [Windows](windows.md#options-and-backends) vote differently, and circuits
  with [one sector or observables needing both](sector_passing.md#observables-in-one-or-both-sectors) stop differently.
- Setting `stop_at_first_valid_path=False` compares all paths, or those that are valid by the time `correction_limit` paths
  are. Batches take much longer and can fail less often, mostly with one sector and on BB72 (733 failures instead of 829 in
  65,400,000 shots at p = 1e-3). On BB90 at 3e-3 and BB144 at 5e-3, the same shots failed either way (94 of 1,500,000 and
  369 of 100,000).

If all members of a matrix ensemble fail, up to four repairs run from the likelihoods of the first two members and of all
members together, keeping the lowest-weight correction ([papers](sphinx/references.rst#ensembles)).

## Threads and repair memory

A call uses the CPUs available to the process, up to one core per path for one shot. In `Vibe`, batches of two or more shots
on a circuit (and some on a matrix) stay within `OMP_NUM_THREADS` even if `num_threads` is larger. Most shots stop after a
few paths, so one shot gains little from extra threads on small circuits such as surface d5.
`OMP_PLACES=cores OMP_PROC_BIND=close` keeps single-shot threads on neighbouring cores. macOS ignores both.

`repair_memory=2**30` limits the memory of the repair workers, in bytes. On the CPU it works only on a whole matrix (read
back as `repair_pool_budget_bytes`), in `BpLsdDecoder` and `BpOsdDecoder` only with `"f32"` or `"f64"`. On a GPU it limits
[every repair](gpu.md).
