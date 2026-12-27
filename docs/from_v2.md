# Migrating from ldpc v2

Use the tables below to update code from version 2 to version 3. The package is still `ldpc` and the main classes keep their
names. Import them directly from `ldpc`. Passing most version 2 keywords raises an error with the new name.

```python
import ldpc

H = [[1, 1, 0], [0, 1, 1]]
decoder = ldpc.BpOsdDecoder(H, channel_probs=0.05, max_iterations=20)
correction = decoder.decode([1, 0])
print(correction)
```

## Breaking changes

- **Imports:** modules such as `ldpc.bposd_decoder` and the old lower-case classes were removed. Importing an old module
  raises an error showing the new import.
- **Schedule:** the default is serial over the checks. Pass `schedule="SingleScanFlooding"` for version 2's
  `"parallel"`.
- **Iterations:** the default is 30. `max_iterations=0` skips BP. In version 2, `max_iter=0` allowed one iteration per column of
  the matrix.
- **Repair:** OSD and LSD corrections can differ from version 2 because repair uses each fault's lowest LLR across all
  iterations. Pass `llr_history="final"` to use the final LLRs. With version 2's other settings, it gives the same
  corrections on nearly every shot.
- **Higher orders:** `osd_order` and `lsd_order` work in `BpOsdDecoder` and `BpLsdDecoder` on the CPU. Higher-order LSD
  corrections can differ even with `llr_history="final"`. Per cluster, version 3 keeps the solution with the lowest sum of
  log(1/p), while version 2 kept the one with the fewest faults. [Refinement](repair.md#refinement) is faster with OSD, and
  runs after a higher order too.
- **Sinter:** use the [new decoder names](sinter.md#decoder-names).
- **Reading the result:** `converge` is now `converged`. With repair, it shows whether the repaired result satisfies the
  checks. After `decode`, `bp_converged` shows whether BP converged without repair (version 2's `converge`). `bp_decoding`,
  `osd0_decoding` and `osdw_decoding` are removed. Use the correction from `decode`.
- **Other packages:** `pip install ldpc` installs only NumPy. Run `pip install "ldpc[examples]"` for Stim, Sinter and SciPy
  (needed by `ldpc.codes` and the sparse functions in `ldpc.mod2`). Install PyMatching, tqdm and pytest yourself if your code
  imports them.

## Renamed keywords and classes

| Version 2 | Version 3 |
| --- | --- |
| `error_rate`, `error_channel` | `channel_probs`. On the CPU, float `BpDecoder` exposes them as `channel_llrs` |
| `max_iter` | `max_iterations` |
| `decoder.decoding` | Removed. Use the correction from `decode` |
| `bp_method="ms"`, `"ps"` | `check_update="MinSum"`, `"ProductSum"` |
| `ms_scaling_factor` | `min_sum_normalization` |
| `schedule="parallel"`, `"serial"` | `schedule="SingleScanFlooding"`, `"SerialVerticalBitwise"` |
| `serial_schedule_order`, `random_serial_schedule` | `schedule="SerialVerticalBitwise"`, `layers=[[i] for i in order]` |
| `osd_method`, `osd_order`, `lsd_method`, `lsd_order` | Unchanged ([higher orders](repair.md#higher-orders)) |
| `always_run_lsd` | Pass `BpDecoder.log_prob_ratios` to `LsdDecoder(H).decode(syndrome, llrs)` |
| `omp_thread_count` | Pass `num_threads` to the decode call |
| `input_vector_type` | Removed. Every decoder takes syndromes |
| `SinterBpOsdDecoder(...)`, `SinterLsdDecoder(...)` | `SinterDecoder(ldpc.BpOsdDecoder, ...)`, `SinterDecoder(ldpc.BpLsdDecoder, ...)` |
| `ldpc.sinter_decoders` | `ldpc.sinter_decoder` |
| `detector_error_model_to_check_matrices(dem)` | `ldpc.dem.compile_dem(circuit)`, or pass the circuit to the decoder |

## Renamed and removed functions

| Version 2 | Version 3 |
| --- | --- |
| `mod2.kernel`, `code_util.construct_generator_matrix` | `ldpc.mod2.nullspace` |
| `mod2.reduced_row_echelon(A)` | `ldpc.mod2.row_echelon(A, full=True)`, which keeps the column order |
| `mod2.PluDecomposition` | `ldpc.mod2.row_echelon`, `ldpc.mod2.solve` |
| `estimate_code_distance`, `compute_code_distance`, `compute_exact_code_distance` | `ldpc.mod2.estimate_distance` (upper bound) |
| `code_util.compute_code_dimension`, `compute_avg_hamming_weights` | Moved to `ldpc.codes` with the same names |
| `code_util.search_cycles(H, k)` | `ldpc.codes.count_cycles(H, k)`, up to twice the [girth](sphinx/api/binary.rst) minus 2 |
| `alist.save_alist`, `numpy2alist`, `alist2numpy` | `ldpc.codes.save_alist`, `ldpc.codes.load_alist` |
| `code_util.compute_code_parameters(H)` | `H.shape[1]`, `ldpc.codes.compute_code_dimension(H)`, `ldpc.mod2.estimate_distance(H)` |
| `ckt_noise`: `BpOsdOverlappingWindowDecoder`, `LsdOverlappingWindowDecoder` | Pass `window=` and `commit=` to the decoder ([sliding windows](windows.md)) |
| `ckt_noise`: `SinterDecoder_BPOSD_OWD`, `SinterDecoder_LSD_OWD` | `SinterDecoder(ldpc.BpOsdDecoder, window=6)`, or use `ldpc.BpLsdDecoder` |
| `noise_models.generate_bsc_error(n, p)` | `(numpy.random.default_rng().random(n) < p).astype("uint8")` |
| `mod2.row_span(H)` | `ldpc.mod2.row_span(H)`, which lists each combination once |
| `helpers`, `mod2.csc_to_scipy_sparse` | Removed. Functions accept NumPy arrays and SciPy matrices |

[`ldpc.protograph`](sphinx/api/protograph.rst) has the same names and outputs.

- **Cycle counts** are exact. Version 2 can differ for lengths of 6 or more.
- **Alist files** begin with the number of columns, as other programs expect. Version 2 wrote the transposed matrix. Use
  `ldpc.codes.load_alist(path).T` for version 2 files.

The following features have no replacement in version 3 yet:

- **Decoders:** `SoftInfoBpDecoder`, `SoftInfoBpOsdDecoder`, `BeliefFindDecoder`, `SinterBeliefFindDecoder`,
  `UnionFindDecoder`, `BpFlipDecoder` and PyMatching sliding windows from `ckt_noise`.
- **Cluster statistics** in `BpLsdDecoder`: `statistics`, `set_do_stats` and related methods.
- **Tools:** `monte_carlo_simulation` and the circuit builders and edge colouring from `ckt_noise`.
