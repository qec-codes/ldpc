# Using ldpc from C++

`ldpc-decode` is a C++ program that decodes files of detection events without starting Python. This page builds it, decodes
a surface code with it, and then shows how to call the library from your own C++ program.

## Building `ldpc-decode`

```bash
git clone --branch v3.0.0 https://github.com/qec-codes/ldpc
cmake -S ldpc -B build -DLDPC_BUILD_CLI=ON
cmake --build build --target ldpc-decode --parallel 4
```

- You need CMake 3.18 or newer and a C++20 compiler such as GCC 11 or Clang 14. See
  [Building from source](installation.md#building-from-source) for compilers on macOS and Windows.
- The program selects AVX-512, AVX2 or NEON code when it runs, so you do not need `-march=native`.
- The program needs OpenMP. On macOS run `brew install libomp`.
- On Windows add `-G "MinGW Makefiles"` to the first `cmake` command. Keep the `bin` folder of llvm-mingw on the `PATH` when
  you build and when you run the program, because it holds the C++ and OpenMP libraries.
- To decode on a GPU, add `-DLDPC_ENABLE_CUDA=ON` and pass `--backend cuda` to `ldpc export`. The Python package must be
  [built with CUDA](gpu.md#building-with-cuda) too.

## Decoding detection events

Sample a surface code with Stim. Then write its decoder to a file with `ldpc export`, which comes with the Python package
and takes the same decoder options as [`ldpc predict`](usage.md#decoding-a-file-from-the-command-line):

```bash
stim gen --code surface_code --task rotated_memory_x --distance 5 --rounds 20 \
    --after_clifford_depolarization 0.001 --out circuit.stim
stim detect --in circuit.stim --shots 100000 --out shots.b8 --out_format b8 \
    --obs_out flips.b8 --obs_out_format b8
ldpc export --circuit circuit.stim --out decoder.json
```

Choose the decoder when you export. `decoder.json` then holds the circuit's error model, the method, all its settings and,
for sector passing, the sector of each detector.

| Decoder | Options of `ldpc export` |
| --- | --- |
| `Vibe` with sector passing, eight paths | None, this is the default |
| BP+LSD or BP+OSD with sector passing, one path | `--decoder bp_lsd --method sector_passing` or `--decoder bp_osd --method sector_passing` |
| BP+LSD, BP+OSD or BP on the whole matrix | `--decoder bp_lsd`, `--decoder bp_osd` or `--decoder bp` |

Use the same file for as many shots as you like:

```bash
# Write the predicted logical flips of every shot
build/ldpc-decode decoder.json --in shots.b8 --out predictions.b8

# Compare them with the true flips and print MISTAKES / SHOTS
build/ldpc-decode decoder.json --in shots.b8 --obs_in flips.b8

# Decode each shot as it arrives and write its prediction at once
cat shots.b8 | build/ldpc-decode decoder.json --one_by_one --in_format b8 --out_format b8 > predictions.b8
```

A `b8` file holds one row of bits per shot, with eight bits in each byte and the first bit lowest. A shot of this circuit has
480 detectors and one observable, so it takes 60 bytes in `shots.b8` and one byte in `predictions.b8`.

| Option | Meaning |
| --- | --- |
| `--in`, `--out` | Detection events and predictions (standard input and output if omitted) |
| `--obs_in` | True flips. The program then prints `MISTAKES / SHOTS` instead of the predictions |
| `--in_includes_appended_observables` | Every shot ends with its true flips. The program also prints the number of mistakes to standard error |
| `--in_format`, `--out_format`, `--obs_in_format` | `b8` or `01`, when not given by the file extension. The default for pipes is `01` |
| `--num_threads` | Number of CPU threads |
| `--one_by_one` | Decode one shot at a time |
| `--warm_up` | Number of random shots to decode first (1,000 with `--one_by_one`, otherwise 0) |

- With `--one_by_one` the program prints `ready` to standard error when it can take the first shot, and the median and mean
  time per shot when the input ends. The median is that of the last 1,048,576 shots.
- The predictions are the same as those of `ldpc predict`. With `member_cutoff="arrival"` they can differ from run to run in
  both programs.
- Export again when you change the circuit, the noise or the version of ldpc.
- To export a decoder that you tuned in Python, save its `configuration()` as JSON and pass the file with `--config`. This
  does not work with [a custom `partition`](results.md#saving-and-loading-a-configuration).
- In Windows PowerShell pass `b8` files with `--in`, because its pipes change binary data.
- Use `ldpc predict` for [windows](windows.md), `precision="f64"`, `Vibe` on a whole matrix, and the other decoders on a
  whole matrix with `precision="i16"` or `"i8"`, or with `repair_memory` on CUDA.

## Calling the library

To decode inside your own program, clone the repository into your project with the `git` command above, add it to
`CMakeLists.txt` and link `ldpc::core`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_decoder CXX)
add_subdirectory(ldpc)  # the clone of the repository
add_executable(matrix matrix.cpp)
target_link_libraries(matrix PRIVATE ldpc::core)
```

Configure with `-DCMAKE_BUILD_TYPE=Release`. Much of the decoder code is compiled with your program and is many times slower
without optimisation. On macOS add `-DOpenMP_ROOT="$(brew --prefix libomp)"`, and on Windows `-G "MinGW Makefiles"` with
llvm-mingw on the `PATH` as above. Without OpenMP a batch uses only one thread.

This program uses the settings of `ldpc.BpLsdDecoder(H, channel_probs=0.05, refinement=32)` in Python:

```cpp
#include <cstdint>
#include <iostream>
#include <vector>

#include "ldpc/ldpc.hpp"

int main() {
    // The matrix {{1, 1, 0}, {0, 1, 1}} in compressed sparse row (CSR) form
    ldpc::PCM checks(2, 3, {0, 2, 4}, {0, 1, 1, 2});
    ldpc::PCM observables(1, 3, {0, 1}, {0});

    ldpc::BpOptions<float> bp;
    bp.max_iterations = 30;
    ldpc::LsdOptions<float> lsd;
    lsd.lsd_refine = 32;
    ldpc::BpLsdDecoder<float> decoder(checks, {0.05f, 0.05f, 0.05f}, bp, lsd,
                                      /*bit_order=*/nullptr, /*check_order=*/nullptr,
                                      ldpc::LlrHistoryMode::RoundMinimum);
    decoder.set_logical_observables(observables);

    // One shot
    std::vector<std::uint8_t> syndrome = {1, 0};
    for (int bit : decoder.decode(syndrome)) std::cout << bit << ' ';
    std::cout << "flips " << int(decoder.decode_logical(syndrome)[0]) << '\n';

    // A batch
    std::vector<std::vector<std::uint8_t>> shots = {{1, 0}, {1, 1}, {0, 0}}, flips;
    decoder.batch_decode_logical(shots, flips, /*out_iters=*/nullptr, /*num_threads=*/4);
    for (const auto& row : flips) std::cout << int(row[0]) << '\n';
}
```

- `decode` returns the errors and `decode_logical` returns the flipped observables. Both return a reference to a row
  inside the decoder, which the next call overwrites.
- `batch_decode` and `batch_decode_logical` read and write your vectors directly. Pass 0 for `num_threads` to use every
  core.
- `update_llrs(llrs)` changes the probabilities between shots. It takes one `log((1 - p) / p)` value from 1e-5 to 27 per
  column and does not check them.
- A decoder handles one call at a time. If your program decodes from several threads, use one decoder per thread.
- `SectorDecoder` in `ldpc/decoders/sector/sector_decoder.hpp` decodes a circuit in [sectors](sector_passing.md).
  [`cli/ldpc_decode.cpp`](../cli/ldpc_decode.cpp) shows how to build it from the file that `ldpc export` writes.
- `BpOsdDecoder` works in the same way as `BpLsdDecoder`. Sliding windows and higher orders have their own headers in
  [`src_cpp/ldpc/decoders`](../src_cpp/ldpc/decoders).
