# Third-party notices

ldpc is released under the MIT licence ([LICENSE](LICENSE)). This page lists the third-party material that a built
wheel carries and that the source tree tracks, each with its licence and the notice that licence requires. The BSD and
MIT notices follow the tables in full. A wheel carries this page and the files of `licenses/` in its
`.dist-info/licenses/` folder.

## Compiled into a wheel

| Component | Carried by | Licence | Notice |
| --- | --- | --- | --- |
| nanobind | every wheel: its core library is compiled statically into `_core`, `_order` and `_mod2` | BSD-3-Clause | [below](#nanobind) |
| tsl::robin_map | every wheel, inside nanobind's core library | MIT | [below](#tslrobin_map) |
| CUB (NVIDIA CCCL) | CUDA builds: block load and radix sort in `src_cpp/ldpc/decoders/lsd/gpu/radix_runs.cuh` | BSD-3-Clause | [below](#cub) |
| Thrust (NVIDIA CCCL) | CUDA builds: iterators in the same header | Apache-2.0 | [text](licenses/LLVM-openmp.txt) |
| libcu++ (NVIDIA CCCL) | CUDA builds: `cuda/atomic` | Apache-2.0 WITH LLVM-exception | none in object code |
| libc++, libc++abi, libunwind, compiler-rt (LLVM) | Windows wheels: linked statically into each module | Apache-2.0 WITH LLVM-exception | none in object code |
| MinGW-w64 runtime | Windows wheels: start-up and support code of each module and library | several, permissive | [notices](licenses/mingw-w64-runtime.txt) |

[licenses/LLVM-openmp.txt](licenses/LLVM-openmp.txt) holds the whole Apache License 2.0, which is the text for Thrust
and for the circuits below, and after it the LLVM exception. That exception lifts the notice conditions of libcu++ and of
LLVM's runtimes for code compiled into an object form.

## Bundled only by a repaired wheel

`auditwheel` or `delocate` copies the shared libraries an extension needs into a repaired wheel; a plain
`pip wheel .` bundles none of them, except on Windows, where the build itself puts the OpenMP runtime into the package.

| Library | Licence | If bundled |
| --- | --- | --- |
| GNU `libgomp` (Linux) | GPL-3.0-or-later WITH GCC-exception-3.1 | [licence](licenses/libgomp-GPL-3.0.txt), [exception](licenses/GCC-exception-3.1.txt) |
| LLVM `libomp` (macOS, Windows) | Apache-2.0 WITH LLVM-exception | [licence text](licenses/LLVM-openmp.txt), in every wheel |
| CUDA runtime `libcudart` (CUDA builds) | NVIDIA CUDA Toolkit EULA | redistributable under its Attachment A; stays under the EULA |

The GCC exception permits a wheel under the MIT licence to carry `libgomp`.

The macOS wheel bundles release 22.1.1 of LLVM's runtime with two changes: `openmp/runtime/src/kmp_runtime.cpp`
registers the library as `__LDPC_REGISTERED_LIB_` in place of `__KMP_REGISTERED_LIB_`, and the library exports its C
entries alone. It then runs in one process with another copy of the runtime, such as PyTorch's. The Windows wheel
carries the same release with the first change, as `ldpc-omp.dll`.

`libcudart` stays under NVIDIA's EULA, outside this project's MIT licence, and a distribution that bundles it keeps
the EULA's distribution terms. A wheel that depends on the `nvidia-cuda-runtime` wheel instead bundles nothing.

## Tracked in the source tree

| Material | Source | Licence | Notice |
| --- | --- | --- | --- |
| `stim_circuits/superdense_uniform/` | output of quantumlib/chromobius | Apache-2.0 | [text](licenses/LLVM-openmp.txt) |
| `stim_circuits/bb_uniform/` | output of gongaa/SlidingWindowDecoder | MIT | [below](#slidingwindowdecoder) |

[stim_circuits/README.md](stim_circuits/README.md) says how the files of each family were made.

## Binary matrix utilities

The public names and conventions for binary check matrices follow ldpc v2, and `python/ldpc/protograph.py` is adapted
from its module of that name, copyright (c) 2024 Joschka Roffe,
under the [MIT licence](LICENSE).

## Runtime and optional dependencies

NumPy (BSD-3-Clause) is the one runtime dependency; pip installs it beside the package. The optional extras (Stim and Sinter,
Apache-2.0; SciPy, BSD-3-Clause; pytest, MIT) and the build tools (scikit-build-core, Apache-2.0;
hatch-fancy-pypi-readme, MIT; CMake, BSD-3-Clause) are not carried by a wheel. All of these licences permit use with
MIT-licensed code.

## Notice texts

### nanobind

```text
Copyright (c) 2022 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### tsl::robin_map

```text
MIT License

Copyright (c) 2017 Thibaut Goetghebuer-Planchon <tessil@gmx.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### SlidingWindowDecoder

```text
MIT License

Copyright (c) 2024 Anqi Gong

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### CUB

```text
Copyright (c) 2010-2011, Duane Merrill.  All rights reserved.
Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
   *  Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
   *  Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
   *  Neither the name of the NVIDIA CORPORATION nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
