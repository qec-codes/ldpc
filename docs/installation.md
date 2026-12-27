# Installation

Install `ldpc` with pip and check that it runs:

```bash
python -m pip install ldpc
python -c "import ldpc; print(ldpc.simd_backend())"
```

Wheels are available for Python 3.10 to 3.15 on Linux (x86-64 and Arm, glibc 2.28 or newer), macOS (Apple silicon and Intel,
macOS 11 or newer) and Windows (x86-64). To use CUDA, [build the package from the repository](gpu.md#building-with-cuda) on
Linux.

The library itself needs only NumPy. To use Stim circuits, Sinter or the manual examples, install Stim, Sinter and SciPy:

```bash
python -m pip install "ldpc[examples]"
```

On Arm Linux and with Python 3.15, installing Stim needs a C++ compiler.

## Vector instructions

`ldpc.simd_backend()` returns the best vector instruction set on your machine (`avx512`, `avx2`, `neon` or `scalar`).
Decoders use it automatically. On Windows, `avx512` is tested under Wine only. Pass `backend="avx2"` to a decoder to avoid
`avx512`.

## Windows with Smart App Control

The Windows binaries are unsigned. On Windows 11, Smart App Control may block them, causing `import ldpc` to fail with:

```text
ImportError: DLL load failed while importing _core: An Application Control policy has blocked this file.
```

Run `ldpc` in [WSL](https://learn.microsoft.com/windows/wsl/), where pip installs the Linux wheel. Version 2.4.1
(`python -m pip install ldpc==2.4.1`) is an option if Windows loads its binaries, which are also unsigned. Windows cannot
exempt one program while Smart App Control [is on][sac]. Turning it off is up to you and reduces protection for every program
on the PC.

[sac]: https://support.microsoft.com/topic/what-is-smart-app-control-285ea03d-fa88-4d56-882e-6698afdb7003

## Building from source

You need Git and a C++20 compiler. pip fetches the source and CMake. Remove an installed `ldpc` first, because pip keeps a
package of the same version:

```bash
python -m pip uninstall -y ldpc
python -m pip install "ldpc[examples] @ git+https://github.com/qec-codes/ldpc"
```

On Alpine Linux run `apk add build-base linux-headers python3-dev` first.

On macOS, Xcode 16.3 or later is required for `std::atomic_ref`. Run `brew install libomp` first, or batches use one thread.
A source build and PyTorch from PyPI cannot share a process because both load an OpenMP runtime. The `ldpc` wheel can.

On Windows, use Clang from [llvm-mingw](https://github.com/mstorsjo/llvm-mingw/releases). See `.github/workflows/wheels.yml`
in the repository for every step, including building the OpenMP runtime.
