# Building GCORE

## Requirements

- CMake 3.24 or newer
- A C++17-compatible compiler
- Optional CUDA Toolkit installation for CUDA development work

The initial runtime core is host-only. It does not include CUDA headers or link CUDA libraries.

## Configure

Host-only configuration:

```bash
cmake -S . -B build -DGCORE_ENABLE_CUDA=OFF
```

Default configuration attempts to detect a CUDA compiler but continues when one is unavailable:

```bash
cmake -S . -B build
```

CUDA detection in this version is informational. It does not yet build a CUDA backend target.

## Build

```bash
cmake --build build --parallel
```

## Run tests

```bash
ctest --test-dir build --output-on-failure
```

## Windows

Use a Visual Studio developer environment and a CMake generator compatible with the installed Visual Studio version:

```powershell
cmake -S . -B build -DGCORE_ENABLE_CUDA=OFF
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## CUDA development status

The repository currently retains an experimental NVRTC / nvPTXCompiler benchmark at the root. It is intentionally excluded from the default build. Before integrating it into a supported benchmark target, the work must include:

- Output correctness validation against a CPU reference.
- CUDA event timing and repeatable measurement.
- Multi-block and workload-size scaling.
- Explicit GPU architecture selection and compatibility checks.
- Error-path cleanup and resource lifetime handling.
- Inspection of generated machine code to confirm asynchronous copy lowering.

Do not interpret the existing benchmark's cycle counter output as whole-GPU throughput.

## Build policy

- Keep CUDA-specific headers out of `include/gcore` public core interfaces.
- Gate backend implementation targets on detected toolkit components.
- Keep tests runnable without a GPU.
- Treat benchmark results as valid only when correctness checks pass.
