# GCORE

**GPU Compute Orchestration & Runtime Engine**

GCORE is a modular compute runtime intended to provide a consistent foundation for GPU execution, asynchronous pipelines, device memory management, kernel loading, scheduling, and performance analysis.

The project is being developed incrementally. The current foundation establishes a small C++ runtime core that can be built and tested without a GPU. CUDA support is optional at configuration time; CUDA execution components will be added behind explicit backend interfaces as they become testable.

## Current status

- [x] Initial repository and project identity
- [x] Host-buildable C++ runtime lifecycle
- [x] Backend abstraction boundary
- [x] CMake build and CTest integration
- [ ] CUDA backend implementation
- [ ] Pipeline engine and correctness suite
- [ ] Device memory subsystem
- [ ] Kernel compilation and registry
- [ ] Scheduler and profiler

## Architecture direction

```text
Application
    |
GCORE Runtime API
    |
Execution / Pipeline / Memory / Kernel Registry
    |
Scheduler and Backend Interfaces
    |
CUDA Backend (planned) | Future backends (not committed)
    |
GPU Hardware
```

The runtime core must remain independent of CUDA headers. Backend-specific dependencies belong in backend implementation targets, not in public core interfaces.

## Build

Requirements:
- CMake 3.24 or newer
- A C++17-compatible compiler
- CUDA Toolkit only when building future CUDA-specific components

```bash
cmake -S . -B build -DGCORE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CUDA compiler detection is optional and does not currently enable a CUDA execution target.

See [docs/build.md](docs/build.md) for configuration details and development conventions.

## Existing CUDA experiment

The original `Download pipeline_bench_fixed.cpp` file is retained as an experimental baseline. It is not part of the default build. Its correctness checks, timing methodology, architecture selection, and multi-block behavior must be strengthened before it is used to support performance claims.

## Development principles

1. Correctness before performance.
2. Explicit ownership and lifecycle.
3. Backend isolation.
4. Reproducible benchmarks.
5. Optional hardware dependencies.
6. Tests before deployment.

## License

No license has been declared yet. Until a license is added, the repository's contents remain subject to the default copyright terms.
