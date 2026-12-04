# GCORE

**General Computational Resource Engine**

GCORE is a computational database and execution platform for linear, neural, symbolic, and general-purpose workloads. Its purpose is to make models, tensors, datasets, mathematical structures, kernels, and executable workloads first-class computational objects.

The platform is organized around three foundations:

1. **Computational database** — catalog and manage computational objects and their provenance.
2. **GCORE-IR** — represent typed operations and dependencies in one engine-neutral graph.
3. **Hybrid execution** — plan and execute graph segments through linear, neural, symbolic, and general-purpose engines on available compute backends.

CUDA is an initial NVIDIA GPU backend, not the definition of GCORE. Public core interfaces remain vendor-neutral and the host build does not require a GPU.

## Current implementation

- [x] C++17 host runtime and backend lifecycle boundary.
- [x] Typed GCORE-IR graph with linear, neural, symbolic, and general engine domains.
- [x] Graph dependency, value-reference, and shape metadata validation.
- [x] CMake and CTest host test targets.
- [x] Float32 tensor descriptors with contiguous row-major strides.
- [x] CPU reference matrix multiplication, elementwise addition, and ReLU.
- [x] CPU GCORE-IR executor for linear matmul, add, and relu operations.
- [x] Graph input binding, runtime shape checks, intermediate value materialization, and failure-safe output publication.
- [ ] Neural model and operator subsystem.
- [ ] Symbolic expression engine.
- [ ] Computational object catalog and persistent storage.
- [ ] Hybrid planner and execution scheduler.
- [ ] CUDA backend and GPU execution.
- [ ] GQL query language.

See docs/architecture.md for the architecture and docs/roadmap.md for staged milestones.

## Build and test

Requirements:
- CMake 3.24 or newer
- C++17-compatible compiler

```bash
cmake -S . -B build -DGCORE_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CUDA compiler detection is optional and does not yet enable a CUDA execution target. The linear reference operators currently execute on the host and use contiguous float32 tensors.

## Existing CUDA experiment

The repository's CUDA pipeline benchmark remains an experimental baseline and is not part of the default host build. It will be integrated only after correctness, architecture compatibility, and reproducible benchmark validation are established.

## Development principles

1. Security before features.
2. Simplicity before complexity.
3. Working code before optimization.
4. Tests before deployment.
5. Documentation before release.
6. Correctness before performance claims.
7. Backend isolation and explicit resource ownership.

## License

No license has been declared yet. Until a license is added, the repository's contents remain subject to the default copyright terms.
