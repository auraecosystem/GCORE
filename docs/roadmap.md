# GCORE Roadmap

## Milestone 0.2 — Hybrid foundation
- [x] Vendor-neutral C++ runtime and backend lifecycle.
- [x] Typed GCORE-IR value and operation model.
- [x] Linear, neural, symbolic, and general engine domains.
- [x] Graph dependency and metadata validation.
- [ ] Host CI and broader compiler coverage.
- [ ] Stable public API review.

## Milestone 0.3 — Linear engine
- [x] Contiguous float32 tensor descriptors.
- [x] CPU reference matrix multiplication, elementwise addition, and ReLU.
- [x] Numerical correctness and invalid-input tests.
- [ ] Shape/type inference integrated with GCORE-IR.
- [ ] Non-contiguous views, broadcasting, and additional dtypes.
- [ ] Optional CUDA kernels behind the backend interface.

## Milestone 0.4 — CPU GCORE-IR execution
- [x] Bind graph inputs to validated host tensors.
- [x] Execute linear matmul, add, and relu in graph order.
- [x] Materialize intermediate graph values.
- [x] Validate runtime tensor shapes against IR metadata.
- [x] Publish outputs only after successful graph completion.
- [x] Separate backend-neutral Executor contract from CpuExecutor.
- [x] Add move-only host memory buffers with explicit allocation ownership.
- [ ] Integrate Tensor storage with MemoryResource.
- [ ] Add device-memory and transfer contracts.
- [ ] Memory planning and safe intermediate-buffer reuse.

## Milestone 0.5 — Neural engine
- Model and parameter object descriptors.
- Dense, activation, normalization, and reduction operators.
- Forward execution and gradient representation.
- Model graph import/export boundary.

## Milestone 0.6 — Symbolic engine
- Typed expression tree.
- Constant folding and safe rewrite rules.
- Symbolic differentiation and constraint primitives.
- Separate symbolic transformations from floating-point execution.

## Milestone 0.7 — Computational database
- Versioned object catalog.
- Model, tensor, dataset, kernel, and graph metadata.
- Binary payload storage interface.
- Execution ledger and provenance records.

## Milestone 0.8 — Hybrid planner
- Graph partitioning by engine domain.
- Backend capability discovery.
- Memory/transfer-aware execution plans.
- Conservative fusion with numerical-equivalence tests.

## Milestone 0.9 — GQL and workload API
- Parser and typed query representation.
- Catalog inspection and object registration.
- Declarative workload execution.
- Explain-plan and execution trace interfaces.

## Release gates

A milestone is complete only when public APIs are documented, host tests pass, failure paths are tested, and accelerator-specific claims are verified on supported hardware. GPU performance claims require reproducible benchmark results and recorded device/toolchain details.
