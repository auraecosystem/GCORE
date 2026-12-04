# GCORE Architecture

## Product definition

GCORE (General Computational Resource Engine) is a computational database and execution platform for linear, neural, symbolic, and general-purpose workloads. Its database manages computational objects; its intermediate representation makes operations composable; its execution planner maps validated graphs onto available compute resources.

GCORE is not a CUDA replacement or a neural-network-only framework. CUDA is an initial NVIDIA GPU backend. The public core remains vendor-neutral and host-buildable.

## Architectural invariants

1. One computational model: all engines exchange typed values and operations through GCORE-IR.
2. Backend isolation: public headers do not expose CUDA or vendor-specific types.
3. Database/runtime separation: persistence and catalog metadata do not own device execution state.
4. Explicit resource lifetime: memory, streams, contexts, and compiled artifacts have defined ownership.
5. Correctness before optimization: graph validation and operation semantics precede fusion or scheduling.
6. Reproducibility: model, dataset, graph, backend, and execution configuration versions are traceable.

## Logical layers

### Computational database

The catalog registers models, tensors, datasets, symbolic expressions, kernels, graph definitions, and execution records. Large binary payloads such as model weights are stored separately from catalog metadata. The first milestone establishes interfaces and metadata contracts; it is not yet a production storage engine.

### GCORE-IR

GCORE-IR is a typed, append-only directed acyclic graph representation. Each operation declares an engine domain (linear, neural, symbolic, or general), an opcode, input value identifiers, and an output identifier and type.

The initial implementation validates value references, operation metadata, and topological dependency order. Shape inference, layouts, quantization metadata, control flow, and serialization are future extensions.

### Computational engines

- Linear: matrix/vector algebra, tensor transforms, sparse operations, and numerical solvers.
- Neural: model layers, forward/backward execution, autodifferentiation, training and inference.
- Symbolic: expression trees, rewriting, symbolic differentiation, logic and constraints.
- General: custom operators, user kernels and non-model parallel algorithms.

Engines define operation semantics and lower operations to backend-capable kernels. They do not directly own hardware contexts.

### Linear engine implementation

The initial linear API provides owned contiguous row-major float32 tensors with explicit shapes, strides, and element counts. The CPU reference operators are rank-2 matrix multiplication, same-shape elementwise addition, and ReLU. Matrix multiplication validates rank and inner dimensions before allocation. These routines are correctness baselines, not optimized BLAS implementations. Non-contiguous views, broadcasting, mixed precision, sparse formats, and device-resident tensors are not yet supported.

### CPU graph executor

The first executor binds GCORE-IR input identifiers to host tensors, validates their declared float32 shapes, and evaluates linear matmul, add, and relu nodes in graph order. It materializes intermediate values and publishes the result map only after the complete graph succeeds. Unsupported engine domains and opcodes return explicit not_supported statuses; the executor does not silently reinterpret them.

This is a reference execution path, not yet a general scheduler. It does not perform graph partitioning, kernel fusion, memory reuse, asynchronous execution, or device placement.

### Hybrid planner and executor

The planner validates graph dependencies, chooses legal engine implementations, estimates transfer and execution costs, and produces an execution plan. The executor manages dependencies, memory placement, synchronization, and result materialization. Initial releases should use conservative scheduling before cost-based optimization.

### Resource runtime and backends

The runtime owns backend lifecycle and provides abstractions for devices, allocations, streams, events, and kernel launches. CPU execution is the host baseline. CUDA is the first accelerator implementation. Additional backends must satisfy the same contracts and tests.

## Current implementation boundary

The current host implementation includes a C++17 runtime, a vendor-neutral backend interface, typed GCORE-IR graph construction and validation, contiguous float32 tensor operations, and a CPU executor for the linear IR subset.

It does not yet implement a persistent database, query language, neural operator library, symbolic algebra engine, CUDA execution backend, training system, or automatic graph optimizer. Those remain roadmap items.
