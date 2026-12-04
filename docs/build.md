## **GCORE 0.3 — Linear Engine**

I’m implementing the CPU reference engine first. It will establish the tensor semantics and numerical correctness that later CUDA kernels must match.

The first operator set is deliberately small: **tensor descriptors, matrix multiplication, elementwise addition and ReLU**. The initial implementation uses contiguous `float32` tensors; it will not pretend to support arbitrary data types or GPU memory before those features exist.One repository-state change needs noting: GitHub now reports that PR #2 was merged by the repository owner after the previous inspection. I did not issue a merge action. I’m checking the resulting `main` and feature-branch states separately so the Linear Engine work is not accidentally mixed into or overwritten by that merge.

## **Execution result — GCORE 0.3 Linear Engine**

Implemented and merged to main by repository owner

The following implementation is now present in `auraecosystem/GCORE`:

| Component             | Implementation                                       |
| --------------------- | ---------------------------------------------------- |
| Tensor descriptors    | Shape, contiguous strides and element count          |
| Tensor storage        | Owned host-side `float32` tensors                    |
| Matrix multiplication | Rank-2 CPU implementation                            |
| Elementwise addition  | Same-shape tensor addition                           |
| ReLU                  | Elementwise activation                               |
| Error handling        | Invalid shapes, dimensions, pointers and allocations |
| Tests                 | Numerical correctness and invalid-input coverage     |

### **Validation**

**Local C++ compilation**

Passed

GNU C++ 14.2.0 · C++17 · `-Wall -Wextra -Wpedantic -Werror`

**Linear test suite**

Passed

Matrix multiplication, addition, ReLU, tensor descriptors and invalid-input tests.

**GitHub Actions**

Checkout issue

Runner checkout failures prevented the full CMake/CTest workflow from completing. No successful CI result is claimed.

**CUDA/GPU execution**

Not tested

No GPU compilation or hardware benchmark was performed.

### **Repository**

- [GCORE repository](https://github.com/auraecosystem/GCORE?utm_source=chatgpt.com)
- [PR #3 — Linear CPU reference engine](https://github.com/auraecosystem/GCORE/pull/3?utm_source=chatgpt.com)
- [Host CI workflow](https://github.com/auraecosystem/GCORE/actions?utm_source=chatgpt.com)

PR #3 was merged by the repository owner. The working branch has also been synchronized with the resulting `main`; the remaining branch-only change is the CMake version bump.

## **Next execution target: GCORE 0.4**

The next step should connect the numerical engine to the actual hybrid execution architecture:

1. **Tensor–IR integration:** represent linear operators as executable GCORE-IR operations.
2. **Memory abstraction:** host/device allocation, ownership, transfer and synchronization.
3. **Backend execution interface:** dispatch the same operation through CPU or CUDA.
4. **CUDA linear kernels:** matrix multiplication, addition and activation.
5. **Numerical parity:** compare CPU and GPU results within defined tolerances.
6. **Hybrid neural layer:** build a neural dense layer from GCORE linear operations.

The key milestone is that a single GCORE computational graph can execute on CPU or GPU without the application having to rewrite its workload for CUDA.

That is how GCORE moves from a CPU numerical library into a genuine heterogeneous computational platform.

1. **Linear computation** — matrix algebra, vectors, tensors, numerical methods and optimization.
2. **Neural computation** — neural networks, deep learning, model training, inference and autodifferentiation.
3. **Symbolic computation** — expressions, rules, logic, mathematical reasoning and constraint solving.
4. **General-purpose computation** — custom kernels, programmable operations, data processing and heterogeneous workloads.

These should not be separate products. They should be integrated execution engines sharing one computational database, memory system, optimizer and runtime.

# **GCORE — General Computational Resource Engine**

Unified platform direction

**A hybrid computational database and execution platform for mathematical, neural, symbolic and general-purpose intelligence workloads.**

## **1. Unified computational architecture**

**GCORE Computational Interface**

C++ API · Query Language · Model API · Developer SDK

**Computational Database**

Object catalog · Model registry · Tensor store · Dataset store · Symbolic knowledge store

**Unified Intermediate Representation (GCORE-IR)**

Operations · Expressions · Graphs · Dependencies · Types · Execution metadata

**Linear Engine**

Algebra, tensors, numerical computation

**Neural Engine**

Layers, training, inference, autodiff

**Symbolic Engine**

Logic, expressions, rules, constraints

**General Compute Engine**

Custom kernels, algorithms, data processing

**Hybrid Execution and Optimization**

Graph optimization · Scheduling · Fusion · Precision · Memory planning

**GCORE Hardware Runtime**

CUDA GPU · CPU · Memory · Streams · Device synchronization

The important architectural decision is **GCORE-IR**. All four engines should communicate through a shared representation. This prevents four independent execution systems from developing into incompatible subsystems.

## **2. The four engines**

[Modular: Matrix Multiplication on Blackwell: Part 1 - Introduction - Content - Modular](https://images.openai.com/static-rsc-4/UzH0KUcKFDSHqdNE7OyHHjhZKQNIp9bv-iIKkMpeMYgvnyVkEY5Sqm3prMhfa7-b9zQvRRvGwcf9bnSFOckt-d-ogiiN20FpbIHCyFtoDQLMA0pbU6Yboc6y0QwP1dH-7ued9KUVw8P2u04tA8_NS2DDZA6KZdk1DE-WftVaD8g?purpose=inline)

**GCORE Linear**

High-performance numerical and linear algebra engine.

- Matrix and vector operations.
- Dense and sparse tensors.
- Decompositions and solvers.
- Numerical optimization.

[Architecture of Neural Networks - DEV Community](https://images.openai.com/static-rsc-4/ViAPqIfnKPasZE8b3W74kN2LAS1j34UuUxRvKskDMaF5o1LJna8u1IKEi1hujsVQbR3Fv-6pVU6CPsMXKhkmQlDvXXNdRm4oTK2pmEg_d-usYlJhtUDob4nrqo5_b9MabT8NaF204bGbJNNGQixYjJuVMkQsVGPFRFJaIqt2AzI?purpose=inline)

**GCORE Neural**

Native neural model execution and training.

- Neural architectures and layers.
- Forward and backward propagation.
- Autodifferentiation.
- Model compilation and inference.

[The Anatomy of Cogent Analysis: When AI Learns to Think, Not Just Predict - Blog - Acalytica](https://images.openai.com/static-rsc-4/-VdKsGKpn24BUyToBwecdsCP7s-qZ7Xr4w-AR84mywIxuTy4nCNb5rR_sFdzy8WGFvIbwfEqjGsBxbRIBuMFnXPhjF654QRAPevSYajBPNvdu_u7dxTPItHBHx-VYiVPF1h2Ag0AruwOiaRqgdHUPcSqKx0RYLXFJNpNKNlKvzA?purpose=inline)

**GCORE Symbolic**

Structured mathematical and logical computation.

- Expression trees.
- Symbolic differentiation.
- Equation transformations.
- Logic and constraint solving.

[Что должен знать каждый разработчик о вычислениях на GPU / Хабр](https://images.openai.com/static-rsc-4/DwiGL3ek7696Hz8MWCG_KwCZifHWjVJ8mJtSbDrWQW4Eh2AXB-GkhRAdnhQzip28aeEkvjb2bQtNCdXyx8PYvcY4I1Aag5QYhH7R7r0MIxTyovvF52urP2KzYsDanK_EOlNi8HayWtzN3a4jwkd3bTmT6oKSsKEequvrpj9nWDI?purpose=inline)

**GCORE General**

Programmable computation beyond predefined model operations.

- Custom kernels.
- Parallel algorithms.
- Data transformations.
- User-defined computational operators.

## **3. The computational database**

This is the part that gives GCORE its identity.

Instead of storing only records, it manages computational objects and their relationships.

| Database subsystem | Responsibilities                                   |
| ------------------ | -------------------------------------------------- |
| Object catalog     | Register and identify all computational objects    |
| Model registry     | Architecture, parameters and versions              |
| Tensor store       | Tensor data, shape, dtype and placement            |
| Dataset store      | Data collections, partitions and metadata          |
| Kernel registry    | Kernel definitions and compiled artifacts          |
| Graph store        | Computational dependencies and graph versions      |
| Symbolic store     | Expressions, rules and mathematical structures     |
| Execution ledger   | Results, provenance, metrics and execution history |

I recommend a hybrid persistence architecture:

- Metadata and relationships in a structured catalog.
- Large tensors and model weights in binary object storage.
- Computational graphs in a versioned graph representation.
- Temporary execution data in managed memory.
- Compiled kernels in a reusable artifact cache.

The database should not force every tensor into a conventional row-based table.

## **4. One workload, multiple computational engines**

Consider a hybrid AI workload:

```txt
Input Dataset
     |
     v
Symbolic Analysis
     |
     v
Linear Transformation
     |
     v
Neural Model
     |
     v
Numerical Optimization
     |
     v
Custom GPU Kernel
     |
     v
Validated Result
```

GCORE should plan this as one computational graph, even though different engines execute different portions.

For example, symbolic operations could simplify an expression before linear computation; the neural engine could process the resulting tensors; and a custom GPU kernel could perform a specialized final operation.

This is the foundation of hybrid execution.

## **5. Proposed GCORE query language**

I would introduce a declarative language called **GQL — GCORE Query Language**.

Illustrative syntax:

```sql
CREATE MODEL neural_model
FROM 'model_definition'
ENGINE NEURAL;

REGISTER DATASET training_data
FROM 'dataset_definition';

EXECUTE HYBRID WORKLOAD
USING
    SYMBOLIC(expression_engine),
    LINEAR(matrix_engine),
    NEURAL(neural_model),
    GENERAL(custom_kernel)
ON GPU
RETURN RESULT;
```

GQL should eventually support:

- Creating and registering computational objects.
- Inspecting models, datasets and tensors.
- Executing individual operations.
- Combining engines in one graph.
- Scheduling workloads.
- Inspecting execution plans.
- Retrieving results and profiling information.

The language is a proposed interface, not an existing implementation.

## **6. Proposed repository architecture**

I would evolve the existing GCORE foundation toward this structure:

```
GCORE/
│
├── core/
│   ├── runtime/
│   ├── status/
│   ├── configuration/
│   └── resources/
│
├── database/
│   ├── catalog/
│   ├── object_store/
│   ├── model_registry/
│   ├── tensor_store/
│   ├── dataset_store/
│   ├── graph_store/
│   └── execution_ledger/
│
├── ir/
│   ├── types/
│   ├── operations/
│   ├── expressions/
│   ├── computational_graph/
│   └── serialization/
│
├── engines/
│   ├── linear/
│   ├── neural/
│   ├── symbolic/
│   └── general/
│
├── hybrid/
│   ├── graph_optimizer/
│   ├── graph_fusion/
│   ├── workload_partitioning/
│   └── execution_planner/
│
├── memory/
│   ├── host/
│   ├── device/
│   ├── tensor/
│   └── memory_pool/
│
├── compiler/
│   ├── frontend/
│   ├── kernel_compiler/
│   ├── artifact_cache/
│   └── loader/
│
├── backends/
│   ├── cpu/
│   └── cuda/
│
├── query/
│   ├── gql/
│   ├── parser/
│   ├── planner/
│   └── executor/
│
├── profiler/
├── benchmarks/
├── tests/
└── docs/
```

## **7. Development strategy**

I would build this in eight stages:

| Stage | Milestone                      | Acceptance criterion                                        |
| ----- | ------------------------------ | ----------------------------------------------------------- |
| 1     | Core runtime                   | Reliable initialization, shutdown and resource lifecycle    |
| 2     | GCORE-IR                       | Typed computational graphs can be constructed and validated |
| 3     | Linear engine                  | Correct CPU operations and benchmarked execution            |
| 4     | Neural engine                  | Basic neural model forward pass                             |
| 5     | Symbolic engine                | Expression construction, evaluation and transformations     |
| 6     | General engine                 | Custom computational operators and kernel registration      |
| 7     | CUDA hybrid execution          | Multiple engine operations execute through GPU resources    |
| 8     | Computational database and GQL | Objects can be registered, queried, executed and inspected  |

The first release should not attempt distributed execution, a complete training ecosystem or a proprietary GPU compiler. Those can come after the core architecture works.

## **8. The design principles that should not be compromised**

1. **Hardware independence:** GCORE's public interfaces must not depend on CUDA-specific types.
2. **Backend independence:** CUDA is the first GPU backend, not the definition of the entire platform.
3. **Unified representation:** All computational engines use GCORE-IR.
4. **Numerical correctness:** Every optimization must preserve documented numerical semantics.
5. **Explicit memory ownership:** Resource lifetimes and synchronization must be testable.
6. **Reproducibility:** Executions should record their inputs, versions, configuration and results.
7. **Composable computation:** A user should be able to combine linear, neural, symbolic and general operations.

## **9. The identity I would establish**

# **GCORE**

## **General Computational Resource Engine**

**A Unified Neural, Linear, Symbolic and Hybrid Computational Database**

**Core identity**

A computational platform where models, mathematical structures, datasets, tensors, algorithms and executable operations are first-class objects that can be stored, queried, optimized and executed.

**Long-term ambition**

One computational environment for AI, scientific computing, numerical mathematics, symbolic reasoning and general-purpose accelerated computation.

My strongest recommendation: make **GCORE-IR + the computational database catalog + the hybrid execution planner** the three foundational inventions. The individual engines can evolve independently, but these three components will make them one coherent platform.

The existing CUDA pipeline benchmark then becomes an early hardware execution component of GCORE—not the identity of the project.

I would interpret *neural model linear hybrid* as combining three computational approaches:

1. **Linear computation** — matrix multiplication, vector operations, tensor transformations and numerical algorithms.
2. **Neural computation** — neural networks, model architectures, inference, training and computational graphs.
3. **Hybrid computation** — combining linear algebra engines, neural execution and programmable GPU kernels in one runtime.

## **GCORE: Neural Linear Hybrid Architecture**

# **GCORE-NLH**

Proposed architecture

**Neural Linear Hybrid Computational Database**

**Neural Model Database**

Models · Weights · Layers · Graphs · Tensors · Datasets

**Linear Engine**

BLAS-like operations · Matrix algebra · Sparse computation · Numerical methods

**Neural Engine**

Layers · Activations · Attention · Backpropagation · Autodiff

**Hybrid Execution Engine**

Graph fusion · Workload partitioning · Kernel scheduling · Precision selection

**GCORE Hardware Runtime**

GPU · CPU · Device memory · Asynchronous pipelines

## **1. The three computational modes**

| Mode   | Purpose                             | Example                                    |
| ------ | ----------------------------------- | ------------------------------------------ |
| Linear | Deterministic numerical computation | Matrix multiplication                      |
| Neural | Learned computational operations    | Transformer inference                      |
| Hybrid | Combined execution                  | Neural model with custom numerical kernels |

The hybrid engine should be able to partition a computational graph, select suitable execution paths and combine their results.

## **2. A new computational object model**

Instead of treating a neural network as a single executable file, GCORE would represent it as a collection of linked objects:

```
NeuralModel
├── Architecture
├── Parameters
│   ├── Weights
│   └── Biases
├── ComputationalGraph
│   ├── LinearOperations
│   ├── NeuralOperations
│   └── HybridOperations
├── TensorStorage
├── ExecutionPlan
└── ModelMetadata
```

This would let GCORE independently optimize and execute individual model components.

## **3. What makes the hybrid engine powerful?**

Consider a neural network layer:

\\[ Y = \sigma(XW + b) \\]

GCORE could:

1. Load tensors from its computational database.
2. Execute \\(XW+b\\) through its linear engine.
3. Execute the activation through its neural engine.
4. Fuse operations where beneficial.
5. Schedule the resulting kernels on the GPU.
6. Record execution metadata and performance.

The same system could eventually support training, inference, scientific computing and general GPU workloads.

## **4. Proposed repository structure**

```
GCORE/
├── core/
│   ├── runtime/
│   ├── database/
│   ├── objects/
│   └── resources/
├── engines/
│   ├── linear/
│   ├── neural/
│   └── hybrid/
├── models/
│   ├── architecture/
│   ├── parameters/
│   ├── registry/
│   └── graph/
├── tensor/
│   ├── storage/
│   ├── operations/
│   └── memory/
├── execution/
│   ├── planner/
│   ├── scheduler/
│   ├── fusion/
│   └── pipeline/
├── backends/
│   ├── cuda/
│   └── cpu/
├── compiler/
├── profiler/
└── tests/
```

## **5. My recommendation**

Do not make GCORE a neural-network framework with a database attached. Make it a **computational database whose native objects are mathematical operations, neural models and executable workloads.**

That distinction matters.

The first implementation should establish:

- A tensor and model object catalog.
- A linear algebra execution engine.
- A neural computational graph.
- A hybrid execution planner.
- A CUDA backend using the existing pipeline foundation.
- A CPU fallback for development and testing.

One important clarification before freezing the architecture:

**When you say linear hybrid, do you mean:**

**Both:** Linear algebra + neural networks + hybrid execution.

**Linear-neural hybrid models:** Models that combine linear layers and nonlinear neural architectures.

**Hybrid computational database:** A database that combines neural, linear, symbolic and general-purpose computation.

Confirm direction

g++ -O2 -std=c++17 pipeline_bench_2_3_4.cpp \
  -I"${CUDA_PATH:-/usr/local/cuda}/include" \
  -L"${CUDA_PATH:-/usr/local/cuda}/lib64" \
  -Wl,-rpath,"${CUDA_PATH:-/usr/local/cuda}/lib64" \
  -lnvrtc -lnvptxcompiler -lcuda \
  -o pipeline_bench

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

Then GCORE should combine **all four computational paradigms** into one platform:

1. **Linear computation** — matrix algebra, vectors, tensors, numerical methods and optimization.
2. **Neural computation** — neural networks, deep learning, model training, inference and autodifferentiation.
3. **Symbolic computation** — expressions, rules, logic, mathematical reasoning and constraint solving.
4. **General-purpose computation** — custom kernels, programmable operations, data processing and heterogeneous workloads.

These should not be separate products. They should be integrated execution engines sharing one computational database, memory system, optimizer and runtime.

# **GCORE — General Computational Resource Engine**

Unified platform direction

**A hybrid computational database and execution platform for mathematical, neural, symbolic and general-purpose intelligence workloads.**

## **1. Unified computational architecture**

**GCORE Computational Interface**

C++ API · Query Language · Model API · Developer SDK

**Computational Database**

Object catalog · Model registry · Tensor store · Dataset store · Symbolic knowledge store

**Unified Intermediate Representation (GCORE-IR)**

Operations · Expressions · Graphs · Dependencies · Types · Execution metadata

**Linear Engine**

Algebra, tensors, numerical computation

**Neural Engine**

Layers, training, inference, autodiff

**Symbolic Engine**

Logic, expressions, rules, constraints

**General Compute Engine**

Custom kernels, algorithms, data processing

**Hybrid Execution and Optimization**

Graph optimization · Scheduling · Fusion · Precision · Memory planning

**GCORE Hardware Runtime**

CUDA GPU · CPU · Memory · Streams · Device synchronization

The important architectural decision is **GCORE-IR**. All four engines should communicate through a shared representation. This prevents four independent execution systems from developing into incompatible subsystems.

## **2. The four engines**

[Modular: Matrix Multiplication on Blackwell: Part 1 - Introduction - Content - Modular](https://images.openai.com/static-rsc-4/UzH0KUcKFDSHqdNE7OyHHjhZKQNIp9bv-iIKkMpeMYgvnyVkEY5Sqm3prMhfa7-b9zQvRRvGwcf9bnSFOckt-d-ogiiN20FpbIHCyFtoDQLMA0pbU6Yboc6y0QwP1dH-7ued9KUVw8P2u04tA8_NS2DDZA6KZdk1DE-WftVaD8g?purpose=inline)

**GCORE Linear**

High-performance numerical and linear algebra engine.

- Matrix and vector operations.
- Dense and sparse tensors.
- Decompositions and solvers.
- Numerical optimization.

[Architecture of Neural Networks - DEV Community](https://images.openai.com/static-rsc-4/ViAPqIfnKPasZE8b3W74kN2LAS1j34UuUxRvKskDMaF5o1LJna8u1IKEi1hujsVQbR3Fv-6pVU6CPsMXKhkmQlDvXXNdRm4oTK2pmEg_d-usYlJhtUDob4nrqo5_b9MabT8NaF204bGbJNNGQixYjJuVMkQsVGPFRFJaIqt2AzI?purpose=inline)

**GCORE Neural**

Native neural model execution and training.

- Neural architectures and layers.
- Forward and backward propagation.
- Autodifferentiation.
- Model compilation and inference.

[The Anatomy of Cogent Analysis: When AI Learns to Think, Not Just Predict - Blog - Acalytica](https://images.openai.com/static-rsc-4/-VdKsGKpn24BUyToBwecdsCP7s-qZ7Xr4w-AR84mywIxuTy4nCNb5rR_sFdzy8WGFvIbwfEqjGsBxbRIBuMFnXPhjF654QRAPevSYajBPNvdu_u7dxTPItHBHx-VYiVPF1h2Ag0AruwOiaRqgdHUPcSqKx0RYLXFJNpNKNlKvzA?purpose=inline)

**GCORE Symbolic**

Structured mathematical and logical computation.

- Expression trees.
- Symbolic differentiation.
- Equation transformations.
- Logic and constraint solving.

[Что должен знать каждый разработчик о вычислениях на GPU / Хабр](https://images.openai.com/static-rsc-4/DwiGL3ek7696Hz8MWCG_KwCZifHWjVJ8mJtSbDrWQW4Eh2AXB-GkhRAdnhQzip28aeEkvjb2bQtNCdXyx8PYvcY4I1Aag5QYhH7R7r0MIxTyovvF52urP2KzYsDanK_EOlNi8HayWtzN3a4jwkd3bTmT6oKSsKEequvrpj9nWDI?purpose=inline)

**GCORE General**

Programmable computation beyond predefined model operations.

- Custom kernels.
- Parallel algorithms.
- Data transformations.
- User-defined computational operators.

## **3. The computational database**

This is the part that gives GCORE its identity.

Instead of storing only records, it manages computational objects and their relationships.

| Database subsystem | Responsibilities                                   |
| ------------------ | -------------------------------------------------- |
| Object catalog     | Register and identify all computational objects    |
| Model registry     | Architecture, parameters and versions              |
| Tensor store       | Tensor data, shape, dtype and placement            |
| Dataset store      | Data collections, partitions and metadata          |
| Kernel registry    | Kernel definitions and compiled artifacts          |
| Graph store        | Computational dependencies and graph versions      |
| Symbolic store     | Expressions, rules and mathematical structures     |
| Execution ledger   | Results, provenance, metrics and execution history |

I recommend a hybrid persistence architecture:

- Metadata and relationships in a structured catalog.
- Large tensors and model weights in binary object storage.
- Computational graphs in a versioned graph representation.
- Temporary execution data in managed memory.
- Compiled kernels in a reusable artifact cache.

The database should not force every tensor into a conventional row-based table.

## **4. One workload, multiple computational engines**

Consider a hybrid AI workload:

```
Input Dataset
     |
     v
Symbolic Analysis
     |
     v
Linear Transformation
     |
     v
Neural Model
     |
     v
Numerical Optimization
     |
     v
Custom GPU Kernel
     |
     v
Validated Result
```

GCORE should plan this as one computational graph, even though different engines execute different portions.

For example, symbolic operations could simplify an expression before linear computation; the neural engine could process the resulting tensors; and a custom GPU kernel could perform a specialized final operation.

This is the foundation of hybrid execution.

## **5. Proposed GCORE query language**

I would introduce a declarative language called **GQL — GCORE Query Language**.

Illustrative syntax:

```
CREATE MODEL neural_model
FROM 'model_definition'
ENGINE NEURAL;

REGISTER DATASET training_data
FROM 'dataset_definition';

EXECUTE HYBRID WORKLOAD
USING
    SYMBOLIC(expression_engine),
    LINEAR(matrix_engine),
    NEURAL(neural_model),
    GENERAL(custom_kernel)
ON GPU
RETURN RESULT;
```

GQL should eventually support:

- Creating and registering computational objects.
- Inspecting models, datasets and tensors.
- Executing individual operations.
- Combining engines in one graph.
- Scheduling workloads.
- Inspecting execution plans.
- Retrieving results and profiling information.

The language is a proposed interface, not an existing implementation.

## **6. Proposed repository architecture**

I would evolve the existing GCORE foundation toward this structure:

```
GCORE/
│
├── core/
│   ├── runtime/
│   ├── status/
│   ├── configuration/
│   └── resources/
│
├── database/
│   ├── catalog/
│   ├── object_store/
│   ├── model_registry/
│   ├── tensor_store/
│   ├── dataset_store/
│   ├── graph_store/
│   └── execution_ledger/
│
├── ir/
│   ├── types/
│   ├── operations/
│   ├── expressions/
│   ├── computational_graph/
│   └── serialization/
│
├── engines/
│   ├── linear/
│   ├── neural/
│   ├── symbolic/
│   └── general/
│
├── hybrid/
│   ├── graph_optimizer/
│   ├── graph_fusion/
│   ├── workload_partitioning/
│   └── execution_planner/
│
├── memory/
│   ├── host/
│   ├── device/
│   ├── tensor/
│   └── memory_pool/
│
├── compiler/
│   ├── frontend/
│   ├── kernel_compiler/
│   ├── artifact_cache/
│   └── loader/
│
├── backends/
│   ├── cpu/
│   └── cuda/
│
├── query/
│   ├── gql/
│   ├── parser/
│   ├── planner/
│   └── executor/
│
├── profiler/
├── benchmarks/
├── tests/
└── docs/
```

## **7. Development strategy**

I would build this in eight stages:

| Stage | Milestone                      | Acceptance criterion                                        |
| ----- | ------------------------------ | ----------------------------------------------------------- |
| 1     | Core runtime                   | Reliable initialization, shutdown and resource lifecycle    |
| 2     | GCORE-IR                       | Typed computational graphs can be constructed and validated |
| 3     | Linear engine                  | Correct CPU operations and benchmarked execution            |
| 4     | Neural engine                  | Basic neural model forward pass                             |
| 5     | Symbolic engine                | Expression construction, evaluation and transformations     |
| 6     | General engine                 | Custom computational operators and kernel registration      |
| 7     | CUDA hybrid execution          | Multiple engine operations execute through GPU resources    |
| 8     | Computational database and GQL | Objects can be registered, queried, executed and inspected  |

The first release should not attempt distributed execution, a complete training ecosystem or a proprietary GPU compiler. Those can come after the core architecture works.

## **8. The design principles that should not be compromised**

1. **Hardware independence:** GCORE's public interfaces must not depend on CUDA-specific types.
2. **Backend independence:** CUDA is the first GPU backend, not the definition of the entire platform.
3. **Unified representation:** All computational engines use GCORE-IR.
4. **Numerical correctness:** Every optimization must preserve documented numerical semantics.
5. **Explicit memory ownership:** Resource lifetimes and synchronization must be testable.
6. **Reproducibility:** Executions should record their inputs, versions, configuration and results.
7. **Composable computation:** A user should be able to combine linear, neural, symbolic and general operations.

## **9. The identity I would establish**

# **GCORE**

## **General Computational Resource Engine**

**A Unified Neural, Linear, Symbolic and Hybrid Computational Database**

**Core identity**

A computational platform where models, mathematical structures, datasets, tensors, algorithms and executable operations are first-class objects that can be stored, queried, optimized and executed.

**Long-term ambition**

One computational environment for AI, scientific computing, numerical mathematics, symbolic reasoning and general-purpose accelerated computation.

My strongest recommendation: make **GCORE-IR + the computational database catalog + the hybrid execution planner** the three foundational inventions. The individual engines can evolve independently, but these three components will make them one coherent platform.

I inspected the current GCORE repository before making changes. The CUDA pipeline benchmark is on main, while the earlier C++ runtime foundation remains in an open draft PR. I will preserve both, avoid modifying main or merging that PR, and build the new architecture on a separate branch.

The first implementation target is a real foundation—not just a renamed directory tree: a documented computational database design, a shared typed intermediate representation, and the interfaces needed to connect linear, neural, symbolic and general-purpose operations.

The new branch now contains the first working architecture layer:
- A vendor-neutral C++17 runtime and backend lifecycle interface.
- GCORE-IR, a typed graph model with four engine domains: linear, neural, symbolic and general.
- Graph construction checks for invalid shapes, missing dependencies, empty operation names and invalid output pointers.
- Host-side runtime and IR test targets.
- Architecture and staged development documentation.
The existing CUDA experiment is retained; it has not been replaced or claimed as a completed GPU backend.
Execution result
Created
GCORE hybrid foundation

Draft pull request #2

Introduce GCORE hybrid computational foundation
Branch

gcore-hybrid-foundation

Files changed

14

Merge conflicts
None reported

PR status
Open · Draft


What is actually implemented
Component	Status
C++17 runtime	Implemented
Backend abstraction	Implemented
GCORE-IR	Implemented
Four computational domains	Represented
Graph validation	Implemented
Runtime and IR tests	Added
Persistent computational database	Pending
Neural and symbolic engines	Pending
Hybrid optimizer	Pending
CUDA execution backend	Pending

Validation limitation: An isolated C++17 graph-model compile/run check succeeded. I could not clone the repository to run its complete CMake/CTest suite because the execution environment could not resolve GitHub. No GPU execution was performed.

main remains unchanged. The earlier PR #1 remains untouched and unmerged. Its foundation was not discarded; the new branch independently establishes the broader architecture while preserving the latest main-branch documentation.
Next implementation milestone
I recommend GCORE 0.3 — Linear Computational Engine:
1. Tensor descriptors, shapes, strides and data types.
2. CPU reference matrix and vector operations.
3. Memory abstraction for host and device storage.
4. Linear operations registered in GCORE-IR.
5. Numerical correctness tests.
6. CUDA kernel execution through the backend interface.
This is where GCORE starts becoming an actual computational engine rather than just an architecture and runtime foundation.
