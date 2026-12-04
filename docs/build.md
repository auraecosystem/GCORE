That gives GCORE a more distinctive direction: **a hybrid computational database designed specifically for neural models and their execution.**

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

Here are stronger alternatives:

## **Naming candidates**

| Name        | Full meaning                                             | Identity                            |
| ----------- | -------------------------------------------------------- | ----------------------------------- |
| **GPE**     | GPU Processing Engine                                    | Direct, technical                   |
| **GXF**     | GPU Execution Fabric                                     | Distributed GPU execution           |
| **GCORE**   | GPU Compute Orchestration & Runtime Engine               | Complete execution infrastructure   |
| **GRAIL**   | GPU Runtime and Intelligent Layer                        | Intelligent GPU runtime             |
| **AETHER**  | Adaptive Execution and Heterogeneous Task Engine Runtime | Adaptive heterogeneous computing    |
| **GFORGE**  | GPU Framework for Optimized Runtime and GPU Execution    | Kernel engineering and optimization |
| **NEXUS-G** | Neural Execution and GPU Unified System                  | AI-oriented GPU infrastructure      |
| **AGX**     | Adaptive GPU eXecution                                   | Dynamic scheduling and optimization |

## **My recommendation**

Strongest recommendation

# **GCORE**

**GPU Compute Orchestration & Runtime Engine**

A GPU execution infrastructure for asynchronous computation, memory management, kernel orchestration, adaptive scheduling, and hardware-aware optimization.

**Why GCORE?**

- Broad enough to grow beyond CUDA pipelines.
- Suitable for scientific computing and AI workloads.
- Emphasizes execution infrastructure rather than one optimization technique.
- Can serve as a GPU backend for LMLM.

## **Possible project identity**

```
GCORE
├── Runtime
├── Execution Engine
├── Pipeline Engine
├── Memory Subsystem
├── Kernel Compiler
├── Scheduler
├── Hardware Abstraction
├── Profiler
├── Benchmark Laboratory
└── Backend Integrations
```

**My view:** Keep the original CUDA pipeline benchmark as the first experimental component, but give the larger system a broader identity.

I would choose **GCORE** over GPE. It gives the project room to become a serious compute runtime rather than remain a pipeline library.
