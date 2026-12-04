# Pipeline benchmark

The original experimental benchmark remains at the repository root as:

`Download pipeline_bench_fixed.cpp`

It is deliberately not copied into the production build or renamed in this increment. Its current implementation uses NVRTC, nvPTXCompiler, the CUDA Driver API, and a four-stage `cuda::pipeline` ring buffer.

Before promoting it into this directory as a supported benchmark, the work must include:

1. Validate output values against a deterministic CPU reference.
2. Use CUDA events for elapsed-time measurements.
3. Report workload size, device properties, warm-up count, and repetitions.
4. Add multiple blocks and larger streaming workloads.
5. Parameterize pipeline stage count and supported GPU architecture.
6. Verify generated machine code for the intended asynchronous copy instructions.
7. Check all CUDA and compiler API calls and release resources on failure.

The benchmark must distinguish latency experiments from bandwidth/throughput experiments. A single-block microbenchmark is not a measurement of total GPU memory bandwidth.
