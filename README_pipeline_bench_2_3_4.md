# CUDA async pipeline stage benchmark

`pipeline_bench_2_3_4.cpp` compares a synchronous shared-memory load/compute baseline against `cuda::pipeline` variants instantiated with 2, 3, and 4 stages.

## What it measures

- One 256-thread CTA processes 256 tiles of 16-byte `float4` values.
- Each element runs 32 FMA iterations.
- CUDA events measure average kernel-launch execution time after warm-up.
- Every variant is checked against both the synchronous GPU baseline and a CPU reference.
- The CUBIN is generated for the active GPU's compute capability and written to the working directory.

## Requirements

- CUDA Toolkit with NVRTC, nvPTXCompiler, CCCL/libcu++ headers, and CUDA Driver API headers/libraries.
- NVIDIA GPU with compute capability 8.0 or newer (required for the intended global-to-shared async-copy path).
- A host C++17 compiler.

## Linux build

```bash
g++ -O2 -std=c++17 pipeline_bench_2_3_4.cpp \
  -I"${CUDA_PATH:-/usr/local/cuda}/include" \
  -L"${CUDA_PATH:-/usr/local/cuda}/lib64" \
  -Wl,-rpath,"${CUDA_PATH:-/usr/local/cuda}/lib64" \
  -lnvrtc -lnvptxcompiler -lcuda \
  -o pipeline_bench
```

If your installation places `libcuda.so` only in the system driver library path, omit `-lcuda`'s Toolkit `-L` assumption and ensure the driver library is discoverable by the linker/runtime loader.

## Windows MSVC build

Run from a Visual Studio Developer Command Prompt:

```bat
cl /O2 /EHsc /std:c++17 /I"%CUDA_PATH%\include" pipeline_bench_2_3_4.cpp ^
  /link /LIBPATH:"%CUDA_PATH%\lib\x64" nvrtc.lib nvptxcompiler.lib cuda.lib
```

## Run

```bash
./pipeline_bench
```

The benchmark reports average milliseconds per launch and the synchronous/async speedup for each stage count. A `PASS` requires sync-vs-async and async-vs-CPU output agreement.

## Interpretation limits

This is a **single-CTA microbenchmark**, not a full-GPU bandwidth benchmark. It is useful for checking stage-count behavior and producer/consumer overlap within one block. It does not establish peak DRAM bandwidth or multi-SM scaling. Run multiple times, keep GPU clocks/power state consistent, and inspect generated SASS (for example with `cuobjdump`) before attributing a speedup to a specific hardware instruction.
