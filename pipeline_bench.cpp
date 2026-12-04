#include <cuda.h>
#include <nvPTXCompiler.h>
#include <nvrtc.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// ============================================================================
// Error Checking Macros
// ============================================================================
#define CHECK_NVRTC(call)                                                      \
  do {                                                                         \
    nvrtcResult _res = (call);                                                 \
    if (_res != NVRTC_SUCCESS) {                                               \
      std::cerr << "NVRTC error: " << nvrtcGetErrorString(_res) << " at "      \
                << __FILE__ << ":" << __LINE__ << '\n';                        \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_NVPTX(call)                                                      \
  do {                                                                         \
    nvPTXCompileResult _res = (call);                                          \
    if (_res != NVPTXCOMPILE_SUCCESS) {                                        \
      std::cerr << "nvPTXCompiler error: " << _res << " at " << __FILE__       \
                << ":" << __LINE__ << '\n';                                    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    CUresult _res = (call);                                                    \
    if (_res != CUDA_SUCCESS) {                                                \
      const char *msg = nullptr;                                               \
      cuGetErrorName(_res, &msg);                                              \
      std::cerr << "CUDA Driver error: " << (msg ? msg : "UNKNOWN") << " at "  \
                << __FILE__ << ":" << __LINE__ << '\n';                        \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// ============================================================================
// Device Kernel Source: Sync vs. Multi-Stage cuda::pipeline Ring Buffer
// ============================================================================
const char *kKernelSource = R"CUDA(
#include <cuda/pipeline>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__device__ __forceinline__ float4 heavy_compute(float4 v, int compute_iters) {
  float4 acc = v;
  #pragma unroll 4
  for (int k = 0; k < compute_iters; ++k) {
    acc.x = fmaf(acc.x, 1.0001f, acc.y);
    acc.y = fmaf(acc.y, 0.9999f, acc.z);
    acc.z = fmaf(acc.z, 1.0002f, acc.w);
    acc.w = fmaf(acc.w, 0.9998f, acc.x);
  }
  return acc;
}

// 1. Synchronous Baseline: Load Tile -> Sync -> Compute -> Repeat
template <typename T, int kStages>
__global__ void pipeline_kernel_sync(const T * __restrict__ global,
                                     T * __restrict__ out,
                                     unsigned long long *clock_out,
                                     size_t num_tiles,
                                     int compute_iters) {
  static_assert(sizeof(T) == 16, "Specialized for 16-byte float4");

  extern __shared__ __align__(16) char smem[];
  T *shared = reinterpret_cast<T *>(smem);

  T thread_accum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __syncthreads();
  unsigned long long clock_start = clock64();

  for (size_t tile = 0; tile < num_tiles; ++tile) {
    size_t slot = tile % kStages;
    size_t global_idx = tile * blockDim.x + threadIdx.x;
    size_t shared_idx = slot * blockDim.x + threadIdx.x;

    shared[shared_idx] = global[global_idx];
    __syncthreads();

    T val = shared[shared_idx];
    T res = heavy_compute(val, compute_iters);
    thread_accum.x += res.x;
    thread_accum.y += res.y;
    thread_accum.z += res.z;
    thread_accum.w += res.w;
    __syncthreads();
  }

  unsigned long long clock_end = clock64();

  out[threadIdx.x] = thread_accum;
  if (threadIdx.x == 0) {
    atomicAdd(clock_out, clock_end - clock_start);
  }
}

// 2. Multi-Stage Async Ring Buffer via cuda::pipeline
template <typename T, int kStages>
__global__ void pipeline_kernel_async(const T * __restrict__ global,
                                      T * __restrict__ out,
                                      unsigned long long *clock_out,
                                      size_t num_tiles,
                                      int compute_iters) {
  static_assert(sizeof(T) == 16, "Specialized for 16-byte float4 hardware LDGSTS");
  static_assert(kStages >= 2, "Pipeline requires at least 2 stages");

  extern __shared__ __align__(16) char smem[];
  T *shared = reinterpret_cast<T *>(smem);

  cg::thread_block block = cg::this_thread_block();

  // Shared state tracking kStages asynchronous batches across the block
  __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, kStages> pipe_state;
  auto pipe = cuda::make_pipeline(block, &pipe_state);

  T thread_accum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  block.sync();
  unsigned long long clock_start = clock64();

  // Prologue: Prime the ring buffer with up to kStages tiles
  size_t fetch_tile = 0;
  for (; fetch_tile < num_tiles && fetch_tile < static_cast<size_t>(kStages); ++fetch_tile) {
    size_t slot = fetch_tile % kStages;
    pipe.producer_acquire();
    cuda::memcpy_async(
        &shared[slot * blockDim.x + threadIdx.x],
        &global[fetch_tile * blockDim.x + threadIdx.x],
        cuda::aligned_size_t<16>(sizeof(T)),
        pipe);
    pipe.producer_commit();
  }

  // Steady-State Loop: Consume oldest tile while prefetching next tile
  for (size_t compute_tile = 0; compute_tile < num_tiles; ++compute_tile) {
    size_t curr_slot = compute_tile % kStages;

    // Wait for the oldest in-flight batch to arrive in shared memory
    pipe.consumer_wait();
    block.sync();

    // Compute on ready tile while remaining (kStages - 1) transfers run in hardware
    T val = shared[curr_slot * blockDim.x + threadIdx.x];
    T res = heavy_compute(val, compute_iters);
    thread_accum.x += res.x;
    thread_accum.y += res.y;
    thread_accum.z += res.z;
    thread_accum.w += res.w;

    // Ensure all threads finished reading curr_slot before releasing it to producer
    block.sync();
    pipe.consumer_release();

    // Enqueue the next tile into the newly freed ring buffer slot
    if (fetch_tile < num_tiles) {
      size_t next_slot = fetch_tile % kStages;
      pipe.producer_acquire();
      cuda::memcpy_async(
          &shared[next_slot * blockDim.x + threadIdx.x],
          &global[fetch_tile * blockDim.x + threadIdx.x],
          cuda::aligned_size_t<16>(sizeof(T)),
          pipe);
      pipe.producer_commit();
      ++fetch_tile;
    }
  }

  unsigned long long clock_end = clock64();

  out[threadIdx.x] = thread_accum;
  if (threadIdx.x == 0) {
    atomicAdd(clock_out, clock_end - clock_start);
  }
}
)CUDA";

// ============================================================================
// Step 1: Compile CUDA C++ Source to PTX using NVRTC
// ============================================================================
std::string compileSourceToPTX(const char *src,
                               const std::string &cudaIncludePath,
                               const std::string &archOption,
                               const std::string &syncExpr,
                               const std::string &asyncExpr,
                               std::string &outLoweredSync,
                               std::string &outLoweredAsync) {
  nvrtcProgram prog;
  CHECK_NVRTC(nvrtcCreateProgram(&prog, src, "pipeline_kernels.cu", 0, nullptr, nullptr));

  CHECK_NVRTC(nvrtcAddNameExpression(prog, syncExpr.c_str()));
  CHECK_NVRTC(nvrtcAddNameExpression(prog, asyncExpr.c_str()));

  // Include both base CUDA headers and CCCL/libcu++ headers (<cuda/pipeline>)
  std::string incBase = "-I" + cudaIncludePath;
  std::string incCccl = "-I" + cudaIncludePath + "/cccl";
  const char *opts[] = {
      archOption.c_str(),
      incBase.c_str(),
      incCccl.c_str(),
      "--std=c++17"
  };

  nvrtcResult compileRes = nvrtcCompileProgram(prog, 4, opts);

  size_t logSize = 0;
  CHECK_NVRTC(nvrtcGetProgramLogSize(prog, &logSize));
  if (logSize > 1) {
    std::string log(logSize, '\0');
    CHECK_NVRTC(nvrtcGetProgramLog(prog, &log[0]));
    std::cout << "[NVRTC Log]\n" << log << '\n';
  }
  if (compileRes != NVRTC_SUCCESS) {
    std::exit(1);
  }

  const char *loweredSync = nullptr;
  const char *loweredAsync = nullptr;
  CHECK_NVRTC(nvrtcGetLoweredName(prog, syncExpr.c_str(), &loweredSync));
  CHECK_NVRTC(nvrtcGetLoweredName(prog, asyncExpr.c_str(), &loweredAsync));
  outLoweredSync = loweredSync;
  outLoweredAsync = loweredAsync;

  size_t ptxSize = 0;
  CHECK_NVRTC(nvrtcGetPTXSize(prog, &ptxSize));
  std::string ptx(ptxSize, '\0');
  CHECK_NVRTC(nvrtcGetPTX(prog, &ptx[0]));

  CHECK_NVRTC(nvrtcDestroyProgram(&prog));
  return ptx;
}

// ============================================================================
// Step 2: Compile PTX to CUBIN (NVElf) using nvPTXCompiler
// ============================================================================
std::vector<char> compilePTXToNVElf(const std::string &ptxCode,
                                    const std::string &gpuNameOption) {
nvPTXCompilerHandle compiler = nullptr;
size_t elfSize = 0, infoSize = 0, errorSize = 0;
const char *compile_options[] = {
gpuNameOption.c_str(),
"--verbose"
};
CHECK_NVPTX(nvPTXCompilerCreate(&compiler, ptxCode.size(), ptxCode.c_str()));
nvPTXCompileResult status = nvPTXCompilerCompile(compiler, 2, compile_options);
if (status != NVPTXCOMPILE_SUCCESS) {
CHECK_NVPTX(nvPTXCompilerGetErrorLogSize(compiler, &errorSize));
if (errorSize > 0) {
std::string errorLog(errorSize + 1, '\0');
CHECK_NVPTX(nvPTXCompilerGetErrorLog(compiler, &errorLog[0]));
std::cerr << "[nvPTXCompiler Error]\n" << errorLog << '\n';
}
nvPTXCompilerDestroy(&compiler);
std::exit(1);
}
CHECK_NVPTX(nvPTXCompilerGetCompiledProgramSize(compiler, &elfSize));
std::vector<char> elf(elfSize);
CHECK_NVPTX(nvPTXCompilerGetCompiledProgram(compiler, elf.data()));
CHECK_NVPTX(nvPTXCompilerGetInfoLogSize(compiler, &infoSize));
if (infoSize > 0) {
std::string infoLog(infoSize + 1, '\0');
CHECK_NVPTX(nvPTXCompilerGetInfoLog(compiler, &infoLog[0]));
std::cout << "[nvPTXCompiler Info]\n" << infoLog << '\n';
}
CHECK_NVPTX(nvPTXCompilerDestroy(&compiler));
return elf;
}
// ============================================================================
// Step 3: Load & Benchmark 4-Stage cuda::pipeline via CUDA Driver API
// ============================================================================
int main() {
const char *cudaEnv = std::getenv("CUDA_PATH");
std::string cudaInclude = cudaEnv ? (std::string(cudaEnv) + "/include")
: "/usr/local/cuda/include";
const std::string computeArch = "-arch=compute_80";
const std::string smArch = "--gpu-name=sm_80";
// Instantiate 4-stage pipeline kernels
constexpr int kStages = 4;
const std::string syncTemplate = "pipeline_kernel_sync<float4, 4>";
const std::string asyncTemplate = "pipeline_kernel_async<float4, 4>";
std::string loweredSyncName, loweredAsyncName;
std::cout << "1. Compiling 4-stage cuda::pipeline C++ to PTX via NVRTC...\n";
std::string ptx = compileSourceToPTX(
kKernelSource, cudaInclude, computeArch,
syncTemplate, asyncTemplate,
loweredSyncName, loweredAsyncName);
std::cout << "2. Compiling PTX to NVElf (CUBIN) via nvPTXCompiler...\n";
std::vector elf = compilePTXToNVElf(ptx, smArch);
{
std::ofstream cubinFile("pipeline_bench.cubin", std::ios::binary);
cubinFile.write(elf.data(), elf.size());
std::cout << "Saved compiled binary to pipeline_bench.cubin (" << elf.size() << " bytes)\n\n";
}
std::cout << "3. Initializing CUDA Driver API and running 4-stage benchmark...\n";
CUdevice cuDevice;
CUcontext context;
CUmodule module;
CUfunction syncKernel, asyncKernel;
CHECK_CUDA(cuInit(0));
CHECK_CUDA(cuDeviceGet(&cuDevice, 0));
CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, cuDevice));
CHECK_CUDA(cuCtxSetCurrent(context));
CHECK_CUDA(cuModuleLoadData(&module, elf.data()));
CHECK_CUDA(cuModuleGetFunction(&syncKernel, module, loweredSyncName.c_str()));
CHECK_CUDA(cuModuleGetFunction(&asyncKernel, module, loweredAsyncName.c_str()));
// Pipeline parameters
const unsigned int threads = 256;
const size_t num_tiles = 64;      // Stream 64 tiles through the 4-stage ring buffer
const int compute_iters = 32;     // FMA iterations per tile
const size_t elem_size = 16;      // sizeof(float4)
const size_t global_bytes = threads * num_tiles * elem_size;
const size_t out_bytes = threads * elem_size;
// Ring buffer requires kStages tiles of dynamic shared memory (4 * 256 * 16 = 16 KB)
const unsigned int shared_bytes = kStages * threads * elem_size;
const int iterations = 100;
CUdeviceptr d_global, d_out, d_clock;
CHECK_CUDA(cuMemAlloc(&d_global, global_bytes));
CHECK_CUDA(cuMemAlloc(&d_out, out_bytes));
CHECK_CUDA(cuMemAlloc(&d_clock, sizeof(unsigned long long)));
CHECK_CUDA(cuMemsetD8(d_global, 1, global_bytes));
void *args[] = {
&d_global,
&d_out,
&d_clock,
(void *)&num_tiles,
(void *)&compute_iters
};
auto runBenchmark = [&](CUfunction kernel, const char *label) {
// Warmup runs
for (int i = 0; i < 10; ++i) {
CHECK_CUDA(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1,
shared_bytes, nullptr, args, nullptr));
}
CHECK_CUDA(cuCtxSynchronize());
// Reset clock counter
CHECK_CUDA(cuMemsetD8(d_clock, 0, sizeof(unsigned long long)));
// Timed runs
for (int i = 0; i < iterations; ++i) {
CHECK_CUDA(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1,
shared_bytes, nullptr, args, nullptr));
}
CHECK_CUDA(cuCtxSynchronize());
unsigned long long total_cycles = 0;
CHECK_CUDA(cuMemcpyDtoH(&total_cycles, d_clock, sizeof(unsigned long long)));
std::cout << label << " -> Avg block cycles over " << iterations
<< " runs: " << (total_cycles / iterations) << '\n';
};
runBenchmark(syncKernel,  "pipeline_kernel_sync  (4-stage)");
runBenchmark(asyncKernel, "pipeline_kernel_async (4-stage)");
// Cleanup
CHECK_CUDA(cuMemFree(d_global));
CHECK_CUDA(cuMemFree(d_out));
CHECK_CUDA(cuMemFree(d_clock));
CHECK_CUDA(cuModuleUnload(module));
CHECK_CUDA(cuDevicePrimaryCtxRelease(cuDevice));
return 0;
}
