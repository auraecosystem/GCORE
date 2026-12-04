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
#include <cmath>
#include <iomanip>
#include <algorithm>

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
                                     size_t num_tiles,
                                     int compute_iters) {
  static_assert(sizeof(T) == 16, "Specialized for 16-byte float4");

  extern __shared__ __align__(16) char smem[];
  T *shared = reinterpret_cast<T *>(smem);

  T thread_accum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  __syncthreads();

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

  out[threadIdx.x] = thread_accum;
}

// 2. Multi-Stage Async Ring Buffer via cuda::pipeline
template <typename T, int kStages>
__global__ void pipeline_kernel_async(const T * __restrict__ global,
                                      T * __restrict__ out,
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

  out[threadIdx.x] = thread_accum;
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
// Step 3: Load & Benchmark 2/3/4-Stage cuda::pipeline variants
// ============================================================================
struct alignas(16) HostFloat4 { float x, y, z, w; };

static HostFloat4 computeHostValue(HostFloat4 v, int iterations) {
  HostFloat4 acc = v;
  for (int k = 0; k < iterations; ++k) {
    acc.x = std::fmaf(acc.x, 1.0001f, acc.y);
    acc.y = std::fmaf(acc.y, 0.9999f, acc.z);
    acc.z = std::fmaf(acc.z, 1.0002f, acc.w);
    acc.w = std::fmaf(acc.w, 0.9998f, acc.x);
  }
  return acc;
}

static std::vector<HostFloat4> computeReference(
    const std::vector<HostFloat4>& input, unsigned int threads,
    size_t numTiles, int computeIters) {
  std::vector<HostFloat4> result(threads, HostFloat4{0, 0, 0, 0});
  for (unsigned int tid = 0; tid < threads; ++tid) {
    for (size_t tile = 0; tile < numTiles; ++tile) {
      const HostFloat4 value = input[tile * threads + tid];
      const HostFloat4 computed = computeHostValue(value, computeIters);
      result[tid].x += computed.x;
      result[tid].y += computed.y;
      result[tid].z += computed.z;
      result[tid].w += computed.w;
    }
  }
  return result;
}

static bool outputsMatch(const std::vector<HostFloat4>& a,
                         const std::vector<HostFloat4>& b,
                         float atol = 1.0e-5f,
                         float rtol = 1.0e-4f) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const float av[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
    const float bv[4] = {b[i].x, b[i].y, b[i].z, b[i].w};
    for (int c = 0; c < 4; ++c) {
      const float diff = std::fabs(av[c] - bv[c]);
      if (!(diff <= atol + rtol * std::fabs(av[c]))) return false;
    }
  }
  return true;
}

int main() {
  const char *cudaEnv = std::getenv("CUDA_PATH");
  const std::string cudaInclude = cudaEnv
      ? (std::string(cudaEnv) + "/include")
      : "/usr/local/cuda/include";
  const unsigned int threads = 256;
  const size_t num_tiles = 256;
  const int compute_iters = 32;
  const size_t elem_size = sizeof(HostFloat4);
  const size_t global_bytes = threads * num_tiles * elem_size;
  const size_t out_bytes = threads * elem_size;
  const int warmup_runs = 10;
  const int timed_runs = 100;

  std::vector<HostFloat4> hostInput(threads * num_tiles);
  for (size_t i = 0; i < hostInput.size(); ++i) {
    const float x = static_cast<float>((i % 97) + 1) * 0.001f;
    hostInput[i] = {x, x * 1.1f, x * 1.2f, x * 1.3f};
  }

  CUdevice device;
  CUcontext context;
  CHECK_CUDA(cuInit(0));
  CHECK_CUDA(cuDeviceGet(&device, 0));
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));
  CHECK_CUDA(cuCtxSetCurrent(context));

  char deviceName[256] = {};
  int ccMajor = 0, ccMinor = 0;
  CHECK_CUDA(cuDeviceGetName(deviceName, sizeof(deviceName), device));
  CHECK_CUDA(cuDeviceGetAttribute(&ccMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  CHECK_CUDA(cuDeviceGetAttribute(&ccMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  const std::string cc = std::to_string(ccMajor) + std::to_string(ccMinor);
  const std::string computeArch = "-arch=compute_" + cc;
  const std::string smArch = "--gpu-name=sm_" + cc;
  if (ccMajor < 8) {
    std::cerr << "This benchmark requires compute capability 8.0 or newer\n";
    return 4;
  }
  std::cout << "GPU: " << deviceName << " (sm_" << cc << ")\n"
            << "Workload: one CTA, " << threads << " threads, " << num_tiles
            << " tiles, " << compute_iters << " FMA iterations/tile\n"
            << "Timing: CUDA events, " << warmup_runs << " warmups, "
            << timed_runs << " measured launches\n\n";

  const std::vector<HostFloat4> reference =
      computeReference(hostInput, threads, num_tiles, compute_iters);

  CUdeviceptr d_global = 0, d_out = 0;
  CHECK_CUDA(cuMemAlloc(&d_global, global_bytes));
  CHECK_CUDA(cuMemAlloc(&d_out, out_bytes));
  CHECK_CUDA(cuMemcpyHtoD(d_global, hostInput.data(), global_bytes));

  CUevent startEvent, stopEvent;
  CHECK_CUDA(cuEventCreate(&startEvent, CU_EVENT_DEFAULT));
  CHECK_CUDA(cuEventCreate(&stopEvent, CU_EVENT_DEFAULT));

  std::cout << std::left << std::setw(10) << "Stages"
            << std::setw(18) << "Sync (ms)"
            << std::setw(18) << "Async (ms)"
            << std::setw(14) << "Speedup"
            << "Validation\n";
  std::cout << std::string(72, '-') << '\n';

  for (const int stages : {2, 3, 4}) {
    const std::string suffix = "<float4, " + std::to_string(stages) + ">";
    const std::string syncExpr = "pipeline_kernel_sync" + suffix;
    const std::string asyncExpr = "pipeline_kernel_async" + suffix;
    std::string loweredSyncName, loweredAsyncName;

    std::cout << "Compiling " << stages << "-stage kernels...\n";
    const std::string ptx = compileSourceToPTX(
        kKernelSource, cudaInclude, computeArch,
        syncExpr, asyncExpr, loweredSyncName, loweredAsyncName);
    const std::vector<char> cubin = compilePTXToNVElf(ptx, smArch);

    const std::string cubinPath = "pipeline_bench_sm80_" +
                                  std::to_string(stages) + "stage.cubin";
    {
      std::ofstream file(cubinPath, std::ios::binary);
      if (!file || !file.write(cubin.data(), static_cast<std::streamsize>(cubin.size()))) {
        std::cerr << "Failed to write " << cubinPath << '\n';
        return 2;
      }
    }

    CUmodule module;
    CUfunction syncKernel, asyncKernel;
    CHECK_CUDA(cuModuleLoadData(&module, cubin.data()));
    CHECK_CUDA(cuModuleGetFunction(&syncKernel, module, loweredSyncName.c_str()));
    CHECK_CUDA(cuModuleGetFunction(&asyncKernel, module, loweredAsyncName.c_str()));

    const unsigned int sharedBytes =
        static_cast<unsigned int>(stages * threads * elem_size);
    size_t tilesArg = num_tiles;
    int computeArg = compute_iters;
    void *args[] = {&d_global, &d_out, &tilesArg, &computeArg};

    auto measure = [&](CUfunction kernel, float& elapsedMs) {
      for (int i = 0; i < warmup_runs; ++i) {
        CHECK_CUDA(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1,
                                  sharedBytes, nullptr, args, nullptr));
      }
      CHECK_CUDA(cuCtxSynchronize());
      CHECK_CUDA(cuEventRecord(startEvent, nullptr));
      for (int i = 0; i < timed_runs; ++i) {
        CHECK_CUDA(cuLaunchKernel(kernel, 1, 1, 1, threads, 1, 1,
                                  sharedBytes, nullptr, args, nullptr));
      }
      CHECK_CUDA(cuEventRecord(stopEvent, nullptr));
      CHECK_CUDA(cuEventSynchronize(stopEvent));
      CHECK_CUDA(cuEventElapsedTime(&elapsedMs, startEvent, stopEvent));
      elapsedMs /= static_cast<float>(timed_runs);
    };

    float syncMs = 0.0f, asyncMs = 0.0f;
    measure(syncKernel, syncMs);
    std::vector<HostFloat4> syncOutput(threads);
    CHECK_CUDA(cuMemcpyDtoH(syncOutput.data(), d_out, out_bytes));

    measure(asyncKernel, asyncMs);
    std::vector<HostFloat4> asyncOutput(threads);
    CHECK_CUDA(cuMemcpyDtoH(asyncOutput.data(), d_out, out_bytes));

    const bool syncMatchesAsync = outputsMatch(syncOutput, asyncOutput);
    const bool asyncMatchesCpu = outputsMatch(asyncOutput, reference);
    const bool valid = syncMatchesAsync && asyncMatchesCpu;
    const float speedup = (asyncMs > 0.0f) ? syncMs / asyncMs : 0.0f;
    std::cout << std::left << std::setw(10) << stages
              << std::setw(18) << std::fixed << std::setprecision(6) << syncMs
              << std::setw(18) << asyncMs
              << std::setw(14) << std::setprecision(3) << speedup << "x"
              << (valid ? "PASS" : "FAIL")
              << " (sync/async=" << (syncMatchesAsync ? "ok" : "bad")
              << ", async/CPU=" << (asyncMatchesCpu ? "ok" : "bad") << ")\n";

    CHECK_CUDA(cuModuleUnload(module));
    if (!valid) {
      std::cerr << "Output mismatch for " << stages << " stages\n";
      return 3;
    }
  }

  CHECK_CUDA(cuEventDestroy(startEvent));
  CHECK_CUDA(cuEventDestroy(stopEvent));
  CHECK_CUDA(cuMemFree(d_global));
  CHECK_CUDA(cuMemFree(d_out));
  CHECK_CUDA(cuDevicePrimaryCtxRelease(device));
  std::cout << "\nAll stage variants passed sync/async output comparison.\n";
  std::cout << "Note: this is a single-CTA microbenchmark, not a full-GPU bandwidth test.\n";
  return 0;
}
