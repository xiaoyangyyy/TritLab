/* TritLab Scale. One isolated CUDA stream and one allocation per measured phase.
   All matrices are row major. The Python side plans lifetimes and checks sizes.
   Each exported function returns a CUDA or cuBLAS status (0 means success). */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport) int
#else
#define API extern "C" int
#endif
#define CU(expr)                                                                                        \
    do {                                                                                                \
        auto e_ = (expr);                                                                               \
        if (e_ != cudaSuccess) return (int)e_;                                                          \
    } while (0)
#define BL(expr)                                                                                        \
    do {                                                                                                \
        auto s_ = (expr);                                                                               \
        if (s_ != CUBLAS_STATUS_SUCCESS) return 10000 + (int)s_;                                        \
    } while (0)
#define DONE return (int)cudaGetLastError()
using U = unsigned int;
using B = unsigned char;
static cudaStream_t st;
static cudaEvent_t ev0, ev1;
static cublasHandle_t h;
static cudaGraph_t graphs[4] = {};
static cudaGraphExec_t instances[4] = {};
static int active = 0;
#define graph graphs[active]
#define inst instances[active]
API select_graph(int i) {
    if (i < 0 || i >= 4) return -4;
    active = i;
    return 0;
}
static void *base = nullptr;
static __host__ __device__ inline int divup(int a, int b) {
    return (a + b - 1) / b;
}
API start(int *info) {
    CU(cudaSetDevice(0));
    int drv, rt;
    CU(cudaDriverGetVersion(&drv));
    CU(cudaRuntimeGetVersion(&rt));
    CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CU(cudaEventCreate(&ev0));
    CU(cudaEventCreate(&ev1));
    BL(cublasCreate(&h));
    BL(cublasSetStream(h, st));
    BL(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    int ver;
    BL(cublasGetVersion(h, &ver));
    info[0] = drv;
    info[1] = rt;
    info[2] = ver;
    return 0;
}
API mem(unsigned long long *info) {
    size_t a, b;
    CU(cudaMemGetInfo(&a, &b));
    info[0] = a;
    info[1] = b;
    return 0;
}
API allocate(unsigned long long *p, size_t n, int workspace) {
    if (base || n < (size_t)workspace) return -1;
    CU(cudaMalloc(&base, n));
    *p = (uintptr_t)base;
    CU(cudaMemsetAsync(base, 0, n, st));
    BL(cublasSetWorkspace(h, base, workspace));
    CU(cudaStreamSynchronize(st));
    return 0;
}
API cleargraph() {
    CU(cudaStreamSynchronize(st));
    if (inst) {
        CU(cudaGraphExecDestroy(inst));
        inst = nullptr;
    }
    if (graph) {
        CU(cudaGraphDestroy(graph));
        graph = nullptr;
    }
    return 0;
}
API release() {
    CU(cudaStreamSynchronize(st));
    for (int i = 0; i < 4; i++) {
        active = i;
        int rc = cleargraph();
        if (rc) return rc;
    }
    active = 0;
    BL(cublasSetWorkspace(h, nullptr, 0));
    if (base) {
        CU(cudaFree(base));
        base = nullptr;
    }
    return 0;
}
API finish() {
    int rc = release();
    if (rc) return rc;
    BL(cublasDestroy(h));
    CU(cudaEventDestroy(ev0));
    CU(cudaEventDestroy(ev1));
    CU(cudaStreamDestroy(st));
    return 0;
}
API syncgpu() {
    return (int)cudaStreamSynchronize(st);
}
API put(void *p, const void *in, int n) {
    CU(cudaMemcpyAsync(p, in, n, cudaMemcpyHostToDevice, st));
    return (int)cudaStreamSynchronize(st);
}
API get(void *p, const void *in, int n) {
    CU(cudaMemcpyAsync(p, in, n, cudaMemcpyDeviceToHost, st));
    return (int)cudaStreamSynchronize(st);
}
API cpy(void *p, const void *in, int n) {
    return (int)cudaMemcpyAsync(p, in, n, cudaMemcpyDeviceToDevice, st);
}
API wipe(void *p, int n) {
    return (int)cudaMemsetAsync(p, 0, n, st);
}
API capture() {
    if (graph || inst) return -2;
    return (int)cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
}
API seal() {
    CU(cudaStreamEndCapture(st, &graph));
    CU(cudaGraphInstantiate(&inst, graph, 0));
    CU(cudaGraphUpload(inst, st));
    CU(cudaStreamSynchronize(st));
    return 0;
}
API one() {
    return (int)cudaGraphLaunch(inst, st);
}
API begin_time() {
    return (int)cudaEventRecord(ev0, st);
}
API end_time(float *out) {
    CU(cudaEventRecord(ev1, st));
    CU(cudaEventSynchronize(ev1));
    return (int)cudaEventElapsedTime(out, ev0, ev1);
}
API repeat(int n) {
    for (int i = 0; i < n; i++) {
        CU(cudaGraphLaunch(inst, st));
    }
    return 0;
}

constexpr int T = 64, V = 65, H = 4;
constexpr float LN_EPS = 1.e-5f;
__device__ __forceinline__ float wsum(float a) {
#pragma unroll
    for (int j = 16; j; j >>= 1)
        a += __shfl_xor_sync(0xffffffffu, a, j);
    return a;
}
__device__ __forceinline__ float wmax(float a) {
#pragma unroll
    for (int j = 16; j; j >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, j));
    return a;
}
template <int W, bool MAX = false> __device__ __forceinline__ float reduce(float v) {
    __shared__ float s[W / 32];
    v = MAX ? wmax(v) : wsum(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float u = (threadIdx.x & 31) < (W / 32) ? s[threadIdx.x & 31] : (MAX ? -CUDART_INF_F : 0.f);
    u = MAX ? wmax(u) : wsum(u);
    __syncthreads();
    return u;
}

// FP16 / quantization-aware training. FP32 master weights are never overwritten
// by the quantizer. One output scale per row, stored separately for export.
__global__ void cast16(const float *x, half *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}
__global__ void cast32(const half *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}
__global__ void snap16(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__float2half_rn(x[i]));
}
API convert(const void *x, void *y, int n, int how) {
    int g = divup(n, 256);
    if (how == 16)
        cast16<<<g, 256, 0, st>>>((const float *)x, (half *)y, n);
    else if (how == 32)
        cast32<<<g, 256, 0, st>>>((const half *)x, (float *)y, n);
    else
        snap16<<<g, 256, 0, st>>>((const float *)x, (float *)y, n);
    DONE;
}
template <int MODE, int W>
__global__ void quantk(const float *w, half *out, float *sc, signed char *codes, int cols) {
    int row = blockIdx.x, i = row * cols, t = threadIdx.x;
    float s = 0.f, threshold = 0.f;
    for (int j = t; j < cols; j += W) {
        float v = fabsf(w[i + j]);
        s = MODE == 3 ? s + v : fmaxf(s, v);
    }
    constexpr int maxcode = MODE == 8 ? 127 : 7;
    if (MODE == 3) {
        threshold = (reduce<W>(s) / cols) * 0.7f;
        float c = 0.f;
        s = 0.f;
        for (int j = t; j < cols; j += W) {
            float v = fabsf(w[i + j]);
            if (v > threshold) {
                s += v;
                c += 1.f;
            }
        }
        float sum = reduce<W>(s);
        float count = reduce<W>(c);
        s = sum / fmaxf(count, 1.f);
    } else {
        s = fmaxf(reduce<W, true>(s) / maxcode, 1.e-12f);
    }
    if (sc && t == 0) sc[row] = s;
    for (int j = t; j < cols; j += W) {
        float v = w[i + j];
        int q = MODE == 3 ? (v > threshold    ? 1
                             : v < -threshold ? -1
                                              : 0)
                          : max(-maxcode, min(maxcode, __float2int_rn(v / s)));
        if (out) out[i + j] = __float2half_rn(q * s);
        if (codes) codes[i + j] = (signed char)q;
    }
}
API quant(const float *w, half *out, float *sc, signed char *codes, int rows, int cols, int mode) {
    if (mode == 3)
        quantk<3, 128><<<rows, 128, 0, st>>>(w, out, sc, codes, cols);
    else if (mode == 4)
        quantk<4, 128><<<rows, 128, 0, st>>>(w, out, sc, codes, cols);
    else if (mode == 8)
        quantk<8, 128><<<rows, 128, 0, st>>>(w, out, sc, codes, cols);
    else
        return -3;
    DONE;
}

// C[m,n] = op(A)[m,k] @ op(B)[k,n], FP32 output and accumulation.
// The two operands of mixed GEMMs are both IEEE half.
static int mm(const void *A, const void *B, float *C, int m, int n, int k, bool ta, bool tb,
              bool mixed) {
    const float a = 1.f, b = 0.f;
    const cudaDataType kind = mixed ? CUDA_R_16F : CUDA_R_32F;
    BL(cublasGemmEx(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &a, B,
                    kind, tb ? k : n, A, kind, ta ? m : k, &b, C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT));
    return 0;
}
API forward_mm(const float *x, const void *w, float *y, half *tmp, int n, int in, int out, int mixed) {
    if (mixed) cast16<<<divup(n * in, 256), 256, 0, st>>>(x, tmp, n * in);
    return mm(mixed ? (const void *)tmp : x, w, y, n, out, in, false, true, mixed);
}
API backward_mm(const float *x, const void *w, const float *dy, float *dx, float *dw, half *tmpx,
                half *tmpdy, int n, int in, int out, int mixed) {
    if (mixed) {
        cast16<<<divup(n * in, 256), 256, 0, st>>>(x, tmpx, n * in);
        cast16<<<divup(n * out, 256), 256, 0, st>>>(dy, tmpdy, n * out);
    }
    const void *X = mixed ? (const void *)tmpx : x;
    const void *DY = mixed ? (const void *)tmpdy : dy;
    int rc = mm(DY, X, dw, out, in, n, true, false, mixed);
    if (rc) return rc;
    return mm(DY, w, dx, n, in, out, false, false, mixed);
}
#include "layers.cuh"
#include "optim.cuh"
#include "evaluation.cuh"
#include "deployment.cuh"
