// Optional independent arithmetic control. Vocabulary head and attention remain floating.
// Build separately from the main sweep. Uses native 8-bit dot products and s4 MMA.
#include "engine.cu"

template <int BITS>
__global__ void activation_codes(const float *x, signed char *code, float *scal, int cols) {
    int r = blockIdx.x, t = threadIdx.x;
    float mx = 0.f;
    x += r * cols;
    for (int j = t; j < cols; j += 128)
        mx = fmaxf(mx, fabsf(x[j]));
    constexpr int R = BITS == 4 ? 7 : 127;
    float a = fmaxf(reduce<128, true>(mx) / R, 1.e-12f);
    if (!t) scal[r] = a;
    if (BITS == 8) {
        for (int j = t; j < cols; j += 128)
            code[r * cols + j] = (signed char)max(-127, min(127, __float2int_rn(x[j] / a)));
    } else {
        for (int j = t; j < cols / 2; j += 128) {
            int p = max(-7, min(7, __float2int_rn(x[2 * j] / a)));
            int q = max(-7, min(7, __float2int_rn(x[2 * j + 1] / a)));
            code[r * (cols / 2) + j] = (signed char)((p & 15) | ((q & 15) << 4));
        }
    }
}

template <int MODE> __global__ void expand8k(const B *in, signed char *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (signed char)symbol<MODE>(in, i);
}

__global__ void mat_scale(int *raw, const float *r, const float *c, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float z = (float)raw[i] * r[i / cols] * c[i % cols];
        raw[i] = __float_as_int(z);
    }
}

template <int MODE>
__global__ void vec8k(const int *x, const float *xs, const B *w, const float *ws, float *y, int rows,
                      int cols) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= rows) return;
    int sum = 0;
    for (int j = lane; j < cols / 4; j += 32) {
        int at = r * cols + j * 4;
        unsigned v = 0;
        if (MODE == 8)
            v = ((const unsigned *)w)[at / 4];
        else {
#pragma unroll
            for (int i = 0; i < 4; i++)
                v |= ((unsigned)symbol<MODE>(w, at + i) & 255u) << (8 * i);
        }
        sum = __dp4a((int)v, x[j], sum);
    }
#pragma unroll
    for (int q = 16; q; q >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, q);
    if (!lane) y[r] = (float)sum * xs[0] * ws[r];
}

// Tile grid: one warp computes (MR x NC) groups of 8 x 8 dot products.
// Each lane supplies 8 signed nibbles on the reduction axis; mask the k-tail.
template <int MR, int NC>
__global__ void int4mm(const unsigned *x, const unsigned *w, const float *xs, const float *ws, float *y,
                       int n, int out, int in) {
#if __CUDA_ARCH__ >= 750
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ri = lane >> 2, ci = lane & 3;
    int row0 = blockIdx.y * MR * 8;
    int col0 = (blockIdx.x * 4 + warp) * NC * 8;
    if (col0 >= out) return;
    int accum[MR][NC][2] = {};
    for (int k = 0; k < in; k += 32) {
        unsigned a[MR], b[NC];
        int j = k / 8 + ci;
#pragma unroll
        for (int r = 0; r < MR; r++) {
            int row = row0 + r * 8 + ri;
            a[r] = (row < n && j < in / 8) ? x[row * (in / 8) + j] : 0;
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            int col = col0 + c * 8 + ri;
            b[c] = (col < out && j < in / 8) ? w[col * (in / 8) + j] : 0;
        }
#pragma unroll
        for (int r = 0; r < MR; r++) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                             "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
                             : "+r"(accum[r][c][0]), "+r"(accum[r][c][1])
                             : "r"(a[r]), "r"(b[c]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; r++) {
        int row = row0 + r * 8 + ri;
        if (row < n) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                int col = col0 + c * 8 + ci * 2;
                if (col < out) {
                    float u = (float)accum[r][c][0] * xs[row] * ws[col];
                    float v = (float)accum[r][c][1] * xs[row] * ws[col + 1];
                    ((float2 *)y)[(row * out + col) / 2] = make_float2(u, v);
                }
            }
        }
    }
#else
    asm("trap;");
#endif
}
API integer_linear(const float *x, const B *w, const float *ws, float *y, signed char *xc, float *xs,
                   signed char *tmp, int n, int in, int out, int kind, int bits, int decode) {
    if (in % 8 || out % 8 || n < 1 || in < 8 || out < 8 || (decode && n != 1)) return -13;
    if (bits == 4 && kind == 4) {
        activation_codes<4><<<n, 128, 0, st>>>(x, xc, xs, in);
        if (decode)
            int4mm<1, 1><<<dim3(divup(out, 32), 1), 128, 0, st>>>((unsigned *)xc, (const unsigned *)w,
                                                                  xs, ws, y, n, out, in);
        else
            int4mm<4, 4><<<dim3(divup(out, 128), divup(n, 32)), 128, 0, st>>>(
                (unsigned *)xc, (const unsigned *)w, xs, ws, y, n, out, in);
        DONE;
    }
    if (bits != 8 || (kind != 8 && kind != 4 && kind != 3)) return -14;
    activation_codes<8><<<n, 128, 0, st>>>(x, xc, xs, in);
    if (decode) {
#define VEC(M) vec8k<M><<<divup(out, 4), 128, 0, st>>>((int *)xc, xs, w, ws, y, out, in)
        if (kind == 8)
            VEC(8);
        else if (kind == 4)
            VEC(4);
        else
            VEC(3);
#undef VEC
        DONE;
    }
    const signed char *q = (const signed char *)w;
    if (kind != 8) {
        int g = divup(out * in, 256);
        if (kind == 4)
            expand8k<4><<<g, 256, 0, st>>>(w, tmp, out * in);
        else
            expand8k<3><<<g, 256, 0, st>>>(w, tmp, out * in);
        q = tmp;
    }
    const int alpha = 1, beta = 0;
    BL(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, q, CUDA_R_8I, in, xc, CUDA_R_8I, in,
                    &beta, (int *)y, CUDA_R_32I, out, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    mat_scale<<<divup(n * out, 256), 256, 0, st>>>((int *)y, xs, ws, n * out, out);
    DONE;
}
