// Byte streams are used in place. There is no expanded matrix in the KV decode path.
__device__ __forceinline__ float rounded(float x) {
    return __half2float(__float2half_rn(x));
}
__device__ __forceinline__ int digit(B byte, int rem) {
    int v = (int)byte;
    return ((rem == 0 ? v : rem == 1 ? v / 3 : rem == 2 ? v / 9 : rem == 3 ? v / 27 : v / 81) % 3) - 1;
}
template <int MODE> __device__ __forceinline__ int symbol(const B *w, int i) {
    if (MODE == 8) return int(((const signed char *)w)[i]);
    if (MODE == 4) return int((w[i / 2] >> ((i & 1) * 4)) & 15) - 7;
    return digit(w[i / 5], i % 5);
}
template <int MODE> __global__ void expandk(const B *w, const float *sc, half *y, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) y[i] = __float2half_rn((float)symbol<MODE>(w, i) * sc[i / cols]);
}
API expand(const B *w, const float *sc, half *y, int rows, int cols, int mode) {
    int g = divup(rows * cols, 256);
    if (mode == 3)
        expandk<3><<<g, 256, 0, st>>>(w, sc, y, rows, cols);
    else if (mode == 4)
        expandk<4><<<g, 256, 0, st>>>(w, sc, y, rows, cols);
    else if (mode == 8)
        expandk<8><<<g, 256, 0, st>>>(w, sc, y, rows, cols);
    else
        return -5;
    DONE;
}

template <int MODE>
__global__ void mvk(const float *x, const B *w, const float *sc, float *y, int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    float v = 0.f;
    int start = row * cols;
    if (MODE == 3) {
        // Each lane reads whole bytes, including at most two partial edge groups.
        for (int u = start / 5 + lane; u * 5 < start + cols; u += 32) {
            int code = w[u], j = 5 * u - start;
#pragma unroll
            for (int k = 0; k < 5; k++) {
                int q = code % 3 - 1;
                code /= 3;
                if ((unsigned)(j + k) < (unsigned)cols) {
                    float t = rounded(x[j + k]);
                    v += (q == 1 ? t : q == -1 ? -t : 0.f);
                }
            }
        }
        v = wsum(v) * rounded(sc[row]);
    } else {
        for (int j = lane; j < cols; j += 32) {
            float a = x[j];
            if (MODE != 32) a = rounded(a);
            int i = start + j;
            float b;
            if (MODE == 32)
                b = ((const float *)w)[i];
            else if (MODE == 16)
                b = __half2float(((const half *)w)[i]);
            else if (MODE == 17)
                b = rounded(((const float *)w)[i]);
            else
                b = rounded((float)symbol<MODE>(w, i) * sc[row]);
            v = fmaf(a, b, v);
        }
        v = wsum(v);
    }
    if (!lane) y[row] = v;
}
API packed_mv(const float *x, const B *w, const float *sc, float *y, int rows, int cols, int mode) {
    int g = divup(rows, 4);
#define MV(p)                                                                                           \
    case p:                                                                                             \
        mvk<p><<<g, 128, 0, st>>>(x, w, sc, y, rows, cols);                                             \
        break
    switch (mode) {
        MV(32);
        MV(16);
        MV(17);
        MV(8);
        MV(4);
        MV(3);
    default:
        return -5;
    }
#undef MV
    DONE;
}
template <bool F16>
__global__ void tokstepk(const B *seq, const int *cursor, const void *tok, const void *pos, float *y,
                         int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    int t = *cursor, k = ((int)seq[t]) * d + i, p = t * d + i;
    if (F16)
        y[i] = __half2float(((const half *)tok)[k]) + __half2float(((const half *)pos)[p]);
    else
        y[i] = ((const float *)tok)[k] + ((const float *)pos)[p];
}
API token_step(const B *seq, const int *cursor, const void *tok, const void *pos, float *y, int d,
               int f16) {
    if (f16)
        tokstepk<true><<<divup(d, 128), 128, 0, st>>>(seq, cursor, tok, pos, y, d);
    else
        tokstepk<false><<<divup(d, 128), 128, 0, st>>>(seq, cursor, tok, pos, y, d);
    DONE;
}
__global__ void evalembed16(const B *seq, const half *tok, const half *pos, float *out, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * d)
        out[i] = __half2float(tok[((int)seq[i / d]) * d + i % d]) + __half2float(pos[i % (T * d)]);
}
API embed16(const B *seq, const half *tok, const half *pos, float *out, int n, int d) {
    evalembed16<<<divup(n * d, 256), 256, 0, st>>>(seq, tok, pos, out, n, d);
    DONE;
}

__global__ void kvset(const float *qkv, float *kv, const int *cursor, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < 2 * d) kv[(*cursor) * 2 * d + j] = qkv[d + j];
}
// Multiple CTAs share a head for large widths. Keys and values are FP32.
__global__ void kvatt(const float *qkv, const float *kv, const int *cursor, float *out, int d) {
    __shared__ float prob[T];
    int hd = d / H, h = blockIdx.x, j = threadIdx.x, lane = j & 31, warp = j >> 5, t = *cursor,
        base = h * hd;
    float scale = rsqrtf((float)hd);
    for (int r = warp; r <= t; r += 8) {
        float v = 0.f;
        for (int k = lane; k < hd; k += 32)
            v = fmaf(qkv[base + k], kv[2 * r * d + base + k], v);
        v = wsum(v);
        if (!lane) prob[r] = v * scale;
    }
    __syncthreads();
    if (!warp) {
        float a = lane <= t ? prob[lane] : -CUDART_INF_F,
              b = (lane + 32) <= t ? prob[lane + 32] : -CUDART_INF_F;
        float mx = wmax(fmaxf(a, b));
        float p = expf(a - mx), q = expf(b - mx), den = wsum(p + q);
        prob[lane] = p / den;
        prob[lane + 32] = q / den;
    }
    __syncthreads();
    for (int col = j; col < hd; col += 256) {
        float v = 0.f;
        for (int r = 0; r <= t; r++)
            v = fmaf(prob[r], kv[(2 * r + 1) * d + base + col], v);
        out[base + col] = v;
    }
}
API kv_step(const float *qkv, float *kv, const int *cursor, float *out, int d) {
    kvset<<<divup(2 * d, 256), 256, 0, st>>>(qkv, kv, cursor, d);
    kvatt<<<H, 256, 0, st>>>(qkv, kv, cursor, out, d);
    DONE;
}
__global__ void storestepk(const float *z, float *result, int *cursor) {
    int t = *cursor, i = threadIdx.x;
    if (i < V) result[t * V + i] = z[i];
    __syncthreads();
    if (!i) *cursor = (t + 1) % T;
}
API store_step(const float *z, float *result, int *cursor) {
    storestepk<<<1, 128, 0, st>>>(z, result, cursor);
    DONE;
}
