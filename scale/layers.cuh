// Causal attention using FP32 batched cuBLAS for the two short-context products.
static int attmm(const float *a, const float *b, float *c, int m, int n, int k, bool ta, bool tb,
                 int batch) {
    const float one = 1.f, zero = 0.f;
    BL(cublasSgemmStridedBatched(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m,
                                 k, &one, b, tb ? k : n, (long long)n * k, a, ta ? m : k,
                                 (long long)m * k, &zero, c, n, (long long)m * n, batch));
    return 0;
}
template <int count, bool pack> __global__ void layoutk(const float *src, float *dst, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int t = i / d, col = i - t * d, hd = d / H, head = col / hd, k = col - head * hd;
    int u = ((t / T * H + head) * T + (t % T)) * hd + k;
#pragma unroll
    for (int l = 0; l < count; l++) {
        int a = (t * count + l) * d + col, b = l * n * d + u;
        dst[pack ? b : a] = src[pack ? a : b];
    }
}
template <bool back> __global__ void softk(float *scores, const float *probs, int nrows, float scale) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= nrows) return;
    int t = r % T, j = threadIdx.x & 31, k = j + 32;
    int a = r * T + j, b = a + 32;
    if (back) {
        float u = scores[a], v = scores[b], p = probs[a], q = probs[b];
        float dot = wsum(u * p + v * q);
        scores[a] = p * (u - dot) * scale;
        scores[b] = q * (v - dot) * scale;
    } else {
        float u = j <= t ? scores[a] * scale : -CUDART_INF_F;
        float v = k <= t ? scores[b] * scale : -CUDART_INF_F;
        float mx = wmax(fmaxf(u, v));
        float p = expf(u - mx), q = expf(v - mx), z = 1.f / wsum(p + q);
        scores[a] = p * z;
        scores[b] = q * z;
    }
}
API attention(const float *qkv, float *packed, float *probs, float *out, float *temp, int n, int d) {
    int s = n * d, hd = d / H, b = n / T * H, g = divup(s, 256);
    layoutk<3, true><<<g, 256, 0, st>>>(qkv, packed, n, d);
    int rc = attmm(packed, packed + s, probs, T, T, hd, false, true, b);
    if (rc) return rc;
    softk<false><<<divup(n * H, 8), 256, 0, st>>>(probs, nullptr, n * H, 1.f / sqrtf((float)hd));
    rc = attmm(probs, packed + 2 * s, temp, T, hd, T, false, false, b);
    if (rc) return rc;
    layoutk<1, false><<<g, 256, 0, st>>>(temp, out, n, d);
    DONE;
}
API attention_back(const float *dy, const float *packed, const float *probs, float *dqkv,
                   float *gradpack, float *da, float *temp, int n, int d) {
    int s = n * d, hd = d / H, b = n / T * H, g = divup(s, 256);
    layoutk<1, true><<<g, 256, 0, st>>>(dy, temp, n, d);
    int rc = attmm(probs, temp, gradpack + 2 * s, T, hd, T, true, false, b);
    if (rc) return rc;
    rc = attmm(temp, packed + 2 * s, da, T, T, hd, false, true, b);
    if (rc) return rc;
    softk<true><<<divup(n * H, 8), 256, 0, st>>>(da, probs, n * H, 1.f / sqrtf((float)hd));
    rc = attmm(da, packed + s, gradpack, T, hd, T, false, false, b);
    if (rc) return rc;
    rc = attmm(da, packed, gradpack + s, T, hd, T, true, false, b);
    if (rc) return rc;
    layoutk<3, false><<<g, 256, 0, st>>>(gradpack, dqkv, n, d);
    DONE;
}

template <int W>
__global__ void normk(const float *x, const float *g, const float *b, float *out, float2 *stats, int d) {
    int r = blockIdx.x, t = threadIdx.x;
    x += r * d;
    out += r * d;
    float s = 0.f;
    for (int j = t; j < d; j += W)
        s += x[j];
    float mu = reduce<W>(s) / d;
    s = 0.f;
    for (int j = t; j < d; j += W) {
        float z = x[j] - mu;
        s += z * z;
    }
    float inv = rsqrtf(reduce<W>(s) / d + LN_EPS);
    if (!t && stats) stats[r] = make_float2(mu, inv);
    for (int j = t; j < d; j += W)
        out[j] = ((x[j] - mu) * inv) * g[j] + b[j];
}
API norm(const float *x, const float *g, const float *b, float *out, float2 *stats, int n, int d) {
    normk<128><<<n, 128, 0, st>>>(x, g, b, out, stats, d);
    DONE;
}
template <int W>
__global__ void normdx(const float *x, const float *g, const float *dy, const float2 *stats, float *dx,
                       int d, int add) {
    int r = blockIdx.x, t = threadIdx.x;
    x += r * d;
    dy += r * d;
    dx += r * d;
    float2 p = stats[r];
    float a = 0.f, b = 0.f;
    for (int j = t; j < d; j += W) {
        float u = dy[j] * g[j];
        a += u;
        b += u * ((x[j] - p.x) * p.y);
    }
    float mu = reduce<W>(a) / d;
    float corr = reduce<W>(b) / d;
    for (int j = t; j < d; j += W) {
        float z = (dy[j] * g[j] - mu - corr * ((x[j] - p.x) * p.y)) * p.y;
        dx[j] = add ? dx[j] + z : z;
    }
}
__global__ void normdw(const float *x, const float *dy, const float2 *stats, float *dg, float *db, int n,
                       int d) {
    __shared__ float2 sh[8][32];
    int t = threadIdx.x, j = blockIdx.x * 32 + t, q = threadIdx.y;
    float a = 0.f, b = 0.f;
    if (j < d)
        for (int r = q; r < n; r += 8) {
            float2 p = stats[r];
            int i = r * d + j;
            a += dy[i] * ((x[i] - p.x) * p.y);
            b += dy[i];
        }
    sh[q][t] = make_float2(a, b);
    __syncthreads();
    if (!q && j < d) {
#pragma unroll
        for (int k = 1; k < 8; k++) {
            a += sh[k][t].x;
            b += sh[k][t].y;
        }
        dg[j] = a;
        db[j] = b;
    }
}
API norm_back(const float *x, const float *g, const float *dy, const float2 *stats, float *dx, float *dg,
              float *db, int n, int d, int add) {
    normdw<<<divup(d, 32), dim3(32, 8), 0, st>>>(x, dy, stats, dg, db, n, d);
    normdx<128><<<n, 128, 0, st>>>(x, g, dy, stats, dx, d, add);
    DONE;
}
__global__ void geluk(const float *x, float *y, int n, const float *dy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i], cdf = 0.5f * (1.f + erff(v * 0.7071067811865475f));
    y[i] = dy ? dy[i] * (cdf + v * 0.3989422804014327f * expf(-0.5f * v * v)) : v * cdf;
}
API gelu(const float *x, float *y, int n, const float *dy) {
    geluk<<<divup(n, 256), 256, 0, st>>>(x, y, n, dy);
    DONE;
}
// Deterministic counter-based hash. Same masks for paired precision variants.
__device__ __forceinline__ U hash32(U a) {
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    return a ^ (a >> 16);
}
__global__ void resk(const float *skip, const float *x, float *y, int n, const int *step, U key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float u = x[i];
    if (step) {
        U val = hash32((U)i ^ hash32(key + 0x9e3779b9u * (U)(*step)));
        u = val < 429496730u ? 0.f : u * (1.f / 0.9f);
    }
    y[i] = skip ? u + skip[i] : u;
}
API residual(const float *skip, const float *x, float *y, int n, const int *step, U key) {
    resk<<<divup(n, 256), 256, 0, st>>>(skip, x, y, n, step, key);
    DONE;
}
__global__ void gatherk(const B *data, const int *order, const int *step, B *input, B *target, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = order ? order[(*step) * (n / T) + i / T] + i % T : i;
    input[i] = data[j];
    target[i] = data[j + 1];
}
API gather(const B *data, const int *order, const int *step, B *input, B *target, int n) {
    gatherk<<<divup(n, 256), 256, 0, st>>>(data, order, step, input, target, n);
    DONE;
}
__global__ void embedk(const B *input, const float *tok, const float *pos, float *y, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * d) {
        int r = i / d;
        y[i] = tok[(int)input[r] * d + i % d] + pos[i % (T * d)];
    }
}
API embed(const B *input, const float *tok, const float *pos, float *y, int n, int d) {
    embedk<<<divup(n * d, 256), 256, 0, st>>>(input, tok, pos, y, n, d);
    DONE;
}
__global__ void embedbw(const B *input, const float *dy, float *dtok, float *dpos, int n, int d) {
    int j = blockIdx.y * blockDim.x + threadIdx.x, id = blockIdx.x;
    if (j >= d) return;
    float a = 0.f;
    if (id < V) {
        for (int i = 0; i < n; i++)
            if (input[i] == id) a += dy[i * d + j];
        dtok[id * d + j] += a;
    } else {
        int r = id - V;
        for (int i = r; i < n; i += T)
            a += dy[i * d + j];
        dpos[r * d + j] = a;
    }
}
API embed_back(const B *input, const float *dy, float *dtok, float *dpos, int n, int d) {
    embedbw<<<dim3(V + T, divup(d, 128)), 128, 0, st>>>(input, dy, dtok, dpos, n, d);
    DONE;
}
__global__ void lossk(const float *z, const B *y, float *loss, int *pred, float *dx, int n,
                      float gradscale) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, j = threadIdx.x & 31;
    if (r >= n) return;
    z += r * V;
    float a = z[j], b = z[j + 32], c = j == 0 ? z[64] : -CUDART_INF_F;
    float mx = wmax(fmaxf(fmaxf(a, b), c));
    float p = expf(a - mx), q = expf(b - mx), s = expf(c - mx);
    float sum = wsum(p + q + s);
    int target = (int)y[r];
    if (pred) {
        U p0 = __ballot_sync(0xffffffffu, a == mx), p1 = __ballot_sync(0xffffffffu, b == mx);
        if (!j) pred[r] = p0 ? __ffs(p0) - 1 : p1 ? __ffs(p1) + 31 : 64;
    }
    if (!j) loss[r] = (mx - z[target]) + logf(sum);
    if (dx) {
        dx += r * V;
        dx[j] = (p / sum - (j == target)) * gradscale;
        dx[j + 32] = (q / sum - (j + 32 == target)) * gradscale;
        if (!j) dx[64] = (s / sum - (target == 64)) * gradscale;
    }
}
API xent(const float *z, const B *y, float *loss, int *pred, float *dx, int n, float gradscale) {
    lossk<<<divup(n, 8), 256, 0, st>>>(z, y, loss, pred, dx, n, gradscale);
    DONE;
}
