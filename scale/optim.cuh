// AdamW for the exact parameter layout in spec.py. Clip after removing loss scale.
// The per-step history is device-side so timing includes no loss readbacks.
__global__ void squares(const float *grad, float *sums, int n) {
    float v = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float g = grad[i];
        v += g * g;
    }
    float u = reduce<256>(v);
    if (!threadIdx.x) sums[blockIdx.x] = u;
}
__global__ void clipk(const float *sums, int m, const float *loss, int n, float invscale, float *mult,
                      const int *step, float2 *log) {
    int t = threadIdx.x;
    float v = 0.f, x = 0.f;
    for (int i = t; i < m; i += 256)
        v += sums[i];
    for (int i = t; i < n; i += 256)
        x += loss[i];
    float gradnorm = sqrtf(reduce<256>(v)) * invscale;
    float mean = reduce<256>(x) / n;
    if (!t) {
        *mult = invscale / fmaxf(1.f, gradnorm + 1.e-6f);
        log[*step] = make_float2(mean, gradnorm);
    }
}
__global__ void adamk(float *w, const float *grad, float *m, float *v, int n, int d, const float *mult,
                      const float4 *cfg, const int *step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int start = (T + V) * d, span = 12 * d * d + 4 * d;
    bool decay = i < start;
    if (i >= start && i < start + 3 * span) {
        int x = (i - start) % span;
        decay = (x >= 2 * d && (x < 2 * d + 4 * d * d || x >= 4 * d + 4 * d * d));
    }
    float4 c = cfg[*step]; // lr, 1/(1-beta1^t), 1/sqrt(1-beta2^t), wd
    float a = grad[i] * (*mult);
    float mt = fmaf(0.9f, m[i], 0.1f * a);
    float vt = fmaf(0.95f, v[i], 0.05f * a * a);
    m[i] = mt;
    v[i] = vt;
    float update = (mt * c.y) / (sqrtf(vt) * c.z + 1.e-8f);
    w[i] = w[i] * (decay ? 1.f - c.x * c.w : 1.f) - c.x * update;
}
__global__ void increase(int *s) {
    (*s)++;
}
API optimize(float *w, const float *grad, float *m, float *v, int params, int d, float *sums,
             float *mult, const float4 *cfg, int *step, const float *loss, float2 *log, int n,
             float invscale) {
    int blocks = std::min(2048, divup(params, 256));
    squares<<<blocks, 256, 0, st>>>(grad, sums, params);
    clipk<<<1, 256, 0, st>>>(sums, blocks, loss, n, invscale, mult, step, log);
    adamk<<<divup(params, 256), 256, 0, st>>>(w, grad, m, v, params, d, mult, cfg, step);
    increase<<<1, 1, 0, st>>>(step);
    DONE;
}
