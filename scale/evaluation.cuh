__global__ void evalget(const B *raw, const int *cursor, B *x, B *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = (*cursor) * n + i;
        x[i] = raw[j];
        y[i] = raw[j + 1];
    }
}
__global__ void evalstore(const float *loss, const int *pred, const int *cursor, float *all, int *guess,
                          int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = (*cursor) * n + i;
        all[j] = loss[i];
        guess[j] = pred[i];
    }
}
API eval_get(const B *raw, const int *cursor, B *x, B *y, int n) {
    evalget<<<divup(n, 256), 256, 0, st>>>(raw, cursor, x, y, n);
    DONE;
}
API eval_store(const float *loss, const int *pred, int *cursor, float *all, int *guess, int n) {
    evalstore<<<divup(n, 256), 256, 0, st>>>(loss, pred, cursor, all, guess, n);
    increase<<<1, 1, 0, st>>>(cursor);
    DONE;
}
