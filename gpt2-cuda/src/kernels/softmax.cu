#include "kernels.h"
#include <math_constants.h>

__global__ void causalSoftmaxKernel(const float* scores, float* probs,
                                    int S, int T) {
    extern __shared__ float buf[];

    int row = blockIdx.x;
    int i = row % S;
    int j = threadIdx.x;
    int pastLen = T - S;
    size_t base = size_t(row) * T;

    bool valid = j < T && j <= pastLen + i;
    float x = valid ? scores[base + j] : -CUDART_INF_F;

    // 1. Find the maximum over visible keys.
    buf[j] = x;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (j < s)
            buf[j] = fmaxf(buf[j], buf[j + s]);
        __syncthreads();
    }

    float rowMax = buf[0];
    __syncthreads();  // All threads must read rowMax before reusing buf.

    // 2. Compute stable exponentials and their sum.
    float e = valid ? expf(x - rowMax) : 0.0f;
    buf[j] = e;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (j < s)
            buf[j] += buf[j + s];
        __syncthreads();
    }

    // 3. Normalize. Masked columns have e = 0.
    if (j < T)
        probs[base + j] = e / buf[0];
}

cudaError_t causalSoftmax(const float* scores, float* probs,
                          int B, int H, int S, int T,
                          cudaStream_t stream) {
    if (B <= 0 || H <= 0 || S <= 0 || T < S || T > 1024)
        return cudaErrorInvalidValue;

    int threads = 32;
    while (threads < T) threads *= 2;

    int blocks = B * H * S;
    causalSoftmaxKernel<<<blocks, threads, threads * sizeof(float), stream>>>(
        scores, probs, S, T);
    return cudaGetLastError();
}
