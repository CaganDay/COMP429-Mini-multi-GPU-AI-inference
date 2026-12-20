#include "kernels.h"

__global__ void geluKernel(const float* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float x = input[i];
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    output[i] = 0.5f * x * (1.0f + tanhf(u));
}

cudaError_t gelu(const float* input, float* output, int n,
                 cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;

    int threads = 256;
    int blocks = (n - 1) / threads + 1;
    geluKernel<<<blocks, threads, 0, stream>>>(input, output, n);
    return cudaGetLastError();
}
