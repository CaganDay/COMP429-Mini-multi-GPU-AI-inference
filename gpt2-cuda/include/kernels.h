#pragma once
#include <cuda_runtime.h>


cudaError_t gelu(const float* input, float* output, int n,
                 cudaStream_t stream = 0);


cudaError_t causalSoftmax(const float* scores, float* probs,
                          int B, int H, int S, int T,
                          cudaStream_t stream = 0);
