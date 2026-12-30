#pragma once

#include <cuda_runtime.h>
#include "kernels.h"

// ============================================================================
// Tensor Layout Convention (FP32, row-major)
//   - tokens : [B, S]          (int32 token IDs)
//   - hidden : [B, S, C]       (float, C = 768 for GPT-2 small)
//   - wte    : [V, C]          (float, V = 50257)
//   - wpe    : [MaxSeqLen, C]  (float, MaxSeqLen = 1024)
//   - gamma  : [C]             (float, LayerNorm weight)
//   - beta   : [C]             (float, LayerNorm bias)
// ============================================================================

// Embedding Lookup: out[b, s, c] = wte[tokens[b, s], c] + wpe[start_pos + s, c]
void launch_embedding_forward(
    float* out,
    const int* tokens,
    const float* wte,
    const float* wpe,
    int B,
    int S,
    int C,
    int start_pos,
    cudaStream_t stream = 0
);

// Layer Normalization over the last dimension C:
//   out[n, c] = ((inp[n, c] - mean) / sqrt(var + eps)) * gamma[c] + beta[c]
// where N = B * S.
void launch_layernorm_forward(
    float* out,
    const float* inp,
    const float* gamma,
    const float* beta,
    int B,
    int S,
    int C,
    float eps = 1e-5f,
    cudaStream_t stream = 0
);
