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

// In-place bias addition: out[r, c] += bias[c]
void launch_add_bias(
    float* out,
    const float* bias,
    int rows,
    int cols,
    cudaStream_t stream = 0
);

// Fused bias + residual addition: residual[r, c] += inp[r, c] + bias[c]
void launch_add_bias_residual(
    float* residual,
    const float* inp,
    const float* bias,
    int rows,
    int cols,
    cudaStream_t stream = 0
);

// Split packed QKV [B, S, 3 * H * D] into head-major Q, K, V each [B, H, S, D]
void launch_split_qkv(
    float* q,
    float* k,
    float* v,
    const float* qkv,
    int B,
    int S,
    int H,
    int D,
    cudaStream_t stream = 0
);

// Merge head-major context [B, H, S, D] back into [B, S, H * D]
void launch_merge_heads(
    float* out,
    const float* inp,
    int B,
    int S,
    int H,
    int D,
    cudaStream_t stream = 0
);

// Gather last token hidden state per batch item: out[b, c] = inp[b, S - 1, c]
void launch_gather_last_token(
    float* out,
    const float* inp,
    int B,
    int S,
    int C,
    cudaStream_t stream = 0
);
