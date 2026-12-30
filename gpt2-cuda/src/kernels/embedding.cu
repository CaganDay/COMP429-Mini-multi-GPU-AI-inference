#include "kernels.cuh"
#include "cuda_utils.cuh"

__global__ void embedding_forward_kernel(
    float* __restrict__ out,         // [B, S, C]
    const int* __restrict__ tokens,  // [B, S]
    const float* __restrict__ wte,   // [V, C]
    const float* __restrict__ wpe,   // [MaxSeqLen, C]
    int S,
    int C,
    int start_pos
) {
    // Each block handles one token in the flattened [B * S] sequence
    const int row = blockIdx.x;
    const int s = row % S;
    const int pos = start_pos + s;
    const int tok = tokens[row];

    const float* wte_row = wte + (size_t)tok * C;
    const float* wpe_row = wpe + (size_t)pos * C;
    float* out_row = out + (size_t)row * C;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        out_row[c] = wte_row[c] + wpe_row[c];
    }
}

void launch_embedding_forward(
    float* out,
    const int* tokens,
    const float* wte,
    const float* wpe,
    int B, int S, int C, int start_pos,
    cudaStream_t stream
) {
    if (B <= 0 || S <= 0 || C <= 0) return;
    const int num_tokens = B * S;

    const int threads = 256; // 768 / 256 = 3 elements per thread
    embedding_forward_kernel<<<num_tokens, threads, 0, stream>>>(
        out, tokens, wte, wpe, S, C, start_pos
    );
    CUDA_CHECK_LAST_ERROR();
}