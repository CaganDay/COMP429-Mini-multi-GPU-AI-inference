#include "kernels.cuh"
#include "cuda_utils.cuh"

__global__ void add_bias_kernel(
    float* __restrict__ out,
    const float* __restrict__ bias,
    int total,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] += bias[idx % cols];
    }
}

void launch_add_bias(
    float* out,
    const float* bias,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    int total = rows * cols;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_bias_kernel<<<blocks, threads, 0, stream>>>(out, bias, total, cols);
    CUDA_CHECK_LAST_ERROR();
}

__global__ void add_bias_residual_kernel(
    float* __restrict__ residual,
    const float* __restrict__ inp,
    const float* __restrict__ bias,
    int total,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        residual[idx] += inp[idx] + bias[idx % cols];
    }
}

void launch_add_bias_residual(
    float* residual,
    const float* inp,
    const float* bias,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    int total = rows * cols;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_bias_residual_kernel<<<blocks, threads, 0, stream>>>(
        residual, inp, bias, total, cols
    );
    CUDA_CHECK_LAST_ERROR();
}

// qkv: [B, S, 3, H, D] -> q, k, v: [B, H, S, D]
__global__ void split_qkv_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const float* __restrict__ qkv,
    int B,
    int S,
    int H,
    int D
) {
    int total = B * H * S * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % D;
    int tmp = idx / D;
    int s = tmp % S;
    tmp /= S;
    int h = tmp % H;
    int b = tmp / H;

    int C = H * D;
    size_t src_base = ((size_t)b * S + s) * (3 * C) + (size_t)h * D + d;
    q[idx] = qkv[src_base];
    k[idx] = qkv[src_base + C];
    v[idx] = qkv[src_base + 2 * C];
}

void launch_split_qkv(
    float* q,
    float* k,
    float* v,
    const float* qkv,
    int B,
    int S,
    int H,
    int D,
    cudaStream_t stream
) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) return;
    int total = B * H * S * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    split_qkv_kernel<<<blocks, threads, 0, stream>>>(q, k, v, qkv, B, S, H, D);
    CUDA_CHECK_LAST_ERROR();
}

// inp: [B, H, S, D] -> out: [B, S, H * D]
__global__ void merge_heads_kernel(
    float* __restrict__ out,
    const float* __restrict__ inp,
    int B,
    int S,
    int H,
    int D
) {
    int total = B * S * H * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int C = H * D;
    int c = idx % C;
    int tmp = idx / C;
    int s = tmp % S;
    int b = tmp / S;

    int h = c / D;
    int d = c % D;
    size_t src_idx = (((size_t)b * H + h) * S + s) * D + d;
    out[idx] = inp[src_idx];
}

void launch_merge_heads(
    float* out,
    const float* inp,
    int B,
    int S,
    int H,
    int D,
    cudaStream_t stream
) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) return;
    int total = B * S * H * D;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    merge_heads_kernel<<<blocks, threads, 0, stream>>>(out, inp, B, S, H, D);
    CUDA_CHECK_LAST_ERROR();
}

// inp: [B, S, C] -> out: [B, C] where out[b, c] = inp[b, S - 1, c]
__global__ void gather_last_token_kernel(
    float* __restrict__ out,
    const float* __restrict__ inp,
    int B,
    int S,
    int C
) {
    int total = B * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = idx / C;
    int c = idx % C;
    size_t src_idx = ((size_t)b * S + (S - 1)) * C + c;
    out[idx] = inp[src_idx];
}

void launch_gather_last_token(
    float* out,
    const float* inp,
    int B,
    int S,
    int C,
    cudaStream_t stream
) {
    if (B <= 0 || S <= 0 || C <= 0) return;
    int total = B * C;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    gather_last_token_kernel<<<blocks, threads, 0, stream>>>(out, inp, B, S, C);
    CUDA_CHECK_LAST_ERROR();
}
