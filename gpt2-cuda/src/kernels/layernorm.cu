#include "kernels.cuh"
#include "cuda_utils.cuh"
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            smem[0] = val;
        }
    }
    __syncthreads();

    float res = smem[0];
    __syncthreads(); // Prevent WAR hazard on smem[0] in back-to-back calls
    return res;
}

__global__ void layernorm_forward_kernel(
    float* out,                      // [N, C] where N = B * S (may alias inp)
    const float* inp,                // [N, C]
    const float* __restrict__ gamma, // [C]
    const float* __restrict__ beta,  // [C]
    int C,
    float eps
) {
    __shared__ float smem[32]; // Supports up to 1024 threads (32 warps)

    const int row = blockIdx.x;
    const float* x = inp + (size_t)row * C;
    float* y = out + (size_t)row * C;

    // Pass 1: Mean
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        local_sum += x[c];
    }
    float mean = block_reduce_sum(local_sum, smem) / (float)C;

    // Pass 2: Variance
    float local_var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float diff = x[c] - mean;
        local_var += diff * diff;
    }
    float var = block_reduce_sum(local_var, smem) / (float)C;
    float rstd = rsqrtf(var + eps);

    // Pass 3: Normalize and apply affine transform (gamma, beta)
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float norm = (x[c] - mean) * rstd;
        y[c] = norm * gamma[c] + beta[c];
    }
}

void launch_layernorm_forward(
    float* out,
    const float* inp,
    const float* gamma,
    const float* beta,
    int B, int S, int C,
    float eps,
    cudaStream_t stream
) {
    if (B <= 0 || S <= 0 || C <= 0) return;
    const int N = B * S;

    const int threads = 256; // Must be a multiple of 32 (<= 1024)
    layernorm_forward_kernel<<<N, threads, 0, stream>>>(
        out, inp, gamma, beta, C, eps
    );
    CUDA_CHECK_LAST_ERROR();
}