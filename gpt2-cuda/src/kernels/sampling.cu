#include "sampling.h"
#include <curand_kernel.h>
#include <cmath>

namespace {
constexpr int N = 256;
using Key = unsigned long long;

// A larger unsigned key means a better candidate. The high 32 bits
__device__ inline Key rankKey(float x, int id) {
    if (!isfinite(x)) return 0;
    unsigned bits = (x == 0.0f) ? 0u : __float_as_uint(x);
    unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (Key(ordered) << 32) | ~unsigned(id);
}

__device__ inline int tokenOf(Key key) {
    return key ? int(~unsigned(key)) : -1;
}

// One block per batch row. Both paths use the same argmax reduction.
template<bool Sample>
__global__ void selectKernel(const float* logits, int* ids, int V, int k,
                             float temperature, Key seed, Key step) {
    int b = blockIdx.x;
    int t = threadIdx.x;
    const float* x = logits + size_t(b) * V;
    __shared__ Key best[N];
    Key local = 0;
    for (size_t j = t; j < size_t(V); j += N) {
        Key key = rankKey(x[j], int(j));
        if (key > local) local = key;
    }
    best[t] = local;
    __syncthreads();
    for (int s = N / 2; s; s /= 2) {
        if (t < s && best[t+s] > best[t]) best[t] = best[t+s];
        __syncthreads();
    }
    const int winner = tokenOf(best[0]);
    if (!Sample || winner < 0) {
        if (t == 0) ids[b] = winner;
        return;
    }

    // Find the kth largest key by counting one byte at a time, most xsignificant first.
    __shared__ unsigned counts[N];
    __shared__ Key prefix;
    __shared__ int rank;
    if (t == 0) { prefix = 0; rank = k; }
    __syncthreads();
    if (k < V) {
        Key mask = 0;
        for (int shift = 56; shift >= 0; shift -= 8) {
            counts[t] = 0;
            __syncthreads();
            for (size_t j = t; j < size_t(V); j += N) {
                Key key = rankKey(x[j], int(j));
                if ((key & mask) == prefix)
                    atomicAdd(&counts[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (t == 0) {
                for (int bin = 255; bin >= 0; --bin) {
                    if (rank > int(counts[bin])) {
                        rank -= int(counts[bin]);
                    } else {
                        prefix |= Key(bin) << shift;
                        // A unique remaining key needs no more tie-breaking.
                        if (counts[bin] == 1) rank = 0;
                        break;
                    }
                }
            }
            __syncthreads();
            if (rank == 0) break;
            mask |= Key(255) << shift;
        }
    }

    // Each lane accumulates the mass of its strided subset. Subtract
    // the maximum before dividing to remain stable at low temperature.
    const Key cutoff = prefix ? prefix : 1;
    const double maxLogit = x[winner];
    __shared__ double masses[N];
    __shared__ double residual;
    __shared__ int selected;
    double mass = 0.0;
    for (size_t j = t; j < size_t(V); j += N) {
        if (rankKey(x[j], int(j)) >= cutoff)
            mass += exp((double(x[j]) - maxLogit) / temperature);
    }
    masses[t] = mass;
    __syncthreads();

    // Draw once with Philox. Row b uses its own subsequence.
    // Midpoint mapping keeps the uniform variate strictly inside (0,1).
    if (t == 0) {
        curandStatePhilox4_32_10_t rng;
        curand_init(seed, Key(b), step, &rng);
        double u = (double(curand(&rng)) + 0.5) / 4294967296.0;
        double total = 0.0;
        for (int i = 0; i < N; ++i) total += masses[i];
        double target = u * total;
        selected = -1;
        ids[b] = winner;  // fallback for a rounding discrepancy
        for (int i = 0; i < N; ++i) {
            if (target < masses[i]) {
                selected = i;
                residual = target;
                break;
            }
            target -= masses[i];
        }
    }
    __syncthreads();

    // Finish the inverse-CDF search within the selected subset.
    if (t == selected) {
        double target = residual;
        for (size_t j = t; j < size_t(V); j += N) {
            if (rankKey(x[j], int(j)) < cutoff) continue;
            double w = exp((double(x[j]) - maxLogit) / temperature);
            if (target < w) {
                ids[b] = int(j);
                break;
            }
            target -= w;
        }
    }
}
}  // namespace

cudaError_t argmax(const float* logits, int* tokenIds, int B, int V,
                   cudaStream_t stream) {
    if (!logits || !tokenIds || B < 1 || V < 1) return cudaErrorInvalidValue;
    selectKernel<false><<<B, N, 0, stream>>>(logits, tokenIds, V, 1, 0, 0, 0);
    return cudaGetLastError();
}

cudaError_t sampleTopK(const float* logits, int* tokenIds, int B, int V,
                       int k, float temperature, unsigned long long seed,
                       unsigned long long step, cudaStream_t stream) {
    if (!logits || !tokenIds || B < 1 || V < 1 || k < 1 || k > V ||
        !std::isfinite(temperature) || temperature < 0.0f)
        return cudaErrorInvalidValue;
    if (k == 1 || temperature == 0.0f)
        return argmax(logits, tokenIds, B, V, stream);
    selectKernel<true><<<B, N, 0, stream>>>(logits, tokenIds, V, k, temperature, seed, step);
    return cudaGetLastError();
}
