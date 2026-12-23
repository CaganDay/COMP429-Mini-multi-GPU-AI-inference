#pragma once
#include <cuda_runtime.h>

// Device arrays: contiguous raw logits [B, V] and token IDs [B].
// Nonfinite entries are ignored. A row with no finite values returns -1.
// Ties favor the lower token ID. Input and output must not overlap.
cudaError_t argmax(const float* logits, int* tokenIds, int B, int V,
                   cudaStream_t stream = 0);

// One categorical draw per row from the k highest finite logits.
// 1 <= k <= V. Use k=V for the full vocabulary, temperature=0 for greedy.
// Keep seed fixed and increment step once per generated token.
cudaError_t sampleTopK(const float* logits, int* tokenIds, int B, int V,
                       int k, float temperature, unsigned long long seed,
                       unsigned long long step, cudaStream_t stream = 0);
