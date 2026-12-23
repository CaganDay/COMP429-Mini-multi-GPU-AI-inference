#include "sampling.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

using U64 = unsigned long long;

// Reuse the same device allocations for all tests.
static float* x;
static int* ids;
static cudaStream_t stream;

static std::vector<int> draw(int B, int V, int k, float temp, U64 step = 0) {
    check(sampleTopK(x, ids, B, V, k, temp, 12345, step, stream));
    check(cudaStreamSynchronize(stream));
    return std::vector<int>(ids, ids + B);
}

static void testGreedy() {
    constexpr int B = 4, V = 50257;
    std::fill(x, x+B*V, -100.0f);
    x[V-1] = -1.0f;
    x[V+1] = x[V+256] = -2.0f;
    x[2*V+300] = -0.0f;
    x[2*V+301] = 0.0f;
    x[3*V+777] = 10000.0f;
    const std::vector<int> want = {V-1, 1, 300, 777};
    check(argmax(x, ids, B, V, stream));
    check(cudaStreamSynchronize(stream));
    require(std::equal(want.begin(), want.end(), ids), "argmax / ties");
    require(draw(B,V,1,1.0f) == want, "k=1");
    require(draw(B,V,50,0.0f) == want, "temperature=0");
    std::puts("PASS greedy, ties, k=1 and temperature=0");

    // The best 50 tokens have identical scores, separated by 257 slots.
    // A 51st equal score must be excluded by the smaller-ID tie rule.
    std::fill(x, x+B*V, -200.0f);
    for (int b=0; b<B; ++b)
        for (int i=0; i<=50; ++i) x[b*V + 257*i] = -10.0f;
    for (int step=0; step<16; ++step)
        for (int id : draw(B,V,50,0.8f,step))
            require(id >= 0 && id % 257 == 0 && id < 50*257, "vocab top-50");
    std::puts("PASS V=50257 top-50 boundary");
}

static void testDistribution() {
    constexpr int B = 8192, V = 4;
    for (int b=0; b<B; b++) {
        x[b*V] = 999.0f;
        x[b*V+1] = 1001.0f;
        x[b*V+2] = 1000.0f;
        x[b*V+3] = 999.0f;
    }
    auto first = draw(B,V,2,1.0f,7);
    require(first == draw(B,V,2,1.0f,7), "same seed and step");
    require(first != draw(B,V,2,1.0f,8), "new step must change the draws");
    std::puts("PASS reproducibility and step");

    for (float temp : {0.5f, 1.0f, 2.0f}) {
        auto samples = draw(B,V,2,temp,7);
        int wins = 0;
        for (int id : samples) {
            require(id == 1 || id == 2, "draw outside top-2");
            wins += (id == 1);
        }
        double measured = double(wins)/B;
        double expected = 1.0 / (1.0 + std::exp(-1.0/temp));
        std::printf("T=%.1f P(best) measured=%.4f expected=%.4f\n",
                    temp, measured, expected);
        require(std::abs(measured-expected) < 0.025, "temperature distribution");
    }
    auto full = draw(B,V,V,1.0f,7);
    for (int i=0; i<V; ++i) {
        double measured = double(std::count(full.begin(),full.end(),i))/B;
        double expected = std::exp(x[i]-1001.0) /
                          (1.0+std::exp(-1.0)+2.0*std::exp(-2.0));
        require(std::abs(measured-expected) < 0.025, "full vocabulary distribution");
    }
    std::puts("PASS top-k, temperature and full vocabulary sampling");
}

static void testBounds() {
    x[0] = -INFINITY; x[1] = -3.0f; x[2] = NAN;
    x[3] = -INFINITY; x[4] = -INFINITY; x[5] = -INFINITY;
    require(draw(2,3,2,0.1f) == std::vector<int>({1,-1}), "masked logits");
    x[0] = -10000.0f; x[1] = 10000.0f; x[2] = -2.0f;
    require(draw(1,3,2,1e-6f)[0] == 1, "extreme logits");
    require(draw(1,1,1,1.0f)[0] == 0, "one token");
    for (int k : {0,4})
        require(sampleTopK(x,ids,1,3,k,1,0,0) == cudaErrorInvalidValue, "bad k");
    for (float t : {-1.0f, float(NAN), float(INFINITY)})
        require(sampleTopK(x,ids,1,3,2,t,0,0) == cudaErrorInvalidValue, "bad T");
    require(argmax(nullptr,ids,1,3) == cudaErrorInvalidValue, "null input");
    std::puts("PASS masked logits, extreme values and invalid arguments");
}

int main() {
    check(cudaStreamCreate(&stream));
    check(cudaMallocManaged(&x, 4*50257*sizeof(float)));
    check(cudaMallocManaged(&ids, 8192*sizeof(int)));
    testGreedy();
    testDistribution();
    testBounds();
    check(cudaFree(x));
    check(cudaFree(ids));
    check(cudaStreamDestroy(stream));
    std::puts("All sampling tests passed.");
}
