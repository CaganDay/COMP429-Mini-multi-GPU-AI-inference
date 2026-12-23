#include "kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static void expectClose(const char* test, size_t i, double got,
                        double expected, double tolerance = 2e-6) {
    if (!std::isfinite(got) || std::abs(got - expected) > tolerance) {
        std::fprintf(stderr, "FAIL %s [%zu] got %.9g, expected %.9g\n",
                     test, i, got, expected);
        std::exit(EXIT_FAILURE);
    }
}

static void testGelu() {
    // Include a partial last block and exercise in-place execution.
    constexpr int n = 257;
    float* x = nullptr;
    check(cudaMallocManaged(&x, n * sizeof(float)));
    for (int i = 0; i < n; ++i) x[i] = (i - 128) / 16.0f;
    check(gelu(x, x, n));
    check(cudaDeviceSynchronize());

    for (int i = 0; i < n; ++i) {
        double v = (i - 128) / 16.0;
        double u = std::sqrt(2.0 / std::acos(-1.0)) * (v + 0.044715 * v*v*v);
        expectClose("GELU", i, x[i], 0.5 * v * (1.0 + std::tanh(u)));
    }
    std::printf("PASS GELU n=%d, f(-1)=%.6f, f(0)=%.6f, f(1)=%.6f\n",
                n, x[112], x[128], x[144]);
    check(cudaFree(x));
}

static void testSoftmax(int B, int H, int S, int T, bool inPlace) {
    const int rows = B * H * S;
    const size_t n = size_t(rows) * T;
    std::vector<float> ref(n);
    float* x = nullptr;
    check(cudaMallocManaged(&x, n * sizeof(float)));
    float* y = x;
    if (!inPlace) check(cudaMallocManaged(&y, n * sizeof(float)));

    // Large scores would overflow a naive exponential.
    for (size_t k = 0; k < n; ++k) {
        float value = T == 3 ? 1000.0f + float(k) :
                      float(1000.0 + 8.0 * std::sin(0.37 * k));
        ref[k] = x[k] = value;
    }
    check(causalSoftmax(x, y, B, H, S, T));
    check(cudaDeviceSynchronize());

    // Independent double-precision reference for each row.
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * T;
        const int visible = T - S + (r % S) + 1;
        const auto begin = ref.begin() + base;
        const double m = *std::max_element(begin, begin + visible);
        double denom = 0.0;
        for (int j = 0; j < visible; ++j)
            denom += std::exp(ref[base + j] - m);

        double sum = 0.0;
        for (int j = 0; j < T; ++j) {
            const size_t k = base + j;
            if (j < visible)
                expectClose("softmax", k, y[k], std::exp(ref[k] - m) / denom);
            else
                expectClose("causal mask", k, y[k], 0.0, 0.0);
            sum += y[k];
        }
        expectClose("row sum", r, sum, 1.0);
        if (T == 3) std::printf("  %.6f %.6f %.6f\n", y[base], y[base+1], y[base+2]);
    }
    std::printf("PASS softmax B=%d H=%d S=%d T=%d\n", B, H, S, T);
    if (!inPlace) check(cudaFree(y));
    check(cudaFree(x));
}

int main() {
    testGelu();
    testSoftmax(1, 1, 3, 3, true);      // prefill
    testSoftmax(1, 1, 1, 3, true);      // decode
    testSoftmax(1, 1, 1, 1, false);     // single token
    testSoftmax(2, 3, 5, 37, false);    // cached chunk
    testSoftmax(2, 12, 128, 128, false);
    testSoftmax(1, 12, 512, 512, false);
    testSoftmax(2, 12, 1, 513, true);
    testSoftmax(1, 12, 1, 1024, false);
    std::puts("All kernel tests passed.");
}
