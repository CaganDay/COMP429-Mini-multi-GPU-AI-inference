#include "tp_runtime.cuh"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::printf("Usage: %s [--gpus N] [--count M]\n", prog);
    std::printf("  --gpus N   Number of GPUs to use (default: 1)\n");
    std::printf("  --count M  Number of float elements in AllReduce buffer (default: 1024)\n");
}

int main(int argc, char** argv) {
    int num_gpus = 1;
    size_t count = 1024;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gpus" && i + 1 < argc) {
            num_gpus = std::atoi(argv[++i]);
        } else if (arg == "--count" && i + 1 < argc) {
            count = static_cast<size_t>(std::atoll(argv[++i]));
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (num_gpus < 1) {
        std::fprintf(stderr, "Invalid --gpus value: %d (must be >= 1)\n", num_gpus);
        return EXIT_FAILURE;
    }
    if (count == 0) {
        std::fprintf(stderr, "Invalid --count value: 0 (must be >= 1)\n");
        return EXIT_FAILURE;
    }

    const float expected = static_cast<float>(num_gpus * (num_gpus + 1)) / 2.0f;
    std::printf("Running NCCL AllReduce smoke test: gpus=%d, count=%zu, expected_sum=%.1f\n",
                num_gpus, count, expected);

    TPRuntime runtime;
    try {
        runtime.init(num_gpus);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return EXIT_FAILURE;
    }

    std::atomic<bool> all_ok{true};

    runtime.run_workers([&](int rank, ncclComm_t comm, cudaStream_t stream) {
        int active_dev = -1;
        CUDA_CHECK(cudaGetDevice(&active_dev));
        if (active_dev != rank) {
            std::fprintf(stderr, "[rank %d] FAIL: expected device %d, got %d\n",
                         rank, rank, active_dev);
            all_ok.store(false);
            return;
        }

        const size_t bytes = count * sizeof(float);
        std::vector<float> h_buf(count, static_cast<float>(rank + 1));

        float* d_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_buf, bytes));
        CUDA_CHECK(cudaMemcpyAsync(d_buf, h_buf.data(), bytes, cudaMemcpyHostToDevice, stream));

        NCCL_CHECK(ncclAllReduce(d_buf, d_buf, count, ncclFloat, ncclSum, comm, stream));

        CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_buf, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_buf));

        bool rank_ok = true;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(h_buf[i]) || std::fabs(h_buf[i] - expected) > 1e-5f) {
                std::fprintf(stderr, "[rank %d] FAIL at idx %zu: got %.6f, expected %.6f\n",
                             rank, i, h_buf[i], expected);
                rank_ok = false;
                break;
            }
        }

        if (rank_ok) {
            std::printf("[rank %d | GPU %d] PASS: all %zu elements == %.1f\n",
                        rank, active_dev, count, h_buf[0]);
        } else {
            all_ok.store(false);
        }
    });

    if (all_ok.load()) {
        std::printf("PASS: NCCL AllReduce smoke test succeeded on %d GPU(s)!\n", num_gpus);
        return EXIT_SUCCESS;
    } else {
        std::fprintf(stderr, "FAIL: NCCL AllReduce smoke test failed.\n");
        return EXIT_FAILURE;
    }
}
