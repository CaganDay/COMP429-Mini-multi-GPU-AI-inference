#include "kernels.cuh"
#include "cuda_utils.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Helpers
// ============================================================================

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "Size mismatch: %zu vs %zu\n", a.size(), b.size());
        std::exit(EXIT_FAILURE);
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

template <typename T>
static std::vector<T> load_binary_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    std::streamsize bytes = f.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamsize>(sizeof(T)) != 0) {
        std::fprintf(stderr, "Invalid file size (%lld bytes) for %s\n",
                     static_cast<long long>(bytes), path.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.seekg(0, std::ios::beg);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    if (!f.read(reinterpret_cast<char*>(data.data()), bytes)) {
        std::fprintf(stderr, "Failed to read file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    return data;
}

static std::vector<float> load_binary_slice(
    const std::string& path,
    size_t byte_offset,
    size_t num_floats
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open weights file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    f.seekg(static_cast<std::streamoff>(byte_offset), std::ios::beg);
    std::vector<float> data(num_floats);
    if (!f.read(reinterpret_cast<char*>(data.data()),
                static_cast<std::streamsize>(num_floats * sizeof(float)))) {
        std::fprintf(stderr, "Failed to read %zu floats at offset %zu from %s\n",
                     num_floats, byte_offset, path.c_str());
        std::exit(EXIT_FAILURE);
    }
    return data;
}

// ============================================================================
// CPU Reference Implementations (FP64 accumulation for LayerNorm)
// ============================================================================

static void cpu_embedding_forward(
    std::vector<float>& out,
    const std::vector<int>& tokens,
    const std::vector<float>& wte,
    const std::vector<float>& wpe,
    int B, int S, int C, int start_pos
) {
    out.resize(static_cast<size_t>(B) * S * C);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            int row = b * S + s;
            int tok = tokens[row];
            int pos = start_pos + s;
            const float* wte_row = wte.data() + static_cast<size_t>(tok) * C;
            const float* wpe_row = wpe.data() + static_cast<size_t>(pos) * C;
            float* out_row = out.data() + static_cast<size_t>(row) * C;
            for (int c = 0; c < C; ++c) {
                out_row[c] = wte_row[c] + wpe_row[c];
            }
        }
    }
}

static void cpu_layernorm_forward(
    std::vector<float>& out,
    const std::vector<float>& inp,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    int B, int S, int C, float eps
) {
    int N = B * S;
    out.resize(static_cast<size_t>(N) * C);
    for (int n = 0; n < N; ++n) {
        const float* x = inp.data() + static_cast<size_t>(n) * C;
        float* y = out.data() + static_cast<size_t>(n) * C;

        double sum = 0.0;
        for (int c = 0; c < C; ++c) sum += static_cast<double>(x[c]);
        double mean = sum / static_cast<double>(C);

        double var_sum = 0.0;
        for (int c = 0; c < C; ++c) {
            double diff = static_cast<double>(x[c]) - mean;
            var_sum += diff * diff;
        }
        double var = var_sum / static_cast<double>(C);
        double rstd = 1.0 / std::sqrt(var + static_cast<double>(eps));

        for (int c = 0; c < C; ++c) {
            double norm = (static_cast<double>(x[c]) - mean) * rstd;
            y[c] = static_cast<float>(norm * static_cast<double>(gamma[c]) + static_cast<double>(beta[c]));
        }
    }
}

// ============================================================================
// Synthetic Unit Tests
// ============================================================================

static bool test_embedding_case(
    const char* name,
    int B, int S, int C, int V, int MaxSeqLen, int start_pos,
    float tol = 1e-6f
) {
    std::mt19937 rng(42 + B * 7 + S * 13 + start_pos);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);

    std::vector<int> h_tokens(static_cast<size_t>(B) * S);
    for (int& t : h_tokens) t = tok_dist(rng);

    std::vector<float> h_wte(static_cast<size_t>(V) * C);
    for (float& v : h_wte) v = dist(rng);

    std::vector<float> h_wpe(static_cast<size_t>(MaxSeqLen) * C);
    for (float& v : h_wpe) v = dist(rng);

    std::vector<float> h_ref;
    cpu_embedding_forward(h_ref, h_tokens, h_wte, h_wpe, B, S, C, start_pos);

    int* d_tokens = nullptr;
    float *d_wte = nullptr, *d_wpe = nullptr, *d_out = nullptr;
    size_t out_elems = static_cast<size_t>(B) * S * C;

    CUDA_CHECK(cudaMalloc(&d_tokens, h_tokens.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_wte, h_wte.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wpe, h_wpe.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, out_elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), h_tokens.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wte, h_wte.data(), h_wte.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wpe, h_wpe.data(), h_wpe.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_embedding_forward(d_out, d_tokens, d_wte, d_wpe, B, S, C, start_pos);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(out_elems);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_wte));
    CUDA_CHECK(cudaFree(d_wpe));
    CUDA_CHECK(cudaFree(d_out));

    float err = max_abs_diff(h_out, h_ref);
    bool pass = (err <= tol);
    std::printf("[%s] Embedding %-28s (B=%d, S=%d, C=%d, pos=%d) | max_err = %.3e\n",
                pass ? "PASS" : "FAIL", name, B, S, C, start_pos, err);
    return pass;
}

static bool test_layernorm_case(
    const char* name,
    int B, int S, int C, float eps, float mean_offset,
    float tol = 1e-5f
) {
    std::mt19937 rng(123 + B * 11 + S * 17 + C);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    size_t elems = static_cast<size_t>(B) * S * C;
    std::vector<float> h_inp(elems);
    for (float& v : h_inp) v = mean_offset + dist(rng);

    std::vector<float> h_gamma(C), h_beta(C);
    for (int c = 0; c < C; ++c) {
        h_gamma[c] = 0.5f + dist(rng);
        h_beta[c] = dist(rng);
    }

    std::vector<float> h_ref;
    cpu_layernorm_forward(h_ref, h_inp, h_gamma, h_beta, B, S, C, eps);

    float *d_inp = nullptr, *d_gamma = nullptr, *d_beta = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_inp, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_inp, h_inp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), C * sizeof(float), cudaMemcpyHostToDevice));

    launch_layernorm_forward(d_out, d_inp, d_gamma, d_beta, B, S, C, eps);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(elems);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, elems * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_inp));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_out));

    float err = max_abs_diff(h_out, h_ref);
    bool pass = (err <= tol);
    std::printf("[%s] LayerNorm %-28s (B=%d, S=%d, C=%d)         | max_err = %.3e\n",
                pass ? "PASS" : "FAIL", name, B, S, C, err);
    return pass;
}

// ============================================================================
// Golden Reference Verification (against Hugging Face GPT-2 124M)
// ============================================================================

static bool test_golden_reference(
    const std::string& weights_path,
    const std::string& ref_dir,
    float tol = 1e-5f
) {
    constexpr int V = 50257;
    constexpr int MaxSeqLen = 1024;
    constexpr int C = 768;
    constexpr float eps = 1e-5f;

    // Exact offsets matching gpt2-cuda/scripts/export_weights.py & metadata.json
    constexpr size_t off_wte = 0;
    constexpr size_t off_wpe = static_cast<size_t>(V) * C * sizeof(float);
    constexpr size_t off_ln1_w = off_wpe + static_cast<size_t>(MaxSeqLen) * C * sizeof(float);
    constexpr size_t off_ln1_b = off_ln1_w + static_cast<size_t>(C) * sizeof(float);

    std::printf("\n--- Golden Reference Verification ---\n");
    std::printf("Weights : %s\n", weights_path.c_str());
    std::printf("Ref dir : %s\n", ref_dir.c_str());

    auto h_wte = load_binary_slice(weights_path, off_wte, static_cast<size_t>(V) * C);
    auto h_wpe = load_binary_slice(weights_path, off_wpe, static_cast<size_t>(MaxSeqLen) * C);
    auto h_ln1_w = load_binary_slice(weights_path, off_ln1_w, C);
    auto h_ln1_b = load_binary_slice(weights_path, off_ln1_b, C);

    auto h_prompt_tokens = load_binary_file<int>(ref_dir + "/prompt_tokens.bin");
    auto h_prefill_emb_ref = load_binary_file<float>(ref_dir + "/prefill_emb.bin");
    auto h_prefill_ln1_ref = load_binary_file<float>(ref_dir + "/prefill_h0_ln1.bin");

    auto h_decode0_token = load_binary_file<int>(ref_dir + "/decode0_token.bin");
    auto h_decode0_emb_ref = load_binary_file<float>(ref_dir + "/decode0_emb.bin");
    auto h_decode0_ln1_ref = load_binary_file<float>(ref_dir + "/decode0_h0_ln1.bin");

    int S_prompt = static_cast<int>(h_prompt_tokens.size());

    float *d_wte = nullptr, *d_wpe = nullptr, *d_ln1_w = nullptr, *d_ln1_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wte, h_wte.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wpe, h_wpe.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ln1_w, h_ln1_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ln1_b, h_ln1_b.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_wte, h_wte.data(), h_wte.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wpe, h_wpe.data(), h_wpe.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln1_w, h_ln1_w.data(), h_ln1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ln1_b, h_ln1_b.data(), h_ln1_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool all_pass = true;

    // 1) Prefill: B=1, S=S_prompt, start_pos=0
    {
        int* d_tok = nullptr;
        float *d_emb = nullptr, *d_ln1 = nullptr;
        size_t elems = static_cast<size_t>(S_prompt) * C;

        CUDA_CHECK(cudaMalloc(&d_tok, h_prompt_tokens.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_emb, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ln1, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tok, h_prompt_tokens.data(), h_prompt_tokens.size() * sizeof(int), cudaMemcpyHostToDevice));

        launch_embedding_forward(d_emb, d_tok, d_wte, d_wpe, 1, S_prompt, C, 0);
        launch_layernorm_forward(d_ln1, d_emb, d_ln1_w, d_ln1_b, 1, S_prompt, C, eps);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_emb(elems), h_ln1(elems);
        CUDA_CHECK(cudaMemcpy(h_emb.data(), d_emb, elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ln1.data(), d_ln1, elems * sizeof(float), cudaMemcpyDeviceToHost));

        float emb_err = max_abs_diff(h_emb, h_prefill_emb_ref);
        float ln1_err = max_abs_diff(h_ln1, h_prefill_ln1_ref);
        bool emb_ok = (emb_err <= tol);
        bool ln1_ok = (ln1_err <= tol);
        all_pass = all_pass && emb_ok && ln1_ok;

        std::printf("[%s] HF Prefill Embedding   (S=%d, pos=0) | max_err = %.3e\n",
                    emb_ok ? "PASS" : "FAIL", S_prompt, emb_err);
        std::printf("[%s] HF Prefill h.0.ln_1    (S=%d)        | max_err = %.3e\n",
                    ln1_ok ? "PASS" : "FAIL", S_prompt, ln1_err);

        CUDA_CHECK(cudaFree(d_tok));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_ln1));
    }

    // 2) Decode step 0: B=1, S=1, start_pos=S_prompt
    {
        int* d_tok = nullptr;
        float *d_emb = nullptr, *d_ln1 = nullptr;
        size_t elems = static_cast<size_t>(C);

        CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_emb, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ln1, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tok, h_decode0_token.data(), sizeof(int), cudaMemcpyHostToDevice));

        launch_embedding_forward(d_emb, d_tok, d_wte, d_wpe, 1, 1, C, S_prompt);
        launch_layernorm_forward(d_ln1, d_emb, d_ln1_w, d_ln1_b, 1, 1, C, eps);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_emb(elems), h_ln1(elems);
        CUDA_CHECK(cudaMemcpy(h_emb.data(), d_emb, elems * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ln1.data(), d_ln1, elems * sizeof(float), cudaMemcpyDeviceToHost));

        float emb_err = max_abs_diff(h_emb, h_decode0_emb_ref);
        float ln1_err = max_abs_diff(h_ln1, h_decode0_ln1_ref);
        bool emb_ok = (emb_err <= tol);
        bool ln1_ok = (ln1_err <= tol);
        all_pass = all_pass && emb_ok && ln1_ok;

        std::printf("[%s] HF Decode0 Embedding   (S=1, pos=%d) | max_err = %.3e\n",
                    emb_ok ? "PASS" : "FAIL", S_prompt, emb_err);
        std::printf("[%s] HF Decode0 h.0.ln_1    (S=1)         | max_err = %.3e\n",
                    ln1_ok ? "PASS" : "FAIL", ln1_err);

        CUDA_CHECK(cudaFree(d_tok));
        CUDA_CHECK(cudaFree(d_emb));
        CUDA_CHECK(cudaFree(d_ln1));
    }

    CUDA_CHECK(cudaFree(d_wte));
    CUDA_CHECK(cudaFree(d_wpe));
    CUDA_CHECK(cudaFree(d_ln1_w));
    CUDA_CHECK(cudaFree(d_ln1_b));

    return all_pass;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string weights_path;
    std::string ref_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref-dir") == 0 && i + 1 < argc) {
            ref_dir = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--weights <gpt2_124M.bin> --ref-dir <dir>]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    bool ok = true;

    std::printf("--- Synthetic Kernel Unit Tests ---\n");
    ok = test_embedding_case("Prefill (B=1)",           1, 16, 768, 50257, 1024,   0) && ok;
    ok = test_embedding_case("Batched Prefill (B=4)",   4, 32, 768, 50257, 1024,   0) && ok;
    ok = test_embedding_case("Decode (B=4, pos=127)",   4,  1, 768, 50257, 1024, 127) && ok;
    ok = test_embedding_case("Non-multiple C=300",      2,  5, 300,  1000,  128,  10) && ok;

    ok = test_layernorm_case("Prefill (B=1)",           1, 16, 768, 1e-5f,    0.0f) && ok;
    ok = test_layernorm_case("Batched Prefill (B=4)",   4, 32, 768, 1e-5f,    0.0f) && ok;
    ok = test_layernorm_case("Decode (B=4)",            4,  1, 768, 1e-5f,    0.0f) && ok;
    ok = test_layernorm_case("Large Offset Stability",  2,  8, 768, 1e-5f, 1000.0f, 5e-4f) && ok; // FP32 sum near 7.68e5 has ~1e-4 ULP vs FP64 (1-pass blows up > 1.0)
    ok = test_layernorm_case("Non-multiple C=300",      2,  5, 300, 1e-5f,    0.0f) && ok;

    if (!weights_path.empty() && !ref_dir.empty()) {
        ok = test_golden_reference(weights_path, ref_dir) && ok;
    } else if (!weights_path.empty() || !ref_dir.empty()) {
        std::fprintf(stderr, "Both --weights and --ref-dir must be provided together.\n");
        return EXIT_FAILURE;
    } else {
        std::printf("\n(Skipped Golden Reference test; pass --weights and --ref-dir to enable.)\n");
    }

    std::printf("\nOverall result: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
