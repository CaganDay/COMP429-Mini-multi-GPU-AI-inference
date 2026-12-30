#include "gpt2.cuh"
#include "cuda_utils.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

template <typename T>
static std::vector<T> load_bin(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::fprintf(stderr, "Failed to open file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    const size_t bytes = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<T> data(bytes / sizeof(T));
    if (!file.read(reinterpret_cast<char*>(data.data()), bytes)) {
        std::fprintf(stderr, "Failed to read file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    return data;
}

static void compare_tensors(const char* name,
                            const std::vector<float>& got,
                            const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "[%s] Size mismatch: got %zu, expected %zu\n",
                     name, got.size(), ref.size());
        std::exit(EXIT_FAILURE);
    }
    double max_abs = 0.0;
    double sum_abs = 0.0;
    size_t worst_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double diff = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        sum_abs += diff;
        if (diff > max_abs) {
            max_abs = diff;
            worst_idx = i;
        }
    }
    double mean_abs = sum_abs / static_cast<double>(got.size());
    std::printf("[%s] max_abs_err = %.6e (at %zu: got %.6f vs ref %.6f), mean_abs_err = %.6e\n",
                name, max_abs, worst_idx, got[worst_idx], ref[worst_idx], mean_abs);
}

int main(int argc, char** argv) {
    std::string weights_path = "data/weights/gpt2_124M.bin";
    std::string ref_dir = "data/reference";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--weights" && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (arg == "--ref-dir" && i + 1 < argc) {
            ref_dir = argv[++i];
        }
    }

    // Load golden reference prompt and target tokens
    auto prompt_tokens = load_bin<int>(ref_dir + "/prompt_tokens.bin");
    auto ref_generated = load_bin<int>(ref_dir + "/generated_tokens.bin");
    auto ref_ln_f = load_bin<float>(ref_dir + "/prefill_ln_f.bin");
    auto ref_logits = load_bin<float>(ref_dir + "/prefill_last_logits.bin");

    const int prompt_len = static_cast<int>(prompt_tokens.size());
    const int max_new_tokens = static_cast<int>(ref_generated.size()) - prompt_len;
    if (max_new_tokens <= 0) {
        std::fprintf(stderr, "Invalid reference token lengths (prompt=%d, generated=%zu)\n",
                     prompt_len, ref_generated.size());
        return EXIT_FAILURE;
    }

    std::printf("Loading GPT-2 124M weights from %s...\n", weights_path.c_str());
    GPT2Model model;
    model.init(weights_path, /*max_batch_size=*/1, /*max_seq_len=*/1024);

    // 1. Verify prefill activations and last-token logits against Hugging Face
    int* d_prompt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_prompt, prompt_len * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_prompt, prompt_tokens.data(),
                          prompt_len * sizeof(int), cudaMemcpyHostToDevice));

    model.forward(d_prompt, nullptr, /*B=*/1, prompt_len);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_ln_f(prompt_len * model.config().n_embd);
    std::vector<float> got_logits(model.config().vocab_size);
    CUDA_CHECK(cudaMemcpy(got_ln_f.data(), model.ln_f_out_device(),
                          got_ln_f.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_logits.data(), model.last_logits_device(),
                          got_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_prompt));

    compare_tensors("prefill_ln_f", got_ln_f, ref_ln_f);
    compare_tensors("prefill_last_logits", got_logits, ref_logits);

    // 2. Run greedy autoregressive generation (no KV cache) and verify 100% token parity
    std::printf("\nRunning greedy generation (%d prompt tokens + %d new tokens)...\n",
                prompt_len, max_new_tokens);
    auto got_generated = model.generate_greedy(prompt_tokens, max_new_tokens);

    int matches = 0;
    bool all_match = (got_generated.size() == ref_generated.size());
    for (size_t i = 0; i < ref_generated.size() && i < got_generated.size(); ++i) {
        if (got_generated[i] == ref_generated[i]) {
            ++matches;
        } else {
            all_match = false;
            std::printf("  MISMATCH at pos %zu: got %d, expected %d\n",
                        i, got_generated[i], ref_generated[i]);
        }
    }

    std::printf("Generated IDs: ");
    for (int id : got_generated) std::printf("%d ", id);
    std::printf("\nReference IDs: ");
    for (int id : ref_generated) std::printf("%d ", id);
    std::printf("\n");

    if (all_match) {
        std::printf("\nPASS: 100%% token-by-token parity (%d/%zu tokens matched)!\n",
                    matches, ref_generated.size());
        return EXIT_SUCCESS;
    } else {
        std::fprintf(stderr, "\nFAIL: %d/%zu tokens matched.\n",
                     matches, ref_generated.size());
        return EXIT_FAILURE;
    }
}
