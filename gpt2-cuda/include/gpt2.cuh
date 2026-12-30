#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

struct GPT2Config {
    int vocab_size = 50257;
    int max_seq_len = 1024;
    int n_embd = 768;
    int n_layer = 12;
    int n_head = 12;
    float ln_eps = 1e-5f;

    int head_dim() const { return n_embd / n_head; }
    int ff_dim() const { return 4 * n_embd; }
};

struct LayerWeights {
    float* ln_1_w = nullptr;      // [C]
    float* ln_1_b = nullptr;      // [C]
    float* c_attn_w = nullptr;    // [C, 3*C]
    float* c_attn_b = nullptr;    // [3*C]
    float* c_proj_w = nullptr;    // [C, C]
    float* c_proj_b = nullptr;    // [C]
    float* ln_2_w = nullptr;      // [C]
    float* ln_2_b = nullptr;      // [C]
    float* mlp_fc_w = nullptr;    // [C, 4*C]
    float* mlp_fc_b = nullptr;    // [4*C]
    float* mlp_proj_w = nullptr;  // [4*C, C]
    float* mlp_proj_b = nullptr;  // [C]
};

struct GPT2Weights {
    float* raw_buffer = nullptr;  // Single contiguous GPU allocation
    size_t total_floats = 0;

    float* wte = nullptr;         // [V, C]
    float* wpe = nullptr;         // [MaxSeqLen, C]
    std::vector<LayerWeights> layers;
    float* ln_f_w = nullptr;      // [C]
    float* ln_f_b = nullptr;      // [C]
};

struct GPT2Workspace {
    int max_B = 0;
    int max_S = 0;

    int* d_tokens = nullptr;        // [max_B, max_S]
    int* d_next_tokens = nullptr;   // [max_B]

    float* x = nullptr;             // [max_B, max_S, C]
    float* ln_out = nullptr;        // [max_B, max_S, C]
    float* qkv = nullptr;           // [max_B, max_S, 3*C]
    float* q = nullptr;             // [max_B, H, max_S, D]
    float* k = nullptr;             // [max_B, H, max_S, D]
    float* v = nullptr;             // [max_B, H, max_S, D]
    float* attn_scores = nullptr;   // [max_B, H, max_S, max_S]
    float* attn_ctx = nullptr;      // [max_B, H, max_S, D]
    float* attn_merged = nullptr;   // [max_B, max_S, C]
    float* proj_out = nullptr;      // [max_B, max_S, C]
    float* mlp_h = nullptr;         // [max_B, max_S, 4*C]
    float* last_hidden = nullptr;   // [max_B, C]
    float* logits = nullptr;        // [max_B, V]
};

class GPT2Model {
public:
    GPT2Model() = default;
    ~GPT2Model();

    GPT2Model(const GPT2Model&) = delete;
    GPT2Model& operator=(const GPT2Model&) = delete;

    // Load flat FP32 weights from disk and allocate reusable activation buffers.
    void init(const std::string& weights_path,
              int max_batch_size = 1,
              int max_seq_len = 1024,
              const GPT2Config& config = GPT2Config{});

    // Full forward pass without KV cache.
    // d_tokens: [B, S] int32 on device
    // d_last_logits: [B, V] float32 on device (if nullptr, uses internal workspace logits)
    void forward(const int* d_tokens,
                 float* d_last_logits,
                 int B,
                 int S,
                 cudaStream_t stream = 0);

    // Autoregressive greedy decoding (recomputes full sequence at each step; no KV cache).
    // Returns full token sequence: prompt_tokens followed by max_new_tokens generated IDs.
    std::vector<int> generate_greedy(const std::vector<int>& prompt_tokens,
                                     int max_new_tokens,
                                     cudaStream_t stream = 0);

    // Autoregressive Top-K / temperature sampling (no KV cache).
    std::vector<int> generate_sample(const std::vector<int>& prompt_tokens,
                                     int max_new_tokens,
                                     int top_k,
                                     float temperature,
                                     unsigned long long seed,
                                     cudaStream_t stream = 0);

    const GPT2Config& config() const { return cfg_; }
    const float* last_logits_device() const { return ws_.logits; }
    const float* ln_f_out_device() const { return ws_.ln_out; }

private:
    void load_weights(const std::string& weights_path);
    void allocate_workspace(int max_B, int max_S);
    void free_all();

    // Row-major GEMM helper: Y[M, N] = X[M, K] @ W[K, N]
    void linear(float* Y, const float* X, const float* W, int M, int K, int N);

    GPT2Config cfg_{};
    GPT2Weights weights_{};
    GPT2Workspace ws_{};
    cublasHandle_t cublas_ = nullptr;
};
