#include "gpt2.cuh"
#include "cuda_utils.cuh"
#include "kernels.cuh"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

GPT2Model::~GPT2Model() {
    free_all();
}

void GPT2Model::free_all() {
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    auto safe_free = [](auto*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    safe_free(weights_.raw_buffer);
    safe_free(ws_.d_tokens);
    safe_free(ws_.d_next_tokens);
    safe_free(ws_.x);
    safe_free(ws_.ln_out);
    safe_free(ws_.qkv);
    safe_free(ws_.q);
    safe_free(ws_.k);
    safe_free(ws_.v);
    safe_free(ws_.attn_scores);
    safe_free(ws_.attn_ctx);
    safe_free(ws_.attn_merged);
    safe_free(ws_.proj_out);
    safe_free(ws_.mlp_h);
    safe_free(ws_.last_hidden);
    safe_free(ws_.logits);
}

void GPT2Model::init(const std::string& weights_path,
                     int max_batch_size,
                     int max_seq_len,
                     const GPT2Config& config,
                     const TPConfig& tp) {
    free_all();
    cfg_ = config;
    tp_ = tp;
    tp_.validate(cfg_);
    if (max_seq_len > cfg_.max_seq_len) {
        max_seq_len = cfg_.max_seq_len;
    }
    CUBLAS_CHECK(cublasCreate(&cublas_));
    load_weights(weights_path);
    allocate_workspace(max_batch_size, max_seq_len);
}

void GPT2Model::load_weights(const std::string& weights_path) {
    const size_t V = cfg_.vocab_size;
    const size_t MaxS = cfg_.max_seq_len;
    const size_t C = cfg_.n_embd;
    const size_t FF = cfg_.ff_dim();
    const size_t L = cfg_.n_layer;

    size_t expected_floats = 0;
    expected_floats += V * C;     // wte
    expected_floats += MaxS * C;  // wpe
    for (size_t i = 0; i < L; ++i) {
        expected_floats += C + C;             // ln_1 w, b
        expected_floats += C * (3 * C) + 3 * C; // c_attn w, b
        expected_floats += C * C + C;         // c_proj w, b
        expected_floats += C + C;             // ln_2 w, b
        expected_floats += C * FF + FF;       // mlp.c_fc w, b
        expected_floats += FF * C + C;        // mlp.c_proj w, b
    }
    expected_floats += C + C;  // ln_f w, b

    const size_t expected_bytes = expected_floats * sizeof(float);

    std::ifstream file(weights_path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Failed to open weights file: " + weights_path);
    }
    const size_t file_bytes = static_cast<size_t>(file.tellg());
    if (file_bytes != expected_bytes) {
        throw std::runtime_error(
            "Weights file size mismatch: got " + std::to_string(file_bytes) +
            " bytes, expected " + std::to_string(expected_bytes) + " bytes"
        );
    }
    file.seekg(0, std::ios::beg);

    std::vector<float> host_buf(expected_floats);
    if (!file.read(reinterpret_cast<char*>(host_buf.data()), expected_bytes)) {
        throw std::runtime_error("Failed to read weights file: " + weights_path);
    }

    weights_.total_floats = expected_floats;
    CUDA_CHECK(cudaMalloc(&weights_.raw_buffer, expected_bytes));
    CUDA_CHECK(cudaMemcpy(weights_.raw_buffer, host_buf.data(),
                          expected_bytes, cudaMemcpyHostToDevice));

    float* ptr = weights_.raw_buffer;
    auto advance = [&ptr](size_t count) -> float* {
        float* cur = ptr;
        ptr += count;
        return cur;
    };

    weights_.wte = advance(V * C);
    weights_.wpe = advance(MaxS * C);
    weights_.layers.resize(L);
    for (size_t i = 0; i < L; ++i) {
        auto& lw = weights_.layers[i];
        lw.ln_1_w     = advance(C);
        lw.ln_1_b     = advance(C);
        lw.c_attn_w   = advance(C * 3 * C);
        lw.c_attn_b   = advance(3 * C);
        lw.c_proj_w   = advance(C * C);
        lw.c_proj_b   = advance(C);
        lw.ln_2_w     = advance(C);
        lw.ln_2_b     = advance(C);
        lw.mlp_fc_w   = advance(C * FF);
        lw.mlp_fc_b   = advance(FF);
        lw.mlp_proj_w = advance(FF * C);
        lw.mlp_proj_b = advance(C);
    }
    weights_.ln_f_w = advance(C);
    weights_.ln_f_b = advance(C);
}

void GPT2Model::allocate_workspace(int max_B, int max_S) {
    ws_.max_B = max_B;
    ws_.max_S = max_S;

    const size_t BS = static_cast<size_t>(max_B) * max_S;
    const size_t C = cfg_.n_embd;
    const size_t H = cfg_.n_head;
    const size_t FF = cfg_.ff_dim();
    const size_t V = cfg_.vocab_size;

    CUDA_CHECK(cudaMalloc(&ws_.d_tokens,      BS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws_.d_next_tokens, max_B * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&ws_.x,           BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.ln_out,      BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.qkv,         BS * 3 * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.q,           BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.k,           BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.v,           BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.attn_scores, static_cast<size_t>(max_B) * H * max_S * max_S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.attn_ctx,    BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.attn_merged, BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.proj_out,    BS * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.mlp_h,       BS * FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.last_hidden, static_cast<size_t>(max_B) * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws_.logits,      static_cast<size_t>(max_B) * V * sizeof(float)));
}

void GPT2Model::linear(float* Y, const float* X, const float* W, int M, int K, int N) {
    // Row-major: Y[M, N] = X[M, K] @ W[K, N]
    // Col-major: Y^T[N, M] = W^T[N, K] @ X^T[K, M]
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(
        cublas_,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, N,
        X, K,
        &beta,
        Y, N
    ));
}

void GPT2Model::forward(const int* d_tokens,
                        float* d_last_logits,
                        int B,
                        int S,
                        cudaStream_t stream) {
    if (B <= 0 || S <= 0 || B > ws_.max_B || S > ws_.max_S) {
        throw std::invalid_argument("Invalid batch size or sequence length for workspace");
    }

    CUBLAS_CHECK(cublasSetStream(cublas_, stream));

    const int C = cfg_.n_embd;
    const int H = cfg_.n_head;
    const int D = cfg_.head_dim();
    const int FF = cfg_.ff_dim();
    const int V = cfg_.vocab_size;
    const int BS = B * S;
    const float eps = cfg_.ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float one = 1.0f;
    const float zero = 0.0f;

    // 1. Token + Positional Embeddings: x[B, S, C] = wte[tokens] + wpe[0..S-1]
    launch_embedding_forward(
        ws_.x, d_tokens, weights_.wte, weights_.wpe, B, S, C, /*start_pos=*/0, stream
    );

    // 2. Transformer Blocks
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto& lw = weights_.layers[l];

        // --- Multi-Head Self-Attention ---
        // LayerNorm 1
        launch_layernorm_forward(
            ws_.ln_out, ws_.x, lw.ln_1_w, lw.ln_1_b, B, S, C, eps, stream
        );

        // QKV projection: [B*S, C] @ [C, 3*C] -> [B*S, 3*C]
        linear(ws_.qkv, ws_.ln_out, lw.c_attn_w, BS, C, 3 * C);
        launch_add_bias(ws_.qkv, lw.c_attn_b, BS, 3 * C, stream);

        // Split into head-major Q, K, V: [B, H, S, D]
        launch_split_qkv(ws_.q, ws_.k, ws_.v, ws_.qkv, B, S, H, D, stream);

        // Attention scores: Scores[b, h] = (1/sqrt(D)) * Q[b, h] @ K[b, h]^T
        // Row-major [S, D] @ [D, S] -> [S, S]
        // Col-major: Scores^T[S, S] = K[S, D] @ Q^T[D, S]
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas_,
            CUBLAS_OP_T, CUBLAS_OP_N,
            S, S, D,
            &attn_scale,
            ws_.k, D, static_cast<long long>(S) * D,
            ws_.q, D, static_cast<long long>(S) * D,
            &zero,
            ws_.attn_scores, S, static_cast<long long>(S) * S,
            B * H
        ));

        // Causal softmax in-place over [B, H, S, S]
        CUDA_CHECK(causalSoftmax(
            ws_.attn_scores, ws_.attn_scores, B, H, S, S, stream
        ));

        // Attention context: Context[b, h] = Probs[b, h] @ V[b, h]
        // Row-major [S, S] @ [S, D] -> [S, D]
        // Col-major: Context^T[D, S] = V^T[D, S] @ Probs^T[S, S]
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas_,
            CUBLAS_OP_N, CUBLAS_OP_N,
            D, S, S,
            &one,
            ws_.v, D, static_cast<long long>(S) * D,
            ws_.attn_scores, S, static_cast<long long>(S) * S,
            &zero,
            ws_.attn_ctx, D, static_cast<long long>(S) * D,
            B * H
        ));

        // Merge heads: [B, H, S, D] -> [B, S, C]
        launch_merge_heads(ws_.attn_merged, ws_.attn_ctx, B, S, H, D, stream);

        // Output projection + bias + residual
        linear(ws_.proj_out, ws_.attn_merged, lw.c_proj_w, BS, C, C);
        launch_add_bias_residual(ws_.x, ws_.proj_out, lw.c_proj_b, BS, C, stream);

        // --- Feed-Forward MLP ---
        // LayerNorm 2
        launch_layernorm_forward(
            ws_.ln_out, ws_.x, lw.ln_2_w, lw.ln_2_b, B, S, C, eps, stream
        );

        // MLP fc: [B*S, C] @ [C, 4*C] -> [B*S, 4*C]
        linear(ws_.mlp_h, ws_.ln_out, lw.mlp_fc_w, BS, C, FF);
        launch_add_bias(ws_.mlp_h, lw.mlp_fc_b, BS, FF, stream);

        // GELU in-place
        CUDA_CHECK(gelu(ws_.mlp_h, ws_.mlp_h, BS * FF, stream));

        // MLP proj + bias + residual
        linear(ws_.proj_out, ws_.mlp_h, lw.mlp_proj_w, BS, FF, C);
        launch_add_bias_residual(ws_.x, ws_.proj_out, lw.mlp_proj_b, BS, C, stream);
    }

    // 3. Final LayerNorm
    launch_layernorm_forward(
        ws_.ln_out, ws_.x, weights_.ln_f_w, weights_.ln_f_b, B, S, C, eps, stream
    );

    // 4. LM Head (weight-tied with wte) on the last token of each batch item
    // Gather last token hidden state: [B, S, C] -> [B, C]
    launch_gather_last_token(ws_.last_hidden, ws_.ln_out, B, S, C, stream);

    float* out_logits = d_last_logits ? d_last_logits : ws_.logits;
    // Row-major: Logits[B, V] = LastHidden[B, C] @ WTE[V, C]^T
    // Col-major: Logits^T[V, B] = WTE[V, C] @ LastHidden^T[C, B]
    CUBLAS_CHECK(cublasSgemm(
        cublas_,
        CUBLAS_OP_T, CUBLAS_OP_N,
        V, B, C,
        &one,
        weights_.wte, C,
        ws_.last_hidden, C,
        &zero,
        out_logits, V
    ));
}

std::vector<int> GPT2Model::generate_greedy(const std::vector<int>& prompt_tokens,
                                            int max_new_tokens,
                                            cudaStream_t stream) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("Prompt tokens must not be empty");
    }
    std::vector<int> seq = prompt_tokens;

    for (int step = 0; step < max_new_tokens; ++step) {
        int S = static_cast<int>(seq.size());
        if (S > ws_.max_S) break;

        CUDA_CHECK(cudaMemcpyAsync(
            ws_.d_tokens, seq.data(), S * sizeof(int), cudaMemcpyHostToDevice, stream
        ));
        forward(ws_.d_tokens, ws_.logits, /*B=*/1, S, stream);
        CUDA_CHECK(argmax(ws_.logits, ws_.d_next_tokens, /*B=*/1, cfg_.vocab_size, stream));

        int next_tok = -1;
        CUDA_CHECK(cudaMemcpyAsync(
            &next_tok, ws_.d_next_tokens, sizeof(int), cudaMemcpyDeviceToHost, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        seq.push_back(next_tok);
    }

    return seq;
}

std::vector<int> GPT2Model::generate_sample(const std::vector<int>& prompt_tokens,
                                            int max_new_tokens,
                                            int top_k,
                                            float temperature,
                                            unsigned long long seed,
                                            cudaStream_t stream) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("Prompt tokens must not be empty");
    }
    std::vector<int> seq = prompt_tokens;

    for (int step = 0; step < max_new_tokens; ++step) {
        int S = static_cast<int>(seq.size());
        if (S > ws_.max_S) break;

        CUDA_CHECK(cudaMemcpyAsync(
            ws_.d_tokens, seq.data(), S * sizeof(int), cudaMemcpyHostToDevice, stream
        ));
        forward(ws_.d_tokens, ws_.logits, /*B=*/1, S, stream);
        CUDA_CHECK(sampleTopK(
            ws_.logits, ws_.d_next_tokens, /*B=*/1, cfg_.vocab_size,
            top_k, temperature, seed, static_cast<unsigned long long>(step), stream
        ));

        int next_tok = -1;
        CUDA_CHECK(cudaMemcpyAsync(
            &next_tok, ws_.d_next_tokens, sizeof(int), cudaMemcpyDeviceToHost, stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        seq.push_back(next_tok);
    }

    return seq;
}
