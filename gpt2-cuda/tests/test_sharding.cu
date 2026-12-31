#include "gpt2.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(EXIT_FAILURE);
    }
}

// Reconstruct full weights from N rank shards and verify bit-exact match with original.
static void verify_reconstruction(const GPT2Config& cfg, int world_size) {
    const size_t full_n = gpt2_full_weight_floats(cfg);
    std::vector<float> full(full_n);
    for (size_t i = 0; i < full_n; ++i) {
        full[i] = static_cast<float>((i * 1315423911ULL) % 100003ULL) * 0.001f - 50.0f;
    }

    std::vector<std::vector<float>> shards(world_size);
    for (int r = 0; r < world_size; ++r) {
        shards[r] = gpt2_shard_weights_host(full, cfg, r, world_size);
        require(shards[r].size() == gpt2_sharded_weight_floats(cfg, world_size),
                "shard size matches gpt2_sharded_weight_floats");
    }

    if (world_size == 1) {
        require(shards[0].size() == full.size(), "N=1 shard size equals full size");
        require(std::memcmp(shards[0].data(), full.data(), full.size() * sizeof(float)) == 0,
                "N=1 shard is byte-for-byte identical to full weights");
        std::printf("PASS sharding N=1 byte-for-byte identity (%zu floats)\n", full.size());
        return;
    }

    const size_t V = cfg.vocab_size;
    const size_t MaxS = cfg.max_seq_len;
    const size_t C = cfg.n_embd;
    const size_t FF = cfg.ff_dim();
    const size_t L = cfg.n_layer;
    const size_t C_local = C / static_cast<size_t>(world_size);
    const size_t FF_local = FF / static_cast<size_t>(world_size);

    std::vector<float> recon(full_n, 0.0f);
    std::vector<const float*> sp(world_size);
    for (int r = 0; r < world_size; ++r) sp[r] = shards[r].data();
    float* dst = recon.data();

    auto check_and_copy_replicated = [&](size_t count, const char* name) {
        std::memcpy(dst, sp[0], count * sizeof(float));
        for (int r = 1; r < world_size; ++r) {
            if (std::memcmp(sp[r], sp[0], count * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: replicated tensor %s differs on rank %d\n", name, r);
                std::exit(EXIT_FAILURE);
            }
        }
        for (int r = 0; r < world_size; ++r) sp[r] += count;
        dst += count;
    };

    check_and_copy_replicated(V * C, "wte");
    check_and_copy_replicated(MaxS * C, "wpe");

    for (size_t i = 0; i < L; ++i) {
        check_and_copy_replicated(C, "ln_1_w");
        check_and_copy_replicated(C, "ln_1_b");

        // Reconstruct c_attn_w [C, 3*C] from [C, 3*C_local] per rank
        for (int r = 0; r < world_size; ++r) {
            const float* s = sp[r];
            for (size_t row = 0; row < C; ++row) {
                const float* s_row = s + row * (3 * C_local);
                float* d_row = dst + row * (3 * C);
                std::memcpy(d_row + static_cast<size_t>(r) * C_local,         s_row,               C_local * sizeof(float));
                std::memcpy(d_row + C + static_cast<size_t>(r) * C_local,     s_row + C_local,     C_local * sizeof(float));
                std::memcpy(d_row + 2 * C + static_cast<size_t>(r) * C_local, s_row + 2 * C_local, C_local * sizeof(float));
            }
            sp[r] += C * (3 * C_local);
        }
        dst += C * (3 * C);

        // Reconstruct c_attn_b [3*C] from [3*C_local] per rank
        for (int r = 0; r < world_size; ++r) {
            const float* s = sp[r];
            std::memcpy(dst + static_cast<size_t>(r) * C_local,         s,               C_local * sizeof(float));
            std::memcpy(dst + C + static_cast<size_t>(r) * C_local,     s + C_local,     C_local * sizeof(float));
            std::memcpy(dst + 2 * C + static_cast<size_t>(r) * C_local, s + 2 * C_local, C_local * sizeof(float));
            sp[r] += 3 * C_local;
        }
        dst += 3 * C;

        // Reconstruct c_proj_w [C, C] from row-sharded [C_local, C] per rank
        for (int r = 0; r < world_size; ++r) {
            std::memcpy(dst + (static_cast<size_t>(r) * C_local) * C,
                        sp[r],
                        (C_local * C) * sizeof(float));
            sp[r] += C_local * C;
        }
        dst += C * C;

        check_and_copy_replicated(C, "c_proj_b");
        check_and_copy_replicated(C, "ln_2_w");
        check_and_copy_replicated(C, "ln_2_b");

        // Reconstruct mlp_fc_w [C, FF] from col-sharded [C, FF_local] per rank
        for (int r = 0; r < world_size; ++r) {
            const float* s = sp[r];
            for (size_t row = 0; row < C; ++row) {
                std::memcpy(dst + row * FF + static_cast<size_t>(r) * FF_local,
                            s + row * FF_local,
                            FF_local * sizeof(float));
            }
            sp[r] += C * FF_local;
        }
        dst += C * FF;

        // Reconstruct mlp_fc_b [FF] from [FF_local] per rank
        for (int r = 0; r < world_size; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * FF_local,
                        sp[r],
                        FF_local * sizeof(float));
            sp[r] += FF_local;
        }
        dst += FF;

        // Reconstruct mlp_proj_w [FF, C] from row-sharded [FF_local, C] per rank
        for (int r = 0; r < world_size; ++r) {
            std::memcpy(dst + (static_cast<size_t>(r) * FF_local) * C,
                        sp[r],
                        (FF_local * C) * sizeof(float));
            sp[r] += FF_local * C;
        }
        dst += FF * C;

        check_and_copy_replicated(C, "mlp_proj_b");
    }

    check_and_copy_replicated(C, "ln_f_w");
    check_and_copy_replicated(C, "ln_f_b");

    require(static_cast<size_t>(dst - recon.data()) == full_n, "reconstructed cursor at end");
    for (int r = 0; r < world_size; ++r) {
        require(static_cast<size_t>(sp[r] - shards[r].data()) == shards[r].size(),
                "shard cursor at end");
    }
    require(std::memcmp(recon.data(), full.data(), full.size() * sizeof(float)) == 0,
            "reconstructed full weights are bit-exact match");

    std::printf("PASS sharding N=%d reconstruction (%zu floats -> %zu floats/rank)\n",
                world_size, full.size(), shards[0].size());
}

static void verify_validation(const GPT2Config& cfg) {
    bool threw = false;
    try {
        TPConfig bad{};
        bad.rank = 0;
        bad.world_size = 5;  // 12 % 5 != 0
        bad.validate(cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "TPConfig::validate rejects world_size=5 for n_head=12");
    std::printf("PASS TPConfig::validate rejection check\n");
}

int main() {
    // Fast small config with GPT-2's 12 heads
    GPT2Config small_cfg{};
    small_cfg.vocab_size = 64;
    small_cfg.max_seq_len = 16;
    small_cfg.n_embd = 48;
    small_cfg.n_layer = 2;
    small_cfg.n_head = 12;

    verify_validation(small_cfg);
    verify_reconstruction(small_cfg, 1);
    verify_reconstruction(small_cfg, 2);
    verify_reconstruction(small_cfg, 4);

    // Also verify exact GPT-2 124M dimensions for N = 1, 2, 4
    GPT2Config full_cfg{};
    verify_reconstruction(full_cfg, 1);
    verify_reconstruction(full_cfg, 2);
    verify_reconstruction(full_cfg, 4);

    std::printf("PASS: All weight sharding tests succeeded!\n");
    return EXIT_SUCCESS;
}
