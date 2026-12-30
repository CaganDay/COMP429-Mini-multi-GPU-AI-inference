#pragma once

#include "cuda_utils.cuh"

#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Single-node multi-GPU runtime using 1 host std::thread per GPU and ncclCommInitAll.
class TPRuntime {
public:
    TPRuntime() = default;

    explicit TPRuntime(int world_size) {
        init(world_size);
    }

    ~TPRuntime() {
        destroy();
    }

    TPRuntime(const TPRuntime&) = delete;
    TPRuntime& operator=(const TPRuntime&) = delete;

    void init(int world_size) {
        destroy();
        if (world_size < 1) {
            throw std::invalid_argument("TPRuntime: world_size must be >= 1");
        }

        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (world_size > device_count) {
            throw std::runtime_error(
                "TPRuntime: requested " + std::to_string(world_size) +
                " GPUs, but only " + std::to_string(device_count) + " visible"
            );
        }

        world_size_ = world_size;
        devs_.resize(world_size_);
        comms_.assign(world_size_, nullptr);
        streams_.assign(world_size_, nullptr);

        for (int r = 0; r < world_size_; ++r) {
            devs_[r] = r;
            CUDA_CHECK(cudaSetDevice(devs_[r]));
            CUDA_CHECK(cudaStreamCreate(&streams_[r]));
        }

        NCCL_CHECK(ncclCommInitAll(comms_.data(), world_size_, devs_.data()));
        CUDA_CHECK(cudaSetDevice(devs_[0]));
    }

    void destroy() {
        for (int r = 0; r < world_size_; ++r) {
            cudaSetDevice(devs_[r]);
            if (streams_[r]) {
                cudaStreamDestroy(streams_[r]);
                streams_[r] = nullptr;
            }
            if (comms_[r]) {
                ncclCommDestroy(comms_[r]);
                comms_[r] = nullptr;
            }
        }
        devs_.clear();
        comms_.clear();
        streams_.clear();
        world_size_ = 0;
    }

    int world_size() const { return world_size_; }
    int device(int rank) const { return devs_.at(rank); }
    ncclComm_t comm(int rank) const { return comms_.at(rank); }
    cudaStream_t stream(int rank) const { return streams_.at(rank); }

    // Launch one host thread per GPU, bind each thread to its device, and run:
    //   fn(int rank, ncclComm_t comm, cudaStream_t stream)
    template <typename Fn>
    void run_workers(Fn&& fn) {
        if (world_size_ <= 0) {
            throw std::runtime_error("TPRuntime: not initialized");
        }

        std::vector<std::thread> threads;
        threads.reserve(world_size_);
        std::mutex err_mu;
        std::exception_ptr first_err = nullptr;

        for (int r = 0; r < world_size_; ++r) {
            threads.emplace_back([this, r, &fn, &err_mu, &first_err]() {
                try {
                    CUDA_CHECK(cudaSetDevice(devs_[r]));
                    fn(r, comms_[r], streams_[r]);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(err_mu);
                    if (!first_err) {
                        first_err = std::current_exception();
                    }
                }
            });
        }

        for (auto& t : threads) {
            t.join();
        }
        if (first_err) {
            std::rethrow_exception(first_err);
        }
    }

private:
    int world_size_ = 0;
    std::vector<int> devs_;
    std::vector<ncclComm_t> comms_;
    std::vector<cudaStream_t> streams_;
};
