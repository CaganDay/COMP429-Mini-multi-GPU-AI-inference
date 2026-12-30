#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nccl.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n",             \
                         __FILE__, __LINE__, cudaGetErrorString(err__),        \
                         static_cast<int>(err__));                             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST_ERROR()                                                \
    do {                                                                       \
        cudaError_t err__ = cudaGetLastError();                                \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA kernel launch error at %s:%d: %s (%d)\n", \
                         __FILE__, __LINE__, cudaGetErrorString(err__),        \
                         static_cast<int>(err__));                             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t status__ = (call);                                      \
        if (status__ != CUBLAS_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuBLAS error at %s:%d: status %d\n",         \
                         __FILE__, __LINE__, static_cast<int>(status__));      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define NCCL_CHECK(call)                                                       \
    do {                                                                       \
        ncclResult_t res__ = (call);                                           \
        if (res__ != ncclSuccess) {                                            \
            std::fprintf(stderr, "NCCL error at %s:%d: %s (%d)\n",             \
                         __FILE__, __LINE__, ncclGetErrorString(res__),        \
                         static_cast<int>(res__));                             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)
