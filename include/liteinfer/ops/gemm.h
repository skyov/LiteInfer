
#pragma once

#include <cuda_runtime_api.h>

namespace liteinfer {

// Naive GEMM
cudaError_t gemm_naive_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);

// Shared Memory Tiling GEMM
cudaError_t gemm_tiled_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);

// Register Tiling GEMM
cudaError_t gemm_register_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);
cudaError_t gemm_coalesced_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);
}
