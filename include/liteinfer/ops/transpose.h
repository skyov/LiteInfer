#pragma once

#include <cuda_runtime.h>

namespace liteinfer {

cudaError_t transpose_naive_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream = nullptr
);

cudaError_t transpose_shared_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream = nullptr
);

cudaError_t transpose_padded_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream = nullptr
);

}