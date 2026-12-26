#include "liteinfer/ops/normalization.h"

#include <cmath>
#include <cuda_runtime.h>

namespace liteinfer {
namespace {

constexpr int kBlockSize = 256;

__global__ void rms_norm_kernel(const float* input, const float* weight,
                                float* out, int hidden_size, float epsilon) {
    __shared__ float partial[kBlockSize];
    size_t base = static_cast<size_t>(blockIdx.x) * hidden_size;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < hidden_size; col += kBlockSize) {
        float value = input[base + col];
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    float scale = rsqrtf(partial[0] / hidden_size + epsilon);
    for (int col = threadIdx.x; col < hidden_size; col += kBlockSize) {
        out[base + col] = input[base + col] * scale * weight[col];
    }
}

}  // namespace

cudaError_t rms_norm_f32(const float* input, const float* weight, float* out,
                         int rows, int hidden_size, float epsilon,
                         cudaStream_t stream) {
    if (!input || !weight || !out || rows <= 0 || hidden_size <= 0 ||
        !std::isfinite(epsilon) || epsilon <= 0.0f) return cudaErrorInvalidValue;
    rms_norm_kernel<<<rows, kBlockSize, 0, stream>>>(
        input, weight, out, hidden_size, epsilon);
    return cudaGetLastError();
}

}  // namespace liteinfer
