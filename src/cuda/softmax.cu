#include "liteinfer/ops/softmax.h"

#include <cfloat>
#include <cuda_runtime.h>

namespace liteinfer {
namespace {

constexpr int kBlockSize = 256;

__global__ void softmax_kernel(const float* input, float* out, int cols) {
    __shared__ float partial[kBlockSize];
    size_t base = static_cast<size_t>(blockIdx.x) * cols;
    float maximum = -FLT_MAX;
    for (int col = threadIdx.x; col < cols; col += kBlockSize)
        maximum = fmaxf(maximum, input[base + col]);
    partial[threadIdx.x] = maximum;
    __syncthreads();
    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
        __syncthreads();
    }
    maximum = partial[0];
    __syncthreads();  // All warps must read the maximum before partial is reused.
    float sum = 0.0f;
    for (int col = threadIdx.x; col < cols; col += kBlockSize) {
        float value = expf(input[base + col] - maximum);
        out[base + col] = value;
        sum += value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    float inverse = 1.0f / partial[0];
    for (int col = threadIdx.x; col < cols; col += kBlockSize)
        out[base + col] *= inverse;
}

}  // namespace

cudaError_t softmax_f32(const float* input, float* out, int rows, int cols,
                        cudaStream_t stream) {
    if (!input || !out || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    softmax_kernel<<<rows, kBlockSize, 0, stream>>>(input, out, cols);
    return cudaGetLastError();
}

}  // namespace liteinfer
