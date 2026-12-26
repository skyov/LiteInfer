#include "liteinfer/ops/activation.h"

#include <cuda_runtime.h>

namespace liteinfer {
namespace {

__global__ void silu_mul_kernel(const float* x, const float* gate,
                                float* out, size_t elements) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) {
        float value = x[i];
        out[i] = (value / (1.0f + expf(-value))) * gate[i];
    }
}

}  // namespace

cudaError_t silu_mul_f32(const float* x, const float* gate, float* out,
                         int elements, cudaStream_t stream) {
    if (!x || !gate || !out || elements <= 0) return cudaErrorInvalidValue;
    constexpr int block_size = 256;
    silu_mul_kernel<<<(static_cast<size_t>(elements) + block_size - 1) / block_size,
                      block_size, 0, stream>>>(x, gate, out, elements);
    return cudaGetLastError();
}

}  // namespace liteinfer
