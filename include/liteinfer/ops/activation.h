#pragma once

#include <cuda_runtime_api.h>

namespace liteinfer {

// out[i] = (x[i] / (1 + exp(-x[i]))) * gate[i].
// All buffers contain elements floats. out may alias x or gate.
cudaError_t silu_mul_f32(const float* x, const float* gate, float* out,
                         int elements, cudaStream_t stream = nullptr);

}  // namespace liteinfer
