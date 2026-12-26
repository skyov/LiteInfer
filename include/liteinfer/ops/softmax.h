#pragma once

#include <cuda_runtime_api.h>

namespace liteinfer {

// Stable row-wise softmax over the last dimension of [rows, cols].
// out may alias input.
cudaError_t softmax_f32(const float* input, float* out, int rows, int cols,
                        cudaStream_t stream = nullptr);

}  // namespace liteinfer
