#pragma once

#include <cuda_runtime_api.h>

namespace liteinfer {

// Row-major input/output: [rows, hidden_size]; weight: [hidden_size].
// out may alias input. epsilon must be finite and positive.
cudaError_t rms_norm_f32(const float* input, const float* weight, float* out,
                         int rows, int hidden_size, float epsilon,
                         cudaStream_t stream = nullptr);

}  // namespace liteinfer
