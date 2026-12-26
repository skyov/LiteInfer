#pragma once

#include <cuda_runtime_api.h>

namespace liteinfer {

// Adjacent-pair RoPE on [tokens, heads, head_dim].
// cos/sin: [max_positions, head_dim / 2], indexed from start_position.
// The tables must match the model's frequency and pair-order convention.
// out may alias input; positions are contiguous (single sequence).
cudaError_t rope_f32(const float* input, const float* cos_table,
                     const float* sin_table, float* out, int tokens,
                     int heads, int head_dim, int start_position,
                     int max_positions, cudaStream_t stream = nullptr);

// NeoX / Qwen2 layout: rotate channel pair (i, i + head_dim / 2).
cudaError_t rope_neox_f32(const float* input, const float* cos_table,
                          const float* sin_table, float* out, int tokens,
                          int heads, int head_dim, int start_position,
                          int max_positions, cudaStream_t stream = nullptr);

}  // namespace liteinfer
