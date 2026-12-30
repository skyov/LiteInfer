#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace liteinfer {

enum class QuantType { Q5_0, Q8_0, Q4_K, Q6_K };

// GGUF stores each output row as contiguous quantization blocks.
// `weights` points to the original packed bytes on the GPU.
cudaError_t quantized_matvec(const void* weights, QuantType type,
                            const float* input, float* output, int in, int out,
                            cudaStream_t stream = nullptr);

// Row-major input[tokens, in] and output[tokens, out]. Reuse each
// unpacked weight for multiple prompt positions within the same CUDA block.
cudaError_t quantized_matmul(const void* weights, QuantType type,
                            const float* input, float* output, int in, int out,
                            int tokens, cudaStream_t stream = nullptr);

// Read one embedding row directly from packed GGUF bytes.
cudaError_t quantized_embedding(const void* weights, QuantType type,
                                float* output, int token, int hidden,
                                cudaStream_t stream = nullptr);

// Returns one token index to the CPU; logits remain on the GPU.
cudaError_t argmax_f32(const float* logits, int count, int* device_index,
                      int* host_index,
                      cudaStream_t stream = nullptr);

}  // namespace liteinfer
