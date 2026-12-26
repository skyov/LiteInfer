#include "liteinfer/ops/rope.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace liteinfer {
namespace {

__global__ void rope_kernel(const float* input, const float* cos_table,
                            const float* sin_table, float* out,
                            size_t pairs, int heads, int half_dim,
                            int start_position) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int pair = static_cast<int>(i % half_dim);
    int token = static_cast<int>(i / (static_cast<size_t>(heads) * half_dim));
    size_t table_index = static_cast<size_t>(start_position + token) * half_dim + pair;
    float c = cos_table[table_index];
    float s = sin_table[table_index];
    float even = input[2 * i];
    float odd = input[2 * i + 1];
    out[2 * i] = even * c - odd * s;
    out[2 * i + 1] = even * s + odd * c;
}

__global__ void rope_neox_kernel(const float* input, const float* cos_table,
                                 const float* sin_table, float* out,
                                 size_t pairs, int heads, int half_dim,
                                 int start_position) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int pair = static_cast<int>(i % half_dim);
    int token = static_cast<int>(i / (static_cast<size_t>(heads) * half_dim));
    size_t table = static_cast<size_t>(start_position + token) * half_dim + pair;
    size_t head_base = (i / half_dim) * (2 * half_dim);
    float first = input[head_base + pair];
    float second = input[head_base + half_dim + pair];
    float c = cos_table[table], s = sin_table[table];
    out[head_base + pair] = first * c - second * s;
    out[head_base + half_dim + pair] = first * s + second * c;
}

}  // namespace

cudaError_t rope_f32(const float* input, const float* cos_table,
                     const float* sin_table, float* out, int tokens,
                     int heads, int head_dim, int start_position,
                     int max_positions, cudaStream_t stream) {
    if (!input || !cos_table || !sin_table || !out || tokens <= 0 ||
        heads <= 0 || head_dim <= 0 || (head_dim & 1) ||
        start_position < 0 || max_positions <= 0 ||
        static_cast<int64_t>(start_position) + tokens > max_positions)
        return cudaErrorInvalidValue;
    size_t pairs = static_cast<size_t>(tokens) * heads * (head_dim / 2);
    constexpr int block_size = 256;
    rope_kernel<<<(pairs + block_size - 1) / block_size,
                  block_size, 0, stream>>>(input, cos_table, sin_table, out,
                                           pairs, heads, head_dim / 2,
                                           start_position);
    return cudaGetLastError();
}

cudaError_t rope_neox_f32(const float* input, const float* cos_table,
                          const float* sin_table, float* out, int tokens,
                          int heads, int head_dim, int start_position,
                          int max_positions, cudaStream_t stream) {
    if (!input || !cos_table || !sin_table || !out || tokens <= 0 ||
        heads <= 0 || head_dim <= 0 || (head_dim & 1) ||
        start_position < 0 || max_positions <= 0 ||
        static_cast<int64_t>(start_position) + tokens > max_positions)
        return cudaErrorInvalidValue;
    size_t pairs = static_cast<size_t>(tokens) * heads * (head_dim / 2);
    constexpr int block_size = 256;
    rope_neox_kernel<<<(pairs + block_size - 1) / block_size,
                       block_size, 0, stream>>>(input, cos_table, sin_table, out,
                                                pairs, heads, head_dim / 2,
                                                start_position);
    return cudaGetLastError();
}

}  // namespace liteinfer
