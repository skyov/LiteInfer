#include "liteinfer/ops/quantized_matvec.h"

#include <cuda_fp16.h>
#include <cfloat>

namespace liteinfer {
namespace {

constexpr int threads = 128;

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template <QuantType type>
__device__ __forceinline__ float weight_at(const uint8_t* row, int index) {
    if constexpr (type == QuantType::Q5_0) {
        const uint8_t* block = row + (index / 32) * 22;
        const int i = index % 32;
        const int q = i % 16;
        const int low = i < 16 ? block[6 + q] & 15 : block[6 + q] >> 4;
        const int high = (block[2 + i / 8] >> (i % 8)) & 1;
        return half_at(block) * (low + 16 * high - 16);
    } else if constexpr (type == QuantType::Q8_0) {
        const uint8_t* block = row + (index / 32) * 34;
        return half_at(block) * static_cast<int8_t>(block[2 + index % 32]);
    } else if constexpr (type == QuantType::Q4_K) {
        const uint8_t* block = row + (index / 256) * 144;
        const int i = index % 256;
        const int group = i / 32;
        const uint8_t* scales = block + 4;
        int scale, minimum;
        if (group < 4) {
            scale = scales[group] & 63;
            minimum = scales[group + 4] & 63;
        } else {
            scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
            minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        }
        const uint8_t q = block[16 + (i / 64) * 32 + i % 32];
        const int value = group % 2 ? q >> 4 : q & 15;
        return (half_at(block) * scale) * value - half_at(block + 2) * minimum;
    } else {
        const uint8_t* block = row + (index / 256) * 210;
        const int i = index % 256;
        const int chunk = i / 128;
        const int part = (i % 128) / 32;
        const int lane = i % 32;
        const uint8_t ql = block[chunk * 64 + lane + (part % 2) * 32];
        const uint8_t qh = block[128 + chunk * 32 + lane];
        const int low = part < 2 ? ql & 15 : ql >> 4;
        const int high = (qh >> (part * 2)) & 3;
        const int scale = static_cast<int8_t>(block[192 + chunk * 8 + part * 2 + lane / 16]);
        return half_at(block + 208) * scale * (low + 16 * high - 32);
    }
}

template <QuantType type, int tile>
__global__ void projection_kernel(const uint8_t* weights, const float* input,
                              float* output, int in, int out, int tokens) {
    const int row_id = blockIdx.x;
    const int row_bytes = type == QuantType::Q6_K ? (in / 256) * 210 :
                          type == QuantType::Q4_K ? (in / 256) * 144 :
                          (in / 32) * (type == QuantType::Q5_0 ? 22 : 34);
    const uint8_t* row = weights + static_cast<size_t>(row_id) * row_bytes;
    const int first = blockIdx.y * tile;
    float sum[tile] = {};
    for (int i = threadIdx.x; i < in; i += threads) {
        const float weight = weight_at<type>(row, i);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (tile == 1 || first + t < tokens)
                sum[t] += weight * input[(first + t) * in + i];
        }
    }
    // Reduce each token in the same order as the single-token path.
    __shared__ float partial[tile][threads];
    #pragma unroll
    for (int t = 0; t < tile; ++t) partial[t][threadIdx.x] = sum[t];
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            #pragma unroll
            for (int t = 0; t < tile; ++t)
                partial[t][threadIdx.x] += partial[t][threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x < tile && first + threadIdx.x < tokens)
        output[(first + threadIdx.x) * out + row_id] = partial[threadIdx.x][0];
}

template <QuantType type>
__global__ void embedding_kernel(const uint8_t* weights, float* output,
                                 int token, int hidden) {
    const int row_bytes = type == QuantType::Q6_K ? (hidden / 256) * 210 :
                          type == QuantType::Q4_K ? (hidden / 256) * 144 :
                          (hidden / 32) * (type == QuantType::Q5_0 ? 22 : 34);
    const uint8_t* row = weights + static_cast<size_t>(token) * row_bytes;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden;
         i += blockDim.x * gridDim.x)
        output[i] = weight_at<type>(row, i);
}

__global__ void argmax_kernel(const float* values, int count, int* result) {
    __shared__ float best_values[256];
    __shared__ int best_indices[256];
    float best = -FLT_MAX;
    int index = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const float value = values[i];
        if (value > best || (value == best && i < index)) {
            best = value;
            index = i;
        }
    }
    best_values[threadIdx.x] = best;
    best_indices[threadIdx.x] = index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            const float other = best_values[threadIdx.x + stride];
            const int other_index = best_indices[threadIdx.x + stride];
            if (other > best_values[threadIdx.x] ||
                (other == best_values[threadIdx.x] && other_index < best_indices[threadIdx.x])) {
                best_values[threadIdx.x] = other;
                best_indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = best_indices[0];
}

template <QuantType type>
void project(const uint8_t* weights, const float* input, float* output,
             int in, int out, int tokens, cudaStream_t stream) {
    if (tokens == 1) {
        projection_kernel<type, 1><<<out, threads, 0, stream>>>(weights, input, output, in, out, 1);
    } else {
        constexpr int tile = 8;
        dim3 grid(out, (tokens + tile - 1) / tile);
        projection_kernel<type, tile><<<grid, threads, 0, stream>>>(weights, input, output, in, out, tokens);
    }
}

}  // namespace

cudaError_t quantized_matvec(const void* weights, QuantType type,
                            const float* input, float* output, int in, int out,
                            cudaStream_t stream) {
    return quantized_matmul(weights, type, input, output, in, out, 1, stream);
}

cudaError_t quantized_matmul(const void* weights, QuantType type,
                            const float* input, float* output, int in, int out,
                            int tokens, cudaStream_t stream) {
    if (!weights || !input || !output || in <= 0 || out <= 0 || tokens <= 0 ||
        tokens > 65535 * 8 || int64_t(tokens) * in > INT32_MAX || int64_t(tokens) * out > INT32_MAX ||
        ((type == QuantType::Q6_K || type == QuantType::Q4_K) ? in % 256 : in % 32))
        return cudaErrorInvalidValue;
    const auto* bytes = static_cast<const uint8_t*>(weights);
    switch (type) {
        case QuantType::Q5_0:
            project<QuantType::Q5_0>(bytes, input, output, in, out, tokens, stream);
            break;
        case QuantType::Q8_0:
            project<QuantType::Q8_0>(bytes, input, output, in, out, tokens, stream);
            break;
        case QuantType::Q4_K:
            project<QuantType::Q4_K>(bytes, input, output, in, out, tokens, stream);
            break;
        case QuantType::Q6_K:
            project<QuantType::Q6_K>(bytes, input, output, in, out, tokens, stream);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t quantized_embedding(const void* weights, QuantType type,
                                float* output, int token, int hidden,
                                cudaStream_t stream) {
    if (!weights || !output || token < 0 || hidden <= 0 ||
        ((type == QuantType::Q6_K || type == QuantType::Q4_K) ? hidden % 256 : hidden % 32))
        return cudaErrorInvalidValue;
    const auto* bytes = static_cast<const uint8_t*>(weights);
    const int blocks = (hidden + 255) / 256;
    switch (type) {
        case QuantType::Q5_0:
            embedding_kernel<QuantType::Q5_0><<<blocks, 256, 0, stream>>>(bytes, output, token, hidden);
            break;
        case QuantType::Q8_0:
            embedding_kernel<QuantType::Q8_0><<<blocks, 256, 0, stream>>>(bytes, output, token, hidden);
            break;
        case QuantType::Q4_K:
            embedding_kernel<QuantType::Q4_K><<<blocks, 256, 0, stream>>>(bytes, output, token, hidden);
            break;
        case QuantType::Q6_K:
            embedding_kernel<QuantType::Q6_K><<<blocks, 256, 0, stream>>>(bytes, output, token, hidden);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t argmax_f32(const float* logits, int count, int* device_index,
                      int* host_index, cudaStream_t stream) {
    if (!logits || !device_index || !host_index || count <= 0) return cudaErrorInvalidValue;
    argmax_kernel<<<1, 256, 0, stream>>>(logits, count, device_index);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(host_index, device_index, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    return cudaStreamSynchronize(stream);
}

}  // namespace liteinfer
