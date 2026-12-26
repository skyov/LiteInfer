#include "liteinfer/ops/transpose.h"

namespace liteinfer {

constexpr int TILE_SIZE = 32;

__global__ void transpose_naive_kernel(
    const float* A,
    float* B,
    int M,
    int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        B[col * M + row] = A[row * N + col];
    }
}

cudaError_t transpose_naive_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream
) {
    dim3 threads(32, 8);

    dim3 blocks(
        (N + 31) / 32,
        (M + 7) / 8
    );

    transpose_naive_kernel<<<blocks, threads, 0, stream>>>(
        A, B, M, N
    );

    return cudaGetLastError();
}
__global__ void transpose_shared_kernel(
    const float* A,
    float* B,
    int M,
    int N
) {
    __shared__ float tile[32][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 1. 连续加载 Global Memory
    for (int j = 0; j < 32; j += 8) {

        int row = blockIdx.y * 32 + ty + j;
        int col = blockIdx.x * 32 + tx;

        if (row < M && col < N) {
            tile[ty + j][tx] =
                A[row * N + col];
        }
    }

    __syncthreads();

    // 2. 转置后的输出坐标
    int out_row = blockIdx.y * 32 + tx;
    int out_col = blockIdx.x * 32 + ty;

    // 3. 交换 Shared Memory 索引并写入
    for (int j = 0; j < 32; j += 8) {

        int row = out_col + j;

        if (row < N && out_row < M) {
            B[row * M + out_row] =
                tile[tx][ty + j];
        }
    }
}
cudaError_t transpose_shared_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream
) {
    dim3 threads(32, 8);

    dim3 blocks(
        (N + 31) / 32,
        (M + 31) / 32
    );

    transpose_shared_kernel<<<blocks, threads, 0, stream>>>(
        A, B, M, N
    );

    return cudaGetLastError();
}
__global__ void transpose_padded_kernel(
    const float* A,
    float* B,
    int M,
    int N
) {
    __shared__ float tile[32][33];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 连续加载
    for (int j = 0; j < 32; j += 8) {
        int row = blockIdx.y * 32 + ty + j;
        int col = blockIdx.x * 32 + tx;

        if (row < M && col < N) {
            tile[ty + j][tx] = A[row * N + col];
        }
    }

    __syncthreads();

    // 转置输出
    int out_row = blockIdx.y * 32 + tx;
    int out_col = blockIdx.x * 32 + ty;

    for (int j = 0; j < 32; j += 8) {
        int row = out_col + j;

        if (row < N && out_row < M) {
            B[row * M + out_row] = tile[tx][ty + j];
        }
    }
}
cudaError_t transpose_padded_f32(
    const float* A,
    float* B,
    int M,
    int N,
    cudaStream_t stream
) {
    dim3 threads(32, 8);

    dim3 blocks(
        (N + 31) / 32,
        (M + 31) / 32
    );

    transpose_padded_kernel<<<blocks, threads, 0, stream>>>(
        A, B, M, N
    );

    return cudaGetLastError();
}
}