
#include "liteinfer/ops/gemm.h"
#include <cuda_runtime.h>

namespace liteinfer {
constexpr int TILE_SIZE = 32;
constexpr int BLOCK_X = 32;
constexpr int BLOCK_Y = 8;
__global__ void gemm_coalesced_kernel(const float* A,const float* B,float* C,int M,int N,int K)
{
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];
    // 当前线程在 Block 中的线性编号
    int tid = threadIdx.y * BLOCK_X + threadIdx.x;
    // 当前 Block 负责的输出区域起点
    int block_row = blockIdx.y * TILE_SIZE;
    int block_col = blockIdx.x * TILE_SIZE;
    int col = block_col + threadIdx.x;
    // 每个线程计算四行、同一列
    int rows[4] = {
        block_row + threadIdx.y,
        block_row + threadIdx.y + 8,
        block_row + threadIdx.y + 16,
        block_row + threadIdx.y + 24
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int tile_num = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int tile_idx = 0; tile_idx < tile_num; tile_idx++)
    {
        // 每个线程负责搬运4个元素
        // 256个线程共同搬运1024个元素
        for (int j = 0; j < 4; j++) {
            int idx = tid + j * BLOCK_X * BLOCK_Y;
            int local_row = idx / TILE_SIZE;
            int local_col = idx % TILE_SIZE;
            int global_row_A = block_row + local_row;
            int global_col_A = tile_idx * TILE_SIZE + local_col;
            int global_row_B = tile_idx * TILE_SIZE + local_row;
            int global_col_B = block_col + local_col;
            s_A[local_row][local_col] =(global_row_A < M && global_col_A < K)? A[global_row_A * K + global_col_A]: 0.0f;
            s_B[local_row][local_col] =(global_row_B < K && global_col_B < N) ? B[global_row_B * N + global_col_B]: 0.0f;
        }
        __syncthreads();
        // 计算4个输出元素
        for (int k = 0; k < TILE_SIZE; k++) {
            float b = s_B[k][threadIdx.x];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                acc[r] += s_A[threadIdx.y + r * 8][k] * b;
            }
        }
        __syncthreads();
    }

    // 写回结果
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        if (rows[r] < M && col < N) {
            C[rows[r] * N + col] = acc[r];
        }
    }

}

// Host Wrapper
cudaError_t gemm_coalesced_f32(const float* A,const float* B,float* C, int M,int N,int K,cudaStream_t stream)
{
    dim3 threads(BLOCK_X, BLOCK_Y);
    dim3 blocks(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );
    gemm_coalesced_kernel<<<blocks, threads, 0, stream>>>(
        A, B, C, M, N, K
    );
    return cudaGetLastError();
}
} // namespace liteinfer
