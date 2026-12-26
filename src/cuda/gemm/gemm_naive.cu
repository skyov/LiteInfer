#include "liteinfer/ops/gemm.h"
#include <cuda_runtime.h>

namespace liteinfer {

// 1. 实现 Naive GEMM Kernel
// 2. 实现 gemm_f32 Host Wrapper
// 3. 检查参数
// 4. 配置 Grid / Block
// 5. 启动 Kernel
// 6. 返回启动错误状态
__global__ void gemm_naive_kernel(const float* A,const float* B, float* C, int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if(row<M&&col<N)
    {
        float sum=0;
        for(int i =0;i<K;i++)
        {
            sum+=A[row*K+i]*B[i*N+col];
        }
        C[row*N+col]=sum;
    }
}
template<int TILE_SIZE>
__global__ void gemm_tiled_kernel(const float* A,const float* B, float* C, int M, int N, int K)
{
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int tile_row = threadIdx.y;
    int tile_col = threadIdx.x;
    int tile_num = (K-1)/TILE_SIZE+1;
    float sum=0;
    for(int i=0;i<tile_num;i++)
    {
        //搬运数据
        int a_col=i*TILE_SIZE+tile_col;
        int b_row=i*TILE_SIZE+tile_row;
        s_A[tile_row][tile_col] =(row < M && a_col < K)? A[row * K + a_col]: 0.0f;
        s_B[tile_row][tile_col] =(b_row < K && col < N)? B[b_row * N + col]: 0.0f;
        __syncthreads();
        for(int k=0;k<TILE_SIZE;k++)
        {
            sum+=s_A[tile_row][k]*s_B[k][tile_col];
        }
        __syncthreads();
    }
    if(row<M&&col<N)
    {
        C[row*N+col]=sum;
    }
}
template<int TILE_SIZE>
__global__ void gemm_register_tiling_kernel(const float* A,const float* B, float* C, int M, int N, int K)
{
    __shared__ float s_A[TILE_SIZE*2][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE*2];
    int row = blockIdx.y * (2 * TILE_SIZE) + threadIdx.y;
    int col = blockIdx.x * (2 * TILE_SIZE) + threadIdx.x;
    int tile_row = threadIdx.y;
    int tile_col = threadIdx.x;
    int row1 = row+TILE_SIZE;
    int col1 = col+TILE_SIZE;
    int tile_num = (K-1)/(TILE_SIZE*2)+1;
    float sum_0=0;
    float sum_1=0;
    float sum_2=0;
    float sum_3=0;
    for(int i=0;i<tile_num;i++)
    {
        //搬运数据
        int a_col=i*TILE_SIZE*2+tile_col;
        int b_row=i*TILE_SIZE*2+tile_row;
        s_A[tile_row][tile_col] =(row < M && a_col < K)? A[row * K + a_col]: 0.0f;
        s_A[tile_row+TILE_SIZE][tile_col] = ((row+TILE_SIZE) < M && a_col < K)? A[(row+TILE_SIZE)  * K + a_col]: 0.0f;
        s_B[tile_row][tile_col] =(b_row < K && col < N)? B[b_row * N + col]: 0.0f;
        s_B[tile_row][tile_col+TILE_SIZE] =(b_row < K && (col+TILE_SIZE) < N)? B[b_row * N + (col+TILE_SIZE)]: 0.0f;
        __syncthreads();
        for(int k=0;k<TILE_SIZE;k++)
        {
            sum_0+=s_A[tile_row][k]*s_B[k][tile_col];
            sum_1+=s_A[tile_row][k]*s_B[k][tile_col+TILE_SIZE];
            sum_2+=s_A[tile_row+TILE_SIZE][k]*s_B[k][tile_col];
            sum_3+=s_A[tile_row+TILE_SIZE][k]*s_B[k][tile_col+TILE_SIZE];
        }
        __syncthreads();
        a_col=i*TILE_SIZE*2+tile_col+TILE_SIZE;
        b_row=i*TILE_SIZE*2+tile_row+TILE_SIZE;
        s_A[tile_row][tile_col] =(row < M && a_col < K)? A[row * K + a_col]: 0.0f;
        s_A[tile_row+TILE_SIZE][tile_col] = ((row+TILE_SIZE) < M && a_col < K)? A[(row+TILE_SIZE)  * K + a_col]: 0.0f;
        s_B[tile_row][tile_col] =(b_row < K && col < N)? B[b_row * N + col]: 0.0f;
        s_B[tile_row][tile_col+TILE_SIZE] =(b_row < K && (col+TILE_SIZE) < N)? B[b_row * N + (col+TILE_SIZE)]: 0.0f;
        __syncthreads();
        for(int k=0;k<TILE_SIZE;k++)
        {
            sum_0+=s_A[tile_row][k]*s_B[k][tile_col];
            sum_1+=s_A[tile_row][k]*s_B[k][tile_col+TILE_SIZE];
            sum_2+=s_A[tile_row+TILE_SIZE][k]*s_B[k][tile_col];
            sum_3+=s_A[tile_row+TILE_SIZE][k]*s_B[k][tile_col+TILE_SIZE];
        }
        __syncthreads();
    }
    if (row < M && col < N)
        C[row*N+col] = sum_0;
    if (row < M && col1 < N)
        C[row*N+col1] = sum_1;
    if (row1 < M && col < N)
        C[row1*N+col] = sum_2;
    if (row1 < M && col1 < N)
        C[row1*N+col1] = sum_3;
}
}

namespace liteinfer {

cudaError_t gemm_naive_f32(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return cudaErrorInvalidValue;

    dim3 block(16, 16);
    dim3 grid(
        (N + 15) / 16,
        (M + 15) / 16
    );

    gemm_naive_kernel<<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );

    return cudaGetLastError();
}

cudaError_t gemm_tiled_f32(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return cudaErrorInvalidValue;

    constexpr int T = 16;

    dim3 block(T, T);
    dim3 grid(
        (N + T - 1) / T,
        (M + T - 1) / T
    );

    gemm_tiled_kernel<T><<<grid, block, 0, stream>>>(
        A, B, C, M, N, K
    );

    return cudaGetLastError();
}

cudaError_t gemm_register_f32(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return cudaErrorInvalidValue;

    constexpr int T = 16;

    dim3 block(T, T);
    dim3 grid(
        (N + 2 * T - 1) / (2 * T),
        (M + 2 * T - 1) / (2 * T)
    );

    gemm_register_tiling_kernel<T>
        <<<grid, block, 0, stream>>>(
            A, B, C, M, N, K
        );

    return cudaGetLastError();
}

}
