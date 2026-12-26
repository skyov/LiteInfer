#include "liteinfer/ops/gemm.h"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
void cpu_gemm(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {

            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += A[row * K + k] *
                       B[k * N + col];
            }

            C[row * N + col] = sum;
        }
    }
}
template<int TILE_SIZE>
bool test_register_gemm(int M, int N, int K)
{
    // 1. 分配 CPU 内存
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C(M * N);
    std::vector<float> h_C_ref(M * N);

    // 2. 初始化随机数据
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : h_A) x = dist(gen);
    for (auto& x : h_B) x = dist(gen);

    // 3. CPU 计算参考结果
    cpu_gemm(
        h_A.data(), h_B.data(),
        h_C_ref.data(), M, N, K
    );

    // 4. 分配 GPU 显存
    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    // 5. CPU -> GPU
    cudaMemcpy(d_A, h_A.data(),
        M * K * sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(d_B, h_B.data(),
        K * N * sizeof(float), cudaMemcpyHostToDevice);

    // 6. 配置线程和 Block
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        (N + 2 * TILE_SIZE - 1) / (2 * TILE_SIZE),
        (M + 2 * TILE_SIZE - 1) / (2 * TILE_SIZE)
    );




    cudaError_t err = liteinfer::gemm_register_f32(
        d_A, d_B, d_C, M, N, K
    );

    if (err != cudaSuccess) {
        std::cerr << cudaGetErrorString(err) << std::endl;
        return false;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        std::cerr << cudaGetErrorString(err) << std::endl;
        return false;
    }


    if (err != cudaSuccess) {
        std::cerr << "Kernel launch error: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        std::cerr << "Kernel execution error: "
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }

    // 8. GPU -> CPU
    cudaMemcpy(h_C.data(), d_C,
        M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // 9. 比较结果
    float max_error = 0.0f;
    int error_count = 0;

    for (int i = 0; i < M * N; i++) {

        float error = std::fabs(h_C[i] - h_C_ref[i]);

        max_error = std::max(max_error, error);

        float tolerance =
            1e-3f + 1e-4f * std::fabs(h_C_ref[i]);

        if (error > tolerance) {
            error_count++;
        }
    }

    std::cout << "M=" << M
              << " N=" << N
              << " K=" << K << std::endl;

    std::cout << "Max error: "
              << max_error << std::endl;

    std::cout << "Error count: "
              << error_count << std::endl;

    std::cout << "Result: "
              << (error_count == 0 ? "PASS" : "FAIL")
              << std::endl << std::endl;

    // 10. 释放 GPU 显存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return error_count == 0;
}
int main()
{
    bool pass = true;

    pass &= test_register_gemm<16>(512, 512, 512);
    pass &= test_register_gemm<16>(37, 53, 29);
    pass &= test_register_gemm<16>(100, 65, 127);

    return pass ? 0 : 1;
}
