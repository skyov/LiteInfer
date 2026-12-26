
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cstdlib>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "liteinfer/ops/gemm.h"

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        std::cerr << "CUDA Error: "                            \
                  << cudaGetErrorString(err) << std::endl;    \
        std::exit(EXIT_FAILURE);                              \
    }                                                         \
} while (0)

#define CUBLAS_CHECK(call)                                    \
do {                                                          \
    cublasStatus_t status = call;                             \
    if (status != CUBLAS_STATUS_SUCCESS) {                    \
        std::cerr << "cuBLAS Error: " << status << std::endl;  \
        std::exit(EXIT_FAILURE);                              \
    }                                                         \
} while (0)

constexpr int WARMUP = 10;
constexpr int REPEAT = 100;

using GemmFunc = cudaError_t (*)(
    const float*,
    const float*,
    float*,
    int, int, int,
    cudaStream_t
);

// Benchmark 自定义 GEMM
float benchmark_gemm(
    const char* name,
    GemmFunc func,
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M, int N, int K
) {
    // Warmup
    for (int i = 0; i < WARMUP; i++) {
        CUDA_CHECK(func(d_A, d_B, d_C, M, N, K, nullptr));
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < REPEAT; i++) {
        CUDA_CHECK(func(d_A, d_B, d_C, M, N, K, nullptr));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed_ms, start, stop
    ));

    float avg_ms = elapsed_ms / REPEAT;

    double tflops =
        2.0 * M * N * K / (avg_ms * 1e9);

    std::cout << std::left
              << std::setw(22) << name
              << std::right
              << std::setw(12) << std::fixed
              << std::setprecision(4) << avg_ms
              << std::setw(12) << tflops
              << std::endl;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return avg_ms;
}


// Benchmark cuBLAS
float benchmark_cublas(
    cublasHandle_t handle,
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M, int N, int K
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    auto run = [&]() {
        // CUBLAS 默认列主序。
        // 通过交换 A、B 的位置实现行主序 GEMM。
        CUBLAS_CHECK(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_B, N,
            d_A, K,
            &beta,
            d_C, N
        ));
    };

    // Warmup
    for (int i = 0; i < WARMUP; i++) {
        run();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < REPEAT; i++) {
        run();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed_ms, start, stop
    ));

    float avg_ms = elapsed_ms / REPEAT;

    std::cout << std::left
              << std::setw(22) << "cuBLAS SGEMM"
              << std::right
              << std::setw(12) << std::fixed
              << std::setprecision(4) << avg_ms
              << std::setw(12)
              << 2.0 * M * N * K / (avg_ms * 1e9)
              << std::endl;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return avg_ms;
}


void run_benchmark(int M, int N, int K)
{
    std::cout << "\n========================================\n";
    std::cout << "Matrix: M=" << M
              << ", N=" << N
              << ", K=" << K << std::endl;
    std::cout << "========================================\n";

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : h_A) x = dist(gen);
    for (auto& x : h_B) x = dist(gen);

    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(),
        M * K * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B, h_B.data(),
        K * N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    std::cout << "\n";
    std::cout << std::left << std::setw(22) << "Kernel"
              << std::right << std::setw(12) << "Time(ms)"
              << std::setw(12) << "TFLOPS"
              << std::endl;

    std::cout << "--------------------------------------------------\n";

    benchmark_gemm(
        "Naive GEMM",
        liteinfer::gemm_naive_f32,
        d_A, d_B, d_C, M, N, K
    );

    benchmark_gemm(
        "Shared Tiling",
        liteinfer::gemm_tiled_f32,
        d_A, d_B, d_C, M, N, K
    );

    benchmark_gemm(
        "Register Tiling",
        liteinfer::gemm_register_f32,
        d_A, d_B, d_C, M, N, K
    );

    benchmark_gemm(
        "Coalesced GEMM",
        liteinfer::gemm_coalesced_f32,
        d_A, d_B, d_C, M, N, K
    );


    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    benchmark_cublas(
        handle, d_A, d_B, d_C, M, N, K
    );

    CUBLAS_CHECK(cublasDestroy(handle));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}


int main()
{
    int device = 0;
    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "LiteInfer GEMM Benchmark\n";
    std::cout << "GPU: " << prop.name << std::endl;

    run_benchmark(512, 512, 512);
    run_benchmark(1024, 1024, 1024);
    run_benchmark(2048, 2048, 2048);

    return 0;
}
