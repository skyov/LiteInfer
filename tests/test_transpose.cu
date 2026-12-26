
#include "liteinfer/ops/transpose.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        std::cerr << cudaGetErrorString(err) << std::endl;    \
        std::exit(EXIT_FAILURE);                              \
    }                                                         \
} while (0)

// CPU参考实现
void cpu_transpose(
    const float* A,
    float* B,
    int M,
    int N
) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            B[j * M + i] = A[i * N + j];
        }
    }
}
bool check_result(
    const std::vector<float>& ref,
    const std::vector<float>& result
) {
    float max_error = 0.0f;
    int error_count = 0;

    for (size_t i = 0; i < ref.size(); i++) {

        float error = std::fabs(ref[i] - result[i]);

        max_error = std::max(max_error, error);

        if (error > 1e-5f) {
            error_count++;
        }
    }

    std::cout << "Max error: " << max_error << std::endl;
    std::cout << "Error count: " << error_count << std::endl;

    return error_count == 0;
}
// 测试函数
void test_transpose(int M, int N) {

    size_t bytes_A = M * N * sizeof(float);
    size_t bytes_B = M * N * sizeof(float);

    std::vector<float> h_A(M * N);
    std::vector<float> h_ref(M * N);
    std::vector<float> h_result(M * N);

    for (int i = 0; i < M * N; i++) {
        h_A[i] = static_cast<float>(i % 100);
    }

    cpu_transpose(h_A.data(), h_ref.data(), M, N);

    float *d_A = nullptr;
    float *d_B = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), bytes_A,
        cudaMemcpyHostToDevice
    ));

    // ==========================
    // Test 1: Naive Transpose
    // ==========================

    CUDA_CHECK(liteinfer::transpose_naive_f32(
        d_A, d_B, M, N
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_result.data(), d_B, bytes_B,
        cudaMemcpyDeviceToHost
    ));

    std::cout << "Naive Transpose:" << std::endl;

    bool naive_pass = check_result(h_ref, h_result);

    std::cout << "Result: "
              << (naive_pass ? "PASS" : "FAIL")
              << "\n\n";

    // ==========================
    // Test 2: Shared Transpose
    // ==========================

    CUDA_CHECK(liteinfer::transpose_shared_f32(
        d_A, d_B, M, N
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_result.data(), d_B, bytes_B,
        cudaMemcpyDeviceToHost
    ));

    std::cout << "Shared Transpose:" << std::endl;

    bool shared_pass = check_result(h_ref, h_result);

    std::cout << "Result: "
              << (shared_pass ? "PASS" : "FAIL")
              << "\n\n";

    std::cout << "M=" << M << " N=" << N << std::endl;
    std::cout << "============================\n";



    CUDA_CHECK(liteinfer::transpose_padded_f32(
    d_A, d_B, M, N
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        h_result.data(), d_B, bytes_B,
        cudaMemcpyDeviceToHost
    ));

    std::cout << "Padded Transpose:" << std::endl;

    bool padded_pass = check_result(h_ref, h_result);

    std::cout << "Result: "
            << (padded_pass ? "PASS" : "FAIL")
            << "\n\n";
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
}

int main() {

    std::cout << "LiteInfer Transpose Test\n\n";

    test_transpose(512, 512);
    test_transpose(37, 53);
    test_transpose(100, 65);

    return 0;
}
