
#include "liteinfer/ops/transpose.h"

#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        std::cerr << "CUDA Error: "                            \
                  << cudaGetErrorString(err) << std::endl;    \
        std::exit(EXIT_FAILURE);                              \
    }                                                         \
} while (0)

constexpr int WARMUP = 10;
constexpr int REPEAT = 50;
constexpr int ROUNDS = 5;

// 单轮测试，返回平均 Kernel 延迟
template<typename Kernel>
float measure_once(
    Kernel kernel,
    float* d_A,
    float* d_B,
    size_t elements,
    int buffer_count,
    bool rotating
) {
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < REPEAT; i++) {

        int slot = rotating ? i % buffer_count : 0;

        float* A = d_A + slot * elements;
        float* B = d_B + slot * elements;

        CUDA_CHECK(kernel(A, B));
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed_ms, start, stop
    ));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed_ms / REPEAT;
}

// 多轮测试，取中位数
template<typename Kernel>
float benchmark(
    Kernel kernel,
    float* d_A,
    float* d_B,
    size_t elements,
    int buffer_count,
    bool rotating
) {
    // Warmup
    for (int i = 0; i < WARMUP; i++) {

        int slot = rotating ? i % buffer_count : 0;

        CUDA_CHECK(kernel(
            d_A + slot * elements,
            d_B + slot * elements
        ));
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times;

    for (int i = 0; i < ROUNDS; i++) {
        times.push_back(
            measure_once(
                kernel,
                d_A,
                d_B,
                elements,
                buffer_count,
                rotating
            )
        );
    }

    std::sort(times.begin(), times.end());

    return times[ROUNDS / 2];
}

struct Result {
    float time_ms;
    double bandwidth;
};

template<typename Kernel>
Result run_kernel(
    Kernel kernel,
    float* d_A,
    float* d_B,
    size_t elements,
    int buffer_count,
    bool rotating
) {
    float time = benchmark(
        kernel,
        d_A,
        d_B,
        elements,
        buffer_count,
        rotating
    );

    double bytes = 2.0 * elements * sizeof(float);

    double bandwidth = bytes / (time * 1e6);

    return {time, bandwidth};
}

void benchmark_transpose(
    int M,
    int N,
    const cudaDeviceProp& prop
) {
    size_t elements = static_cast<size_t>(M) * N;
    size_t bytes_per_matrix = elements * sizeof(float);

    // 每个 slot 包含一份 A 和一份 B
    size_t bytes_per_pair = 2 * bytes_per_matrix;

    // 目标工作集：至少达到 L2 的两倍
    size_t target_bytes =
        std::max(
            static_cast<size_t>(2) * prop.l2CacheSize,
            static_cast<size_t>(2) * bytes_per_pair
        );

    // 总工作集最多512 MiB
    constexpr size_t MAX_WORKING_SET = 512ULL * 1024 * 1024;

    int buffer_count = static_cast<int>(
        (target_bytes + bytes_per_pair - 1) / bytes_per_pair
    );

    buffer_count = std::max(buffer_count, 2);

    int max_buffers = static_cast<int>(
        MAX_WORKING_SET / bytes_per_pair
    );

    if (max_buffers < 2) {
        std::cerr << "Matrix too large for rotating benchmark\n";
        return;
    }

    buffer_count = std::min(buffer_count, max_buffers);

    size_t total_bytes = bytes_per_matrix * buffer_count;

    float* d_A = nullptr;
    float* d_B = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_A), total_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_B), total_bytes
    ));

    CUDA_CHECK(cudaMemset(d_A, 0, total_bytes));

    std::cout << "\n========================================\n";
    std::cout << "Matrix: M=" << M << " N=" << N << "\n";
    std::cout << "========================================\n";

    std::cout << "Buffer count: " << buffer_count << "\n";

    std::cout << "Working set: "
              << std::fixed << std::setprecision(1)
              << (2.0 * total_bytes / (1024.0 * 1024.0))
              << " MiB\n";

    auto run_mode = [&](const char* mode, bool rotating) {

        std::cout << "\n[" << mode << "]\n";

        Result results[3];

        results[0] = run_kernel(
            [&](const float* A, float* B) {
                return liteinfer::transpose_naive_f32(A, B, M, N);
            },
            d_A, d_B, elements, buffer_count, rotating
        );

        results[1] = run_kernel(
            [&](const float* A, float* B) {
                return liteinfer::transpose_shared_f32(A, B, M, N);
            },
            d_A, d_B, elements, buffer_count, rotating
        );

        results[2] = run_kernel(
            [&](const float* A, float* B) {
                return liteinfer::transpose_padded_f32(A, B, M, N);
            },
            d_A, d_B, elements, buffer_count, rotating
        );

        const char* names[] = {
            "Naive",
            "Shared",
            "Padded"
        };

        std::cout << std::left
                  << std::setw(15) << "Kernel"
                  << std::setw(15) << "Time(ms)"
                  << std::setw(18) << "Effective GB/s"
                  << "Speedup\n";

        std::cout << "------------------------------------------------------\n";

        for (int i = 0; i < 3; i++) {

            double speedup =
                results[0].time_ms / results[i].time_ms;

            std::cout << std::left
                      << std::setw(15) << names[i]
                      << std::setw(15) << results[i].time_ms
                      << std::setw(18) << results[i].bandwidth
                      << speedup << "x\n";
        }
    };

    run_mode("Hot Cache", false);
    run_mode("Rotating Buffer", true);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
}

int main() {

    cudaDeviceProp prop;

    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "LiteInfer Transpose Benchmark V2\n";
    std::cout << "GPU: " << prop.name << "\n";

    std::cout << "L2 Cache: "
              << prop.l2CacheSize / (1024.0 * 1024.0)
              << " MiB\n";

    std::cout << "Warmup: " << WARMUP << "\n";
    std::cout << "Repeat: " << REPEAT << "\n";
    std::cout << "Rounds: " << ROUNDS << "\n";

    std::cout << std::fixed << std::setprecision(3);

    benchmark_transpose(512, 512, prop);
    benchmark_transpose(2048, 2048, prop);
    benchmark_transpose(4096, 4096, prop);

    return 0;
}
