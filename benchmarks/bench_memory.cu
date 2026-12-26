
#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        std::cerr << "CUDA Error: "                            \
                  << cudaGetErrorString(err) << std::endl;    \
        std::exit(EXIT_FAILURE);                              \
    }                                                         \
} while (0)

// Kernel A: 连续访问
__global__ void coalesced_kernel(const float* input,float* output,size_t n)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        output[tid] = input[tid];
    }
}

// Kernel B: 跨步访问
__global__ void strided_kernel(
    const float* input,
    float* output,
    size_t n,
    int stride
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        output[tid] = input[tid * stride];
    }
}

// 计时函数
template<typename KernelFunc>
float benchmark(
    KernelFunc kernel,
    int warmup,
    int repeat
) {
    for (int i = 0; i < warmup; i++) {
        kernel();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repeat; i++) {
        kernel();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed_ms, start, stop
    ));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return elapsed_ms / repeat;
}

int main() {
    // 每个 Kernel 处理的元素数量
    const size_t N = 1 << 22;

    const int BLOCK_SIZE = 256;
    const int WARMUP = 10;
    const int REPEAT = 30;

    const int strides[] = {1, 2, 4, 8, 16, 32};

    const int max_stride = 32;

    // 分配 GPU 内存
    float* d_input = nullptr;
    float* d_output = nullptr;

    size_t input_bytes =
        N * max_stride * sizeof(float);

    size_t output_bytes =
        N * sizeof(float);

    CUDA_CHECK(cudaMalloc(
        &d_input, input_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        &d_output, output_bytes
    ));

    // 初始化数据
    CUDA_CHECK(cudaMemset(
        d_input, 0, input_bytes
    ));

    CUDA_CHECK(cudaMemset(
        d_output, 0, output_bytes
    ));

    int blocks =
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    std::cout << "\nLiteInfer Memory Coalescing Benchmark\n";

    std::cout << "N = " << N << std::endl;
    std::cout << "Block Size = " << BLOCK_SIZE << std::endl;
    std::cout << "Warmup = " << WARMUP << std::endl;
    std::cout << "Repeat = " << REPEAT << std::endl;

    std::cout << "\n";
    std::cout << std::left
              << std::setw(12) << "Stride"
              << std::setw(18) << "Time(ms)"
              << std::setw(20) << "Logical GB/s"
              << std::endl;

    std::cout << "---------------------------------------------\n";

    // 测试连续访问
    float time = benchmark(
        [&]() {
            coalesced_kernel<<<blocks, BLOCK_SIZE>>>(
                d_input, d_output, N
            );
            CUDA_CHECK(cudaGetLastError());
        },
        WARMUP,
        REPEAT
    );

    double logical_bytes =
        2.0 * N * sizeof(float);

    double bandwidth =
        logical_bytes / (time * 1e6);

    std::cout << std::left
              << std::setw(12) << "1"
              << std::setw(18) << std::fixed
              << std::setprecision(4) << time
              << std::setw(20) << bandwidth
              << std::endl;

    // 测试跨步访问
    for (int stride : strides) {

        time = benchmark(
            [&]() {
                strided_kernel<<<blocks, BLOCK_SIZE>>>(
                    d_input,
                    d_output,
                    N,
                    stride
                );
                CUDA_CHECK(cudaGetLastError());
            },
            WARMUP,
            REPEAT
        );

        bandwidth =
            logical_bytes / (time * 1e6);

        std::cout << std::left
                  << std::setw(12) << stride
                  << std::setw(18) << std::fixed
                  << std::setprecision(4) << time
                  << std::setw(20) << bandwidth
                  << std::endl;
    }

    // 检查输出
    std::vector<float> h_output(3);

    CUDA_CHECK(cudaMemcpy(
        h_output.data(),
        d_output,
        sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    std::cout << "\nOutput check: "
              << h_output[0] << std::endl;

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}
