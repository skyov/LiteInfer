
#include <iostream>
#include <iomanip>
#include <vector>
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

constexpr int BLOCK_X = 32;
constexpr int BLOCK_Y = 8;

constexpr int BLOCKS = 128;
constexpr int LOOPS = 256;

// COLUMN=false: 按行读取
// COLUMN=true:  按列读取
template<int STRIDE, bool COLUMN>
__global__ void bank_test_kernel(float* output)
{
    __shared__ float data[32][STRIDE];

    int tid = threadIdx.y * BLOCK_X + threadIdx.x;

    // 初始化 Shared Memory
    // 256个线程共同初始化1024个元素
    for (int j = 0; j < 4; j++) {
        int idx = tid + j * 256;

        int row = idx / 32;
        int col = idx % 32;

        data[row][col] = 1.0f;
    }

    __syncthreads();

    int lane = threadIdx.x;
    int warp_row = threadIdx.y;

    int row;
    int col;

    if constexpr (COLUMN) {
        // 按列读取
        row = lane;
        col = warp_row;
    }
    else {
        // 按行读取
        row = warp_row;
        col = lane;
    }

    // volatile 确保循环中的读取不会被
    // 编译器简单地缓存为一次读取
    volatile float* shared = &data[0][0];

    float sum = 0.0f;

    for (int i = 0; i < LOOPS; i++) {
        sum += shared[row * STRIDE + col];
    }

    // 每个线程写入一个输出
    output[blockIdx.x * 256 + tid] = sum;
}

// Benchmark 函数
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

// 检查结果
bool check_result(float* d_output, int count)
{
    std::vector<float> h_output(count);

    CUDA_CHECK(cudaMemcpy(
        h_output.data(),
        d_output,
        count * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < count; i++) {
        if (std::fabs(h_output[i] - LOOPS) > 1e-3f) {
            std::cout << "Error at " << i
                      << ": " << h_output[i]
                      << std::endl;
            return false;
        }
    }

    return true;
}

int main()
{
    constexpr int WARMUP = 5;
    constexpr int REPEAT = 20;

    constexpr int OUTPUT_SIZE = BLOCKS * 256;

    float* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_output),
        OUTPUT_SIZE * sizeof(float)
    ));

    dim3 threads(BLOCK_X, BLOCK_Y);
    dim3 blocks(BLOCKS);

    std::cout << "\nLiteInfer Bank Conflict Benchmark\n";

    std::cout << "GPU: ";

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << prop.name << std::endl;

    std::cout << "Blocks: " << BLOCKS << std::endl;
    std::cout << "Threads per Block: 256" << std::endl;
    std::cout << "Loops per Thread: " << LOOPS << std::endl;

    std::cout << "\n";
    std::cout << std::left
              << std::setw(25) << "Kernel"
              << std::setw(18) << "Time(ms)"
              << "Result"
              << std::endl;

    std::cout << "---------------------------------------------\n";

    // A: 32x32，按行访问
    float time_A = benchmark(
        [&]() {
            bank_test_kernel<32, false>
                <<<blocks, threads>>>(d_output);

            CUDA_CHECK(cudaGetLastError());
        },
        WARMUP,
        REPEAT
    );

    bool pass_A = check_result(d_output, OUTPUT_SIZE);

    // B: 32x32，按列访问
    float time_B = benchmark(
        [&]() {
            bank_test_kernel<32, true>
                <<<blocks, threads>>>(d_output);

            CUDA_CHECK(cudaGetLastError());
        },
        WARMUP,
        REPEAT
    );

    bool pass_B = check_result(d_output, OUTPUT_SIZE);

    // C: 32x33，Padding后按列访问
    float time_C = benchmark(
        [&]() {
            bank_test_kernel<33, true>
                <<<blocks, threads>>>(d_output);

            CUDA_CHECK(cudaGetLastError());
        },
        WARMUP,
        REPEAT
    );

    bool pass_C = check_result(d_output, OUTPUT_SIZE);

    std::cout << std::fixed << std::setprecision(4);

    std::cout << std::left
              << std::setw(25) << "A: Row Access"
              << std::setw(18) << time_A
              << (pass_A ? "PASS" : "FAIL")
              << std::endl;

    std::cout << std::left
              << std::setw(25) << "B: Column Access"
              << std::setw(18) << time_B
              << (pass_B ? "PASS" : "FAIL")
              << std::endl;

    std::cout << std::left
              << std::setw(25) << "C: Padded Column"
              << std::setw(18) << time_C
              << (pass_C ? "PASS" : "FAIL")
              << std::endl;

    std::cout << "\n";

    CUDA_CHECK(cudaFree(d_output));

    return (pass_A && pass_B && pass_C)
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
