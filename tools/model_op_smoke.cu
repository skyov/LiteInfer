#include "liteinfer/model/gguf_loader.h"
#include "liteinfer/ops/normalization.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: model_op_smoke <model.gguf>\n"; return 2; }
    float *input_gpu = nullptr, *weight_gpu = nullptr, *output_gpu = nullptr;
    try {
        liteinfer::GgufLoader model(argv[1]);
        auto weight = model.read_f32("blk.0.attn_norm.weight");
        const int hidden = model.u32("qwen2.embedding_length");
        if (weight.values.size() != static_cast<size_t>(hidden))
            throw std::runtime_error("RMSNorm weight shape mismatch");
        const float epsilon = model.f32("qwen2.attention.layer_norm_rms_epsilon");
        std::vector<float> input(hidden), output(hidden);
        for (int i = 0; i < hidden; ++i) input[i] = (i % 23 - 11) * 0.125f;
        check(cudaMalloc(&input_gpu, hidden * sizeof(float)));
        check(cudaMalloc(&weight_gpu, hidden * sizeof(float)));
        check(cudaMalloc(&output_gpu, hidden * sizeof(float)));
        check(cudaMemcpy(input_gpu, input.data(), hidden * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(weight_gpu, weight.values.data(), hidden * sizeof(float), cudaMemcpyHostToDevice));
        check(liteinfer::rms_norm_f32(input_gpu, weight_gpu, output_gpu, 1, hidden, epsilon));
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(output.data(), output_gpu, hidden * sizeof(float), cudaMemcpyDeviceToHost));
        double squares = 0.0;
        for (float x : input) squares += double(x) * x;
        double scale = 1.0 / std::sqrt(squares / hidden + epsilon);
        float max_error = 0.0f;
        for (int i = 0; i < hidden; ++i) {
            float expected = input[i] * scale * weight.values[i];
            max_error = std::max(max_error, std::fabs(expected - output[i]));
        }
        if (max_error > 2e-5f) throw std::runtime_error("RMSNorm result mismatch");
        std::cout << "PASS model RMSNorm weight + CUDA kernel, max error=" << max_error << '\n';
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        cudaFree(input_gpu); cudaFree(weight_gpu); cudaFree(output_gpu);
        return 1;
    }
    cudaFree(input_gpu); cudaFree(weight_gpu); cudaFree(output_gpu);
}
