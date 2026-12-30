#include "liteinfer/model/gguf_loader.h"
#include "liteinfer/ops/quantized_matvec.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void validate(const liteinfer::GgufLoader& model, const std::string& name,
              liteinfer::QuantType type) {
    const auto raw = model.read_raw(name);
    const auto decoded = model.read_f32(name);  // ggml's independent CPU decoder
    const int in = static_cast<int>(raw.shape.at(0));
    const int out = static_cast<int>(raw.shape.at(1));
    std::vector<float> input(in), actual(out), expected(out);
    for (int i = 0; i < in; ++i) input[i] = std::sin(i * 0.071f);
    for (int row = 0; row < out; ++row) {
        double sum = 0;
        for (int i = 0; i < in; ++i)
            sum += static_cast<double>(decoded.values[static_cast<size_t>(row) * in + i]) * input[i];
        expected[row] = static_cast<float>(sum);
    }
    void *weights = nullptr, *x = nullptr, *y = nullptr;
    check(cudaMalloc(&weights, raw.bytes.size()));
    check(cudaMalloc(&x, input.size() * sizeof(float)));
    check(cudaMalloc(&y, actual.size() * sizeof(float)));
    check(cudaMemcpy(weights, raw.bytes.data(), raw.bytes.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(liteinfer::quantized_matvec(weights, type, static_cast<float*>(x),
                                      static_cast<float*>(y), in, out));
    check(cudaMemcpy(actual.data(), y, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float worst = 0;
    for (int row = 0; row < out; ++row)
        worst = std::max(worst, std::abs(actual[row] - expected[row]) /
                                  (1.0f + std::abs(expected[row])));
    if (type == liteinfer::QuantType::Q5_0) {
        const int token = std::min(5, out - 1);
        check(liteinfer::quantized_embedding(weights, type, static_cast<float*>(y), token, in));
        std::vector<float> embedding(in);
        check(cudaMemcpy(embedding.data(), y, in * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < in; ++i)
            worst = std::max(worst, std::abs(embedding[i] -
                decoded.values[static_cast<size_t>(token) * in + i]));
    }
    cudaFree(y); cudaFree(x); cudaFree(weights);
    std::cout << name << ": max normalized error = " << worst << '\n';
    if (worst > 2e-4f) throw std::runtime_error("Quantized operator mismatch: " + name);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: validate_quantized_matvec <model.gguf>\n";
        return 2;
    }
    try {
        liteinfer::GgufLoader model(argv[1]);
        validate(model, "blk.0.attn_q.weight", liteinfer::QuantType::Q5_0);
        validate(model, "blk.0.attn_v.weight", liteinfer::QuantType::Q8_0);
        validate(model, "blk.11.ffn_down.weight", liteinfer::QuantType::Q4_K);
        validate(model, "blk.0.ffn_down.weight", liteinfer::QuantType::Q6_K);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
