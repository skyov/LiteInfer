#include "liteinfer/ops/activation.h"
#include "liteinfer/ops/normalization.h"
#include "liteinfer/ops/rope.h"
#include "liteinfer/ops/softmax.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Buffer {
    float* ptr = nullptr;
    explicit Buffer(size_t elements) { check_cuda(cudaMalloc(&ptr, elements * sizeof(float))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void upload(Buffer& dst, const std::vector<float>& src) {
    check_cuda(cudaMemcpy(dst.ptr, src.data(), src.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

std::vector<float> download(const Buffer& src, size_t elements) {
    std::vector<float> result(elements);
    check_cuda(cudaMemcpy(result.data(), src.ptr, elements * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return result;
}

void compare(const std::string& name, const std::vector<float>& actual,
             const std::vector<float>& expected, float atol = 2e-5f,
             float rtol = 2e-5f) {
    if (actual.size() != expected.size()) throw std::runtime_error(name + ": size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) ||
            std::fabs(actual[i] - expected[i]) >
                atol + rtol * std::fabs(expected[i])) {
            throw std::runtime_error(name + ": mismatch at " + std::to_string(i) +
                                     ", got " + std::to_string(actual[i]) +
                                     ", expected " + std::to_string(expected[i]));
        }
    }
    std::cout << "PASS " << name << " (" << actual.size() << " elements)\n";
}

std::vector<float> make_values(size_t count, float scale = 1.0f) {
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i)
        result[i] = scale * static_cast<float>((static_cast<int>(i * 37 % 101) - 50) / 17.0);
    return result;
}

void test_rms_norm(int rows, int hidden, bool in_place) {
    auto input = make_values(static_cast<size_t>(rows) * hidden);
    auto weight = make_values(hidden, 0.5f);
    std::vector<float> expected(input.size());
    constexpr float epsilon = 1e-5f;
    for (int row = 0; row < rows; ++row) {
        double squares = 0.0;
        for (int col = 0; col < hidden; ++col) {
            double value = input[static_cast<size_t>(row) * hidden + col];
            squares += value * value;
        }
        double scale = 1.0 / std::sqrt(squares / hidden + epsilon);
        for (int col = 0; col < hidden; ++col) {
            size_t i = static_cast<size_t>(row) * hidden + col;
            expected[i] = static_cast<float>(input[i] * scale * weight[col]);
        }
    }
    Buffer d_input(input.size()), d_weight(weight.size()), d_out(input.size());
    upload(d_input, input);
    upload(d_weight, weight);
    check_cuda(liteinfer::rms_norm_f32(d_input.ptr, d_weight.ptr,
                                      in_place ? d_input.ptr : d_out.ptr,
                                      rows, hidden, epsilon));
    check_cuda(cudaDeviceSynchronize());
    compare("RMSNorm " + std::to_string(rows) + "x" + std::to_string(hidden),
            download(in_place ? d_input : d_out, input.size()), expected);
}

void test_softmax(int rows, int cols, bool in_place) {
    auto input = make_values(static_cast<size_t>(rows) * cols, 3.0f);
    for (int row = 0; row < rows; ++row) input[static_cast<size_t>(row) * cols] += 100.0f;
    std::vector<float> expected(input.size());
    for (int row = 0; row < rows; ++row) {
        size_t base = static_cast<size_t>(row) * cols;
        float maximum = *std::max_element(input.begin() + base, input.begin() + base + cols);
        double sum = 0.0;
        for (int col = 0; col < cols; ++col) sum += std::exp(double(input[base + col] - maximum));
        for (int col = 0; col < cols; ++col)
            expected[base + col] = static_cast<float>(
                std::exp(double(input[base + col] - maximum)) / sum);
    }
    Buffer d_input(input.size()), d_out(input.size());
    upload(d_input, input);
    check_cuda(liteinfer::softmax_f32(d_input.ptr, in_place ? d_input.ptr : d_out.ptr,
                                     rows, cols));
    check_cuda(cudaDeviceSynchronize());
    compare("softmax " + std::to_string(rows) + "x" + std::to_string(cols),
            download(in_place ? d_input : d_out, input.size()), expected);
}

void test_silu_mul(int elements, bool in_place) {
    auto x = make_values(elements);
    auto gate = make_values(elements, 0.7f);
    std::vector<float> expected(elements);
    for (int i = 0; i < elements; ++i)
        expected[i] = static_cast<float>(
            (double(x[i]) / (1.0 + std::exp(-double(x[i])))) * gate[i]);
    Buffer d_x(elements), d_gate(elements), d_out(elements);
    upload(d_x, x);
    upload(d_gate, gate);
    check_cuda(liteinfer::silu_mul_f32(d_x.ptr, d_gate.ptr,
                                      in_place ? d_x.ptr : d_out.ptr, elements));
    check_cuda(cudaDeviceSynchronize());
    compare("SiLU gate " + std::to_string(elements),
            download(in_place ? d_x : d_out, elements), expected);
}

void test_rope(int tokens, int heads, int head_dim, bool in_place) {
    constexpr int max_positions = 32;
    constexpr int start_position = 7;
    int half = head_dim / 2;
    auto input = make_values(static_cast<size_t>(tokens) * heads * head_dim);
    std::vector<float> cos_table(static_cast<size_t>(max_positions) * half);
    std::vector<float> sin_table(cos_table.size());
    for (int position = 0; position < max_positions; ++position) {
        for (int pair = 0; pair < half; ++pair) {
            double angle = position / std::pow(10000.0, 2.0 * pair / head_dim);
            cos_table[static_cast<size_t>(position) * half + pair] = std::cos(angle);
            sin_table[static_cast<size_t>(position) * half + pair] = std::sin(angle);
        }
    }
    std::vector<float> expected(input.size());
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int pair = 0; pair < half; ++pair) {
                size_t i = (static_cast<size_t>(token) * heads + head) * head_dim + 2 * pair;
                size_t table = static_cast<size_t>(start_position + token) * half + pair;
                expected[i] = input[i] * cos_table[table] - input[i + 1] * sin_table[table];
                expected[i + 1] = input[i] * sin_table[table] + input[i + 1] * cos_table[table];
            }
        }
    }
    Buffer d_input(input.size()), d_cos(cos_table.size()), d_sin(sin_table.size()), d_out(input.size());
    upload(d_input, input);
    upload(d_cos, cos_table);
    upload(d_sin, sin_table);
    check_cuda(liteinfer::rope_f32(d_input.ptr, d_cos.ptr, d_sin.ptr,
                                  in_place ? d_input.ptr : d_out.ptr,
                                  tokens, heads, head_dim, start_position,
                                  max_positions));
    check_cuda(cudaDeviceSynchronize());
    compare("RoPE " + std::to_string(tokens) + "x" + std::to_string(heads) +
                "x" + std::to_string(head_dim),
            download(in_place ? d_input : d_out, input.size()), expected);
}

void test_rope_neox() {
    constexpr int tokens = 3, heads = 2, head_dim = 8, half = head_dim / 2;
    constexpr int start = 5, positions = 10;
    auto input = make_values(tokens * heads * head_dim);
    std::vector<float> cos_table(positions * half), sin_table(positions * half);
    for (int p = 0; p < positions; ++p)
        for (int pair = 0; pair < half; ++pair) {
            float angle = p * (pair + 1) * 0.07f;
            cos_table[p * half + pair] = std::cos(angle);
            sin_table[p * half + pair] = std::sin(angle);
        }
    std::vector<float> expected(input.size());
    for (int token = 0; token < tokens; ++token)
        for (int head = 0; head < heads; ++head)
            for (int pair = 0; pair < half; ++pair) {
                int base = (token * heads + head) * head_dim;
                float c = cos_table[(start + token) * half + pair];
                float s = sin_table[(start + token) * half + pair];
                expected[base + pair] = input[base + pair] * c - input[base + half + pair] * s;
                expected[base + half + pair] = input[base + pair] * s + input[base + half + pair] * c;
            }
    Buffer d_input(input.size()), d_cos(cos_table.size()), d_sin(sin_table.size());
    upload(d_input, input);
    upload(d_cos, cos_table);
    upload(d_sin, sin_table);
    check_cuda(liteinfer::rope_neox_f32(d_input.ptr, d_cos.ptr, d_sin.ptr,
                                       d_input.ptr, tokens, heads, head_dim,
                                       start, positions));
    check_cuda(cudaDeviceSynchronize());
    compare("RoPE NeoX", download(d_input, input.size()), expected);
}

void test_invalid_args() {
    Buffer buffer(4);
    if (liteinfer::rms_norm_f32(buffer.ptr, buffer.ptr, buffer.ptr, 1, 4, 0.0f) !=
            cudaErrorInvalidValue ||
        liteinfer::softmax_f32(buffer.ptr, buffer.ptr, 0, 4) != cudaErrorInvalidValue ||
        liteinfer::silu_mul_f32(buffer.ptr, buffer.ptr, buffer.ptr, 0) != cudaErrorInvalidValue ||
        liteinfer::rope_f32(buffer.ptr, buffer.ptr, buffer.ptr, buffer.ptr,
                            1, 1, 3, 0, 1) != cudaErrorInvalidValue ||
        liteinfer::rope_f32(buffer.ptr, buffer.ptr, buffer.ptr, buffer.ptr,
                            2, 1, 2, 1, 2) != cudaErrorInvalidValue)
        throw std::runtime_error("invalid argument checks failed");
    std::cout << "PASS invalid arguments\n";
}

}  // namespace

int main() {
    try {
        test_rms_norm(1, 1, false);
        test_rms_norm(3, 127, true);
        test_rms_norm(4, 1024, false);
        test_softmax(1, 1, false);
        test_softmax(5, 37, true);
        test_softmax(2, 1025, false);
        test_silu_mul(1, false);
        test_silu_mul(1003, true);
        test_rope(1, 1, 2, false);
        test_rope(3, 5, 14, true);
        test_rope_neox();
        test_invalid_args();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return 0;
}
