#include "liteinfer/model/gguf_loader.h"
#include "liteinfer/ops/activation.h"
#include "liteinfer/ops/normalization.h"
#include "liteinfer/ops/rope.h"
#include "liteinfer/ops/softmax.h"
#include "liteinfer/ops/quantized_matvec.h"

#include <llama.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS failure: " + std::to_string(status));
}

__global__ void embedding_kernel(const float* table, float* out, int token, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) out[i] = table[static_cast<size_t>(token) * hidden + i];
}
__global__ void add_kernel(float* out, const float* input, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] += input[i];
}
__global__ void score_kernel(const float* q, const float* cache, float* scores,
                             int length, int kv_heads, int head_dim, int heads) {
    int head = blockIdx.x;
    int position = threadIdx.x + blockIdx.y * blockDim.x;
    if (head >= heads || position >= length) return;
    int kv_head = head / (heads / kv_heads);
    const float* key = cache + (static_cast<size_t>(position) * kv_heads + kv_head) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += q[head * head_dim + d] * key[d];
    scores[static_cast<size_t>(head) * length + position] = dot * rsqrtf(float(head_dim));
}
__global__ void context_kernel(const float* scores, const float* cache, float* out,
                               int length, int kv_heads, int head_dim, int heads) {
    int head = blockIdx.x;
    int d = threadIdx.x;
    if (head >= heads || d >= head_dim) return;
    int kv_head = head / (heads / kv_heads);
    float sum = 0.0f;
    for (int position = 0; position < length; ++position) {
        size_t index = (static_cast<size_t>(position) * kv_heads + kv_head) * head_dim + d;
        sum += scores[static_cast<size_t>(head) * length + position] * cache[index];
    }
    out[head * head_dim + d] = sum;
}
// 1. **`Model(const std::string& path, int context)`**
// 这是 `Model` 的构造函数：创建 `Model` 对象的时候调用；接收两个参数：
//    - `path`：文件路径（一般是 gguf 模型文件路径，llama.cpp 这类代码里很常见）
//    - `context`：上下文窗口大小
// 2. **`: gguf_(path), context_(context)`**
// 这是**成员初始化列表**，在构造函数体 `{}` 执行之前，先初始化类成员：
//    - `gguf_(path)`：用 `path` 初始化成员 `gguf_`（加载 / 绑定 gguf 文件）
//    - `context_(context)`：把传入的上下文参数保存到成员 `context_`
class Model {
public:
    Model(const std::string& path, int context, bool fp32)
        : gguf_(path), context_(context), fp32_(fp32) {
        try {
        hidden_ = gguf_.u32("qwen2.embedding_length");
        heads_ = gguf_.u32("qwen2.attention.head_count");
        kv_heads_ = gguf_.u32("qwen2.attention.head_count_kv");
        ffn_ = gguf_.u32("qwen2.feed_forward_length");
        layers_ = gguf_.u32("qwen2.block_count");
        epsilon_ = gguf_.f32("qwen2.attention.layer_norm_rms_epsilon");
        const float theta = gguf_.f32("qwen2.rope.freq_base");
        if (context_ < 1 || context_ > int(gguf_.u32("qwen2.context_length")) ||
            hidden_ % heads_ || heads_ % kv_heads_ || hidden_ / heads_ > 1024)
            throw std::runtime_error("Unsupported model dimensions or context");
        head_dim_ = hidden_ / heads_;
        auto embed = gguf_.read_raw("token_embd.weight");
        vocab_size_ = embed.shape.at(1);
        embedding_ = load_matrix(embed, hidden_, vocab_size_);
        output_ = load_matrix("output.weight", hidden_, vocab_size_);
        output_norm_ = load("output_norm.weight", hidden_);
        for (int i = 0; i < layers_; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            Layer layer{};
            layer.attn_norm = load(p + "attn_norm.weight", hidden_);
            layer.ffn_norm = load(p + "ffn_norm.weight", hidden_);
            layer.q = load_matrix(p + "attn_q.weight", hidden_, hidden_);
            layer.k = load_matrix(p + "attn_k.weight", hidden_, kv_heads_ * head_dim_);
            layer.v = load_matrix(p + "attn_v.weight", hidden_, kv_heads_ * head_dim_);
            layer.q_bias = load(p + "attn_q.bias", hidden_);
            layer.k_bias = load(p + "attn_k.bias", kv_heads_ * head_dim_);
            layer.v_bias = load(p + "attn_v.bias", kv_heads_ * head_dim_);
            layer.attn_out = load_matrix(p + "attn_output.weight", hidden_, hidden_);
            layer.gate = load_matrix(p + "ffn_gate.weight", hidden_, ffn_);
            layer.up = load_matrix(p + "ffn_up.weight", hidden_, ffn_);
            layer.down = load_matrix(p + "ffn_down.weight", ffn_, hidden_);
            layer.k_cache = alloc(static_cast<size_t>(context_) * kv_heads_ * head_dim_);
            layer.v_cache = alloc(static_cast<size_t>(context_) * kv_heads_ * head_dim_);
            blocks_.push_back(layer);
        }
        auto temp = [this](size_t size) { return alloc(size); };
        state_ = temp(hidden_); norm_ = temp(hidden_); q_ = temp(hidden_);
        k_ = temp(kv_heads_ * head_dim_); v_ = temp(kv_heads_ * head_dim_);
        scores_ = temp(static_cast<size_t>(heads_) * context_);
        attn_ = temp(hidden_); projected_ = temp(hidden_);
        gate_ = temp(ffn_); up_ = temp(ffn_); mlp_ = temp(hidden_);
        logits_ = temp(vocab_size_);
        token_index_ = static_cast<int*>(alloc_bytes(sizeof(int)));
        std::vector<float> cs(static_cast<size_t>(context_) * head_dim_ / 2);
        std::vector<float> sn(cs.size());
        for (int pos = 0; pos < context_; ++pos)
            for (int pair = 0; pair < head_dim_ / 2; ++pair) {
                double angle = pos / std::pow(double(theta), 2.0 * pair / head_dim_);
                cs[static_cast<size_t>(pos) * head_dim_ / 2 + pair] = std::cos(angle);
                sn[static_cast<size_t>(pos) * head_dim_ / 2 + pair] = std::sin(angle);
            }
        cos_ = alloc(cs.size()); sin_ = alloc(sn.size());
        check(cudaMemcpy(cos_, cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(sin_, sn.data(), sn.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cublasCreate(&blas_));
        } catch (...) {
            if (blas_) cublasDestroy(blas_);
            for (void* ptr : allocations_) cudaFree(ptr);
            throw;
        }
    }
    ~Model() {
        if (blas_) cublasDestroy(blas_);
        for (void* ptr : allocations_) cudaFree(ptr);
    }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    int next(int token, int position, bool produce_logits = true) {
        if (token < 0 || token >= vocab_size_ || position < 0 || position >= context_)
            throw std::runtime_error("Token or position outside model bounds");
        if (embedding_.packed) {
            check(liteinfer::quantized_embedding(embedding_.data, embedding_.quant,
                                                state_, token, hidden_));
        } else {
            embedding_kernel<<<(hidden_ + 255) / 256, 256>>>(
                static_cast<const float*>(embedding_.data), state_, token, hidden_);
            check(cudaGetLastError());
        }
        for (const Layer& b : blocks_) {
            //模型开始计算
            check(liteinfer::rms_norm_f32(state_, b.attn_norm, norm_, 1, hidden_, epsilon_));
            matvec(b.q, norm_, q_, hidden_, hidden_); add(q_, b.q_bias, hidden_);
            matvec(b.k, norm_, k_, hidden_, kv_heads_ * head_dim_); add(k_, b.k_bias, kv_heads_ * head_dim_);
            matvec(b.v, norm_, v_, hidden_, kv_heads_ * head_dim_); add(v_, b.v_bias, kv_heads_ * head_dim_);
            check(liteinfer::rope_neox_f32(q_, cos_, sin_, q_, 1, heads_, head_dim_, position, context_));
            check(liteinfer::rope_neox_f32(k_, cos_, sin_, k_, 1, kv_heads_, head_dim_, position, context_));
            size_t offset = static_cast<size_t>(position) * kv_heads_ * head_dim_;
            size_t bytes = static_cast<size_t>(kv_heads_) * head_dim_ * sizeof(float);
            check(cudaMemcpy(b.k_cache + offset, k_, bytes, cudaMemcpyDeviceToDevice));
            check(cudaMemcpy(b.v_cache + offset, v_, bytes, cudaMemcpyDeviceToDevice));
            int length = position + 1;
            score_kernel<<<dim3(heads_, (length + 255) / 256), 256>>>(
                q_, b.k_cache, scores_, length, kv_heads_, head_dim_, heads_);
            check(cudaGetLastError());
            check(liteinfer::softmax_f32(scores_, scores_, heads_, length));
            context_kernel<<<heads_, head_dim_>>>(scores_, b.v_cache, attn_, length,
                                                    kv_heads_, head_dim_, heads_);
            check(cudaGetLastError());
            matvec(b.attn_out, attn_, projected_, hidden_, hidden_);
            add(state_, projected_, hidden_);
            check(liteinfer::rms_norm_f32(state_, b.ffn_norm, norm_, 1, hidden_, epsilon_));
            matvec(b.gate, norm_, gate_, hidden_, ffn_);
            matvec(b.up, norm_, up_, hidden_, ffn_);
            check(liteinfer::silu_mul_f32(gate_, up_, gate_, ffn_));
            matvec(b.down, gate_, mlp_, ffn_, hidden_);
            add(state_, mlp_, hidden_);
        }
        if (!produce_logits) return -1;
        check(liteinfer::rms_norm_f32(state_, output_norm_, norm_, 1, hidden_, epsilon_));
        matvec(output_, norm_, logits_, hidden_, vocab_size_);
        int result = 0;
        check(liteinfer::argmax_f32(logits_, vocab_size_, token_index_, &result));
        return result;
    }
private:
    struct Matrix {
        void* data = nullptr;
        liteinfer::QuantType quant = liteinfer::QuantType::Q5_0;
        bool packed = false;
    };
    struct Layer {
        float *attn_norm, *ffn_norm, *q_bias, *k_bias, *v_bias;
        Matrix q, k, v, attn_out, gate, up, down;
        float *k_cache, *v_cache;
    };
    void* alloc_bytes(size_t count) {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, count));
        allocations_.push_back(ptr);
        return ptr;
    }
    float* alloc(size_t count) {
        return static_cast<float*>(alloc_bytes(count * sizeof(float)));
    }
    float* upload(const liteinfer::GgufTensor& t, int input, int output = 1) {
        if (t.values.size() != static_cast<size_t>(input) * output ||
            t.shape.at(0) != input || (output != 1 && t.shape.at(1) != output))
            throw std::runtime_error("Unexpected GGUF tensor shape: " + t.name);
        float* ptr = alloc(t.values.size());
        check(cudaMemcpy(ptr, t.values.data(), t.values.size() * sizeof(float), cudaMemcpyHostToDevice));
        return ptr;
    }
    float* load(const std::string& name, int input, int output = 1) {
        return upload(gguf_.read_f32(name), input, output);
    }
    Matrix load_matrix(const std::string& name, int input, int output) {
        return load_matrix(gguf_.read_raw(name), input, output);
    }
    Matrix load_matrix(const liteinfer::GgufRawTensor& raw, int input, int output) {
        const std::string& name = raw.name;
        if (raw.shape.size() != 2 || raw.shape[0] != input || raw.shape[1] != output)
            throw std::runtime_error("Unexpected GGUF matrix shape: " + name);
        liteinfer::QuantType type = liteinfer::QuantType::Q5_0;
        size_t bytes_per_block = 0, block_size = 32;
        if (raw.type == "q5_0") { bytes_per_block = 22; }
        else if (raw.type == "q8_0") { type = liteinfer::QuantType::Q8_0; bytes_per_block = 34; }
        else if (raw.type == "q6_K") {
            type = liteinfer::QuantType::Q6_K; bytes_per_block = 210; block_size = 256;
        }
        else if (raw.type == "q4_K") {
            type = liteinfer::QuantType::Q4_K; bytes_per_block = 144; block_size = 256;
        }
        if (!fp32_ && bytes_per_block && input % block_size == 0) {
            const size_t expected = static_cast<size_t>(input / block_size) * output * bytes_per_block;
            if (raw.bytes.size() != expected)
                throw std::runtime_error("Unexpected GGUF packed matrix size: " + name);
            void* data = alloc_bytes(raw.bytes.size());
            check(cudaMemcpy(data, raw.bytes.data(), raw.bytes.size(), cudaMemcpyHostToDevice));
            return {data, type, true};
        }
        return {upload(gguf_.read_f32(name), input, output), type, false};
    }
    //这里使用的是 cuBLAS 库的矩阵向量乘法函数 cublasSgemv 来实现矩阵向量乘法操作。
    void matvec(const Matrix& weight, const float* input, float* output, int in, int out) {
        if (weight.packed) {
            check(liteinfer::quantized_matvec(weight.data, weight.quant, input, output, in, out));
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        check(cublasSgemv(blas_, CUBLAS_OP_T, in, out, &one,
                          static_cast<const float*>(weight.data), in,
                          input, 1, &zero, output, 1));
    }
    void add(float* output, const float* input, int count) {
        add_kernel<<<(count + 255) / 256, 256>>>(output, input, count);
        check(cudaGetLastError());
    }
    liteinfer::GgufLoader gguf_;
    int context_, hidden_, heads_, kv_heads_, ffn_, layers_, head_dim_, vocab_size_;
    bool fp32_;
    float epsilon_;
    cublasHandle_t blas_ = nullptr;
    std::vector<void*> allocations_;
    std::vector<Layer> blocks_;
    Matrix embedding_, output_;
    float *output_norm_, *state_, *norm_, *q_, *k_, *v_;
    float *scores_, *attn_, *projected_, *gate_, *up_, *mlp_, *logits_, *cos_, *sin_;
    int* token_index_ = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 7) {
        std::cerr << "usage: liteinfer_generate <model.gguf> <prompt> [max_new_tokens=16] [context=512] [--metrics] [--fp32]\n";
        return 2;
    }
    llama_model* tokenizer = nullptr;
    try {
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        bool metrics = false, fp32 = false;
        for (int i = 5; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--metrics" && !metrics) metrics = true;
            else if (flag == "--fp32" && !fp32) fp32 = true;
            else throw std::runtime_error("Unknown or duplicate option: " + flag);
        }
        const auto start = Clock::now();
        int new_tokens = argc > 3 ? std::stoi(argv[3]) : 16;
        int context = argc > 4 ? std::stoi(argv[4]) : 512;
        if (new_tokens < 1 || context < 1) throw std::runtime_error("Invalid limits");
        llama_model_params params = llama_model_default_params();
        params.vocab_only = true;
        tokenizer = llama_model_load_from_file(argv[1], params);
        if (!tokenizer) throw std::runtime_error("Could not load GGUF tokenizer");
        const llama_vocab* vocab = llama_model_get_vocab(tokenizer);
        std::string prompt = "<|im_start|>user\n" + std::string(argv[2]) +
                             "<|im_end|>\n<|im_start|>assistant\n";
        int needed = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, false, true);
        if (needed >= 0) throw std::runtime_error("Unexpected tokenizer sizing result");
        std::vector<llama_token> tokens(-needed);
        int count = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true);
        if (count <= 0 || count + new_tokens > context) throw std::runtime_error("Prompt exceeds context");
        tokens.resize(count);
        const auto tokenizer_done = Clock::now();
        size_t free_before = 0, total_bytes = 0, least_free = 0;
        if (metrics) {
            check(cudaMemGetInfo(&free_before, &total_bytes));
            least_free = free_before;
        }
        Model model(argv[1], context, fp32);
        const auto model_loaded = Clock::now();
        const auto sample_memory = [&]() {
            if (!metrics) return;
            size_t free_now = 0, total_now = 0;
            check(cudaMemGetInfo(&free_now, &total_now));
            least_free = std::min(least_free, free_now);
        };
        sample_memory();
        int next = 0;
        for (int position = 0; position < count; ++position)
            next = model.next(tokens[position], position, position == count - 1);
        const auto prefill_done = Clock::now();
        sample_memory();
        double decode_ms = 0.0;
        int decode_steps = 0, emitted_tokens = 0;
        for (int i = 0; i < new_tokens; ++i) {
            if (llama_vocab_is_eog(vocab, next)) break;
            char piece[8192];
            int n = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
            if (n < 0) throw std::runtime_error("Token piece exceeds buffer");
            std::cout.write(piece, n);
            std::cout.flush();
            ++emitted_tokens;
            if (i + 1 >= new_tokens || count + i + 1 >= context) break;
            const auto decode_start = Clock::now();
            next = model.next(next, count + i);
            decode_ms += elapsed_ms(decode_start, Clock::now());
            ++decode_steps;
            sample_memory();
        }
        std::cout << '\n';
        if (metrics) {
            const double peak_mib = static_cast<double>(free_before - least_free) / (1024.0 * 1024.0);
            std::cerr << std::fixed << std::setprecision(3)
                      << "LITEINFER_METRICS {\"tokenizer_ms\":" << elapsed_ms(start, tokenizer_done)
                      << ",\"model_load_ms\":" << elapsed_ms(tokenizer_done, model_loaded)
                      << ",\"prefill_ms\":" << elapsed_ms(model_loaded, prefill_done)
                      << ",\"ttft_ms\":" << elapsed_ms(start, prefill_done)
                      << ",\"decode_ms\":" << decode_ms
                      << ",\"decode_steps\":" << decode_steps
                      << ",\"decode_steps_per_s\":" << (decode_ms > 0 ? decode_steps * 1000.0 / decode_ms : 0.0)
                      << ",\"prompt_tokens\":" << count
                      << ",\"emitted_tokens\":" << emitted_tokens
                      << ",\"sampled_gpu_peak_mib\":" << peak_mib << "}\n";
        }
        llama_model_free(tokenizer);
    } catch (const std::exception& e) {
        if (tokenizer) llama_model_free(tokenizer);
        std::cerr << "Inference failed: " << e.what() << '\n';
        return 1;
    }
}
