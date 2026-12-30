// Independent greedy forward pass with llama.cpp. Use CPU F32 for numerical
// checks and the original packed GGUF on CUDA for performance comparisons.
#include "liteinfer/model/token_trace.h"
#include <llama.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static size_t free_bytes() {
    size_t available, total;
    auto status = cudaMemGetInfo(&available, &total);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return available;
}

int main(int argc, char** argv) try {
    if (argc == 4 && std::string(argv[1]) == "--expand") {
        if (std::filesystem::exists(argv[3]))
            throw std::runtime_error("Reference GGUF output already exists");
        auto params = llama_model_quantize_default_params();
        params.ftype = LLAMA_FTYPE_ALL_F32;
        params.allow_requantize = true;
        params.pure = true;
        return llama_model_quantize(argv[2], argv[3], &params) ? 1 : 0;
    }
    if (argc != 7 || (std::string(argv[5]) != "cuda" && std::string(argv[5]) != "cpu"))
        throw std::runtime_error("usage: llama_reference MODEL PROMPT OUTPUT_COUNT CONTEXT cpu|cuda TRACE_DIR|-");
    const bool gpu = std::string(argv[5]) == "cuda";
    const bool trace = std::string(argv[6]) != "-";
    const int limit = std::stoi(argv[3]), capacity = std::stoi(argv[4]);
    llama_log_set([](ggml_log_level level, const char* message, void*) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::cerr << message;
    }, nullptr);
    const auto start = Clock::now();
    const size_t initial = gpu ? free_bytes() : 0;
    size_t minimum = initial;
    llama_backend_init();
    if (gpu && !llama_supports_gpu_offload()) throw std::runtime_error("llama.cpp GPU offload unavailable");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("Cannot load llama.cpp model");
    const auto* vocab = llama_model_get_vocab(model.get());
    const int width = llama_vocab_n_tokens(vocab);
    const std::string text = "<|im_start|>user\n" + std::string(argv[2]) +
                             "<|im_end|>\n<|im_start|>assistant\n";
    int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, true);
    if (count <= 0 || limit < 1 || capacity < limit || count > capacity - limit)
        throw std::runtime_error("Invalid prompt or context");
    std::vector<llama_token> prompt(count);
    if (llama_tokenize(vocab, text.data(), text.size(), prompt.data(), count, false, true) != count)
        throw std::runtime_error("Tokenization failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_batch = std::max(32, count);
    cp.n_ubatch = std::min(512u, cp.n_batch);
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    // llama.cpp's flash path casts F32 K/V to F16 internally.
    if (!gpu) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = gpu;
    cp.n_threads = cp.n_threads_batch = 4;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("Cannot initialize llama.cpp context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("Cannot create llama.cpp batch");
    liteinfer::TokenTrace output;
    if (trace) output.open(argv[6], prompt);
    if (gpu) minimum = std::min(minimum, free_bytes());
    const auto loaded = Clock::now();
    auto first = loaded;
    double decode_ms = 0;
    int position = 0, next = -1;
    for (int step = 0; step < limit; ++step) {
        const auto before = Clock::now();
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < (step ? 1 : count); ++i) {
            int index = llama_batch_ext_add_token(batch.get(), 0, step ? next : prompt[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position))
                throw std::runtime_error("Cannot set llama.cpp input");
            ++position;
        }
        if (!llama_batch_ext_set_output_logits(batch.get(), step ? 0 : count - 1, true) ||
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
            throw std::runtime_error("llama.cpp forward failed");
        const float* logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits) throw std::runtime_error("Missing reference logits");
        next = std::max_element(logits, logits + width) - logits;
        if (step == 0) first = Clock::now();
        else decode_ms += ms(before, Clock::now());
        if (gpu) minimum = std::min(minimum, free_bytes());
        if (trace) {
            output.record(next, logits, width);
            if (llama_vocab_is_eog(vocab, next)) break;
        }
    }
    if (!trace) {
        std::cerr << "PROMPT_IDS";
        for (auto id : prompt) std::cerr << ' ' << id;
        std::cerr << '\n';
    }
    std::cout << "LITEINFER_METRICS {\"prompt_tokens\":" << count
              << ",\"setup_ms\":" << ms(start, loaded)
              << ",\"ttft_ms\":" << ms(start, first)
              << ",\"prefill_ms\":" << ms(loaded, first)
              << ",\"decode_ms\":" << decode_ms
              << ",\"decode_steps\":" << position - count
              << ",\"sampled_gpu_peak_mib\":" << (initial - minimum) / 1048576.0 << "}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
