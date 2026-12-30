#include "liteinfer/model/gguf_loader.h"
#include <ggml.h>
#include <gguf.h>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: inspect_gguf <model.gguf>\n"; return 2; }
    try {
        liteinfer::GgufLoader model(argv[1]);
        std::cout << "architecture: " << model.str("general.architecture") << '\n'
                  << "layers: " << model.u32("qwen2.block_count") << '\n'
                  << "hidden: " << model.u32("qwen2.embedding_length") << '\n'
                  << "heads: " << model.u32("qwen2.attention.head_count") << '\n'
                  << "KV heads: " << model.u32("qwen2.attention.head_count_kv") << '\n'
                  << "RoPE theta: " << model.f32("qwen2.rope.freq_base") << '\n'
                  << "tensors: " << model.tensor_count() << '\n';
        auto t = model.read_f32("blk.0.attn_norm.weight");
        if (t.values.size() != 896) throw std::runtime_error("Unexpected norm size");
        for (float v : t.values) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite weight");
        std::cout << t.name << ": " << t.type << ", first=" << t.values.at(0) << '\n';
        auto q = model.read_f32("blk.0.ffn_down.weight");
        if (q.values.size() != 896u * 4864u) throw std::runtime_error("Unexpected FFN shape");
        for (float v : q.values) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite FFN weight");
        std::cout << q.name << ": " << q.type << ", elements=" << q.values.size()
                  << ", first=" << q.values.at(0) << '\n';
        for (const char* name : {"blk.1.ffn_down.weight", "blk.0.attn_q.weight", "blk.0.attn_v.weight"}) {
            auto w = model.read_f32(name);
            for (float v : w.values) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite quantized weight");
            std::cout << w.name << ": " << w.type << ", elements=" << w.values.size() << '\n';
        }
        for (const char* name : {"token_embd.weight", "output.weight", "blk.0.attn_output.weight",
                                  "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"}) {
            auto raw = model.read_raw(name);
            std::cout << raw.name << ": " << raw.type << ", bytes=" << raw.bytes.size() << '\n';
        }
        gguf_init_params params{};
        params.no_alloc = true;
        gguf_context* ctx = gguf_init_from_file(argv[1], params);
        if (!ctx) throw std::runtime_error("Cannot reopen GGUF metadata");
        std::map<std::string, int> counts;
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
            const std::string type = ggml_type_name(gguf_get_tensor_type(ctx, i));
            ++counts[type];
            if (type == "q4_K" && counts[type] == 1)
                std::cout << "first q4_K tensor: " << gguf_get_tensor_name(ctx, i) << '\n';
        }
        gguf_free(ctx);
        std::cout << "tensor types:";
        for (const auto& item : counts) std::cout << ' ' << item.first << '=' << item.second;
        std::cout << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
