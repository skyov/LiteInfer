# Qwen2.5-0.5B GGUF single-request inference

`liteinfer_generate` reads the mixed-quantization GGUF tensors and keeps matrix
weights packed on the GPU. LiteInfer CUDA kernels perform Q4_K, Q5_0, Q6_K and
Q8_0 matrix-vector projections and decode embedding rows on demand. The program
uses llama.cpp/ggml for GGUF parsing, CPU reference decoding, and the Qwen
tokenizer. The 24-layer forward pass uses LiteInfer's RMSNorm, NeoX RoPE,
softmax and SiLU gate kernels. A per-layer FP32 KV cache supports single-sequence,
token-by-token greedy generation.

```bash
cmake -S . -B build -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT=/path/to/llama.cpp
cmake --build build -j --target liteinfer_generate
./build/liteinfer_generate /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  "Say hello." 8 64
```

Arguments are model path, user prompt, maximum new tokens (default 16), and
context capacity (default 512). The prompt is wrapped in a simple Qwen chat
template. Packed inference processes up to 64 consecutive prompt tokens per
chunk. Set `--chunk 1` for the sequential baseline or choose a size from 1 to
128. The FP32 control defaults to one token per chunk. Decode always advances
one token at a time.
Intermediate prompt tokens skip the final logits projection. GPU argmax returns
only the chosen token index to the CPU. Pass `--fp32` after the context argument
to run the decoded-FP32/cuBLAS control path; `--metrics` prints timing and
sampled GPU memory use. Use `--trace DIR` with a dedicated existing directory
to write prompt IDs, greedy decisions (including EOS) and full FP32 logits.
`--profile` measures prefill stages with CUDA events. Both switches add overhead.
The comparison script uses `--ignore-eos` to perform a fixed number of steps.

For this GGUF file, the raw prompt `Say hello.` produced
`Hello! How can I assist you today` in LiteInfer. A short greedy generation
matched the local llama.cpp reference using the same chat tokens. Different
sampling settings and prompts require separate comparisons.

The implementation uses one sequence, FP32 KV cache, a CPU tokenizer and a
fixed single-user chat template. Only the four packed
weight types in this GGUF have direct CUDA paths; other types use FP32 fallback.
Model loading is on demand from GGUF. Quantized inference cannot recover
accuracy lost by the source quantization.
