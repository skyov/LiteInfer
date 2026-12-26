# Qwen2.5-0.5B GGUF single-request inference

`liteinfer_generate` loads the mixed-quantization GGUF tensors through ggml,
dequantizes them to FP32, and uploads them to GPU memory. It uses llama.cpp
only for the Qwen tokenizer and GGUF tensor decoding. The 24-layer forward
pass runs with LiteInfer's RMSNorm, NeoX RoPE, softmax and SiLU gate kernels;
cuBLAS performs matrix-vector projections. A per-layer FP32 KV cache supports
single-sequence, token-by-token greedy generation.

```bash
cmake -S . -B build -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT=/path/to/llama.cpp
cmake --build build -j --target liteinfer_generate
./build/liteinfer_generate /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  "Say hello." 8 64
```

Arguments are model path, user prompt, maximum new tokens (default 16), and
context capacity (default 512). The prompt is wrapped in a simple Qwen chat
template. The implementation processes prompt tokens sequentially and uses
greedy argmax; it is a correctness baseline, not a performance target.

For this GGUF file, the raw prompt `Say hello.` produced
`Hello! How can I assist you today` in LiteInfer. A short greedy generation
matched the local llama.cpp reference using the same chat tokens. Different
sampling settings and prompts require separate comparisons.

Current limits: one sequence, FP32 weights and KV cache, no batching, no
quantized GPU matvec, no GPU tokenizer, and a hard-coded simple user chat
template. Model loading is on demand from GGUF; dequantization does not
recover accuracy lost by the source quantization.
