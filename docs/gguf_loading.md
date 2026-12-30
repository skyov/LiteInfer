# GGUF model loading

The optional `liteinfer_gguf` module reads GGUF metadata and individual packed
weight tensors. Its `read_f32` method can also decode a tensor to host FP32 for
reference checks. It uses the GGUF parser and quantization routines from a
local llama.cpp/ggml checkout. The model file is read on demand; it is not
copied or modified.

```bash
cmake -S . -B build -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT=/path/to/llama.cpp
cmake --build build -j --target inspect_gguf
./build/inspect_gguf /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

The inspected file reports GGUF V3, Qwen2 architecture, 24 layers, hidden size
896, 14 query heads, 2 KV heads, and 291 tensors. It contains F32, Q5_0, Q8_0,
Q4_K, and Q6_K tensors. Read each tensor using its own GGUF type. Conversion
to FP32 does not restore information lost by quantization.

The full single-request forward pass is documented in
[model_inference.md](model_inference.md).
