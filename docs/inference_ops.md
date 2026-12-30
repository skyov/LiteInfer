# FP32 inference operators

Packed GGUF matrix-vector operators for Q4_K, Q5_0, Q6_K and Q8_0 are declared
in `include/liteinfer/ops/quantized_matvec.h`. They keep weights compressed on
the GPU and multiply directly by an FP32 input vector. Use
`validate_quantized_matvec <model.gguf>` to compare them with ggml's CPU decoder.

The public CUDA entry points are in `include/liteinfer/ops/`. All tensor pointers
refer to device memory. The functions enqueue work on the supplied CUDA stream
(the default stream when omitted) and return kernel launch status. Synchronize
the stream to detect execution errors before consuming a result.

| Operator | Input layout | Output | Notes |
| --- | --- | --- | --- |
| `rms_norm_f32` | `input[rows, hidden_size]`, `weight[hidden_size]` | `out[rows, hidden_size]` | `epsilon` must be finite and positive. |
| `softmax_f32` | `input[rows, cols]` | `out[rows, cols]` | Stable row-wise softmax. No mask. |
| `silu_mul_f32` | `x[elements]`, `gate[elements]` | `out[elements]` | Computes `SiLU(x) * gate`. |
| `rope_f32` | `input[tokens, heads, head_dim]` | Same layout | Rotates adjacent `(even, odd)` channel pairs. |

For RoPE, `cos_table` and `sin_table` have layout
`[max_positions, head_dim / 2]`. Token `t` uses table row
`start_position + t`. The tables must be generated using the same frequency
and channel-pair convention as the model. The current API handles one
contiguous sequence, not independently positioned batches.

Each output may alias its input tensor (`input` for RMSNorm/softmax/RoPE,
either `x` or `gate` for SiLU). Other overlapping views are unsupported.
Dimensions must be positive. RoPE requires an even `head_dim` and valid
position range. Inputs to softmax and RMSNorm are expected to be finite.

Build and run the CPU-reference correctness checks on an NVIDIA GPU:

```bash
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j
ctest --test-dir build --output-on-failure
```

These are simple FP32 baseline kernels. There is one thread block per row
for normalization and softmax; no attention masking, half precision,
quantization, or fused attention is implemented yet.
