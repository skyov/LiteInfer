# LiteInfer 逐 token 性能基线

本页记录分块 prefill 之前的实验。当前版本用 `--chunk 1` 复现逐 token 路径，KV 写入已经改为直接写缓存。最新的同卡对照见[分块 prefill 实验](prefill.md)。

## 测量对象

本地开发机：NVIDIA GeForce RTX 5060 Laptop GPU（`nvidia-smi` 报告 8151 MiB）。模型是 Qwen2.5-0.5B-Instruct Q4_K_M GGUF。同一版本程序分别运行 `--fp32` 对照路径与默认量化直算路径。两个路径都对中间提示 token 跳过最终 logits 计算，最后一个提示 token 和每个 decode token 才计算 logits。

GGUF 中 170 个矩阵张量的类型为 Q4_K（12）、Q5_0（133）、Q6_K（12）和 Q8_0（13）；默认路径均以打包格式上传 GPU，并由本项目的 CUDA kernel 在矩阵向量乘法时解码。121 个 F32 张量（归一化权重和偏置）仍以 FP32 使用。`--fp32` 路径将矩阵权重解码为 FP32，使用 cuBLAS `Sgemv`。

## 复现命令

按 [模型推理说明](model_inference.md) 构建 `build/liteinfer_generate`，然后在 WSL 项目目录运行：

```bash
python3 benchmarks/bench_inference.py --chunk 1 \
  --max-new-tokens 64 --context 256 --repeat 3 --fp32 \
  --output benchmarks/results/qwen2_5_0_5b_short_fp32_control.json
python3 benchmarks/bench_inference.py --chunk 1 \
  --max-new-tokens 64 --context 256 --repeat 3 \
  --output benchmarks/results/qwen2_5_0_5b_short_quantized.json

python3 benchmarks/bench_inference.py --chunk 1 \
  --prompt-repeat 20 --max-new-tokens 32 --context 512 --repeat 3 --fp32 \
  --output benchmarks/results/qwen2_5_0_5b_long_fp32_control.json
python3 benchmarks/bench_inference.py --chunk 1 \
  --prompt-repeat 20 --max-new-tokens 32 --context 512 --repeat 3 \
  --output benchmarks/results/qwen2_5_0_5b_long_quantized.json
```

默认模型路径从当前 WSL 用户的 Hugging Face 缓存查找，也可用 `--model` 指定。每轮启动新进程；下表是 3 轮中位数。短提示词是 18 个输入 token，输出 64 个；较长提示词是 189 个输入 token，输出 32 个。

## 结果

| 场景 | 路径 | 加载 ms | Prefill ms | TTFT ms | Decode 步/秒 | 显存采样增量 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 短提示词 | FP32 对照 | 3590 | 310 | 4097 | 99.6 | 2568 |
| 短提示词 | 量化直算 | 718 | 131 | 1009 | 120.7 | 564 |
| 较长提示词 | FP32 对照 | 3191 | 1665 | 5035 | 93.6 | 2576 |
| 较长提示词 | 量化直算 | 697 | 1331 | 2208 | 119.1 | 570 |

原始数据：[短 FP32](../benchmarks/results/qwen2_5_0_5b_short_fp32_control.json)、[短量化](../benchmarks/results/qwen2_5_0_5b_short_quantized.json)、[长 FP32](../benchmarks/results/qwen2_5_0_5b_long_fp32_control.json)、[长量化](../benchmarks/results/qwen2_5_0_5b_long_quantized.json)。两种路径在这两组提示词上的贪心生成文本一致。量化算子也使用实际 GGUF 张量与 ggml 的 CPU 解码结果比较，运行方法：

```bash
./build/validate_quantized_matvec /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

## 指标口径与限制

- **模型加载**：构造 `Model`，包括读取权重、上传 GPU 和分配 KV cache。
- **Prefill**：按 token 逐步处理输入，不是批量矩阵乘法。该组历史结果反映逐 token 的耗时。
- **首 token 延迟（TTFT）**：从程序开始到最后一个提示 token 计算完首个输出 token，包含 tokenizer、模型加载和 prefill，不包含进程启动。
- **Decode 步/秒**：首个输出 token 由 prefill 给出；后续 `Model::next()` 的实际计算步数除以这些步骤总耗时。
- **显存采样增量**：模型加载前空闲显存与加载后、各推理步骤后采到的最低空闲显存之差。受其他进程影响，也可能漏掉短暂峰值；**不是精确进程峰值显存**。
- **端到端进程耗时**：脚本在进程外测得，包含进程启动与退出，见各 JSON 的 `end_to_end_ms`。

旧版（全部矩阵先解码为 FP32，且每个提示 token 都计算并复制 logits）的[短提示词](../benchmarks/results/qwen2_5_0_5b_short_baseline.json)和[长提示词](../benchmarks/results/qwen2_5_0_5b_long_prefill_baseline.json)结果保留作历史记录。性能会随 GPU 时钟、系统文件缓存和后台负载变化；这里没有与 llama.cpp 或 vLLM 做同硬件对比。
