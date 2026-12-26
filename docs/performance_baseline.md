# LiteInfer 端到端性能基线

## 测量对象

2026 年本地开发机：NVIDIA GeForce RTX 5060 Laptop GPU（`nvidia-smi` 报告 8151 MiB）。模型是 Qwen2.5-0.5B-Instruct Q4_K_M GGUF。当前实现把模型权重解码为 FP32 并上传 GPU；矩阵向量乘法使用 cuBLAS，提示词按 token 逐步执行。

这份基线用于比较 **LiteInfer 后续版本**。当前没有和 llama.cpp 的同 GPU、同量化格式性能对比，也不能据此声称比成熟推理工具更快。

## 运行方法

先按 [模型推理说明](model_inference.md) 构建 `build/liteinfer_generate`，再在 WSL 项目目录执行：

```bash
python3 benchmarks/bench_inference.py \
  --prompt "Explain CUDA memory coalescing in detail." \
  --max-new-tokens 64 --context 256 --repeat 3 \
  --output benchmarks/results/qwen2_5_0_5b_short_baseline.json

python3 benchmarks/bench_inference.py \
  --prompt "Explain CUDA memory coalescing in detail." \
  --prompt-repeat 20 --max-new-tokens 32 --context 512 --repeat 3 \
  --output benchmarks/results/qwen2_5_0_5b_long_prefill_baseline.json
```

脚本每轮启动新的推理进程，保留各轮的原始数据和生成文本，下面报告 3 轮的中位数。模型路径默认在当前 WSL 用户的 Hugging Face 缓存中查找，也可以使用 `--model` 指定。不同运行的系统文件缓存、GPU 时钟和后台负载会影响结果，比较优化版本时应使用相同机器、模型、提示词、上下文和重复次数，并重新跑基线。

## 当前结果

| 场景 | 输入 / 输出 token | 模型加载 | Prefill | 首 token 延迟 | Decode | GPU 显存采样增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 短提示词 | 18 / 64 | 2569 ms | 343 ms | 3026 ms | 95.6 步/秒 | 2568 MiB |
| 较长提示词 | 189 / 32 | 2633 ms | 2091 ms | 4862 ms | 96.6 步/秒 | 2576 MiB |

原始数据：[短提示词 JSON](../benchmarks/results/qwen2_5_0_5b_short_baseline.json)、[较长提示词 JSON](../benchmarks/results/qwen2_5_0_5b_long_prefill_baseline.json)。

## 指标口径

- **模型加载**：构造 `Model`，包括 GGUF 权重解码、上传 GPU 和分配 KV cache。
- **Prefill**：逐个处理输入 token；当前每个 `Model::next()` 都计算 logits 并复制到 CPU，因此是现有实现的端到端 prefill，不代表优化后的批量 prefill。
- **首 token 延迟（TTFT）**：程序开始计时到处理完最后一个输入 token，包含 tokenizer、模型加载和 prefill；不包含进程启动时间。
- **Decode 步/秒**：首个输出 token 由 prefill 给出；后续 `Model::next()` 的实际计算步数除以这些步骤的总耗时。遇到结束 token 时，步数和可见输出 token 数可能不同。
- **GPU 显存采样增量**：模型加载前的 `cudaMemGetInfo` 空闲显存与模型加载后、每个推理步骤后采到的最低空闲显存之差。它是采样估计，可能受其他 GPU 进程影响，也可能漏掉短暂峰值；**不是精确的进程峰值显存**。
- **端到端进程耗时**：脚本在进程外测得，包含进程启动与结束；原始 JSON 的 `end_to_end_ms` 中记录。

基线明确了下一步优化重点：量化权重 GPU 直算以降低显存占用，批量 prefill 以降低长提示词首 token 延迟。优化时还需同时检查输出一致性，不能只比较速度。
