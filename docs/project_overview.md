# LiteInfer 项目说明

## 1. 项目定位

LiteInfer 是一个从 CUDA 算子实验逐步构建的大模型推理项目。当前目标是在单张消费级 NVIDIA GPU 上理解并实现模型推理的计算、显存使用和执行流程，最终形成可复现、适合个人显卡的轻量推理框架。

**当前状态：已能运行 Qwen2.5-0.5B-Instruct 的单请求逐 token 推理，并完成第一轮低显存优化。** 这份 Q4_K_M GGUF 的 Q4_K、Q5_0、Q6_K、Q8_0 矩阵权重以打包格式上传 GPU，由 CUDA 矩阵向量乘法按需解码；FP32 路径保留作对照。

## 2. 已实现的功能

| 模块 | 当前实现 | 位置 |
| --- | --- | --- |
| CUDA 基础实验 | FP32 GEMM 的 naive、shared tiling、register tiling、coalesced 版本；矩阵转置；连续访存与 shared memory bank conflict 实验 | `src/cuda/`、`benchmarks/` |
| 推理算子 | FP32 RMSNorm、按行 softmax、SiLU 门控、相邻通道 RoPE 和 Qwen2 使用的 NeoX RoPE | `src/cuda/`、`include/liteinfer/ops/` |
| GGUF 读取 | 读取模型元数据和原始打包权重，也可用 ggml 解码为 CPU FP32 作对照 | `src/model/gguf_loader.cpp` |
| 量化直算 | Q4_K、Q5_0、Q6_K、Q8_0 矩阵向量乘法、量化 embedding 读取、GPU argmax | `src/cuda/quantized_matvec.cu` |
| 单请求生成 | Qwen tokenizer、24 层前向、GQA attention、逐层 KV cache、最终 logits 和贪心选词 | `src/model/generate.cu` |
| 正确性检查 | 推理算子与 CPU 参考结果比较；真实模型量化矩阵算子与 ggml CPU 解码比较 | `tests/test_inference_ops.cu`、`tools/validate_quantized_matvec.cu` |

生成链路如下：

```text
用户文本 → Qwen tokenizer → token ID
        → embedding → [RMSNorm → Q/K/V 投影 → NeoX RoPE
        → KV cache → GQA attention → 输出投影 → 残差
        → RMSNorm → gate/up 投影 → SiLU 门控 → down 投影 → 残差] × 24
        → 最终 RMSNorm → logits → argmax → 下一个 token → 文本
```

其中，默认路径的矩阵向量投影使用项目 CUDA 量化算子，`--fp32` 对照路径使用 cuBLAS。RMSNorm、RoPE、softmax、SiLU 门控以及 attention 的分数与加权求和也由项目 CUDA 代码执行。llama.cpp 用于 GGUF 解析、CPU 对照解码和 tokenizer，不执行上述模型前向。

## 3. 运行环境与依赖

- Linux 或 WSL2、支持 CUDA 的 NVIDIA GPU、CMake 3.22+、C++17、CUDA Toolkit，以及 CUDA Runtime 和 cuBLAS。
- 模型生成目标需要一个**已构建**的 llama.cpp checkout，其 `ggml/include/gguf.h`、`include/llama.h`、`build/bin/libggml-base.so` 和 `build/bin/libllama.so` 可用。
- 当前 `CMakeLists.txt` 将 `CMAKE_CUDA_ARCHITECTURES` 固定为 `120`，对应开发机器。换 GPU 时需修改该配置，并重新运行 CMake 配置与构建。
- 已在 RTX 5060 Laptop GPU、CUDA 12.8 环境中构建和运行。运行时显存需求取决于权重格式、FP32 KV cache 的上下文容量及临时张量；已记录显存采样增量，但不是精确进程峰值。

基础算子可单独构建。要构建模型生成程序，在 WSL 中执行：

```bash
cd /path/to/LiteInfer
cmake -S . -B build \
  -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT=/path/to/llama.cpp
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`LITEINFER_WITH_GGUF` 默认为 `OFF`，以便只构建独立算子。`LITEINFER_GGML_ROOT` 必须指向本机已构建的 llama.cpp，而不是 GGUF 模型目录。

## 4. 使用现有 Qwen 模型

以下命令使用开发机器 Hugging Face 缓存中的模型；其他机器请替换为自己的 `.gguf` 路径：

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf"

./build/inspect_gguf "$MODEL"
./build/model_op_smoke "$MODEL"
./build/liteinfer_generate "$MODEL" "Say hello." 8 64
```

`liteinfer_generate` 参数依次为：模型路径、用户提示词、最多生成 token 数（默认 16）、上下文容量（默认 512）。它使用固定的单用户 Qwen 聊天格式，逐个处理提示词 token，再逐 token 生成；遇到结束 token 或上下文上限时停止。当前只支持贪心 `argmax`，不提供温度、top-k 等采样选项。

在上述英文短提示词下，本机生成结果为 `Hello! How can I assist you today`。使用相同原始聊天提示词的本机 llama.cpp 贪心参考运行得到相同的短输出；这是一项冒烟验证，不等于所有提示词或长度均已通过逐层数值对照。

## 5. 测试与性能实验的边界

- `ctest --test-dir build --output-on-failure` 当前注册的是推理算子测试，覆盖若干非整块尺寸、原地写入和无效参数；模型生成需按上面的命令单独运行。
- `tests/test_register.cu` 和 `tests/test_transpose.cu` 可手动运行。`tests/test_gemm.cpp` 目前只是打印标题，**没有验证 GEMM**；转置测试目前不会在数值比较失败时用非零状态退出。这两处需要补齐，不能把当前所有可执行测试都视为 CI 级正确性保证。
- `benchmarks/` 有 GEMM、转置和访存微基准；现在另有 [端到端性能基线](performance_baseline.md)，记录模型加载、prefill、首 token 延迟、decode 步速和显存采样增量。尚无与 llama.cpp 的同 GPU 公平性能对比。

## 6. 当前限制与下一阶段

当前仅支持 Qwen2.5-0.5B-Instruct GGUF 的单序列路径；模型参数按该架构接线，接口不是通用模型运行时。提示词 prefill 逐 token 执行，KV cache 仍使用 FP32；不支持 batching、显存预算管理或请求调度。模型运行还依赖外部 llama.cpp 的 GGUF 与 tokenizer 实现。

若项目要继续突出“适合个人显卡”，下一步工作顺序是：

1. 为量化算子建立更广的逐层数值对照，并与 llama.cpp 做同 GPU、同输入的性能对比。
2. 实现批量 prefill，并把 KV cache 改为 FP16/BF16，再测不同上下文长度下的速度和显存。
3. 在单请求结果稳定后，设计多请求调度与对外 API，并补齐自动化测试。

算子接口见 [推理算子说明](inference_ops.md)，GGUF 加载见 [GGUF 加载说明](gguf_loading.md)，当前生成程序见 [模型推理说明](model_inference.md)。
