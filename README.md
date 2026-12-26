# LiteInfer

从 CUDA 算子出发构建的单 GPU 大模型推理原型。当前版本可读取 Qwen2.5-0.5B-Instruct 的 GGUF 文件，在 NVIDIA GPU 上完成单请求、逐 token 的贪心生成。

> **项目阶段：正确性原型。** GGUF 权重目前会解码为 FP32 后上传 GPU；本项目尚未实现量化权重 GPU 直算、批量 prefill 或多请求调度，也没有与成熟推理框架的同 GPU 性能对比。

## 已实现

- CUDA FP32 算子：GEMM 实验、转置、RMSNorm、softmax、SiLU 门控和 RoPE（含 Qwen2 使用的 NeoX 布局）。
- GGUF 元数据与混合量化张量读取；Qwen2.5-0.5B 的 embedding、24 层前向、GQA attention、KV cache 和 logits 计算。
- 终端交互入口 `./liteinfer_chat`、算子正确性测试、访存与 GEMM 微基准、端到端推理性能基线。

推理数据流：

```text
文本 → tokenizer → embedding → 24 × (RMSNorm → Q/K/V → RoPE
     → attention + KV cache → MLP) → logits → argmax → 文本
```

矩阵向量投影使用 cuBLAS；GGUF 解析、量化张量解码及 tokenizer 使用本地构建的 llama.cpp/ggml。模型权重由 Qwen 提供，**不包含在本仓库中**。

## 构建

需要 Linux/WSL2、NVIDIA CUDA Toolkit、CMake 3.22+、C++17、Python 3.10+，以及已构建的 llama.cpp checkout。开发机使用 CUDA 12.8 和 RTX 5060 Laptop GPU。当前 `CMAKE_CUDA_ARCHITECTURES` 在 `CMakeLists.txt` 中固定为 `120`，其他 GPU 需修改该值后重新配置。

```bash
cmake -S . -B build \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT=/path/to/llama.cpp
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`LITEINFER_WITH_GGUF` 默认为 `OFF`；只学习独立 CUDA 算子时可以省略最后两个 GGUF 选项。`ctest` 目前注册了推理算子测试；模型生成通过下面的命令单独验证。

## 运行

下载 [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 的 `qwen2.5-0.5b-instruct-q4_k_m.gguf` 后，可直接指定模型文件：

```bash
./build/liteinfer_generate /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  "Say hello." 8 64
```

参数依次是模型路径、提示词、最多生成 token 数和上下文容量。交互式入口会从当前用户的 Hugging Face 缓存查找该模型，也支持 `--model` 指定路径：

```bash
./liteinfer_chat --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

在 `你>` 后输入问题，输入 `/exit` 退出。当前每个问题独立推理并重新加载模型，不保留聊天历史。

## 性能基线

RTX 5060 Laptop GPU 上，以固定模型和提示词各运行 3 次的中位数：

| 场景 | 输入 / 输出 token | 模型加载 | Prefill | 首 token 延迟 | Decode | 显存采样增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 短提示词 | 18 / 64 | 2569 ms | 343 ms | 3026 ms | 95.6 步/秒 | 2568 MiB |
| 较长提示词 | 189 / 32 | 2633 ms | 2091 ms | 4862 ms | 96.6 步/秒 | 2576 MiB |

显存值是采样得到的空闲显存差值，**不是精确进程峰值**。命令、测量口径和原始 JSON 见[性能基线](docs/performance_baseline.md)。

## 文档

- [中文项目说明与开发路线](docs/project_overview.md)
- [终端交互使用说明](docs/console_demo.md)
- [模型推理说明](docs/model_inference.md)
- [推理算子接口](docs/inference_ops.md)
- [GGUF 加载说明](docs/gguf_loading.md)

项目目前主要用于学习和验证单卡推理技术；下一阶段重点是量化 GPU matvec、批量 prefill 和显存预算管理。欢迎通过 issue 反馈可复现的问题。
