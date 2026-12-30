# LiteInfer

**面向消费级 NVIDIA 显卡的单卡 LLM 推理原型。** LiteInfer 用 C++17 和 CUDA 实现 Qwen2.5-0.5B-Instruct 的 24 层前向计算，适合学习量化权重如何参与计算、提示词如何分块处理，以及怎样验证优化后的生成结果。

[快速开始](#快速开始) · [推理实现](#推理实现) · [正确性验证](#正确性验证) · [性能对比](#性能对比) · [源码导读](#源码导读)

在 RTX 5060 Laptop GPU 上处理 **1024 个输入 token** 时，将逐 token 预填充改为每块最多 64 个 token，LiteInfer 的 prefill 吞吐从 **101.7 提升到 726.7 token/s**，首 token 延迟从 **11.03 秒降到 2.61 秒**。两种路径都使用同一份 Q4_K_M 权重。下文提供 [llama.cpp 同卡对照](#性能对比)和[逐步误差报告](benchmarks/results/qwen_correctness.json)。

## 快速开始

以下命令适用于 Linux 或 WSL2 的 Bash 环境。需要 NVIDIA GPU、CUDA Toolkit、支持 C++17 的编译器、CMake 3.22+、Python 3.10+、Git 和 curl。Python 脚本只使用标准库。

> **GPU 架构**　开发环境使用 CUDA 12.8 和计算能力 12.0 的 RTX 5060 Laptop GPU。[CMakeLists.txt](CMakeLists.txt) 将 `CMAKE_CUDA_ARCHITECTURES` 设为 `120`。使用其他架构时，请在配置项目之前将该值改为目标 GPU 对应的架构号。

### 1. 获取源码并构建依赖

在同一目录下克隆两个仓库。验证工具使用特定版本的 llama.cpp batch API，因此示例固定到已测试的提交。

```bash
git clone https://github.com/skyov/LiteInfer.git
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout --detach e89795bf78b5642f851d208c18e80de01eabbc3a
cd LiteInfer

cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build ../llama.cpp/build --target llama -j4
```

这里构建的 CPU 库提供 GGUF 解析、分词和数值参考。LiteInfer 自己的 CUDA 算子在下一步编译。运行 llama.cpp GPU 性能对照时，再按[实验说明](docs/prefill.md#同卡性能对照)单独构建 CUDA 后端。

### 2. 编译 LiteInfer

```bash
cmake -S . -B build \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DLITEINFER_WITH_GGUF=ON \
  -DLITEINFER_GGML_ROOT="$(realpath ../llama.cpp)"
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

只做独立 CUDA 算子实验时，可以跳过 llama.cpp 构建，用默认的 `LITEINFER_WITH_GGUF=OFF` 配置项目。

### 3. 准备模型并生成文本

以下命令从 Qwen 官方仓库下载已验证的 GGUF 文件。如果已有该文件，把 `MODEL` 设为本地路径即可。

```bash
MODEL="$PWD/build/qwen2.5-0.5b-instruct-q4_k_m.gguf"
curl -fL -o "$MODEL" \
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf"
echo "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  $MODEL" | sha256sum -c -
```

在同一个终端运行一次贪心生成。四个位置参数依次为模型路径、提示词、最大输出 token 数和上下文容量。

```bash
./build/liteinfer_generate "$MODEL" "Say hello." 8 64
```

本机的生成结果如下。

```text
Hello! How can I assist you today
```

要在终端连续提问，运行 `./liteinfer_chat --model "$MODEL"`。输入 `/exit` 退出。每次提问会启动独立进程并重新加载模型，各轮独立推理。

## 推理实现

```text
输入文本 → Qwen 聊天模板 → Token IDs → Embedding
  ↓
24 × Transformer 层
  ├─ RMSNorm → Q/K/V 投影 → NeoX RoPE → GQA + KV cache → 输出投影 → 残差
  └─ RMSNorm → Gate / Up 投影 → SiLU 门控 → Down 投影 → 残差
  ↓
最后一个位置 → RMSNorm → 词表投影 → GPU Argmax → 下一个 Token ID
```

- **量化投影**　这份 GGUF 的 170 个矩阵张量混用 Q4_K、Q5_0、Q6_K 和 Q8_0。GPU 保留打包权重，CUDA 线程按需解包，在寄存器中用 FP32 累加点积。归一化权重和偏置保留 FP32。
- **分块 prefill**　默认每块最多处理同一条提示词的 64 个位置。投影核每次解包的权重可供最多 8 个位置复用。因果遮罩保证每个位置只能访问自己和此前的 token。
- **KV cache 与 decode**　每层的 K/V 投影直接写入连续缓存，K 在原位应用 RoPE。每层有 14 个查询头和 2 个 KV 头，每个头 64 维。FP32 KV 缓存每个位置共占 24 KiB。生成时每步只将选中的 token ID 回传 CPU。

`--chunk 1` 可复现逐 token 路径。`--fp32` 会把同一份 GGUF 权重展开为 FP32，用 cuBLAS 计算投影，默认块大小为 1。两个选项可以组合使用。

## 正确性验证

在完成编译和模型准备后，运行下列命令。

```bash
./build/validate_quantized_matvec "$MODEL"
python3 tools/check_model.py --model "$MODEL"
```

第一个命令用 ggml 的 CPU 解码结果检查四种量化格式，覆盖单位置、完整的 8 位置计算块和尾部 1 个位置。第二个命令校验模型 SHA-256，将同一份 GGUF 展开为临时 FP32 文件，交给 llama.cpp CPU 计算参考 logits。需要约 2.5 GiB 临时磁盘空间，结果写入 `build/correctness.json`。

测试集包含英文、中文、533 token 长输入、特殊 token 和空输入。每组最多选择 4 个 token，遇到结束标记提前停止。串行和分块路径各完成 **18 次贪心选择**，两者的输入与输出 ID 均与参考一致。每一步比较全部 151,936 个 logits。

| 检查项 | 通过条件 | 两条路径中的最差值 |
| --- | ---: | ---: |
| 最大绝对误差 | < 1 × 10⁻³ | 7.89 × 10⁻⁵ |
| 平均绝对误差 | < 1 × 10⁻⁴ | 1.15 × 10⁻⁵ |
| 余弦相似度 | > 0.999999 | 0.999999999985 |

[固定 token 序列](tests/qwen_golden.json) · [完整误差报告](benchmarks/results/qwen_correctness.json) · [参考实现](tools/llama_reference.cpp)

## 性能对比

### 1024 token 输入下的端到端表现

RTX 5060 Laptop GPU，CUDA 12.8，Qwen2.5-0.5B-Instruct Q4_K_M，单请求，1280 个上下文位置。每条路径启动 3 个独立进程，表中列出各指标的中位数。

| 实现 | Prefill (token/s) | Decode (token/s) | 首 token 延迟 | 显存采样增量 |
| --- | ---: | ---: | ---: | ---: |
| LiteInfer · 逐 token | 101.7 | 68.0 | 11.03 s | 592 MiB |
| LiteInfer · 分块 | 726.7 | 69.0 | 2.61 s | 600 MiB |
| llama.cpp · CUDA | 4278.5 | 255.1 | 0.86 s | 726 MiB |

分块将 LiteInfer 的预填充吞吐提高到串行路径的 **7.14 倍**，显存采样增量增加 8 MiB。此长度下，llama.cpp CUDA 的 prefill 和 decode 吞吐仍然更高。

### 输入长度与预填充吞吐

吞吐单位为 token/s。加速比的分母是 LiteInfer 使用 `--chunk 1` 的实测值。

| 输入 token | LiteInfer 串行 | LiteInfer 分块 | 分块加速比 | llama.cpp CUDA |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 137.6 | 694.9 | 5.05× | 89.9 |
| 128 | 140.1 | 911.6 | 6.51× | 537.6 |
| 512 | 123.6 | 840.7 | 6.80× | 2195.0 |
| 1024 | 101.7 | 726.7 | 7.14× | 4278.5 |
| 2048 | 75.3 | 672.9 | 8.94× | 7189.6 |

输入由 Qwen 聊天模板和重复的 ` x` 构成。脚本逐项核对输入 ID，轮换执行顺序，固定运行 32 次 decode。首 token 延迟包含分词、加载和预填充。Prefill 计时从模型就绪开始，包含首次前向的初始化开销，短输入对这部分耗时尤其敏感。显存取设备空闲量的采样差值，受其他进程影响。

### 复现实验

```bash
# 在本机比较两种 prefill 块大小
python3 benchmarks/bench_inference.py --model "$MODEL" --prompt-repeat 20 --context 512 --chunk 1
python3 benchmarks/bench_inference.py --model "$MODEL" --prompt-repeat 20 --context 512 --chunk 64

# 构建 llama.cpp CUDA 后端后，复现上表的五组输入
python3 benchmarks/compare_prefill.py --model "$MODEL" --llama-bin build/llama-cuda/bin
```

[构建 CUDA 对照库与分段计时](docs/prefill.md) · [45 次运行的原始记录](benchmarks/results/qwen_prefill_comparison.json) · [早期 FP32 与量化权重对照](docs/performance_baseline.md)

## 源码导读

| 从哪里开始 | 可以看到什么 |
| --- | --- |
| [模型前向与生成循环](src/model/generate.cu) | `Model::forward` 如何处理一块输入、写入 KV cache，再进入逐 token 生成 |
| [量化 CUDA 投影](src/cuda/quantized_matvec.cu) | `weight_at` 的块格式解码、跨位置复用和并行归约 |
| [GGUF 读取](src/model/gguf_loader.cpp) | 按张量读取打包字节，以及 FP32 对照路径的解码 |
| [推理算子](docs/inference_ops.md) | RMSNorm、RoPE、softmax 和 SiLU 的接口与约束 |
| [模型回归](tools/check_model.py) | 输入集、逐步 logits 比较和通过阈值 |
| [同卡基准](benchmarks/compare_prefill.py) | 工作负载、GPU 卸载检查、计时和统计方法 |

## 许可与致谢

LiteInfer 源码采用 [MIT 许可](LICENSE)。GGUF 解析、分词与参考计算依赖 [llama.cpp 和 ggml](https://github.com/ggml-org/llama.cpp)。模型权重由 [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 单独发布，使用时请参阅模型仓库的许可条款。
