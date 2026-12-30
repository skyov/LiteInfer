# 分块 prefill 的验证与复现

## 准备

本次使用 WSL2、RTX 5060 Laptop GPU、驱动 617.42、CUDA Runtime 12080、cuBLAS 120805 和 llama.cpp `e89795bf78b5642f851d208c18e80de01eabbc3a`。显卡使用系统动态时钟。下列命令从 LiteInfer 根目录运行，假设同级的 llama.cpp 已检出该提交。

```bash
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build ../llama.cpp/build --target llama -j4
cmake -S . -B build -DLITEINFER_WITH_GGUF=ON -DLITEINFER_GGML_ROOT="$(realpath ../llama.cpp)" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

使用 [Qwen2.5-0.5B-Instruct-GGUF 的 Q4_K_M 文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf)，SHA-256 为 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。Python 脚本默认读取 Hugging Face 缓存中对应的 blob，也支持 `--model /path/to/file.gguf`。

## 模型回归

```bash
python3 tools/check_model.py
```

脚本先校验文件哈希，在临时目录中用 llama.cpp 将同一份 GGUF 展开成 FP32，退出时清理约 2.5 GiB 的临时文件。参考端使用 llama.cpp CPU、FP32 KV 和普通 attention。该版本的 Flash Attention 对 FP32 K/V 有内部 FP16 转换，开启时测得最大绝对误差约 0.06，关闭后可按 FP32 精度比较。同一 GGUF 展开的权重保留了原始量化误差。

固定英文、中文、533 token 长输入、特殊 token 和空字符串。每组最多做 4 次贪心选择，遇到结束标记也记录其 ID。验证分两步进行。

1. 参考端重新运行，核对[固定输入和输出 ID](../tests/qwen_golden.json)。只有显式指定 `--write-golden` 且全部验证通过时才更新该文件。
2. LiteInfer 分别用 `--chunk 1` 和 `--chunk 64` 运行，检查 prompt 和输出 ID 完全一致。逐步比较全部 151936 个 logits，要求最大绝对误差小于 1e-3，平均绝对误差小于 1e-4，余弦相似度大于 0.999999。首个不一致位置之后两边输入可能发生分叉，误差统计截至该位置。

结果写入 `build/correctness.json`，失败返回非零。仓库保留[本机回归报告](../benchmarks/results/qwen_correctness.json)。另可运行 `./build/validate_quantized_matvec "$MODEL"` 对照四种量化投影的单位置和 9 位置结果，覆盖完整的 8 行计算和末尾 1 行。

## 执行方式

对每块 `[start, start + rows)` 的输入，24 个 Transformer 层依次处理整块。投影核以输出通道和最多 8 个输入位置组织线程块。线程解包一个权重后，在寄存器里累加多个位置的点积。每个位置沿用串行求和顺序。尾块按实际行数执行。

K 和 V 投影直接写入对应层的连续缓存。RoPE 以绝对位置旋转 Q 和 K。第 t 行仅可读取位置 0 至 start+t，后续分数在 softmax 前置为负无穷。最后一块的最后一行计算首个输出，decode 从 prompt 长度处接着写缓存。KV 占用为 `2 × 24 × context × 2 × 64 × 4` 字节，即每个位置 24 KiB。分数缓冲区占用 `rows上限 × 14 × context × 4` 字节。

## 同卡性能对照

```bash
cmake -S ../llama.cpp -B build/llama-cuda -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA_ALL_QUANTS=OFF
cmake --build build/llama-cuda --target llama -j4
python3 benchmarks/compare_prefill.py --llama-bin build/llama-cuda/bin
```

对照程序和 CUDA 库使用相同版本的 llama.cpp。脚本只给 llama.cpp 测速进程指定 CUDA 库目录，要求日志确认 25/25 层卸载到 GPU。两端均直接加载原始量化 GGUF，请求 FP32 KV。llama.cpp 使用默认 CUDA 优化，物理批次上限 512，CPU 对返回的 logits 执行 argmax。LiteInfer 在 GPU 上选词。两端各自贪心生成，固定 32 次 decode，测速时忽略 EOS。

输入由 Qwen 聊天模板和重复的 ` x` 组成。脚本逐项核对 prompt ID，按轮次轮换三条路径。每项取 3 个新进程的中位数，列内顺序为 **LiteInfer 逐 token / LiteInfer 分块 / llama.cpp CUDA**。

| 输入 | 容量 | 首 token ms | Prefill ms | Decode token/s | 显存采样增量 MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 256 | 1046 / 950 / 790 | 116 / 23 / 178 | 116.1 / 113.7 / 275.4 | 564 / 564 / 412 |
| 128 | 256 | 1796 / 1064 / 898 | 914 / 140 / 238 | 110.7 / 109.6 / 275.7 | 564 / 568 / 472 |
| 512 | 768 | 5031 / 1699 / 909 | 4143 / 609 / 233 | 87.0 / 84.9 / 266.0 | 576 / 584 / 714 |
| 1024 | 1280 | 11026 / 2612 / 858 | 10067 / 1409 / 239 | 68.0 / 69.0 / 255.1 | 592 / 600 / 726 |
| 2048 | 2304 | 27945 / 3751 / 842 | 27209 / 3044 / 285 | 43.5 / 50.9 / 243.1 | 624 / 636 / 752 |

首 token 延迟包含初始化、加载和 prefill，计时从进程内开始，到选出首 token 为止。Prefill 从模型就绪计到选出首 token，首次执行包括后端延迟初始化，短输入对此很敏感。进程外耗时还包含启动、输出和退出。显存以设备空闲量变化采样，受其他进程和采样时点影响。每轮耗时、输入摘要和显存记录见[原始数据](../benchmarks/results/qwen_prefill_comparison.json)。

## CUDA 分段计时

```bash
./build/liteinfer_generate "$MODEL" "$(python3 -c 'print(" x" * 504)')" 1 768 --chunk 64 --profile
./build/liteinfer_generate "$MODEL" "$(python3 -c 'print(" x" * 2040)')" 1 2304 --chunk 64 --profile
```

本机 Nsight Systems 2024.6.2 采集遇到 `CUPTI_ERROR_INVALID_DEVICE`。下表取独立诊断运行中相邻 CUDA Events 的时间差，占比按已记录区间总和计算，包含提交间隙和插桩成本。模型加载和权重上传发生在计时区间之前。缓存直接写入，最后只需回传一个 token ID。

| 阶段 | 512 token 耗时 (ms) | 占比 | 2048 token 耗时 (ms) | 占比 |
| --- | ---: | ---: | ---: | ---: |
| 层内线性投影 | 473.26 | 83.75% | 1902.66 | 62.94% |
| QK 打分与 V 加权求和 | 66.26 | 11.72% | 1029.39 | 34.05% |
| Softmax | 4.09 | 0.72% | 19.05 | 0.63% |
| RMSNorm | 3.18 | 0.56% | 11.59 | 0.38% |
| RoPE | 2.16 | 0.38% | 8.20 | 0.27% |
| Embedding | 7.02 | 1.24% | 22.83 | 0.76% |
| 偏置、残差与 SiLU | 7.55 | 1.34% | 27.44 | 0.91% |
| 输出归一化、词表投影、argmax 和回传 | 1.59 | 0.28% | 1.60 | 0.05% |

输入长度增至四倍时，投影耗时约增至四倍，attention 的打分与加权求和耗时约增至 15.5 倍。当前实现对每个位置显式计算可见前缀，注意力计算量随序列长度呈平方增长。
