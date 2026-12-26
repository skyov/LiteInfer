# 终端交互推理示范

在 WSL 的 LiteInfer 项目目录执行 `./liteinfer_chat`，程序会留在当前终端等待输入。
输入问题并按回车，等待回答；输入 `/exit` 退出。不需要 Windows 启动器或图形窗口。

运行前先按[模型推理说明](model_inference.md)构建 `build/liteinfer_generate`，并确保
当前 WSL 用户的 Hugging Face 缓存中存在 Qwen2.5-0.5B-Instruct Q4_K_M GGUF。
示范程序会自动寻找该文件：

```bash
cd /path/to/LiteInfer
./liteinfer_chat
```

也可以手动指定模型路径和生成长度：

```bash
./liteinfer_chat --model /path/to/model.gguf --max-new-tokens 64 --context 512
```

这是单请求交互示范。每次提问都会重新加载模型并独立生成，不保留聊天历史；
当前采用固定的单用户 Qwen 聊天格式和贪心解码。较长的问题可能超过所设的上下文容量。
