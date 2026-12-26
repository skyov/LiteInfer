"""Interactive terminal demo for the single-request LiteInfer generator."""

import argparse
import subprocess
import sys
from pathlib import Path


def default_model() -> Path | None:
    root = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots"
    )
    return next(
        (path for path in sorted(root.glob("*/qwen2.5-0.5b-instruct-q4_k_m.gguf")) if path.is_file()),
        None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="LiteInfer 命令行问答示范")
    parser.add_argument("--model", type=Path, default=default_model(), help="GGUF 模型路径")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--context", type=int, default=512)
    args = parser.parse_args()

    generator = Path(__file__).resolve().parents[1] / "build/liteinfer_generate"
    if not generator.is_file():
        print("找不到 build/liteinfer_generate，请先构建推理程序。", file=sys.stderr)
        return 1
    if args.model is None or not args.model.is_file():
        print("找不到 GGUF 模型。可通过 --model 指定文件路径。", file=sys.stderr)
        return 1
    if not 1 <= args.max_new_tokens <= 256 or not 16 <= args.context <= 32768:
        print("生成长度需为 1–256，上下文容量需为 16–32768。", file=sys.stderr)
        return 2

    print("LiteInfer 命令行问答。输入 /exit 退出；每个问题独立推理，不保留对话历史。")
    while True:
        try:
            question = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"/exit", "exit", "quit"}:
            return 0
        if not question:
            continue

        print("正在生成...", flush=True)
        try:
            result = subprocess.run(
                [
                    str(generator), str(args.model), question,
                    str(args.max_new_tokens), str(args.context),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError as error:
            print(f"启动失败：{error}", file=sys.stderr)
            continue

        if result.returncode:
            details = "\n".join(result.stderr.strip().splitlines()[-8:])
            print(f"推理失败：{details or result.returncode}", file=sys.stderr)
        else:
            print("LiteInfer> " + (result.stdout.strip() or "（模型未输出文本）"))


if __name__ == "__main__":
    raise SystemExit(main())
