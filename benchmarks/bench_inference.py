"""Repeat a fixed greedy prompt and save LiteInfer's local baseline."""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


METRICS_LINE = re.compile(r"^LITEINFER_METRICS (\{.*\})$", re.MULTILINE)
MEASURES = (
    "tokenizer_ms",
    "model_load_ms",
    "prefill_ms",
    "prefill_tokens_per_s",
    "ttft_ms",
    "decode_ms",
    "decode_steps_per_s",
    "sampled_gpu_peak_mib",
    "end_to_end_ms",
)


def default_model() -> Path | None:
    root = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots"
    return next((p for p in sorted(root.glob("*/qwen2.5-0.5b-instruct-q4_k_m.gguf")) if p.is_file()), None)


def gpu_info() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        return result.stdout.strip() or None
    except OSError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="LiteInfer end-to-end inference baseline")
    parser.add_argument("--model", type=Path, default=default_model())
    parser.add_argument("--prompt", default="Explain CUDA memory coalescing in detail.")
    parser.add_argument("--prompt-repeat", type=int, default=1,
                        help="Repeat the fixed prompt to stress prefill")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fp32", action="store_true", help="Use the decoded FP32 control path")
    parser.add_argument("--chunk", type=int, help="Prefill chunk size, 1..128")
    parser.add_argument("--output", type=Path, help="Save all runs and median results as JSON")
    args = parser.parse_args()
    if args.chunk is not None and not 1 <= args.chunk <= 128:
        parser.error("--chunk must be in 1..128")
    if args.model is None or not args.model.is_file():
        parser.error("GGUF model not found; pass --model")
    if args.repeat < 1 or args.prompt_repeat < 1 or args.max_new_tokens < 2 or args.context < 16:
        parser.error("repeat and prompt-repeat >= 1, max-new-tokens >= 2, context >= 16 are required")
    args.prompt = " ".join([args.prompt] * args.prompt_repeat)

    executable = Path(__file__).resolve().parents[1] / "build/liteinfer_generate"
    if not executable.is_file():
        parser.error("build/liteinfer_generate not found; build the GGUF target first")

    runs = []
    for index in range(args.repeat):
        started = time.perf_counter()
        result = subprocess.run(
            [str(executable), str(args.model), args.prompt,
             str(args.max_new_tokens), str(args.context), "--metrics"] +
            (["--fp32"] if args.fp32 else []) +
            (["--chunk", str(args.chunk)] if args.chunk else []),
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        if result.returncode:
            print("\n".join(result.stderr.splitlines()[-10:]), file=sys.stderr)
            return result.returncode
        match = METRICS_LINE.search(result.stderr)
        if match is None:
            print("No LITEINFER_METRICS line in generator output", file=sys.stderr)
            return 1
        metrics = json.loads(match.group(1))
        metrics["end_to_end_ms"] = round(wall_ms, 3)
        metrics["generated_text"] = result.stdout.strip()
        runs.append(metrics)
        print(f"run {index + 1}/{args.repeat}: TTFT={metrics['ttft_ms']:.1f} ms, "
              f"decode={metrics['decode_steps_per_s']:.1f} steps/s, "
              f"GPU delta={metrics['sampled_gpu_peak_mib']:.1f} MiB", flush=True)

    if len({run["generated_text"] for run in runs}) != 1:
        print("Warning: greedy outputs differed across runs", file=sys.stderr)
    medians = {key: round(statistics.median(run[key] for run in runs), 3) for key in MEASURES}
    report = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model.name,
        "weight_mode": "fp32" if args.fp32 else "quantized",
        "chunk": runs[0]["chunk"],
        "model_bytes": args.model.stat().st_size,
        "gpu": gpu_info(),
        "prompt": args.prompt,
        "prompt_repeat": args.prompt_repeat,
        "max_new_tokens": args.max_new_tokens,
        "context": args.context,
        "repeat": args.repeat,
        "median": medians,
        "runs": runs,
    }
    print("median: " + ", ".join(f"{key}={value}" for key, value in medians.items()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
