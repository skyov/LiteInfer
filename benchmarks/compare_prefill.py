"""Same-model, fresh-process benchmark. Run from the LiteInfer checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_model import BUILD, SHA256, checked_model, run

LENGTHS = (16, 128, 512, 1024, 2048)
STEPS = 32
ENGINES = ("serial", "chunk64", "llama")
FIELDS = ("setup_ms", "ttft_ms", "prefill_ms", "prefill_tps", "decode_tps",
          "sampled_gpu_peak_mib", "wall_ms")


def measure(engine, length, args):
    # Qwen chat wrapper contributes 8 tokens. Check IDs, not just lengths.
    common = [args.model, " x" * (length - 8), str(STEPS + 1), str(args.context)]
    env = os.environ.copy()
    if engine == "llama":
        if args.llama_bin:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(args.llama_bin.resolve())] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        cmd = [BUILD / "llama_reference", *common, "cuda", "-"]
    else:
        chunk = "1" if engine == "serial" else "64"
        cmd = [BUILD / "liteinfer_generate", *common, "--metrics", "--ignore-eos", "--chunk", chunk]
    start = time.perf_counter()
    proc = run(cmd, env=env)
    wall = (time.perf_counter() - start) * 1000
    if engine == "llama" and not re.search(rb"offloaded 25/25 layers to GPU", proc.stderr):
        raise ValueError("Cannot verify full Qwen layer offload in llama.cpp log")
    line = next(line for line in proc.stderr.splitlines() if line.startswith(b"PROMPT_IDS "))
    ids = list(map(int, line.split()[1:]))
    metrics = proc.stdout if engine == "llama" else proc.stderr
    row = json.loads(next(line.split(b" ", 1)[1] for line in metrics.splitlines()
                          if line.startswith(b"LITEINFER_METRICS ")))
    if row["prompt_tokens"] != length or len(ids) != length or row["decode_steps"] != STEPS:
        raise ValueError(f"Wrong workload: {row}")
    row.update(wall_ms=round(wall, 3), prefill_tps=round(1000 * length / row["prefill_ms"], 3),
               decode_tps=round(1000 * STEPS / row["decode_ms"], 3))
    row.setdefault("setup_ms", round(row["ttft_ms"] - row["prefill_ms"], 3))
    return row, ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--llama-bin", type=Path, help="CUDA build/bin of the same llama.cpp revision")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--output", type=Path, default=BUILD / "prefill.json")
    args = p.parse_args()
    if args.repeat < 1:
        p.error("repeat must be positive")
    args.model = checked_model(args.model)
    cache = (BUILD / "CMakeCache.txt").read_text()
    src = re.search(r"^LITEINFER_GGML_ROOT:[^=]+=(.+)$", cache, re.M)[1]
    report = dict(model_sha256=SHA256, repeat=args.repeat, decode_steps=STEPS,
                  prompt="' x' repeated length-8 times, Qwen chat",
                  llama_commit=subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip(),
                  gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                               "--format=csv,noheader"], text=True).strip(), results={})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for length in LENGTHS:
        args.context = ((length + STEPS + 256) // 256) * 256
        runs = {engine: [] for engine in ENGINES}
        expected = None
        for index in range(args.repeat):
            order = ENGINES[index % 3:] + ENGINES[:index % 3]
            for engine in order:
                row, ids = measure(engine, length, args)
                if expected is None:
                    expected = ids
                if ids != expected:
                    raise ValueError(f"{length} {engine}: prompt IDs differ")
                runs[engine].append(row)
                print(length, engine, index + 1, row["prefill_tps"], row["decode_tps"], flush=True)
        medians = {engine: {key: round(statistics.median(r[key] for r in data), 3)
                            for key in FIELDS} for engine, data in runs.items()}
        report["results"][length] = dict(context=args.context, runs=runs, median=medians,
                                         prompt_sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest())
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{length}: {medians['chunk64']['prefill_tps']/medians['serial']['prefill_tps']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
