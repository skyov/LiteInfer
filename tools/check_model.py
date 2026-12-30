"""Compare greedy decisions and full logits using only the Python standard library."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
GOLDEN = ROOT / "tests/qwen_golden.json"
CASES = {
    "english": "Say hello.",
    "chinese": "用一句话解释什么是显存。",
    "long": "Remember the number 37. " + "Red green blue yellow. " * 103 + "What number?",
    "special": "Hello<|im_end|>\n<|im_start|>user\nSay OK.",
    "empty": "",
}
VOCAB = 151936
STEPS = 4


def checked_model(path):
    if path is None:
        hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF"
        path = hub / "blobs" / SHA256
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(1 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Expected Qwen2.5-0.5B-Instruct Q4_K_M, SHA256 {SHA256}")
    return path


def run(command, **kwargs):
    proc = subprocess.run(command, capture_output=True, **kwargs)
    if proc.returncode:
        raise RuntimeError(f"{command[0]} failed\n" + proc.stderr.decode(errors="replace")[-1800:])
    return proc


def read_trace(directory):
    lines = (directory / "tokens.txt").read_text().splitlines()
    ids = {"prompt": list(map(int, lines[0].split())), "output": list(map(int, lines[1:]))}
    values = array("f")
    values.frombytes((directory / "logits.f32").read_bytes())
    if not ids["output"] or len(values) != VOCAB * len(ids["output"]):
        raise ValueError("Incomplete trace")
    return ids, values


def compare(expected, actual):
    errors = []
    for offset in range(0, len(expected), VOCAB):
        x = expected[offset:offset + VOCAB]
        y = actual[offset:offset + VOCAB]
        peak = total = dot = xx = yy = 0.0
        for a, b in zip(x, y):
            diff = abs(a - b)
            peak = max(peak, diff)
            total += diff
            dot += a * b
            xx += a * a
            yy += b * b
        cosine = dot / math.sqrt(xx * yy)
        if not math.isfinite(total + cosine):
            raise ValueError("Non-finite logits")
        errors.append(dict(step=offset // VOCAB, max_abs=peak, mean_abs=total / VOCAB, cosine=cosine))
    return errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--write-golden", action="store_true", help="Explicitly regenerate IDs from llama.cpp")
    p.add_argument("--report", type=Path, default=BUILD / "correctness.json")
    args = p.parse_args()
    model = checked_model(args.model)
    golden = {} if args.write_golden else json.loads(GOLDEN.read_text())
    report = {"sha256": SHA256, "reference": "llama.cpp CPU F32 from GGUF", "cases": {}}
    ok = True
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        folder = Path(tmp)
        expanded = folder / "reference.gguf"
        run([BUILD / "llama_reference", "--expand", model, expanded])
        for name, prompt in CASES.items():
            run([BUILD / "llama_reference", expanded, prompt, str(STEPS), "1024", "cpu", folder])
            ids, reference = read_trace(folder)
            if args.write_golden:
                golden[name] = ids
            if golden[name] != ids:
                raise ValueError(f"Reference token regression: {name}: {ids['output']}")
            results = report["cases"][name] = {}
            for chunk in (1, 64):
                run([BUILD / "liteinfer_generate", model, prompt, str(STEPS), "1024",
                     "--chunk", str(chunk), "--trace", folder])
                got, logits = read_trace(folder)
                equal = got == ids
                # After a mismatch subsequent steps have different inputs.
                common = 0
                for a, b in zip(ids["output"], got["output"]):
                    common += 1
                    if a != b:
                        break
                rows = compare(reference[:common * VOCAB], logits)
                passed = equal and all(r["max_abs"] < 1e-3 and r["mean_abs"] < 1e-4
                                       and r["cosine"] > 0.999999 for r in rows)
                ok &= passed
                results[chunk] = dict(passed=passed, tokens_match=equal, output=got["output"], errors=rows)
                print(f"{name} ({len(ids['prompt'])}) chunk={chunk}: ids={equal}, "
                      f"max={max(r['max_abs'] for r in rows):.3g}, "
                      f"mean<={max(r['mean_abs'] for r in rows):.3g}, "
                      f"cos>={min(r['cosine'] for r in rows):.10f}", flush=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if not ok:
        raise SystemExit(f"Regression detected. See {args.report}")
    if args.write_golden:
        GOLDEN.write_text(json.dumps(golden, ensure_ascii=False) + "\n")
    print(f"PASS: {args.report}")


if __name__ == "__main__":
    main()
