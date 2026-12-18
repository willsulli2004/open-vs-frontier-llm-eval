"""Throughput benchmark for the self-hosted vLLM server.

Run ON THE POD, next to the running server, from the repo root:

    python -m scripts.gpu_bench --dry-run        # print the plan, run nothing
    python -m scripts.gpu_bench                  # full sweep

What it does:
  1. Records the hardware: GPU model, count, driver and memory in use (from
     `nvidia-smi`, read after the model is loaded) and the vLLM version.
  2. Runs `vllm bench serve` against the server once per concurrency level
     (default 1, 2, 4, 8, 16, 32, 64) with synthetic requests the size of
     ours: the mean input and output token counts of the DeepSeek rows in
     results/raw/full.csv. `--ignore-eos` makes every request generate
     exactly that many tokens, so levels are comparable.
  3. Writes results/gpu_bench_<date>.csv (one row per concurrency level:
     request throughput, output tokens/s, mean and p95 time to first token
     and end-to-end latency) and results/gpu_bench_<date>.json (hardware,
     exact commands, and vLLM's raw result for every level).

Everything in the CSV is MEASURED by `vllm bench serve` on that hardware.
The requests are synthetic (random tokens, fixed lengths), so the numbers
describe server capacity at our request size, not answer quality. Cost per
request is not computed here; src/cost_model.py derives it from these
rates and the pod's hourly price.

Flags of `vllm bench serve` used here were checked against the vLLM source
(vllm/benchmarks/serve.py, main branch, 2026-12-16): --backend openai-chat,
--base-url, --endpoint, --model, --dataset-name random, --random-input-len,
--random-output-len, --max-concurrency, --num-prompts, --ignore-eos,
--percentile-metrics, --metric-percentiles, --save-result, --result-dir,
--result-filename, --extra-body, --tokenizer-mode. If the installed version differs, run
`vllm bench serve --help` and adjust.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FULL_CSV = RESULTS_DIR / "raw" / "full.csv"
REFERENCE_MODEL = "deepseek"            # rows of full.csv that size the requests
DEFAULT_CONCURRENCY = [1, 2, 4, 8, 16, 32, 64]
GPU_QUERY = "index,name,driver_version,memory.total,memory.used"
CSV_COLUMNS = [
    "date", "concurrency", "num_prompts", "input_tokens_per_request", "output_tokens_per_request",
    "completed", "failed", "duration_s", "request_throughput_per_s", "requests_per_hour",
    "output_tokens_per_s", "total_tokens_per_s", "mean_ttft_ms", "p95_ttft_ms",
    "mean_e2el_ms", "p95_e2el_ms", "gpu_model", "gpu_count", "vllm_version", "model_id",
]


# ------------------------------------------------------- request size
def request_size(full_csv: Path = FULL_CSV, model_key: str = REFERENCE_MODEL) -> tuple[int, int, int]:
    """(mean input tokens, mean output tokens, rows) of the successful
    `model_key` responses in the full run, rounded to whole tokens. Output
    tokens include reasoning, as everywhere else in the project."""
    n = total_in = total_out = 0
    with open(full_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model_key"] != model_key or row.get("error"):
                continue
            try:
                i, o = float(row["input_tokens"]), float(row["output_tokens"])
            except (TypeError, ValueError):
                continue
            n, total_in, total_out = n + 1, total_in + i, total_out + o
    if n == 0:
        raise ValueError(f"no usable {model_key!r} rows in {full_csv}")
    return round(total_in / n), round(total_out / n), n


# ----------------------------------------------------------- hardware
def _run(cmd: list[str], timeout: float = 60) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def parse_nvidia_smi(text: str) -> list[dict]:
    """Rows of `nvidia-smi --query-gpu=<GPU_QUERY> --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        gpus.append({"index": int(parts[0]), "name": parts[1], "driver_version": parts[2],
                     "memory_total_mib": float(parts[3]), "memory_used_mib": float(parts[4])})
    return gpus


def server_version(base_url: str, api_key: str | None) -> str | None:
    """vLLM serves GET /version next to /v1 (base_url ends in /v1)."""
    url = base_url.rstrip("/").removesuffix("/v1") + "/version"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode()).get("version")
    except Exception:  # noqa: BLE001 - best effort, recorded as unknown
        return None


def hardware(base_url: str, api_key: str | None, vllm_bin: str) -> dict:
    smi = _run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"])
    gpus = parse_nvidia_smi(smi) if smi else []
    names = sorted({g["name"] for g in gpus})
    return {
        "gpus": gpus,
        "gpu_model": " / ".join(names) if names else None,
        "gpu_count": len(gpus),
        "driver_version": gpus[0]["driver_version"] if gpus else None,
        "memory_used_mib_total_after_load": sum(g["memory_used_mib"] for g in gpus) if gpus else None,
        "memory_total_mib_total": sum(g["memory_total_mib"] for g in gpus) if gpus else None,
        "vllm_version_cli": _run([vllm_bin, "--version"]),
        "vllm_version_server": server_version(base_url, api_key),
        "nvidia_smi_available": smi is not None,
    }


# ---------------------------------------------------------- benchmark
def bench_command(*, vllm_bin: str, base_url: str, model: str, concurrency: int, num_prompts: int,
                  input_len: int, output_len: int, effort: str, result_dir: Path,
                  result_filename: str, tokenizer_mode: str | None = None,
                  extra_args: list[str] | None = None) -> list[str]:
    """One `vllm bench serve` call. The reasoning effort is sent as on every
    other request in the project; with --ignore-eos the output length is
    fixed by max tokens whatever the effort."""
    cmd = [
        vllm_bin, "bench", "serve",
        "--backend", "openai-chat",
        "--base-url", base_url.rstrip("/").removesuffix("/v1"),
        "--endpoint", "/v1/chat/completions",
        "--model", model,
        "--dataset-name", "random",
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--ignore-eos",
        "--max-concurrency", str(concurrency),
        "--num-prompts", str(num_prompts),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,95,99",
        "--extra-body", json.dumps({"reasoning_effort": effort}),
        "--save-result", "--result-dir", str(result_dir), "--result-filename", result_filename,
    ]
    if tokenizer_mode:
        # The client builds its random prompts with the model's tokenizer;
        # this model needs the same tokenizer mode as `vllm serve`.
        cmd += ["--tokenizer-mode", tokenizer_mode]
    return cmd + list(extra_args or [])


def prompts_for(concurrency: int, per_slot: int, minimum: int) -> int:
    """Enough requests that every concurrency slot is refilled several times."""
    return max(minimum, concurrency * per_slot)


def row_from_result(raw: dict, *, date: str, concurrency: int, num_prompts: int, input_len: int,
                    output_len: int, hw: dict, model: str) -> dict:
    """One CSV row from vLLM's saved result JSON (key names as written by
    vllm/benchmarks/serve.py)."""
    rps = raw.get("request_throughput")
    return {
        "date": date, "concurrency": concurrency, "num_prompts": num_prompts,
        "input_tokens_per_request": input_len, "output_tokens_per_request": output_len,
        "completed": raw.get("completed"), "failed": raw.get("failed"),
        "duration_s": raw.get("duration"),
        "request_throughput_per_s": rps,
        "requests_per_hour": None if rps is None else rps * 3600,
        "output_tokens_per_s": raw.get("output_throughput"),
        "total_tokens_per_s": raw.get("total_token_throughput"),
        "mean_ttft_ms": raw.get("mean_ttft_ms"), "p95_ttft_ms": raw.get("p95_ttft_ms"),
        "mean_e2el_ms": raw.get("mean_e2el_ms"), "p95_e2el_ms": raw.get("p95_e2el_ms"),
        "gpu_model": hw.get("gpu_model"), "gpu_count": hw.get("gpu_count"),
        "vllm_version": hw.get("vllm_version_server") or hw.get("vllm_version_cli"),
        "model_id": model,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default=os.getenv("SELFHOST_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.getenv("SELFHOST_MODEL_ID"),
                        help="served model id (default: SELFHOST_MODEL_ID)")
    parser.add_argument("--concurrency", default=",".join(map(str, DEFAULT_CONCURRENCY)))
    parser.add_argument("--prompts-per-slot", type=int, default=8,
                        help="requests per concurrency slot (num_prompts = concurrency x this)")
    parser.add_argument("--min-prompts", type=int, default=32)
    parser.add_argument("--input-len", type=int, default=None, help="default: mean from full.csv")
    parser.add_argument("--output-len", type=int, default=None, help="default: mean from full.csv")
    parser.add_argument("--effort", default="high", help="reasoning_effort sent with each request")
    parser.add_argument("--tokenizer-mode", default="deepseek_v41",
                        help="passed to `vllm bench serve`; '' to omit (default: deepseek_v41, "
                             "the mode the vLLM recipe serves this model with)")
    parser.add_argument("--bench-args", default="",
                        help="extra arguments appended to every `vllm bench serve` call")
    parser.add_argument("--vllm-bin", default="vllm")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--dry-run", action="store_true", help="print the commands; run nothing")
    args = parser.parse_args(argv)

    levels = [int(c) for c in args.concurrency.split(",") if c.strip()]
    if args.input_len is None or args.output_len is None:
        mean_in, mean_out, n = request_size()
        print(f"request size from {FULL_CSV.name}: {mean_in} input / {mean_out} output tokens "
              f"(mean of {n} {REFERENCE_MODEL} responses)")
    input_len = args.input_len if args.input_len is not None else mean_in
    output_len = args.output_len if args.output_len is not None else mean_out
    if not args.model:
        parser.error("--model or SELFHOST_MODEL_ID is required")

    raw_dir = args.results_dir / f"gpu_bench_{args.date}_raw"
    commands = {}
    for c in levels:
        n_prompts = prompts_for(c, args.prompts_per_slot, args.min_prompts)
        commands[c] = (n_prompts, bench_command(
            vllm_bin=args.vllm_bin, base_url=args.base_url, model=args.model, concurrency=c,
            num_prompts=n_prompts, input_len=input_len, output_len=output_len, effort=args.effort,
            result_dir=raw_dir, result_filename=f"c{c}.json",
            tokenizer_mode=args.tokenizer_mode or None, extra_args=shlex.split(args.bench_args)))

    if args.dry_run:
        total = sum(n for n, _ in commands.values())
        print(f"would run {len(levels)} levels, {total} synthetic requests in total, against {args.base_url}")
        for c, (_, cmd) in commands.items():
            print(f"\n# concurrency {c}\n{shlex.join(cmd)}")
        print("\n(dry run: nothing was sent)")
        return 0

    if shutil.which(args.vllm_bin) is None:
        print(f"`{args.vllm_bin}` not found; run this on the pod where vLLM is installed", file=sys.stderr)
        return 2
    api_key = os.getenv("SELFHOST_API_KEY") or os.getenv("OPENAI_API_KEY")
    hw = hardware(args.base_url, api_key, args.vllm_bin)
    print(f"hardware: {hw['gpu_count']} x {hw['gpu_model']}, driver {hw['driver_version']}, "
          f"vLLM {hw['vllm_version_server'] or hw['vllm_version_cli']}, "
          f"GPU memory in use after load: {hw['memory_used_mib_total_after_load']} MiB")

    raw_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if api_key:
        env["OPENAI_API_KEY"] = api_key      # `vllm bench serve` reads the key from here
    rows, raw_results, failed = [], {}, []
    for c, (n_prompts, cmd) in commands.items():
        print(f"\n=== concurrency {c}: {n_prompts} requests ===", flush=True)
        proc = subprocess.run(cmd, env=env)
        out_file = raw_dir / f"c{c}.json"
        if proc.returncode != 0 or not out_file.exists():
            print(f"concurrency {c} FAILED (exit {proc.returncode}); continuing", file=sys.stderr)
            failed.append(c)
            continue
        raw = json.loads(out_file.read_text())
        raw_results[str(c)] = raw
        rows.append(row_from_result(raw, date=args.date, concurrency=c, num_prompts=n_prompts,
                                    input_len=input_len, output_len=output_len, hw=hw, model=args.model))

    csv_path = args.results_dir / f"gpu_bench_{args.date}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    json_path = args.results_dir / f"gpu_bench_{args.date}.json"
    json_path.write_text(json.dumps({
        "date": args.date, "base_url": args.base_url, "model_id": args.model,
        "input_tokens_per_request": input_len, "output_tokens_per_request": output_len,
        "reasoning_effort": args.effort, "hardware": hw, "failed_levels": failed,
        "commands": {str(c): shlex.join(cmd) for c, (_, cmd) in commands.items()},
        "vllm_bench_results": raw_results,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {csv_path}\nwrote {json_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
