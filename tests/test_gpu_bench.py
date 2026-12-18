"""Tests for scripts/gpu_bench.py without a GPU: request sizing, command
construction, result parsing, and a full sweep against a fake `vllm`."""

from __future__ import annotations

import csv
import json
import os
import stat
import sys

import pytest

from scripts import gpu_bench as B

RAW = {"duration": 40.0, "completed": 64, "failed": 0, "request_throughput": 1.6,
       "output_throughput": 606.4, "total_token_throughput": 1390.4,
       "mean_ttft_ms": 210.5, "p50_ttft_ms": 200.0, "p95_ttft_ms": 480.0, "p99_ttft_ms": 600.0,
       "mean_e2el_ms": 4900.0, "p95_e2el_ms": 6100.0}


def test_request_size_matches_full_run():
    # the journal-revision brief quotes ~490 input / ~380 output tokens
    mean_in, mean_out, n = B.request_size()
    assert n == 900 and mean_in == 491 and mean_out == 379   # 490.50 / 378.76


def test_parse_nvidia_smi():
    text = "0, NVIDIA H200, 570.86.15, 143771, 120344\n1, NVIDIA H200, 570.86.15, 143771, 120101\n"
    gpus = B.parse_nvidia_smi(text)
    assert len(gpus) == 2 and gpus[1]["index"] == 1 and gpus[0]["name"] == "NVIDIA H200"
    assert gpus[0]["driver_version"] == "570.86.15" and gpus[0]["memory_used_mib"] == 120344
    assert B.parse_nvidia_smi("garbage") == []


def test_bench_command_and_prompt_counts(tmp_path):
    cmd = B.bench_command(vllm_bin="vllm", base_url="http://127.0.0.1:8000/v1", model="m",
                          concurrency=16, num_prompts=128, input_len=490, output_len=379,
                          effort="high", result_dir=tmp_path, result_filename="c16.json",
                          tokenizer_mode="deepseek_v41", extra_args=["--seed", "1"])
    assert cmd[:3] == ["vllm", "bench", "serve"]
    arg = lambda flag: cmd[cmd.index(flag) + 1]
    assert arg("--base-url") == "http://127.0.0.1:8000"          # /v1 comes from --endpoint
    assert arg("--endpoint") == "/v1/chat/completions" and arg("--backend") == "openai-chat"
    assert arg("--max-concurrency") == "16" and arg("--num-prompts") == "128"
    assert arg("--random-input-len") == "490" and arg("--random-output-len") == "379"
    assert json.loads(arg("--extra-body")) == {"reasoning_effort": "high"}
    assert "--ignore-eos" in cmd and arg("--tokenizer-mode") == "deepseek_v41" and cmd[-2:] == ["--seed", "1"]
    assert B.prompts_for(1, 8, 32) == 32 and B.prompts_for(64, 8, 32) == 512


def test_row_from_result():
    hw = {"gpu_model": "NVIDIA H200", "gpu_count": 4, "vllm_version_server": "0.31.0"}
    row = B.row_from_result(RAW, date="2026-12-20", concurrency=8, num_prompts=64, input_len=490,
                            output_len=379, hw=hw, model="m")
    assert set(row) == set(B.CSV_COLUMNS)
    assert row["requests_per_hour"] == pytest.approx(5760) and row["p95_ttft_ms"] == 480.0
    assert row["output_tokens_per_s"] == 606.4 and row["gpu_count"] == 4 and row["vllm_version"] == "0.31.0"


def test_dry_run_runs_nothing(tmp_path, capsys):
    code = B.main(["--dry-run", "--model", "m", "--vllm-bin", "/no/such/vllm", "--results-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "nothing was sent" in out and out.count("bench serve") == 7
    assert "491 input / 379 output" in out and not list(tmp_path.iterdir())


def test_full_sweep_with_fake_vllm(tmp_path, monkeypatch, capsys):
    # a stand-in `vllm` that writes the result file the real one would
    fake = tmp_path / "vllm"
    fake.write_text(f"""#!{sys.executable}
import json, sys, pathlib
a = sys.argv[1:]
if a == ["--version"]:
    print("0.31.0"); sys.exit(0)
get = lambda f: a[a.index(f) + 1]
c = int(get("--max-concurrency"))
if c == 4:
    sys.exit(3)                      # one level fails; the sweep must carry on
raw = {json.dumps(RAW)}
raw["request_throughput"] = 0.2 * c
d = pathlib.Path(get("--result-dir")); d.mkdir(parents=True, exist_ok=True)
(d / get("--result-filename")).write_text(json.dumps(raw))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(B, "hardware", lambda *a: {"gpu_model": "NVIDIA H200", "gpu_count": 4,
                                                   "driver_version": "570", "vllm_version_server": None,
                                                   "vllm_version_cli": "0.31.0",
                                                   "memory_used_mib_total_after_load": 480000.0})
    code = B.main(["--model", "m", "--vllm-bin", str(fake), "--results-dir", str(tmp_path),
                   "--concurrency", "1,4,8", "--date", "2026-12-20"])
    assert code == 1                                         # a level failed
    rows = list(csv.DictReader(open(tmp_path / "gpu_bench_2026-12-20.csv")))
    assert [r["concurrency"] for r in rows] == ["1", "8"]
    assert float(rows[1]["requests_per_hour"]) == pytest.approx(0.2 * 8 * 3600)
    assert rows[0]["vllm_version"] == "0.31.0" and rows[0]["gpu_model"] == "NVIDIA H200"
    meta = json.loads((tmp_path / "gpu_bench_2026-12-20.json").read_text())
    assert meta["failed_levels"] == [4] and set(meta["vllm_bench_results"]) == {"1", "8"}
    assert meta["hardware"]["gpu_count"] == 4 and "bench serve" in meta["commands"]["8"]
