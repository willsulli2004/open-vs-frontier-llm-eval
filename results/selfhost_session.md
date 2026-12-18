# Self-hosted DeepSeek V4.1 Flash: GPU session, 2026-12-17

Measured values from the rented pod used for the self-hosting experiment
(Section 6.3 of the paper). Throughput figures are in
`gpu_bench_2026-12-17.csv` / `.json`; the quality run is `raw/selfhost.csv`.

| Item | Value | Source |
| --- | --- | --- |
| Provider / pod | RunPod, on-demand, 4 GPUs | RunPod deploy page |
| Hourly rate | 21.16 USD/hour (5.29 USD per GPU-hour), read 2026-12-16 | RunPod deploy page |
| GPUs | 4 x NVIDIA H200, 143,771 MiB each | `nvidia-smi` |
| Driver | 595.112.07 | `nvidia-smi` |
| CPU cores / Python | 96 / 3.12.3 | `nproc`, `python3 --version` |
| Pod memory limit | about 1,006 GB | `/sys/fs/cgroup/memory.max` |
| Disk | 650 GB container disk | `df -h` |
| Weights | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `08c8657f02291e11b6f6b63e0e16014f8e748518`, 476 GiB on disk | `du -sh` |
| vLLM | 0.35.0 (torch 2.14.0, transformers 5.25.1) | `pip install` output |
| Launch flags | `--tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tensor-parallel-size 4 --engram-config '{"cpu_offload":true}'`, `VLLM_ENGINE_READY_TIMEOUT_S=3600` | launch command |
| Engine init time | 293.62 s | vLLM log |
| GPU memory after load | 133,105 MiB used of 143,771 MiB on each GPU | `nvidia-smi` |
| Per-GPU breakdown | 88.46 GiB weights + non-torch, 5.61 GiB peak activation, 4.24 GiB CUDA graphs, 32.11 GiB KV cache | vLLM log |
| KV cache capacity | 15,455,016 tokens | vLLM log |
| Reasoning effort for `"high"` | 75 on vLLM's 1-100 scale | `/tokenize` on the running server |
| Total charged | 106.48 USD (about 5.0 hours at 21.16 USD/hour, including download, load and idle time) | RunPod billing |

Notes:
- vLLM 0.35.0 maps `"high"` to 75, the same as DeepSeek's reference encoder
  in the model repository.
- Throughput sweep: the seven `vllm bench serve` levels in
  `scripts/gpu_bench.py` were run on the pod and their summary values
  recorded in `gpu_bench_2026-12-17.csv` / `.json`. Throughput was still
  rising at 64 concurrent requests (33,616 requests/hour), so the saturation
  point was not measured and the 64-level figure is a lower bound.
- The server was reached through a Cloudflare quick tunnel protected by the
  vLLM API key, so latencies in `raw/selfhost.csv` include that hop.
- Quality run `selfhost`: 900 requests, no request errors; the grader labeled
  850 correct, 37 incorrect and 13 for review (resolved in
  `items/hand_labels_selfhost.csv`).
- Timing: first request 03:54:03 UTC, last 04:40:59 UTC. The 900 measured
  latencies sum to 2,178.5 s (mean 2.42 s, median 2.12 s), which at
  21.16 USD/hour gives a serving cost of 12.81 USD, 0.0142 USD per request
  at concurrency 1 (computed from latency, not billed separately).
- Input token counts match the Fireworks DeepSeek rows in `full` on all 900
  (item, sample) pairs, with the same system-prompt and dataset hashes.
- Self-hosted and Fireworks DeepSeek are statistically indistinguishable on
  the same 300 items; see `table_selfhost_vs_fireworks_full_vs_selfhost.csv`.
