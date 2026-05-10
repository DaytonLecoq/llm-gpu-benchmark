# vLLM Inference Benchmarking on RTX 5090

End-to-end benchmarking harness for LLM inference on NVIDIA RTX 5090 (Blackwell, SM120) via vLLM. Measures throughput, latency (P50/P95/P99), GPU utilization, VRAM, thermals, and system resource usage across a concurrency sweep.

> **Status:** Work in progress. FP16 smoke test on Llama 3.1 8B is complete with real numbers below. The full FP16 concurrency sweep (N=200) is next, followed by FP8 and NVFP4 comparisons to cover Blackwell's full precision spectrum.

## Why this exists

Production LLM serving is a tradeoff problem — throughput vs. latency, quality vs. memory, concurrency vs. tail latency, context length vs. model size (both compete for the same VRAM budget). This repo is where I measure those tradeoffs directly on my own hardware instead of taking published numbers at face value.

The RTX 5090 is a Blackwell GPU with SM120 compute capability, which means it can also exercise NVFP4 — NVIDIA's 4-bit floating-point format introduced for Blackwell. The plan is to benchmark the full precision spectrum on a single GPU: FP16 baseline → FP8 (ModelOpt) → NVFP4. FP16 is measured below; FP8 and NVFP4 are next.

## Current results (FP16 smoke test)

Llama 3.1 8B Instruct, short workload (~50 token prompt, 256 max output tokens), greedy sampling, **N=20 requests per level** (smoke test only — full N=200 sweeps coming).

| Concurrency | Aggregate throughput | Mean latency | P95 latency | GPU util | VRAM | Max temp |
|---|---|---|---|---|---|---|
| 1 | 82 tok/s | 3.11 s | 3.29 s | 98.7% | 29.8 GB | 71 °C |
| 4 | 304 tok/s | 3.36 s | 3.46 s | 99.0% | 29.8 GB | 70 °C |

**Scaling:** 3.7× throughput going from concurrency 1 → 4, with essentially no latency penalty (+8% mean) and the GPU already pinned at ~99%. VRAM footprint is stable because vLLM pre-allocates KV cache up to `gpu-memory-utilization` regardless of concurrency.

The full sweep (1 / 2 / 4 / 8 / 16 at N=200) will show where that scaling actually breaks down and where P95/P99 start to degrade.

## Hardware & software

- **GPU:** NVIDIA GeForce RTX 5090 (32 GB, Blackwell, SM120)
- **OS:** WSL2 (Ubuntu) on Windows, kernel 6.6.75.1-microsoft-standard-WSL2
- **NVIDIA driver:** 591.74
- **CUDA toolkit:** 13.1 (required for SM120 kernel compilation — see `TROUBLESHOOTING.md`)
- **vLLM:** 0.16.1rc1.dev109 (nightly; needed for SM120 + ModelOpt FP4 support)
- **Python:** 3.12.3

## Methodology

- **Prompts are fixed per workload.** Same prompt sent for every request so results are reproducible and prompt-length variance is removed. Three workloads available: `short` (~50 tokens), `medium` (~90 tokens), `long` (~210 tokens).
- **Temperature = 0, top-p = 1.** Greedy sampling. Deterministic output for a given input.
- **Warmup.** Each run validates the server is responsive before timing anything.
- **Monitoring.** GPU util / VRAM / temperature / CPU / RAM / disk I/O sampled every 0.5 s in a background thread during the run.
- **Percentiles.** P50 and P95 are the primary tail metrics. P99 is reported but is noisy until N ≥ 500, so I don't lean on it for the N=20 smoke test or the planned N=200 sweeps.
- **Per-run JSON** captures every metric plus the full system metadata (driver, vLLM version, GPU name, kernel) so results are self-describing.
- **Interactive dashboard** (`view_results.html`) — drag in your JSONs and compare runs side-by-side in the browser, no server needed. Designed to handle multiple precisions at once once FP8 / NVFP4 sweeps land.

## Running it yourself

### Setup (one time)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# vLLM nightly — RTX 5090 / Blackwell needs SM120 support
pip install uv
uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly

huggingface-cli login
```

Run the pre-flight checks in `QUICK-START.md` before the first run to confirm your driver / CUDA / vLLM / PyTorch versions can all see SM120.

### Benchmark

Terminal 1 — start the server:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32
```

Terminal 2 — sweep concurrency:

```bash
python benchmark_vllm.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --concurrency-sweep \
  --num-requests 200 \
  --workload short

python analyze_results.py \
  --results-dir results/meta-llama-Llama-3.1-8B-Instruct/short
```

Results auto-segregate by model and workload (e.g. `results/nvidia-Llama-3.1-8B-Instruct-FP8/short/`) so different precisions and workloads never overwrite each other.

See `QUICK-START.md` for the full workflow including FP8 and NVFP4 server configs.

## Repo layout

```
llm-gpu-benchmark/
├── benchmark_vllm.py      # Benchmarking client (concurrency, monitoring, JSON output)
├── analyze_results.py     # Graphs, summary CSV, findings.md generation
├── extract_results.py     # Quick console summaries
├── view_results.html      # Drag-and-drop JSON viewer for side-by-side comparison
├── requirements.txt
├── QUICK-START.md         # Full workflow (FP16 + FP8 + NVFP4) with pre-flight checks
├── TROUBLESHOOTING.md     # CUDA 13 / SM120 / WSL2 gotchas + WSL2 reference
└── results/
    └── meta-llama-Llama-3.1-8B-Instruct/short/   # FP16 smoke test results
```

## Roadmap

- [x] Harness: concurrency sweep, per-request latency, GPU/system monitoring, per-run JSON, auto-segregated results
- [x] Analysis: graphs, summary CSV, findings report, HTML dashboard
- [x] FP16 smoke test (N=20 @ concurrency 1, 4)
- [ ] FP16 full sweep (N=200 @ concurrency 1, 2, 4, 8, 16)
- [ ] FP8 (NVIDIA ModelOpt) full sweep
- [ ] NVFP4 (NVIDIA ModelOpt FP4, Blackwell) full sweep
- [ ] Medium / long workload comparison
- [ ] TTFT (time-to-first-token) measurement via `--measure-ttft`

## Known issues

SM120 / compute_120a requires CUDA 13+ for kernel compilation. If you see `Unsupported gpu architecture 'compute_120a'` or flashinfer JIT failures, see `TROUBLESHOOTING.md` — the fix is installing `cuda-toolkit-13-1` and clearing `~/.cache/flashinfer`.

## License

MIT. See `LICENSE`.

## Author

Dayton Lecoq — [github.com/DaytonLecoq](https://github.com/DaytonLecoq) · dayton.lecoq@gmail.com
