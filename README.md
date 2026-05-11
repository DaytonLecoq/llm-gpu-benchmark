# vLLM Inference Benchmarking on RTX 5090

Benchmarking harness for LLM inference on NVIDIA RTX 5090 (Blackwell, SM120) via vLLM. Measures throughput, latency (P50/P95/P99), GPU utilization, VRAM, thermals, and system resource usage across a concurrency sweep.

Status: work in progress. FP16 smoke test on Llama 3.1 8B is done, numbers below. The full FP16 sweep at N=200 is next, then FP8 and NVFP4 to cover Blackwell's precision spectrum.

## Why this exists

I wanted to measure inference tradeoffs on my own hardware instead of taking published numbers at face value. Production LLM serving trades throughput against latency, quality against memory, and concurrency against tail latency. Context length and model size share the same VRAM budget. This harness is how I explore where those tradeoffs actually sit on a 5090.

The RTX 5090 is Blackwell with SM120 compute capability, which means it can also run NVFP4 (NVIDIA's new 4-bit format). Plan is to sweep the full precision stack: FP16 baseline, then FP8 (ModelOpt), then NVFP4. FP16 is measured below. FP8 and NVFP4 are next.

## Current results (FP16 smoke test)

Llama 3.1 8B Instruct, short workload (~50 token prompt, 256 max output tokens), greedy sampling, N=20 requests per level. Smoke test only; full N=200 sweeps coming.

| Concurrency | Aggregate throughput | Mean latency | P95 latency | GPU util | VRAM | Max temp |
|---|---|---|---|---|---|---|
| 1 | 82 tok/s | 3.11 s | 3.29 s | 98.7% | 29.8 GB | 71 C |
| 4 | 304 tok/s | 3.36 s | 3.46 s | 99.0% | 29.8 GB | 70 C |

Scaling: 3.7x throughput going from concurrency 1 to 4, with minimal latency cost (+8% mean) and the GPU pinned at ~99% either way. VRAM footprint is stable because vLLM pre-allocates KV cache up to `gpu-memory-utilization` regardless of concurrency.

The full sweep (1 / 2 / 4 / 8 / 16 at N=200) will show where scaling breaks down and where P95/P99 start to climb.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5090 (32 GB, Blackwell, SM120)
- OS: WSL2 (Ubuntu) on Windows, kernel 6.6.75.1-microsoft-standard-WSL2
- NVIDIA driver: 591.74
- CUDA toolkit: 13.1 (required for SM120 kernel compilation. See `TROUBLESHOOTING.md`)
- vLLM: 0.16.1rc1.dev109 (nightly; needed for SM120 and ModelOpt FP4 support)
- Python: 3.12.3

## Methodology

Prompts are fixed per workload. The same prompt gets sent for every request in a run so results are reproducible and prompt-length variance doesn't contaminate the numbers. Three workloads: `short` (~50 tokens), `medium` (~90 tokens), `long` (~210 tokens).

Sampling is greedy: temperature 0, top-p 1. Deterministic output for a given input.

Each run does a warmup pass against the server before timing anything, and aborts if the warmup fails.

A background thread samples GPU utilization, VRAM, temperature, CPU, RAM, and disk I/O every 0.5 seconds during the timed run. Samples end up in the per-run JSON alongside the latency histogram.

P50 and P95 are the primary tail metrics I report. P99 shows up in the JSON too, but it's noisy below N=500, so I don't lean on it for the smoke test or the planned N=200 sweeps.

Each run writes a single JSON with every metric plus system metadata (driver version, vLLM version, GPU name, kernel). Results are self-describing, so a reader can tell exactly what was measured and on what.

There's also a drag-and-drop HTML dashboard (`view_results.html`) for viewing JSONs in the browser. It can load multiple result sets at once, which will be useful once FP8 and NVFP4 sweeps are done and side-by-side comparisons matter.

## Running it yourself

### Setup (one time)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# vLLM nightly - RTX 5090 / Blackwell needs SM120 support
pip install uv
uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly

huggingface-cli login
```

Run the pre-flight checks in `QUICK-START.md` before the first run to confirm your driver, CUDA, vLLM, and PyTorch all see SM120.

### Benchmark

Terminal 1, start the server:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32
```

Terminal 2, sweep concurrency:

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
├── benchmark_vllm.py      # Benchmark client: concurrency, monitoring, JSON output
├── analyze_results.py     # Graphs, summary CSV, findings.md
├── extract_results.py     # Quick console summaries
├── view_results.html      # Drag-and-drop JSON viewer
├── requirements.txt
├── QUICK-START.md         # Full workflow (FP16 + FP8 + NVFP4) with pre-flight checks
├── TROUBLESHOOTING.md     # CUDA 13 / SM120 / WSL2 gotchas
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

SM120 / compute_120a requires CUDA 13+ for kernel compilation. If you see `Unsupported gpu architecture 'compute_120a'` or flashinfer JIT failures, see `TROUBLESHOOTING.md`. Fix is installing `cuda-toolkit-13-1` and clearing `~/.cache/flashinfer`.

## License

MIT. See `LICENSE`.

## Author

Dayton Lecoq - [github.com/DaytonLecoq](https://github.com/DaytonLecoq) - dayton.lecoq@gmail.com
