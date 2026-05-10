# Quick Start

End-to-end workflow for running vLLM benchmarks on an RTX 5090 (Blackwell) inside WSL2. Total hands-on time: ~20 minutes once the environment is set up. The concurrency sweep itself runs ~10–15 minutes per precision.

---

## ⚠️ Filesystem Location

**Run everything from WSL2's Linux filesystem, not `/mnt/c/`.**

```bash
# GOOD (fast):
cd ~/llm-gpu-benchmark

# BAD (10-100× slower):
cd /mnt/c/Users/YourName/llm-gpu-benchmark
```

Cross-OS file access via `/mnt/c/` is 10–100× slower. Keep code, models, and results in WSL2 native filesystem.

---

## One-Time Setup

```bash
# Navigate to project directory
cd ~/llm-gpu-benchmark

# Create + activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Install vLLM nightly (RTX 5090 / Blackwell needs SM120 support)
pip install uv
uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly

# Add CUDA 13.1 to PATH permanently
echo 'export PATH=/usr/local/cuda-13.1/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Login to Hugging Face (for gated models like Llama)
huggingface-cli login
```

If `nvcc` isn't found or you hit `Unsupported gpu architecture 'compute_120a'`, see `TROUBLESHOOTING.md` — SM120 requires CUDA 13+.

---

## Pre-Flight Checks

Run these once before starting a benchmark session to make sure the environment is sane.

```bash
# GPU visible to WSL2
nvidia-smi
# Expected: RTX 5090 with ~32 GB VRAM, driver 591.74+

# Python
python3 --version
# Expected: 3.10+

# CUDA toolkit
nvcc --version
# Expected: release 13.1+

# PyTorch supports SM120 (RTX 5090)
python3 -c "import torch; print(torch.__version__); print(torch.cuda.get_arch_list())"
# Expected: arch list contains 'sm_120'

# vLLM installed
python3 -c "import vllm; print(vllm.__version__)"
# Expected: 0.16.1rc1.dev109+ or newer (nightly recommended for NVFP4)

# HuggingFace authenticated
huggingface-cli whoami
# Expected: your HF username
```

If SM120 isn't in the arch list, the PyTorch build isn't new enough:
```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
```

---

## Pass 0: Smoke Tests (Do This First)

Purpose: confirm a precision loads and serves successfully before committing to a 10–15 minute full sweep. Each smoke test is N=20 requests at concurrency 1 and 4.

> At the time of writing, the FP16 smoke test has been run. FP8 and NVFP4 smoke tests are next on the list but haven't been attempted yet on this setup.

### Smoke Test 1 — FP16

**Terminal 1 (vLLM server):**
```bash
cd ~/llm-gpu-benchmark
source venv/bin/activate

vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32
```

**Terminal 2 (benchmark client):**
```bash
cd ~/llm-gpu-benchmark
source venv/bin/activate

python benchmark_vllm.py --model meta-llama/Llama-3.1-8B-Instruct --num-requests 20 --concurrency 1 --workload short
python benchmark_vllm.py --model meta-llama/Llama-3.1-8B-Instruct --num-requests 20 --concurrency 4 --workload short
```

### Smoke Test 2 — FP8 (NVIDIA ModelOpt)

> Not yet attempted on this setup. Commands below follow the vLLM ModelOpt docs and are planned for the next run.

Kill the FP16 server in Terminal 1 (Ctrl+C), then:
```bash
vllm serve nvidia/Llama-3.1-8B-Instruct-FP8 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32 \
  --quantization modelopt
```

Terminal 2:
```bash
python benchmark_vllm.py --model nvidia/Llama-3.1-8B-Instruct-FP8 --num-requests 20 --concurrency 1 --workload short
python benchmark_vllm.py --model nvidia/Llama-3.1-8B-Instruct-FP8 --num-requests 20 --concurrency 4 --workload short
```

### Smoke Test 3 — NVFP4 (NVIDIA ModelOpt FP4, Blackwell)

> Not yet attempted on this setup. Commands below follow the vLLM ModelOpt docs for FP4 and are planned for the next run.

Kill FP8 server, then:
```bash
vllm serve nvidia/Llama-3.1-8B-Instruct-NVFP4 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32 \
  --quantization modelopt_fp4
```

Terminal 2:
```bash
python benchmark_vllm.py --model nvidia/Llama-3.1-8B-Instruct-NVFP4 --num-requests 20 --concurrency 1 --workload short
python benchmark_vllm.py --model nvidia/Llama-3.1-8B-Instruct-NVFP4 --num-requests 20 --concurrency 4 --workload short
```

If a precision fails to load, first confirm the vLLM nightly is recent and that PyTorch's CUDA arch list includes `sm_120` — see the pre-flight section above and `TROUBLESHOOTING.md`.

---

## Pass 1: Full Concurrency Sweep

Once smoke tests pass for a precision, run the full sweep. Replace the FP16 command with FP8 / NVFP4 variants for the other precisions (same pattern as the smoke tests).

**Terminal 1 — vLLM server (FP16):**
```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32
```

**Terminal 2 — benchmark + analysis:**
```bash
python benchmark_vllm.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --concurrency-sweep \
  --num-requests 200 \
  --workload short \
  --max-tokens 256

# Graphs, summary CSV, README snippet, findings report
python analyze_results.py --results-dir results/meta-llama-Llama-3.1-8B-Instruct/short
```

**Optional: measure Time-To-First-Token** by adding `--measure-ttft` to the benchmark command (uses the streaming API).

### Sweep parameters

| Flag | Value | Why |
|---|---|---|
| Concurrency levels | 1, 2, 4, 8, 16 | Shows scaling curve and where diminishing returns hit |
| Requests per level | 200 | P50/P95 stable; 500+ for reliable P99 |
| Temperature | 0, top-p 1 | Greedy sampling, deterministic output |
| Prompt | Fixed per workload | Reproducible, no prompt-length variance |
| `--max-num-seqs 32` | Server-side cap above max concurrency | Won't clamp the sweep |

---

## Outputs

Results auto-segregate by model name and workload, so different precisions and workloads don't collide.

```
results/
└── {model-slug}/              # e.g. meta-llama-Llama-3.1-8B-Instruct
    └── {workload}/            # short | medium | long
        ├── *-concurrency-1.json      # one JSON per concurrency level
        ├── *-concurrency-2.json
        ├── *-concurrency-4.json
        ├── *-concurrency-8.json
        ├── *-concurrency-16.json
        ├── benchmark_summary.csv     # tabular summary
        ├── README_SNIPPET.md         # markdown block ready to drop into README
        ├── findings.md               # text analysis report (after analyze_results.py)
        └── graphs/                   # 6 PNGs (after analyze_results.py)
```

Change `--workload medium` or `--workload long` to test longer prompts — results save to `results/{model-slug}/medium/` etc. without overwriting anything.

---

## Quick Console Summary

```bash
python extract_results.py --results-dir results/meta-llama-Llama-3.1-8B-Instruct/short
```

Prints a markdown comparison table and key values to the terminal. Same data is in `README_SNIPPET.md` from the analyzer.

---

## Interactive Dashboard (Optional)

```bash
# From WSL2, copy results to Windows so the browser can read them easily
cp -r results/meta-llama-Llama-3.1-8B-Instruct/short /mnt/c/Users/YourName/Desktop/benchmark-results/fp16-short

# Open view_results.html in any browser, click "Choose Files", select the JSONs
```

Load multiple result sets (FP16 + FP8 + NVFP4) to compare precisions side-by-side. Needs an internet connection for Chart.js CDN.

---

## Update README After a Full Sweep

Once you have numbers you like, replace the results table in `README.md` with your measured values. `README_SNIPPET.md` in the results folder has the data pre-formatted.

---

## Success Criteria (for a complete run)

For a single-precision baseline:
- [ ] Smoke test passes at concurrency 1 and 4 (N=20)
- [ ] Full sweep completes at concurrency 1, 2, 4, 8, 16 (N=200)
- [ ] Failure rate per level < 1%
- [ ] 6 graphs generated under `results/.../graphs/`
- [ ] `findings.md` and `README_SNIPPET.md` generated

For the full Blackwell precision story:
- [ ] FP16 full sweep
- [ ] FP8 (ModelOpt) full sweep
- [ ] NVFP4 (ModelOpt FP4) full sweep
- [ ] README updated with three-precision comparison table

---

## Resume Bullet Template

After running benchmarks, adapt this for your resume:

```
vLLM Inference Benchmarking on RTX 5090 (Blackwell)
- Deployed vLLM OpenAI-compatible inference server on RTX 5090 in WSL2
- Benchmarked Llama 3.1 8B across Blackwell precision spectrum (FP16 / FP8 / NVFP4)
- Measured: X tok/s aggregate throughput at concurrency Y, P95 latency Zms, W% GPU utilization
- Built adaptive monitoring harness capturing per-request latency + GPU/thermal state
```
