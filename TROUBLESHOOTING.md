# Troubleshooting & WSL2 Reference

Issues that come up running vLLM on RTX 5090 / Blackwell inside WSL2, plus general WSL2 tips for ML workloads.

---

## CUDA Toolkit / Blackwell (SM120) Issues

### `Unsupported gpu architecture 'compute_120a'`

**Symptoms:** vLLM server crashes during startup, nvcc fails to compile, flashinfer JIT compilation fails.

**Cause:** RTX 5090 is Blackwell (compute capability 12.0a / SM120). Only CUDA 13.0+ recognizes this architecture.

**Fix:**

1. Check current toolkit version:
   ```bash
   nvcc --version
   ```

2. If < 13.0, remove the old toolkit:
   ```bash
   sudo apt remove nvidia-cuda-toolkit
   ```

3. Install CUDA 13.1 from NVIDIA:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   sudo apt-get -y install cuda-toolkit-13-1
   ```

4. Add to PATH permanently (`~/.bashrc`):
   ```bash
   export PATH=/usr/local/cuda-13.1/bin:$PATH
   export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:$LD_LIBRARY_PATH
   ```
   Then `source ~/.bashrc` and confirm `nvcc --version` shows 13.1.

5. Clear cached kernels so flashinfer recompiles with the new toolkit:
   ```bash
   rm -rf ~/.cache/flashinfer
   ```

6. Restart the vLLM server.

### PyTorch missing SM120 in arch list

```bash
python3 -c "import torch; print(torch.cuda.get_arch_list())"
# Must include 'sm_120'
```

If missing, install PyTorch + vLLM nightlies:
```bash
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
```

### `nvidia-smi` CUDA vs `nvcc --version`

These can disagree, and that's fine:
- `nvidia-smi` top-right shows the **maximum** CUDA version your driver supports.
- `nvcc --version` shows the **installed** toolkit version used to compile kernels.

For SM120 kernel compilation, the installed toolkit (`nvcc`) must be 13.0+. The driver just needs to be new enough to support it.

### `nvidia-smi not found` in WSL2

WSL2 inherits the Windows NVIDIA driver — you don't install drivers inside WSL2. If `nvidia-smi` is missing, either the Windows driver is out of date or WSL2 GPU support isn't enabled. Install/update the NVIDIA driver on Windows, then restart WSL2 (`wsl --shutdown` in PowerShell).

### Missing `nvcc` at runtime

vLLM nightly with the flashinfer backend JIT-compiles kernels at runtime — that needs `nvcc` on PATH, not just runtime libraries. See the CUDA 13.1 install steps above.

---

## WSL2 Tips for ML Workloads

### Filesystem performance

Always work in the WSL2 native filesystem:
```bash
# GOOD (native ext4, fast):
cd ~/llm-gpu-benchmark

# BAD (cross-OS via 9P, 10-100× slower):
cd /mnt/c/Users/YourName/llm-gpu-benchmark
```

### Accessing Windows files from WSL2

```bash
cd /mnt/c/                  # Windows C: drive
cd /mnt/c/Users/YourName/   # Your Windows home
```

### Accessing WSL2 files from Windows

From a WSL2 shell, open the current dir in Explorer:
```bash
explorer.exe .
```

Or in Windows Explorer, navigate to:
```
\\wsl$\Ubuntu\home\YourName\llm-gpu-benchmark
```

### VS Code with WSL2

- Install the "WSL" extension in VS Code
- Open a project from WSL2: `code ~/llm-gpu-benchmark`
- Edits happen in WSL2's ext4 filesystem with full IntelliSense

### GPU monitoring while benchmarks run

```bash
watch -n 1 nvidia-smi
```

### Disk space

```bash
df -h
```

WSL2 uses a virtual disk that grows dynamically. Default cap is 256 GB, configurable in `%USERPROFILE%\.wslconfig`:
```ini
[wsl2]
memory=16GB
processors=8
swap=8GB
```

Apply with `wsl --shutdown` in PowerShell, then restart WSL2.

### Pin-memory warning

Harmless. vLLM will log:
```
Using 'pin_memory=False' as WSL is detected. This may slow down the performance.
```
Expected on WSL — small perf cost vs. bare-metal Linux, doesn't affect benchmark validity.

### Expected disk usage

- vLLM + deps: ~2 GB
- Llama 3.1 8B weights (FP16): ~15 GB, FP8: ~8 GB, NVFP4: ~4 GB
- Results + graphs: <100 MB

Roughly 20–30 GB in the WSL2 filesystem.

---

## vLLM / Runtime Issues

### CUDA out of memory

Reduce vLLM's VRAM budget or context window:
```bash
vllm serve <model> \
  --gpu-memory-utilization 0.7 \
  --max-model-len 2048
```

### Server won't start (port in use)

```bash
lsof -i :8000
kill -9 <PID>
```

### Model access denied

```
Access to model meta-llama/Llama-3.1-8B-Instruct is restricted
```

Gated model. Visit the HF page (e.g. [huggingface.co/meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)), request access (usually approved within minutes), then `huggingface-cli login`.

Ungated alternatives for testing: `microsoft/phi-2`, `mistralai/Mistral-7B-v0.1`.

### Slow / inconsistent throughput

- First run after a cold start will be slower than subsequent runs — vLLM JIT-compiles CUDA graphs and flashinfer kernels on first use. Let the warmup pass finish cleanly.
- Thermal throttling: monitor temp with `watch -n 1 nvidia-smi`; wait 2–5 min between back-to-back sweeps on a hot card.
- Close GPU-heavy apps (browsers with hardware accel, Discord, OBS) to eliminate contention.

### Deprecated CUDA module warnings

```
FutureWarning: The cuda.cudart module is deprecated
```

Cosmetic warnings from vLLM's dependencies. No functional impact.

---

## Why WSL2 for This Project

- Full Linux compatibility so vLLM works without patches
- NVIDIA officially supports CUDA passthrough in WSL2
- Faster I/O than Windows-native Linux tooling
- Matches production environments most companies run
- No dual-boot required

---

## Useful Links

- vLLM docs: https://docs.vllm.ai/
- NVIDIA WSL2 + CUDA guide: https://docs.nvidia.com/cuda/wsl-user-guide/
- vLLM issues: https://github.com/vllm-project/vllm/issues
