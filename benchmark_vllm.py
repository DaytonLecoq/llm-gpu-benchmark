"""
vLLM Inference Benchmarking Script
Measures throughput, latency, TTFT, GPU utilization, VRAM usage, and system resources with concurrent requests
"""

import argparse
import json
import time
import requests
import numpy as np
import subprocess
import os
import threading
import psutil
from datetime import datetime
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import statistics
import queue

class VLLMBenchmark:
    def __init__(self, model_name: str, base_url: str = "http://localhost:8000"):
        self.model_name = model_name
        self.base_url = base_url
        self.results = []
        self.gpu_stats_queue = queue.Queue()
        self.system_stats_queue = queue.Queue()
        self.stop_monitoring = threading.Event()
        self.fixed_prompt = None  # Store fixed prompt for entire sweep
        self.workload = None  # Store workload for directory structure
        
        # Define prompts once at class level
        self.prompts = {
            'short': """Write a Python function that implements a binary search algorithm. 
The function should take a sorted list and a target value as parameters, 
and return the index of the target if found, or -1 if not found. 
Include proper error handling and type hints.""",
            
            'medium': """Write a comprehensive Python class that implements a binary search tree data structure. 
The class should include methods for insertion, deletion, search, and traversal (in-order, pre-order, post-order). 
Each method should include proper error handling, type hints, and docstrings explaining the time complexity. 
Also implement a method to balance the tree and another to find the height of the tree. 
Include example usage demonstrating all the methods.""",
            
            'long': """Write a complete Python implementation of a red-black tree data structure with the following requirements:
1. A Node class with color, value, left, right, and parent attributes
2. An RBTree class with insert, delete, and search methods
3. Proper rotation methods (left_rotate, right_rotate) to maintain balance
4. Color-fixing methods after insertion and deletion
5. Traversal methods (in-order, pre-order, post-order, level-order)
6. A method to verify the red-black tree properties are maintained
7. Comprehensive error handling and input validation
8. Type hints for all methods and parameters
9. Detailed docstrings explaining time complexity for each operation
10. Example usage demonstrating insertion, deletion, search, and traversal
11. Unit tests covering edge cases like empty tree, single node, and complex rotations
12. Performance comparison with a standard binary search tree showing the benefits of balancing"""
        }
        
        # Collect system metadata
        self.metadata = self.collect_metadata()
        
    def collect_metadata(self) -> Dict[str, Any]:
        """Collect system and software metadata"""
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'model': self.model_name,
            'base_url': self.base_url
        }
        
        # vLLM version
        try:
            import vllm
            metadata['vllm_version'] = vllm.__version__
        except Exception:
            metadata['vllm_version'] = 'unknown'
        
        # NVIDIA driver version
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                  capture_output=True, text=True, timeout=5)
            metadata['nvidia_driver'] = result.stdout.strip()
        except Exception:
            metadata['nvidia_driver'] = 'unknown'
        
        # CUDA driver max-supported version (from `nvidia-smi` header).
        # NOTE: this is the MAX CUDA your driver supports, NOT the installed toolkit version.
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
            cuda_driver_max = 'unknown'
            for line in result.stdout.splitlines():
                if 'CUDA Version' in line:
                    # Format: "... CUDA Version: 13.1 |"
                    parts = line.split('CUDA Version:')
                    if len(parts) > 1:
                        cuda_driver_max = parts[1].split('|')[0].strip()
                    break
            metadata['cuda_driver_max'] = cuda_driver_max
        except Exception:
            metadata['cuda_driver_max'] = 'unknown'

        # Installed CUDA toolkit version (what actually compiles kernels).
        # May differ from driver max — toolkit <= driver max.
        try:
            result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True, timeout=5)
            cuda_toolkit = 'not_installed'
            # Typical line: "Cuda compilation tools, release 13.1, V13.1.xxx"
            for line in result.stdout.splitlines():
                if 'release' in line.lower():
                    # Grab the version token after "release "
                    lower = line.lower()
                    idx = lower.find('release ')
                    if idx != -1:
                        tail = line[idx + len('release '):]
                        cuda_toolkit = tail.split(',')[0].strip()
                    break
            metadata['cuda_toolkit'] = cuda_toolkit
        except FileNotFoundError:
            metadata['cuda_toolkit'] = 'not_installed'
        except Exception:
            metadata['cuda_toolkit'] = 'unknown'
        
        # WSL kernel (if on WSL)
        try:
            result = subprocess.run(['uname', '-r'], capture_output=True, text=True, timeout=5)
            kernel = result.stdout.strip()
            if 'WSL' in kernel or 'microsoft' in kernel.lower():
                metadata['wsl_kernel'] = kernel
        except Exception:
            pass
        
        # GPU name
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                  capture_output=True, text=True, timeout=5)
            metadata['gpu_name'] = result.stdout.strip()
        except Exception:
            metadata['gpu_name'] = 'unknown'
        
        # System info
        metadata['cpu_count'] = psutil.cpu_count()
        metadata['total_ram_gb'] = round(psutil.virtual_memory().total / (1024**3), 2)
        
        return metadata
    
    def print_metadata(self):
        """Print system metadata at start of benchmark"""
        print(f"\n{'='*60}")
        print("SYSTEM METADATA")
        print(f"{'='*60}")
        print(f"GPU: {self.metadata.get('gpu_name', 'unknown')}")
        print(f"NVIDIA Driver: {self.metadata.get('nvidia_driver', 'unknown')}")
        print(f"CUDA (driver max): {self.metadata.get('cuda_driver_max', 'unknown')}")
        print(f"CUDA toolkit (nvcc): {self.metadata.get('cuda_toolkit', 'unknown')}")
        print(f"vLLM Version: {self.metadata.get('vllm_version', 'unknown')}")
        if 'wsl_kernel' in self.metadata:
            print(f"WSL Kernel: {self.metadata['wsl_kernel']}")
        print(f"CPU Cores: {self.metadata['cpu_count']}")
        print(f"Total RAM: {self.metadata['total_ram_gb']} GB")
        print(f"{'='*60}\n")
        
    def set_fixed_prompt(self, workload: str = 'short'):
        """Set a fixed prompt for the entire benchmark sweep (deterministic)."""
        self.fixed_prompt = self.prompts.get(workload, self.prompts['short'])
        return self.fixed_prompt
        
    def monitor_gpu_stats(self, interval: float = 0.5):
        """Continuously monitor GPU stats in background thread"""
        while not self.stop_monitoring.is_set():
            stats = self.get_gpu_stats()
            stats['timestamp'] = time.time()
            self.gpu_stats_queue.put(stats)
            time.sleep(interval)
    
    def monitor_system_stats(self, interval: float = 0.5):
        """Continuously monitor system stats (CPU, RAM, disk I/O) in background thread"""
        while not self.stop_monitoring.is_set():
            stats = {
                'timestamp': time.time(),
                'cpu_percent': psutil.cpu_percent(interval=0.1),
                'ram_used_gb': psutil.virtual_memory().used / (1024**3),
                'ram_percent': psutil.virtual_memory().percent
            }
            
            # Disk I/O
            try:
                disk_io = psutil.disk_io_counters()
                stats['disk_read_mb'] = disk_io.read_bytes / (1024**2)
                stats['disk_write_mb'] = disk_io.write_bytes / (1024**2)
            except Exception:
                stats['disk_read_mb'] = 0
                stats['disk_write_mb'] = 0
            
            self.system_stats_queue.put(stats)
            time.sleep(interval)
    
    def get_gpu_stats(self) -> Dict[str, float]:
        """Get current GPU utilization and memory usage via nvidia-smi"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu', 
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True
            )
            gpu_util, vram_used, temp = result.stdout.strip().split(',')
            return {
                'gpu_utilization': float(gpu_util.strip()),
                'vram_used_mb': float(vram_used.strip()),
                'gpu_temp': float(temp.strip())
            }
        except Exception as e:
            print(f"Warning: Could not get GPU stats: {e}")
            return {'gpu_utilization': 0, 'vram_used_mb': 0, 'gpu_temp': 0}
    
    def generate_prompt(self, workload: str = 'short') -> str:
        """Return the fixed prompt for a given workload type (deterministic)."""
        return self.prompts.get(workload, self.prompts['short'])
    
    def send_request(self, prompt: str, max_tokens: int = 256, measure_ttft: bool = False) -> Dict[str, Any]:
        """Send a single inference request and measure latency (and optionally TTFT)"""
        start_time = time.time()
        ttft = None
        
        try:
            if measure_ttft:
                # Use streaming API to measure Time To First Token
                response = requests.post(
                    f"{self.base_url}/v1/completions",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "stream": True,
                        "stream_options": {"include_usage": True}
                    },
                    timeout=60,
                    stream=True
                )
                
                # Check status code before processing stream
                if response.status_code != 200:
                    end_time = time.time()
                    return {
                        'success': False,
                        'latency_ms': (end_time - start_time) * 1000,
                        'ttft_ms': None,
                        'error': f"HTTP {response.status_code}"
                    }
                
                first_token_time = None
                full_response = ""
                usage_data = None
                
                for line in response.iter_lines():
                    if line:
                        line = line.decode('utf-8')
                        if line.startswith('data: '):
                            data_str = line[6:]
                            if data_str.strip() == '[DONE]':
                                break
                            try:
                                chunk = json.loads(data_str)
                                if 'choices' in chunk and len(chunk['choices']) > 0:
                                    delta = chunk['choices'][0].get('text', '')
                                    # Only record TTFT when we receive actual content (not empty/metadata)
                                    if delta and len(delta.strip()) > 0 and first_token_time is None:
                                        first_token_time = time.time()
                                        ttft = (first_token_time - start_time) * 1000  # ms
                                    full_response += delta
                                # Capture usage data from final chunk
                                if 'usage' in chunk:
                                    usage_data = chunk['usage']
                            except Exception:
                                pass
                
                end_time = time.time()
                latency_ms = (end_time - start_time) * 1000
                
                # Get actual token counts from usage data
                if usage_data:
                    prompt_tokens = usage_data.get('prompt_tokens', 0)
                    completion_tokens = usage_data.get('completion_tokens', 0)
                    total_tokens = usage_data.get('total_tokens', prompt_tokens + completion_tokens)
                else:
                    # Fallback to rough estimate if usage not available
                    prompt_tokens = 0
                    completion_tokens = int(len(full_response.split()) * 1.33)
                    total_tokens = completion_tokens
                
                return {
                    'success': True,
                    'latency_ms': latency_ms,
                    'ttft_ms': ttft,
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens,
                    'tokens_per_sec': completion_tokens / (latency_ms / 1000) if latency_ms > 0 else 0
                }
            else:
                # Non-streaming API (faster, no TTFT)
                response = requests.post(
                    f"{self.base_url}/v1/completions",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "top_p": 1.0,
                    },
                    timeout=60
                )
                
                end_time = time.time()
                latency_ms = (end_time - start_time) * 1000
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Get actual token counts from API response
                    usage = data.get('usage', {})
                    prompt_tokens = usage.get('prompt_tokens', 0)
                    completion_tokens = usage.get('completion_tokens', 0)
                    total_tokens = usage.get('total_tokens', prompt_tokens + completion_tokens)
                    
                    # If usage not available, fall back to rough estimate
                    if completion_tokens == 0:
                        completion_tokens = int(len(data['choices'][0]['text'].split()) * 1.33)
                        total_tokens = prompt_tokens + completion_tokens  # Recalculate total
                    
                    return {
                        'success': True,
                        'latency_ms': latency_ms,
                        'ttft_ms': None,
                        'prompt_tokens': prompt_tokens,
                        'completion_tokens': completion_tokens,
                        'total_tokens': total_tokens,
                        'tokens_per_sec': completion_tokens / (latency_ms / 1000) if latency_ms > 0 else 0
                    }
                else:
                    return {
                        'success': False,
                        'latency_ms': latency_ms,
                        'ttft_ms': None,
                        'error': f"HTTP {response.status_code}"
                    }
                
        except Exception as e:
            end_time = time.time()
            return {
                'success': False,
                'latency_ms': (end_time - start_time) * 1000,
                'ttft_ms': None,
                'error': str(e)
            }
    
    def run_benchmark(self, num_requests: int = 100, workload: str = 'short', 
                     concurrency: int = 1, max_tokens: int = 256, measure_ttft: bool = False) -> Dict[str, Any]:
        """Run a full benchmark with specified number of concurrent requests"""
        print(f"\n{'='*60}")
        print(f"Starting benchmark: {num_requests} requests, concurrency={concurrency}")
        print(f"Model: {self.model_name}")
        print(f"Workload: {workload}")
        print(f"Max output tokens: {max_tokens}")
        print(f"Measure TTFT: {measure_ttft}")
        print(f"{'='*60}\n")
        
        latencies = []
        ttfts = []
        throughputs = []
        successful_requests = 0
        failed_requests = 0
        total_completion_tokens = 0
        
        # Use fixed prompt if set, otherwise generate one
        if self.fixed_prompt:
            prompt = self.fixed_prompt
        else:
            prompt = self.generate_prompt(workload)
        
        # Warmup requests (validate they succeed) - always non-streaming for reliability check
        print("Warming up (5 requests)...")
        warmup_failures = 0
        for i in range(5):
            result = self.send_request(prompt, max_tokens, measure_ttft=False)  # Force non-streaming for warmup
            if not result['success']:
                warmup_failures += 1
                print(f"  Warmup request {i+1} failed: {result.get('error', 'Unknown error')}")
        
        if warmup_failures >= 3:
            print(f"\n❌ ERROR: {warmup_failures}/5 warmup requests failed!")
            print("This likely means the vLLM server is not running or not responding correctly.")
            print(f"Check that the server is running at: {self.base_url}")
            return None
        elif warmup_failures > 0:
            print(f"⚠️  Warning: {warmup_failures}/5 warmup requests failed, but continuing...")
        else:
            print("✓ Warmup successful")
        
        print(f"\nRunning {num_requests} benchmark requests with concurrency {concurrency}...")
        
        # Start GPU monitoring thread
        self.stop_monitoring.clear()
        gpu_monitor_thread = threading.Thread(target=self.monitor_gpu_stats, args=(0.5,))
        gpu_monitor_thread.daemon = True
        gpu_monitor_thread.start()
        
        # Start system monitoring thread
        system_monitor_thread = threading.Thread(target=self.monitor_system_stats, args=(0.5,))
        system_monitor_thread.daemon = True
        system_monitor_thread.start()
        
        start_benchmark = time.time()
        
        # Send requests concurrently with progress bar
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(self.send_request, prompt, max_tokens, measure_ttft) for _ in range(num_requests)]
            
            with tqdm(total=num_requests, desc="Progress", unit="req") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    
                    if result['success']:
                        latencies.append(result['latency_ms'])
                        if result.get('ttft_ms') is not None:
                            ttfts.append(result['ttft_ms'])
                        throughputs.append(result['tokens_per_sec'])
                        total_completion_tokens += result.get('completion_tokens', 0)
                        successful_requests += 1
                    else:
                        failed_requests += 1
                    
                    pbar.update(1)
        
        end_benchmark = time.time()
        total_time = end_benchmark - start_benchmark
        
        # Stop monitoring
        self.stop_monitoring.set()
        gpu_monitor_thread.join(timeout=2)
        system_monitor_thread.join(timeout=2)
        
        # Collect GPU stats
        gpu_samples = []
        while not self.gpu_stats_queue.empty():
            gpu_samples.append(self.gpu_stats_queue.get())
        
        # Collect system stats
        system_samples = []
        while not self.system_stats_queue.empty():
            system_samples.append(self.system_stats_queue.get())
        
        # Calculate statistics
        if latencies:
            # Calculate GPU stats from samples
            if gpu_samples:
                gpu_utils = [s['gpu_utilization'] for s in gpu_samples]
                vram_usages = [s['vram_used_mb'] for s in gpu_samples]
                gpu_temps = [s['gpu_temp'] for s in gpu_samples]
                
                gpu_stats = {
                    'mean_utilization': statistics.mean(gpu_utils),
                    'median_utilization': statistics.median(gpu_utils),
                    'max_utilization': max(gpu_utils),
                    'vram_used_mb': statistics.mean(vram_usages),
                    'vram_used_gb': statistics.mean(vram_usages) / 1024,
                    'mean_temp': statistics.mean(gpu_temps),
                    'max_temp': max(gpu_temps),
                    'samples': len(gpu_samples)
                }
            else:
                # Fallback if monitoring failed
                final_gpu = self.get_gpu_stats()
                gpu_stats = {
                    'mean_utilization': final_gpu['gpu_utilization'],
                    'median_utilization': final_gpu['gpu_utilization'],
                    'max_utilization': final_gpu['gpu_utilization'],
                    'vram_used_mb': final_gpu['vram_used_mb'],
                    'vram_used_gb': final_gpu['vram_used_mb'] / 1024,
                    'mean_temp': final_gpu['gpu_temp'],
                    'max_temp': final_gpu['gpu_temp'],
                    'samples': 0
                }
            
            # Calculate system stats from samples
            if system_samples:
                cpu_percents = [s['cpu_percent'] for s in system_samples]
                ram_used = [s['ram_used_gb'] for s in system_samples]
                ram_percents = [s['ram_percent'] for s in system_samples]
                
                system_stats = {
                    'mean_cpu_percent': statistics.mean(cpu_percents),
                    'max_cpu_percent': max(cpu_percents),
                    'mean_ram_used_gb': statistics.mean(ram_used),
                    'max_ram_used_gb': max(ram_used),
                    'mean_ram_percent': statistics.mean(ram_percents),
                    'max_ram_percent': max(ram_percents),
                    'samples': len(system_samples)
                }
            else:
                system_stats = {
                    'mean_cpu_percent': 0,
                    'max_cpu_percent': 0,
                    'mean_ram_used_gb': 0,
                    'max_ram_used_gb': 0,
                    'mean_ram_percent': 0,
                    'max_ram_percent': 0,
                    'samples': 0
                }
            
            # Build latency stats
            latency_stats = {
                'mean_ms': statistics.mean(latencies),
                'median_ms': statistics.median(latencies),
                'p50_ms': np.percentile(latencies, 50),
                'p95_ms': np.percentile(latencies, 95),
                'p99_ms': np.percentile(latencies, 99),
                'min_ms': min(latencies),
                'max_ms': max(latencies),
                'stddev_ms': statistics.stdev(latencies) if len(latencies) > 1 else 0
            }
            
            # Add TTFT stats if measured
            if ttfts:
                latency_stats['ttft_mean_ms'] = statistics.mean(ttfts)
                latency_stats['ttft_median_ms'] = statistics.median(ttfts)
                latency_stats['ttft_p95_ms'] = np.percentile(ttfts, 95)
                latency_stats['ttft_p99_ms'] = np.percentile(ttfts, 99)
            
            results = {
                'metadata': self.metadata,
                'model': self.model_name,
                'timestamp': datetime.now().isoformat(),
                'workload': workload,
                'max_tokens': max_tokens,
                'num_requests': num_requests,
                'concurrency': concurrency,
                'measure_ttft': measure_ttft,
                'successful_requests': successful_requests,
                'failed_requests': failed_requests,
                'total_time_sec': total_time,
                'latency': latency_stats,
                'throughput': {
                    'mean_tokens_per_sec': statistics.mean(throughputs),
                    'median_tokens_per_sec': statistics.median(throughputs),
                    'total_completion_tokens': total_completion_tokens,
                    'aggregate_tokens_per_sec': total_completion_tokens / total_time
                },
                'gpu': gpu_stats,
                'system': system_stats,
                'requests_per_sec': successful_requests / total_time
            }
            
            self.results.append(results)
            return results
        else:
            print("ERROR: No successful requests!")
            return None
    
    def print_summary(self, results: Dict[str, Any]):
        """Print a formatted summary of benchmark results"""
        print(f"\n{'='*60}")
        print("BENCHMARK RESULTS")
        print(f"{'='*60}")
        print(f"Model: {results['model']}")
        print(f"Concurrency: {results['concurrency']}")
        print(f"Successful requests: {results['successful_requests']}/{results['num_requests']}")
        if results['failed_requests'] > 0:
            print(f"⚠️  Failed requests: {results['failed_requests']}")
        print(f"Total time: {results['total_time_sec']:.2f}s")
        print(f"\nLATENCY:")
        print(f"  Mean:   {results['latency']['mean_ms']:.2f} ms")
        print(f"  Median: {results['latency']['median_ms']:.2f} ms")
        print(f"  P50:    {results['latency']['p50_ms']:.2f} ms")
        print(f"  P95:    {results['latency']['p95_ms']:.2f} ms")
        print(f"  P99:    {results['latency']['p99_ms']:.2f} ms")
        if 'ttft_mean_ms' in results['latency']:
            print(f"\nTTFT (Time To First Token):")
            print(f"  Mean:   {results['latency']['ttft_mean_ms']:.2f} ms")
            print(f"  Median: {results['latency']['ttft_median_ms']:.2f} ms")
            print(f"  P95:    {results['latency']['ttft_p95_ms']:.2f} ms")
            print(f"  P99:    {results['latency']['ttft_p99_ms']:.2f} ms")
        print(f"\nTHROUGHPUT:")
        print(f"  Per-request mean:   {results['throughput']['mean_tokens_per_sec']:.2f} tokens/sec")
        print(f"  Aggregate:          {results['throughput']['aggregate_tokens_per_sec']:.2f} tokens/sec")
        print(f"  Total tokens:       {results['throughput']['total_completion_tokens']}")
        print(f"\nGPU METRICS:")
        print(f"  Mean Utilization:   {results['gpu']['mean_utilization']:.1f}%")
        print(f"  Median Utilization: {results['gpu']['median_utilization']:.1f}%")
        print(f"  Max Utilization:    {results['gpu']['max_utilization']:.1f}%")
        print(f"  VRAM Used:          {results['gpu']['vram_used_gb']:.2f} GB")
        print(f"  Mean Temperature:   {results['gpu']['mean_temp']:.1f}°C")
        print(f"  Max Temperature:    {results['gpu']['max_temp']:.1f}°C")
        print(f"  GPU samples:        {results['gpu']['samples']}")
        print(f"\nSYSTEM METRICS:")
        print(f"  Mean CPU:           {results['system']['mean_cpu_percent']:.1f}%")
        print(f"  Max CPU:            {results['system']['max_cpu_percent']:.1f}%")
        print(f"  Mean RAM:           {results['system']['mean_ram_used_gb']:.2f} GB ({results['system']['mean_ram_percent']:.1f}%)")
        print(f"  Max RAM:            {results['system']['max_ram_used_gb']:.2f} GB ({results['system']['max_ram_percent']:.1f}%)")
        print(f"  System samples:     {results['system']['samples']}")
        print(f"{'='*60}\n")
    
    def save_results(self, filename: str, single_result: Dict[str, Any] = None):
        """Save single result to JSON file (not cumulative)"""
        model_dir = self.model_name.replace('/', '-')
        workload = self.workload if self.workload else 'default'
        results_path = os.path.join('results', model_dir, workload)
        os.makedirs(results_path, exist_ok=True)
        filepath = os.path.join(results_path, filename)
        
        # Save only the single result, not the cumulative list
        result_to_save = single_result if single_result else self.results[-1]
        
        with open(filepath, 'w') as f:
            json.dump(result_to_save, f, indent=2)
        
        print(f"Results saved to: {filepath}")
    
    def save_summary_csv(self, filename: str = 'benchmark_summary.csv'):
        """Save summary of all results to CSV for easy analysis"""
        if not self.results:
            print("No results to save!")
            return
        
        model_dir = self.model_name.replace('/', '-')
        workload = self.workload if self.workload else 'default'
        results_path = os.path.join('results', model_dir, workload)
        os.makedirs(results_path, exist_ok=True)
        filepath = os.path.join(results_path, filename)
        
        import csv
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Concurrency',
                'Aggregate Throughput (tok/s)',
                'Mean Latency (ms)',
                'P50 Latency (ms)',
                'P95 Latency (ms)',
                'P99 Latency (ms)',
                'Mean GPU Util (%)',
                'Max GPU Util (%)',
                'VRAM Used (GB)',
                'Mean Temp (°C)',
                'Max Temp (°C)',
                'Total Requests',
                'Successful Requests'
            ])
            
            # Data rows
            for r in self.results:
                writer.writerow([
                    r.get('concurrency', 'N/A'),
                    f"{r['throughput']['aggregate_tokens_per_sec']:.1f}",
                    f"{r['latency']['mean_ms']:.1f}",
                    f"{r['latency']['p50_ms']:.1f}",
                    f"{r['latency']['p95_ms']:.1f}",
                    f"{r['latency']['p99_ms']:.1f}",
                    f"{r['gpu']['mean_utilization']:.1f}",
                    f"{r['gpu']['max_utilization']:.1f}",
                    f"{r['gpu']['vram_used_gb']:.2f}",
                    f"{r['gpu']['mean_temp']:.1f}",
                    f"{r['gpu']['max_temp']:.1f}",
                    r['num_requests'],
                    r['successful_requests']
                ])
        
        print(f"Summary CSV saved to: {filepath}")
    
    def save_readme_snippet(self, filename: str = 'README_SNIPPET.md'):
        """Save a markdown snippet ready to paste into README"""
        if not self.results:
            print("No results to save!")
            return
        
        model_dir = self.model_name.replace('/', '-')
        workload = self.workload if self.workload else 'default'
        results_path = os.path.join('results', model_dir, workload)
        os.makedirs(results_path, exist_ok=True)
        filepath = os.path.join(results_path, filename)
        
        # Find optimal result (best throughput/latency balance)
        scores = []
        for r in self.results:
            throughput = r['throughput']['aggregate_tokens_per_sec']
            latency = r['latency']['p95_ms']
            score = throughput / (latency / 100)
            scores.append(score)
        
        optimal_idx = scores.index(max(scores))
        optimal = self.results[optimal_idx]
        
        # Find min and max concurrency results
        sorted_results = sorted(self.results, key=lambda x: x.get('concurrency', 0))
        min_conc = sorted_results[0]
        max_conc = sorted_results[-1]
        
        # Calculate improvements
        throughput_improvement = (max_conc['throughput']['aggregate_tokens_per_sec'] / 
                                 min_conc['throughput']['aggregate_tokens_per_sec'])
        latency_increase = (max_conc['latency']['p95_ms'] / min_conc['latency']['p95_ms'])
        temp_increase = max_conc['gpu']['max_temp'] - min_conc['gpu']['mean_temp']
        
        # Generate markdown
        lines = []
        lines.append("# Benchmark Results - Copy This Into Your README")
        lines.append("")
        lines.append("## Key Findings")
        lines.append("")
        lines.append("### Optimal Configuration")
        lines.append(f"- **Concurrency Level:** {optimal['concurrency']}")
        lines.append(f"- **Aggregate Throughput:** {optimal['throughput']['aggregate_tokens_per_sec']:.1f} tokens/sec")
        lines.append(f"- **P50 Latency:** {optimal['latency']['p50_ms']:.1f}ms")
        lines.append(f"- **P95 Latency:** {optimal['latency']['p95_ms']:.1f}ms")
        lines.append(f"- **P99 Latency:** {optimal['latency']['p99_ms']:.1f}ms")
        lines.append(f"- **Mean GPU Utilization:** {optimal['gpu']['mean_utilization']:.1f}%")
        lines.append(f"- **Max GPU Utilization:** {optimal['gpu']['max_utilization']:.1f}%")
        lines.append(f"- **VRAM Usage:** {optimal['gpu']['vram_used_gb']:.1f} GB")
        lines.append(f"- **Mean GPU Temperature:** {optimal['gpu']['mean_temp']:.1f}°C")
        lines.append(f"- **Max GPU Temperature:** {optimal['gpu']['max_temp']:.1f}°C")
        lines.append("")
        lines.append("### Performance Scaling")
        lines.append(f"- **Throughput improvement** (concurrency {max_conc['concurrency']} vs 1): {throughput_improvement:.2f}x")
        lines.append(f"- **Latency increase** (concurrency {max_conc['concurrency']} vs 1): {latency_increase:.2f}x")
        lines.append(f"- **Thermal impact**: Sustained load at max concurrency increased GPU temp by +{temp_increase:.1f}°C")
        lines.append("")
        lines.append("## Detailed Results by Concurrency Level")
        lines.append("")
        lines.append("| Concurrency | Throughput (tok/s) | P50 (ms) | P95 (ms) | P99 (ms) | Mean GPU % | Max GPU % | VRAM (GB) | Mean Temp | Max Temp |")
        lines.append("|-------------|-------------------|----------|----------|----------|------------|-----------|-----------|-----------|----------|")
        
        for r in sorted_results:
            lines.append(f"| {r['concurrency']} | "
                        f"{r['throughput']['aggregate_tokens_per_sec']:.1f} | "
                        f"{r['latency']['p50_ms']:.1f} | "
                        f"{r['latency']['p95_ms']:.1f} | "
                        f"{r['latency']['p99_ms']:.1f} | "
                        f"{r['gpu']['mean_utilization']:.1f}% | "
                        f"{r['gpu']['max_utilization']:.1f}% | "
                        f"{r['gpu']['vram_used_gb']:.1f} | "
                        f"{r['gpu']['mean_temp']:.1f}°C | "
                        f"{r['gpu']['max_temp']:.1f}°C |")
        
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## Quick Copy-Paste Values for README Template")
        lines.append("")
        lines.append("```")
        lines.append(f"OPTIMAL CONCURRENCY: {optimal['concurrency']}")
        lines.append(f"THROUGHPUT: {optimal['throughput']['aggregate_tokens_per_sec']:.1f} tokens/sec")
        lines.append(f"P50 LATENCY: {optimal['latency']['p50_ms']:.1f}ms")
        lines.append(f"P95 LATENCY: {optimal['latency']['p95_ms']:.1f}ms")
        lines.append(f"P99 LATENCY: {optimal['latency']['p99_ms']:.1f}ms")
        lines.append(f"MEAN GPU UTIL: {optimal['gpu']['mean_utilization']:.1f}%")
        lines.append(f"MAX GPU UTIL: {optimal['gpu']['max_utilization']:.1f}%")
        lines.append(f"VRAM USAGE: {optimal['gpu']['vram_used_gb']:.1f} GB")
        lines.append(f"MEAN TEMP: {optimal['gpu']['mean_temp']:.1f}°C")
        lines.append(f"MAX TEMP: {optimal['gpu']['max_temp']:.1f}°C")
        lines.append(f"MAX CONCURRENCY: {max_conc['concurrency']}")
        lines.append(f"THROUGHPUT IMPROVEMENT: {throughput_improvement:.2f}x")
        lines.append(f"LATENCY INCREASE: {latency_increase:.2f}x")
        lines.append(f"TEMP INCREASE: +{temp_increase:.1f}°C")
        lines.append(f"P99/P50 RATIO: {optimal['latency']['p99_ms'] / optimal['latency']['p50_ms']:.2f}x")
        lines.append("```")
        
        with open(filepath, 'w') as f:
            f.write('\n'.join(lines))
        
        print(f"README snippet saved to: {filepath}")
        print(f"\nOpen this file and copy-paste the values into your README template!")


def main():
    parser = argparse.ArgumentParser(description='Benchmark vLLM inference performance')
    parser.add_argument('--model', type=str, default='meta-llama/Llama-3.1-8B-Instruct',
                       help='Model name (must match vLLM server model)')
    parser.add_argument('--base-url', type=str, default='http://localhost:8000',
                       help='Base URL of the inference server (default: http://localhost:8000)')
    parser.add_argument('--num-requests', type=int, default=200,
                       help='Number of requests to send (200 = stable P95; 500+ for reliable P99)')
    parser.add_argument('--workload', type=str, default='short', choices=['short', 'medium', 'long'],
                       help='Workload type: short (~50 tokens), medium (~90 tokens), long (~210 tokens)')
    parser.add_argument('--max-tokens', type=int, default=256,
                       help='Maximum output tokens')
    parser.add_argument('--concurrency', type=int, default=1,
                       help='Number of concurrent requests')
    parser.add_argument('--concurrency-sweep', action='store_true',
                       help='Run benchmarks for multiple concurrency levels (1, 2, 4, 8, 16)')
    parser.add_argument('--measure-ttft', action='store_true',
                       help='Measure Time To First Token (uses streaming API, slightly slower)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output filename (default: auto-generated)')
    
    args = parser.parse_args()
    
    # Create benchmark instance
    benchmark = VLLMBenchmark(args.model, args.base_url)
    
    # Set workload for directory structure
    benchmark.workload = args.workload
    
    # Print system metadata
    benchmark.print_metadata()
    
    if args.concurrency_sweep:
        print("\n" + "="*60)
        print("CONCURRENCY SWEEP MODE")
        print("="*60)
        print("\nTesting concurrency levels: 1, 2, 4, 8, 16")
        print(f"Workload: {args.workload}")
        print(f"Requests per level: {args.num_requests}")
        print(f"Measure TTFT: {args.measure_ttft}")
        print("This will take approximately 10-15 minutes...")
        
        # Set fixed prompt for entire sweep (deterministic across all concurrency levels)
        benchmark.set_fixed_prompt(args.workload)
        print(f"\nUsing fixed prompt for entire sweep (workload: {args.workload})")
        
        concurrency_levels = [1, 2, 4, 8, 16]
        for concurrency in concurrency_levels:
            print(f"\n{'='*60}")
            print(f"Testing concurrency level: {concurrency}")
            print(f"{'='*60}")
            
            results = benchmark.run_benchmark(args.num_requests, args.workload, concurrency, args.max_tokens, args.measure_ttft)
            if results:
                benchmark.print_summary(results)
                
                # Save individual result (single dict, not cumulative list)
                model_name = args.model.replace('/', '-')
                filename = f"{model_name}-concurrency-{concurrency}.json"
                benchmark.save_results(filename, results)
            else:
                print(f"⚠️  Skipping concurrency {concurrency} due to errors")
                break
        
        print("\n" + "="*60)
        print("CONCURRENCY SWEEP COMPLETE!")
        print("="*60)
        
        # Save aggregated outputs
        print("\nGenerating summary files...")
        benchmark.save_summary_csv()
        benchmark.save_readme_snippet()
        
        print(f"\nRun 'python analyze_results.py' to generate graphs and analysis")
        
    else:
        # Single benchmark run
        results = benchmark.run_benchmark(args.num_requests, args.workload, args.concurrency, args.max_tokens, args.measure_ttft)
        
        if results:
            benchmark.print_summary(results)
            
            # Generate filename
            if args.output:
                filename = args.output
            else:
                model_name = args.model.replace('/', '-')
                concurrency_suffix = f"-concurrency-{args.concurrency}"
                timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                filename = f"{model_name}{concurrency_suffix}-{timestamp}.json"
            
            # Save single result (not cumulative list)
            benchmark.save_results(filename, results)


if __name__ == "__main__":
    main()
