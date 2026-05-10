"""
Print a console summary of vLLM benchmark results.

Loads the per-concurrency JSON files produced by benchmark_vllm.py, picks the
best throughput/latency balance, and prints a markdown-formatted comparison
table plus the key values you need to update the README with.

Usage:
    python extract_results.py --results-dir results/<model>/<workload>
    python extract_results.py --model Llama-3.1-8B-Instruct
"""

import argparse
import json
import glob
import os

def load_all_results(results_dir='results', model_filter=None):
    """Load all JSON result files"""
    results = []
    search_pattern = os.path.join(results_dir, '**', '*.json')
    for filepath in glob.glob(search_pattern, recursive=True):
        if 'concurrency' in filepath:  # Only load concurrency sweep results
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            if model_filter is None or model_filter in item.get('model', ''):
                                results.append(item)
                    else:
                        if model_filter is None or model_filter in data.get('model', ''):
                            results.append(data)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")

    return sorted(results, key=lambda x: x.get('concurrency', 0))

def find_optimal(results):
    """Find optimal configuration"""
    scores = []
    for r in results:
        throughput = r['throughput']['aggregate_tokens_per_sec']
        latency = r['latency']['p95_ms']
        score = throughput / (latency / 100)
        scores.append(score)

    return results[scores.index(max(scores))]

def main():
    parser = argparse.ArgumentParser(description='Extract benchmark results')
    parser.add_argument('--results-dir', type=str, default='results',
                       help='Directory containing result JSON files (default: results)')
    parser.add_argument('--model', type=str, default=None,
                       help='Filter results by model name (optional)')

    args = parser.parse_args()

    print("="*80)
    print("EXTRACTING BENCHMARK RESULTS")
    print("="*80)

    if args.model:
        print(f"\nFiltering by model: {args.model}")

    results = load_all_results(args.results_dir, args.model)

    if not results:
        print("\nNo results found! Run benchmarks first.")
        return

    print(f"\nFound {len(results)} benchmark results")
    print(f"Concurrency levels: {[r['concurrency'] for r in results]}")

    optimal = find_optimal(results)
    min_conc = results[0]
    max_conc = results[-1]

    # Calculate metrics
    throughput_improvement = (max_conc['throughput']['aggregate_tokens_per_sec'] /
                             min_conc['throughput']['aggregate_tokens_per_sec'])
    latency_increase = (max_conc['latency']['p95_ms'] / min_conc['latency']['p95_ms'])
    temp_increase = max_conc['gpu']['max_temp'] - min_conc['gpu']['mean_temp']
    p99_p50_ratio = optimal['latency']['p99_ms'] / optimal['latency']['p50_ms']

    print("\n" + "="*80)
    print("KEY VALUES")
    print("="*80)

    print(f"OPTIMAL CONCURRENCY: {optimal['concurrency']}")
    print(f"THROUGHPUT: {optimal['throughput']['aggregate_tokens_per_sec']:.1f} tokens/sec")
    print(f"P50 LATENCY: {optimal['latency']['p50_ms']:.1f}ms")
    print(f"P95 LATENCY: {optimal['latency']['p95_ms']:.1f}ms")
    print(f"P99 LATENCY: {optimal['latency']['p99_ms']:.1f}ms")
    print(f"MEAN GPU UTIL: {optimal['gpu']['mean_utilization']:.1f}%")
    print(f"MAX GPU UTIL: {optimal['gpu']['max_utilization']:.1f}%")
    print(f"VRAM USAGE: {optimal['gpu']['vram_used_gb']:.1f} GB")
    print(f"MEAN TEMP: {optimal['gpu']['mean_temp']:.1f}°C")
    print(f"MAX TEMP: {optimal['gpu']['max_temp']:.1f}°C")
    print(f"MAX CONCURRENCY: {max_conc['concurrency']}")
    print(f"THROUGHPUT IMPROVEMENT: {throughput_improvement:.2f}x")
    print(f"LATENCY INCREASE: {latency_increase:.2f}x")
    print(f"TEMP INCREASE: +{temp_increase:.1f}°C")
    print(f"P99/P50 RATIO: {p99_p50_ratio:.2f}x")

    print("\n" + "="*80)
    print("DETAILED COMPARISON TABLE")
    print("="*80)
    print("\n| Concurrency | Throughput | P50 | P95 | P99 | GPU% | VRAM | Temp |")
    print("|-------------|------------|-----|-----|-----|------|------|------|")

    for r in results:
        print(f"| {r['concurrency']:11d} | "
              f"{r['throughput']['aggregate_tokens_per_sec']:10.1f} | "
              f"{r['latency']['p50_ms']:3.0f} | "
              f"{r['latency']['p95_ms']:3.0f} | "
              f"{r['latency']['p99_ms']:3.0f} | "
              f"{r['gpu']['mean_utilization']:4.0f} | "
              f"{r['gpu']['vram_used_gb']:4.1f} | "
              f"{r['gpu']['mean_temp']:4.0f} |")

    print("\n" + "="*80)
    print("FILES GENERATED BY THE BENCHMARK")
    print("="*80)
    print(f"\nFor the results directory you pointed at ({args.results_dir}):")
    print("  - benchmark_summary.csv  (open in Excel / Sheets)")
    print("  - README_SNIPPET.md      (copy-pastable markdown)")
    print("  - findings.md            (detailed text report, after analyze_results.py)")
    print("  - graphs/*.png           (after analyze_results.py)")
    print("\n")

if __name__ == "__main__":
    main()
