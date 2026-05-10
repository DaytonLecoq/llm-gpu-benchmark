"""
Analyze vLLM benchmark results and generate graphs
"""

import argparse
import json
import os
import glob
from typing import List, Dict
import matplotlib.pyplot as plt
import numpy as np

class ResultsAnalyzer:
    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir
        self.results = []
        
    def load_results(self, pattern: str = '*.json'):
        """Load all JSON result files matching pattern"""
        search_pattern = os.path.join(self.results_dir, pattern)
        files = glob.glob(search_pattern)
        
        print(f"Found {len(files)} result files")
        
        for filepath in files:
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    # Handle both single result and list of results
                    if isinstance(data, list):
                        self.results.extend(data)
                    else:
                        self.results.append(data)
                print(f"Loaded: {os.path.basename(filepath)}")
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
        
        print(f"\nTotal results loaded: {len(self.results)}")
        return self.results
    
    def filter_by_model(self, model_name: str):
        """Filter results by model name"""
        return [r for r in self.results if model_name in r.get('model', '')]
    
    def sort_by_concurrency(self, results: List[Dict]):
        """Sort results by concurrency level"""
        return sorted(results, key=lambda x: x.get('concurrency', 0))
    
    def generate_concurrency_graphs(self, model_name: str = None):
        """Generate graphs comparing metrics across concurrency levels"""
        
        # Filter results
        if model_name:
            results = self.filter_by_model(model_name)
        else:
            results = self.results
        
        # Filter only results with concurrency
        results = [r for r in results if 'concurrency' in r]
        
        if not results:
            print("No results with concurrency found!")
            return
        
        results = self.sort_by_concurrency(results)
        
        # Extract data
        concurrency_levels = [r['concurrency'] for r in results]
        aggregate_throughputs = [r['throughput']['aggregate_tokens_per_sec'] for r in results]
        latency_means = [r['latency']['mean_ms'] for r in results]
        latency_p50s = [r['latency']['p50_ms'] for r in results]
        latency_p95s = [r['latency']['p95_ms'] for r in results]
        latency_p99s = [r['latency']['p99_ms'] for r in results]
        gpu_utils_mean = [r['gpu']['mean_utilization'] for r in results]
        gpu_utils_max = [r['gpu']['max_utilization'] for r in results]
        vram_usages = [r['gpu']['vram_used_gb'] for r in results]
        gpu_temps_mean = [r['gpu']['mean_temp'] for r in results]
        gpu_temps_max = [r['gpu']['max_temp'] for r in results]
        
        # Create output directory
        graphs_dir = os.path.join(self.results_dir, 'graphs')
        os.makedirs(graphs_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        
        # Graph 1: Aggregate Throughput vs Concurrency
        plt.figure(figsize=(10, 6))
        plt.plot(concurrency_levels, aggregate_throughputs, marker='o', linewidth=2, markersize=8, color='#2ecc71')
        plt.xlabel('Concurrency Level', fontsize=12)
        plt.ylabel('Aggregate Throughput (tokens/sec)', fontsize=12)
        plt.title('Aggregate Throughput vs Concurrency', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(concurrency_levels)
        
        # Add value labels
        for x, y in zip(concurrency_levels, aggregate_throughputs):
            plt.annotate(f'{y:.1f}', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'throughput_vs_concurrency.png'), dpi=300)
        print(f"Saved: throughput_vs_concurrency.png")
        plt.close()
        
        # Graph 2: Latency vs Concurrency (with percentiles)
        plt.figure(figsize=(10, 6))
        plt.plot(concurrency_levels, latency_means, marker='o', linewidth=2, markersize=8, 
                label='Mean', color='#3498db')
        plt.plot(concurrency_levels, latency_p50s, marker='s', linewidth=2, markersize=8, 
                label='P50', color='#1abc9c')
        plt.plot(concurrency_levels, latency_p95s, marker='^', linewidth=2, markersize=8, 
                label='P95', color='#e74c3c')
        plt.plot(concurrency_levels, latency_p99s, marker='d', linewidth=2, markersize=8, 
                label='P99', color='#9b59b6')
        plt.xlabel('Concurrency Level', fontsize=12)
        plt.ylabel('Latency (ms)', fontsize=12)
        plt.title('Latency vs Concurrency', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(concurrency_levels)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'latency_vs_concurrency.png'), dpi=300)
        print(f"Saved: latency_vs_concurrency.png")
        plt.close()
        
        # Graph 3: GPU Utilization vs Concurrency (mean and max)
        plt.figure(figsize=(10, 6))
        plt.plot(concurrency_levels, gpu_utils_mean, marker='o', linewidth=2, markersize=8, 
                label='Mean', color='#f39c12')
        plt.plot(concurrency_levels, gpu_utils_max, marker='s', linewidth=2, markersize=8, 
                label='Max', color='#e67e22')
        plt.xlabel('Concurrency Level', fontsize=12)
        plt.ylabel('GPU Utilization (%)', fontsize=12)
        plt.title('GPU Utilization vs Concurrency', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(concurrency_levels)
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'gpu_utilization_vs_concurrency.png'), dpi=300)
        print(f"Saved: gpu_utilization_vs_concurrency.png")
        plt.close()
        
        # Graph 4: VRAM Usage vs Concurrency
        plt.figure(figsize=(10, 6))
        plt.plot(concurrency_levels, vram_usages, marker='o', linewidth=2, markersize=8, color='#e67e22')
        plt.xlabel('Concurrency Level', fontsize=12)
        plt.ylabel('VRAM Usage (GB)', fontsize=12)
        plt.title('VRAM Usage vs Concurrency', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(concurrency_levels)
        
        # Add value labels
        for x, y in zip(concurrency_levels, vram_usages):
            plt.annotate(f'{y:.1f}GB', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'vram_usage_vs_concurrency.png'), dpi=300)
        print(f"Saved: vram_usage_vs_concurrency.png")
        plt.close()
        
        # Graph 5: GPU Temperature vs Concurrency (mean and max)
        plt.figure(figsize=(10, 6))
        plt.plot(concurrency_levels, gpu_temps_mean, marker='o', linewidth=2, markersize=8, 
                label='Mean', color='#e74c3c')
        plt.plot(concurrency_levels, gpu_temps_max, marker='s', linewidth=2, markersize=8, 
                label='Max', color='#c0392b')
        plt.xlabel('Concurrency Level', fontsize=12)
        plt.ylabel('GPU Temperature (°C)', fontsize=12)
        plt.title('GPU Temperature vs Concurrency', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(concurrency_levels)
        
        # Add heuristic warning zones
        plt.axhline(y=80, color='orange', linestyle='--', alpha=0.5, label='Heuristic Caution (80°C)')
        plt.axhline(y=85, color='red', linestyle='--', alpha=0.5, label='Heuristic Warning (85°C)')
        plt.legend(fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'gpu_temp_vs_concurrency.png'), dpi=300)
        print(f"Saved: gpu_temp_vs_concurrency.png")
        plt.close()
        
        # Graph 6: Combined Efficiency View (Throughput vs Latency)
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(latency_p95s, aggregate_throughputs, c=concurrency_levels, s=200, 
                             cmap='viridis', alpha=0.7, edgecolors='black', linewidth=1.5)
        
        # Add concurrency labels
        for i, conc in enumerate(concurrency_levels):
            plt.annotate(f'C{conc}', (latency_p95s[i], aggregate_throughputs[i]), 
                        ha='center', va='center', fontsize=9, fontweight='bold')
        
        plt.xlabel('P95 Latency (ms)', fontsize=12)
        plt.ylabel('Aggregate Throughput (tokens/sec)', fontsize=12)
        plt.title('Throughput vs Latency Tradeoff', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, label='Concurrency Level')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'throughput_vs_latency_tradeoff.png'), dpi=300)
        print(f"Saved: throughput_vs_latency_tradeoff.png")
        plt.close()
        
        print(f"\nAll graphs saved to: {graphs_dir}/")
    
    def generate_summary_report(self, model_name: str = None):
        """Generate a text summary report"""
        
        # Filter results
        if model_name:
            results = self.filter_by_model(model_name)
        else:
            results = self.results
        
        results = [r for r in results if 'concurrency' in r]
        
        if not results:
            print("No results with concurrency found!")
            return
        
        results = self.sort_by_concurrency(results)
        
        # Find optimal concurrency (best throughput/latency balance)
        # Score = aggregate_throughput / (latency_p95 / 100)  - higher is better
        scores = []
        for r in results:
            throughput = r['throughput']['aggregate_tokens_per_sec']
            latency = r['latency']['p95_ms']
            score = throughput / (latency / 100)
            scores.append(score)
        
        optimal_idx = scores.index(max(scores))
        optimal_result = results[optimal_idx]
        
        # Generate report
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("VLLM BENCHMARK SUMMARY REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")
        report_lines.append(f"Model: {results[0]['model']}")
        report_lines.append(f"Concurrency levels tested: {[r['concurrency'] for r in results]}")
        report_lines.append(f"Requests per test: {results[0]['num_requests']}")
        report_lines.append("")
        report_lines.append("-" * 80)
        report_lines.append("OPTIMAL CONFIGURATION")
        report_lines.append("-" * 80)
        report_lines.append(f"Concurrency: {optimal_result['concurrency']}")
        report_lines.append(f"Aggregate Throughput: {optimal_result['throughput']['aggregate_tokens_per_sec']:.1f} tokens/sec")
        report_lines.append(f"Latency (P50): {optimal_result['latency']['p50_ms']:.1f} ms")
        report_lines.append(f"Latency (P95): {optimal_result['latency']['p95_ms']:.1f} ms")
        report_lines.append(f"GPU Utilization (mean): {optimal_result['gpu']['mean_utilization']:.1f}%")
        report_lines.append(f"GPU Utilization (max): {optimal_result['gpu']['max_utilization']:.1f}%")
        report_lines.append(f"VRAM Usage: {optimal_result['gpu']['vram_used_gb']:.1f} GB")
        report_lines.append(f"GPU Temperature (mean): {optimal_result['gpu']['mean_temp']:.1f}°C")
        report_lines.append(f"GPU Temperature (max): {optimal_result['gpu']['max_temp']:.1f}°C")
        report_lines.append("")
        report_lines.append("-" * 80)
        report_lines.append("DETAILED RESULTS BY CONCURRENCY LEVEL")
        report_lines.append("-" * 80)
        report_lines.append("")
        
        for r in results:
            report_lines.append(f"Concurrency: {r['concurrency']}")
            report_lines.append(f"  Aggregate Throughput: {r['throughput']['aggregate_tokens_per_sec']:.1f} tokens/sec")
            report_lines.append(f"  Latency (mean):       {r['latency']['mean_ms']:.1f} ms")
            report_lines.append(f"  Latency (P50):        {r['latency']['p50_ms']:.1f} ms")
            report_lines.append(f"  Latency (P95):        {r['latency']['p95_ms']:.1f} ms")
            report_lines.append(f"  Latency (P99):        {r['latency']['p99_ms']:.1f} ms")
            report_lines.append(f"  GPU Util (mean):      {r['gpu']['mean_utilization']:.1f}%")
            report_lines.append(f"  GPU Util (max):       {r['gpu']['max_utilization']:.1f}%")
            report_lines.append(f"  VRAM:                 {r['gpu']['vram_used_gb']:.1f} GB")
            report_lines.append(f"  Temp (mean):          {r['gpu']['mean_temp']:.1f}°C")
            report_lines.append(f"  Temp (max):           {r['gpu']['max_temp']:.1f}°C")
            report_lines.append("")
        
        report_lines.append("-" * 80)
        report_lines.append("KEY INSIGHTS")
        report_lines.append("-" * 80)
        
        # Calculate improvements
        min_conc = results[0]
        max_conc = results[-1]
        throughput_improvement = (max_conc['throughput']['aggregate_tokens_per_sec'] / 
                                 min_conc['throughput']['aggregate_tokens_per_sec'])
        latency_increase = (max_conc['latency']['p95_ms'] / min_conc['latency']['p95_ms'])
        
        report_lines.append(f"• Throughput improvement (concurrency {max_conc['concurrency']} vs {min_conc['concurrency']}): {throughput_improvement:.2f}x")
        report_lines.append(f"• Latency increase (concurrency {max_conc['concurrency']} vs {min_conc['concurrency']}): {latency_increase:.2f}x")
        report_lines.append(f"• Optimal concurrency for throughput/latency balance: {optimal_result['concurrency']}")
        
        # Thermal analysis
        max_temp = max(r['gpu']['max_temp'] for r in results)
        if max_temp >= 85:
            report_lines.append(f"⚠ WARNING: GPU reached {max_temp:.1f}°C - may indicate higher throttling risk depending on fan curve/power limits")
        elif max_temp >= 80:
            report_lines.append(f"⚠ CAUTION: GPU reached {max_temp:.1f}°C - heuristic caution threshold (actual throttling depends on GPU config)")
        else:
            report_lines.append(f"✓ Thermal headroom: Max temp {max_temp:.1f}°C (safe)")

        # Additional summary stats
        temp_increase = max_conc['gpu']['max_temp'] - min_conc['gpu']['mean_temp']
        report_lines.append(f"• Temperature rise from concurrency {min_conc['concurrency']} to {max_conc['concurrency']}: +{temp_increase:.1f}°C")
        report_lines.append(f"• VRAM at concurrency {max_conc['concurrency']}: {max_conc['gpu']['vram_used_gb']:.1f} GB")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        
        report_text = "\n".join(report_lines)
        
        # Print to console
        print("\n" + report_text)
        
        # Save to file inside results directory
        report_path = os.path.join(self.results_dir, 'findings.md')
        
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze vLLM benchmark results')
    parser.add_argument('--model', type=str, default=None,
                       help='Filter results by model name')
    parser.add_argument('--results-dir', type=str, default='results',
                       help='Directory containing result JSON files')
    parser.add_argument('--pattern', type=str, default='*.json',
                       help='File pattern to match')
    
    args = parser.parse_args()
    
    analyzer = ResultsAnalyzer(args.results_dir)
    analyzer.load_results(args.pattern)
    
    if not analyzer.results:
        print("No results found!")
        return
    
    print("\nGenerating graphs...")
    analyzer.generate_concurrency_graphs(args.model)
    
    print("\nGenerating summary report...")
    analyzer.generate_summary_report(args.model)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print(f"1. Check {args.results_dir}/graphs/ for visualizations")
    print(f"2. Read {args.results_dir}/findings.md for detailed analysis")
    print("3. Add graphs to your project README")
    print("4. Update resume with quantitative results")


if __name__ == "__main__":
    main()
