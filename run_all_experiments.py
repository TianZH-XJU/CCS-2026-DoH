#!/usr/bin/env python3
"""
Main experiment runner for CCS 2026 paper reproduction.

This script runs the complete experimental pipeline:
1. Data preprocessing
2. Baseline training (20 seeds)
3. Mitigation method comparison
4. Per-family analysis
5. Energy inversion detection
6. Figure generation

Usage:
    python run_all_experiments.py [--n_seeds N] [--output_dir DIR]
"""

import os
import sys
import json
import argparse
import subprocess
from datetime import datetime


def run_command(cmd, description):
    """Run a shell command and log output."""
    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {description}")
    print(f"Command: {cmd}")
    print('='*60)

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"ERROR: {result.stderr}")
        return False

    print(result.stdout)
    return True


def main():
    parser = argparse.ArgumentParser(description='Run all experiments')
    parser.add_argument('--n_seeds', type=int, default=20,
                        help='Number of random seeds (default: 20)')
    parser.add_argument('--output_dir', type=str, default='results/',
                        help='Output directory for results')
    parser.add_argument('--skip_preprocess', action='store_true',
                        help='Skip data preprocessing (use existing data)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Save experiment config
    config = {
        'n_seeds': args.n_seeds,
        'output_dir': args.output_dir,
        'timestamp': datetime.now().isoformat()
    }
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print("=" * 60)
    print("ENERGY INVERSION EXPERIMENT PIPELINE")
    print("=" * 60)
    print(f"Seeds: {args.n_seeds}")
    print(f"Output: {args.output_dir}")

    steps = [
        # Step 1: Preprocess data
        (f"python code/preprocess.py --output processed/",
         "Step 1: Data Preprocessing") if not args.skip_preprocess else None,

        # Step 2: Train baselines
        (f"python code/train_baselines.py --seeds {args.n_seeds} --output {args.output_dir}/baselines.json",
         "Step 2: Training Baseline Models"),

        # Step 3: Run mitigation comparison
        (f"python code/run_mitigation_comparison.py --seeds {args.n_seeds} --output {args.output_dir}/mitigation.json",
         "Step 3: Mitigation Method Comparison"),

        # Step 4: Per-family analysis
        (f"python code/per_family_mitigation.py --seeds {args.n_seeds} --output {args.output_dir}/per_family.json",
         "Step 4: Per-Family Analysis"),

        # Step 5: Energy inversion analysis
        (f"python code/energy_inversion_analysis.py --results {args.output_dir} --output {args.output_dir}/inversion_analysis.json",
         "Step 5: Energy Inversion Analysis"),

        # Step 6: Generate figures
        (f"python code/generate_figures.py --results {args.output_dir} --output figures/",
         "Step 6: Figure Generation"),
    ]

    steps = [s for s in steps if s is not None]

    completed = 0
    for cmd, desc in steps:
        if run_command(cmd, desc):
            completed += 1
        else:
            print(f"\nWARNING: Step failed, continuing...")

    print("\n" + "=" * 60)
    print(f"EXPERIMENT COMPLETE: {completed}/{len(steps)} steps successful")
    print("=" * 60)

    # Summary
    summary_file = os.path.join(args.output_dir, 'summary.json')
    summary = {
        'completed_steps': completed,
        'total_steps': len(steps),
        'timestamp': datetime.now().isoformat()
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {args.output_dir}")
    print(f"Summary: {summary_file}")


if __name__ == '__main__':
    main()