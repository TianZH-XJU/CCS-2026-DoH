#!/usr/bin/env python3
"""
Synthetic Data Generator for DoH Tunnel Detection
===================================================

Creates synthetic DoH traffic data for initial experiments.
Used when real dataset is not yet available.

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def generate_synthetic_doh_features(n_samples: int, label: str = 'benign',
                                     tool: str = None, resolver: str = None) -> pd.DataFrame:
    """
    Generate synthetic DoH traffic features.

    Different patterns for:
    - Benign DoH: smaller packets, regular timing
    - Malicious DoH (tunnel): larger packets, irregular timing, higher rates
    """
    data = []

    # Base parameters for different types
    if label == 'benign':
        # Benign DoH: normal DNS-over-HTTPS
        ps_mean_range = (200, 500)
        ps_std_range = (50, 150)
        piat_mean_range = (50, 200)
        piat_std_range = (20, 80)
        pkt_rate_range = (5, 20)
        duration_range = (1, 10)
    elif tool in ['dns2tcp', 'dnscat2', 'iodine']:
        # Known tunnel tools
        ps_mean_range = (400, 800)
        ps_std_range = (100, 300)
        piat_mean_range = (10, 100)
        piat_std_range = (5, 50)
        pkt_rate_range = (20, 100)
        duration_range = (5, 60)
    else:
        # Unknown tunnel tools (more aggressive)
        ps_mean_range = (500, 1000)
        ps_std_range = (150, 400)
        piat_mean_range = (5, 80)
        piat_std_range = (2, 40)
        pkt_rate_range = (30, 150)
        duration_range = (10, 120)

    for i in range(n_samples):
        # Random parameters within range
        ps_mean = np.random.uniform(*ps_mean_range)
        ps_std = np.random.uniform(*ps_std_range)
        piat_mean = np.random.uniform(*piat_mean_range)
        piat_std = np.random.uniform(*piat_std_range)
        pkt_rate = np.random.uniform(*pkt_rate_range)
        duration = np.random.uniform(*duration_range)

        num_packets = int(pkt_rate * duration)
        if num_packets < 5:
            num_packets = 5

        # Generate packet sizes
        ps_list = np.abs(np.random.normal(ps_mean, ps_std, num_packets))
        ps_list = np.clip(ps_list, 40, 1500)

        # Generate inter-arrival times
        piat_list = np.abs(np.random.exponential(piat_mean, num_packets))

        # Direction (roughly balanced for DoH)
        direction = np.random.binomial(1, 0.5, num_packets)

        # Features
        up_ps = ps_list[direction == 0]
        down_ps = ps_list[direction == 1]

        features = {
            'num_packets': num_packets,
            'duration': duration,
            'ps_mean': np.mean(ps_list),
            'ps_std': np.std(ps_list),
            'ps_min': np.min(ps_list),
            'ps_max': np.max(ps_list),
            'ps_median': np.median(ps_list),
            'ps_up_mean': np.mean(up_ps) if len(up_ps) > 0 else 0,
            'ps_down_mean': np.mean(down_ps) if len(down_ps) > 0 else 0,
            'piat_mean': np.mean(piat_list),
            'piat_std': np.std(piat_list),
            'piat_min': np.min(piat_list),
            'piat_max': np.max(piat_list),
            'piat_median': np.median(piat_list),
            'up_ratio': np.mean(direction == 0),
            'down_ratio': np.mean(direction == 1),
            'pkt_rate': num_packets / duration if duration > 0 else 0,
            'byte_rate': np.sum(ps_list) / duration if duration > 0 else 0,
            'num_up': np.sum(direction == 0),
            'num_down': np.sum(direction == 1),
            'ps_q1': np.percentile(ps_list, 25),
            'ps_q3': np.percentile(ps_list, 75),
            'piat_q1': np.percentile(piat_list, 25),
            'piat_q3': np.percentile(piat_list, 75),
            'label': 1 if label == 'malicious' else 0,
            'tool': tool if tool else 'benign',
            'resolver': resolver if resolver else 'unknown',
            'client': np.random.choice(['chrome', 'firefox', 'safari'])
        }

        data.append(features)

    return pd.DataFrame(data)


def create_synthetic_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create full synthetic dataset with train/val/test splits."""

    print("Generating synthetic DoH tunnel detection dataset...")

    # Training data (known tools) - reduced size
    train_dfs = []

    # Benign DoH
    train_dfs.append(generate_synthetic_doh_features(10000, 'benign', resolver='cloudflare'))

    # Known malicious tools
    train_dfs.append(generate_synthetic_doh_features(8000, 'malicious', 'dns2tcp', 'cloudflare'))
    train_dfs.append(generate_synthetic_doh_features(3000, 'malicious', 'dnscat2', 'cloudflare'))

    train_df = pd.concat(train_dfs, ignore_index=True)

    # Validation data (iodine)
    val_dfs = []
    val_dfs.append(generate_synthetic_doh_features(2000, 'benign', resolver='google'))
    val_dfs.append(generate_synthetic_doh_features(3000, 'malicious', 'iodine', 'google'))
    val_df = pd.concat(val_dfs, ignore_index=True)

    # Test data (ID + OOD) - reduced size
    test_dfs = []

    # ID test (known tools, different resolver)
    test_dfs.append(generate_synthetic_doh_features(2000, 'benign', resolver='quad9'))
    test_dfs.append(generate_synthetic_doh_features(2000, 'malicious', 'dns2tcp', 'quad9'))

    # Resolver shift (adguard - unseen resolver)
    test_dfs.append(generate_synthetic_doh_features(1000, 'benign', resolver='adguard'))
    test_dfs.append(generate_synthetic_doh_features(1000, 'malicious', 'dns2tcp', 'adguard'))

    # Unknown tools (OOD)
    test_dfs.append(generate_synthetic_doh_features(2000, 'malicious', 'dnstt', 'cloudflare'))
    test_dfs.append(generate_synthetic_doh_features(2000, 'malicious', 'tcp-over-dns', 'cloudflare'))
    test_dfs.append(generate_synthetic_doh_features(2000, 'malicious', 'tuns', 'cloudflare'))

    test_df = pd.concat(test_dfs, ignore_index=True)

    print(f"  Train: {len(train_df)} samples")
    print(f"  Val: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")

    return train_df, val_df, test_df


def main():
    """Main function."""
    output_dir = Path("processed")
    output_dir.mkdir(exist_ok=True, parents=True)

    train_df, val_df, test_df = create_synthetic_dataset()

    # Save to CSV
    train_df.to_csv(output_dir / "synthetic_train.csv", index=False)
    val_df.to_csv(output_dir / "synthetic_val.csv", index=False)
    test_df.to_csv(output_dir / "synthetic_test.csv", index=False)

    print(f"\nSaved synthetic datasets to {output_dir}/")

    # Print statistics
    print("\n=== Dataset Statistics ===")
    print("\nTraining set:")
    print(train_df['label'].value_counts())
    print("\nValidation set:")
    print(val_df['label'].value_counts())
    print("\nTest set by tool:")
    print(test_df.groupby('tool')['label'].value_counts())


if __name__ == "__main__":
    main()