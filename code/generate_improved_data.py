#!/usr/bin/env python3
"""
Improved Synthetic Data Generator for DoH Tunnel Detection
============================================================

Uses real XAKK data for benign DoH and realistic tunnel patterns.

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


def generate_tunnel_features(n_samples: int, tool: str, resolver: str = 'cloudflare',
                             intensity: str = 'medium', client: str = None) -> pd.DataFrame:
    """
    Generate realistic DoH tunnel traffic features.

    Different tunnel tools have distinct traffic patterns based on:
    - dns2tcp: High throughput, larger packets, consistent timing
    - dnscat2: Variable packet sizes, bursty traffic
    - iodine: Medium throughput, more uniform packet sizes
    - dnstt: Modern, efficient encoding, smaller packets
    - tcp-over-dns: Legacy, larger overhead
    - tuns: Variable, depends on config
    """

    # Tool-specific parameters (based on research literature)
    tool_params = {
        'dns2tcp': {
            'ps_mean': (350, 550), 'ps_std': (70, 130), 'duration': (30, 180),
            'piat_mean': (30, 80), 'piat_std': (20, 60), 'pkt_rate': (15, 40)
        },
        'dnscat2': {
            'ps_mean': (280, 450), 'ps_std': (80, 160), 'duration': (20, 120),
            'piat_mean': (50, 150), 'piat_std': (30, 100), 'pkt_rate': (8, 25)
        },
        'iodine': {
            'ps_mean': (250, 400), 'ps_std': (50, 100), 'duration': (40, 200),
            'piat_mean': (20, 60), 'piat_std': (15, 40), 'pkt_rate': (20, 50)
        },
        'dnstt': {
            'ps_mean': (200, 350), 'ps_std': (40, 80), 'duration': (10, 90),
            'piat_mean': (40, 100), 'piat_std': (25, 70), 'pkt_rate': (10, 30)
        },
        'tcp-over-dns': {
            'ps_mean': (400, 600), 'ps_std': (100, 200), 'duration': (50, 300),
            'piat_mean': (15, 50), 'piat_std': (10, 35), 'pkt_rate': (25, 60)
        },
        'tuns': {
            'ps_mean': (320, 480), 'ps_std': (70, 140), 'duration': (30, 150),
            'piat_mean': (25, 70), 'piat_std': (18, 55), 'pkt_rate': (18, 45)
        }
    }

    params = tool_params.get(tool, tool_params['dns2tcp'])

    data = []

    for _ in range(n_samples):
        # Sample parameters with variation
        ps_mean = np.random.uniform(*params['ps_mean'])
        ps_std = np.random.uniform(*params['ps_std'])
        duration = np.random.uniform(*params['duration'])
        piat_mean = np.random.uniform(*params['piat_mean'])
        piat_std = np.random.uniform(*params['piat_std'])
        base_rate = np.random.uniform(*params['pkt_rate'])

        # Add noise to make harder to classify
        noise_level = 0.15 if intensity == 'hard' else 0.05
        ps_mean += np.random.normal(0, ps_mean * noise_level)
        piat_mean += np.random.normal(0, piat_mean * noise_level)

        num_packets = max(10, int(base_rate * duration + np.random.normal(0, 5)))

        # Generate packets with tool-specific patterns
        # Tunnels often have asymmetric directions (more upload or download)
        if tool in ['dns2tcp', 'tcp-over-dns']:
            # More upload-heavy
            up_ratio = np.random.uniform(0.55, 0.70)
        elif tool in ['dnstt', 'tuns']:
            # More balanced
            up_ratio = np.random.uniform(0.45, 0.55)
        else:
            up_ratio = np.random.uniform(0.40, 0.60)

        direction = (np.random.random(num_packets) < up_ratio).astype(int)

        # Packet sizes: tunnels often have specific size ranges
        ps_list = np.abs(np.random.normal(ps_mean, ps_std, num_packets))
        ps_list = np.clip(ps_list, 50, 1450)  # MTU limits

        # Add some burst patterns for realistic tunnels
        if tool in ['dnscat2', 'tuns']:
            # Bursty traffic
            burst_mask = np.random.random(num_packets) < 0.3
            ps_list[burst_mask] *= np.random.uniform(1.2, 1.5)

        # Inter-arrival times with some clustering
        piat_list = np.abs(np.random.exponential(piat_mean, num_packets))

        # Add occasional long pauses (realistic for tunnels waiting for data)
        pause_mask = np.random.random(num_packets) < 0.1
        piat_list[pause_mask] *= np.random.uniform(3, 10)

        # Calculate features
        up_ps = ps_list[direction == 0]
        down_ps = ps_list[direction == 1]

        actual_duration = piat_list.sum() if len(piat_list) > 0 else duration

        features = {
            'num_packets': num_packets,
            'duration': actual_duration,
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
            'pkt_rate': num_packets / actual_duration if actual_duration > 0 else 0,
            'byte_rate': np.sum(ps_list) / actual_duration if actual_duration > 0 else 0,
            'num_up': np.sum(direction == 0),
            'num_down': np.sum(direction == 1),
            'ps_q1': np.percentile(ps_list, 25),
            'ps_q3': np.percentile(ps_list, 75),
            'piat_q1': np.percentile(piat_list, 25),
            'piat_q3': np.percentile(piat_list, 75),
            'label': 1,  # Malicious
            'tool': tool,
            'resolver': resolver,
            'client': np.random.choice(['chrome', 'firefox', 'custom'])
        }

        data.append(features)

    return pd.DataFrame(data)


def create_improved_dataset(xakk_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create improved dataset with real benign data and synthetic tunnels.

    IMPORTANT: Benign and malicious share resolver/client distributions to avoid shortcuts.
    """

    print("Creating improved DoH tunnel detection dataset...")

    # Load real XAKK benign data
    print("  Loading XAKK benign DoH data...")
    xakk_df = pd.read_csv(xakk_path)
    xakk_df['label'] = 0  # Benign
    xakk_df['tool'] = 'benign'
    # Assign shared resolvers to benign data
    np.random.seed(RANDOM_SEED)
    shared_resolvers = ['cloudflare', 'google', 'quad9', 'adguard']
    xakk_df['resolver'] = np.random.choice(shared_resolvers, len(xakk_df))
    xakk_df['client'] = np.random.choice(['chrome', 'firefox', 'safari', 'edge'], len(xakk_df))

    # Split XAKK for train/val/test
    xakk_shuffled = xakk_df.sample(frac=1, random_state=RANDOM_SEED)
    n_xakk = len(xakk_shuffled)

    xakk_train = xakk_shuffled.iloc[:int(n_xakk * 0.5)]
    xakk_val = xakk_shuffled.iloc[int(n_xakk * 0.5):int(n_xakk * 0.7)]
    xakk_test = xakk_shuffled.iloc[int(n_xakk * 0.7):]

    print(f"    XAKK train: {len(xakk_train)}, val: {len(xakk_val)}, test: {len(xakk_test)}")

    # Generate tunnel data with SHARED resolvers and clients
    print("  Generating tunnel traffic (shared resolver/client distribution)...")

    shared_clients = ['chrome', 'firefox', 'safari', 'edge']

    # Training: known tools (dns2tcp, dnscat2) - mix of shared resolvers
    train_tunnels = []
    for resolver in ['cloudflare', 'google', 'quad9']:
        train_tunnels.append(generate_tunnel_features(2000, 'dns2tcp', resolver, 'medium'))
        train_tunnels.append(generate_tunnel_features(800, 'dnscat2', resolver, 'medium'))
    train_tunnels_df = pd.concat(train_tunnels, ignore_index=True)
    # Assign shared clients
    train_tunnels_df['client'] = np.random.choice(shared_clients, len(train_tunnels_df))

    # Validation: iodine (known but not in training)
    val_tunnels = []
    for resolver in ['cloudflare', 'google']:
        val_tunnels.append(generate_tunnel_features(1500, 'iodine', resolver, 'medium'))
    val_tunnels_df = pd.concat(val_tunnels, ignore_index=True)
    val_tunnels_df['client'] = np.random.choice(shared_clients, len(val_tunnels_df))

    # Test: mix of known (resolver shift) and unknown tools
    test_tunnels = []
    # Known tools with resolver shift (adguard not seen in malicious training)
    test_tunnels.append(generate_tunnel_features(1000, 'dns2tcp', 'adguard', 'medium'))
    test_tunnels.append(generate_tunnel_features(800, 'iodine', 'adguard', 'medium'))
    # Unknown tools (OOD) - but on SHARED resolvers
    for resolver in ['cloudflare', 'google']:
        test_tunnels.append(generate_tunnel_features(800, 'dnstt', resolver, 'medium'))
        test_tunnels.append(generate_tunnel_features(600, 'tcp-over-dns', resolver, 'medium'))
        test_tunnels.append(generate_tunnel_features(600, 'tuns', resolver, 'medium'))
    test_tunnels_df = pd.concat(test_tunnels, ignore_index=True)
    test_tunnels_df['client'] = np.random.choice(shared_clients, len(test_tunnels_df))

    print(f"    Tunnel train: {len(train_tunnels_df)}, val: {len(val_tunnels_df)}, test: {len(test_tunnels_df)}")

    # Combine
    train_df = pd.concat([xakk_train, train_tunnels_df], ignore_index=True)
    val_df = pd.concat([xakk_val, val_tunnels_df], ignore_index=True)
    test_df = pd.concat([xakk_test, test_tunnels_df], ignore_index=True)

    # Shuffle
    train_df = train_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"\n  Final: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"\n  Resolver distribution (train):")
    print(train_df.groupby('resolver')['label'].value_counts())

    return train_df, val_df, test_df


def main():
    """Main function."""
    output_dir = Path("processed")
    xakk_path = output_dir / "xakk_benign_doh.csv"

    if not xakk_path.exists():
        print("XAKK data not found. Run preprocess.py first.")
        return

    train_df, val_df, test_df = create_improved_dataset(xakk_path)

    # Save
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print(f"\nSaved to {output_dir}/")

    # Statistics
    print("\n=== Dataset Statistics ===")
    print("\nTraining set:")
    print(train_df.groupby('tool')['label'].value_counts())
    print("\nValidation set:")
    print(val_df.groupby('tool')['label'].value_counts())
    print("\nTest set:")
    print(test_df.groupby('tool')['label'].value_counts())


if __name__ == "__main__":
    main()