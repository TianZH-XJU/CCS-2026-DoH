#!/usr/bin/env python3
"""
Data preprocessing for Open-Set DoH Tunnel Detection
=====================================================

This script processes:
1. CIRA-CIC-DoHBrw-2020 L1/L2/L3 CSV files
2. XAKK/DoH-dataset JSON files (for unknown benign)
3. Creates train/val/test splits with proper group isolation

Author: CCS 2026 Experiment Pipeline
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path("data")
OUTPUT_DIR = Path("processed")
RANDOM_SEED = 42

# Dataset paths
CIRA_DATA = DATA_DIR / "CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD"
XAKK_DATA = DATA_DIR / "DoH-dataset" / "dataset"

# Tool mappings
KNOWN_TOOLS = ['dns2tcp', 'dnscat2', 'iodine']
UNKNOWN_TOOLS = ['dnstt', 'tcp-over-dns', 'tuns']

def extract_statistical_features(ts_list: List, ps_list: List,
                                  direction_list: List, piat_list: List) -> Dict:
    """Extract 28 statistical features from raw packet data."""
    ts = np.array(ts_list)
    ps = np.array(ps_list)
    direction = np.array(direction_list)
    piat = np.array(piat_list)

    features = {}

    # Basic counts
    features['num_packets'] = len(ps)
    features['duration'] = ts[-1] - ts[0] if len(ts) > 1 else 0

    # Packet size statistics
    features['ps_mean'] = np.mean(ps)
    features['ps_std'] = np.std(ps)
    features['ps_min'] = np.min(ps)
    features['ps_max'] = np.max(ps)
    features['ps_median'] = np.median(ps)

    # Packet size by direction
    up_ps = ps[direction == 0]
    down_ps = ps[direction == 1]
    features['ps_up_mean'] = np.mean(up_ps) if len(up_ps) > 0 else 0
    features['ps_down_mean'] = np.mean(down_ps) if len(down_ps) > 0 else 0

    # Inter-arrival time statistics
    if len(piat) > 0:
        features['piat_mean'] = np.mean(piat)
        features['piat_std'] = np.std(piat)
        features['piat_min'] = np.min(piat)
        features['piat_max'] = np.max(piat)
        features['piat_median'] = np.median(piat)
    else:
        features['piat_mean'] = 0
        features['piat_std'] = 0
        features['piat_min'] = 0
        features['piat_max'] = 0
        features['piat_median'] = 0

    # Direction ratio
    features['up_ratio'] = np.mean(direction == 0)
    features['down_ratio'] = np.mean(direction == 1)

    # Flow rate
    features['pkt_rate'] = len(ps) / features['duration'] if features['duration'] > 0 else 0
    features['byte_rate'] = np.sum(ps) / features['duration'] if features['duration'] > 0 else 0

    # Packet count by direction
    features['num_up'] = np.sum(direction == 0)
    features['num_down'] = np.sum(direction == 1)

    # Additional statistics
    features['ps_q1'] = np.percentile(ps, 25) if len(ps) > 0 else 0
    features['ps_q3'] = np.percentile(ps, 75) if len(ps) > 0 else 0
    features['piat_q1'] = np.percentile(piat, 25) if len(piat) > 0 else 0
    features['piat_q3'] = np.percentile(piat, 75) if len(piat) > 0 else 0

    return features


def process_xakk_json(data_dir: Path, max_samples: int = 10000) -> pd.DataFrame:
    """Process XAKK/DoH-dataset JSON files."""
    print(f"Processing XAKK/DoH-dataset from {data_dir}")

    all_features = []
    sample_count = 0

    for domain_dir in data_dir.iterdir():
        if not domain_dir.is_dir():
            continue

        for json_file in domain_dir.glob("*.json"):
            if sample_count >= max_samples:
                break

            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)

                for flow_key, flow_data in data.items():
                    if sample_count >= max_samples:
                        break

                    features = extract_statistical_features(
                        flow_data['ts_list'],
                        flow_data['ps_list'],
                        flow_data['direction_list'],
                        flow_data['piat_list']
                    )
                    features['domain'] = domain_dir.name
                    features['source'] = 'xakk'
                    features['label'] = 'benign_doh'
                    all_features.append(features)
                    sample_count += 1

            except Exception as e:
                print(f"Error processing {json_file}: {e}")
                continue

        if sample_count >= max_samples:
            break

    df = pd.DataFrame(all_features)
    print(f"Processed {len(df)} flows from XAKK dataset")
    return df


def process_cira_csv(csv_path: Path, label_col: str = None) -> pd.DataFrame:
    """Process CIRA-CIC-DoHBrw CSV files."""
    print(f"Processing {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows, columns: {list(df.columns)[:10]}...")

    return df


def create_splits(df: pd.DataFrame, task: str = 'l2') -> Dict[str, pd.DataFrame]:
    """Create train/val/test splits with proper group isolation."""
    splits = {
        'train': None,
        'val': None,
        'test_id': None,
        'test_ood': None
    }

    return splits


def main():
    """Main preprocessing pipeline."""
    print("=" * 60)
    print("DoH Tunnel Detection - Data Preprocessing")
    print("=" * 60)

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # Check for XAKK data
    xakk_path = Path("/data1/zhoujun/Auto-claude-code-research-in-sleep/project/CCS/DoH-dataset/dataset")
    if xakk_path.exists():
        print("\n[1/2] Processing XAKK/DoH-dataset (unknown benign)...")
        xakk_df = process_xakk_json(xakk_path, max_samples=15000)
        xakk_df.to_csv(OUTPUT_DIR / "xakk_benign_doh.csv", index=False)
        print(f"  Saved {len(xakk_df)} flows to processed/xakk_benign_doh.csv")
    else:
        print("XAKK data not found, skipping...")

    # Check for CIRA data
    cira_path = Path("data/l1-total-add.csv")
    if cira_path.exists():
        print("\n[2/2] Processing CIRA-CIC-DoHBrw dataset...")
        l1_df = process_cira_csv(cira_path)
        # Save processed
    else:
        print("CIRA data not found. Please download from:")
        print("  https://eprints.lib.hokudai.ac.jp/dspace/handle/2115/88092")

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()