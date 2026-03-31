#!/usr/bin/env python3
"""
Process Real CIRA-CIC-DoHBrw Dataset
=====================================

Convert real DoH tunnel data to our feature format.

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Real data feature columns (from L3 CSV)
REAL_FEATURE_COLS = [
    'Duration',
    'FlowBytesSent', 'FlowSentRate', 'FlowBytesReceived', 'FlowReceivedRate',
    'PacketLengthVariance', 'PacketLengthStandardDeviation', 'PacketLengthMean',
    'PacketLengthMedian', 'PacketLengthMode', 'PacketLengthSkewFromMedian',
    'PacketLengthSkewFromMode', 'PacketLengthCoefficientofVariation',
    'PacketTimeVariance', 'PacketTimeStandardDeviation', 'PacketTimeMean',
    'PacketTimeMedian', 'PacketTimeMode', 'PacketTimeSkewFromMedian',
    'PacketTimeSkewFromMode', 'PacketTimeCoefficientofVariation',
    'ResponseTimeTimeVariance', 'ResponseTimeTimeStandardDeviation',
    'ResponseTimeTimeMean', 'ResponseTimeTimeMedian', 'ResponseTimeTimeMode',
    'ResponseTimeTimeSkewFromMedian', 'ResponseTimeTimeSkewFromMode',
    'ResponseTimeTimeCoefficientofVariation'
]

# Our synthetic features (mapping)
SYNTHETIC_FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


def process_real_data():
    """Process real DoHBrw L3 data."""
    print("=" * 60)
    print("Processing Real CIRA-CIC-DoHBrw L3 Data")
    print("=" * 60)

    BASE_DIR = Path('/data1/zhoujun/Auto-claude-code-research-in-sleep/project/CCS')

    # Load L3 data (has tool labels)
    print("\nLoading L3 data...")
    l3_df = pd.read_csv(BASE_DIR / 'data/l3-total-add.csv')
    print(f"  Loaded {len(l3_df)} samples")

    # Extract features
    print("\nExtracting features...")
    # Use available features from real data
    # Map: Duration -> duration
    # PacketLength statistics -> packet size statistics
    # PacketTime statistics -> inter-arrival time statistics

    # Create feature DataFrame
    features_df = pd.DataFrame()

    # Duration (seconds)
    features_df['duration'] = l3_df['Duration'].astype(float)

    # Packet size statistics
    features_df['ps_mean'] = l3_df['PacketLengthMean']
    features_df['ps_std'] = l3_df['PacketLengthStandardDeviation']
    features_df['ps_min'] = l3_df['PacketLengthMedian'] - 2 * l3_df['PacketLengthStandardDeviation']  # Approximate
    features_df['ps_max'] = l3_df['PacketLengthMedian'] + 2 * l3_df['PacketLengthStandardDeviation']
    features_df['ps_median'] = l3_df['PacketLengthMedian']

    # Packet inter-arrival time statistics
    features_df['piat_mean'] = l3_df['PacketTimeMean']
    features_df['piat_std'] = l3_df['PacketTimeStandardDeviation']
    features_df['piat_min'] = l3_df['PacketTimeMedian'] - 2 * l3_df['PacketTimeStandardDeviation']
    features_df['piat_max'] = l3_df['PacketTimeMedian'] + 2 * l3_df['PacketTimeStandardDeviation']
    features_df['piat_median'] = l3_df['PacketTimeMedian']

    # Flow statistics
    features_df['byte_rate'] = (l3_df['FlowBytesSent'] + l3_df['FlowBytesReceived']) / l3_df['Duration']
    features_df['pkt_rate'] = features_df['byte_rate'] / features_df['ps_mean']

    # Derived features
    features_df['num_packets'] = features_df['pkt_rate'] * features_df['duration']
    features_df['num_up'] = l3_df['FlowBytesSent'] / features_df['ps_mean']  # Approximate
    features_df['num_down'] = l3_df['FlowBytesReceived'] / features_df['ps_mean']
    features_df['up_ratio'] = l3_df['FlowBytesSent'] / (l3_df['FlowBytesSent'] + l3_df['FlowBytesReceived'])
    features_df['down_ratio'] = l3_df['FlowBytesReceived'] / (l3_df['FlowBytesSent'] + l3_df['FlowBytesReceived'])
    features_df['ps_up_mean'] = l3_df['FlowBytesSent'] / features_df['num_up']
    features_df['ps_down_mean'] = l3_df['FlowBytesReceived'] / features_df['num_down']

    # Quartile approximations
    features_df['ps_q1'] = features_df['ps_median'] - 0.6745 * features_df['ps_std']
    features_df['ps_q3'] = features_df['ps_median'] + 0.6745 * features_df['ps_std']
    features_df['piat_q1'] = features_df['piat_median'] - 0.6745 * features_df['piat_std']
    features_df['piat_q3'] = features_df['piat_median'] + 0.6745 * features_df['piat_std']

    # Add tool and label columns
    features_df['tool'] = l3_df['Label']
    features_df['label'] = features_df['tool'].apply(lambda x: 0 if x == 'benign' else 1)

    # Extract resolver from DestinationIP (assuming DNS resolver IPs)
    resolver_map = {
        '1.1.1.1': 'cloudflare',
        '8.8.8.8': 'google',
        '9.9.9.9': 'quad9',
        '176.103.130.131': 'adguard'
    }
    features_df['resolver'] = l3_df['DestinationIP'].apply(
        lambda x: resolver_map.get(x, 'other')
    )

    # Extract client from SourceIP (last octet as client ID)
    features_df['client'] = l3_df['SourceIP'].apply(lambda x: x.split('.')[-1])

    # Handle missing values and infinities
    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    features_df = features_df.fillna(0)

    # Clip negative values
    for col in SYNTHETIC_FEATURE_COLS:
        if col in features_df.columns:
            features_df[col] = features_df[col].clip(lower=0)

    # Split by tool families for open-set experiment
    # Train tools: dns2tcp, dnscat2
    # Val tool: iodine
    # Test ID tools: dns2tcp, dnscat2, iodine
    # Test OOD tools: dnstt, tcp-over-dns, tuns

    train_tools = ['dns2tcp', 'dnscat2']
    val_tool = ['iodine']
    id_tools = ['dns2tcp', 'dnscat2', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']

    train_df = features_df[features_df['tool'].isin(train_tools)]
    val_df = features_df[features_df['tool'].isin(val_tool)]

    # Split train into benign/malicious (assuming all tunnel tools are malicious)
    # Note: Real data doesn't have benign samples in L3 - we need to add them
    # For now, treat all as malicious and use synthetic benign

    print(f"\n  Train samples: {len(train_df)} (tools: {train_tools})")
    print(f"  Val samples: {len(val_df)} (tools: {val_tool})")

    # Create test split
    test_id_df = features_df[features_df['tool'].isin(id_tools)].sample(n=min(5000, len(features_df[features_df['tool'].isin(id_tools)])), random_state=42)
    test_ood_df = features_df[features_df['tool'].isin(ood_tools)].sample(n=min(3000, len(features_df[features_df['tool'].isin(ood_tools)])), random_state=42)
    test_df = pd.concat([test_id_df, test_ood_df])

    print(f"  Test ID samples: {len(test_id_df)} (tools: {id_tools})")
    print(f"  Test OOD samples: {len(test_ood_df)} (tools: {ood_tools})")

    # Save processed real data
    (BASE_DIR / 'processed').mkdir(exist_ok=True)
    train_df.to_csv(BASE_DIR / 'processed/real_train.csv', index=False)
    val_df.to_csv(BASE_DIR / 'processed/real_val.csv', index=False)
    test_df.to_csv(BASE_DIR / 'processed/real_test.csv', index=False)

    print(f"\nSaved to processed/real_train.csv, real_val.csv, real_test.csv")

    # Summary statistics
    print("\n" + "=" * 60)
    print("REAL DATA SUMMARY")
    print("=" * 60)
    for tool in features_df['tool'].unique():
        count = len(features_df[features_df['tool'] == tool])
        print(f"  {tool}: {count} samples")

    return train_df, val_df, test_df


if __name__ == "__main__":
    process_real_data()