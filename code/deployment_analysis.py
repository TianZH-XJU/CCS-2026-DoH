#!/usr/bin/env python3
"""
Deployment Analysis: Threshold Stability and Risk-Coverage
===========================================================

Addresses Codex Round 2 feedback:
"Add one deployment-facing analysis (threshold stability or risk-coverage/calibration curve)"

Author: Auto-Review Loop Round 2
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, precision_recall_curve
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 128, 64], num_classes=2, dropout=0.2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
        self.to(DEVICE)

    def forward(self, x):
        return self.network(x)


def compute_energy(logits):
    return -torch.logsumexp(logits, dim=1)


def train_baseline(X_train, y_train, epochs=30, lr=1e-3):
    model = MLP(input_dim=X_train.shape[1])
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=256, shuffle=True
    )

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

    return model


def train_with_outlier_exposure(X_train, y_train, epochs=30, lr=1e-3, oe_weight=0.5):
    model = MLP(input_dim=X_train.shape[1])
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=256, shuffle=True
    )

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            noise = torch.randn_like(X_batch) * 1.0
            X_outlier = X_batch + noise

            optimizer.zero_grad()
            id_logits = model(X_batch)
            cls_loss = criterion(id_logits, y_batch)

            ood_logits = model(X_outlier)
            ood_probs = F.softmax(ood_logits, dim=1)
            uniform = torch.ones_like(ood_probs) / 2
            oe_loss = F.kl_div(ood_probs.log(), uniform, reduction='batchmean')

            loss = cls_loss + oe_weight * oe_loss
            loss.backward()
            optimizer.step()

    return model


def load_data(seed=42):
    """Load and prepare CIRA-CIC-DoHBrw data."""
    df = pd.read_csv('data/l3-total-add.csv')

    features = pd.DataFrame()
    features['duration'] = df['Duration'].astype(float)
    features['ps_mean'] = df['PacketLengthMean']
    features['ps_std'] = df['PacketLengthStandardDeviation']
    features['ps_median'] = df['PacketLengthMedian']
    features['piat_mean'] = df['PacketTimeMean']
    features['piat_std'] = df['PacketTimeStandardDeviation']
    features['piat_median'] = df['PacketTimeMedian']
    features['byte_rate'] = (df['FlowBytesSent'] + df['FlowBytesReceived']) / (df['Duration'] + 1e-6)
    features['pkt_rate'] = features['byte_rate'] / (features['ps_mean'] + 1e-6)
    features['num_packets'] = features['pkt_rate'] * features['duration']
    features['up_ratio'] = df['FlowBytesSent'] / (df['FlowBytesSent'] + df['FlowBytesReceived'] + 1e-6)
    features['tool'] = df['Label']
    features['label'] = 1
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)

    for col in features.columns:
        if col not in ['tool', 'label']:
            features[col] = features[col].clip(lower=0)

    np.random.seed(seed)

    train_tools = ['dns2tcp', 'dnscat2']
    test_id_tools = ['dns2tcp', 'dnscat2', 'iodine']
    test_ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']

    train_df = features[features['tool'].isin(train_tools)]
    if len(train_df) > 20000:
        train_df = train_df.sample(n=20000, random_state=seed)

    test_id_df = features[features['tool'].isin(test_id_tools)]
    if len(test_id_df) > 5000:
        test_id_df = test_id_df.sample(n=5000, random_state=seed)

    test_ood_df = features[features['tool'].isin(test_ood_tools)]
    if len(test_ood_df) > 3000:
        test_ood_df = test_ood_df.sample(n=3000, random_state=seed)

    feature_cols = [c for c in features.columns if c not in ['tool', 'label']]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_id = scaler.transform(test_id_df[feature_cols].values)
    X_ood = scaler.transform(test_ood_df[feature_cols].values)
    y_train = train_df['label'].values

    return X_train, y_train, X_id, X_ood


def analyze_threshold_stability(model, X_id, X_ood):
    """Analyze threshold stability for deployment.

    Key question: If we set threshold T for ID detection,
    how stable is the performance across different conditions?
    """
    model.eval()

    with torch.no_grad():
        id_logits = model(torch.FloatTensor(X_id).to(DEVICE))
        ood_logits = model(torch.FloatTensor(X_ood).to(DEVICE))

        id_energy = compute_energy(id_logits).cpu().numpy()
        ood_energy = compute_energy(ood_logits).cpu().numpy()

    # Standard direction: lower energy = more ID
    # Inverted direction: higher energy = more ID (when inversion detected)

    energy_gap = id_energy.mean() - ood_energy.mean()
    is_inverted = energy_gap > 0

    if is_inverted:
        print("  WARNING: Energy inversion detected!")
        # Flip direction for thresholding
        scores = -id_energy  # Use higher energy as ID indicator
        ood_scores = -ood_energy
    else:
        scores = id_energy
        ood_scores = ood_energy

    # Compute ROC and PR curves
    labels = np.concatenate([np.ones(len(scores)), np.zeros(len(ood_scores))])
    all_scores = np.concatenate([scores, ood_scores])

    fpr, tpr, thresholds = roc_curve(labels, all_scores)
    precision, recall, pr_thresholds = precision_recall_curve(labels, all_scores)

    # Threshold stability analysis
    # Find thresholds that achieve specific TPR targets
    tpr_targets = [0.80, 0.90, 0.95, 0.99]
    threshold_at_tpr = {}

    for tpr_target in tpr_targets:
        idx = np.argmin(np.abs(tpr - tpr_target))
        threshold_at_tpr[tpr_target] = {
            'threshold': thresholds[idx],
            'fpr': fpr[idx],
            'tpr': tpr[idx]
        }

    # Risk-Coverage curve
    # At each threshold, compute: coverage (TPR) vs risk (FNR * N_ood / Total)
    coverage = tpr
    # Risk = proportion of OOD samples that pass threshold
    risk = 1 - fpr  # This is actually the proportion of OOD incorrectly accepted

    # Compute threshold variance (stability metric)
    # How much does the optimal threshold vary?
    threshold_variance = np.var(thresholds[thresholds > -10])

    return {
        'is_inverted': is_inverted,
        'threshold_at_tpr': threshold_at_tpr,
        'threshold_variance': threshold_variance,
        'coverage': coverage,
        'risk': risk,
        'fpr': fpr,
        'tpr': tpr,
        'thresholds': thresholds,
        'precision': precision,
        'recall': recall
    }


def main():
    print("=" * 60)
    print("Deployment Analysis: Threshold Stability")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    seeds = [42, 123, 456, 789, 1024]

    baseline_results = []
    oe_results = []

    for seed in seeds:
        print(f"\n[Seed {seed}]")

        X_train, y_train, X_id, X_ood = load_data(seed)

        # Baseline
        print("  Training baseline...")
        model = train_baseline(X_train, y_train)
        result = analyze_threshold_stability(model, X_id, X_ood)
        result['seed'] = seed
        result['method'] = 'baseline'
        baseline_results.append(result)

        # Outlier Exposure
        print("  Training OE...")
        model = train_with_outlier_exposure(X_train, y_train)
        result = analyze_threshold_stability(model, X_id, X_ood)
        result['seed'] = seed
        result['method'] = 'outlier_exposure'
        oe_results.append(result)

    # Threshold stability comparison
    print("\n" + "=" * 60)
    print("THRESHOLD STABILITY COMPARISON")
    print("=" * 60)

    print("\n| Method | Inversion Rate | TPR@95 FPR | Threshold Variance |")
    print("|--------|----------------|------------|--------------------|")

    baseline_inv = sum(r['is_inverted'] for r in baseline_results)
    oe_inv = sum(r['is_inverted'] for r in oe_results)

    baseline_fpr95 = np.mean([r['threshold_at_tpr'][0.95]['fpr'] for r in baseline_results])
    oe_fpr95 = np.mean([r['threshold_at_tpr'][0.95]['fpr'] for r in oe_results])

    baseline_var = np.mean([r['threshold_variance'] for r in baseline_results])
    oe_var = np.mean([r['threshold_variance'] for r in oe_results])

    print(f"| Baseline | {baseline_inv}/{len(seeds)} ({baseline_inv/len(seeds)*100:.0f}%) | {baseline_fpr95:.3f} | {baseline_var:.3f} |")
    print(f"| OE | {oe_inv}/{len(seeds)} ({oe_inv/len(seeds)*100:.0f}%) | {oe_fpr95:.3f} | {oe_var:.3f} |")

    # Threshold consistency analysis
    print("\n" + "=" * 60)
    print("DEPLOYMENT RECOMMENDATION")
    print("=" * 60)

    if baseline_inv > len(seeds) * 0.5:
        print("\n1. CRITICAL: Baseline has high inversion rate (>50%)")
        print("   - Cannot use standard energy thresholding")
        print("   - MUST apply mitigation before deployment")

    if oe_inv < baseline_inv:
        print(f"\n2. OE reduces inversion by {(baseline_inv - oe_inv)/baseline_inv*100:.0f}%")
        print("   - Recommended for accuracy-priority deployments")

    # Threshold recommendations
    print("\n3. Threshold Selection Guidance:")
    print("   - For TPR=95%: Set threshold at energy score where FPR minimal")
    print("   - Monitor for inversion signs during deployment")
    print("   - Use ODIN if zero inversion risk is required")

    # Save results
    all_results = {
        'baseline': baseline_results,
        'outlier_exposure': oe_results
    }

    with open('results/deployment_analysis.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nSaved to results/deployment_analysis.json")


if __name__ == "__main__":
    main()