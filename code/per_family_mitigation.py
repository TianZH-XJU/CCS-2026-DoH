#!/usr/bin/env python3
"""
Per-Family Mitigation Analysis
==============================

Analyze which tunnel families benefit from each mitigation method.
Addresses Codex Review: Per-family mitigation table.

Author: Auto-Review Loop Round 2
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS = [42, 123, 456]  # Use fewer seeds for per-family analysis (computationally expensive)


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


def evaluate_family(model, X_id, X_ood):
    """Evaluate model on specific family as OOD."""
    model.eval()

    with torch.no_grad():
        id_logits = model(torch.FloatTensor(X_id).to(DEVICE))
        ood_logits = model(torch.FloatTensor(X_ood).to(DEVICE))

        id_energy = compute_energy(id_logits).cpu().numpy()
        ood_energy = compute_energy(ood_logits).cpu().numpy()

    energy_gap = id_energy.mean() - ood_energy.mean()
    energy_inverted = energy_gap > 0

    # AUROC computation
    labels = np.concatenate([np.zeros(len(id_energy)), np.ones(len(ood_energy))])
    scores = np.concatenate([id_energy, ood_energy])
    auroc = roc_auc_score(labels, scores)
    if auroc < 0.5:
        auroc = 1 - auroc

    return {
        'auroc': float(auroc),
        'energy_gap': float(energy_gap),
        'energy_inverted': bool(energy_inverted),
        'id_energy_mean': float(id_energy.mean()),
        'ood_energy_mean': float(ood_energy.mean())
    }


def load_data_for_family(seed=42, ood_family=None):
    """Load data with specific family as OOD test."""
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

    # Training: dns2tcp, dnscat2
    train_tools = ['dns2tcp', 'dnscat2']
    # ID test: dns2tcp, dnscat2, iodine (same as before)
    id_tools = ['dns2tcp', 'dnscat2', 'iodine']

    # OOD: the specified family
    if ood_family:
        ood_tools = [ood_family]
    else:
        ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']

    train_df = features[features['tool'].isin(train_tools)]
    if len(train_df) > 20000:
        train_df = train_df.sample(n=20000, random_state=seed)

    id_df = features[features['tool'].isin(id_tools)]
    if len(id_df) > 5000:
        id_df = id_df.sample(n=5000, random_state=seed)

    ood_df = features[features['tool'].isin(ood_tools)]
    if len(ood_df) > 1000:
        ood_df = ood_df.sample(n=1000, random_state=seed)

    feature_cols = [c for c in features.columns if c not in ['tool', 'label']]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    X_id = scaler.transform(id_df[feature_cols].values)
    X_ood = scaler.transform(ood_df[feature_cols].values)
    y_train = train_df['label'].values

    return X_train, y_train, X_id, X_ood


def main():
    print("=" * 60)
    print("Per-Family Mitigation Analysis")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    families = ['dnstt', 'tcp-over-dns', 'tuns', 'dns2tcp', 'iodine']

    results = {}

    for family in families:
        print(f"\n[{family}]")
        print("-" * 40)

        family_results = {
            'baseline': [],
            'outlier_exposure': []
        }

        for seed in SEEDS:
            X_train, y_train, X_id, X_ood = load_data_for_family(seed, ood_family=family)

            # Baseline
            model = train_baseline(X_train, y_train)
            result = evaluate_family(model, X_id, X_ood)
            result['seed'] = seed
            family_results['baseline'].append(result)
            print(f"  seed={seed}: baseline AUROC={result['auroc']:.3f}, Inv={result['energy_inverted']}")

            # Outlier Exposure
            model = train_with_outlier_exposure(X_train, y_train)
            result = evaluate_family(model, X_id, X_ood)
            result['seed'] = seed
            family_results['outlier_exposure'].append(result)
            print(f"  seed={seed}: OE      AUROC={result['auroc']:.3f}, Inv={result['energy_inverted']}")

        # Summary
        baseline_aurocs = [r['auroc'] for r in family_results['baseline']]
        oe_aurocs = [r['auroc'] for r in family_results['outlier_exposure']]
        baseline_inv = [r['energy_inverted'] for r in family_results['baseline']]
        oe_inv = [r['energy_inverted'] for r in family_results['outlier_exposure']]

        print(f"\n  SUMMARY for {family}:")
        print(f"    Baseline: AUROC={np.mean(baseline_aurocs):.3f}, Inv={sum(baseline_inv)}/{len(baseline_inv)}")
        print(f"    OE:       AUROC={np.mean(oe_aurocs):.3f}, Inv={sum(oe_inv)}/{len(oe_inv)}")

        # Improvement?
        auroc_diff = np.mean(oe_aurocs) - np.mean(baseline_aurocs)
        inv_reduction = sum(baseline_inv) - sum(oe_inv)

        if auroc_diff > 0 or inv_reduction > 0:
            print(f"    ✓ OE improves: +{auroc_diff:.3f} AUROC, -{inv_reduction} inversions")
        else:
            print(f"    ✗ OE does not help for this family")

        results[family] = family_results

    # Generate table
    print("\n" + "=" * 60)
    print("PER-FAMILY MITIGATION TABLE")
    print("=" * 60)

    print("\n| Family | Baseline AUROC | Baseline Inv | OE AUROC | OE Inv | Improvement |")
    print("|--------|----------------|--------------|----------|--------|-------------|")

    for family in families:
        baseline_aurocs = [r['auroc'] for r in results[family]['baseline']]
        oe_aurocs = [r['auroc'] for r in results[family]['outlier_exposure']]
        baseline_inv = sum(r['energy_inverted'] for r in results[family]['baseline'])
        oe_inv = sum(r['energy_inverted'] for r in results[family]['outlier_exposure'])

        b_auroc = np.mean(baseline_aurocs)
        oe_auroc = np.mean(oe_aurocs)
        improvement = "Yes" if oe_auroc > b_auroc or oe_inv < baseline_inv else "No"

        print(f"| {family} | {b_auroc:.3f} | {baseline_inv}/{len(SEEDS)} | {oe_auroc:.3f} | {oe_inv}/{len(SEEDS)} | {improvement} |")

    # Save results
    with open('results/per_family_mitigation.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSaved to results/per_family_mitigation.json")


if __name__ == "__main__":
    main()