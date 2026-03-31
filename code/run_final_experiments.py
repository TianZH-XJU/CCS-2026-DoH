#!/usr/bin/env python3
"""
Final Experiment Runner for DoH Tunnel Detection
=================================================

Validated implementation with:
- Proper OOD score computation
- Multi-seed support
- Real data support

Author: CCS 2026 Experiment Pipeline
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve
)
from sklearn.neighbors import NearestNeighbors
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from sircap import SIRCAP, SIRCAPTrainer

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


class MLP(nn.Module):
    """Simple MLP baseline."""
    def __init__(self, input_dim, hidden_dims=[128, 128, 64], num_classes=2, dropout=0.2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def get_features(self, x):
        for layer in self.network[:-1]:
            x = layer(x)
        return x


def load_data(data_dir="processed"):
    """Load processed data."""
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    val_df = pd.read_csv(f"{data_dir}/val.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")
    return train_df, val_df, test_df


def prepare_data(df, feature_cols):
    X = df[feature_cols].values
    y = df['label'].values
    resolver = df['resolver'].values if 'resolver' in df.columns else None
    client = df['client'].values if 'client' in df.columns else None
    return X, y, resolver, client


def compute_ood_auroc(scores_id, scores_ood):
    """Compute OOD detection AUROC."""
    labels = np.concatenate([np.zeros(len(scores_id)), np.ones(len(scores_ood))])
    scores = np.concatenate([scores_id, scores_ood])
    return roc_auc_score(labels, scores)


def run_single_experiment(seed=42, use_grl=True, lambda_r=0.3, lambda_c=0.2):
    """Run a single experiment with given seed."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load data
    train_df, val_df, test_df = load_data()

    X_train, y_train, resolver_train, client_train = prepare_data(train_df, FEATURE_COLS)
    X_val, y_val, _, _ = prepare_data(val_df, FEATURE_COLS)
    X_test, y_test, _, _ = prepare_data(test_df, FEATURE_COLS)

    # ID/OOD split
    id_tools = ['benign', 'dns2tcp', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)
    X_id, y_id = X_test[id_mask], y_test[id_mask]
    X_ood = X_test[ood_mask]

    # Encode labels
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Data loader
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # Train model
    model = SIRCAP(
        input_dim=len(FEATURE_COLS),
        num_resolvers=len(resolver_encoder.classes_) + 1,
        num_clients=len(client_encoder.classes_) + 1
    )

    if use_grl:
        trainer = SIRCAPTrainer(model, lambda_r=lambda_r, lambda_c=lambda_c)
    else:
        trainer = SIRCAPTrainer(model, lambda_r=0.0, lambda_c=0.0)

    best_auc = 0
    for epoch in range(30):
        trainer.train_epoch(train_loader, epoch)

        # Quick validation
        model.eval()
        with torch.no_grad():
            val_out = model(torch.FloatTensor(X_val_scaled).to(DEVICE), lambda_r=0, lambda_c=0)
            val_probs = F.softmax(val_out['logits'], dim=1)[:, 1].cpu().numpy()
            val_auc = roc_auc_score(y_val, val_probs)

        if val_auc > best_auc:
            best_auc = val_auc

    # Get train features
    model.eval()
    with torch.no_grad():
        train_features = model(
            torch.FloatTensor(X_train_scaled).to(DEVICE), lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()

    # Compute OOD scores
    X_id_scaled = scaler.transform(X_id)
    X_ood_scaled = scaler.transform(X_ood)

    with torch.no_grad():
        id_out = model(torch.FloatTensor(X_id_scaled).to(DEVICE), lambda_r=0, lambda_c=0)
        ood_out = model(torch.FloatTensor(X_ood_scaled).to(DEVICE), lambda_r=0, lambda_c=0)

        id_energy = -torch.logsumexp(id_out['logits'], dim=1).cpu().numpy()
        ood_energy = -torch.logsumexp(ood_out['logits'], dim=1).cpu().numpy()

        id_features = id_out['features'].cpu().numpy()
        ood_features = ood_out['features'].cpu().numpy()

    # kNN distances
    knn = NearestNeighbors(n_neighbors=50)
    knn.fit(train_features)
    id_dist, _ = knn.kneighbors(id_features)
    ood_dist, _ = knn.kneighbors(ood_features)
    id_knn = id_dist.mean(axis=1)
    ood_knn = ood_dist.mean(axis=1)

    # Compute AUROCs
    # Energy only
    e_mean, e_std = id_energy.mean(), id_energy.std() + 1e-8
    auroc_energy = compute_ood_auroc(
        (id_energy - e_mean) / e_std,
        (ood_energy - e_mean) / e_std
    )

    # kNN only
    k_mean, k_std = id_knn.mean(), id_knn.std() + 1e-8
    auroc_knn = compute_ood_auroc(
        (id_knn - k_mean) / k_std,
        (ood_knn - k_mean) / k_std
    )

    # Combined
    auroc_combined = compute_ood_auroc(
        0.5 * (id_energy - e_mean) / e_std + 0.5 * (id_knn - k_mean) / k_std,
        0.5 * (ood_energy - e_mean) / e_std + 0.5 * (ood_knn - k_mean) / k_std
    )

    return {
        'seed': seed,
        'use_grl': use_grl,
        'val_auc': best_auc,
        'auroc_energy': auroc_energy,
        'auroc_knn': auroc_knn,
        'auroc_combined': auroc_combined
    }


def main():
    """Run multi-seed experiments."""
    print("=" * 60)
    print("DoH Tunnel Detection - Final Experiments")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    results = []

    # Test with GRL
    print("\n[Experiment 1] With GRL (lambda_r=0.3, lambda_c=0.2)")
    print("-" * 40)
    for seed in [42, 123, 456, 789, 1024]:
        print(f"  Seed {seed}...", end=" ")
        res = run_single_experiment(seed=seed, use_grl=True)
        results.append(res)
        print(f"AUROC={res['auroc_combined']:.4f}")

    # Test without GRL
    print("\n[Experiment 2] Without GRL")
    print("-" * 40)
    for seed in [42, 123, 456, 789, 1024]:
        print(f"  Seed {seed}...", end=" ")
        res = run_single_experiment(seed=seed, use_grl=False)
        results.append(res)
        print(f"AUROC={res['auroc_combined']:.4f}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    with_grl = [r for r in results if r['use_grl']]
    without_grl = [r for r in results if not r['use_grl']]

    print(f"\nWith GRL (n=5):")
    for metric in ['auroc_energy', 'auroc_knn', 'auroc_combined']:
        vals = [r[metric] for r in with_grl]
        print(f"  {metric}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    print(f"\nWithout GRL (n=5):")
    for metric in ['auroc_energy', 'auroc_knn', 'auroc_combined']:
        vals = [r[metric] for r in without_grl]
        print(f"  {metric}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # Save results
    with open("results/final_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to results/final_results.json")


if __name__ == "__main__":
    main()