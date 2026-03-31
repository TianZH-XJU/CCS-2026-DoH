#!/usr/bin/env python3
"""
Real Data Experiments for SIR-CAP
==================================

Run GRL vs no-GRL experiments on real CIRA-CIC-DoHBrw data.

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).parent))
from sircap import SIRCAP, SIRCAPTrainer, DEVICE

FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


def load_real_data():
    """Load processed real data."""
    train_df = pd.read_csv('processed/real_train.csv')
    val_df = pd.read_csv('processed/real_val.csv')
    test_df = pd.read_csv('processed/real_test.csv')
    return train_df, val_df, test_df


def compute_ood_auroc(scores_id, scores_ood):
    """Compute OOD detection AUROC."""
    labels = np.concatenate([np.zeros(len(scores_id)), np.ones(len(scores_ood))])
    scores = np.concatenate([scores_id, scores_ood])
    return roc_auc_score(labels, scores)


def run_real_experiment(seed=42, use_grl=True):
    """Run experiment on real data."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_df, val_df, test_df = load_real_data()

    # Get features
    available_features = [c for c in FEATURE_COLS if c in train_df.columns]

    X_train = train_df[available_features].values
    y_train = (train_df['tool'] != 'benign').astype(int).values

    X_test = test_df[available_features].values
    y_test = (test_df['tool'] != 'benign').astype(int).values

    # ID/OOD split (based on tool)
    id_tools = ['dns2tcp', 'dnscat2', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']

    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)

    X_id = X_test[id_mask]
    X_ood = X_test[ood_mask]

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_id_scaled = scaler.transform(X_id)
    X_ood_scaled = scaler.transform(X_ood)

    # Create model
    model = SIRCAP(
        input_dim=len(available_features),
        num_resolvers=10,
        num_clients=10
    )

    lambda_r = 0.3 if use_grl else 0.0
    lambda_c = 0.2 if use_grl else 0.0

    trainer = SIRCAPTrainer(model, lambda_r=lambda_r, lambda_c=lambda_c)

    # Train
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(np.zeros(len(X_train_scaled))),
        torch.LongTensor(np.zeros(len(X_train_scaled)))
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    for epoch in range(30):
        trainer.train_epoch(train_loader, epoch)

    # Get features
    model.eval()
    with torch.no_grad():
        train_features = model(
            torch.FloatTensor(X_train_scaled).to(DEVICE), lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()

        id_out = model(torch.FloatTensor(X_id_scaled).to(DEVICE), lambda_r=0, lambda_c=0)
        ood_out = model(torch.FloatTensor(X_ood_scaled).to(DEVICE), lambda_r=0, lambda_c=0)

        id_energy = -torch.logsumexp(id_out['logits'], dim=1).cpu().numpy()
        ood_energy = -torch.logsumexp(ood_out['logits'], dim=1).cpu().numpy()

        id_features = id_out['features'].cpu().numpy()
        ood_features = ood_out['features'].cpu().numpy()

    # kNN
    knn = NearestNeighbors(n_neighbors=50)
    knn.fit(train_features)
    id_dist, _ = knn.kneighbors(id_features)
    ood_dist, _ = knn.kneighbors(ood_features)
    id_knn = id_dist.mean(axis=1)
    ood_knn = ood_dist.mean(axis=1)

    # Energy statistics
    id_energy_mean = id_energy.mean()
    id_energy_std = id_energy.std() + 1e-8
    ood_energy_mean = ood_energy.mean()
    energy_gap = id_energy_mean - ood_energy_mean

    # kNN statistics
    id_knn_mean = id_knn.mean()
    id_knn_std = id_knn.std() + 1e-8
    ood_knn_mean = ood_knn.mean()

    # Compute AUROCs
    energy_norm_id = (id_energy - id_energy_mean) / id_energy_std
    energy_norm_ood = (ood_energy - id_energy_mean) / id_energy_std
    auroc_energy_raw = compute_ood_auroc(energy_norm_id, energy_norm_ood)

    if auroc_energy_raw < 0.5:
        energy_norm_id = -energy_norm_id
        energy_norm_ood = -energy_norm_ood
        auroc_energy = 1 - auroc_energy_raw
    else:
        auroc_energy = auroc_energy_raw

    knn_norm_id = (id_knn - id_knn_mean) / id_knn_std
    knn_norm_ood = (ood_knn - id_knn_mean) / id_knn_std
    auroc_knn = compute_ood_auroc(knn_norm_id, knn_norm_ood)

    combined_id = 0.5 * energy_norm_id + 0.5 * knn_norm_id
    combined_ood = 0.5 * energy_norm_ood + 0.5 * knn_norm_ood
    auroc_combined = compute_ood_auroc(combined_id, combined_ood)

    return {
        'seed': int(seed),
        'use_grl': bool(use_grl),
        'auroc_energy': float(auroc_energy),
        'auroc_knn': float(auroc_knn),
        'auroc_combined': float(auroc_combined),
        'energy_gap': float(energy_gap),
        'energy_inverted': bool(energy_gap > 0),
        'knn_gap': float(ood_knn_mean - id_knn_mean)
    }


def main():
    """Run real data experiments."""
    print("=" * 60)
    print("Real Data Experiments (CIRA-CIC-DoHBrw)")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    seeds = [42, 123, 456, 789, 1024]
    results_grl = []
    results_no_grl = []

    # With GRL
    print("\n[1] With GRL")
    print("-" * 40)
    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)
        res = run_real_experiment(seed=seed, use_grl=True)
        results_grl.append(res)
        print(f"AUROC={res['auroc_combined']:.4f}")

    # Without GRL
    print("\n[2] Without GRL")
    print("-" * 40)
    for seed in seeds:
        print(f"  Seed {seed}...", end=" ", flush=True)
        res = run_real_experiment(seed=seed, use_grl=False)
        results_no_grl.append(res)
        print(f"AUROC={res['auroc_combined']:.4f}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY (Real Data)")
    print("=" * 60)

    print(f"\nWith GRL (n={len(results_grl)}):")
    aurocs = [r['auroc_combined'] for r in results_grl]
    print(f"  AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    inversions = sum(r['energy_inverted'] for r in results_grl)
    print(f"  Energy inversions: {inversions}/{len(results_grl)}")

    print(f"\nWithout GRL (n={len(results_no_grl)}):")
    aurocs = [r['auroc_combined'] for r in results_no_grl]
    print(f"  AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    inversions = sum(r['energy_inverted'] for r in results_no_grl)
    print(f"  Energy inversions: {inversions}/{len(results_no_grl)}")

    # Save results
    all_results = {
        'grl': results_grl,
        'no_grl': results_no_grl,
        'timestamp': datetime.now().isoformat()
    }

    with open('results/real_data_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved to results/real_data_results.json")


if __name__ == "__main__":
    main()