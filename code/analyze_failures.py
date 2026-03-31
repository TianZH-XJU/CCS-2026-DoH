#!/usr/bin/env python3
"""
Analyze failure modes for seeds that fail without GRL.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from sircap import SIRCAP, SIRCAPTrainer
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


def analyze_seed(seed, use_grl):
    """Analyze a single seed training."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load data
    train_df = pd.read_csv("processed/train.csv")
    test_df = pd.read_csv("processed/test.csv")

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df['label'].values
    resolver_train = train_df['resolver'].values
    client_train = train_df['client'].values

    X_test = test_df[FEATURE_COLS].values
    y_test = test_df['label'].values

    # ID/OOD split
    id_mask = test_df['tool'].isin(['benign', 'dns2tcp', 'iodine'])
    ood_mask = test_df['tool'].isin(['dnstt', 'tcp-over-dns', 'tuns'])
    X_id = X_test[id_mask]
    X_ood = X_test[ood_mask]

    # Encode
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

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
        trainer = SIRCAPTrainer(model, lambda_r=0.3, lambda_c=0.2)
    else:
        trainer = SIRCAPTrainer(model, lambda_r=0.0, lambda_c=0.0)

    losses = []
    for epoch in range(30):
        loss, acc = trainer.train_epoch(train_loader, epoch)
        losses.append(loss)

    # Get features
    model.eval()
    with torch.no_grad():
        train_features = model(
            torch.FloatTensor(X_train_scaled).to(DEVICE), lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()

        X_id_scaled = scaler.transform(X_id)
        X_ood_scaled = scaler.transform(X_ood)

        id_out = model(torch.FloatTensor(X_id_scaled).to(DEVICE), lambda_r=0, lambda_c=0)
        ood_out = model(torch.FloatTensor(X_ood_scaled).to(DEVICE), lambda_r=0, lambda_c=0)

        id_energy = -torch.logsumexp(id_out['logits'], dim=1).cpu().numpy()
        ood_energy = -torch.logsumexp(ood_out['logits'], dim=1).cpu().numpy()

        id_features = id_out['features'].cpu().numpy()
        ood_features = ood_out['features'].cpu().numpy()

        # Logit stats
        id_logits = id_out['logits'].cpu().numpy()
        ood_logits = ood_out['logits'].cpu().numpy()

    # kNN
    knn = NearestNeighbors(n_neighbors=50)
    knn.fit(train_features)
    id_dist, _ = knn.kneighbors(id_features)
    ood_dist, _ = knn.kneighbors(ood_features)

    return {
        'seed': seed,
        'use_grl': use_grl,
        'losses': losses,
        'id_energy_mean': id_energy.mean(),
        'id_energy_std': id_energy.std(),
        'ood_energy_mean': ood_energy.mean(),
        'ood_energy_std': ood_energy.std(),
        'id_knn_mean': id_dist.mean(),
        'ood_knn_mean': ood_dist.mean(),
        'id_logits_mean': np.abs(id_logits).mean(),
        'ood_logits_mean': np.abs(ood_logits).mean(),
        'id_features_norm': np.linalg.norm(id_features, axis=1).mean(),
        'ood_features_norm': np.linalg.norm(ood_features, axis=1).mean()
    }


def main():
    print("=" * 60)
    print("Failure Mode Analysis")
    print("=" * 60)

    # Analyze good and bad seeds
    results = []

    # Without GRL - good seeds
    for seed in [42, 123, 789]:
        print(f"Analyzing seed {seed} (no GRL, good)...")
        results.append(analyze_seed(seed, use_grl=False))

    # Without GRL - bad seeds
    for seed in [456, 1024]:
        print(f"Analyzing seed {seed} (no GRL, bad)...")
        results.append(analyze_seed(seed, use_grl=False))

    # With GRL
    for seed in [42, 456, 1024]:
        print(f"Analyzing seed {seed} (with GRL)...")
        results.append(analyze_seed(seed, use_grl=True))

    # Print comparison
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\n{'Seed':<10} {'GRL':<8} {'ID E':<10} {'OOD E':<10} {'ID kNN':<10} {'OOD kNN':<10} {'ID log':<10} {'OOD log':<10}")
    print("-" * 80)

    for r in results:
        grl = "Yes" if r['use_grl'] else "No"
        print(f"{r['seed']:<10} {grl:<8} {r['id_energy_mean']:<10.2f} {r['ood_energy_mean']:<10.2f} "
              f"{r['id_knn_mean']:<10.4f} {r['ood_knn_mean']:<10.4f} "
              f"{r['id_logits_mean']:<10.2f} {r['ood_logits_mean']:<10.2f}")

    # Identify issues
    print("\n" + "=" * 60)
    print("KEY OBSERVATIONS")
    print("=" * 60)

    good_seeds = [r for r in results if not r['use_grl'] and r['seed'] in [42, 123, 789]]
    bad_seeds = [r for r in results if not r['use_grl'] and r['seed'] in [456, 1024]]

    if good_seeds and bad_seeds:
        print("\nEnergy gap (OOD - ID):")
        for r in good_seeds:
            gap = r['ood_energy_mean'] - r['id_energy_mean']
            print(f"  Good seed {r['seed']}: {gap:+.2f}")
        for r in bad_seeds:
            gap = r['ood_energy_mean'] - r['id_energy_mean']
            print(f"  Bad seed {r['seed']}: {gap:+.2f}")


if __name__ == "__main__":
    main()
