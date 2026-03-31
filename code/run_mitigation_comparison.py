#!/usr/bin/env python3
"""
Mitigation Comparison Experiments
==================================

Compare multiple mitigation strategies for energy inversion:
1. Temperature scaling (post-hoc calibration)
2. Logit normalization
3. Gradient Reversal Layer
4. Seed ensembling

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
from sklearn.linear_model import LogisticRegression
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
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

SEEDS = [42, 123, 456, 789, 1024, 2024, 3000, 4000, 5000, 6000,
         7000, 8000, 9000, 10000, 11111, 22222, 33333, 44444, 55555, 66666]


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


class MLP(nn.Module):
    """Simple MLP without GRL."""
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
        self.to(DEVICE)

    def forward(self, x):
        return self.network(x)

    def get_features(self, x):
        return self.network[:-1](x)


class ModelWithTemperature(nn.Module):
    """Wrapper for temperature scaling."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1).to(DEVICE) * 1.5)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature

    def set_temperature(self, valid_loader):
        """Tune temperature on validation set."""
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def eval_loss():
            optimizer.zero_grad()
            loss = 0
            for X, y, _, _ in valid_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                logits = self.forward(X)
                loss += nll_criterion(logits, y)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return self.temperature.item()


class ModelWithLogitNorm(nn.Module):
    """Wrapper for logit normalization."""
    def __init__(self, model, scale=1.0):
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(self, x):
        logits = self.model(x)
        norms = torch.norm(logits, p=2, dim=1, keepdim=True) + 1e-8
        return self.scale * logits / norms


def train_baseline(seed, use_temp_scaling=False, use_logit_norm=False, use_grl=False):
    """Train a baseline model with optional techniques."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_df, val_df, test_df = load_data()
    X_train, y_train, resolver_train, client_train = prepare_data(train_df, FEATURE_COLS)
    X_test, y_test, _, _ = prepare_data(test_df, FEATURE_COLS)

    id_tools = ['benign', 'dns2tcp', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)
    X_id = X_test[id_mask]
    X_ood = X_test[ood_mask]

    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(prepare_data(val_df, FEATURE_COLS)[0])
    X_id_scaled = scaler.transform(X_id)
    X_ood_scaled = scaler.transform(X_ood)

    if use_grl:
        model = SIRCAP(
            input_dim=len(FEATURE_COLS),
            num_resolvers=len(resolver_encoder.classes_) + 1,
            num_clients=len(client_encoder.classes_) + 1
        )
        trainer = SIRCAPTrainer(model, lambda_r=0.3, lambda_c=0.2)
    else:
        model = MLP(input_dim=len(FEATURE_COLS))
        trainer = None

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    val_dataset = TensorDataset(
        torch.FloatTensor(X_val_scaled),
        torch.LongTensor(prepare_data(val_df, FEATURE_COLS)[1]),
        torch.LongTensor(np.zeros(len(X_val_scaled))),
        torch.LongTensor(np.zeros(len(X_val_scaled)))
    )
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    # Train
    if use_grl and trainer:
        for epoch in range(30):
            trainer.train_epoch(train_loader, epoch)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(30):
            for X_batch, y_batch, _, _ in train_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

    # Apply temperature scaling if requested
    if use_temp_scaling:
        model = ModelWithTemperature(model)
        model.set_temperature(val_loader)

    # Apply logit normalization if requested
    if use_logit_norm:
        model = ModelWithLogitNorm(model, scale=1.0)

    model.eval()

    # Get features and energy
    with torch.no_grad():
        X_id_t = torch.FloatTensor(X_id_scaled).to(DEVICE)
        X_ood_t = torch.FloatTensor(X_ood_scaled).to(DEVICE)
        X_train_t = torch.FloatTensor(X_train_scaled).to(DEVICE)

        if hasattr(model, 'model'):
            # Wrapped model
            id_logits = model(X_id_t)
            ood_logits = model(X_ood_t)
            train_logits = model(X_train_t)
            if use_grl:
                train_features = model.model.get_features(X_train_t)
            else:
                train_features = model.model.get_features(X_train_t)
        else:
            id_logits = model(X_id_t)
            ood_logits = model(X_ood_t)
            train_logits = model(X_train_t)
            train_features = model.get_features(X_train_t)

        id_energy = -torch.logsumexp(id_logits, dim=1).cpu().numpy()
        ood_energy = -torch.logsumexp(ood_logits, dim=1).cpu().numpy()
        train_features = train_features.cpu().numpy()

    # kNN
    knn = NearestNeighbors(n_neighbors=50)
    knn.fit(train_features)

    id_features = model.get_features(X_id_t) if not hasattr(model, 'model') else model.model.get_features(X_id_t)
    ood_features = model.get_features(X_ood_t) if not hasattr(model, 'model') else model.model.get_features(X_ood_t)

    id_dist, _ = knn.kneighbors(id_features.detach().cpu().numpy())
    ood_dist, _ = knn.kneighbors(ood_features.detach().cpu().numpy())
    id_knn = id_dist.mean(axis=1)
    ood_knn = ood_dist.mean(axis=1)

    # Compute metrics
    id_energy_mean = id_energy.mean()
    id_energy_std = id_energy.std() + 1e-8
    ood_energy_mean = ood_energy.mean()
    energy_gap = id_energy_mean - ood_energy_mean
    energy_inverted = energy_gap > 0

    # AUROCs
    energy_norm_id = (id_energy - id_energy_mean) / id_energy_std
    energy_norm_ood = (ood_energy - id_energy_mean) / id_energy_std
    auroc_energy_raw = compute_ood_auroc(energy_norm_id, energy_norm_ood)

    if auroc_energy_raw < 0.5:
        auroc_energy = 1 - auroc_energy_raw
    else:
        auroc_energy = auroc_energy_raw

    id_knn_mean = id_knn.mean()
    id_knn_std = id_knn.std() + 1e-8
    knn_norm_id = (id_knn - id_knn_mean) / id_knn_std
    knn_norm_ood = (ood_knn - id_knn_mean) / id_knn_std
    auroc_knn = compute_ood_auroc(knn_norm_id, knn_norm_ood)

    combined_id = 0.5 * energy_norm_id + 0.5 * knn_norm_id
    combined_ood = 0.5 * energy_norm_ood + 0.5 * knn_norm_ood
    auroc_combined = compute_ood_auroc(combined_id, combined_ood)

    return {
        'seed': int(seed),
        'auroc_energy': float(auroc_energy),
        'auroc_knn': float(auroc_knn),
        'auroc_combined': float(auroc_combined),
        'energy_gap': float(energy_gap),
        'energy_inverted': bool(energy_inverted),
        'id_energy_mean': float(id_energy_mean),
        'ood_energy_mean': float(ood_energy_mean)
    }


def run_ensemble_experiment(seeds=[42, 123, 456, 789, 1024]):
    """Train ensemble of models and aggregate predictions."""
    print("  Training ensemble...")

    all_id_energies = []
    all_ood_energies = []

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        train_df, val_df, test_df = load_data()
        X_train, y_train, _, _ = prepare_data(train_df, FEATURE_COLS)
        X_test, y_test, _, _ = prepare_data(test_df, FEATURE_COLS)

        id_tools = ['benign', 'dns2tcp', 'iodine']
        ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
        id_mask = test_df['tool'].isin(id_tools)
        ood_mask = test_df['tool'].isin(ood_tools)
        X_id = X_test[id_mask]
        X_ood = X_test[ood_mask]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_id_scaled = scaler.transform(X_id)
        X_ood_scaled = scaler.transform(X_ood)

        model = MLP(input_dim=len(FEATURE_COLS))

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.LongTensor(y_train),
            torch.LongTensor(np.zeros(len(X_train_scaled))),
            torch.LongTensor(np.zeros(len(X_train_scaled)))
        )
        train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(30):
            for X_batch, y_batch, _, _ in train_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            id_logits = model(torch.FloatTensor(X_id_scaled).to(DEVICE))
            ood_logits = model(torch.FloatTensor(X_ood_scaled).to(DEVICE))
            id_energy = -torch.logsumexp(id_logits, dim=1).cpu().numpy()
            ood_energy = -torch.logsumexp(ood_logits, dim=1).cpu().numpy()

        all_id_energies.append(id_energy)
        all_ood_energies.append(ood_energy)

    # Average energies across ensemble
    id_energy_ensemble = np.mean(all_id_energies, axis=0)
    ood_energy_ensemble = np.mean(all_ood_energies, axis=0)

    # Compute AUROC
    id_mean = id_energy_ensemble.mean()
    id_std = id_energy_ensemble.std() + 1e-8

    norm_id = (id_energy_ensemble - id_mean) / id_std
    norm_ood = (ood_energy_ensemble - id_mean) / id_std

    auroc = compute_ood_auroc(norm_id, norm_ood)

    return {
        'ensemble_size': len(seeds),
        'auroc_energy': float(auroc),
        'energy_gap': float(id_mean - ood_energy_ensemble.mean()),
        'energy_inverted': bool(id_mean > ood_energy_ensemble.mean())
    }


def main():
    """Run all mitigation experiments."""
    print("=" * 60)
    print("Mitigation Comparison Experiments")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    results = {}

    # 1. Baseline (no mitigation)
    print("\n[1] Baseline (no mitigation)")
    print("-" * 40)
    results['baseline'] = []
    for i, seed in enumerate(SEEDS[:10]):  # Use 10 seeds for speed
        if i % 5 == 0:
            print(f"  Seeds {i+1}-{min(i+5, 10)}...", end=" ", flush=True)
        res = train_baseline(seed, use_temp_scaling=False, use_logit_norm=False, use_grl=False)
        results['baseline'].append(res)
        if (i + 1) % 5 == 0:
            inv = sum(r['energy_inverted'] for r in results['baseline'][-5:])
            print(f"Done (inversions: {inv}/5)")

    # 2. Temperature scaling
    print("\n[2] Temperature Scaling")
    print("-" * 40)
    results['temp_scaling'] = []
    for i, seed in enumerate(SEEDS[:10]):
        if i % 5 == 0:
            print(f"  Seeds {i+1}-{min(i+5, 10)}...", end=" ", flush=True)
        res = train_baseline(seed, use_temp_scaling=True, use_logit_norm=False, use_grl=False)
        results['temp_scaling'].append(res)
        if (i + 1) % 5 == 0:
            inv = sum(r['energy_inverted'] for r in results['temp_scaling'][-5:])
            print(f"Done (inversions: {inv}/5)")

    # 3. Logit normalization
    print("\n[3] Logit Normalization")
    print("-" * 40)
    results['logit_norm'] = []
    for i, seed in enumerate(SEEDS[:10]):
        if i % 5 == 0:
            print(f"  Seeds {i+1}-{min(i+5, 10)}...", end=" ", flush=True)
        res = train_baseline(seed, use_temp_scaling=False, use_logit_norm=True, use_grl=False)
        results['logit_norm'].append(res)
        if (i + 1) % 5 == 0:
            inv = sum(r['energy_inverted'] for r in results['logit_norm'][-5:])
            print(f"Done (inversions: {inv}/5)")

    # 4. GRL (from previous experiments)
    # Load existing GRL results
    with open('results/comprehensive_results.json', 'r') as f:
        prev_results = json.load(f)
    results['grl'] = prev_results['grl'][:10]

    # 5. Ensemble
    print("\n[5] Ensemble (5 seeds)")
    print("-" * 40)
    ensemble_results = []
    for i in range(5):  # 5 different ensembles
        seeds = SEEDS[i*5:(i+1)*5]
        print(f"  Ensemble {i+1}...", end=" ", flush=True)
        res = run_ensemble_experiment(seeds)
        ensemble_results.append(res)
        print(f"AUROC={res['auroc_energy']:.4f}, Inverted={res['energy_inverted']}")
    results['ensemble'] = ensemble_results

    # Summary
    print("\n" + "=" * 60)
    print("MITIGATION COMPARISON SUMMARY")
    print("=" * 60)

    for method in ['baseline', 'temp_scaling', 'logit_norm', 'grl']:
        aurocs = [r['auroc_combined'] for r in results[method]]
        inversions = sum(r['energy_inverted'] for r in results[method])
        print(f"\n{method.upper()}:")
        print(f"  Mean AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
        print(f"  Inversions: {inversions}/10 ({inversions*10}%)")

    print(f"\nENSEMBLE (n=5 each):")
    aurocs = [r['auroc_energy'] for r in results['ensemble']]
    inversions = sum(r['energy_inverted'] for r in results['ensemble'])
    print(f"  Mean AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    print(f"  Inversions: {inversions}/5 ({inversions*20}%)")

    # Save results
    with open('results/mitigation_comparison.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nSaved to results/mitigation_comparison.json")


if __name__ == "__main__":
    main()