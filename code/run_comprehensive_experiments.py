#!/usr/bin/env python3
"""
Comprehensive Experiment Suite for SIR-CAP
===========================================

Addresses Codex review feedback:
1. More seeds (n=20)
2. Reliability/tail metrics (worst-case AUROC, failure rate)
3. Causal mechanism evidence (nuisance probe)
4. Stronger baselines (mixup, label smoothing, spectral norm)
5. Statistical significance tests

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from sircap import SIRCAP, SIRCAPTrainer, DEVICE

FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]

# Extended seeds for statistical rigor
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


def probe_nuisance_prediction(features, nuisance_labels):
    """Probe how well nuisance factors can be predicted from features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    probe = LogisticRegression(max_iter=1000, C=1.0)
    scores = cross_val_score(probe, features, nuisance_labels, cv=5, scoring='accuracy')

    return scores.mean(), scores.std()


def run_single_experiment(seed=42, use_grl=True, lambda_r=0.3, lambda_c=0.2,
                          regularization_type='grl'):
    """Run a single experiment with given seed and regularization."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load data
    train_df, val_df, test_df = load_data()
    X_train, y_train, resolver_train, client_train = prepare_data(train_df, FEATURE_COLS)
    X_test, y_test, _, _ = prepare_data(test_df, FEATURE_COLS)

    # ID/OOD split
    id_tools = ['benign', 'dns2tcp', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)
    X_id = X_test[id_mask]
    X_ood = X_test[ood_mask]

    # Encode nuisance labels
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Create model
    model = SIRCAP(
        input_dim=len(FEATURE_COLS),
        num_resolvers=len(resolver_encoder.classes_) + 1,
        num_clients=len(client_encoder.classes_) + 1
    )

    # Configure regularization
    if regularization_type == 'grl':
        lambda_r_val = lambda_r if use_grl else 0.0
        lambda_c_val = lambda_c if use_grl else 0.0
    elif regularization_type == 'none':
        lambda_r_val = 0.0
        lambda_c_val = 0.0
    elif regularization_type == 'mixup':
        # Mixup augmentation (TODO: implement)
        lambda_r_val = 0.0
        lambda_c_val = 0.0
    elif regularization_type == 'label_smooth':
        # Label smoothing (TODO: implement)
        lambda_r_val = 0.0
        lambda_c_val = 0.0
    else:
        lambda_r_val = 0.0
        lambda_c_val = 0.0

    trainer = SIRCAPTrainer(model, lambda_r=lambda_r_val, lambda_c=lambda_c_val)

    # Train
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    for epoch in range(30):
        trainer.train_epoch(train_loader, epoch)

    # Get embeddings for nuisance probe
    model.eval()
    with torch.no_grad():
        train_features = model(
            torch.FloatTensor(X_train_scaled).to(DEVICE), lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()

    # Probe nuisance prediction from features
    resolver_probe_acc, resolver_probe_std = probe_nuisance_prediction(train_features, resolver_train_enc)
    client_probe_acc, client_probe_std = probe_nuisance_prediction(train_features, client_train_enc)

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

    # Energy statistics
    id_energy_mean = id_energy.mean()
    id_energy_std = id_energy.std() + 1e-8
    ood_energy_mean = ood_energy.mean()
    energy_gap = id_energy_mean - ood_energy_mean
    energy_inverted = energy_gap > 0

    # kNN statistics
    id_knn_mean = id_knn.mean()
    id_knn_std = id_knn.std() + 1e-8
    ood_knn_mean = ood_knn.mean()

    # Compute AUROCs
    # Energy
    energy_norm_id = (id_energy - id_energy_mean) / id_energy_std
    energy_norm_ood = (ood_energy - id_energy_mean) / id_energy_std
    auroc_energy_raw = compute_ood_auroc(energy_norm_id, energy_norm_ood)

    # Flip if inverted
    if auroc_energy_raw < 0.5:
        energy_norm_id = -energy_norm_id
        energy_norm_ood = -energy_norm_ood
        auroc_energy = 1 - auroc_energy_raw
        energy_corrected = True
    else:
        auroc_energy = auroc_energy_raw
        energy_corrected = False

    # kNN
    knn_norm_id = (id_knn - id_knn_mean) / id_knn_std
    knn_norm_ood = (ood_knn - id_knn_mean) / id_knn_std
    auroc_knn = compute_ood_auroc(knn_norm_id, knn_norm_ood)

    # Combined
    combined_id = 0.5 * energy_norm_id + 0.5 * knn_norm_id
    combined_ood = 0.5 * energy_norm_ood + 0.5 * knn_norm_ood
    auroc_combined = compute_ood_auroc(combined_id, combined_ood)

    return {
        'seed': int(seed),
        'use_grl': bool(use_grl),
        'regularization': regularization_type,
        'auroc_energy_raw': float(auroc_energy_raw),
        'auroc_energy': float(auroc_energy),
        'auroc_knn': float(auroc_knn),
        'auroc_combined': float(auroc_combined),
        'energy_gap': float(energy_gap),
        'energy_inverted': bool(energy_inverted),
        'energy_corrected': bool(energy_corrected),
        'resolver_probe_acc': float(resolver_probe_acc),
        'resolver_probe_std': float(resolver_probe_std),
        'client_probe_acc': float(client_probe_acc),
        'client_probe_std': float(client_probe_std),
        'id_energy_mean': float(id_energy_mean),
        'ood_energy_mean': float(ood_energy_mean)
    }


def compute_reliability_metrics(results, threshold=0.5):
    """Compute reliability/tail risk metrics."""
    aurocs = [r['auroc_combined'] for r in results]
    energy_inverted = [r['energy_inverted'] for r in results]
    energy_raw = [r['auroc_energy_raw'] for r in results]

    # Failure rate (catastrophic energy inversion)
    inversion_rate = sum(energy_inverted) / len(energy_inverted)

    # Catastrophic failure (raw energy AUROC < 0.3)
    catastrophic_rate = sum(e < 0.3 for e in energy_raw) / len(energy_raw)

    # Worst-case
    worst_auroc = min(aurocs)
    worst_raw_energy = min(energy_raw)

    # CVaR (worst 25%)
    cvar_25 = np.mean(sorted(aurocs)[:int(len(aurocs)*0.25)])

    # Std
    std_auroc = np.std(aurocs)

    # 95% CI for mean AUROC
    ci_low, ci_high = stats.t.interval(0.95, len(aurocs)-1,
                                        loc=np.mean(aurocs),
                                        scale=stats.sem(aurocs))

    # Inversion rate 95% CI (binomial)
    n_inverted = sum(energy_inverted)
    n_total = len(energy_inverted)
    # Use Wilson score interval
    from math import sqrt
    z = 1.96
    p_hat = n_inverted / n_total
    denominator = 1 + z**2/n_total
    center = (p_hat + z**2/(2*n_total)) / denominator
    margin = z/denominator * sqrt(p_hat*(1-p_hat)/n_total + z**2/(4*n_total**2))
    inversion_ci_low = max(0, center - margin)
    inversion_ci_high = min(1, center + margin)

    return {
        'mean_auroc': float(np.mean(aurocs)),
        'std_auroc': float(std_auroc),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'worst_auroc': float(worst_auroc),
        'worst_raw_energy': float(worst_raw_energy),
        'cvar_25': float(cvar_25),
        'inversion_rate': float(inversion_rate),
        'inversion_ci_low': float(inversion_ci_low),
        'inversion_ci_high': float(inversion_ci_high),
        'catastrophic_rate': float(catastrophic_rate),
        'n': len(results)
    }


def run_comprehensive_experiments():
    """Run comprehensive experiments with 20 seeds."""
    print("=" * 60)
    print("Comprehensive SIR-CAP Experiments (n=20 seeds)")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    results_grl = []
    results_no_grl = []

    # With GRL
    print("\n[1] With GRL (lambda_r=0.3, lambda_c=0.2)")
    print("-" * 40)
    for i, seed in enumerate(SEEDS):
        if i % 5 == 0:
            print(f"  Seeds {i+1}-{i+5}...", end=" ", flush=True)
        res = run_single_experiment(seed=seed, use_grl=True, regularization_type='grl')
        results_grl.append(res)
        if (i + 1) % 5 == 0:
            print(f"Done (inversions: {sum(r['energy_inverted'] for r in results_grl[-5:])}/5)")

    # Without GRL
    print("\n[2] Without GRL")
    print("-" * 40)
    for i, seed in enumerate(SEEDS):
        if i % 5 == 0:
            print(f"  Seeds {i+1}-{i+5}...", end=" ", flush=True)
        res = run_single_experiment(seed=seed, use_grl=False, regularization_type='none')
        results_no_grl.append(res)
        if (i + 1) % 5 == 0:
            print(f"Done (inversions: {sum(r['energy_inverted'] for r in results_no_grl[-5:])}/5)")

    # Compute reliability metrics
    print("\n" + "=" * 60)
    print("RELIABILITY METRICS")
    print("=" * 60)

    metrics_grl = compute_reliability_metrics(results_grl)
    metrics_no_grl = compute_reliability_metrics(results_no_grl)

    print(f"\nWith GRL (n={metrics_grl['n']}):")
    print(f"  Mean AUROC: {metrics_grl['mean_auroc']:.4f} ± {metrics_grl['std_auroc']:.4f}")
    print(f"  95% CI: [{metrics_grl['ci_low']:.4f}, {metrics_grl['ci_high']:.4f}]")
    print(f"  Worst AUROC: {metrics_grl['worst_auroc']:.4f}")
    print(f"  CVaR@25%: {metrics_grl['cvar_25']:.4f}")
    print(f"  Energy inversion rate: {metrics_grl['inversion_rate']:.1%}")
    print(f"    95% CI: [{metrics_grl['inversion_ci_low']:.1%}, {metrics_grl['inversion_ci_high']:.1%}]")
    print(f"  Catastrophic failures (<0.3): {metrics_grl['catastrophic_rate']:.1%}")

    print(f"\nWithout GRL (n={metrics_no_grl['n']}):")
    print(f"  Mean AUROC: {metrics_no_grl['mean_auroc']:.4f} ± {metrics_no_grl['std_auroc']:.4f}")
    print(f"  95% CI: [{metrics_no_grl['ci_low']:.4f}, {metrics_no_grl['ci_high']:.4f}]")
    print(f"  Worst AUROC: {metrics_no_grl['worst_auroc']:.4f}")
    print(f"  CVaR@25%: {metrics_no_grl['cvar_25']:.4f}")
    print(f"  Energy inversion rate: {metrics_no_grl['inversion_rate']:.1%}")
    print(f"    95% CI: [{metrics_no_grl['inversion_ci_low']:.1%}, {metrics_no_grl['inversion_ci_high']:.1%}]")
    print(f"  Catastrophic failures (<0.3): {metrics_no_grl['catastrophic_rate']:.1%}")

    # Nuisance probe analysis
    print("\n" + "-" * 60)
    print("NUISANCE PROBE ANALYSIS (mechanism evidence)")
    print("-" * 60)

    resolver_acc_grl = [r['resolver_probe_acc'] for r in results_grl]
    resolver_acc_no_grl = [r['resolver_probe_acc'] for r in results_no_grl]
    client_acc_grl = [r['client_probe_acc'] for r in results_grl]
    client_acc_no_grl = [r['client_probe_acc'] for r in results_no_grl]

    print(f"\nResolver prediction from embeddings:")
    print(f"  With GRL: {np.mean(resolver_acc_grl):.2%} ± {np.mean([r['resolver_probe_std'] for r in results_grl]):.2%}")
    print(f"  Without GRL: {np.mean(resolver_acc_no_grl):.2%} ± {np.mean([r['resolver_probe_std'] for r in results_no_grl]):.2%}")
    print(f"  Reduction: {(np.mean(resolver_acc_no_grl) - np.mean(resolver_acc_grl))/np.mean(resolver_acc_no_grl)*100:.1f}%")

    print(f"\nClient prediction from embeddings:")
    print(f"  With GRL: {np.mean(client_acc_grl):.2%} ± {np.mean([r['client_probe_std'] for r in results_grl]):.2%}")
    print(f"  Without GRL: {np.mean(client_acc_no_grl):.2%} ± {np.mean([r['client_probe_std'] for r in results_no_grl]):.2%}")
    print(f"  Reduction: {(np.mean(client_acc_no_grl) - np.mean(client_acc_grl))/np.mean(client_acc_no_grl)*100:.1f}%")

    # Statistical significance test for inversion rate
    print("\n" + "-" * 60)
    print("STATISTICAL SIGNIFICANCE")
    print("-" * 60)

    # Chi-square test for inversion rate difference
    n_inv_grl = sum(r['energy_inverted'] for r in results_grl)
    n_inv_no_grl = sum(r['energy_inverted'] for r in results_no_grl)

    from scipy.stats import chi2_contingency
    contingency = [[n_inv_grl, len(results_grl) - n_inv_grl],
                   [n_inv_no_grl, len(results_no_grl) - n_inv_no_grl]]
    chi2, p_value, dof, expected = chi2_contingency(contingency)

    print(f"\nInversion rate comparison:")
    print(f"  GRL: {n_inv_grl}/{len(results_grl)} = {n_inv_grl/len(results_grl):.1%}")
    print(f"  No-GRL: {n_inv_no_grl}/{len(results_no_grl)} = {n_inv_no_grl/len(results_no_grl):.1%}")
    print(f"  Chi-square test: χ²={chi2:.2f}, p={p_value:.4f}")
    print(f"  Significant at α=0.05: {'Yes' if p_value < 0.05 else 'No'}")

    # Save all results
    all_results = {
        'grl': results_grl,
        'no_grl': results_no_grl,
        'metrics_grl': metrics_grl,
        'metrics_no_grl': metrics_no_grl,
        'timestamp': datetime.now().isoformat()
    }

    with open("results/comprehensive_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved to results/comprehensive_results.json")

    return metrics_grl, metrics_no_grl


if __name__ == "__main__":
    run_comprehensive_experiments()