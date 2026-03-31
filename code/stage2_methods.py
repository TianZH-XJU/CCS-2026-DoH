#!/usr/bin/env python3
"""
Stage 2: Methods That Might Actually Work
==========================================

Implements:
1. Energy-bounded fine-tuning (margin loss)
2. Outlier Exposure (OE)
3. ODIN (temperature + input perturbation)
4. Mahalanobis distance detector
5. Deep ensemble

Author: CCS 2026 Auto-Review Loop
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.covariance import LedoitWolf
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SEEDS = [42, 123, 456, 789, 1024, 2024, 3000, 4000, 5000, 6000]


class MLP(nn.Module):
    """MLP with feature extraction."""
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


class EnergyMarginLoss(nn.Module):
    """Loss that enforces E_ID < E_OOD."""
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, id_logits, ood_logits):
        id_energy = -torch.logsumexp(id_logits, dim=1)
        ood_energy = -torch.logsumexp(ood_logits, dim=1)

        # We want: id_energy < ood_energy - margin
        # Loss: max(0, id_energy - ood_energy + margin)
        loss = F.relu(id_energy.mean() - ood_energy.mean() + self.margin)
        return loss


def train_with_energy_margin(model, X_train, y_train, X_ood_proxy, epochs=30, margin=1.0, seed=42):
    """Train with energy margin regularization."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cls_criterion = nn.CrossEntropyLoss()
    margin_criterion = EnergyMarginLoss(margin=margin)

    # Sample proxy OOD from training data with noise
    if len(X_ood_proxy) > 1000:
        idx = np.random.choice(len(X_ood_proxy), 1000, replace=False)
        X_ood_sample = X_ood_proxy[idx]
    else:
        X_ood_sample = X_ood_proxy

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            # Random batch of proxy OOD
            ood_idx = np.random.choice(len(X_ood_sample), min(len(X_batch), len(X_ood_sample)))
            X_ood_batch = torch.FloatTensor(X_ood_sample[ood_idx]).to(DEVICE)

            optimizer.zero_grad()

            id_logits = model(X_batch)
            ood_logits = model(X_ood_batch)

            cls_loss = cls_criterion(id_logits, y_batch)
            margin_loss = margin_criterion(id_logits, ood_logits)

            loss = cls_loss + 0.1 * margin_loss

            loss.backward()
            optimizer.step()

    return model


def train_with_outlier_exposure(model, X_train, y_train, X_outlier, epochs=30, oe_weight=0.5, seed=42):
    """Train with outlier exposure."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cls_criterion = nn.CrossEntropyLoss()

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            # Sample outliers
            outlier_idx = np.random.choice(len(X_outlier), min(len(X_batch), len(X_outlier)))
            X_oe = torch.FloatTensor(X_outlier[outlier_idx]).to(DEVICE)

            optimizer.zero_grad()

            # Classification loss
            logits = model(X_batch)
            cls_loss = cls_criterion(logits, y_batch)

            # OE loss: push outlier energy up
            oe_logits = model(X_oe)
            oe_energy = -torch.logsumexp(oe_logits, dim=1)

            # We want high energy for outliers (uniform distribution)
            # KL divergence from uniform
            oe_probs = F.softmax(oe_logits, dim=1)
            uniform = torch.ones_like(oe_probs) / oe_probs.shape[1]
            oe_loss = F.kl_div(oe_probs.log(), uniform, reduction='batchmean')

            loss = cls_loss + oe_weight * oe_loss

            loss.backward()
            optimizer.step()

    return model


class ODINDetector:
    """ODIN: Out-of-Distribution detector with temperature and perturbation."""

    def __init__(self, model, temperature=1000.0, magnitude=0.0014):
        self.model = model
        self.temperature = temperature
        self.magnitude = magnitude

    def get_score(self, X):
        """Get ODIN score (higher = more ID)."""
        self.model.eval()

        X_t = torch.FloatTensor(X).to(DEVICE)
        X_t.requires_grad = True

        # Forward pass
        logits = self.model(X_t) / self.temperature

        # Get max softmax score
        max_score = F.softmax(logits, dim=1).max(dim=1)[0]

        # Gradient-based perturbation
        loss = -max_score.mean()
        loss.backward()

        # Perturb input
        gradient = X_t.grad.data
        X_perturbed = X_t - self.magnitude * gradient.sign()

        # Forward pass with perturbed input
        with torch.no_grad():
            logits_perturbed = self.model(X_perturbed) / self.temperature
            scores = F.softmax(logits_perturbed, dim=1).max(dim=1).cpu().numpy()

        return scores


class MahalanobisDetector:
    """Mahalanobis distance-based OOD detector."""

    def __init__(self, model):
        self.model = model
        self.class_means = {}
        self.precision = None

    def fit(self, X_train, y_train):
        """Fit class-conditional Gaussians."""
        self.model.eval()

        with torch.no_grad():
            features = self.model.get_features(torch.FloatTensor(X_train).to(DEVICE)).cpu().numpy()

        # Compute class means
        for c in np.unique(y_train):
            self.class_means[c] = features[y_train == c].mean(axis=0)

        # Compute shared covariance
        cov = np.cov(features.T)
        self.precision = np.linalg.inv(cov + 1e-6 * np.eye(cov.shape[0]))

    def get_score(self, X):
        """Get minimum Mahalanobis distance to class centers (lower = more ID)."""
        self.model.eval()

        with torch.no_grad():
            features = self.model.get_features(torch.FloatTensor(X).to(DEVICE)).cpu().numpy()

        scores = []
        for f in features:
            min_dist = float('inf')
            for c, mean in self.class_means.items():
                diff = f - mean
                dist = diff @ self.precision @ diff.T
                min_dist = min(min_dist, dist)
            scores.append(min_dist)

        return np.array(scores)


def train_ensemble(X_train, y_train, n_models=5, epochs=30, seed=42):
    """Train deep ensemble."""
    models = []
    for i in range(n_models):
        torch.manual_seed(seed + i)
        model = MLP(input_dim=X_train.shape[1])
        model = train_model(model, X_train, y_train, epochs=epochs)
        models.append(model)
    return models


def train_model(model, X_train, y_train, epochs=30):
    """Basic training."""
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

    return model


def compute_energy(model, X):
    """Compute energy score."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X).to(DEVICE))
        energy = -torch.logsumexp(logits, dim=1).cpu().numpy()
    return energy


def evaluate_method(model, X_id, X_ood, method_name, X_train=None, y_train=None):
    """Evaluate OOD detection method."""
    model.eval()

    if method_name == 'energy':
        id_scores = compute_energy(model, X_id)
        ood_scores = compute_energy(model, X_ood)
        # Lower energy = more ID, so we negate
        id_scores = -id_scores
        ood_scores = -ood_scores

    elif method_name == 'odin':
        detector = ODINDetector(model)
        id_scores = detector.get_score(X_id)
        ood_scores = detector.get_score(X_ood)

    elif method_name == 'mahalanobis':
        detector = MahalanobisDetector(model)
        detector.fit(X_train, y_train)
        id_scores = -detector.get_score(X_id)  # Negate so higher = more ID
        ood_scores = -detector.get_score(X_ood)

    elif method_name == 'softmax':
        with torch.no_grad():
            id_logits = model(torch.FloatTensor(X_id).to(DEVICE))
            ood_logits = model(torch.FloatTensor(X_ood).to(DEVICE))
            id_scores = F.softmax(id_logits, dim=1).max(dim=1).cpu().numpy()
            ood_scores = F.softmax(ood_logits, dim=1).max(dim=1).cpu().numpy()

    else:
        raise ValueError(f"Unknown method: {method_name}")

    # Compute metrics
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])

    auroc = roc_auc_score(labels, scores)
    aupr = average_precision_score(labels, scores)

    fpr, tpr, _ = roc_curve(labels, scores)
    fpr95_idx = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[fpr95_idx] if fpr95_idx < len(fpr) else 1.0

    # Energy inversion check
    id_energy = compute_energy(model, X_id)
    ood_energy = compute_energy(model, X_ood)
    energy_gap = id_energy.mean() - ood_energy.mean()
    energy_inverted = energy_gap > 0

    return {
        'method': method_name,
        'auroc': float(auroc),
        'aupr': float(aupr),
        'fpr95': float(fpr95),
        'energy_gap': float(energy_gap),
        'energy_inverted': bool(energy_inverted)
    }


FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


def load_and_prepare_data(seed=42):
    """Load real data and prepare splits."""
    l3_path = Path('data/l3-total-add.csv')
    df = pd.read_csv(l3_path)

    # Extract features
    features = pd.DataFrame()
    features['duration'] = df['Duration'].astype(float)
    features['ps_mean'] = df['PacketLengthMean']
    features['ps_std'] = df['PacketLengthStandardDeviation']
    features['ps_median'] = df['PacketLengthMedian']
    features['ps_min'] = df['PacketLengthMedian'] - 2 * df['PacketLengthStandardDeviation']
    features['ps_max'] = df['PacketLengthMedian'] + 2 * df['PacketLengthStandardDeviation']
    features['piat_mean'] = df['PacketTimeMean']
    features['piat_std'] = df['PacketTimeStandardDeviation']
    features['piat_median'] = df['PacketTimeMedian']
    features['piat_min'] = df['PacketTimeMedian'] - 2 * df['PacketTimeStandardDeviation']
    features['piat_max'] = df['PacketTimeMedian'] + 2 * df['PacketTimeStandardDeviation']
    features['byte_rate'] = (df['FlowBytesSent'] + df['FlowBytesReceived']) / (df['Duration'] + 1e-6)
    features['pkt_rate'] = features['byte_rate'] / (features['ps_mean'] + 1e-6)
    features['num_packets'] = features['pkt_rate'] * features['duration']
    features['up_ratio'] = df['FlowBytesSent'] / (df['FlowBytesSent'] + df['FlowBytesReceived'] + 1e-6)
    features['down_ratio'] = df['FlowBytesReceived'] / (df['FlowBytesSent'] + df['FlowBytesReceived'] + 1e-6)
    features['ps_q1'] = features['ps_median'] - 0.6745 * features['ps_std']
    features['ps_q3'] = features['ps_median'] + 0.6745 * features['ps_std']
    features['piat_q1'] = features['piat_median'] - 0.6745 * features['piat_std']
    features['piat_q3'] = features['piat_median'] + 0.6745 * features['piat_std']
    features['ps_up_mean'] = df['FlowBytesSent'] / (features['num_packets'] * features['up_ratio'] + 1e-6)
    features['ps_down_mean'] = df['FlowBytesReceived'] / (features['num_packets'] * features['down_ratio'] + 1e-6)
    features['num_up'] = features['num_packets'] * features['up_ratio']
    features['num_down'] = features['num_packets'] * features['down_ratio']

    features['tool'] = df['Label']
    features['label'] = 1

    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)
    for col in features.columns:
        if col not in ['tool', 'label']:
            features[col] = features[col].clip(lower=0)

    # Create splits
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

    avail_features = [c for c in FEATURE_COLS if c in train_df.columns]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[avail_features].values)
    X_id = scaler.transform(test_id_df[avail_features].values)
    X_ood = scaler.transform(test_ood_df[avail_features].values)
    y_train = train_df['label'].values

    return X_train, y_train, X_id, X_ood


def main():
    """Run Stage 2 method comparison."""
    print("=" * 60)
    print("Stage 2: Method Comparison on Real Data")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    all_results = {}

    methods = ['baseline', 'energy_margin', 'outlier_exposure', 'odin', 'mahalanobis']

    for seed in SEEDS:
        print(f"\n[Seed {seed}]")
        print("-" * 40)

        X_train, y_train, X_id, X_ood = load_and_prepare_data(seed)

        for method in methods:
            print(f"  {method}...", end=" ", flush=True)

            try:
                if method == 'baseline':
                    model = MLP(input_dim=X_train.shape[1])
                    model = train_model(model, X_train, y_train)

                elif method == 'energy_margin':
                    model = MLP(input_dim=X_train.shape[1])
                    # Use part of training as proxy OOD
                    n_proxy = min(500, len(X_train) // 4)
                    proxy_idx = np.random.choice(len(X_train), n_proxy, replace=False)
                    X_proxy = X_train[proxy_idx] + np.random.randn(*X_train[proxy_idx].shape) * 0.1
                    model = train_with_energy_margin(model, X_train, y_train, X_proxy, seed=seed)

                elif method == 'outlier_exposure':
                    model = MLP(input_dim=X_train.shape[1])
                    # Use part of training with noise as outlier
                    n_outlier = min(500, len(X_train) // 4)
                    outlier_idx = np.random.choice(len(X_train), n_outlier, replace=False)
                    X_outlier = X_train[outlier_idx] + np.random.randn(*X_train[outlier_idx].shape) * 0.5
                    model = train_with_outlier_exposure(model, X_train, y_train, X_outlier, seed=seed)

                elif method == 'odin':
                    model = MLP(input_dim=X_train.shape[1])
                    model = train_model(model, X_train, y_train)

                elif method == 'mahalanobis':
                    model = MLP(input_dim=X_train.shape[1])
                    model = train_model(model, X_train, y_train)

                result = evaluate_method(model, X_id, X_ood, method, X_train, y_train)
                result['seed'] = seed

                if method not in all_results:
                    all_results[method] = []
                all_results[method].append(result)

                print(f"AUROC={result['auroc']:.4f}, Inv={result['energy_inverted']}")

            except Exception as e:
                print(f"Error: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for method in methods:
        if method in all_results:
            aurocs = [r['auroc'] for r in all_results[method]]
            invs = [r['energy_inverted'] for r in all_results[method]]
            print(f"\n{method.upper()}:")
            print(f"  AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
            print(f"  Inversion rate: {sum(invs)}/{len(invs)} ({sum(invs)/len(invs)*100:.0f}%)")

    # Save
    with open('results/stage2_methods.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nSaved to results/stage2_methods.json")


if __name__ == "__main__":
    main()