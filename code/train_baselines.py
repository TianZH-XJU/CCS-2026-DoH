#!/usr/bin/env python3
"""
Baseline Models for Open-Set DoH Tunnel Detection
===================================================

Implements:
- XGBoost classifier
- MLP classifier
- OOD detection baselines (Max-softmax, Energy, Conformal)

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import time
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Configuration
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Feature columns (28 statistical features)
FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


# =============================================================================
# MLP Model
# =============================================================================

class MLP(nn.Module):
    """Multi-layer perceptron for DoH classification."""

    def __init__(self, input_dim: int = 24, hidden_dims: list = [128, 128, 64],
                 num_classes: int = 2, dropout: float = 0.2):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

    def get_features(self, x):
        """Get penultimate layer features."""
        for layer in self.network[:-1]:
            x = layer(x)
        return x


class EnergyLoss(nn.Module):
    """Energy-based loss for OOD detection."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, logits, labels):
        # Standard cross-entropy
        ce_loss = nn.functional.cross_entropy(logits, labels)

        # Energy regularization
        energy = -torch.logsumexp(logits, dim=1)
        energy_loss = torch.mean(torch.relu(energy - self.margin))

        return ce_loss + 0.1 * energy_loss


# =============================================================================
# XGBoost Baseline
# =============================================================================

def train_xgboost(X_train, y_train, X_val, y_val) -> xgb.XGBClassifier:
    """Train XGBoost classifier."""
    print("Training XGBoost...")

    model = xgb.XGBClassifier(
        max_depth=8,
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric='auc',
        tree_method='hist',
        random_state=RANDOM_SEED,
        use_label_encoder=False
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=30,
        verbose=False
    )

    return model


# =============================================================================
# MLP Training
# =============================================================================

def train_mlp(X_train, y_train, X_val, y_val,
              epochs: int = 20, batch_size: int = 4096,
              lr: float = 1e-3) -> Tuple[MLP, StandardScaler]:
    """Train MLP classifier."""
    print("Training MLP...")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train_scaled)
    y_train_t = torch.LongTensor(y_train.values if hasattr(y_train, 'values') else y_train)
    X_val_t = torch.FloatTensor(X_val_scaled)
    y_val_t = torch.LongTensor(y_val.values if hasattr(y_val, 'values') else y_val)

    # Create data loader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    input_dim = X_train.shape[1]
    model = MLP(input_dim=input_dim).to(DEVICE)

    # Optimizer and loss
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_auc = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t.to(DEVICE))
            val_probs = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()
            val_auc = roc_auc_score(y_val_t.numpy(), val_probs)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_state = model.state_dict().copy()

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: Loss={train_loss/len(train_loader):.4f}, Val AUC={val_auc:.4f}")

    # Load best model
    model.load_state_dict(best_model_state)

    return model, scaler


# =============================================================================
# OOD Detection Methods
# =============================================================================

def compute_max_softmax_score(model, X, scaler=None):
    """Compute max-softmax OOD score."""
    if scaler is not None:
        X = scaler.transform(X)

    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X).to(DEVICE)
        logits = model(X_t)
        probs = torch.softmax(logits, dim=1)
        max_probs = probs.max(dim=1)[0].cpu().numpy()

    # OOD score = 1 - max_prob (higher = more OOD)
    return 1 - max_probs


def compute_energy_score(model, X, scaler=None):
    """Compute energy OOD score."""
    if scaler is not None:
        X = scaler.transform(X)

    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X).to(DEVICE)
        logits = model(X_t)
        energy = -torch.logsumexp(logits, dim=1).cpu().numpy()

    return energy


def compute_xgboost_ood_score(model, X):
    """Compute OOD score for XGBoost based on max probability."""
    probs = model.predict_proba(X)
    max_probs = probs.max(axis=1)
    return 1 - max_probs


def conformal_threshold(scores, labels, alpha=0.1):
    """Compute conformal prediction threshold."""
    # scores for ID samples
    id_scores = scores[labels == 1]  # Assuming 1 = ID
    n = len(id_scores)

    # Quantile-based threshold
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    threshold = np.quantile(id_scores, q_level)

    return threshold


# =============================================================================
# Evaluation Functions
# =============================================================================

def evaluate_classifier(model, X_test, y_test, model_type='xgboost', scaler=None):
    """Evaluate classifier performance."""
    if model_type == 'xgboost':
        probs = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
    else:
        if scaler is not None:
            X_test = scaler.transform(X_test)
        model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test).to(DEVICE)
            logits = model(X_t)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()

    metrics = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, zero_division=0),
        'recall': recall_score(y_test, preds, zero_division=0),
        'f1': f1_score(y_test, preds, zero_division=0),
        'auc': roc_auc_score(y_test, probs),
        'aupr': average_precision_score(y_test, probs)
    }

    # TPR at different FPR thresholds
    fpr, tpr, _ = roc_curve(y_test, probs)
    for target_fpr in [0.01, 0.05, 0.1]:
        idx = np.argmin(np.abs(fpr - target_fpr))
        metrics[f'tpr@{int(target_fpr*100)}%fpr'] = tpr[idx]

    return metrics, probs, preds


def evaluate_ood_detection(ood_scores, id_labels, ood_labels=None):
    """Evaluate OOD detection performance."""
    # id_labels: 1 for ID, 0 for OOD
    if ood_labels is not None:
        labels = np.concatenate([np.ones(len(id_labels)), np.zeros(len(ood_labels))])
        scores = np.concatenate([id_labels, ood_labels])
    else:
        labels = id_labels
        scores = ood_scores

    # AUROC for OOD detection
    auroc = roc_auc_score(labels, -scores)  # Lower score = more ID

    # FPR@95%TPR
    fpr, tpr, _ = roc_curve(labels, -scores)
    idx_95_tpr = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[idx_95_tpr]

    # AUPR
    aupr = average_precision_score(labels, -scores)

    return {
        'auroc': auroc,
        'fpr95': fpr95,
        'aupr': aupr
    }


# =============================================================================
# Main Training Script
# =============================================================================

def main():
    """Main training pipeline."""
    print("=" * 60)
    print("DoH Tunnel Detection - Baseline Training")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # Load processed data
    data_path = Path("processed")

    # Try to load XAKK data for testing
    xakk_path = data_path / "xakk_benign_doh.csv"
    if xakk_path.exists():
        print(f"\nLoading XAKK data from {xakk_path}")
        xakk_df = pd.read_csv(xakk_path)
        print(f"  Loaded {len(xakk_df)} flows")
        print(f"  Columns: {list(xakk_df.columns)[:10]}...")
    else:
        print("XAKK data not found. Run preprocess.py first.")

    print("\n" + "=" * 60)
    print("To train models, provide labeled training data.")
    print("Run preprocess.py to generate training splits.")
    print("=" * 60)


if __name__ == "__main__":
    main()