#!/usr/bin/env python3
"""
SIR-CAP: Shift-Invariant Representation with Conformal Abstention
==================================================================

Main contribution for CCS 2026 paper.

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

# Configuration
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# Gradient Reversal Layer
# =============================================================================

class GradientReversalLayer(torch.autograd.Function):
    """Gradient reversal layer for domain adaptation."""

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_=1.0):
    return GradientReversalLayer.apply(x, lambda_)


# =============================================================================
# SIR-CAP Model
# =============================================================================

class SIRCAP(nn.Module):
    """
    Shift-Invariant Representation with Conformal Abstention for DoH security.

    Architecture:
    - Shared encoder: learns invariant features
    - Main classifier head: benign vs malicious
    - Nuisance heads: predict resolver/client (with gradient reversal)
    """

    def __init__(self, input_dim: int = 24, hidden_dims: list = [128, 128, 64],
                 num_classes: int = 2, num_resolvers: int = 10,
                 num_clients: int = 5, dropout: float = 0.2):
        super().__init__()

        # Shared encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*encoder_layers)

        # Embedding dimension
        self.embed_dim = hidden_dims[-1]

        # Main classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

        # Nuisance heads (with gradient reversal during training)
        self.resolver_head = nn.Linear(self.embed_dim, num_resolvers)
        self.client_head = nn.Linear(self.embed_dim, num_clients)

    def forward(self, x, lambda_r=0.0, lambda_c=0.0):
        """
        Forward pass with optional gradient reversal.

        Args:
            x: input features
            lambda_r: resolver reversal strength (0 = disabled)
            lambda_c: client reversal strength (0 = disabled)
        """
        # Shared representation
        features = self.encoder(x)

        # Main classification
        logits = self.classifier(features)

        # Nuisance predictions (with optional gradient reversal)
        if lambda_r > 0:
            resolver_features = grad_reverse(features, lambda_r)
        else:
            resolver_features = features

        if lambda_c > 0:
            client_features = grad_reverse(features, lambda_c)
        else:
            client_features = features

        resolver_logits = self.resolver_head(resolver_features)
        client_logits = self.client_head(client_features)

        return {
            'logits': logits,
            'features': features,
            'resolver_logits': resolver_logits,
            'client_logits': client_logits
        }

    def get_embedding(self, x):
        """Get learned embedding for OOD detection."""
        return self.encoder(x)


# =============================================================================
# Training Function
# =============================================================================

class SIRCAPTrainer:
    """Trainer for SIR-CAP model."""

    def __init__(self, model, lr: float = 1e-3, weight_decay: float = 1e-4,
                 lambda_r: float = 0.3, lambda_c: float = 0.2):
        self.model = model.to(DEVICE)
        self.lambda_r = lambda_r
        self.lambda_c = lambda_c

        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Loss functions
        self.cls_criterion = nn.CrossEntropyLoss()
        self.nuisance_criterion = nn.CrossEntropyLoss()

    def train_epoch(self, train_loader, epoch: int):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        cls_correct = 0
        total = 0

        for X_batch, y_batch, resolver_batch, client_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            resolver_batch = resolver_batch.to(DEVICE)
            client_batch = client_batch.to(DEVICE)

            self.optimizer.zero_grad()

            # Forward pass with gradient reversal
            outputs = self.model(
                X_batch,
                lambda_r=self.lambda_r,
                lambda_c=self.lambda_c
            )

            # Compute losses
            cls_loss = self.cls_criterion(outputs['logits'], y_batch)
            resolver_loss = self.nuisance_criterion(outputs['resolver_logits'], resolver_batch)
            client_loss = self.nuisance_criterion(outputs['client_logits'], client_batch)

            # Total loss
            loss = cls_loss + self.lambda_r * resolver_loss + self.lambda_c * client_loss

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            cls_correct += (outputs['logits'].argmax(dim=1) == y_batch).sum().item()
            total += y_batch.size(0)

        return total_loss / len(train_loader), cls_correct / total

    @torch.no_grad()
    def evaluate(self, val_loader):
        """Evaluate on validation set."""
        self.model.eval()

        all_probs = []
        all_preds = []
        all_labels = []
        all_features = []

        for X_batch, y_batch, _, _ in val_loader:
            X_batch = X_batch.to(DEVICE)

            outputs = self.model(X_batch, lambda_r=0, lambda_c=0)

            probs = F.softmax(outputs['logits'], dim=1)
            preds = outputs['logits'].argmax(dim=1)

            all_probs.append(probs[:, 1].cpu())
            all_preds.append(preds.cpu())
            all_labels.append(y_batch)
            all_features.append(outputs['features'].cpu())

        all_probs = torch.cat(all_probs).numpy()
        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()
        all_features = torch.cat(all_features).numpy()

        acc = accuracy_score(all_labels, all_preds)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.5

        return {
            'accuracy': acc,
            'auc': auc,
            'probs': all_probs,
            'features': all_features
        }


# =============================================================================
# OOD Detection with SIR-CAP
# =============================================================================

def compute_sircap_ood_score(model, X, scaler, train_features, k: int = 50,
                              energy_mean=None, energy_std=None,
                              knn_mean=None, knn_std=None):
    """
    Compute combined OOD score for SIR-CAP.

    Combines:
    1. Energy score
    2. k-NN distance in embedding space

    IMPORTANT: Normalization statistics should come from ID calibration set only.
    """
    model.eval()

    if scaler is not None:
        X = scaler.transform(X)

    X_t = torch.FloatTensor(X).to(DEVICE)

    with torch.no_grad():
        outputs = model(X_t, lambda_r=0, lambda_c=0)

        # Energy score
        logits = outputs['logits']
        energy = -torch.logsumexp(logits, dim=1).cpu().numpy()

        # k-NN distance
        test_features = outputs['features'].cpu().numpy()

        # Compute distances to training features
        from sklearn.neighbors import NearestNeighbors
        knn = NearestNeighbors(n_neighbors=min(k, len(train_features)))
        knn.fit(train_features)
        distances, _ = knn.kneighbors(test_features)
        knn_score = distances.mean(axis=1)

    # Use provided calibration statistics (from ID data only)
    if energy_mean is None:
        energy_mean = energy.mean()
        energy_std = energy.std() + 1e-8
    if knn_mean is None:
        knn_mean = knn_score.mean()
        knn_std = knn_score.std() + 1e-8

    # Normalize using ID calibration statistics
    energy_norm = (energy - energy_mean) / energy_std
    knn_norm = (knn_score - knn_mean) / knn_std

    combined_score = 0.5 * energy_norm + 0.5 * knn_norm

    return combined_score, energy, knn_score, energy_mean, energy_std, knn_mean, knn_std


# =============================================================================
# Conformal Abstention
# =============================================================================

def fit_conformal(scores, labels, alpha: float = 0.1):
    """
    Fit conformal threshold for abstention.

    Args:
        scores: OOD scores (higher = more uncertain)
        labels: ID labels (1 for ID samples)
        alpha: target miscoverage rate
    """
    id_scores = scores[labels == 1]
    n = len(id_scores)

    # Quantile for (1-alpha) coverage
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)

    threshold = np.quantile(id_scores, q_level)

    return threshold


def predict_with_abstention(probs, ood_scores, threshold: float,
                            class_threshold: float = 0.5):
    """
    Make predictions with abstention option.

    Returns:
        predictions (0, 1, or -1 for abstain)
        abstain_mask
    """
    abstain_mask = ood_scores > threshold

    predictions = (probs > class_threshold).astype(int)
    predictions[abstain_mask] = -1  # Abstain

    return predictions, abstain_mask


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function."""
    print("=" * 60)
    print("SIR-CAP: Shift-Invariant Representation with Conformal Abstention")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # This will be called with actual data
    print("\nSIR-CAP model initialized. Ready for training with labeled data.")


if __name__ == "__main__":
    main()