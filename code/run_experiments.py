#!/usr/bin/env python3
"""
Full Experiment Runner for DoH Tunnel Detection
================================================

Runs all experiments:
1. Closed-world baselines (XGBoost, MLP)
2. Shift experiments (resolver, client, tool)
3. OOD detection baselines
4. SIR-CAP method
5. Ablations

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

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Import our modules
from sircap import SIRCAP, SIRCAPTrainer, compute_sircap_ood_score, fit_conformal

# Configuration
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Feature columns
FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]

# Results storage
RESULTS = {}

def log(message: str):
    """Log message with timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")


# =============================================================================
# Data Loading
# =============================================================================

def load_data(data_type: str = 'synthetic') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed data."""
    data_dir = Path("processed")

    if data_type == 'synthetic':
        train_df = pd.read_csv(data_dir / "synthetic_train.csv")
        val_df = pd.read_csv(data_dir / "synthetic_val.csv")
        test_df = pd.read_csv(data_dir / "synthetic_test.csv")
    elif data_type == 'real':
        # Use improved dataset with XAKK benign data
        train_df = pd.read_csv(data_dir / "train.csv")
        val_df = pd.read_csv(data_dir / "val.csv")
        test_df = pd.read_csv(data_dir / "test.csv")
    else:
        # Load real data
        train_df = pd.read_csv(data_dir / "train.csv")
        val_df = pd.read_csv(data_dir / "val.csv")
        test_df = pd.read_csv(data_dir / "test.csv")

    return train_df, val_df, test_df


def prepare_features(df: pd.DataFrame, feature_cols: List[str] = None):
    """Prepare feature matrix and labels."""
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    # Get features that exist
    available_cols = [c for c in feature_cols if c in df.columns]
    X = df[available_cols].values

    # Labels
    y = df['label'].values if 'label' in df.columns else None

    # Group info
    resolver = df['resolver'].values if 'resolver' in df.columns else None
    tool = df['tool'].values if 'tool' in df.columns else None
    client = df['client'].values if 'client' in df.columns else None

    return X, y, resolver, tool, client, available_cols


# =============================================================================
# MLP Model
# =============================================================================

class MLP(nn.Module):
    """Simple MLP for baseline."""

    def __init__(self, input_dim: int, hidden_dims: list = [128, 128, 64],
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


# =============================================================================
# Training Functions
# =============================================================================

def train_xgboost(X_train, y_train, X_val, y_val) -> Tuple[xgb.XGBClassifier, Dict]:
    """Train XGBoost classifier."""
    log("Training XGBoost...")

    model = xgb.XGBClassifier(
        max_depth=8,
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric='auc',
        tree_method='hist',
        random_state=RANDOM_SEED
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # Evaluate
    probs = model.predict_proba(X_val)[:, 1]
    preds = model.predict(X_val)

    metrics = {
        'accuracy': accuracy_score(y_val, preds),
        'auc': roc_auc_score(y_val, probs),
        'f1': f1_score(y_val, preds)
    }

    log(f"  XGBoost Val: AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}")

    return model, metrics


def train_mlp(X_train, y_train, X_val, y_val,
              epochs: int = 30, batch_size: int = 1024) -> Tuple[MLP, StandardScaler, Dict]:
    """Train MLP classifier."""
    log("Training MLP...")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Tensors
    X_train_t = torch.FloatTensor(X_train_scaled)
    y_train_t = torch.LongTensor(y_train)
    X_val_t = torch.FloatTensor(X_val_scaled)
    y_val_t = torch.LongTensor(y_val)

    # Data loader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model
    input_dim = X_train.shape[1]
    model = MLP(input_dim=input_dim).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_auc = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(X_val_t.to(DEVICE)), dim=1)[:, 1].cpu().numpy()
            auc = roc_auc_score(y_val, probs)

        if auc > best_auc:
            best_auc = auc
            best_state = model.state_dict().copy()

        if (epoch + 1) % 10 == 0:
            log(f"  Epoch {epoch+1}/{epochs}: Val AUC={auc:.4f}")

    model.load_state_dict(best_state)

    # Final metrics
    preds = (probs > 0.5).astype(int)
    metrics = {
        'accuracy': accuracy_score(y_val, preds),
        'auc': best_auc,
        'f1': f1_score(y_val, preds)
    }

    log(f"  MLP Val: AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}")

    return model, scaler, metrics


# =============================================================================
# Evaluation Functions
# =============================================================================

def evaluate_model(model, X_test, y_test, model_type: str = 'xgboost',
                   scaler: StandardScaler = None) -> Dict:
    """Evaluate model on test set."""
    if model_type == 'xgboost':
        probs = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
    else:
        model.eval()
        if scaler is not None:
            X_test = scaler.transform(X_test)
        with torch.no_grad():
            X_t = torch.FloatTensor(X_test).to(DEVICE)
            probs = F.softmax(model(X_t), dim=1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)

    metrics = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, zero_division=0),
        'recall': recall_score(y_test, preds, zero_division=0),
        'f1': f1_score(y_test, preds, zero_division=0),
        'auc': roc_auc_score(y_test, probs),
        'aupr': average_precision_score(y_test, probs)
    }

    # TPR at different FPR
    fpr, tpr, _ = roc_curve(y_test, probs)
    for target_fpr in [0.01, 0.05, 0.1]:
        idx = np.argmin(np.abs(fpr - target_fpr))
        metrics[f'tpr@{int(target_fpr*100)}%fpr'] = tpr[idx]

    return metrics, probs


def evaluate_shift(model, test_df, feature_cols, shift_type: str,
                   model_type: str = 'xgboost', scaler: StandardScaler = None) -> Dict:
    """Evaluate model under distribution shift."""

    if shift_type == 'resolver':
        # Test on each resolver
        results = {}
        for resolver in test_df['resolver'].unique():
            subset = test_df[test_df['resolver'] == resolver]
            if len(subset) > 100:
                X, y, _, _, _, _ = prepare_features(subset, feature_cols)
                metrics, _ = evaluate_model(model, X, y, model_type, scaler)
                results[resolver] = metrics
        return results

    elif shift_type == 'tool':
        # Test on each tool
        results = {}
        for tool in test_df['tool'].unique():
            subset = test_df[test_df['tool'] == tool]
            if len(subset) > 100:
                X, y, _, _, _, _ = prepare_features(subset, feature_cols)
                metrics, _ = evaluate_model(model, X, y, model_type, scaler)
                results[tool] = metrics
        return results

    return {}


def evaluate_ood_detection(model, X_id, y_id, X_ood, model_type: str = 'xgboost',
                           scaler: StandardScaler = None) -> Dict:
    """Evaluate OOD detection performance."""

    if model_type == 'xgboost':
        # Use max probability as OOD score
        probs_id = model.predict_proba(X_id)
        probs_ood = model.predict_proba(X_ood)
        scores_id = 1 - probs_id.max(axis=1)
        scores_ood = 1 - probs_ood.max(axis=1)
    else:
        model.eval()
        if scaler is not None:
            X_id = scaler.transform(X_id)
            X_ood = scaler.transform(X_ood)

        with torch.no_grad():
            logits_id = model(torch.FloatTensor(X_id).to(DEVICE))
            logits_ood = model(torch.FloatTensor(X_ood).to(DEVICE))

            # Energy score
            scores_id = -torch.logsumexp(logits_id, dim=1).cpu().numpy()
            scores_ood = -torch.logsumexp(logits_ood, dim=1).cpu().numpy()

    # OOD detection metrics
    # Higher score = more OOD
    labels = np.concatenate([np.zeros(len(scores_id)), np.ones(len(scores_ood))])
    scores = np.concatenate([scores_id, scores_ood])

    auroc = roc_auc_score(labels, scores)
    aupr = average_precision_score(labels, scores)

    # FPR@95%TPR
    fpr, tpr, _ = roc_curve(labels, scores)
    idx_95 = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[idx_95]

    return {
        'auroc': auroc,
        'aupr': aupr,
        'fpr95': fpr95
    }


# =============================================================================
# Main Experiment
# =============================================================================

def run_experiments():
    """Run all experiments."""
    log("=" * 60)
    log("DoH Tunnel Detection - Full Experiment Pipeline")
    log("=" * 60)
    log(f"Device: {DEVICE}")

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Load data
    log("\n[Phase 1] Loading data...")
    train_df, val_df, test_df = load_data('real')  # Use improved dataset with XAKK benign data

    log(f"  Train: {len(train_df)} samples")
    log(f"  Val: {len(val_df)} samples")
    log(f"  Test: {len(test_df)} samples")

    # Prepare features
    X_train, y_train, resolver_train, tool_train, client_train, feature_cols = prepare_features(train_df)
    X_val, y_val, _, _, _, _ = prepare_features(val_df, feature_cols)
    X_test, y_test, resolver_test, tool_test, client_test, _ = prepare_features(test_df, feature_cols)

    log(f"  Features: {len(feature_cols)}")

    # Encode categorical variables for SIR-CAP
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()

    resolver_train_enc = resolver_encoder.fit_transform(resolver_train) if resolver_train is not None else np.zeros(len(y_train))
    client_train_enc = client_encoder.fit_transform(client_train) if client_train is not None else np.zeros(len(y_train))

    # Results storage
    all_results = {}

    # ==========================================================================
    # Phase 2: Closed-world Baselines
    # ==========================================================================
    log("\n[Phase 2] Training closed-world baselines...")

    # XGBoost
    xgb_model, xgb_val_metrics = train_xgboost(X_train, y_train, X_val, y_val)
    all_results['xgb_val'] = xgb_val_metrics

    # MLP
    mlp_model, scaler, mlp_val_metrics = train_mlp(X_train, y_train, X_val, y_val)
    all_results['mlp_val'] = mlp_val_metrics

    # Evaluate on test
    log("\n  Evaluating on ID test set...")
    xgb_test_metrics, xgb_probs = evaluate_model(xgb_model, X_test, y_test, 'xgboost')
    mlp_test_metrics, mlp_probs = evaluate_model(mlp_model, X_test, y_test, 'mlp', scaler)

    all_results['xgb_test'] = xgb_test_metrics
    all_results['mlp_test'] = mlp_test_metrics

    log(f"  XGBoost Test: AUC={xgb_test_metrics['auc']:.4f}, Acc={xgb_test_metrics['accuracy']:.4f}")
    log(f"  MLP Test: AUC={mlp_test_metrics['auc']:.4f}, Acc={mlp_test_metrics['accuracy']:.4f}")

    # ==========================================================================
    # Phase 3: Shift Experiments
    # ==========================================================================
    log("\n[Phase 3] Evaluating under distribution shift...")

    # Resolver shift
    log("\n  Resolver shift:")
    xgb_resolver_results = evaluate_shift(xgb_model, test_df, feature_cols, 'resolver', 'xgboost')
    for resolver, metrics in xgb_resolver_results.items():
        log(f"    {resolver}: AUC={metrics['auc']:.4f}")

    # Tool shift
    log("\n  Tool shift:")
    xgb_tool_results = evaluate_shift(xgb_model, test_df, feature_cols, 'tool', 'xgboost')
    for tool, metrics in xgb_tool_results.items():
        log(f"    {tool}: AUC={metrics['auc']:.4f}")

    all_results['shift_resolver'] = xgb_resolver_results
    all_results['shift_tool'] = xgb_tool_results

    # ==========================================================================
    # Phase 4: OOD Detection
    # ==========================================================================
    log("\n[Phase 4] Evaluating OOD detection...")

    # ID samples (known tools: benign + dns2tcp + iodine)
    id_tools = ['benign', 'dns2tcp', 'iodine']
    id_mask = test_df['tool'].isin(id_tools)
    X_id = X_test[id_mask]
    y_id = y_test[id_mask]

    # OOD samples (unknown tools: dnstt, tcp-over-dns, tuns)
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    ood_mask = test_df['tool'].isin(ood_tools)
    X_ood = X_test[ood_mask]

    log(f"  ID samples: {len(X_id)}, OOD samples: {len(X_ood)}")

    # XGBoost OOD
    xgb_ood_results = evaluate_ood_detection(xgb_model, X_id, y_id, X_ood, 'xgboost')
    log(f"  XGBoost OOD: AUROC={xgb_ood_results['auroc']:.4f}, FPR95={xgb_ood_results['fpr95']:.4f}")

    # MLP OOD
    mlp_ood_results = evaluate_ood_detection(mlp_model, X_id, y_id, X_ood, 'mlp', scaler)
    log(f"  MLP OOD: AUROC={mlp_ood_results['auroc']:.4f}, FPR95={mlp_ood_results['fpr95']:.4f}")

    all_results['ood_xgb'] = xgb_ood_results
    all_results['ood_mlp'] = mlp_ood_results

    # ==========================================================================
    # Phase 5: SIR-CAP
    # ==========================================================================
    log("\n[Phase 5] Training SIR-CAP...")

    # Scale features
    sircap_scaler = StandardScaler()
    X_train_scaled = sircap_scaler.fit_transform(X_train)
    X_val_scaled = sircap_scaler.transform(X_val)

    # Prepare data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)

    val_dataset = TensorDataset(
        torch.FloatTensor(X_val_scaled),
        torch.LongTensor(y_val),
        torch.LongTensor(np.zeros(len(y_val))),
        torch.LongTensor(np.zeros(len(y_val)))
    )
    val_loader = DataLoader(val_dataset, batch_size=2048)

    # Initialize SIR-CAP
    sircap = SIRCAP(
        input_dim=len(feature_cols),
        num_resolvers=len(resolver_encoder.classes_) + 1,
        num_clients=len(client_encoder.classes_) + 1
    )
    trainer = SIRCAPTrainer(sircap, lambda_r=0.3, lambda_c=0.2)

    # Train
    best_auc = 0
    best_state = None

    for epoch in range(30):
        loss, acc = trainer.train_epoch(train_loader, epoch)
        val_results = trainer.evaluate(val_loader)

        if val_results['auc'] > best_auc:
            best_auc = val_results['auc']
            best_state = sircap.state_dict().copy()

        if (epoch + 1) % 10 == 0:
            log(f"  Epoch {epoch+1}: Loss={loss:.4f}, Val AUC={val_results['auc']:.4f}")

    sircap.load_state_dict(best_state)
    log(f"  SIR-CAP Best Val AUC: {best_auc:.4f}")

    # Evaluate SIR-CAP
    X_test_scaled = sircap_scaler.transform(X_test)
    sircap.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test_scaled).to(DEVICE)
        outputs = sircap(X_t, lambda_r=0, lambda_c=0)
        sircap_probs = F.softmax(outputs['logits'], dim=1)[:, 1].cpu().numpy()
        sircap_features = outputs['features'].cpu().numpy()

    sircap_preds = (sircap_probs > 0.5).astype(int)
    sircap_test_metrics = {
        'accuracy': accuracy_score(y_test, sircap_preds),
        'auc': roc_auc_score(y_test, sircap_probs),
        'f1': f1_score(y_test, sircap_preds)
    }

    log(f"  SIR-CAP Test: AUC={sircap_test_metrics['auc']:.4f}, Acc={sircap_test_metrics['accuracy']:.4f}")
    all_results['sircap_test'] = sircap_test_metrics

    # SIR-CAP OOD Detection
    log("\n  SIR-CAP OOD Detection...")

    # Get training features
    sircap.eval()
    with torch.no_grad():
        train_features = sircap(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()

    # Compute OOD scores on ID calibration set first (to get normalization stats)
    X_id_scaled = sircap_scaler.transform(X_id)
    sircap_ood_id, _, _, e_mean, e_std, k_mean, k_std = compute_sircap_ood_score(
        sircap, X_id, sircap_scaler, train_features
    )

    # Compute OOD scores on OOD set using SAME calibration stats
    X_ood_scaled = sircap_scaler.transform(X_ood)
    sircap_ood_ood, _, _, _, _, _, _ = compute_sircap_ood_score(
        sircap, X_ood, sircap_scaler, train_features,
        energy_mean=e_mean, energy_std=e_std,
        knn_mean=k_mean, knn_std=k_std
    )

    # OOD metrics
    labels = np.concatenate([np.zeros(len(sircap_ood_id)), np.ones(len(sircap_ood_ood))])
    scores = np.concatenate([sircap_ood_id, sircap_ood_ood])

    sircap_ood_metrics = {
        'auroc': roc_auc_score(labels, scores),
        'aupr': average_precision_score(labels, scores),
        'fpr95': roc_curve(labels, scores)[0][np.argmin(np.abs(roc_curve(labels, scores)[1] - 0.95))]
    }

    log(f"  SIR-CAP OOD: AUROC={sircap_ood_metrics['auroc']:.4f}, FPR95={sircap_ood_metrics['fpr95']:.4f}")
    all_results['ood_sircap'] = sircap_ood_metrics

    # ==========================================================================
    # Save Results
    # ==========================================================================
    log("\n[Phase 6] Saving results...")

    # Convert numpy types to Python types
    def convert_to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        return obj

    serializable_results = convert_to_serializable(all_results)

    with open(results_dir / "experiment_results.json", 'w') as f:
        json.dump(serializable_results, f, indent=2)

    log(f"  Saved results to {results_dir / 'experiment_results.json'}")

    # ==========================================================================
    # Summary
    # ==========================================================================
    log("\n" + "=" * 60)
    log("EXPERIMENT SUMMARY")
    log("=" * 60)

    log("\nClosed-World Performance (Test Set):")
    log(f"  XGBoost:    AUC={xgb_test_metrics['auc']:.4f}, F1={xgb_test_metrics['f1']:.4f}")
    log(f"  MLP:        AUC={mlp_test_metrics['auc']:.4f}, F1={mlp_test_metrics['f1']:.4f}")
    log(f"  SIR-CAP:    AUC={sircap_test_metrics['auc']:.4f}, F1={sircap_test_metrics['f1']:.4f}")

    log("\nOOD Detection Performance (Unknown Tools):")
    log(f"  XGBoost:    AUROC={xgb_ood_results['auroc']:.4f}, FPR95={xgb_ood_results['fpr95']:.4f}")
    log(f"  MLP:        AUROC={mlp_ood_results['auroc']:.4f}, FPR95={mlp_ood_results['fpr95']:.4f}")
    log(f"  SIR-CAP:    AUROC={sircap_ood_metrics['auroc']:.4f}, FPR95={sircap_ood_metrics['fpr95']:.4f}")

    log("\n" + "=" * 60)
    log("Experiments completed!")
    log("=" * 60)

    return all_results


if __name__ == "__main__":
    results = run_experiments()