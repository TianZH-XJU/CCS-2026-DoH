#!/usr/bin/env python3
"""
Ablation Studies for SIR-CAP
==============================

Tests:
1. Classifier only (no GRL, no OOD detection)
2. + Energy score
3. + kNN distance
4. + GRL resolver only
5. + GRL client only
6. Full SIR-CAP

Author: CCS 2026 Experiment Pipeline
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).parent))

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sircap import SIRCAP, SIRCAPTrainer

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FEATURE_COLS = [
    'num_packets', 'duration', 'ps_mean', 'ps_std', 'ps_min', 'ps_max', 'ps_median',
    'ps_up_mean', 'ps_down_mean', 'piat_mean', 'piat_std', 'piat_min', 'piat_max',
    'piat_median', 'up_ratio', 'down_ratio', 'pkt_rate', 'byte_rate', 'num_up',
    'num_down', 'ps_q1', 'ps_q3', 'piat_q1', 'piat_q3'
]


def load_data():
    """Load processed data."""
    train_df = pd.read_csv("processed/train.csv")
    val_df = pd.read_csv("processed/val.csv")
    test_df = pd.read_csv("processed/test.csv")
    return train_df, val_df, test_df


def prepare_data(df, feature_cols):
    X = df[feature_cols].values
    y = df['label'].values
    resolver = df['resolver'].values if 'resolver' in df.columns else None
    client = df['client'].values if 'client' in df.columns else None
    return X, y, resolver, client


def compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, method='energy'):
    """Compute OOD detection metrics."""
    model.eval()
    
    if scaler is not None:
        X_id = scaler.transform(X_id)
        X_ood = scaler.transform(X_ood)
    
    with torch.no_grad():
        X_id_t = torch.FloatTensor(X_id).to(DEVICE)
        X_ood_t = torch.FloatTensor(X_ood).to(DEVICE)
        
        outputs_id = model(X_id_t, lambda_r=0, lambda_c=0)
        outputs_ood = model(X_ood_t, lambda_r=0, lambda_c=0)
        
        if method == 'energy':
            scores_id = -torch.logsumexp(outputs_id['logits'], dim=1).cpu().numpy()
            scores_ood = -torch.logsumexp(outputs_ood['logits'], dim=1).cpu().numpy()
        elif method == 'max_prob':
            probs_id = F.softmax(outputs_id['logits'], dim=1).max(dim=1)[0].cpu().numpy()
            probs_ood = F.softmax(outputs_ood['logits'], dim=1).max(dim=1)[0].cpu().numpy()
            scores_id = 1 - probs_id
            scores_ood = 1 - probs_ood
        elif method == 'knn':
            from sklearn.neighbors import NearestNeighbors
            id_features = outputs_id['features'].cpu().numpy()
            ood_features = outputs_ood['features'].cpu().numpy()
            
            knn = NearestNeighbors(n_neighbors=50)
            knn.fit(train_features)
            
            dist_id, _ = knn.kneighbors(id_features)
            dist_ood, _ = knn.kneighbors(ood_features)
            
            scores_id = dist_id.mean(axis=1)
            scores_ood = dist_ood.mean(axis=1)
        elif method == 'combined':
            # Energy
            energy_id = -torch.logsumexp(outputs_id['logits'], dim=1).cpu().numpy()
            energy_ood = -torch.logsumexp(outputs_ood['logits'], dim=1).cpu().numpy()
            
            # kNN
            from sklearn.neighbors import NearestNeighbors
            id_features = outputs_id['features'].cpu().numpy()
            ood_features = outputs_ood['features'].cpu().numpy()
            
            knn = NearestNeighbors(n_neighbors=50)
            knn.fit(train_features)
            
            dist_id, _ = knn.kneighbors(id_features)
            dist_ood, _ = knn.kneighbors(ood_features)
            
            knn_id = dist_id.mean(axis=1)
            knn_ood = dist_ood.mean(axis=1)
            
            # Normalize using ID statistics
            e_mean, e_std = energy_id.mean(), energy_id.std() + 1e-8
            k_mean, k_std = knn_id.mean(), knn_id.std() + 1e-8
            
            scores_id = 0.5 * (energy_id - e_mean) / e_std + 0.5 * (knn_id - k_mean) / k_std
            scores_ood = 0.5 * (energy_ood - e_mean) / e_std + 0.5 * (knn_ood - k_mean) / k_std
    
    # Compute AUROC (higher score = more OOD)
    labels = np.concatenate([np.zeros(len(scores_id)), np.ones(len(scores_ood))])
    scores = np.concatenate([scores_id, scores_ood])
    
    auroc = roc_auc_score(labels, scores)
    
    # FPR@95%TPR
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    idx_95 = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[idx_95]
    
    return {'auroc': auroc, 'fpr95': fpr95}


def run_ablation(train_df, val_df, test_df, feature_cols):
    """Run ablation experiments."""
    print("=" * 60)
    print("SIR-CAP Ablation Studies")
    print("=" * 60)
    
    # Prepare data
    X_train, y_train, resolver_train, client_train = prepare_data(train_df, feature_cols)
    X_val, y_val, _, _ = prepare_data(val_df, feature_cols)
    X_test, y_test, _, _ = prepare_data(test_df, feature_cols)
    
    # Encode labels
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # ID/OOD split
    id_tools = ['benign', 'dns2tcp', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    
    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)
    
    X_id, y_id = X_test[id_mask], y_test[id_mask]
    X_ood, y_ood = X_test[ood_mask], y_test[ood_mask]
    
    # Data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val_scaled),
        torch.LongTensor(y_val),
        torch.LongTensor(np.zeros(len(y_val))),
        torch.LongTensor(np.zeros(len(y_val)))
    )
    val_loader = DataLoader(val_dataset, batch_size=512)
    
    results = {}
    
    # ==========================================================================
    # Ablation 1: Classifier only (no GRL)
    # ==========================================================================
    print("\n[1/5] Training classifier only (no GRL)...")
    model = SIRCAP(input_dim=len(feature_cols), num_resolvers=10, num_clients=10)
    trainer = SIRCAPTrainer(model, lambda_r=0.0, lambda_c=0.0)  # No GRL
    
    for epoch in range(20):
        trainer.train_epoch(train_loader, epoch)
    
    val_res = trainer.evaluate(val_loader)
    print(f"  Val AUC: {val_res['auc']:.4f}")
    
    # Get training features for kNN
    model.eval()
    with torch.no_grad():
        train_features = model(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()
    
    # Test OOD with different methods
    for method in ['energy', 'max_prob', 'knn']:
        metrics = compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, method)
        results[f'no_grl_{method}'] = metrics
        print(f"  OOD ({method}): AUROC={metrics['auroc']:.4f}, FPR95={metrics['fpr95']:.4f}")
    
    # ==========================================================================
    # Ablation 2: Resolver-only GRL
    # ==========================================================================
    print("\n[2/5] Training with resolver-only GRL...")
    model = SIRCAP(input_dim=len(feature_cols), num_resolvers=10, num_clients=10)
    trainer = SIRCAPTrainer(model, lambda_r=0.3, lambda_c=0.0)  # Only resolver GRL
    
    for epoch in range(20):
        trainer.train_epoch(train_loader, epoch)
    
    val_res = trainer.evaluate(val_loader)
    print(f"  Val AUC: {val_res['auc']:.4f}")
    
    model.eval()
    with torch.no_grad():
        train_features = model(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()
    
    metrics = compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, 'combined')
    results['resolver_grl'] = metrics
    print(f"  OOD (combined): AUROC={metrics['auroc']:.4f}, FPR95={metrics['fpr95']:.4f}")
    
    # ==========================================================================
    # Ablation 3: Client-only GRL
    # ==========================================================================
    print("\n[3/5] Training with client-only GRL...")
    model = SIRCAP(input_dim=len(feature_cols), num_resolvers=10, num_clients=10)
    trainer = SIRCAPTrainer(model, lambda_r=0.0, lambda_c=0.2)  # Only client GRL
    
    for epoch in range(20):
        trainer.train_epoch(train_loader, epoch)
    
    val_res = trainer.evaluate(val_loader)
    print(f"  Val AUC: {val_res['auc']:.4f}")
    
    model.eval()
    with torch.no_grad():
        train_features = model(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()
    
    metrics = compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, 'combined')
    results['client_grl'] = metrics
    print(f"  OOD (combined): AUROC={metrics['auroc']:.4f}, FPR95={metrics['fpr95']:.4f}")
    
    # ==========================================================================
    # Ablation 4: Both GRL (lower weights)
    # ==========================================================================
    print("\n[4/5] Training with both GRL (lower weights)...")
    model = SIRCAP(input_dim=len(feature_cols), num_resolvers=10, num_clients=10)
    trainer = SIRCAPTrainer(model, lambda_r=0.1, lambda_c=0.1)
    
    for epoch in range(20):
        trainer.train_epoch(train_loader, epoch)
    
    val_res = trainer.evaluate(val_loader)
    print(f"  Val AUC: {val_res['auc']:.4f}")
    
    model.eval()
    with torch.no_grad():
        train_features = model(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()
    
    metrics = compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, 'combined')
    results['both_grl_low'] = metrics
    print(f"  OOD (combined): AUROC={metrics['auroc']:.4f}, FPR95={metrics['fpr95']:.4f}")
    
    # ==========================================================================
    # Ablation 5: Full SIR-CAP
    # ==========================================================================
    print("\n[5/5] Training full SIR-CAP...")
    model = SIRCAP(input_dim=len(feature_cols), num_resolvers=10, num_clients=10)
    trainer = SIRCAPTrainer(model, lambda_r=0.3, lambda_c=0.2)
    
    for epoch in range(20):
        trainer.train_epoch(train_loader, epoch)
    
    val_res = trainer.evaluate(val_loader)
    print(f"  Val AUC: {val_res['auc']:.4f}")
    
    model.eval()
    with torch.no_grad():
        train_features = model(torch.FloatTensor(X_train_scaled).to(DEVICE))['features'].cpu().numpy()
    
    metrics = compute_ood_metrics(model, X_id, y_id, X_ood, scaler, train_features, 'combined')
    results['full_sircap'] = metrics
    print(f"  OOD (combined): AUROC={metrics['auroc']:.4f}, FPR95={metrics['fpr95']:.4f}")
    
    # ==========================================================================
    # Summary
    # ==========================================================================
    print("\n" + "=" * 60)
    print("ABLATION SUMMARY")
    print("=" * 60)
    print(f"{'Configuration':<30} {'AUROC':>10} {'FPR95':>10}")
    print("-" * 50)
    for name, metrics in results.items():
        print(f"{name:<30} {metrics['auroc']:>10.4f} {metrics['fpr95']:>10.4f}")
    
    return results


if __name__ == "__main__":
    train_df, val_df, test_df = load_data()
    results = run_ablation(train_df, val_df, test_df, FEATURE_COLS)
    
    # Save results
    with open("results/ablation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved results to results/ablation_results.json")
