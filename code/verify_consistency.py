#!/usr/bin/env python3
"""
Verify consistency between main experiment and ablation.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

import sys
sys.path.insert(0, str(Path(__file__).parent))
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


def main():
    print("=" * 60)
    print("Verifying Experiment Consistency")
    print("=" * 60)
    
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
    id_tools = ['benign', 'dns2tcp', 'iodine']
    ood_tools = ['dnstt', 'tcp-over-dns', 'tuns']
    id_mask = test_df['tool'].isin(id_tools)
    ood_mask = test_df['tool'].isin(ood_tools)
    
    X_id = X_test[id_mask]
    X_ood = X_test[ood_mask]
    
    print(f"ID samples: {len(X_id)}, OOD samples: {len(X_ood)}")
    
    # Encode
    resolver_encoder = LabelEncoder()
    client_encoder = LabelEncoder()
    resolver_train_enc = resolver_encoder.fit_transform(resolver_train)
    client_train_enc = client_encoder.fit_transform(client_train)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train model WITH GRL
    print("\n[1] Training model with GRL (lambda_r=0.3, lambda_c=0.2)...")
    model_with_grl = SIRCAP(
        input_dim=len(FEATURE_COLS),
        num_resolvers=len(resolver_encoder.classes_) + 1,
        num_clients=len(client_encoder.classes_) + 1
    )
    
    from torch.utils.data import DataLoader, TensorDataset
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train_scaled),
        torch.LongTensor(y_train),
        torch.LongTensor(resolver_train_enc),
        torch.LongTensor(client_train_enc)
    )
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    trainer = SIRCAPTrainer(model_with_grl, lambda_r=0.3, lambda_c=0.2)
    for epoch in range(30):
        trainer.train_epoch(train_loader, epoch)
    
    # Get train features
    model_with_grl.eval()
    with torch.no_grad():
        train_features = model_with_grl(
            torch.FloatTensor(X_train_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()
    
    # Compute OOD scores
    print("\n[2] Computing OOD scores...")
    
    # Scale test data
    X_id_scaled = scaler.transform(X_id)
    X_ood_scaled = scaler.transform(X_ood)
    
    with torch.no_grad():
        # ID
        id_outputs = model_with_grl(
            torch.FloatTensor(X_id_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )
        id_energy = -torch.logsumexp(id_outputs['logits'], dim=1).cpu().numpy()
        id_features = id_outputs['features'].cpu().numpy()
        
        # OOD
        ood_outputs = model_with_grl(
            torch.FloatTensor(X_ood_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )
        ood_energy = -torch.logsumexp(ood_outputs['logits'], dim=1).cpu().numpy()
        ood_features = ood_outputs['features'].cpu().numpy()
    
    # kNN distances
    knn = NearestNeighbors(n_neighbors=50)
    knn.fit(train_features)
    
    id_dist, _ = knn.kneighbors(id_features)
    ood_dist, _ = knn.kneighbors(ood_features)
    
    id_knn = id_dist.mean(axis=1)
    ood_knn = ood_dist.mean(axis=1)
    
    print(f"\nEnergy stats:")
    print(f"  ID: mean={id_energy.mean():.4f}, std={id_energy.std():.4f}")
    print(f"  OOD: mean={ood_energy.mean():.4f}, std={ood_energy.std():.4f}")
    
    print(f"\nkNN stats:")
    print(f"  ID: mean={id_knn.mean():.4f}, std={id_knn.std():.4f}")
    print(f"  OOD: mean={ood_knn.mean():.4f}, std={ood_knn.std():.4f}")
    
    # Test different OOD scoring methods
    print("\n[3] OOD Detection Results:")
    
    # Energy only
    e_mean, e_std = id_energy.mean(), id_energy.std() + 1e-8
    scores_id_e = (id_energy - e_mean) / e_std
    scores_ood_e = (ood_energy - e_mean) / e_std
    
    labels = np.concatenate([np.zeros(len(scores_id_e)), np.ones(len(scores_ood_e))])
    scores = np.concatenate([scores_id_e, scores_ood_e])
    auroc_e = roc_auc_score(labels, scores)
    print(f"  Energy only: AUROC={auroc_e:.4f}")
    
    # kNN only
    k_mean, k_std = id_knn.mean(), id_knn.std() + 1e-8
    scores_id_k = (id_knn - k_mean) / k_std
    scores_ood_k = (ood_knn - k_mean) / k_std
    
    scores = np.concatenate([scores_id_k, scores_ood_k])
    auroc_k = roc_auc_score(labels, scores)
    print(f"  kNN only: AUROC={auroc_k:.4f}")
    
    # Combined (correct way)
    scores_id_c = 0.5 * scores_id_e + 0.5 * scores_id_k
    scores_ood_c = 0.5 * scores_ood_e + 0.5 * scores_ood_k
    
    scores = np.concatenate([scores_id_c, scores_ood_c])
    auroc_c = roc_auc_score(labels, scores)
    print(f"  Combined: AUROC={auroc_c:.4f}")
    
    # Now train WITHOUT GRL
    print("\n[4] Training model WITHOUT GRL...")
    model_no_grl = SIRCAP(
        input_dim=len(FEATURE_COLS),
        num_resolvers=len(resolver_encoder.classes_) + 1,
        num_clients=len(client_encoder.classes_) + 1
    )
    
    trainer_no_grl = SIRCAPTrainer(model_no_grl, lambda_r=0.0, lambda_c=0.0)
    for epoch in range(30):
        trainer_no_grl.train_epoch(train_loader, epoch)
    
    # Get features
    model_no_grl.eval()
    with torch.no_grad():
        train_features_no_grl = model_no_grl(
            torch.FloatTensor(X_train_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )['features'].cpu().numpy()
        
        id_outputs_no_grl = model_no_grl(
            torch.FloatTensor(X_id_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )
        id_energy_no_grl = -torch.logsumexp(id_outputs_no_grl['logits'], dim=1).cpu().numpy()
        id_features_no_grl = id_outputs_no_grl['features'].cpu().numpy()
        
        ood_outputs_no_grl = model_no_grl(
            torch.FloatTensor(X_ood_scaled).to(DEVICE),
            lambda_r=0, lambda_c=0
        )
        ood_energy_no_grl = -torch.logsumexp(ood_outputs_no_grl['logits'], dim=1).cpu().numpy()
        ood_features_no_grl = ood_outputs_no_grl['features'].cpu().numpy()
    
    # kNN for no-GRL model
    knn_no_grl = NearestNeighbors(n_neighbors=50)
    knn_no_grl.fit(train_features_no_grl)
    
    id_dist_no_grl, _ = knn_no_grl.kneighbors(id_features_no_grl)
    ood_dist_no_grl, _ = knn_no_grl.kneighbors(ood_features_no_grl)
    
    id_knn_no_grl = id_dist_no_grl.mean(axis=1)
    ood_knn_no_grl = ood_dist_no_grl.mean(axis=1)
    
    # Combined score for no-GRL
    e_mean_ng, e_std_ng = id_energy_no_grl.mean(), id_energy_no_grl.std() + 1e-8
    k_mean_ng, k_std_ng = id_knn_no_grl.mean(), id_knn_no_grl.std() + 1e-8
    
    scores_id_ng = 0.5 * (id_energy_no_grl - e_mean_ng) / e_std_ng + 0.5 * (id_knn_no_grl - k_mean_ng) / k_std_ng
    scores_ood_ng = 0.5 * (ood_energy_no_grl - e_mean_ng) / e_std_ng + 0.5 * (ood_knn_no_grl - k_mean_ng) / k_std_ng
    
    scores_ng = np.concatenate([scores_id_ng, scores_ood_ng])
    auroc_ng = roc_auc_score(labels, scores_ng)
    print(f"  No-GRL combined: AUROC={auroc_ng:.4f}")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"With GRL:    AUROC={auroc_c:.4f}")
    print(f"Without GRL: AUROC={auroc_ng:.4f}")
    print(f"Difference:  {auroc_ng - auroc_c:+.4f}")


if __name__ == "__main__":
    main()
