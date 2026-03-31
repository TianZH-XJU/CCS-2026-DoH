#!/usr/bin/env python3
"""
Verify OOD Score Direction and AUROC Computation
================================================

Test to verify that energy-based OOD scoring uses correct direction.

Key question: Does higher energy mean more OOD or less OOD?
"""

import numpy as np
from sklearn.metrics import roc_auc_score

def test_direction():
    """Test AUROC with synthetic data."""
    # Case 1: ID has lower energy (more confident), OOD has higher energy (less confident)
    # This should give high AUROC if we use energy as score directly

    id_energy = np.array([-15.0, -14.5, -14.0])  # ID samples: low energy (confident)
    ood_energy = np.array([-5.0, -4.5, -4.0])    # OOD samples: high energy (uncertain)

    # AUROC: label ID=0, OOD=1, higher score → more likely OOD
    # Score = energy (higher = more uncertain = more OOD)
    labels = np.concatenate([np.zeros(3), np.ones(3)])  # ID=0, OOD=1
    scores = np.concatenate([id_energy, ood_energy])

    auroc = roc_auc_score(labels, scores)
    print(f"Case 1: ID low energy (-15), OOD high energy (-5)")
    print(f"  AUROC (energy as score): {auroc:.4f}")
    print(f"  Expected: 1.0 (OOD has higher score)")

    # Case 2: ID has higher energy (less confident), OOD has lower energy (more confident)
    # This should give low AUROC (inverted)

    id_energy = np.array([-5.0, -4.5, -4.0])   # ID samples: high energy (uncertain)
    ood_energy = np.array([-15.0, -14.5, -14.0])  # OOD samples: low energy (confident)

    scores = np.concatenate([id_energy, ood_energy])
    auroc = roc_auc_score(labels, scores)
    print(f"\nCase 2: ID high energy (-5), OOD low energy (-15)")
    print(f"  AUROC (energy as score): {auroc:.4f}")
    print(f"  Expected: 0.0 (ID has higher score → INVERTED)")

    # Case 3: Using normalized scores (ID mean normalized to 0)
    id_energy = np.array([-8.38, -8.38, -8.38])  # ID mean
    ood_energy = np.array([-10.57, -10.57, -10.57])  # OOD

    e_mean = id_energy.mean()
    e_std = id_energy.std() + 1e-8

    id_norm = (id_energy - e_mean) / e_std  # Should be ~0
    ood_norm = (ood_energy - e_mean) / e_std  # Should be negative

    scores = np.concatenate([id_norm, ood_norm])
    auroc = roc_auc_score(labels, scores)
    print(f"\nCase 3: ID=-8.38, OOD=-10.57 (from GRL seed 42)")
    print(f"  ID normalized: {id_norm.mean():.4f}")
    print(f"  OOD normalized: {ood_norm.mean():.4f}")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  Since OOD has lower normalized score, AUROC should be < 0.5")
    print(f"  But earlier results show AUROC=0.91 → discrepancy!")

    # Case 4: What if we invert the score direction?
    scores_inv = -np.concatenate([id_energy, ood_energy])  # Use -energy as score
    auroc_inv = roc_auc_score(labels, scores_inv)
    print(f"\nCase 4: Using -energy as score")
    print(f"  AUROC: {auroc_inv:.4f}")
    print(f"  Expected: 0.0 (still inverted because -8.38 > -10.57)")

    print("\n" + "="*60)
    print("KEY INSIGHT:")
    print("="*60)
    print("Energy = -logsumexp(logits)")
    print("- Lower energy (more negative) = more confident prediction")
    print("- Higher energy (less negative) = less confident prediction")
    print("")
    print("For OOD detection:")
    print("- ID should have LOWER energy (more confident)")
    print("- OOD should have HIGHER energy (less confident)")
    print("")
    print("AUROC computation:")
    print("- Higher score → more likely OOD")
    print("- If we use energy as score: higher energy → higher score → OOD")
    print("- So ID < OOD (energy) gives high AUROC")
    print("")
    print("Gap = ID_energy - OOD_energy:")
    print("- Negative gap (ID < OOD) → CORRECT → high AUROC")
    print("- Positive gap (ID > OOD) → INVERTED → low AUROC")

if __name__ == "__main__":
    test_direction()