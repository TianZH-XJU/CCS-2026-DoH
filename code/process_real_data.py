#!/usr/bin/env python3
"""
Process Real CIRA-CIC-DoHBrw Dataset
=====================================

Extract and process the real DoH tunnel dataset.

Author: CCS 2026 Experiment Pipeline
"""

import os
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path

def extract_zip(zip_path, extract_to="data/"):
    """Extract the dataset ZIP."""
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_to)
    print(f"Extracted to {extract_to}")

    # List extracted files
    for f in Path(extract_to).glob("*.csv"):
        print(f"  Found: {f}")

    return list(Path(extract_to).glob("*.csv"))

def inspect_csv(csv_path):
    """Inspect a CSV file."""
    print(f"\n{'='*60}")
    print(f"Inspecting: {csv_path}")
    print(f"{'='*60}")

    df = pd.read_csv(csv_path)
    print(f"Shape: {df.shape}")
    print(f"\nColumns ({len(df.columns)}):")
    for i, col in enumerate(df.columns):
        if i < 15:
            print(f"  {col}: {df[col].dtype}")
    print("  ...")

    print(f"\nFirst 3 rows:")
    print(df.head(3))

    return df

def process_l1_data(csv_path):
    """Process L1 data (Non-DoH vs DoH)."""
    print("\n[Processing L1 data]")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} samples")
    print(f"  Columns: {list(df.columns)[:10]}...")
    return df

def process_l2_data(csv_path):
    """Process L2 data (Normal vs Suspicious DoH)."""
    print("\n[Processing L2 data]")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} samples")
    print(f"  Columns: {list(df.columns)[:10]}...")
    return df

def process_l3_data(csv_path):
    """Process L3 data (per-tool classification)."""
    print("\n[Processing L3 data]")
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} samples")
    print(f"  Columns: {list(df.columns)[:10]}...")

    # Identify tool column
    for col in df.columns:
        if df[col].dtype == 'object':
            unique_vals = df[col].nunique()
            if unique_vals < 20:
                print(f"  Potential tool column: {col} ({unique_vals} unique values)")
                print(f"    Values: {df[col].unique()[:10]}")

    return df

def main():
    """Main processing function."""
    print("=" * 60)
    print("Processing Real CIRA-CIC-DoHBrw Dataset")
    print("=" * 60)

    zip_path = Path("data/DoHBrw.zip")

    if not zip_path.exists():
        print("ERROR: ZIP file not found!")
        print("Download from: https://eprints.lib.hokudai.ac.jp/dspace/handle/2115/88092")
        return

    # Check if already extracted
    extracted_csvs = list(Path("data").glob("l*-total*.csv"))

    if extracted_csvs:
        print(f"Found {len(extracted_csvs)} extracted CSV files:")
        for f in extracted_csvs:
            print(f"  {f}")
    else:
        # Extract
        extracted_csvs = extract_zip(zip_path)

    # Process each level
    for csv_path in extracted_csvs:
        if "l1-total" in str(csv_path).lower():
            df_l1 = process_l1_data(csv_path)
        elif "l2-total" in str(csv_path).lower():
            df_l2 = process_l2_data(csv_path)
        elif "l3-total" in str(csv_path).lower():
            df_l3 = process_l3_data(csv_path)

    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()