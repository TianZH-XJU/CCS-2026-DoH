# Energy Inversion in Open-Set DoH Tunnel Detection

This repository contains the code and data for the CCS 2026 paper "Energy Inversion in Open-Set DoH Tunnel Detection: Measurement and Mitigation".

## Overview

We identify **energy inversion** as a critical failure mode in ML-based DoH tunnel detection, where out-of-distribution traffic receives higher confidence scores than in-distribution traffic. This repository provides:

1. Code for reproducing all experiments
2. Preprocessed data splits
3. Analysis scripts and visualization tools

## Repository Structure

```
energy-inversion-doh/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── code/                     # All source code
│   ├── preprocess.py         # Data preprocessing
│   ├── train_baselines.py    # Baseline model training
│   ├── run_experiments.py    # Main experiment runner
│   ├── run_mitigation_comparison.py  # Mitigation method comparison
│   ├── per_family_mitigation.py      # Per-family analysis
│   ├── energy_inversion_analysis.py  # Energy inversion detection
│   ├── generate_figures.py   # Figure generation
│   └── ...                   # Other scripts
├── results/                  # Experimental results (JSON)
├── paper/                    # LaTeX source and compiled PDF
│   ├── main.pdf
│   ├── main.tex
│   └── references.bib
└── figures/                  # Generated figures (PDF)
```

## Environment Setup

```bash
# Create conda environment
conda create -n doh-inversion python=3.9
conda activate doh-inversion

# Install dependencies
pip install -r requirements.txt
```

## Dataset

We use the **CIRA-CIC-DoHBrw-2020** dataset, available from:
- https://www.unb.ca/cic/datasets/dohbrw-2020.html

The dataset contains DoH traffic from 6 tunnel tools:
- dns2tcp, dnscat2, iodine, dnstt, tcp-over-dns, tuns

### Data Download

```bash
# Download and extract dataset (example)
bash code/download_data.sh
```

### Preprocessing

```bash
# Preprocess raw data into train/test splits
python code/preprocess.py --input data/raw --output processed/
```

## Running Experiments

### 1. Train Baseline Models

```bash
python code/train_baselines.py --seeds 20 --output results/baselines.json
```

### 2. Run Main Experiments (20 seeds)

```bash
python code/run_experiments.py --n-seeds 20 --output results/main_results.json
```

### 3. Compare Mitigation Methods

```bash
python code/run_mitigation_comparison.py --methods baseline oe odin energy_margin --output results/mitigation.json
```

### 4. Per-Family Analysis

```bash
python code/per_family_mitigation.py --output results/per_family.json
```

### 5. Energy Inversion Analysis

```bash
python code/energy_inversion_analysis.py --results results/main_results.json
```

### 6. Generate Figures

```bash
python code/generate_figures.py --results results/ --output figures/
```

## Key Results

| Method | AUROC | 95% CI | Inversion Rate |
|--------|-------|--------|----------------|
| Baseline | 0.679 | [0.643, 0.716] | 30% |
| Energy Margin | 0.681 | [0.652, 0.711] | 20% |
| Outlier Exposure | 0.693 | [0.667, 0.719] | 20% |
| ODIN | 0.635 | [0.596, 0.675] | 0% |

## Reproducibility

All experiments use fixed random seeds. To reproduce our results:

```bash
# Run full pipeline
python code/run_comprehensive_experiments.py --seeds 20
```

Expected runtime: ~1 hour on a single GPU.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{tian2026energy,
  title={Energy Inversion in Open-Set DoH Tunnel Detection: Measurement and Mitigation},
  author={Tian, Zihan and others},
  booktitle={ACM Conference on Computer and Communications Security (CCS)},
  year={2026}
}
```

## License

This code is released for academic research purposes only.

## Contact

For questions, please open an issue on this repository.