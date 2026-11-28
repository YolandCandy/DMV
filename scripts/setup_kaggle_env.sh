#!/bin/bash
# Kaggle Environment Setup Script for DualMobileViT Ablations (CASIA-Free Protocol)

set -e

echo "============================================================"
echo " Setting up DualMobileViT Environment on Kaggle (CASIA-Free)"
echo "============================================================"

# 1. Install required python dependencies
echo "[1/3] Installing dependencies..."
pip install -q "timm>=1.0.27" pyyaml scikit-learn matplotlib tqdm Pillow

# 2. Configure WandB (default to disabled unless API key is set)
if [ -z "$WANDB_API_KEY" ]; then
    export WANDB_MODE="disabled"
    echo "[2/3] WANDB_API_KEY not detected -> WANDB_MODE set to 'disabled'."
else
    echo "[2/3] WANDB_API_KEY detected -> WandB tracking enabled."
fi

# 3. Create required directories for the 4 CASIA-free experiments
echo "[3/3] Creating output directories..."
mkdir -p ckpts/ablations/exp1_baseline
mkdir -p ckpts/ablations/exp2_independent
mkdir -p ckpts/ablations/exp3_alternate
mkdir -p ckpts/ablations/exp4_weights/w_10_05
mkdir -p ckpts/ablations/exp4_weights/w_10_02
mkdir -p ckpts/ablations/exp4_weights/w_05_10
mkdir -p ckpts/ablations/exp4_weights/w_02_10
mkdir -p results/ablations/exp2_independent

echo "============================================================"
echo " Setup Completed! Next steps on Kaggle:"
echo " 1) python scripts/prepare_kaggle_splits.py --input-dir /kaggle/input --output-dir data"
echo " 2) python scripts/kaggle_smoke_test.py --config configs/ablations/smoke_test_config.yaml"
echo "============================================================"
