#!/bin/bash
# Kaggle Environment Setup Script for DualMobileViT Ablations

set -e

echo "============================================================"
echo " Setting up DualMobileViT Environment on Kaggle"
echo "============================================================"

# 1. Install required python dependencies
echo "[1/3] Installing dependencies..."
pip install -q timm>=1.0.27 pyyaml scikit-learn matplotlib tqdm Pillow

# 2. Configure WandB (default to disabled unless API key is set)
if [ -z "$WANDB_API_KEY" ]; then
    export WANDB_MODE="disabled"
    echo "[2/3] WANDB_API_KEY not detected -> WANDB_MODE set to 'disabled'."
else
    echo "[2/3] WANDB_API_KEY detected -> WandB tracking enabled."
fi

# 3. Create required directories
echo "[3/3] Creating output directories..."
mkdir -p ckpts/teachers
mkdir -p ckpts/ablations/exp1_baseline
mkdir -p ckpts/ablations/exp2_teacher
mkdir -p ckpts/ablations/exp3_independent
mkdir -p ckpts/ablations/exp4_alternate
mkdir -p ckpts/ablations/exp5_weights
mkdir -p results/ablations

echo "============================================================"
echo " Setup Completed! Run the Smoke Test next:"
echo " python scripts/kaggle_smoke_test.py"
echo "============================================================"

