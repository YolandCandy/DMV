# DMV: Dual-branch MobileViTv2 for Joint Presentation Attack Detection and Recognition

This repository contains the codebase for **DMV (Dual MobileViT)**, a multi-branch network architecture built on top of [timm's MobileViT](https://github.com/huggingface/pytorch-image-models) designed for simultaneous **Presentation Attack Detection (PAD)** (anti-spoofing) and **Biometric Recognition** (e.g., fingerprint, face).

The model shares its early stages (stem and early transformer blocks) to extract common low-level features, and then branches out into two task-specific heads:
- **Branch A (Recognition):** Extracts discriminative embeddings trained with ArcFace loss for high-accuracy identification and authentication.
- **Branch B (PAD):** Outputs liveness logits trained with BCE loss to distinguish between bona fide (live) and spoof presentations.

## Table of Contents
- [Features](#features)
- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Training](#training)
  - [Joint Training](#1-joint-training-recommended)
  - [Recognition-only Training](#2-recognition-only-training)
  - [PAD-only Training](#3-pad-only-training)
- [Evaluation](#evaluation)
  - [Recognition Evaluation](#recognition-evaluation)
  - [PAD Evaluation](#pad-evaluation)
- [Web Demo & Visualization](#web-demo--visualization)
- [Metrics Explanation](#metrics-explanation)

## Features
- **Multi-task Learning:** End-to-end joint training of Recognition and PAD.
- **DDP Support:** Fast and scalable Distributed Data Parallel training.
- **ArcFace Loss:** State-of-the-art angular margin loss for the recognition branch.
- **Metrics Tracking:** Integrated with Weights & Biases (wandb).
- **Comprehensive Evaluation:**
  - *Recognition:* EER, AUC, TAR@FAR (0.1, 0.01, 0.001), Rank-N Accuracy.
  - *PAD:* ACE, APCER, BPCER, Accuracy.

## Requirements
Install the required dependencies using pip:

```bash
pip install -r requirements.txt
```

Key dependencies include:
- `torch` >= 2.12.0
- `torchvision` >= 0.27.0
- `timm` >= 1.0.27
- `wandb` >= 0.27.2

## Project Structure

```text
├── models.py           # Dual MobileViT architecture definitions
├── data.py             # PyTorch Dataset classes (Authentication, PAD, UniqueFingerprint, etc.)
├── losses.py           # Loss functions (ArcFaceLoss)
├── metrics.py          # Metric computation (ACE, EER, AUC, TAR@FAR, Rank-K)
├── schedulers.py       # Learning rate schedulers
├── transforms.py       # Data augmentation and pre-processing
├── configs/            # Default YAML configurations
│   ├── default_joint_config.yaml
│   ├── default_pad_config.yaml
│   └── default_recog_config.yaml
├── joint_train.py      # Main script for joint training (PAD + Recog)
├── pad_train.py        # Main script for training PAD only
├── recog_train.py      # Main script for training Recognition only
├── pad_evaluate.py     # Evaluation script for PAD metrics
└── recog_evaluate.py   # Evaluation script for Recognition metrics
```

## Training

The framework supports both joint and separate training of the recognition and PAD branches. All training scripts use Distributed Data Parallel (DDP). By default, they will utilize all available GPUs.

You must set up your configuration in the YAML files located in `configs/`. Do not forget to provide your `wandb.api_key` in the configs if you wish to track your experiments.

### 1. Joint Training (Recommended)
Trains both Branch A (Recognition) and Branch B (PAD) simultaneously.

```bash
python -m torch.distributed.launch --nproc_per_node=<num_gpus> joint_train.py --config configs/default_joint_config.yaml
```

### 2. Recognition-only Training
Trains only Branch A for authentication/identification tasks.

```bash
python -m torch.distributed.launch --nproc_per_node=<num_gpus> recog_train.py --config configs/default_recog_config.yaml
```

### 3. PAD-only Training
Trains only Branch B for liveness detection (anti-spoofing).

```bash
python -m torch.distributed.launch --nproc_per_node=<num_gpus> pad_train.py --config configs/default_pad_config.yaml
```

## Evaluation

Evaluation scripts output a summary of metrics to the console and save them into a structured JSON file in your specified `--output-dir`.

### Recognition Evaluation

Calculates Authentication (Verification) and Identification metrics.

```bash
python recog_evaluate.py \
    --config configs/default_recog_config.yaml \
    --split-path data/recog_splits_test.json \
    --checkpoint-path ckpts/joint/best_model.pth \
    --output-dir results/recog/
```

### PAD Evaluation

Calculates PAD metrics such as ACE (Average Classification Error), APCER, and BPCER.

```bash
python pad_evaluate.py \
    --config configs/default_pad_config.yaml \
    --split-path data/pad_splits_test.json \
    --checkpoint-path ckpts/joint/best_model.pth \
    --output-dir results/pad/
```

## Web Demo & Visualization

The repository features an interactive web application built with **FastAPI** and modern vanilla web technologies to visually demonstrate the multi-task biometric capabilities of DMV in real-time.

### 🌟 Demo Highlights
- **1-to-1 Biometric Authentication:** Drag-and-drop or upload two biometric samples (Probe vs. Reference) to compute cosine similarity, verify identity against custom decision thresholds, and simultaneously verify live/spoof liveness.
- **1-to-N Biometric Identification:** Build a custom gallery by enrolling individual images or batch-uploading entire dataset folders. Query against the gallery with real-time similarity leaderboards and instant liveness screening.
- **Presentation Attack Detection (PAD):** Dedicated live vs. spoof analysis with adjustable security risk thresholds and confidence gauges.
- **GPU Acceleration & Health Monitoring:** Automatic GPU detection and fallback mechanisms, real-time inference latency tracking, and server status monitoring.
- **Customization & Gallery Management:** Easily view enrolled subjects, delete specific identities on the fly, or clear the gallery.

### 🚀 Running the Web Demo

1. **Install Demo Requirements:**
```bash
pip install -r requirements_demo.txt
```

2. **Start the FastAPI Server:**
```bash
python app.py
```
*(By default, the application runs on port `8000` and automatically selects your CUDA GPU if available and compatible).*

3. **Access the Interface:**
Open your web browser and navigate to:
```text
http://127.0.0.1:8000
```

## Metrics Explanation

- **EER (Equal Error Rate):** The rate at which the False Acceptance Rate (FAR) and False Rejection Rate (FRR) are equal. Lower is better.
- **TAR @ FAR (True Acceptance Rate at specific False Acceptance Rate):** E.g., TAR@FAR=0.1%. Higher is better.
- **ACE (Average Classification Error):** The mean of APCER (Attack Presentation Classification Error Rate) and BPCER (Bona Fide Presentation Classification Error Rate). Lower is better.
