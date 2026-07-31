# DMV: Dual-branch MobileViTv2 for Joint Presentation Attack Detection and Recognition

This repository contains the official PyTorch implementation of **DMV (Dual MobileViT)**, a multi-task deep learning framework built on top of [MobileViTv2](https://github.com/huggingface/pytorch-image-models) for simultaneous **Biometric Recognition** (face/fingerprint authentication) and **Presentation Attack Detection (PAD / Anti-Spoofing)**.

---

## 📋 Table of Contents
- [Installation & Setup](#installation--setup)
- [Project Structure](#project-structure)
- [Training Guide](#training-guide)
  - [1. Joint Training (Recommended)](#1-joint-training-recommended)
  - [2. Recognition-only Training](#2-recognition-only-training)
  - [3. PAD-only Training](#3-pad-only-training)
- [Evaluation Guide](#evaluation-guide)
  - [1. Recognition Evaluation](#1-recognition-evaluation)
  - [2. PAD Evaluation](#2-pad-evaluation)
- [Arguments Explanation](#arguments-explanation)
  - [Command-Line Arguments](#command-line-arguments)
  - [Configuration File Arguments (YAML)](#configuration-file-arguments-yaml)
- [Metrics Reference](#metrics-reference)
- [Web Demo](#web-demo)

---

## ⚡ Installation & Setup

Install the necessary Python dependencies:

```bash
pip install -r requirements.txt
```

*(Optional)* If you plan to run experiment tracking via [Weights & Biases](https://wandb.ai/), log in or set your API key in your environment or configuration files.

---

## 📁 Project Structure

```text
├── configs/            # YAML configuration files for training & evaluation
│   ├── default_joint_config.yaml
│   ├── default_pad_config.yaml
│   └── default_recog_config.yaml
├── joint_train.py      # Main script for Joint DDP training (Recognition + PAD)
├── recog_train.py      # Script for Recognition-only training
├── pad_train.py        # Script for PAD-only training
├── recog_evaluate.py   # Evaluation script for Recognition (Authentication & Identification)
├── pad_evaluate.py     # Evaluation script for PAD metrics (ACE, APCER, BPCER)
├── models.py           # DMV architecture definition
├── data.py             # PyTorch Dataset classes & loader setup
├── losses.py           # Loss functions (ArcFace, BCE)
├── metrics.py          # Metric computation functions (EER, TAR@FAR, ACE, Rank-K)
├── schedulers.py       # Learning rate scheduling logic
└── transforms.py       # Data augmentation & pre-processing pipelines
```

---

## 🚀 Training Guide

All training scripts utilize PyTorch **Distributed Data Parallel (DDP)** to support single or multi-GPU acceleration.

### 1. Joint Training (Recommended)
Trains both Branch A (Recognition with ArcFace loss) and Branch B (PAD with BCE loss) simultaneously end-to-end:

```bash
torchrun --nproc_per_node=<num_gpus> joint_train.py --config configs/default_joint_config.yaml
```

### 2. Recognition-only Training
Trains only Branch A for biometric feature embedding and identity classification:

```bash
torchrun --nproc_per_node=<num_gpus> recog_train.py --config configs/default_recog_config.yaml
```

### 3. PAD-only Training
Trains only Branch B for presentation attack detection (live vs. spoof classification):

```bash
torchrun --nproc_per_node=<num_gpus> pad_train.py --config configs/default_pad_config.yaml
```

---

## 📊 Evaluation Guide

Evaluation scripts evaluate trained checkpoints against target dataset split files, computing metrics and outputting JSON summaries and plot figures into the designated output directory.

### 1. Recognition Evaluation
Evaluates 1:1 Authentication (Verification) metrics (EER, AUC, TAR@FAR) and 1:N Identification metrics (Rank-1, Rank-5 Accuracy):

```bash
python recog_evaluate.py \
    --config configs/default_recog_config.yaml \
    --split-path data/recog_splits_test.json \
    --checkpoint-path ckpts/joint/best_model.pth \
    --output-dir results/recog/
```

### 2. PAD Evaluation
Evaluates Presentation Attack Detection metrics (ACE, APCER, BPCER, Accuracy):

```bash
python pad_evaluate.py \
    --config configs/default_pad_config.yaml \
    --split-path data/pad_splits_test.json \
    --checkpoint-path ckpts/joint/best_model.pth \
    --output-dir results/pad/
```

---

## ⚙️ Arguments Explanation

### Command-Line Arguments

The following flags are used when executing evaluation scripts (and training entrypoints):

| Argument | Type | Description |
| :--- | :--- | :--- |
| `--config` | `str` | **Required.** Path to the YAML configuration file containing model, training, data, and loss parameters. |
| `--split-path` | `str` | **Required.** Path to the JSON dataset split file for evaluation (e.g., `data/recog_splits_test.json` or `data/pad_splits_test.json`). |
| `--checkpoint-path` | `str` | **Required.** Path to the trained model checkpoint (`.pth` file) to evaluate. |
| `--output-dir` | `str` | Directory path where evaluation metrics JSON and output ROC curves / plots will be stored (defaults to `results/recog/` or `results/pad/`). |

---

### Configuration File Arguments (YAML)

Training and model behaviors are configured via YAML files in the `configs/` folder. Key sections and parameters include:

#### 1. `general` & `wandb`
- **`general.seed`**: Random seed for PyTorch, NumPy, and Python for reproducible experiments.
- **`wandb.api_key`**: Weights & Biases API key (set to `null` to use environment variable or disable).
- **`wandb.project`**: W&B project name for experiment tracking.

#### 2. `data`
- **`split_path` / `recog_split_path` / `pad_split_path`**: Path(s) to dataset split JSON files containing sample file paths and annotations.
- **`n_genuine_impressions`**: Number of genuine pairs per subject sampled during authentication evaluation.
- **`n_impostor_impressions`**: Number of impostor pairs sampled relative to genuine pairs.
- **`impostor_mode`**: Strategy for forming impostor pairs (`all` for full cross-subject pairs).
- **`gallery_per_id`**: Number of gallery samples enrolled per subject ID for identification testing.
- **`transform_name`**: Name of data augmentation and normalization pipeline defined in `transforms.py`.

#### 3. `model`
- **`model_name`**: Backbone model architecture string from `timm` (e.g., `mobilevitv2_100.cvnets_in1k`).
- **`pretrained`**: Whether to initialize the backbone with pre-trained weights (`true` / `false`).
- **`shared_stages`**: Number of early backbone stages shared between Recognition and PAD branches.
- **`branch_a_num_classes`**: Dimension of recognition embedding output / number of training classes.
- **`branch_b_num_classes`**: Dimension of PAD output logit (typically `1` for binary classification).
- **`head_hidden_dim`**: Hidden feature dimension within task-specific heads.
- **`head_drop_rate`**: Dropout rate applied before final projection layers.
- **`ckpt_path`**: Optional checkpoint path to load or resume model weights from.

#### 4. `training` & `loss`
- **`training.epochs`**: Total number of training epochs.
- **`training.recog_batch_size` / `pad_batch_size`**: Per-GPU mini-batch sizes for Recognition and PAD data.
- **`training.num_workers`**: Data loading worker threads per process.
- **`loss.margin`**: Angular margin ($m$) parameter for ArcFace loss.
- **`loss.scale`**: Feature scaling ($s$) parameter for ArcFace loss.
- **`loss.recog_weight` & `pad_weight`**: Balancing factors in joint multi-task loss calculation:
  $$\mathcal{L}_{total} = w_{recog} \cdot \mathcal{L}_{recog} + w_{pad} \cdot \mathcal{L}_{pad}$$

#### 5. `optimizer` & `scheduler`
- **`optimizer.opt_name`**: Optimizer algorithm (e.g., `adam`, `adamw`, `sgd`).
- **`optimizer.lr`**: Learning rate.
- **`optimizer.weight_decay`**: L2 regularization weight decay factor.
- **`scheduler.sched_name`**: Learning rate scheduler strategy (e.g., `cosine`).
- **`scheduler.warmup_epochs`**: Number of initial linear warmup epochs.
- **`scheduler.min_lr`**: Floor learning rate at the end of schedule decay.

#### 6. `output` & `evaluation`
- **`output.checkpoint_dir`**: Directory where saved model checkpoints (`.pth`) will be exported.
- **`output.best_model_name`**: Filename for saving the best validation checkpoint (e.g., `best_model.pth`).
- **`evaluation.auth_batch_size` / `recog_batch_size` / `pad_batch_size`**: Mini-batch sizes used during validation and evaluation runs.

---

## 📈 Metrics Reference

- **EER (Equal Error Rate):** The error rate where False Acceptance Rate (FAR) equals False Rejection Rate (FRR). Lower is better.
- **TAR @ FAR (True Acceptance Rate at target FAR):** Percentage of genuine samples accepted at strict false match rates (e.g., FAR = 0.1%, 0.01%). Higher is better.
- **ACE (Average Classification Error):** Average of APCER and BPCER: $\text{ACE} = \frac{\text{APCER} + \text{BPCER}}{2}$. Lower is better.
- **APCER:** Attack Presentation Classification Error Rate (fraction of attack/spoof samples misclassified as bona fide).
- **BPCER:** Bona Fide Presentation Classification Error Rate (fraction of live samples misclassified as attack).

---

## 🌐 Web Demo

Launch the interactive FastAPI web interface for real-time authentication, identification, and liveness testing:

```bash
pip install -r requirements_demo.txt
python app.py
```

Access the application in your browser at `http://127.0.0.1:8000`.

