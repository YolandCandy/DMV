import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure DMV parent directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data import (
    AuthenticationEvaluationDataset,
    PADDataset,
    UniqueFingerprintDataset,
)
from metrics import compute_authentication_metrics, compute_pad_metrics
from models import get_model
from transforms import get_transforms


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_active_params_m(model: torch.nn.Module, branch: str | None = None) -> float:
    """
    Counts active inference parameters in millions (M).
      - branch == 'a': shared_stem + shared_stages + branch_a_*
      - branch == 'b': shared_stem + shared_stages + branch_b_*
      - branch is None: entire DualMobileViT model
    """
    if branch is None:
        return sum(p.numel() for p in model.parameters()) / 1e6

    shared = (
        sum(p.numel() for p in model.shared_stem.parameters())
        + sum(p.numel() for p in model.shared_stages.parameters())
    )
    if branch == "a":
        head_branch = (
            sum(p.numel() for p in model.branch_a_stages.parameters())
            + sum(p.numel() for p in model.branch_a_final_conv.parameters())
            + sum(p.numel() for p in model.branch_a_head.parameters())
        )
        return (shared + head_branch) / 1e6
    if branch == "b":
        head_branch = (
            sum(p.numel() for p in model.branch_b_stages.parameters())
            + sum(p.numel() for p in model.branch_b_final_conv.parameters())
            + sum(p.numel() for p in model.branch_b_head.parameters())
        )
        return (shared + head_branch) / 1e6
    raise ValueError(f"Unsupported branch: {branch}")


@torch.no_grad()
def evaluate_recog_model(
    model: torch.nn.Module,
    val_loader: DataLoader,
    unique_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    embed_dim = model.branch_a_head.out_features
    n_unique_images = len(unique_loader.dataset)

    embeddings = torch.zeros((n_unique_images, embed_dim), device=device)
    for idxs, imgs in tqdm(unique_loader, desc="[Recog Eval] Extracting Embeddings"):
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type):
            embs, _ = model(imgs, branch="a")
        embs = F.normalize(embs, dim=1).float()
        embeddings[idxs] = embs

    all_scores, all_labels = [], []
    for idx_a, idx_b, labels in tqdm(val_loader, desc="[Recog Eval] Comparing Pairs"):
        idx_a = idx_a.to(device, non_blocking=True)
        idx_b = idx_b.to(device, non_blocking=True)
        emb_a = embeddings[idx_a]
        emb_b = embeddings[idx_b]
        cos_sim = (emb_a * emb_b).sum(dim=1)
        all_scores.append(cos_sim.float().cpu().numpy())
        all_labels.append(labels.numpy())

    return compute_authentication_metrics(
        np.concatenate(all_scores), np.concatenate(all_labels)
    )


@torch.no_grad()
def evaluate_pad_model(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for images, labels in tqdm(val_loader, desc="[PAD Eval] Testing"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type):
            _, logits = model(images, branch="b")
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(1), labels.float())

        total_loss += loss.item()
        probs = torch.sigmoid(logits)
        all_probs.append(probs.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(val_loader))
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    metrics = compute_pad_metrics(all_probs, all_labels)
    return {"loss": avg_loss, **metrics}


def main():
    parser = argparse.ArgumentParser(
        description="Exp 2: Evaluate Two Independent MobileViTv2 Models (Active Params)"
    )
    parser.add_argument(
        "--recog-config",
        type=str,
        default="configs/ablations/exp2_independent_recog.yaml",
        help="Path to Recog config file",
    )
    parser.add_argument(
        "--pad-config",
        type=str,
        default="configs/ablations/exp2_independent_pad.yaml",
        help="Path to PAD config file",
    )
    parser.add_argument(
        "--recog-ckpt",
        type=str,
        required=True,
        help="Path to trained Recog checkpoint",
    )
    parser.add_argument(
        "--pad-ckpt",
        type=str,
        required=True,
        help="Path to trained PAD checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("val", "test"),
        help="Dataset split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/ablations/exp2_independent",
        help="Directory to save evaluation results",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 2 Independent Evaluation] Device: {device} | Split: {args.split}")

    recog_cfg = load_config(args.recog_config)
    pad_cfg = load_config(args.pad_config)

    # 1. Load Recognition Model (count active branch-A params only)
    recog_model = get_model(recog_cfg["model"]["model_name"], recog_cfg["model"]).to(device)
    recog_ckpt = torch.load(args.recog_ckpt, map_location=device, weights_only=False)
    recog_model.load_state_dict(recog_ckpt.get("model", recog_ckpt))
    n_params_recog = count_active_params_m(recog_model, branch="a")
    print(f"Loaded Recog Model from {args.recog_ckpt} (active: {n_params_recog:.3f}M params)")

    # 2. Load PAD Model (count active branch-B params only)
    pad_model = get_model(pad_cfg["model"]["model_name"], pad_cfg["model"]).to(device)
    pad_ckpt = torch.load(args.pad_ckpt, map_location=device, weights_only=False)
    pad_model.load_state_dict(pad_ckpt.get("model", pad_ckpt))
    n_params_pad = count_active_params_m(pad_model, branch="b")
    print(f"Loaded PAD Model from {args.pad_ckpt} (active: {n_params_pad:.3f}M params)")

    total_params = n_params_recog + n_params_pad
    print(f"Total Active Inference Parameters (2 Independent Models): {total_params:.3f}M")

    # 3. Build Datasets
    recog_split = recog_cfg["data"].get("recog_split_path") or recog_cfg["data"].get("split_path")
    transform_r = get_transforms(recog_cfg["data"]["transform_name"])
    recog_eval_dataset = AuthenticationEvaluationDataset(
        split_path=recog_split,
        split=args.split,
        n_genuine_impressions=recog_cfg["data"]["n_genuine_impressions"],
        n_impostor_impressions=recog_cfg["data"]["n_impostor_impressions"],
        impostor_mode=recog_cfg["data"]["impostor_mode"],
        n_impostor_subset=recog_cfg["data"].get("n_impostor_subset"),
        seed=recog_cfg["general"]["seed"],
    )
    unique_eval_dataset = UniqueFingerprintDataset(
        idx_to_path=recog_eval_dataset.idx_to_path, transform=transform_r["test"]
    )
    recog_eval_loader = DataLoader(
        recog_eval_dataset,
        batch_size=recog_cfg["evaluation"]["auth_batch_size"],
        shuffle=False,
    )
    unique_eval_loader = DataLoader(
        unique_eval_dataset,
        batch_size=recog_cfg["evaluation"]["recog_batch_size"],
        shuffle=False,
    )

    pad_split = pad_cfg["data"].get("pad_split_path") or pad_cfg["data"].get("split_path")
    transform_p = get_transforms(pad_cfg["data"]["transform_name"])
    pad_eval_dataset = PADDataset(
        split_path=pad_split,
        split=args.split,
        transform=transform_p["test"],
    )
    pad_eval_loader = DataLoader(
        pad_eval_dataset,
        batch_size=pad_cfg["evaluation"]["pad_batch_size"],
        shuffle=False,
    )

    # 4. Run Evaluations
    print(f"\n--- Evaluating Independent Recognition Model ({args.split}) ---")
    recog_metrics = evaluate_recog_model(
        recog_model, recog_eval_loader, unique_eval_loader, device
    )

    print(f"\n--- Evaluating Independent PAD Model ({args.split}) ---")
    pad_metrics = evaluate_pad_model(pad_model, pad_eval_loader, device)

    eer = float(recog_metrics["eer"])
    ace = float(pad_metrics["ace"])
    avg_ace_eer = (ace + eer) / 2.0

    print("\n" + "=" * 60)
    print(f"Exp 2 (Two Independent Models) Results [{args.split}]:")
    print(f"• Active Parameters: {total_params:.2f}M ({n_params_recog:.2f}M + {n_params_pad:.2f}M)")
    print(f"• Recognition EER:   {eer:.2%} (thr={recog_metrics['eer_threshold']:.4f})")
    print(f"• PAD ACE:           {ace:.2%} (APCER={pad_metrics['apcer']:.2%}, BPCER={pad_metrics['bpcer']:.2%})")
    print(f"• avg(ACE, EER):     {avg_ace_eer:.2%}")
    print("=" * 60)

    # 5. Save Summary
    os.makedirs(args.output_dir, exist_ok=True)
    summary = {
        "experiment": "Exp 2: Two Independent MobileViTv2 Models",
        "split": args.split,
        "recog_params_M": round(n_params_recog, 4),
        "pad_params_M": round(n_params_pad, 4),
        "total_params_M": round(total_params, 4),
        "recog_checkpoint": args.recog_ckpt,
        "pad_checkpoint": args.pad_ckpt,
        "eer": eer,
        "val_eer": eer,
        "eer_threshold": float(recog_metrics["eer_threshold"]),
        "ace": ace,
        "val_ace": ace,
        "apcer": float(pad_metrics["apcer"]),
        "bpcer": float(pad_metrics["bpcer"]),
        "pad_threshold": float(pad_metrics["threshold"]),
        "avg_ace_eer": avg_ace_eer,
        "val_avg_ace_eer": avg_ace_eer,
        "full_recog_metrics": {
            k: float(v)
            for k, v in recog_metrics.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        },
        "full_pad_metrics": {
            k: float(v)
            for k, v in pad_metrics.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        },
    }

    out_file = os.path.join(args.output_dir, "independent_evaluation_summary.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_file}")


if __name__ == "__main__":
    main()
