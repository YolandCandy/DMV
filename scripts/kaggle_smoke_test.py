import argparse
import itertools
import json
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

# Ensure DMV parent directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data import (
    AuthenticationEvaluationDataset,
    PADDataset,
    RecogTrainingDataset,
    UniqueFingerprintDataset,
)
from losses import ArcFaceLoss
from models import get_model
from schedulers import get_scheduler
from transforms import get_transforms


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_data_paths(
    data_cfg: dict, num_samples_to_check: int = 5, assert_no_casia: bool = True
) -> bool:
    """Verifies split JSONs, enforces CASIA-free guard, and checks image readability for both Recog & PAD."""
    print("\n[1/4] Checking Data Paths, CASIA Guard & Image Readability...")

    recog_split = data_cfg.get("recog_split_path") or data_cfg.get("split_path")
    pad_split = data_cfg.get("pad_split_path")

    if not recog_split or not os.path.exists(recog_split):
        print(f"  [ERROR] Recog split file missing: {recog_split}")
        print("  -> Common Kaggle fix: Run scripts/prepare_kaggle_splits.py first.")
        return False
    print(f"  [OK] Found Recog split JSON: {recog_split}")

    if pad_split:
        if not os.path.exists(pad_split):
            print(f"  [ERROR] PAD split file missing: {pad_split}")
            return False
        print(f"  [OK] Found PAD split JSON: {pad_split}")

    # Inspect Recog split + CASIA guard
    with open(recog_split, "r", encoding="utf-8") as f:
        r_data = json.load(f)

    recog_sample_paths = []
    casia_leaks = []
    for split_key in ("train", "val", "test"):
        split_dict = r_data.get(split_key, {})
        if isinstance(split_dict, dict):
            for finger_id, finger_paths in split_dict.items():
                if assert_no_casia and "casia" in str(finger_id).lower():
                    casia_leaks.append(f"{split_key}:{finger_id}")
                for p in finger_paths:
                    if assert_no_casia and "casia" in str(p).lower():
                        casia_leaks.append(str(p))
            for finger_paths in list(split_dict.values())[:5]:
                recog_sample_paths.extend(finger_paths[:2])

    if assert_no_casia and casia_leaks:
        print(f"  [ERROR] CASIA GUARD FAILED! Found {len(casia_leaks)} CASIA entries in {recog_split}")
        print(f"  -> Examples: {casia_leaks[:5]}")
        return False
    if assert_no_casia:
        print("  [OK] CASIA Guard passed: 0 CASIA paths/IDs in Recog split.")

    if not recog_sample_paths:
        print("  [ERROR] No image paths found in Recog split JSON!")
        return False

    random.shuffle(recog_sample_paths)
    checked_r = 0
    for img_path in recog_sample_paths[:num_samples_to_check]:
        if not os.path.exists(img_path):
            print(f"  [ERROR] Recog image does not exist: {img_path}")
            return False
        try:
            with Image.open(img_path) as img:
                img.convert("RGB")
            checked_r += 1
        except Exception as e:
            print(f"  [ERROR] Failed to open Recog image {img_path}: {e}")
            return False
    print(f"  [OK] Verified {checked_r} Recog sample images.")

    # Inspect PAD split readability
    if pad_split:
        with open(pad_split, "r", encoding="utf-8") as f:
            p_data = json.load(f)
        pad_sample_paths = []
        for split_key in ("train", "val", "test"):
            split_dict = p_data.get(split_key, {})
            if isinstance(split_dict, dict):
                for items in list(split_dict.values())[:5]:
                    for item in items[:2]:
                        pad_sample_paths.append(item[0] if isinstance(item, list) else item)
        if not pad_sample_paths:
            print("  [ERROR] No image paths found in PAD split JSON!")
            return False
        random.shuffle(pad_sample_paths)
        checked_p = 0
        for img_path in pad_sample_paths[:num_samples_to_check]:
            if not os.path.exists(img_path):
                print(f"  [ERROR] PAD image does not exist: {img_path}")
                return False
            try:
                with Image.open(img_path) as img:
                    img.convert("RGB")
                checked_p += 1
            except Exception as e:
                print(f"  [ERROR] Failed to open PAD image {img_path}: {e}")
                return False
        print(f"  [OK] Verified {checked_p} PAD sample images.")

    return True


def check_model_and_weights(model_cfg: dict, device: torch.device) -> nn.Module:
    """Verifies model creation and weight loading."""
    print("\n[2/4] Checking Model Architecture & Pretrained Weights...")
    try:
        model = get_model(model_cfg["model_name"], model_cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  [OK] Created model '{model_cfg['model_name']}' ({n_params:.2f}M active DualMobileViT params).")
    except Exception as e:
        print(f"  [ERROR] Failed to instantiate model '{model_cfg.get('model_name')}': {e}")
        print("  -> Common Kaggle fix: Ensure internet is ON to download weights from timm.")
        raise

    ckpt_path = model_cfg.get("ckpt_path")
    if ckpt_path:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt.get("model", ckpt)
        model.load_state_dict(state_dict)
        print(f"  [OK] Successfully loaded weights from {ckpt_path}")

    return model


def run_smoke_epochs(
    cfg: dict,
    model: torch.nn.Module,
    device: torch.device,
    num_smoke_epochs: int = 3,
    steps_per_epoch: int = 3,
) -> bool:
    """Runs fast smoke epochs validating sync_mode, forward, backward, optimizer, and eval."""
    sync_mode = cfg["training"].get("sync_mode", "max_cycle")
    print(f"\n[3/4] Running {num_smoke_epochs} Fast Smoke Test Epochs (sync_mode={sync_mode})...")

    data_cfg = cfg["data"]
    loss_cfg = cfg["loss"]
    sched_cfg = cfg["scheduler"]
    output_cfg = cfg["output"]

    transform = get_transforms(data_cfg["transform_name"])

    recog_train = RecogTrainingDataset(
        split_path=data_cfg.get("recog_split_path") or data_cfg["split_path"],
        transform=transform["train"],
    )
    recog_val = AuthenticationEvaluationDataset(
        split_path=data_cfg.get("recog_split_path") or data_cfg["split_path"],
        split="val",
        n_genuine_impressions=min(4, data_cfg.get("n_genuine_impressions", 4)),
        n_impostor_impressions=1,
        impostor_mode="all",
        seed=42,
    )
    unique_val = UniqueFingerprintDataset(
        idx_to_path=recog_val.idx_to_path, transform=transform["test"]
    )

    pad_train = PADDataset(
        split_path=data_cfg.get("pad_split_path") or data_cfg["split_path"],
        split="train",
        transform=transform["train"],
    )
    pad_val = PADDataset(
        split_path=data_cfg.get("pad_split_path") or data_cfg["split_path"],
        split="val",
        transform=transform["test"],
    )

    batch_size = min(8, cfg["training"].get("recog_batch_size", 8))
    recog_sub_indices = list(range(min(len(recog_train), steps_per_epoch * batch_size)))
    pad_sub_indices = list(range(min(len(pad_train), steps_per_epoch * batch_size)))

    recog_loader = DataLoader(
        Subset(recog_train, recog_sub_indices),
        batch_size=batch_size,
        shuffle=True,
    )
    pad_loader = DataLoader(
        Subset(pad_train, pad_sub_indices),
        batch_size=batch_size,
        shuffle=True,
    )

    val_unique_loader = DataLoader(
        Subset(unique_val, list(range(min(len(unique_val), 16)))),
        batch_size=batch_size,
        shuffle=False,
    )
    val_pad_loader = DataLoader(
        Subset(pad_val, list(range(min(len(pad_val), 16)))),
        batch_size=batch_size,
        shuffle=False,
    )

    arcface_loss = ArcFaceLoss(
        embed_dim=cfg["model"]["branch_a_num_classes"],
        num_classes=recog_train.n_ids,
        margin=loss_cfg.get("margin", 0.5),
        scale=loss_cfg.get("scale", 32.0),
    ).to(device)

    all_params = list(model.parameters()) + list(arcface_loss.parameters())
    optimizer = torch.optim.Adam(all_params, lr=1e-4)

    eff_steps = (
        max(len(recog_loader), len(pad_loader))
        if sync_mode == "max_cycle"
        else min(len(recog_loader), len(pad_loader))
    )
    scheduler = get_scheduler(
        sched_name="cosine",
        optimizer=optimizer,
        iters=max(1, eff_steps),
        epochs=num_smoke_epochs,
        sched_cfg=sched_cfg,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    for epoch in range(1, num_smoke_epochs + 1):
        model.train()
        arcface_loss.train()
        total_loss = 0.0

        def _cycle(dl):
            while True:
                yield from dl

        if sync_mode == "max_cycle":
            r_iter = _cycle(recog_loader) if len(recog_loader) < eff_steps else iter(recog_loader)
            p_iter = _cycle(pad_loader) if len(pad_loader) < eff_steps else iter(pad_loader)
            pair_iter = itertools.islice(zip(r_iter, p_iter), eff_steps)
        else:
            pair_iter = zip(recog_loader, pad_loader)

        for (r_imgs, r_lbls), (p_imgs, p_lbls) in pair_iter:
            r_imgs, r_lbls = r_imgs.to(device), r_lbls.to(device)
            p_imgs, p_lbls = p_imgs.to(device), p_lbls.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type):
                combined = torch.cat([r_imgs, p_imgs], dim=0)
                n_recog = r_imgs.size(0)
                embs, logits = model(combined, n_recog=n_recog)
                loss_r, _ = arcface_loss(embs, r_lbls)
                loss_p = F.binary_cross_entropy_with_logits(
                    logits.squeeze(1), p_lbls.float()
                )
                loss = (
                    loss_cfg.get("recog_weight", 1.0) * loss_r
                    + loss_cfg.get("pad_weight", 1.0) * loss_p
                )

            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, eff_steps)
        print(
            f"  [Epoch {epoch}/{num_smoke_epochs}] Train Loss: {avg_loss:.4f} "
            f"| Steps: {eff_steps} | LR: {scheduler.get_last_lr()[0]:.2e}"
        )

    print("\n[4/4] Testing Validation Metrics Calculation Pass...")
    model.eval()
    with torch.no_grad():
        for _, imgs in val_unique_loader:
            imgs = imgs.to(device)
            with torch.autocast(device_type=device.type):
                _ = model(imgs, branch="a")

        for imgs, _ in val_pad_loader:
            imgs = imgs.to(device)
            with torch.autocast(device_type=device.type):
                _ = model(imgs, branch="b")

    ckpt_dir = output_cfg.get("checkpoint_dir", "ckpts/smoke_test")
    os.makedirs(ckpt_dir, exist_ok=True)
    smoke_ckpt_file = os.path.join(ckpt_dir, "smoke_model.pth")
    torch.save({"epoch": num_smoke_epochs, "model": model.state_dict()}, smoke_ckpt_file)
    print(f"  [OK] Successfully saved test checkpoint to {smoke_ckpt_file}")

    return True


def main():
    parser = argparse.ArgumentParser(description="Kaggle Pre-flight Smoke Test (CASIA-Free Protocol)")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablations/smoke_test_config.yaml",
        help="Path to smoke test YAML config",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of smoke test epochs (default: 3)",
    )
    parser.add_argument(
        "--allow-casia",
        action="store_true",
        help="Disable CASIA-free assertion guard (default: guard enabled)",
    )
    args = parser.parse_args()

    assert_no_casia = not args.allow_casia

    print("=" * 65)
    print("  KAGGLE PRE-FLIGHT SMOKE TEST FOR DUALMOBILEVIT (CASIA-FREE)  ")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Runtime Device: {device} (CUDA available: {torch.cuda.is_available()})")

    cfg = load_config(args.config)

    if not check_data_paths(cfg["data"], assert_no_casia=assert_no_casia):
        print("\n[SMOKE TEST FAILED] Data paths / CASIA guard check failed!")
        sys.exit(1)

    try:
        model = check_model_and_weights(cfg["model"], device)
    except Exception:
        print("\n[SMOKE TEST FAILED] Model or weights check failed!")
        sys.exit(1)

    try:
        run_smoke_epochs(cfg, model, device, num_smoke_epochs=args.epochs)
    except Exception as e:
        print(f"\n[SMOKE TEST FAILED] Training/Eval loop failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 65)
    print("[PASS] Data Paths, CASIA Guard & Sample Integrity Verified!")
    print("[PASS] Pretrained Weights & Architecture Initialized!")
    print(f"[PASS] Smoke Epochs ({args.epochs}/{args.epochs}) Completed Successfully!")
    print("[PASS] Forward/Backward & Evaluation Pipeline Verified!")
    print("ALL SYSTEMS GO - READY FOR CASIA-FREE ABLATION EXPERIMENTS!")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
