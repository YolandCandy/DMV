import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from data import (
    AuthenticationEvaluationDataset,
    RecogTrainingDataset,
    UniqueFingerprintDataset,
)
from losses import ArcFaceLoss
from metrics import compute_authentication_metrics
from models import get_model
from schedulers import get_scheduler
from transforms import get_transforms

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def setup_ddp() -> tuple[int, int]:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if "LOCAL_RANK" in os.environ and dist.is_available():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        return local_rank, dist.get_world_size()
    return local_rank, 1


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main() -> bool:
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _unwrap(module):
    return module.module if isinstance(module, DDP) else module


class LocalMetricsLogger:
    """Logs training metrics to JSONL and CSV files directly on disk."""

    def __init__(self, output_dir: str, prefix: str = "recog"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(output_dir, f"{prefix}_training_log.jsonl")
        self.csv_path = os.path.join(output_dir, f"{prefix}_metrics.csv")
        self.csv_initialized = os.path.exists(self.csv_path)

    def log(self, metrics: dict) -> None:
        clean_metrics = {
            k: (v.item() if isinstance(v, (np.generic, torch.Tensor)) and getattr(v, "ndim", 0) == 0 else v)
            for k, v in metrics.items()
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean_metrics) + "\n")

        fieldnames = list(clean_metrics.keys())
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not self.csv_initialized:
                writer.writeheader()
                self.csv_initialized = True
            writer.writerow(clean_metrics)


def save_best(
    ckpt_dir: str,
    best_name: str,
    epoch: int,
    model: nn.Module,
    eer: float,
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, best_name)
    torch.save(
        {
            "epoch": epoch,
            "model": _unwrap(model).state_dict(),
            "eer": eer,
        },
        path,
    )
    tqdm.write(f"  [best model] EER={eer:.2%} saved -> {path}")

    if wandb is not None and wandb.run is not None:
        try:
            artifact = wandb.Artifact(
                name="best-recog-model",
                type="model",
                metadata={"epoch": epoch, "eer": eer},
            )
            artifact.add_file(path)
            wandb.log_artifact(artifact)
            wandb.run.summary["best_val_eer"] = eer
            wandb.run.summary["best_val_eer_epoch"] = epoch
            tqdm.write("  [wandb] best-model artifact logged")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def get_optimizer(opt_name: str, parameters: list, opt_cfg: dict):
    if opt_name == "adam":
        return torch.optim.Adam(
            parameters, lr=opt_cfg["lr"], weight_decay=opt_cfg["weight_decay"]
        )

    raise ValueError("Unknown optimizer: " + opt_name)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def get_embeddings(
    model: torch.nn.Module,
    val_unique_loader: DataLoader,
    device: torch.device,
    epoch: int,
) -> torch.Tensor:
    model.eval()

    embed_dim = _unwrap(model).branch_a_head.out_features
    n_unique_images = len(val_unique_loader.dataset)

    local_embeddings = torch.zeros((n_unique_images, embed_dim), device=device)
    mask = torch.zeros(n_unique_images, device=device, dtype=torch.bool)

    pbar = tqdm(
        val_unique_loader,
        desc=f"Epoch {epoch:03d} [val extract]",
        leave=False,
        unit="batch",
        disable=not is_main(),
    )

    for idxs, imgs in pbar:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type):
            embs, _ = model(imgs, branch="a")
        embs = F.normalize(embs, dim=1).float()

        local_embeddings[idxs] = embs
        mask[idxs] = True

    counts = torch.zeros(n_unique_images, device=device)
    counts[mask] = 1.0

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_embeddings, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    global_embeddings = local_embeddings / counts.clamp_min(1.0).unsqueeze(1)
    return global_embeddings


@torch.no_grad()
def evaluate(
    val_loader: DataLoader,
    global_embeddings: torch.Tensor,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    all_scores, all_labels = [], []

    pbar = tqdm(
        val_loader,
        desc=f"Epoch {epoch:03d} [val evaluate]",
        leave=False,
        unit="batch",
        disable=not is_main(),
    )

    for idx_a, idx_b, labels in pbar:
        idx_a = idx_a.to(device, non_blocking=True)
        idx_b = idx_b.to(device, non_blocking=True)

        emb_a = global_embeddings[idx_a]
        emb_b = global_embeddings[idx_b]

        cos_sim = (emb_a * emb_b).sum(dim=1)

        all_scores.append(cos_sim.float().cpu().numpy())
        all_labels.append(labels.numpy())

    metrics = compute_authentication_metrics(
        np.concatenate(all_scores), np.concatenate(all_labels)
    )

    return metrics


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: nn.Module,
    arcface_loss: nn.Module,
    train_loader: DataLoader,
    train_sampler,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    arcface_loss.train()

    if hasattr(train_sampler, "set_epoch"):
        train_sampler.set_epoch(epoch)

    total_loss = 0.0
    all_params = list(model.parameters()) + list(arcface_loss.parameters())

    pbar = tqdm(
        train_loader,
        desc=f"[train] Epoch {epoch:03d}",
        leave=False,
        unit="batch",
        disable=not is_main(),
    )

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type):
            embeddings, _ = model(images, branch="a")
            loss, _ = arcface_loss(embeddings, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()
        if new_scale >= old_scale:
            scheduler.step()

        loss_val = loss.item()
        lr_val = scheduler.get_last_lr()[0]
        total_loss += loss_val

        pbar.set_postfix(loss=f"{loss_val:.4f}", lr=f"{lr_val:.2e}")

    return total_loss / max(1, len(train_loader))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(cfg: dict) -> None:
    general_cfg = cfg["general"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = cfg["loss"]
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["scheduler"]
    output_cfg = cfg["output"]
    wandb_cfg = cfg.get("wandb", {})
    eval_cfg = cfg["evaluation"]

    # ── DDP init ────────────────────────────────────────────────────────────
    local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    set_seed(general_cfg["seed"] + local_rank)

    logger = None
    if is_main():
        print(f"Device: {device}  |  world_size: {world_size}")
        logger = LocalMetricsLogger(output_cfg["checkpoint_dir"], prefix="recog")

        if wandb is not None and wandb_cfg.get("api_key"):
            wandb.login(key=wandb_cfg["api_key"])
            wandb.init(project=wandb_cfg.get("project", "DMV-Recognition"), config=cfg)

    # ── Transforms ────────────────────────────────────────────────────────
    transform = get_transforms(data_cfg["transform_name"])
    train_transform = transform["train"]
    eval_transform = transform["test"]

    # ── Datasets ──────────────────────────────────────────────────────────
    split_path = data_cfg.get("recog_split_path") or data_cfg["split_path"]
    train_dataset = RecogTrainingDataset(
        split_path=split_path,
        transform=train_transform,
    )
    val_dataset = AuthenticationEvaluationDataset(
        split_path=split_path,
        split="val",
        n_genuine_impressions=data_cfg["n_genuine_impressions"],
        n_impostor_impressions=data_cfg["n_impostor_impressions"],
        impostor_mode=data_cfg["impostor_mode"],
        n_impostor_subset=data_cfg.get("n_impostor_subset"),
        seed=general_cfg["seed"],
    )
    unique_val_dataset = UniqueFingerprintDataset(
        idx_to_path=val_dataset.idx_to_path, transform=eval_transform
    )

    if is_main():
        print(f"\n{train_dataset}")
        print(f"{val_dataset}")

    # ── Dataloaders ───────────────────────────────────────────────────────
    global_batch_size = train_cfg["recog_batch_size"]
    local_batch_size = max(1, global_batch_size // world_size)

    ddp_active = dist.is_available() and dist.is_initialized()
    if ddp_active:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=local_rank,
            shuffle=True,
            seed=general_cfg["seed"],
        )
        unique_val_sampler = DistributedSampler(
            unique_val_dataset,
            num_replicas=world_size,
            rank=local_rank,
            shuffle=False,
            drop_last=False,
        )
    else:
        train_sampler = None
        unique_val_sampler = None

    num_workers = train_cfg["num_workers"]
    pin_memory = train_cfg.get("pin_memory", True)
    drop_last = train_cfg.get("drop_last", False)
    worker_kwargs = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = train_cfg.get("persistent_workers", True)
        worker_kwargs["prefetch_factor"] = train_cfg.get("prefetch_factor", 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **worker_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_cfg["auth_batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **worker_kwargs,
    )

    unique_val_loader = DataLoader(
        unique_val_dataset,
        batch_size=eval_cfg.get("recog_batch_size", local_batch_size),
        sampler=unique_val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **worker_kwargs,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = get_model(model_cfg["model_name"], model_cfg).to(device)
    if model_cfg.get("ckpt_path"):
        model.load_state_dict(
            torch.load(model_cfg["ckpt_path"], map_location="cpu")["model"]
        )
        tqdm.write(f"  [model] loaded from {model_cfg['ckpt_path']}")
    if ddp_active:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    if is_main():
        unwrapped = _unwrap(model)
        active_params = (
            sum(p.numel() for p in unwrapped.shared_stem.parameters())
            + sum(p.numel() for p in unwrapped.shared_stages.parameters())
            + sum(p.numel() for p in unwrapped.branch_a_stages.parameters())
            + sum(p.numel() for p in unwrapped.branch_a_final_conv.parameters())
            + sum(p.numel() for p in unwrapped.branch_a_head.parameters())
        ) / 1e6
        print(f"[model] {model_cfg['model_name']} (active Recog params: {active_params:.2f}M)")

    # ── Loss ──────────────────────────────────────────────────────────────
    n_ids = train_dataset.n_ids
    arcface_loss = ArcFaceLoss(
        embed_dim=model_cfg["branch_a_num_classes"],
        num_classes=n_ids,
        margin=loss_cfg["margin"],
        scale=loss_cfg["scale"],
    ).to(device)
    if ddp_active:
        arcface_loss = DDP(arcface_loss, device_ids=[local_rank], output_device=local_rank)

    # ── Optimizer, Scheduler, Scaler ──────────────────────────────────────
    all_parameters = list(model.parameters()) + list(arcface_loss.parameters())
    optimizer = get_optimizer(opt_cfg["opt_name"], all_parameters, opt_cfg)

    scheduler = get_scheduler(
        sched_cfg["sched_name"],
        optimizer,
        iters=max(1, len(train_loader)),
        epochs=train_cfg["epochs"],
        sched_cfg=sched_cfg,
    )

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # ── Training loop ─────────────────────────────────────────────────────
    start_epoch = 1
    best_eer = float("inf")

    if is_main():
        os.makedirs(output_cfg["checkpoint_dir"], exist_ok=True)
        print("\n" + "=" * 60)
        print(f"Starting recognition training | steps_per_epoch={len(train_loader)}")
        print("=" * 60)

    epoch_pbar = tqdm(
        range(start_epoch, train_cfg["epochs"] + 1),
        desc="Training",
        unit="epoch",
        disable=not is_main(),
    )

    for epoch in epoch_pbar:
        start_t = time.time()
        avg_loss = train_one_epoch(
            model,
            arcface_loss,
            train_loader,
            train_sampler,
            optimizer,
            scheduler,
            scaler,
            device,
            epoch,
        )

        if ddp_active:
            dist.barrier()

        global_embeddings = get_embeddings(
            _unwrap(model), unique_val_loader, device, epoch
        )

        if is_main():
            metrics = evaluate(val_loader, global_embeddings, device, epoch)
            elapsed = time.time() - start_t

            epoch_pbar.set_postfix(
                loss=f"{avg_loss:.4f}",
                eer=f"{metrics['eer']:.2%}",
            )
            tqdm.write(
                f"Epoch {epoch:03d} | avg loss: {avg_loss:.4f} | "
                f"val EER: {metrics['eer']:.2%}  (thr={metrics['eer_threshold']:.4f}) | "
                f"val TAR@FAR=0.1: {metrics['tar_at_far_0.1']:.2%} | "
                f"val TAR@FAR=0.01: {metrics['tar_at_far_0.01']:.2%} | "
                f"val TAR@FAR=0.001: {metrics['tar_at_far_0.001']:.2%}"
            )

            local_log_entry = {
                "epoch": epoch,
                "train/loss": avg_loss,
                "val/eer": metrics["eer"],
                "val/eer_threshold": metrics["eer_threshold"],
                "val/tar_at_far_0.1": metrics["tar_at_far_0.1"],
                "val/tar_at_far_0.01": metrics["tar_at_far_0.01"],
                "val/tar_at_far_0.001": metrics["tar_at_far_0.001"],
                "lr": scheduler.get_last_lr()[0],
                "steps_per_epoch": len(train_loader),
                "time_sec": round(elapsed, 2),
            }
            logger.log(local_log_entry)

            if wandb is not None and wandb.run is not None:
                wandb.log(local_log_entry)

            if metrics["eer"] < best_eer:
                best_eer = metrics["eer"]
                save_best(
                    output_cfg["checkpoint_dir"],
                    output_cfg["best_model_name"],
                    epoch,
                    model,
                    metrics["eer"],
                )

        if ddp_active:
            dist.barrier()

    if is_main():
        print("=" * 60)
        print(f"Training complete. Best val EER: {best_eer:.2%}")
        print("=" * 60)

        if wandb is not None and wandb.run is not None:
            wandb.finish()

    cleanup_ddp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognition Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablations/exp2_independent_recog.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg)
