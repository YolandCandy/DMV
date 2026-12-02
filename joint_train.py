import argparse
import csv
import gc
import itertools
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
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from data import (
    AuthenticationEvaluationDataset,
    PADDataset,
    RecogTrainingDataset,
    UniqueFingerprintDataset,
)
from losses import ArcFaceLoss
from metrics import compute_authentication_metrics, compute_pad_metrics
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

    DEFAULT_CSV_FIELDS = [
        "epoch",
        "train/loss",
        "train/recog_loss",
        "train/pad_loss",
        "val/eer",
        "val/eer_threshold",
        "val/ace",
        "val/apcer",
        "val/bpcer",
        "val/pad_threshold",
        "val/avg_ace_eer",
        "lr",
        "steps_per_epoch",
        "sync_mode",
        "time_sec",
    ]

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(output_dir, "training_log.jsonl")
        self.csv_path = os.path.join(output_dir, "metrics.csv")
        self.csv_initialized = os.path.exists(self.csv_path)
        self.fieldnames = list(self.DEFAULT_CSV_FIELDS)
        if self.csv_initialized:
            try:
                with open(self.csv_path, "r", encoding="utf-8") as f:
                    header = f.readline().strip()
                if header:
                    self.fieldnames = [h.strip() for h in header.split(",")]
            except Exception:
                pass

    def log(self, metrics: dict) -> None:
        clean_metrics = {
            k: (v.item() if isinstance(v, (np.generic, torch.Tensor)) and getattr(v, "ndim", 0) == 0 else v)
            for k, v in metrics.items()
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean_metrics) + "\n")

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=self.fieldnames, extrasaction="ignore", restval=""
            )
            if not self.csv_initialized:
                writer.writeheader()
                self.csv_initialized = True
            writer.writerow(clean_metrics)


def save_last_checkpoint(
    ckpt_dir: str,
    epoch: int,
    model: nn.Module,
    arcface_loss: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    best_avg_ace_eer: float,
    filename: str = "last_ckpt.pth",
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, filename)
    tmp_path = path + ".tmp"
    torch.save(
        {
            "epoch": epoch,
            "model": _unwrap(model).state_dict(),
            "arcface_loss": _unwrap(arcface_loss).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_avg_ace_eer": float(best_avg_ace_eer),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def save_best(
    ckpt_dir: str,
    best_name: str,
    epoch: int,
    model: nn.Module,
    avg_ace_eer: float,
) -> None:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, best_name)
    torch.save(
        {
            "epoch": int(epoch),
            "model": _unwrap(model).state_dict(),
            "avg_ace_eer": float(avg_ace_eer),
        },
        path,
    )
    tqdm.write(f"  [best model] avg(ACE,EER)={avg_ace_eer:.2%} saved -> {path}")

    if wandb is not None and wandb.run is not None:
        try:
            artifact = wandb.Artifact(
                name="best-model",
                type="model",
                metadata={"epoch": epoch, "avg_ace_eer": avg_ace_eer},
            )
            artifact.add_file(path)
            wandb.log_artifact(artifact)
            wandb.run.summary["best_val_avg_ace_eer"] = avg_ace_eer
            wandb.run.summary["best_val_avg_ace_eer_epoch"] = epoch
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
# Recognition Evaluation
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
        desc=f"Epoch {epoch:03d} [recog extract]",
        leave=False,
        unit="batch",
        disable=not is_main(),
    )

    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    for idxs, imgs in pbar:
        imgs = imgs.to(device, non_blocking=True, memory_format=mem_fmt)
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
def evaluate_recog(
    val_loader: DataLoader,
    global_embeddings: torch.Tensor,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    all_scores, all_labels = [], []

    pbar = tqdm(
        val_loader,
        desc=f"Epoch {epoch:03d} [recog eval]",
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
        np.concatenate(all_scores), np.concatenate(all_labels), return_curves=False
    )

    return metrics


# ---------------------------------------------------------------------------
# PAD Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_pad(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
) -> dict[str, float] | None:
    model.eval()

    total_loss = 0.0
    n_batches = 0
    all_probs, all_labels = [], []
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format

    pbar = tqdm(
        val_loader,
        desc=f"Epoch {epoch:03d} [pad eval]",
        leave=False,
        unit="batch",
        disable=not is_main(),
    )

    for images, labels in pbar:
        images = images.to(device, non_blocking=True, memory_format=mem_fmt)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type):
            _, logits = model(images, branch="b")
            loss = F.binary_cross_entropy_with_logits(logits.squeeze(1), labels.float())

        total_loss += loss.item()
        n_batches += 1

        probs = torch.sigmoid(logits)
        all_probs.append(probs.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    local_probs = np.concatenate(all_probs) if all_probs else np.empty((0, 1), dtype=np.float32)
    local_labels = np.concatenate(all_labels) if all_labels else np.empty((0,), dtype=np.int64)

    if dist.is_available() and dist.is_initialized():
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, (total_loss, n_batches, local_probs, local_labels))
        if not is_main():
            return None
        total_loss = sum(g[0] for g in gathered)
        n_batches = sum(g[1] for g in gathered)
        all_probs_arr = np.concatenate([g[2] for g in gathered if len(g[2]) > 0])
        all_labels_arr = np.concatenate([g[3] for g in gathered if len(g[3]) > 0])
    else:
        all_probs_arr = local_probs
        all_labels_arr = local_labels

    avg_loss = total_loss / max(1, n_batches)
    metrics = compute_pad_metrics(all_probs_arr, all_labels_arr)

    return {"loss": avg_loss, **metrics}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _cycle_loader(loader: DataLoader, sampler=None, epoch: int = 0):
    """Memory-safe infinite loader iterator (avoids itertools.cycle caching all batches in RAM)."""
    wrap = 0
    while True:
        if wrap > 0 and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch * 100 + wrap)
        yield from loader
        wrap += 1


def train_one_epoch(
    model: nn.Module,
    arcface_loss: nn.Module,
    recog_loader: DataLoader,
    recog_sampler,
    pad_loader: DataLoader,
    pad_sampler,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    steps_per_epoch: int,
    recog_weight: float,
    pad_weight: float,
    sync_mode: str = "max_cycle",
) -> tuple[float, float, float]:
    model.train()
    arcface_loss.train()
    if hasattr(recog_sampler, "set_epoch"):
        recog_sampler.set_epoch(epoch)
    if hasattr(pad_sampler, "set_epoch"):
        pad_sampler.set_epoch(epoch)

    total_loss_t = torch.zeros((), device=device)
    total_recog_t = torch.zeros((), device=device)
    total_pad_t = torch.zeros((), device=device)
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format

    all_params = list(model.parameters()) + list(arcface_loss.parameters())

    if sync_mode == "max_cycle":
        r_iter = (
            _cycle_loader(recog_loader, recog_sampler, epoch)
            if len(recog_loader) < steps_per_epoch
            else iter(recog_loader)
        )
        p_iter = (
            _cycle_loader(pad_loader, pad_sampler, epoch)
            if len(pad_loader) < steps_per_epoch
            else iter(pad_loader)
        )
        paired_iter = itertools.islice(zip(r_iter, p_iter), steps_per_epoch)
    else:
        paired_iter = zip(recog_loader, pad_loader)

    pbar = tqdm(
        paired_iter,
        desc=f"[train] Epoch {epoch:03d}",
        total=steps_per_epoch,
        leave=False,
        unit="step",
        disable=not is_main(),
    )

    log_interval = 10
    for step_idx, ((recog_images, recog_labels), (pad_images, pad_labels)) in enumerate(
        pbar, start=1
    ):
        recog_images = recog_images.to(device, non_blocking=True, memory_format=mem_fmt)
        recog_labels = recog_labels.to(device, non_blocking=True)
        pad_images = pad_images.to(device, non_blocking=True, memory_format=mem_fmt)
        pad_labels = pad_labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type):
            # Single shared forward pass on concatenated batch (DDP-safe),
            # then split features immediately before Branch A / Branch B stages
            # so each branch only computes on its own half-batch (~2x less branch FLOPs).
            n_recog = recog_images.size(0)
            combined = torch.cat([recog_images, pad_images], dim=0)
            embs, logits = model(combined, n_recog=n_recog)

            # Losses
            recog_loss, _ = arcface_loss(embs, recog_labels)
            pad_loss = F.binary_cross_entropy_with_logits(
                logits.squeeze(1), pad_labels.float()
            )

            loss = recog_weight * recog_loss + pad_weight * pad_loss

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()
        if new_scale >= old_scale:
            scheduler.step()

        total_loss_t += loss.detach()
        total_recog_t += recog_loss.detach()
        total_pad_t += pad_loss.detach()

        if is_main() and (step_idx == 1 or step_idx % log_interval == 0 or step_idx == steps_per_epoch):
            lr_val = scheduler.get_last_lr()[0]
            pbar.set_postfix(
                total=f"{loss.item():.4f}",
                recog=f"{recog_loss.item():.4f}",
                pad=f"{pad_loss.item():.4f}",
                lr=f"{lr_val:.2e}",
            )

    denom = max(1, steps_per_epoch)
    avg_loss = (total_loss_t / denom).item()
    avg_recog_loss = (total_recog_t / denom).item()
    avg_pad_loss = (total_pad_t / denom).item()
    return avg_loss, avg_recog_loss, avg_pad_loss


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
        logger = LocalMetricsLogger(output_cfg["checkpoint_dir"])

        if wandb is not None and wandb_cfg.get("api_key"):
            wandb.login(key=wandb_cfg["api_key"])
            wandb.init(project=wandb_cfg.get("project", "DMV-Joint"), config=cfg)

    # ── Transforms ────────────────────────────────────────────────────────
    transform = get_transforms(data_cfg["transform_name"])
    train_transform = transform["train"]
    eval_transform = transform["test"]

    # ── Recognition Datasets ─────────────────────────────────────────────
    recog_train_dataset = RecogTrainingDataset(
        split_path=data_cfg["recog_split_path"],
        transform=train_transform,
    )
    recog_val_dataset = AuthenticationEvaluationDataset(
        split_path=data_cfg["recog_split_path"],
        split="val",
        n_genuine_impressions=data_cfg["n_genuine_impressions"],
        n_impostor_impressions=data_cfg["n_impostor_impressions"],
        impostor_mode=data_cfg["impostor_mode"],
        n_impostor_subset=data_cfg.get("n_impostor_subset"),
        seed=general_cfg["seed"],
    )
    unique_val_dataset = UniqueFingerprintDataset(
        idx_to_path=recog_val_dataset.idx_to_path, transform=eval_transform
    )

    # ── PAD Datasets ─────────────────────────────────────────────────────
    pad_train_dataset = PADDataset(
        split_path=data_cfg["pad_split_path"],
        split="train",
        transform=train_transform,
    )
    pad_val_dataset = PADDataset(
        split_path=data_cfg["pad_split_path"],
        split="val",
        transform=eval_transform,
    )

    if is_main():
        print(f"\n{recog_train_dataset}")
        print(f"{recog_val_dataset}")
        print(f"{pad_train_dataset}")
        print(f"{pad_val_dataset}")

    # ── Dataloaders ───────────────────────────────────────────────────────
    global_recog_batch_size = train_cfg["recog_batch_size"]
    local_recog_batch_size = max(1, global_recog_batch_size // world_size)
    global_pad_batch_size = train_cfg["pad_batch_size"]
    local_pad_batch_size = max(1, global_pad_batch_size // world_size)

    ddp_active = dist.is_available() and dist.is_initialized()
    if ddp_active:
        recog_train_sampler = DistributedSampler(
            recog_train_dataset,
            num_replicas=world_size,
            rank=local_rank,
            shuffle=True,
            seed=general_cfg["seed"],
        )
        pad_train_sampler = DistributedSampler(
            pad_train_dataset,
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
        recog_train_sampler = None
        pad_train_sampler = None
        unique_val_sampler = None

    num_workers = train_cfg["num_workers"]
    val_num_workers = min(2, num_workers)
    pin_memory = train_cfg.get("pin_memory", True)
    drop_last = train_cfg.get("drop_last", False)
    train_worker_kwargs = {}
    if num_workers > 0:
        train_worker_kwargs["persistent_workers"] = train_cfg.get("persistent_workers", True)
        train_worker_kwargs["prefetch_factor"] = train_cfg.get("prefetch_factor", 2)
    val_worker_kwargs = {}
    if val_num_workers > 0:
        val_worker_kwargs["prefetch_factor"] = train_cfg.get("prefetch_factor", 2)

    recog_train_loader = DataLoader(
        recog_train_dataset,
        batch_size=local_recog_batch_size,
        sampler=recog_train_sampler,
        shuffle=(recog_train_sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **train_worker_kwargs,
    )

    pad_train_loader = DataLoader(
        pad_train_dataset,
        batch_size=local_pad_batch_size,
        sampler=pad_train_sampler,
        shuffle=(pad_train_sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        **train_worker_kwargs,
    )

    # Pure in-memory index tuples: num_workers=0 avoids worker spawn & IPC overhead
    recog_val_loader = DataLoader(
        recog_val_dataset,
        batch_size=eval_cfg["auth_batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    unique_val_loader = DataLoader(
        unique_val_dataset,
        batch_size=eval_cfg.get("recog_batch_size", local_recog_batch_size),
        sampler=unique_val_sampler,
        shuffle=False,
        num_workers=val_num_workers,
        pin_memory=False,
        **val_worker_kwargs,
    )

    pad_val_shard = (
        Subset(pad_val_dataset, list(range(local_rank, len(pad_val_dataset), world_size)))
        if ddp_active
        else pad_val_dataset
    )
    pad_val_loader = DataLoader(
        pad_val_shard,
        batch_size=eval_cfg.get("pad_batch_size", local_pad_batch_size),
        shuffle=False,
        num_workers=val_num_workers,
        pin_memory=False,
        **val_worker_kwargs,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    mem_fmt = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    model = get_model(model_cfg["model_name"], model_cfg).to(device, memory_format=mem_fmt)
    if model_cfg.get("ckpt_path"):
        model.load_state_dict(
            torch.load(model_cfg["ckpt_path"], map_location="cpu")["model"]
        )
        tqdm.write(f"  [model] loaded from {model_cfg['ckpt_path']}")
    if ddp_active:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if is_main():
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[model] {model_cfg['model_name']}  ({n_params:.2f}M params)")

    # ── Loss ──────────────────────────────────────────────────────────────
    n_ids = recog_train_dataset.n_ids
    arcface_loss = ArcFaceLoss(
        embed_dim=model_cfg["branch_a_num_classes"],
        num_classes=n_ids,
        margin=loss_cfg["margin"],
        scale=loss_cfg["scale"],
    ).to(device)
    if ddp_active:
        arcface_loss = DDP(arcface_loss, device_ids=[local_rank], output_device=local_rank)

    # ── Optimizer, Scheduler, Scaler ──────────────────────────────────────
    all_params = list(model.parameters()) + list(arcface_loss.parameters())
    optimizer = get_optimizer(
        opt_name=opt_cfg["opt_name"], parameters=all_params, opt_cfg=opt_cfg
    )

    sync_mode = train_cfg.get("sync_mode", "max_cycle")
    if sync_mode not in ("max_cycle", "min_zip"):
        raise ValueError(f"Unsupported sync_mode: {sync_mode}. Use 'max_cycle' or 'min_zip'.")

    if sync_mode == "max_cycle":
        steps_per_epoch = max(len(recog_train_loader), len(pad_train_loader))
    else:
        steps_per_epoch = min(len(recog_train_loader), len(pad_train_loader))

    total_epochs = int(train_cfg["epochs"])
    scheduler = get_scheduler(
        sched_name=sched_cfg["sched_name"],
        optimizer=optimizer,
        iters=max(1, steps_per_epoch),
        epochs=total_epochs,
        sched_cfg=sched_cfg,
    )

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # ── Training loop & Auto-Resume ───────────────────────────────────────
    start_epoch = 1
    best_avg_ace_eer = float("inf")
    last_ckpt_path = os.path.join(output_cfg["checkpoint_dir"], "last_ckpt.pth")
    if train_cfg.get("auto_resume", True) and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        _unwrap(model).load_state_dict(ckpt["model"])
        if "arcface_loss" in ckpt:
            _unwrap(arcface_loss).load_state_dict(ckpt["arcface_loss"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_avg_ace_eer = float(ckpt.get("best_avg_ace_eer", float("inf")))
        if is_main():
            print(
                f"[Resume] Loaded {last_ckpt_path} -> resuming from epoch {start_epoch}/{total_epochs} "
                f"(best avg(ACE,EER)={best_avg_ace_eer:.2%})"
            )

    eval_every = max(1, int(train_cfg.get("eval_every", 1)))
    eval_last_n = max(0, int(train_cfg.get("eval_last_n_epochs", 10)))

    if is_main():
        os.makedirs(output_cfg["checkpoint_dir"], exist_ok=True)
        print("\n" + "=" * 60)
        print(
            f"Starting joint training | sync_mode={sync_mode} | "
            f"recog_steps={len(recog_train_loader)}, pad_steps={len(pad_train_loader)} -> "
            f"steps_per_epoch={steps_per_epoch} | eval_every={eval_every} (last {eval_last_n} ep)"
        )
        print("=" * 60)

    epoch_pbar = tqdm(
        range(start_epoch, total_epochs + 1),
        desc="Training",
        unit="epoch",
        disable=not is_main(),
    )

    for epoch in epoch_pbar:
        start_t = time.time()
        avg_loss, avg_recog_loss, avg_pad_loss = train_one_epoch(
            model,
            arcface_loss,
            recog_train_loader,
            recog_train_sampler,
            pad_train_loader,
            pad_train_sampler,
            optimizer,
            scheduler,
            scaler,
            device,
            epoch,
            steps_per_epoch,
            loss_cfg["recog_weight"],
            loss_cfg["pad_weight"],
            sync_mode=sync_mode,
        )

        if ddp_active:
            dist.barrier()

        should_eval = (
            epoch == 1
            or epoch % eval_every == 0
            or epoch > total_epochs - eval_last_n
            or epoch == total_epochs
        )

        if should_eval:
            # ── Recognition & PAD evaluation (both parallelized across DDP) ──
            global_embeddings = get_embeddings(
                _unwrap(model), unique_val_loader, device, epoch
            )
            pad_metrics = evaluate_pad(_unwrap(model), pad_val_loader, device, epoch)

            if is_main():
                recog_metrics = evaluate_recog(
                    recog_val_loader, global_embeddings, device, epoch
                )

                eer = recog_metrics["eer"]
                ace = pad_metrics["ace"]
                avg_ace_eer = (ace + eer) / 2.0
                elapsed = time.time() - start_t

                epoch_pbar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    avg_ace_eer=f"{avg_ace_eer:.2%}",
                )
                tqdm.write(
                    f"Epoch {epoch:03d} | "
                    f"loss: {avg_loss:.4f} "
                    f"(recog_loss={avg_recog_loss:.4f}, pad_loss={avg_pad_loss:.4f}) | "
                    f"val EER: {eer:.2%} (thr={recog_metrics['eer_threshold']:.4f}) | "
                    f"val ACE: {ace:.2%} "
                    f"(APCER={pad_metrics['apcer']:.2%}, BPCER={pad_metrics['bpcer']:.2%}) "
                    f"(thr={pad_metrics['threshold']:.4f}) | "
                    f"avg(ACE,EER): {avg_ace_eer:.2%} | {elapsed:.1f}s"
                )

                local_log_entry = {
                    "epoch": epoch,
                    "train/loss": avg_loss,
                    "train/recog_loss": avg_recog_loss,
                    "train/pad_loss": avg_pad_loss,
                    "val/eer": eer,
                    "val/eer_threshold": recog_metrics["eer_threshold"],
                    "val/ace": ace,
                    "val/apcer": pad_metrics["apcer"],
                    "val/bpcer": pad_metrics["bpcer"],
                    "val/pad_threshold": pad_metrics["threshold"],
                    "val/avg_ace_eer": avg_ace_eer,
                    "lr": scheduler.get_last_lr()[0],
                    "steps_per_epoch": steps_per_epoch,
                    "sync_mode": sync_mode,
                    "time_sec": round(elapsed, 2),
                }
                logger.log(local_log_entry)

                if wandb is not None and wandb.run is not None:
                    wandb.log(local_log_entry)

                if avg_ace_eer < best_avg_ace_eer:
                    best_avg_ace_eer = avg_ace_eer
                    save_best(
                        output_cfg["checkpoint_dir"],
                        output_cfg["best_model_name"],
                        epoch,
                        model,
                        avg_ace_eer,
                    )

                save_last_checkpoint(
                    output_cfg["checkpoint_dir"],
                    epoch,
                    model,
                    arcface_loss,
                    optimizer,
                    scheduler,
                    scaler,
                    best_avg_ace_eer,
                )
            del global_embeddings, pad_metrics
            gc.collect()
        else:
            if is_main():
                elapsed = time.time() - start_t
                epoch_pbar.set_postfix(loss=f"{avg_loss:.4f}")
                tqdm.write(
                    f"Epoch {epoch:03d} | "
                    f"loss: {avg_loss:.4f} "
                    f"(recog_loss={avg_recog_loss:.4f}, pad_loss={avg_pad_loss:.4f}) | "
                    f"[val skipped] | {elapsed:.1f}s"
                )
                local_log_entry = {
                    "epoch": epoch,
                    "train/loss": avg_loss,
                    "train/recog_loss": avg_recog_loss,
                    "train/pad_loss": avg_pad_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "steps_per_epoch": steps_per_epoch,
                    "sync_mode": sync_mode,
                    "time_sec": round(elapsed, 2),
                }
                logger.log(local_log_entry)
                if wandb is not None and wandb.run is not None:
                    wandb.log(local_log_entry)

        if ddp_active:
            dist.barrier()

    if is_main():
        print("=" * 60)
        print(f"Training complete. Best val avg(ACE, EER): {best_avg_ace_eer:.2%}")
        print("=" * 60)

        if wandb is not None and wandb.run is not None:
            wandb.finish()

    cleanup_ddp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Joint Training (Recognition + PAD)")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablations/exp1_decoupled_baseline.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg)
