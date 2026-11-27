import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# Ensure DMV parent directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ablations.evaluate_ablation_independent import (
    count_active_params_m,
    evaluate_pad_model,
    evaluate_recog_model,
)
from data import (
    AuthenticationEvaluationDataset,
    IdentificationEvaluationDataset,
    PADDataset,
    UniqueFingerprintDataset,
)
from metrics import compute_identification_metrics
from models import get_model
from transforms import get_transforms


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate_identification_safe(
    model: torch.nn.Module,
    split_path: str,
    split: str,
    transform,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, float]:
    """Computes Rank-1/Rank-5 identification accuracy when gallery & probes are available."""
    try:
        ds = IdentificationEvaluationDataset(
            split_path=split_path,
            split=split,
            gallery_per_id=1,
            probe_per_id=None,
            transform=transform,
            seed=seed,
        )
        if ds.n_gallery == 0 or ds.n_probes == 0:
            return {}
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        model.eval()
        all_embs, all_labels, all_indices = [], [], []
        for imgs, labels, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type):
                embs, _ = model(imgs, branch="a")
            embs = F.normalize(embs, dim=1).float().cpu()
            all_embs.append(embs)
            all_labels.extend(labels.numpy())
            all_indices.extend(idxs.numpy())

        all_embs = torch.cat(all_embs, dim=0).numpy()
        all_labels = np.array(all_labels)
        order = np.argsort(np.array(all_indices))
        all_embs = all_embs[order]
        all_labels = all_labels[order]

        gal_embs, gal_lbls = all_embs[: ds.n_gallery], all_labels[: ds.n_gallery]
        prb_embs, prb_lbls = all_embs[ds.n_gallery :], all_labels[ds.n_gallery :]
        sim_mat = np.dot(prb_embs, gal_embs.T)
        id_metrics = compute_identification_metrics(sim_mat, prb_lbls, gal_lbls)
        return {
            "rank_1": float(id_metrics.get("rank_1", 0.0)),
            "rank_5": float(id_metrics.get("rank_5", 0.0)),
            "rank_10": float(id_metrics.get("rank_10", 0.0)),
            "n_ids": int(ds.n_ids),
        }
    except Exception as e:
        print(f"  [Info] Skipped identification eval for {split_path}: {e}")
        return {}


def evaluate_recog_on_split(
    model: torch.nn.Module,
    split_path: str,
    split: str,
    cfg: dict,
    device: torch.device,
) -> dict:
    with open(split_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not raw.get(split) or len(raw[split]) < 2:
        return {}

    eval_transform = get_transforms(cfg["data"]["transform_name"])["test"]
    auth_ds = AuthenticationEvaluationDataset(
        split_path=split_path,
        split=split,
        n_genuine_impressions=cfg["data"].get("n_genuine_impressions", 32),
        n_impostor_impressions=cfg["data"].get("n_impostor_impressions", 1),
        impostor_mode=cfg["data"].get("impostor_mode", "all"),
        n_impostor_subset=cfg["data"].get("n_impostor_subset"),
        seed=cfg["general"]["seed"],
    )
    if auth_ds.n_genuine == 0 or auth_ds.n_impostor == 0:
        return {}

    unique_ds = UniqueFingerprintDataset(idx_to_path=auth_ds.idx_to_path, transform=eval_transform)
    auth_loader = DataLoader(
        auth_ds, batch_size=cfg["evaluation"]["auth_batch_size"], shuffle=False
    )
    unique_loader = DataLoader(
        unique_ds, batch_size=cfg["evaluation"]["recog_batch_size"], shuffle=False
    )
    recog_m = evaluate_recog_model(model, auth_loader, unique_loader, device)
    id_m = evaluate_identification_safe(
        model,
        split_path=split_path,
        split=split,
        transform=eval_transform,
        batch_size=cfg["evaluation"]["recog_batch_size"],
        device=device,
        seed=cfg["general"]["seed"],
    )
    res = {
        k: float(v)
        for k, v in recog_m.items()
        if isinstance(v, (int, float, np.floating, np.integer))
    }
    res.update(id_m)
    res["n_genuine"] = int(auth_ds.n_genuine)
    res["n_impostor"] = int(auth_ds.n_impostor)
    return res


def evaluate_pad_on_split(
    model: torch.nn.Module,
    split_path: str,
    split: str,
    cfg: dict,
    device: torch.device,
) -> dict:
    with open(split_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not raw.get(split):
        return {}

    eval_transform = get_transforms(cfg["data"]["transform_name"])["test"]
    pad_ds = PADDataset(split_path=split_path, split=split, transform=eval_transform)
    if len(pad_ds) == 0:
        return {}

    pad_loader = DataLoader(
        pad_ds, batch_size=cfg["evaluation"]["pad_batch_size"], shuffle=False
    )
    pad_m = evaluate_pad_model(model, pad_loader, device)
    res = {
        k: float(v)
        for k, v in pad_m.items()
        if isinstance(v, (int, float, np.floating, np.integer))
    }
    res["n_samples"] = int(len(pad_ds))
    return res


def get_default_experiments(smoke: bool = False) -> list[dict]:
    if smoke:
        return [
            {
                "id": "Exp 1",
                "name": "DualMobileViT (Proposed, w=1.0/1.0)",
                "type": "joint",
                "config": "configs/ablations/local_smoke_test_baseline.yaml",
                "ckpt": "ckpts/smoke_test/exp1_baseline/best_model.pth",
            },
            {
                "id": "Exp 2",
                "name": "Two Independent MobileViTv2",
                "type": "independent",
                "recog_config": "configs/ablations/local_smoke_test_indep_recog.yaml",
                "pad_config": "configs/ablations/local_smoke_test_indep_pad.yaml",
                "recog_ckpt": "ckpts/smoke_test/exp2_independent/best_recog_model.pth",
                "pad_ckpt": "ckpts/smoke_test/exp2_independent/best_pad_model.pth",
            },
            {
                "id": "Exp 3",
                "name": "DualMobileViT + Alternate Batches",
                "type": "joint",
                "config": "configs/ablations/local_smoke_test_alternate.yaml",
                "ckpt": "ckpts/smoke_test/exp3_alternate/best_model.pth",
            },
        ]

    return [
        {
            "id": "Exp 1",
            "name": "DualMobileViT (Proposed, w=1.0/1.0)",
            "type": "joint",
            "config": "configs/ablations/exp1_decoupled_baseline.yaml",
            "ckpt": "ckpts/ablations/exp1_baseline/best_model.pth",
        },
        {
            "id": "Exp 2",
            "name": "Two Independent MobileViTv2",
            "type": "independent",
            "recog_config": "configs/ablations/exp2_independent_recog.yaml",
            "pad_config": "configs/ablations/exp2_independent_pad.yaml",
            "recog_ckpt": "ckpts/ablations/exp2_independent/best_recog_model.pth",
            "pad_ckpt": "ckpts/ablations/exp2_independent/best_pad_model.pth",
        },
        {
            "id": "Exp 3",
            "name": "DualMobileViT + Alternate Batches",
            "type": "joint",
            "config": "configs/ablations/exp3_alternate_batches.yaml",
            "ckpt": "ckpts/ablations/exp3_alternate/best_model.pth",
        },
        {
            "id": "Exp 4a",
            "name": "DualMobileViT (w_r=1.0, w_p=0.5)",
            "type": "joint",
            "config": "configs/ablations/exp4_weights/w_recog_10_pad_05.yaml",
            "ckpt": "ckpts/ablations/exp4_weights/w_10_05/best_model.pth",
        },
        {
            "id": "Exp 4b",
            "name": "DualMobileViT (w_r=1.0, w_p=0.2)",
            "type": "joint",
            "config": "configs/ablations/exp4_weights/w_recog_10_pad_02.yaml",
            "ckpt": "ckpts/ablations/exp4_weights/w_10_02/best_model.pth",
        },
        {
            "id": "Exp 4c",
            "name": "DualMobileViT (w_r=0.5, w_p=1.0)",
            "type": "joint",
            "config": "configs/ablations/exp4_weights/w_recog_05_pad_10.yaml",
            "ckpt": "ckpts/ablations/exp4_weights/w_05_10/best_model.pth",
        },
        {
            "id": "Exp 4d",
            "name": "DualMobileViT (w_r=0.2, w_p=1.0)",
            "type": "joint",
            "config": "configs/ablations/exp4_weights/w_recog_02_pad_10.yaml",
            "ckpt": "ckpts/ablations/exp4_weights/w_02_10/best_model.pth",
        },
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Unified Test & Per-Dataset Evaluator for CASIA-Free Ablation Suite"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("val", "test"),
        help="Split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--per-dataset-dir",
        type=str,
        default="data/per_dataset",
        help="Directory containing per-dataset split JSONs (recog_*.json, pad_*.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/ablations",
        help="Directory to write unified evaluation suite JSON",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Evaluate local smoke test checkpoints instead of full ablation checkpoints",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    per_recog_files = sorted(glob.glob(os.path.join(args.per_dataset_dir, "recog_*.json")))
    per_pad_files = sorted(glob.glob(os.path.join(args.per_dataset_dir, "pad_*.json")))

    print("=" * 70)
    print(f"Unified CASIA-Free Ablation Suite Evaluation | Split={args.split} | Device={device}")
    print(
        f"Per-dataset splits found: {len(per_recog_files)} Recog, {len(per_pad_files)} PAD "
        f"(dir={args.per_dataset_dir})"
    )
    print("=" * 70)

    experiments = get_default_experiments(smoke=args.smoke)
    suite_results = {
        "protocol": "casia_free_no_teacher",
        "split": args.split,
        "smoke": args.smoke,
        "experiments": [],
    }

    for exp in experiments:
        exp_id = exp["id"]
        exp_name = exp["name"]
        print(f"\n>>> [{exp_id}] {exp_name}")

        if exp["type"] == "independent":
            if not (os.path.exists(exp["recog_ckpt"]) and os.path.exists(exp["pad_ckpt"])):
                print(
                    f"  [Skip] Missing checkpoints: {exp['recog_ckpt']} or {exp['pad_ckpt']}"
                )
                continue
            r_cfg = load_config(exp["recog_config"])
            p_cfg = load_config(exp["pad_config"])

            recog_model = get_model(r_cfg["model"]["model_name"], r_cfg["model"]).to(device)
            r_ckpt = torch.load(exp["recog_ckpt"], map_location=device, weights_only=False)
            recog_model.load_state_dict(r_ckpt.get("model", r_ckpt))

            pad_model = get_model(p_cfg["model"]["model_name"], p_cfg["model"]).to(device)
            p_ckpt = torch.load(exp["pad_ckpt"], map_location=device, weights_only=False)
            pad_model.load_state_dict(p_ckpt.get("model", p_ckpt))

            active_params_m = count_active_params_m(recog_model, "a") + count_active_params_m(
                pad_model, "b"
            )
            recog_split = r_cfg["data"].get("recog_split_path") or r_cfg["data"]["split_path"]
            pad_split = p_cfg["data"].get("pad_split_path") or p_cfg["data"]["split_path"]
            eval_r_cfg, eval_p_cfg = r_cfg, p_cfg
        else:
            if not (os.path.exists(exp["config"]) and os.path.exists(exp["ckpt"])):
                print(f"  [Skip] Missing config or checkpoint: {exp['ckpt']}")
                continue
            cfg = load_config(exp["config"])
            model = get_model(cfg["model"]["model_name"], cfg["model"]).to(device)
            ckpt = torch.load(exp["ckpt"], map_location=device, weights_only=False)
            model.load_state_dict(ckpt.get("model", ckpt))

            recog_model, pad_model = model, model
            active_params_m = count_active_params_m(model, None)
            recog_split = cfg["data"]["recog_split_path"]
            pad_split = cfg["data"]["pad_split_path"]
            eval_r_cfg, eval_p_cfg = cfg, cfg

        overall_recog = evaluate_recog_on_split(recog_model, recog_split, args.split, eval_r_cfg, device)
        overall_pad = evaluate_pad_on_split(pad_model, pad_split, args.split, eval_p_cfg, device)

        eer = overall_recog.get("eer", float("nan"))
        ace = overall_pad.get("ace", float("nan"))
        avg_ace_eer = (eer + ace) / 2.0 if (eer == eer and ace == ace) else float("nan")

        # Per-dataset breakdown
        per_dataset_recog = {}
        for rf in per_recog_files:
            ds_name = os.path.basename(rf).replace("recog_", "").replace(".json", "")
            m = evaluate_recog_on_split(recog_model, rf, args.split, eval_r_cfg, device)
            if m:
                per_dataset_recog[ds_name] = m

        per_dataset_pad = {}
        for pf in per_pad_files:
            ds_name = os.path.basename(pf).replace("pad_", "").replace(".json", "")
            m = evaluate_pad_on_split(pad_model, pf, args.split, eval_p_cfg, device)
            if m:
                per_dataset_pad[ds_name] = m

        print(
            f"  [Done] Params: {active_params_m:.2f}M | EER: {eer:.2%} | "
            f"ACE: {ace:.2%} | avg(ACE,EER): {avg_ace_eer:.2%} | "
            f"Per-dataset: {len(per_dataset_recog)} Recog, {len(per_dataset_pad)} PAD"
        )

        suite_results["experiments"].append(
            {
                "id": exp_id,
                "name": exp_name,
                "active_params_M": round(active_params_m, 4),
                "eer": eer,
                "ace": ace,
                "avg_ace_eer": avg_ace_eer,
                "overall_recog": overall_recog,
                "overall_pad": overall_pad,
                "per_dataset_recog": per_dataset_recog,
                "per_dataset_pad": per_dataset_pad,
            }
        )

    out_name = "smoke_evaluation_suite.json" if args.smoke else "test_evaluation_suite.json"
    out_path = os.path.join(args.output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(suite_results, f, indent=2)
    print(f"\n[Saved] Unified evaluation suite -> {out_path}")


if __name__ == "__main__":
    main()
