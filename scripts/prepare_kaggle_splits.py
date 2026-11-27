import argparse
import json
import os
import sys

# Ensure DMV parent directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data import (
    create_LivDet_splits,
    create_pad_splits,
    create_recog_splits,
    unify_pad_splits,
    unify_recog_splits,
)

IMG_EXTS = (".tif", ".bmp", ".png", ".jpg", ".jpeg")

# Exact top-level directory names expected by DMV/data.py::_extract_id
NAMED_RECOG_DATASETS = (
    "SD302",
    "SD301a",
    "PolyU",
    "Neurotechnology-CrossMatch",
    "Neurotechnology-UareU",
)


def _has_images_recursive(directory: str) -> bool:
    for _, _, files in os.walk(directory):
        if any(f.lower().endswith(IMG_EXTS) for f in files):
            return True
    return False


def find_dataset_subdirs(
    base_dir: str, exclude_casia: bool = True
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """
    Scans base_dir (e.g. /kaggle/input or local data dir) for Recognition and PAD datasets.

    Returns:
        recog_sources: list of (dataset_key, dir_path)
        livdet_sources: list of (dataset_key, dir_path)
        atvs_sources: list of (dataset_key, dir_path)
        excluded_casia: list of CASIA paths skipped when exclude_casia=True
    """
    recog_sources: dict[str, str] = {}
    livdet_sources: dict[str, str] = {}
    atvs_sources: dict[str, str] = {}
    excluded_casia: list[str] = []

    print(f"Scanning '{base_dir}' for fingerprint datasets (exclude_casia={exclude_casia})...")

    for root, dirs, files in os.walk(base_dir):
        norm = root.replace("\\", "/")
        base_name = os.path.basename(norm)

        # 1. CASIA Guard
        if "casia" in base_name.lower() or "casia" in norm.lower():
            if exclude_casia:
                if root not in excluded_casia:
                    excluded_casia.append(root)
                dirs[:] = []  # Do not descend into CASIA subdirs
                continue
            elif any(f.lower().endswith(IMG_EXTS) for f in files):
                key = base_name
                recog_sources.setdefault(key, root)
                continue

        # 2. Named top-level Recognition datasets (SD302, SD301a, PolyU, Neurotechnology-*)
        if base_name in NAMED_RECOG_DATASETS:
            if _has_images_recursive(root):
                recog_sources.setdefault(base_name, root)
            dirs[:] = []  # Already captured as a root
            continue

        # 3. ATVS-FF (PAD dataset)
        if base_name == "ATVS-FF":
            if _has_images_recursive(root):
                atvs_sources.setdefault("ATVS-FF", root)
            dirs[:] = []
            continue

        # 4. FVC subdirectories (e.g., FVC/FVC2000/Db1..Db4)
        if any(base_name == f"Db{i}" for i in range(1, 5)) and "FVC" in norm:
            if any(f.lower().endswith(IMG_EXTS) for f in files):
                parent_name = os.path.basename(os.path.dirname(norm))
                key = f"{parent_name}_{base_name}"
                recog_sources.setdefault(key, root)
            continue

        # 5. LivDet sensor directories (contain Train and/or Test under LivDet/<year>/<sensor>)
        if "LivDet" in norm and ("Train" in dirs or "Test" in dirs):
            parts = norm.split("/")
            if "LivDet" in parts:
                livdet_idx = parts.index("LivDet")
                if len(parts) >= livdet_idx + 3:
                    year = parts[livdet_idx + 1]
                    sensor = parts[livdet_idx + 2]
                    sensor_dir = os.path.normpath("/".join(parts[: livdet_idx + 3]))
                    key = f"{year}_{sensor}"
                    livdet_sources.setdefault(key, sensor_dir)
                    dirs[:] = []
                    continue

    return (
        sorted(recog_sources.items()),
        sorted(livdet_sources.items()),
        sorted(atvs_sources.items()),
        sorted(set(excluded_casia)),
    )


def assert_no_casia_in_split(split_path: str) -> None:
    """Strictly verifies that zero CASIA file paths or finger IDs exist in a split JSON."""
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    leaked = []
    for split_name in ("train", "val", "test"):
        entries = data.get(split_name, {})
        if isinstance(entries, dict):
            for finger_id, paths in entries.items():
                if "casia" in str(finger_id).lower():
                    leaked.append(f"{split_name}:{finger_id}")
                for item in paths:
                    p = item[0] if isinstance(item, list) else item
                    if "casia" in str(p).lower():
                        leaked.append(str(p))

    if leaked:
        raise AssertionError(
            f"[CASIA GUARD FAILED] Found {len(leaked)} CASIA entries in {split_path}! "
            f"Examples: {leaked[:5]}"
        )
    print(f"[CASIA GUARD PASSED] Verified 0 CASIA entries in {split_path}.")


def main():
    parser = argparse.ArgumentParser(
        description="Auto-generate unified & per-dataset split JSONs (CASIA-free by default)"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="/kaggle/input",
        help="Base directory where datasets are mounted",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
        help="Directory where output split JSONs and manifest will be saved",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=3,
        help="Minimum samples per finger to include in Recognition (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splits",
    )
    parser.add_argument(
        "--include-casia",
        action="store_true",
        help="Opt-in flag to include CASIA datasets (excluded by default for CASIA-free protocol)",
    )
    args = parser.parse_args()

    exclude_casia = not args.include_casia
    per_dataset_dir = os.path.join(args.output_dir, "per_dataset")
    os.makedirs(per_dataset_dir, exist_ok=True)

    recog_sources, livdet_sources, atvs_sources, excluded_casia = find_dataset_subdirs(
        args.input_dir, exclude_casia=exclude_casia
    )

    if excluded_casia:
        print(f"\n[CASIA Excluded] Skipped {len(excluded_casia)} CASIA path(s):")
        for p in excluded_casia:
            print(f"  - {p}")

    print(f"\nFound {len(recog_sources)} Recognition source(s): {[k for k, _ in recog_sources]}")
    print(f"Found {len(livdet_sources)} LivDet PAD source(s): {[k for k, _ in livdet_sources]}")
    print(f"Found {len(atvs_sources)} ATVS-FF PAD source(s): {[k for k, _ in atvs_sources]}")

    generated_recog_splits = []
    generated_pad_splits = []
    recog_manifest_entries = []
    pad_manifest_entries = []

    # 1. Process Recognition sources
    for ds_key, r_dir in recog_sources:
        out_split = os.path.join(per_dataset_dir, f"recog_{ds_key}.json")
        try:
            split_obj = create_recog_splits(
                data_root=r_dir,
                output_path=out_split,
                split_ratio=(0.6, 0.2, 0.2),
                min_samples=args.min_samples,
                seed=args.seed,
            )
            generated_recog_splits.append(out_split)
            recog_manifest_entries.append(
                {
                    "name": ds_key,
                    "data_root": r_dir,
                    "split_file": out_split,
                    "train_samples": split_obj["train_samples"],
                    "val_samples": split_obj["val_samples"],
                    "test_samples": split_obj["test_samples"],
                    "total_samples": split_obj["total_samples"],
                    "train_fingers": split_obj["train_fingers"],
                    "val_fingers": split_obj["val_fingers"],
                    "test_fingers": split_obj["test_fingers"],
                    "total_fingers": split_obj["total_fingers"],
                }
            )
        except Exception as e:
            print(f"[Warning] Could not process Recognition source {r_dir}: {e}")

    # 2. Process LivDet PAD sources
    for ds_key, l_dir in livdet_sources:
        out_pad = os.path.join(per_dataset_dir, f"pad_{ds_key}.json")
        out_recog_aux = os.path.join(per_dataset_dir, f"livdet_recog_aux_{ds_key}.json")
        try:
            _, pad_obj = create_LivDet_splits(
                data_root=l_dir,
                recog_output_path=out_recog_aux,
                pad_output_path=out_pad,
                val_ratio=0.3,
                min_samples=args.min_samples,
                seed=args.seed,
            )
            generated_pad_splits.append(out_pad)
            pad_manifest_entries.append(
                {
                    "name": ds_key,
                    "data_root": l_dir,
                    "split_file": out_pad,
                    "train_samples": pad_obj["train_samples"],
                    "val_samples": pad_obj["val_samples"],
                    "test_samples": pad_obj["test_samples"],
                    "total_samples": pad_obj["total_samples"],
                }
            )
        except Exception as e:
            print(f"[Warning] Could not process LivDet source {l_dir}: {e}")

    # 3. Process ATVS-FF PAD source (train-only per original DMV/data.py protocol)
    for ds_key, a_dir in atvs_sources:
        out_pad = os.path.join(per_dataset_dir, f"pad_{ds_key}.json")
        out_recog_aux = os.path.join(per_dataset_dir, f"atvs_recog_aux_{ds_key}.json")
        try:
            _, pad_obj = create_pad_splits(
                data_root=a_dir,
                recog_output_path=out_recog_aux,
                pad_output_path=out_pad,
                split_ratio=(1, 0, 0),
                min_samples=args.min_samples,
                seed=args.seed,
            )
            generated_pad_splits.append(out_pad)
            pad_manifest_entries.append(
                {
                    "name": ds_key,
                    "data_root": a_dir,
                    "split_file": out_pad,
                    "train_samples": pad_obj["train_samples"],
                    "val_samples": pad_obj["val_samples"],
                    "test_samples": pad_obj["test_samples"],
                    "total_samples": pad_obj["total_samples"],
                }
            )
        except Exception as e:
            print(f"[Warning] Could not process ATVS-FF source {a_dir}: {e}")

    # 4. Unify splits
    recog_filename = "recog_splits_nocasia.json" if exclude_casia else "recog_splits.json"
    final_recog_split = os.path.join(args.output_dir, recog_filename)
    final_pad_split = os.path.join(args.output_dir, "pad_splits.json")

    if generated_recog_splits:
        print("\n--- Unifying Recognition Splits ---")
        unify_recog_splits(generated_recog_splits, output_path=final_recog_split)
        print(f"Generated unified Recog split: {final_recog_split}")
        if exclude_casia:
            assert_no_casia_in_split(final_recog_split)
    else:
        print("[Note] No recognition splits generated.")

    if generated_pad_splits:
        print("\n--- Unifying PAD Splits ---")
        unify_pad_splits(pad_split_paths=generated_pad_splits, output_path=final_pad_split)
        print(f"Generated unified PAD split: {final_pad_split}")
    else:
        print("[Note] No PAD splits generated.")

    # 5. Compute percentages & save dataset_manifest.json
    total_recog = sum(e["total_samples"] for e in recog_manifest_entries)
    for e in recog_manifest_entries:
        e["pct_of_recog"] = round(100.0 * e["total_samples"] / total_recog, 2) if total_recog else 0.0

    total_pad = sum(e["total_samples"] for e in pad_manifest_entries)
    for e in pad_manifest_entries:
        e["pct_of_pad"] = round(100.0 * e["total_samples"] / total_pad, 2) if total_pad else 0.0

    manifest = {
        "protocol": "casia_free" if exclude_casia else "full",
        "exclude_casia": exclude_casia,
        "seed": args.seed,
        "min_samples": args.min_samples,
        "excluded_casia_dirs": excluded_casia,
        "unified_recog_split": final_recog_split if generated_recog_splits else None,
        "unified_pad_split": final_pad_split if generated_pad_splits else None,
        "per_dataset_dir": per_dataset_dir,
        "recognition_total_samples": total_recog,
        "recognition_sources": recog_manifest_entries,
        "pad_total_samples": total_pad,
        "pad_sources": pad_manifest_entries,
    }
    manifest_path = os.path.join(args.output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved dataset manifest: {manifest_path}")
    print("=" * 60)
    print(f"Protocol: {manifest['protocol']} | Recog: {total_recog:,} | PAD: {total_pad:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
