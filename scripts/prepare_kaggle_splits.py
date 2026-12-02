import argparse
import json
import os
import re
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
    for _, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(f.lower().endswith(IMG_EXTS) for f in files):
            return True
    return False


def _resolve_polyu_root(polyu_dir: str) -> str:
    """
    yolandcandy/polyu-dataset contains both contact-based_fingerprints (X_Y.jpg)
    and contactless/split folders with incompatible or duplicate filenames.
    Prefer contact-based_fingerprints automatically when present.
    """
    contact_based = os.path.join(polyu_dir, "contact-based_fingerprints")
    if os.path.isdir(contact_based) and _has_images_recursive(contact_based):
        return contact_based
    return polyu_dir


def find_dataset_subdirs(
    base_dir: str,
    exclude_casia: bool = True,
    exclude_atvs: bool = True,
    exclude_neurotechnology: bool = True,
) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    dict[str, list[str]],
]:
    """
    Scans base_dir (e.g. /kaggle/input or local data dir) for Recognition and PAD datasets.

    Supported Kaggle dataset layouts:
      - yolandcandy/polyu-dataset  -> PolyU/contact-based_fingerprints/{first_session,second_session}
      - yolandcandy/fvc-dmv        -> FVC/{FVC2000,FVC2002,FVC2004}/Db1..Db4
      - yolandcandy/sd301a-dmv     -> SD301a/...
      - yolandcandy/sd302-dmv      -> SD302/...
      - yolandcandy/livdet-dmv-clean -> LivDet/<Year>/<Sensor>/{Train,Test}/{Live,Spoof}

    Returns:
        recog_sources: list of (dataset_key, dir_path)
        livdet_sources: list of (dataset_key, dir_path)
        atvs_sources: list of (dataset_key, dir_path)
        excluded_dirs: dict with keys 'casia', 'atvs', 'neurotechnology'
    """
    recog_sources: dict[str, str] = {}
    livdet_sources: dict[str, str] = {}
    atvs_sources: dict[str, str] = {}
    excluded_dirs: dict[str, list[str]] = {
        "casia": [],
        "atvs": [],
        "neurotechnology": [],
    }

    print(
        f"Scanning '{base_dir}' for fingerprint datasets "
        f"(exclude_casia={exclude_casia}, exclude_atvs={exclude_atvs}, "
        f"exclude_neurotechnology={exclude_neurotechnology})..."
    )

    for root, dirs, files in os.walk(base_dir):
        # Skip hidden directories such as .cache / .git
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))

        norm = root.replace("\\", "/")
        norm_lower = norm.lower()
        base_name = os.path.basename(norm)
        base_lower = base_name.lower()

        # 1. CASIA Guard
        if "casia" in base_lower or "casia" in norm_lower:
            if exclude_casia:
                if root not in excluded_dirs["casia"]:
                    excluded_dirs["casia"].append(root)
                dirs[:] = []
                continue
            elif any(f.lower().endswith(IMG_EXTS) for f in files):
                recog_sources.setdefault(base_name, root)
                continue

        # 2. Neurotechnology Guard
        if "neurotechnology" in base_lower or "neurotechnology" in norm_lower:
            if exclude_neurotechnology:
                if root not in excluded_dirs["neurotechnology"]:
                    excluded_dirs["neurotechnology"].append(root)
                dirs[:] = []
                continue

        # 3. ATVS-FF Guard (PAD dataset)
        if base_name == "ATVS-FF" or "atvs" in base_lower:
            if exclude_atvs:
                if root not in excluded_dirs["atvs"]:
                    excluded_dirs["atvs"].append(root)
                dirs[:] = []
                continue
            if _has_images_recursive(root):
                atvs_sources.setdefault("ATVS-FF", root)
            dirs[:] = []
            continue

        # 4. PolyU Recognition dataset (smartly resolves contact-based_fingerprints)
        if base_lower == "polyu":
            polyu_root = _resolve_polyu_root(root)
            if _has_images_recursive(polyu_root):
                recog_sources.setdefault("PolyU", polyu_root)
            dirs[:] = []
            continue

        # 5. SD301a Recognition dataset
        if base_lower in {"sd301a", "nist_sd301a"}:
            if _has_images_recursive(root):
                recog_sources.setdefault("SD301a", root)
            dirs[:] = []
            continue

        # 6. SD302 Recognition dataset (unified SD302/ or split nist_sd302a/b/d)
        if base_lower == "sd302" or re.fullmatch(r"(?:nist_)?sd302[a-z]?", base_lower):
            if _has_images_recursive(root):
                key = "SD302" if base_lower == "sd302" else base_name
                recog_sources.setdefault(key, root)
            dirs[:] = []
            continue

        # 7. Neurotechnology Recognition datasets (only reached if exclude_neurotechnology=False)
        if base_name in ("Neurotechnology-CrossMatch", "Neurotechnology-UareU"):
            if _has_images_recursive(root):
                recog_sources.setdefault(base_name, root)
            dirs[:] = []
            continue

        # 8. FVC subdirectories:
        #    Standard: FVC/FVC2000/Db1..Db4
        #    Raw zip:  FVC2000/Dbs/Db1_a..Db4_b or FVC2004/Dbs/DB1_A..DB4_B
        fvc_db_match = re.fullmatch(r"db([1-4])(?:_([ab]))?", base_lower)
        if fvc_db_match and "fvc" in norm_lower:
            if any(f.lower().endswith(IMG_EXTS) for f in files):
                path_parts = norm.split("/")
                year_part = next(
                    (
                        p.upper()
                        for p in reversed(path_parts[:-1])
                        if re.fullmatch(r"fvc\d{4}", p, re.IGNORECASE)
                    ),
                    os.path.basename(os.path.dirname(norm)),
                )
                db_num = fvc_db_match.group(1)
                suffix = f"_{fvc_db_match.group(2)}" if fvc_db_match.group(2) else ""
                key = f"{year_part}_Db{db_num}{suffix}"
                recog_sources.setdefault(key, root)
            continue

        # 9. LivDet sensor directories (contain Train and/or Test under LivDet/<year>/<sensor>)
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
        {k: sorted(set(v)) for k, v in excluded_dirs.items()},
    )


def assert_excluded_absent(split_path: str, forbidden_keywords: list[str]) -> None:
    """Strictly verifies that zero excluded dataset paths or finger IDs exist in a split JSON."""
    if not forbidden_keywords:
        return
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    leaked = []
    for split_name in ("train", "val", "test"):
        entries = data.get(split_name, {})
        if isinstance(entries, dict):
            for finger_id, paths in entries.items():
                fid_l = str(finger_id).lower()
                for kw in forbidden_keywords:
                    if kw in fid_l:
                        leaked.append(f"{split_name}:{finger_id} (matched '{kw}')")
                for item in paths:
                    p = item[0] if isinstance(item, list) else item
                    p_l = str(p).lower()
                    for kw in forbidden_keywords:
                        if kw in p_l:
                            leaked.append(f"{p} (matched '{kw}')")

    if leaked:
        raise AssertionError(
            f"[EXCLUSION GUARD FAILED] Found {len(leaked)} forbidden entries in {split_path}! "
            f"Examples: {leaked[:5]}"
        )
    print(
        f"[EXCLUSION GUARD PASSED] Verified 0 entries matching {forbidden_keywords} in {split_path}."
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Auto-generate unified & per-dataset split JSONs "
            "(excludes CASIA, ATVS-FF, and Neurotechnology by default)"
        )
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
        help="Opt-in flag to include CASIA datasets (excluded by default)",
    )
    parser.add_argument(
        "--include-atvs",
        action="store_true",
        help="Opt-in flag to include ATVS-FF PAD dataset (excluded by default)",
    )
    parser.add_argument(
        "--include-neurotechnology",
        action="store_true",
        help="Opt-in flag to include Neurotechnology datasets (excluded by default)",
    )
    args = parser.parse_args()

    exclude_casia = not args.include_casia
    exclude_atvs = not args.include_atvs
    exclude_neuro = not args.include_neurotechnology
    per_dataset_dir = os.path.join(args.output_dir, "per_dataset")
    os.makedirs(per_dataset_dir, exist_ok=True)

    recog_sources, livdet_sources, atvs_sources, excluded_dirs = find_dataset_subdirs(
        args.input_dir,
        exclude_casia=exclude_casia,
        exclude_atvs=exclude_atvs,
        exclude_neurotechnology=exclude_neuro,
    )

    for label, paths in excluded_dirs.items():
        if paths:
            print(f"\n[{label.upper()} Excluded] Skipped {len(paths)} path(s):")
            for p in paths:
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

    # 3. Process ATVS-FF PAD source (only if --include-atvs is specified)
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

    recog_forbidden = []
    if exclude_casia:
        recog_forbidden.append("casia")
    if exclude_neuro:
        recog_forbidden.extend(["neurotechnology", "neurocm", "neurouau"])

    pad_forbidden = []
    if exclude_atvs:
        pad_forbidden.extend(["atvs-ff", "atvsff"])

    if generated_recog_splits:
        print("\n--- Unifying Recognition Splits ---")
        unify_recog_splits(generated_recog_splits, output_path=final_recog_split)
        print(f"Generated unified Recog split: {final_recog_split}")
        assert_excluded_absent(final_recog_split, recog_forbidden)
    else:
        print("[Note] No recognition splits generated.")

    if generated_pad_splits:
        print("\n--- Unifying PAD Splits ---")
        unify_pad_splits(pad_split_paths=generated_pad_splits, output_path=final_pad_split)
        print(f"Generated unified PAD split: {final_pad_split}")
        assert_excluded_absent(final_pad_split, pad_forbidden)
    else:
        print("[Note] No PAD splits generated.")

    # 5. Compute percentages & save dataset_manifest.json
    total_recog = sum(e["total_samples"] for e in recog_manifest_entries)
    for e in recog_manifest_entries:
        e["pct_of_recog"] = round(100.0 * e["total_samples"] / total_recog, 2) if total_recog else 0.0

    total_pad = sum(e["total_samples"] for e in pad_manifest_entries)
    for e in pad_manifest_entries:
        e["pct_of_pad"] = round(100.0 * e["total_samples"] / total_pad, 2) if total_pad else 0.0

    protocol_tags = []
    if exclude_casia:
        protocol_tags.append("no_casia")
    if exclude_atvs:
        protocol_tags.append("no_atvs")
    if exclude_neuro:
        protocol_tags.append("no_neuro")
    protocol_name = "_".join(protocol_tags) if protocol_tags else "full"

    manifest = {
        "protocol": protocol_name,
        "exclude_casia": exclude_casia,
        "exclude_atvs": exclude_atvs,
        "exclude_neurotechnology": exclude_neuro,
        "seed": args.seed,
        "min_samples": args.min_samples,
        "excluded_casia_dirs": excluded_dirs["casia"],
        "excluded_atvs_dirs": excluded_dirs["atvs"],
        "excluded_neurotechnology_dirs": excluded_dirs["neurotechnology"],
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
