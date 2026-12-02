"""
Pre-resize & SquarePad all images referenced in split JSONs to a fast local
SSD cache (e.g., /kaggle/tmp/dmv_cache_224) as lossless 224x224 grayscale PNGs.

Original /kaggle/input/... paths in data/*.json remain untouched so multi-session
resume stays 100% portable. Set DMV_IMAGE_CACHE_DIR=<cache_dir> in the environment
and data.py will transparently read from the cached 224x224 PNGs.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data import get_cached_image_path
from transforms import SquarePad


def collect_unique_paths(split_files: list[str], splits: tuple[str, ...]) -> list[str]:
    unique_paths: set[str] = set()
    for sf in split_files:
        if not os.path.exists(sf):
            print(f"[Cache] Warning: split file not found, skipping: {sf}")
            continue
        with open(sf, "r", encoding="utf-8") as f:
            obj = json.load(f)
        for sp in splits:
            split_dict = obj.get(sp, {})
            if not isinstance(split_dict, dict):
                continue
            for items in split_dict.values():
                for item in items:
                    p = item[0] if isinstance(item, (list, tuple)) else item
                    if isinstance(p, str):
                        unique_paths.add(p)
    return sorted(unique_paths)


def main():
    parser = argparse.ArgumentParser(
        description="Cache SquarePad + Resize(224,224) fingerprint images to local SSD."
    )
    parser.add_argument(
        "--split-files",
        nargs="+",
        default=["data/recog_splits_nocasia.json", "data/pad_splits.json"],
        help="Split JSON files to scan for image paths",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Which split keys to cache (default: train val test)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="/kaggle/tmp/dmv_cache_224",
        help="Local fast-disk destination directory",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Target square image resolution (default: 224)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, (os.cpu_count() or 4) * 2),
        help="Number of I/O threads (default: min(8, 2 * cpu_count))",
    )
    args = parser.parse_args()

    t0 = time.time()
    all_paths = collect_unique_paths(args.split_files, tuple(args.splits))
    if not all_paths:
        print("[Cache] No image paths found to cache.")
        return

    os.makedirs(args.cache_dir, exist_ok=True)
    for i in range(256):
        os.makedirs(os.path.join(args.cache_dir, f"{i:02x}"), exist_ok=True)

    todo = []
    already = 0
    for src in all_paths:
        dst = get_cached_image_path(src, args.cache_dir)
        if os.path.exists(dst):
            already += 1
        else:
            todo.append((src, dst))

    print(
        f"[Cache] Total unique images: {len(all_paths):,} | "
        f"Already cached: {already:,} | To process: {len(todo):,} | "
        f"Workers: {args.workers} -> {args.cache_dir}"
    )

    if not todo:
        print("[Cache] Everything already cached.")
        return

    square_pad = SquarePad()
    target_size = (args.size, args.size)

    def _cache_one(pair: tuple[str, str]) -> tuple[bool, str]:
        src, dst = pair
        try:
            with Image.open(src) as img:
                gray = img.convert("L")
                padded = square_pad(gray)
                if padded.size != (target_size[1], target_size[0]):
                    resized = TF.resize(padded, target_size)
                else:
                    resized = padded
                tmp_dst = dst + ".tmp"
                resized.save(tmp_dst, format="PNG", compress_level=1)
                os.replace(tmp_dst, dst)
            return True, ""
        except Exception as e:
            return False, f"{src}: {e}"

    ok = 0
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_cache_one, item) for item in todo]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="[Cache 224x224]",
            mininterval=5.0,
        ):
            success, err = fut.result()
            if success:
                ok += 1
            else:
                failed.append(err)

    total_bytes = 0
    for root, _, files in os.walk(args.cache_dir):
        for fn in files:
            if fn.endswith(".png"):
                total_bytes += os.path.getsize(os.path.join(root, fn))

    elapsed = time.time() - t0
    print(
        f"[Cache] Done in {elapsed:.1f}s | Cached: {ok:,} | Failed: {len(failed):,} | "
        f"Cache size: {total_bytes / (1024**3):.2f} GB"
    )
    if failed:
        print("[Cache] First 5 failures (will fall back to original paths):")
        for msg in failed[:5]:
            print("  -", msg)


if __name__ == "__main__":
    main()
