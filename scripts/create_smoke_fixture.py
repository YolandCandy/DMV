import json
import os
import sys
from PIL import Image
import numpy as np

# Ensure DMV parent directory is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data import create_recog_splits, create_LivDet_splits


def create_dummy_image(path: str, size: tuple = (224, 224)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Generate random grayscale pattern resembling a fingerprint patch
    arr = (np.random.rand(*size) * 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    img.save(path)


def main():
    fixture_dir = "data_smoke_fixture"
    print(f"Creating smoke test fixture in '{fixture_dir}'...")

    # 1. Create Recognition Fixture (FVC format)
    # FVC requires: data_smoke_fixture/FVC/FVC2000/Db1/<id>_<impression>.tif
    fvc_dir = os.path.join(fixture_dir, "FVC", "FVC2000", "Db1")
    # 10 subjects, each with 4 impressions to ensure multi-subject validation
    for subject_id in range(1, 11):
        for impression in range(1, 5):
            img_path = os.path.join(fvc_dir, f"{subject_id}_{impression}.tif")
            create_dummy_image(img_path)

    print("  [OK] Created FVC dummy recognition images (5 subjects x 4 impressions).")

    # 2. Create PAD Fixture (LivDet format)
    # LivDet requires: data_smoke_fixture/LivDet/LivDet2009/Biometrika/[Train|Test]/[Live|Spoof]/<id>_<impression>.png
    livdet_dir = os.path.join(fixture_dir, "LivDet", "LivDet2009", "Biometrika")
    for subj in range(1, 5):
        for impr in range(1, 5):
            # Train Live
            create_dummy_image(os.path.join(livdet_dir, "Train", "Live", f"{subj}_{impr}.png"))
            # Train Spoof
            create_dummy_image(os.path.join(livdet_dir, "Train", "Spoof", f"{subj}_{impr}.png"))

    for subj in range(5, 7):
        for impr in range(1, 3):
            # Test Live
            create_dummy_image(os.path.join(livdet_dir, "Test", "Live", f"{subj}_{impr}.png"))
            # Test Spoof
            create_dummy_image(os.path.join(livdet_dir, "Test", "Spoof", f"{subj}_{impr}.png"))

    print("  [OK] Created LivDet dummy PAD images (Train/Test Live & Spoof).")

    # 3. Create splits
    recog_split_path = os.path.join(fixture_dir, "recog_splits.json")
    create_recog_splits(
        data_root=fvc_dir,
        output_path=recog_split_path,
        split_ratio=(0.6, 0.2, 0.2),
        min_samples=3,
        seed=42,
    )

    pad_split_path = os.path.join(fixture_dir, "pad_splits.json")
    create_LivDet_splits(
        data_root=livdet_dir,
        recog_output_path=os.path.join(fixture_dir, "livdet_recog_splits.json"),
        pad_output_path=pad_split_path,
        val_ratio=0.3,
        min_samples=3,
        seed=42,
    )

    print("\n[SUCCESS] Generated smoke test split JSON files:")
    print(f"  - Recog Split: {recog_split_path}")
    print(f"  - PAD Split:   {pad_split_path}")


if __name__ == "__main__":
    main()

