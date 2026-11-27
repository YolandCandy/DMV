import argparse
import os
import subprocess
import sys

# Note: (w_recog=1.0, w_pad=1.0) is identical to Exp 1 (Proposed Baseline) and is reused directly
# to avoid redundant 200-epoch training runs on Kaggle GPU.
WEIGHT_CONFIGS = [
    {"id": "Exp 4a", "w_recog": 1.0, "w_pad": 0.5, "name": "w_recog_10_pad_05"},
    {"id": "Exp 4b", "w_recog": 1.0, "w_pad": 0.2, "name": "w_recog_10_pad_02"},
    {"id": "Exp 4c", "w_recog": 0.5, "w_pad": 1.0, "name": "w_recog_05_pad_10"},
    {"id": "Exp 4d", "w_recog": 0.2, "w_pad": 1.0, "name": "w_recog_02_pad_10"},
]


def main():
    parser = argparse.ArgumentParser(
        description="Exp 4: Objective Loss Weights Sensitivity Runner (CASIA-Free Protocol)"
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="configs/ablations/exp4_weights",
        help="Directory containing YAML configs for weight sweep",
    )
    parser.add_argument(
        "--gpu-count",
        type=int,
        default=2,
        help="Number of GPUs to use with torchrun (set 0 for single-process python)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Exp 4: Loss Weight Sensitivity Sweep (CASIA-Free Protocol)")
    print("Note: (w_recog=1.0, w_pad=1.0) reuses Exp 1 (Proposed Baseline) checkpoint.")
    print(f"GPUs: {args.gpu_count} | Config Dir: {args.config_dir}")
    print("=" * 70)

    for item in WEIGHT_CONFIGS:
        cfg_name = f"{item['name']}.yaml"
        cfg_path = os.path.join(args.config_dir, cfg_name)

        if not os.path.exists(cfg_path):
            print(f"[Warning] Config not found: {cfg_path}, skipping.")
            continue

        if args.gpu_count > 0:
            cmd = [
                "torchrun",
                f"--nproc_per_node={args.gpu_count}",
                "joint_train.py",
                "--config",
                cfg_path,
            ]
        else:
            cmd = [sys.executable, "joint_train.py", "--config", cfg_path]

        print(
            f"\n>>> [{item['id']}] w_recog={item['w_recog']}, w_pad={item['w_pad']}"
        )
        print(f"Command: {' '.join(cmd)}")

        if args.dry_run:
            print("[DRY-RUN] Command skipped.")
            continue

        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            print(f"[ERROR] Run failed for {cfg_name} with return code {ret.returncode}")
        else:
            print(f"[DONE] Completed {cfg_name}")

    print("\n" + "=" * 70)
    print("Exp 4 Sweep Execution Completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
