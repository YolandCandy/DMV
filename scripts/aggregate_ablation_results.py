import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_jsonl(log_path: str) -> list[dict]:
    records = []
    if not os.path.exists(log_path):
        return records
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def find_best_record(records: list[dict]) -> dict:
    valid = [
        r for r in records
        if r.get("val/avg_ace_eer") is not None and r.get("val/avg_ace_eer") == r.get("val/avg_ace_eer")
    ]
    if not valid:
        return {}
    return min(valid, key=lambda r: r["val/avg_ace_eer"])


def fmt_pct(val: float) -> str:
    if val is None or val != val:
        return "TBD"
    return f"{val:.2%}"


def fmt_delta(val: float, ref: float, is_ref: bool = False) -> str:
    if is_ref:
        return "0.00% (Ref)" if (val is not None and val == val) else "Ref"
    if val is None or ref is None or val != val or ref != ref:
        return "-"
    diff = (val - ref) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.2f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate and compare DualMobileViT CASIA-Free Ablation Results"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/ablations",
        help="Directory to save summary report, LaTeX tables, and plots",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate comparison plots of learning curves",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use smoke test logs and smoke evaluation JSON for verification",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    suite_json_path = os.path.join(
        args.output_dir,
        "smoke_evaluation_suite.json" if args.smoke else "test_evaluation_suite.json",
    )
    suite_map = {}
    suite_split = "val"
    if os.path.exists(suite_json_path):
        with open(suite_json_path, "r", encoding="utf-8") as f:
            suite_obj = json.load(f)
        suite_split = suite_obj.get("split", "test")
        for item in suite_obj.get("experiments", []):
            suite_map[item["id"]] = item

    if args.smoke:
        experiments = [
            {
                "id": "Exp 1",
                "name": "DualMobileViT (Proposed, w=1.0/1.0)",
                "log": "ckpts/smoke_test/exp1_baseline/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 2",
                "name": "Two Independent MobileViTv2",
                "summary_json": os.path.join(
                    args.output_dir, "exp2_independent", "independent_evaluation_summary.json"
                ),
                "default_params": "9.04M",
            },
            {
                "id": "Exp 3",
                "name": "DualMobileViT + Alternate Batches",
                "log": "ckpts/smoke_test/exp3_alternate/training_log.jsonl",
                "default_params": "8.94M",
            },
        ]
    else:
        experiments = [
            {
                "id": "Exp 1",
                "name": "DualMobileViT (Proposed, w=1.0/1.0)",
                "log": "ckpts/ablations/exp1_baseline/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 2",
                "name": "Two Independent MobileViTv2",
                "summary_json": os.path.join(
                    args.output_dir, "exp2_independent", "independent_evaluation_summary.json"
                ),
                "default_params": "9.04M",
            },
            {
                "id": "Exp 3",
                "name": "DualMobileViT + Alternate Batches",
                "log": "ckpts/ablations/exp3_alternate/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 4a",
                "name": "DualMobileViT (w_r=1.0, w_p=0.5)",
                "log": "ckpts/ablations/exp4_weights/w_10_05/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 4b",
                "name": "DualMobileViT (w_r=1.0, w_p=0.2)",
                "log": "ckpts/ablations/exp4_weights/w_10_02/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 4c",
                "name": "DualMobileViT (w_r=0.5, w_p=1.0)",
                "log": "ckpts/ablations/exp4_weights/w_05_10/training_log.jsonl",
                "default_params": "8.94M",
            },
            {
                "id": "Exp 4d",
                "name": "DualMobileViT (w_r=0.2, w_p=1.0)",
                "log": "ckpts/ablations/exp4_weights/w_02_10/training_log.jsonl",
                "default_params": "8.94M",
            },
        ]

    raw_rows = []
    plot_data = {}

    for exp in experiments:
        exp_id = exp["id"]
        exp_name = exp["name"]
        params_str = exp["default_params"]
        epoch_str = "TBD"
        eer = float("nan")
        ace = float("nan")
        avg_ace_eer = float("nan")

        # Load training curves if log exists
        if "log" in exp and os.path.exists(exp["log"]):
            records = parse_jsonl(exp["log"])
            if records:
                plot_data[f"{exp_id}: {exp_name}"] = records
                best = find_best_record(records)
                epoch_str = str(best.get("epoch", "-"))
                eer = best.get("val/eer", float("nan"))
                ace = best.get("val/ace", float("nan"))
                avg_ace_eer = best.get("val/avg_ace_eer", float("nan"))

        # Prefer unified evaluation suite JSON (e.g., held-out test set) if present
        if exp_id in suite_map:
            s = suite_map[exp_id]
            eer = s.get("eer", eer)
            ace = s.get("ace", ace)
            avg_ace_eer = s.get("avg_ace_eer", avg_ace_eer)
            if "active_params_M" in s:
                params_str = f"{s['active_params_M']:.2f}M"
            if epoch_str == "TBD":
                epoch_str = suite_split.capitalize()
        elif "summary_json" in exp and os.path.exists(exp["summary_json"]):
            with open(exp["summary_json"], "r", encoding="utf-8") as f:
                data = json.load(f)
            eer = data.get("eer", data.get("val_eer", float("nan")))
            ace = data.get("ace", data.get("val_ace", float("nan")))
            avg_ace_eer = data.get("avg_ace_eer", data.get("val_avg_ace_eer", float("nan")))
            if "total_params_M" in data:
                params_str = f"{data['total_params_M']:.2f}M"
            epoch_str = data.get("split", "Final").capitalize()

        raw_rows.append(
            {
                "id": exp_id,
                "name": exp_name,
                "params": params_str,
                "epoch": epoch_str,
                "eer_val": eer,
                "ace_val": ace,
                "avg_val": avg_ace_eer,
            }
        )

    # Reference avg(ACE, EER) from Exp 1
    ref_avg = next((r["avg_val"] for r in raw_rows if r["id"] == "Exp 1"), float("nan"))

    table_rows = []
    for r in raw_rows:
        table_rows.append(
            {
                "id": r["id"],
                "name": r["name"],
                "params": r["params"],
                "epoch": r["epoch"],
                "eer": fmt_pct(r["eer_val"]),
                "ace": fmt_pct(r["ace_val"]),
                "avg": fmt_pct(r["avg_val"]),
                "delta": fmt_delta(r["avg_val"], ref_avg, is_ref=(r["id"] == "Exp 1")),
            }
        )

    # 1. Print Console Markdown Table
    print("\n" + "=" * 96)
    print("        DUALMOBILEVIT ABLATION SUMMARY (CASIA-FREE PROTOCOL, NO TEACHER)        ")
    print("=" * 96)
    print(
        f"| {'ID':<6} | {'Experiment Name':<36} | {'Params':<7} | {'Ref':<6} "
        f"| {'EER':<7} | {'ACE':<7} | {'avg(A,E)':<8} | {'Delta':<11} |"
    )
    print(
        f"|{'-'*8}|{'-'*38}|{'-'*9}|{'-'*8}|{'-'*9}|{'-'*9}|{'-'*10}|{'-'*13}|"
    )
    for r in table_rows:
        print(
            f"| {r['id']:<6} | {r['name']:<36} | {r['params']:<7} | {r['epoch']:<6} "
            f"| {r['eer']:<7} | {r['ace']:<7} | {r['avg']:<8} | {r['delta']:<11} |"
        )
    print("=" * 96 + "\n")

    # 2. Save Markdown Summary
    md_path = os.path.join(args.output_dir, "ablation_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# DualMobileViT Ablation Study Results (CASIA-Free Protocol)\n\n")
        f.write(
            "> Evaluated under the unified **CASIA-free protocol** (excluding CASIA-FV5 and "
            "CASIA-FSA across all configurations, including Exp 1 Proposed Baseline) without "
            "teacher supervision.\n\n"
        )
        f.write(
            "| ID | Experiment Name | Active Params | Best Epoch / Split | "
            "EER (%) ↓ | ACE (%) ↓ | avg(ACE,EER) (%) ↓ | Δ vs. Exp 1 |\n"
        )
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in table_rows:
            f.write(
                f"| {r['id']} | {r['name']} | {r['params']} | {r['epoch']} | "
                f"{r['eer']} | {r['ace']} | {r['avg']} | {r['delta']} |\n"
            )
    print(f"[Saved] Markdown summary: {md_path}")

    # 3. Save LaTeX Table
    tex_path = os.path.join(args.output_dir, "ablation_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% LaTeX Table for DualMobileViT Ablation Study (CASIA-Free Protocol)\n")
        f.write("\\begin{table}[htbp]\n\\centering\n\\small\n")
        f.write(
            "\\caption{Ablation study of DualMobileViT under the unified CASIA-free "
            "protocol without teacher supervision.}\n"
        )
        f.write("\\label{tab:ablation_results_nocasia}\n")
        f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
        f.write(
            "\\textbf{ID} & \\textbf{Configuration} & \\textbf{Params} & "
            "\\textbf{EER (\\%) $\\downarrow$} & \\textbf{ACE (\\%) $\\downarrow$} & "
            "\\textbf{avg(ACE,EER) (\\%) $\\downarrow$} & \\textbf{$\\Delta$} \\\\\n\\midrule\n"
        )
        for r in table_rows:
            safe_name = r["name"].replace("_", "\\_")
            safe_eer = r["eer"].replace("%", "\\%")
            safe_ace = r["ace"].replace("%", "\\%")
            safe_avg = r["avg"].replace("%", "\\%")
            safe_delta = r["delta"].replace("%", "\\%")
            f.write(
                f"{r['id']} & {safe_name} & {r['params']} & {safe_eer} & "
                f"{safe_ace} & {safe_avg} & {safe_delta} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"[Saved] LaTeX table: {tex_path}")

    # 4. Save Per-Dataset Breakdown Tables if available
    if suite_map:
        all_recog_ds = sorted(
            {
                ds
                for item in suite_map.values()
                for ds in item.get("per_dataset_recog", {}).keys()
            }
        )
        all_pad_ds = sorted(
            {
                ds
                for item in suite_map.values()
                for ds in item.get("per_dataset_pad", {}).keys()
            }
        )
        if all_recog_ds or all_pad_ds:
            bd_md = os.path.join(args.output_dir, "per_dataset_breakdown.md")
            with open(bd_md, "w", encoding="utf-8") as f:
                f.write("# Per-Dataset Evaluation Breakdown (CASIA-Free Protocol)\n\n")
                if all_recog_ds:
                    f.write("## Recognition EER (%) ↓ by Dataset\n\n")
                    f.write("| ID | Configuration | " + " | ".join(all_recog_ds) + " |\n")
                    f.write("| :--- | :--- | " + " | ".join([":---:"] * len(all_recog_ds)) + " |\n")
                    for exp in experiments:
                        eid = exp["id"]
                        if eid in suite_map:
                            pr = suite_map[eid].get("per_dataset_recog", {})
                            vals = [fmt_pct(pr.get(ds, {}).get("eer", float("nan"))) for ds in all_recog_ds]
                            f.write(f"| {eid} | {exp['name']} | " + " | ".join(vals) + " |\n")
                    f.write("\n")
                if all_pad_ds:
                    f.write("## PAD ACE (%) ↓ by Dataset\n\n")
                    f.write("| ID | Configuration | " + " | ".join(all_pad_ds) + " |\n")
                    f.write("| :--- | :--- | " + " | ".join([":---:"] * len(all_pad_ds)) + " |\n")
                    for exp in experiments:
                        eid = exp["id"]
                        if eid in suite_map:
                            pp = suite_map[eid].get("per_dataset_pad", {})
                            vals = [fmt_pct(pp.get(ds, {}).get("ace", float("nan"))) for ds in all_pad_ds]
                            f.write(f"| {eid} | {exp['name']} | " + " | ".join(vals) + " |\n")
            print(f"[Saved] Per-dataset breakdown: {bd_md}")

    # 5. Optional Plots
    if args.plot and plot_data:
        try:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            for name, records in plot_data.items():
                loss_pts = [
                    (r["epoch"], r["train/loss"])
                    for r in records
                    if "epoch" in r and r.get("train/loss") is not None
                ]
                eer_pts = [
                    (r["epoch"], r["val/eer"] * 100)
                    for r in records
                    if "epoch" in r and r.get("val/eer") is not None
                ]
                ace_pts = [
                    (r["epoch"], r["val/ace"] * 100)
                    for r in records
                    if "epoch" in r and r.get("val/ace") is not None
                ]

                if loss_pts:
                    axes[0].plot([p[0] for p in loss_pts], [p[1] for p in loss_pts], label=name)
                if eer_pts:
                    axes[1].plot([p[0] for p in eer_pts], [p[1] for p in eer_pts], label=name)
                if ace_pts:
                    axes[2].plot([p[0] for p in ace_pts], [p[1] for p in ace_pts], label=name)

            axes[0].set_title("Training Loss (CASIA-Free)")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].grid(True)
            axes[0].legend(fontsize=8)

            axes[1].set_title("Validation EER (%)")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("EER (%)")
            axes[1].grid(True)
            axes[1].legend(fontsize=8)

            axes[2].set_title("Validation ACE (%)")
            axes[2].set_xlabel("Epoch")
            axes[2].set_ylabel("ACE (%)")
            axes[2].grid(True)
            axes[2].legend(fontsize=8)

            plt.tight_layout()
            plot_path = os.path.join(args.output_dir, "ablation_comparison_curves.png")
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"[Saved] Comparison plot: {plot_path}")
        except Exception as e:
            print(f"[Warning] Could not generate plots: {e}")


if __name__ == "__main__":
    main()
