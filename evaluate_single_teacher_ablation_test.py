"""Evaluate already-trained single-Teacher Q30 Adapted ViT checkpoints on the locked test split.

Run from original CEPT_ViT_DINOv2 project on the GPU PC:
    python evaluate_single_teacher_ablation_test.py --check-only
    python -u evaluate_single_teacher_ablation_test.py --workers 0

No training, HPO, model selection, or Teacher inference is performed.
Results are exploratory if the held-out test set was previously inspected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from cept_vit.seeds import selected_seeds, source_run

from cept_vit.engine import metrics, save_json
from cept_vit.runner import evaluate_or_reuse


def require(p: Path) -> Path:
    if not p.is_file():
        raise FileNotFoundError(f"Required input is missing: {p}")
    return p


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical",action="store_true")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--percent", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def validate_test(test: pd.DataFrame, training: pd.DataFrame, validation: pd.DataFrame, seed: int):
    required = {"sample_id", "parent_id", "source_group", "class_label", "split", "image_path"}
    for name, df in [("test", test), ("training", training), ("validation", validation)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Seed {seed}: {name} missing columns: {sorted(missing)}")
        if df.sample_id.duplicated().any():
            raise ValueError(f"Seed {seed}: duplicated sample IDs in {name}")
    if set(test.split) != {"test"}:
        raise ValueError(f"Seed {seed}: test.csv contains non-test samples")
    if set(test.sample_id) & (set(training.sample_id) | set(validation.sample_id)):
        raise ValueError(f"Seed {seed}: test image IDs overlap development images")
    if set(test.source_group) & (set(training.source_group) | set(validation.source_group)):
        raise ValueError(f"Seed {seed}: test source groups overlap development groups")


def main():
    args = parse_args()
    if args.historical and not args.check_only: raise RuntimeError("Historical evaluation is locked; use existing results")
    cfg_path = require(Path(args.config))
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["training"]["workers"] = args.workers  # inference-only override
    root = Path(cfg["paths"]["work_dir"])
    base = root / "results" / f"{cfg['data']['representation']}_dinov2_vitb14"
    ablation_base = root / "ablations" / "single_teacher_q30"
    if not args.historical: ablation_base=ablation_base/cfg["experiments"]["run_tag"]
    rows = []

    print("Original experimental work directory:", root)
    print("Ablation checkpoint directory:", ablation_base)
    print("Evaluation: TEST ONLY; no training will occur")
    args.seeds=selected_seeds(cfg,args.seeds,args.historical)
    for seed in args.seeds:
        original=source_run(cfg,args.percent,seed,args.historical)
        ablation = ablation_base / f"pct{args.percent:02d}_seed{seed}"
        checkpoint = require(ablation / "best.pt")
        require(ablation / "training_summary.json")
        require(ablation / "ablation_identity.json")
        hp = json.loads(require(original / "hpo" / "best_hp.json").read_text(encoding="utf-8"))
        test = pd.read_csv(require(original / "test.csv"))
        training = pd.read_csv(require(ablation / "training_manifest.csv"))
        validation = pd.read_csv(require(original / "validation.csv"))
        validate_test(test, training, validation, seed)
        if len(test) != 1040:
            raise ValueError(f"Seed {seed}: expected 1040 test photographs, found {len(test)}; investigate before evaluating")
        print(f"Seed {seed}: checkpoint OK; {len(test)} test photographs; development sets are disjoint")
        if args.check_only:
            continue

        # The same evaluated-once test partition and inference routine as the production runner.
        # evaluate_or_reuse caches predictions in this ablation's own test/ folder.
        predictions = evaluate_or_reuse(
            cfg, checkpoint, "adapted", hp, test, root, ablation / "test"
        )
        actual = metrics(predictions, "photo")
        save_json(actual, ablation / "results_test.json")
        row = {
            "percent": args.percent,
            "seed": seed,
            "n_test_photographs": int(actual["n"]),
            "single_teacher_test_accuracy_pct": 100 * actual["accuracy"],
            "single_teacher_test_macro_f1": actual["macro_f1"],
        }
        # Compare against the original, already-completed ensemble-Q30 test run.
        ensemble_test_json = original / "adapted_vit" / "q30" / "test" / "metrics.json"
        if ensemble_test_json.exists():
            ens = json.loads(ensemble_test_json.read_text(encoding="utf-8"))["photograph"]
            row.update({
                "ensemble_q30_test_accuracy_pct": 100 * ens["accuracy"],
                "ensemble_q30_test_macro_f1": ens["macro_f1"],
                "ensemble_minus_single_accuracy_pp": 100 * (ens["accuracy"] - actual["accuracy"]),
                "ensemble_minus_single_macro_f1": ens["macro_f1"] - actual["macro_f1"],
            })
        rows.append(row)
        print(f"  Single Teacher: {row['single_teacher_test_accuracy_pct']:.2f}% accuracy, macro-F1 {row['single_teacher_test_macro_f1']:.4f}")
        if "ensemble_minus_single_accuracy_pp" in row:
            print(f"  Ensemble - Single: {row['ensemble_minus_single_accuracy_pp']:+.2f} percentage points")
        else:
            print("  Ensemble-Q30 test metrics not found; only single-Teacher result saved")

    if args.check_only:
        print("All checks passed; no test inference performed.")
        return
    df = pd.DataFrame(rows)
    target = ablation_base / f"summary_pct{args.percent:02d}_test.csv"
    df.to_csv(target, index=False)
    print("\nSaved comparison:", target)
    if len(df) > 1:
        numeric = df.select_dtypes(include="number").drop(columns=["percent", "seed", "n_test_photographs"], errors="ignore")
        print("\nAcross-seed means:\n", numeric.mean().round(4).to_string())
    print("\nNOTE: New test comparisons are exploratory because CEPT-ViT test outcomes were already inspected.")


if __name__ == "__main__":
    main()
