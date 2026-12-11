"""Controlled experimental suite for Task 19 (Experiments 19A, 19B, 19C, 19D).

Strictly sealed from the Tier 1 test partition via SealedTestBundleProxy.
Evaluates all candidates strictly on the full isolated Tier 1 validation partition (39,290 cells).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.baseline_pipeline import build_baseline_pipeline
from src.data.split_metadata import compute_file_sha256
from src.evaluation.pilot_validation import load_frozen_pilot_checkpoint
from src.training.task19_experiments import (
    TASK19_ROOT,
    SealedTestBundleProxy,
    Task19ExperimentConfig,
    evaluate_full_validation_partition,
    generate_task19_validation_plots,
    run_task19_experiment,
)


def _aero_selection_score(val_metrics: Dict[str, Any]) -> float:
    """Normalized physical validation score combining velocity, Cp, and wake accuracy (lower is better)."""
    u_rel = float(val_metrics["x_velocity_ms"]["relative_l2_error"])
    v_rel = float(val_metrics["y_velocity_ms"]["relative_l2_error"])
    cp_rmse = float(val_metrics["pressure_coefficient_cp"]["rmse"])
    return u_rel + 0.5 * v_rel + cp_rmse


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("diagnostics", "experiments", "checkpoints", "metrics", "figures", "reports"):
        (TASK19_ROOT / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify pre-existing Task 17 checkpoints & Task 18 files remain untouched
    t17_dir = Path("results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5")
    preserved_hashes_before = {
        "task17_initial_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "initial_model.pt"),
        "task17_best_val_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "best_val_model.pt"),
        "task17_final_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "final_pilot_model.pt"),
        "task18_metadata": compute_file_sha256(Path("results/experiments/task18_evaluation/evaluation_metadata.json")),
        "task18_report": compute_file_sha256(Path("reports/task18_pilot_evaluation_report.md")),
        "csv": compute_file_sha256(Path("datasets/processed/naca0012_cell_data.csv")),
    }

    raw_bundle = build_baseline_pipeline()
    sealed = SealedTestBundleProxy(raw_bundle)

    # 2. Evaluate Task 17 best_val checkpoint on the full VALIDATION partition (39,290 cells) as baseline reference
    t17_loaded = load_frozen_pilot_checkpoint(
        t17_dir / "checkpoints" / "best_val_model.pt",
        t17_dir / "experiment_manifest.json",
        ref=sealed.ref,
    )
    t17_val_metrics = evaluate_full_validation_partition(t17_loaded["model"], sealed, eval_residuals=True)
    t17_ref_entry = {
        "experiment_id": "task17_pilot_ref",
        "stage_label": "Task17 Pilot (5ep)",
        "description": "Task 17 5-epoch pilot best_val_model evaluated on full val partition (baseline ref)",
        "runtime_s": 0.0,
        "epochs_completed": 5,
        "planned_epochs": 5,
        "steps_per_epoch": 20,
        "total_optimizer_steps": 100,
        "stopped_early": False,
        "stop_reason": None,
        "best_val_epoch": 5,
        "checkpoints": {
            "best_val_path": str(t17_dir / "checkpoints" / "best_val_model.pt"),
            "best_val_sha256": preserved_hashes_before["task17_best_val_ckpt"],
        },
        "validation_metrics": t17_val_metrics,
        "epoch_history": [],
        "test_partition_accessed": False,
    }

    completed: List[Dict[str, Any]] = [t17_ref_entry]

    # Experiment 19A: Baseline reproduction (20 epochs, data_weight=0.1, baseline sampling)
    cfg_19a = Task19ExperimentConfig(
        experiment_id="exp_19A_baseline_repro",
        stage_label="19A (w=0.1, base)",
        description="Baseline reproduction at 20 epochs (data_weight=0.1, baseline sampling, unscaled)",
        data_weight=0.1,
        sampling_strategy="baseline",
        use_train_field_scaling=False,
        epochs=20,
        steps_per_epoch=15,
        collocation_batch_size=256,
        train_data_batch_size=1024,
    )
    res_19a = run_task19_experiment(sealed, cfg_19a)
    completed.append(res_19a)

    # Experiment 19B: Data-loss weight sweep (0.5, 1.0, 2.0) keeping all else fixed
    candidates_19b = []
    for w, label_tag in [(0.5, "w05"), (1.0, "w10"), (2.0, "w20")]:
        cfg_b = Task19ExperimentConfig(
            experiment_id=f"exp_19B_data_weight_{label_tag}",
            stage_label=f"19B (w={w}, base)",
            description=f"Controlled data_weight={w} screening with baseline sampling and unscaled fields",
            data_weight=w,
            sampling_strategy="baseline",
            use_train_field_scaling=False,
            epochs=20,
            steps_per_epoch=15,
            collocation_batch_size=256,
            train_data_batch_size=1024,
        )
        res_b = run_task19_experiment(sealed, cfg_b)
        completed.append(res_b)
        candidates_19b.append(res_b)

    # Select best weight among 19A (0.1) and 19B candidates strictly on val aerodynamic score
    best_19b = min([res_19a] + candidates_19b, key=lambda r: _aero_selection_score(r["validation_metrics"]))
    best_w_19b = float(best_19b["config"]["data_weight"])

    # Experiment 19C: 5-region stratified sampling with winning 19B data_weight
    cfg_19c = Task19ExperimentConfig(
        experiment_id="exp_19C_multi_region_sampling",
        stage_label=f"19C (w={best_w_19b}, 5reg)",
        description=f"5-region stratified collocation & train data sampling with best 19B data_weight={best_w_19b}",
        data_weight=best_w_19b,
        sampling_strategy="multi_region",
        use_train_field_scaling=False,
        epochs=20,
        steps_per_epoch=15,
        collocation_batch_size=256,
        train_data_batch_size=1024,
    )
    res_19c = run_task19_experiment(sealed, cfg_19c)
    completed.append(res_19c)

    # Choose sampling strategy strictly on val improvement over best_19b
    c_score = _aero_selection_score(res_19c["validation_metrics"])
    b_score = _aero_selection_score(best_19b["validation_metrics"])
    best_sampling = "multi_region" if c_score <= b_score else "baseline"

    # Experiment 19D: Combined best + train-fitted per-field scaling (resolving nut_ff_star dominance) + 40 epochs
    cfg_19d = Task19ExperimentConfig(
        experiment_id="exp_19D_combined_balanced",
        stage_label=f"19D (w={best_w_19b}, {best_sampling}, bal, 40ep)",
        description=(
            f"Combined best configuration: data_weight={best_w_19b}, sampling={best_sampling}, "
            "train-fitted field scaling (nut_ff_star normalization), 40 epochs staged optimization"
        ),
        data_weight=best_w_19b,
        sampling_strategy=best_sampling,
        use_train_field_scaling=True,
        epochs=40,
        steps_per_epoch=15,
        collocation_batch_size=256,
        train_data_batch_size=1024,
        scheduler_patience=5,
        early_stopping_patience=10,
    )
    res_19d = run_task19_experiment(sealed, cfg_19d)
    completed.append(res_19d)

    # Identify overall best Task 19 experiment strictly on validation aerodynamic score
    task19_only = [res_19a] + candidates_19b + [res_19c, res_19d]
    overall_best = min(task19_only, key=lambda r: _aero_selection_score(r["validation_metrics"]))

    # Load best Task 19 checkpoint to produce validation diagnostic figures
    best_cfg_d = dict(overall_best["config"]["model"])
    best_cfg_d.pop("dtype", None)
    best_loaded = load_frozen_pilot_checkpoint(
        Path(overall_best["checkpoints"]["best_val_path"]),
        TASK19_ROOT / "experiments" / overall_best["experiment_id"] / "experiment_manifest.json",
        ref=sealed.ref,
    )
    figs = generate_task19_validation_plots(completed, best_loaded["model"], sealed)

    # Re-verify preservation checksums
    preserved_hashes_after = {
        "task17_initial_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "initial_model.pt"),
        "task17_best_val_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "best_val_model.pt"),
        "task17_final_ckpt": compute_file_sha256(t17_dir / "checkpoints" / "final_pilot_model.pt"),
        "task18_metadata": compute_file_sha256(Path("results/experiments/task18_evaluation/evaluation_metadata.json")),
        "task18_report": compute_file_sha256(Path("reports/task18_pilot_evaluation_report.md")),
        "csv": compute_file_sha256(Path("datasets/processed/naca0012_cell_data.csv")),
    }
    if preserved_hashes_before != preserved_hashes_after:
        raise RuntimeError("Sealed Task 17 / Task 18 / CSV checksum mismatch detected!")

    comparison = {
        "task": "Task 19 Controlled Training Improvement and Validation",
        "total_suite_runtime_s": float(time.perf_counter() - t0),
        "test_partition_sealed": True,
        "test_partition_accessed": False,
        "best_19B_selected": {"experiment_id": best_19b["experiment_id"], "data_weight": best_w_19b, "val_aero_score": b_score},
        "19C_val_aero_score": c_score,
        "selected_sampling_for_19D": best_sampling,
        "overall_best_experiment": {
            "experiment_id": overall_best["experiment_id"],
            "stage_label": overall_best["stage_label"],
            "best_val_checkpoint": overall_best["checkpoints"]["best_val_path"],
            "best_val_sha256": overall_best["checkpoints"]["best_val_sha256"],
            "val_aero_score": _aero_selection_score(overall_best["validation_metrics"]),
        },
        "preserved_hashes_before": preserved_hashes_before,
        "preserved_hashes_after": preserved_hashes_after,
        "figures": figs,
        "experiments": [
            {
                "experiment_id": e["experiment_id"],
                "stage_label": e["stage_label"],
                "description": e["description"],
                "runtime_s": e["runtime_s"],
                "epochs_completed": e["epochs_completed"],
                "planned_epochs": e["planned_epochs"],
                "total_optimizer_steps": e["total_optimizer_steps"],
                "stopped_early": e["stopped_early"],
                "stop_reason": e["stop_reason"],
                "best_val_epoch": e["best_val_epoch"],
                "checkpoints": e["checkpoints"],
                "validation_metrics": e["validation_metrics"],
            }
            for e in completed
        ],
    }
    comp_path = TASK19_ROOT / "metrics" / "experiment_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in comparison.items() if k != "experiments"}, indent=2))
    print("COMPARISON_WRITTEN:", str(comp_path))


if __name__ == "__main__":
    main()
