"""Follow-up controlled experiments for Task 19 using the true trained 19B winner (data_weight=2.0).

In the initial automated sweep, exp_19A (w=0.1) triggered early stopping back to Epoch 0
(untrained uniform freestream with wall_bc=1.000), which gave a deceptive low raw u_MAE on
val far-field cells and caused 19C/19D to inherit w=0.1. This script cleanly runs:
- exp_19C_w20_multi_region (data_weight=2.0, 5-region stratified sampling, unscaled, 20 epochs)
- exp_19D_w20_combined_balanced (data_weight=2.0, winning sampling, train-fitted field scaling, 40 epochs)
and rebuilds experiment_comparison.json and validation plots cleanly across all experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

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


def _trained_selection_score(entry: Dict[str, Any]) -> float:
    """Select among genuinely trained models (best_val_epoch >= 1); lower is better."""
    if int(entry.get("best_val_epoch", 0)) < 1:
        return 1e9
    vm = entry["validation_metrics"]
    u_rel = float(vm["x_velocity_ms"]["relative_l2_error"])
    v_rel = float(vm["y_velocity_ms"]["relative_l2_error"])
    cp_rmse = float(vm["pressure_coefficient_cp"]["rmse"])
    pg_rel = float(vm["pressure_gauge_pa"]["relative_l2_error"])
    return u_rel + 0.5 * v_rel + cp_rmse + 0.5 * pg_rel


def main() -> None:
    t0 = time.perf_counter()
    raw_bundle = build_baseline_pipeline()
    sealed = SealedTestBundleProxy(raw_bundle)

    # Load previous comparison to preserve all earlier experiments unmodified
    comp_path = TASK19_ROOT / "metrics" / "experiment_comparison.json"
    prev_comp = json.loads(comp_path.read_text(encoding="utf-8"))
    preserved_hashes_before = prev_comp["preserved_hashes_before"]

    # Re-hydrate full earlier entries (including epoch_history from each saved validation_summary.json)
    experiments_list: List[Dict[str, Any]] = []
    t17_dir = Path("results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5")
    for e in prev_comp["experiments"]:
        eid = e["experiment_id"]
        vs_path = TASK19_ROOT / "experiments" / eid / "validation_summary.json"
        if vs_path.exists():
            experiments_list.append(json.loads(vs_path.read_text(encoding="utf-8")))
        else:
            e_copy = dict(e)
            e_copy.setdefault("epoch_history", [])
            experiments_list.append(e_copy)

    by_id = {e["experiment_id"]: e for e in experiments_list}

    # Verify exp_19B_data_weight_w20 is the best genuinely trained 19B model
    trained_19b = [
        by_id[k]
        for k in (
            "exp_19A_baseline_repro",
            "exp_19B_data_weight_w05",
            "exp_19B_data_weight_w10",
            "exp_19B_data_weight_w20",
        )
        if int(by_id[k].get("best_val_epoch", 0)) >= 1
    ]
    best_trained_19b = min(trained_19b, key=_trained_selection_score)
    w_star = float(best_trained_19b["config"]["data_weight"])

    # Run 19C with winning trained data_weight (w=2.0) and 5-region sampling
    cfg_19c_w20 = Task19ExperimentConfig(
        experiment_id="exp_19C_w20_multi_region",
        stage_label=f"19C-w{w_star} (5reg)",
        description=f"Controlled 5-region stratified sampling with winning trained 19B data_weight={w_star}",
        data_weight=w_star,
        sampling_strategy="multi_region",
        use_train_field_scaling=False,
        epochs=20,
        steps_per_epoch=15,
        collocation_batch_size=256,
        train_data_batch_size=1024,
    )
    res_19c_w20 = run_task19_experiment(sealed, cfg_19c_w20)
    experiments_list.append(res_19c_w20)

    c_score = _trained_selection_score(res_19c_w20)
    b_score = _trained_selection_score(best_trained_19b)
    best_sampling = "multi_region" if c_score <= b_score else "baseline"

    # Run 19D: winning data_weight + winning sampling + train-fitted field scaling + 40 epochs
    cfg_19d_w20 = Task19ExperimentConfig(
        experiment_id="exp_19D_w20_combined_balanced",
        stage_label=f"19D-w{w_star} ({best_sampling}, bal, 40ep)",
        description=(
            f"Combined best configuration: data_weight={w_star}, sampling={best_sampling}, "
            "train-fitted field std scaling (eliminating nut_ff_star 99.4% dominance), 40 epochs"
        ),
        data_weight=w_star,
        sampling_strategy=best_sampling,
        use_train_field_scaling=True,
        epochs=40,
        steps_per_epoch=15,
        collocation_batch_size=256,
        train_data_batch_size=1024,
        scheduler_patience=5,
        early_stopping_patience=12,
    )
    res_19d_w20 = run_task19_experiment(sealed, cfg_19d_w20)
    experiments_list.append(res_19d_w20)

    # Select overall best trained Task 19 experiment strictly on validation score
    task19_trained = [
        e for e in experiments_list if e["experiment_id"] != "task17_pilot_ref" and int(e.get("best_val_epoch", 0)) >= 1
    ]
    overall_best = min(task19_trained, key=_trained_selection_score)

    best_loaded = load_frozen_pilot_checkpoint(
        Path(overall_best["checkpoints"]["best_val_path"]),
        TASK19_ROOT / "experiments" / overall_best["experiment_id"] / "experiment_manifest.json",
        ref=sealed.ref,
    )
    figs = generate_task19_validation_plots(experiments_list, best_loaded["model"], sealed)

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

    updated_comp = {
        "task": "Task 19 Controlled Training Improvement and Validation",
        "followup_runtime_s": float(time.perf_counter() - t0),
        "test_partition_sealed": True,
        "test_partition_accessed": False,
        "best_19B_trained_selected": {
            "experiment_id": best_trained_19b["experiment_id"],
            "data_weight": w_star,
            "val_selection_score": b_score,
        },
        "19C_w20_val_selection_score": c_score,
        "selected_sampling_for_19D": best_sampling,
        "overall_best_experiment": {
            "experiment_id": overall_best["experiment_id"],
            "stage_label": overall_best["stage_label"],
            "best_val_checkpoint": overall_best["checkpoints"]["best_val_path"],
            "best_val_sha256": overall_best["checkpoints"]["best_val_sha256"],
            "val_selection_score": _trained_selection_score(overall_best),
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
            for e in experiments_list
        ],
    }
    comp_path.write_text(json.dumps(updated_comp, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in updated_comp.items() if k != "experiments"}, indent=2))


if __name__ == "__main__":
    main()
