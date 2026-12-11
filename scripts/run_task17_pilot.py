"""Reproducible CLI entry script for Task 17 controlled 5-epoch Stage 1 PINN pilot."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.baseline_pipeline import build_baseline_pipeline
from src.training.pilot_runner import (
    PilotTrainingConfig,
    generate_training_plots,
    run_controlled_pilot_training,
)


def main() -> None:
    t0 = time.perf_counter()
    bundle = build_baseline_pipeline()
    cfg = PilotTrainingConfig(
        epochs=5,
        steps_per_epoch=20,
        collocation_batch_size=512,
        eval_data_batch_size=2048,
        eval_collocation_points=512,
    )
    result = run_controlled_pilot_training(bundle, config=cfg)
    plots = generate_training_plots(
        Path(result["artifacts"]["experiment_dir"]),
        result["epoch_history"],
        initial_val_loss=result["initial_val_eval"]["total_loss"],
        initial_train_eval_loss=result["initial_train_eval"]["total_loss"],
    )
    total_runtime_s = float(time.perf_counter() - t0)
    output = {
        "total_script_runtime_s": total_runtime_s,
        "experiment_id": result["experiment_id"],
        "epochs_completed": result["epochs_completed"],
        "stopped_early": result["stopped_early"],
        "stop_reason": result["stop_reason"],
        "test_partition_accessed": result["test_partition_accessed"],
        "initial_train_eval": result["initial_train_eval"],
        "final_train_eval": result["final_train_eval"],
        "initial_val_eval": result["initial_val_eval"],
        "final_val_eval": result["final_val_eval"],
        "best_val_total_loss": result["best_val_total_loss"],
        "best_val_epoch": result["best_val_epoch"],
        "checkpoints": result["checkpoints"],
        "artifacts": result["artifacts"],
        "plots": plots,
        "epoch_history": result["epoch_history"],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
