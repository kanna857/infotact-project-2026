"""Tests for Task 17 controlled pilot runner, checkpointing, safeguards, and strict test isolation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.training.pilot_runner import (
    PILOT_EPOCH_HARD_CAP,
    PilotTrainingConfig,
    generate_training_plots,
    run_controlled_pilot_training,
)


def test_pilot_config_enforces_hard_epoch_cap_and_sa_disabled() -> None:
    with pytest.raises(ValueError):
        PilotTrainingConfig(epochs=PILOT_EPOCH_HARD_CAP + 1)
    with pytest.raises(ValueError):
        PilotTrainingConfig(epochs=0)
    with pytest.raises(ValueError):
        PilotTrainingConfig(device="cuda")
    with pytest.raises(ValueError):
        PilotTrainingConfig(reference_dtype="float32")


def test_pilot_runner_saves_checkpoints_logs_and_never_touches_test_split(
    baseline_bundle: BaselinePipelineBundle,
    tmp_path: Path,
) -> None:
    cfg = PilotTrainingConfig(
        epochs=2,
        steps_per_epoch=2,
        collocation_batch_size=32,
        eval_data_batch_size=64,
        eval_collocation_points=32,
        base_experiments_dir=str(tmp_path),
    )

    orig_interior = baseline_bundle.get_interior_tensors
    orig_boundary = baseline_bundle.get_boundary_tensors
    seen_interior_splits = []
    seen_boundary_splits = []

    def spy_interior(split_name: str, *args, **kwargs):
        seen_interior_splits.append(split_name)
        return orig_interior(split_name, *args, **kwargs)

    def spy_boundary(boundary_type: str, split_name: str, *args, **kwargs):
        seen_boundary_splits.append(split_name)
        return orig_boundary(boundary_type, split_name, *args, **kwargs)

    with patch.object(baseline_bundle, "get_interior_tensors", side_effect=spy_interior), patch.object(
        baseline_bundle, "get_boundary_tensors", side_effect=spy_boundary
    ):
        res = run_controlled_pilot_training(
            baseline_bundle,
            config=cfg,
            experiment_id="unit_test_pilot_run",
        )

    assert "test" not in seen_interior_splits
    assert "test" not in seen_boundary_splits
    assert res["test_partition_accessed"] is False
    assert res["epochs_completed"] == 2
    assert Path(res["checkpoints"]["initial"]).exists()
    assert Path(res["checkpoints"]["best_val"]).exists()
    assert Path(res["checkpoints"]["final_pilot"]).exists()
    assert Path(res["artifacts"]["manifest"]).exists()
    assert Path(res["artifacts"]["metrics_jsonl"]).exists()
    assert Path(res["artifacts"]["epoch_csv"]).exists()
    assert Path(res["post_eval_path"]).exists()

    # Non-overwriting guard refuses duplicate experiment ID
    with pytest.raises(FileExistsError):
        run_controlled_pilot_training(baseline_bundle, config=cfg, experiment_id="unit_test_pilot_run")

    plots = generate_training_plots(
        Path(res["artifacts"]["experiment_dir"]),
        res["epoch_history"],
        initial_val_loss=res["initial_val_eval"]["total_loss"],
        initial_train_eval_loss=res["initial_train_eval"]["total_loss"],
    )
    assert Path(plots["training_curves"]).exists()
    assert Path(plots["loss_components"]).exists()

    # Ensure global results/checkpoints/ remains empty
    global_ckpt = Path("results/checkpoints")
    if global_ckpt.exists():
        assert list(global_ckpt.iterdir()) == []
