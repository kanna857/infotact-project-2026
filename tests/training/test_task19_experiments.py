"""Automated tests for Task 19 controlled training improvement and strict test-seal enforcement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.models.losses import Stage1LossWeights, Stage1PINNLoss
from src.models.pinn_baseline import Stage1BaselinePINN
from src.training.task19_experiments import (
    MultiRegionCollocationSampler,
    MultiRegionTrainDataSampler,
    SealedTestBundleProxy,
    Task19ExperimentConfig,
    compute_train_only_field_scales,
    run_task19_experiment,
)


def test_sealed_test_bundle_blocks_all_test_partition_access(baseline_bundle: BaselinePipelineBundle) -> None:
    sealed = SealedTestBundleProxy(baseline_bundle)
    with pytest.raises(PermissionError):
        sealed.get_interior_tensors("test")
    with pytest.raises(PermissionError):
        sealed.get_boundary_tensors("wall_extrados", "test")
    with pytest.raises(PermissionError):
        sealed.get_split_dataframe("test")
    with pytest.raises(PermissionError):
        sealed.get_interior_tensors("buffer")

    # Train and val access remain permitted
    assert sealed.get_interior_tensors("train")["coords_nd"].shape[0] == 491506
    assert sealed.get_interior_tensors("val")["coords_nd"].shape[0] == 39290


def test_task19_config_and_loss_weights_validation() -> None:
    cfg = Task19ExperimentConfig(
        experiment_id="cfg_test",
        stage_label="test",
        description="test",
        data_weight=1.0,
        sampling_strategy="multi_region",
        use_train_field_scaling=True,
    )
    w = cfg.to_loss_weights()
    assert isinstance(w, Stage1LossWeights)
    assert w.data == 1.0
    assert w.enable_sa_transport is False

    with pytest.raises(ValueError):
        Task19ExperimentConfig(
            experiment_id="bad_epochs",
            stage_label="x",
            description="x",
            data_weight=1.0,
            epochs=51,
        )
    with pytest.raises(ValueError):
        Task19ExperimentConfig(
            experiment_id="bad_samp",
            stage_label="x",
            description="x",
            data_weight=1.0,
            sampling_strategy="unknown",
        )


def test_multi_region_collocation_and_train_sampling_reproducibility(baseline_bundle: BaselinePipelineBundle) -> None:
    sealed = SealedTestBundleProxy(baseline_bundle)
    c1 = MultiRegionCollocationSampler(sealed.wall_seg_a, sealed.wall_seg_b, ref=sealed.ref, seed=99)
    c2 = MultiRegionCollocationSampler(sealed.wall_seg_a, sealed.wall_seg_b, ref=sealed.ref, seed=99)
    b1 = c1.sample(n_points=200)
    b2 = c2.sample(n_points=200)
    assert torch.equal(b1["coords_nd"].detach(), b2["coords_nd"].detach())
    assert len(set(b1["region_ids"].tolist())) == 5

    tr = sealed.get_interior_tensors("train")
    d1 = MultiRegionTrainDataSampler(tr, seed=42).sample(batch_size=100)
    d2 = MultiRegionTrainDataSampler(tr, seed=42).sample(batch_size=100)
    assert torch.equal(d1["cell_id"], d2["cell_id"])


def test_train_only_field_scales_and_loss_backward_compatibility(baseline_bundle: BaselinePipelineBundle) -> None:
    sealed = SealedTestBundleProxy(baseline_bundle)
    scales = compute_train_only_field_scales(sealed)
    assert scales["nut_ff_star"] > 5.0
    assert 0.1 < scales["u_star"] < 1.0

    model = Stage1BaselinePINN()
    loss_fn = Stage1PINNLoss(Stage1LossWeights(data=1.0, enable_sa_transport=False), ref=sealed.ref)
    tr = sealed.get_interior_tensors("train")
    sub = {k: v[:64] for k, v in tr.items()}
    with torch.no_grad():
        pred = model(sub["coords_nd"], wall_dist_nd=sub["wall_dist_star"])
        l_unscaled = loss_fn.data_loss(pred, sub)
        l_scaled = loss_fn.data_loss(pred, sub, field_scales=scales)
    assert torch.isfinite(l_unscaled) and torch.isfinite(l_scaled)
    assert float(l_unscaled.item()) != float(l_scaled.item())


def test_task19_mini_experiment_isolation_best_ckpt_and_no_test_leakage(
    baseline_bundle: BaselinePipelineBundle,
    tmp_path: Path,
) -> None:
    sealed = SealedTestBundleProxy(baseline_bundle)
    cfg = Task19ExperimentConfig(
        experiment_id="mini_isolated_exp",
        stage_label="mini",
        description="short verification run",
        data_weight=1.0,
        sampling_strategy="multi_region",
        use_train_field_scaling=True,
        epochs=2,
        steps_per_epoch=2,
        collocation_batch_size=32,
        train_data_batch_size=64,
    )
    summary = run_task19_experiment(sealed, cfg, root_dir=tmp_path)
    assert summary["test_partition_accessed"] is False
    assert summary["epochs_completed"] == 2
    assert Path(summary["checkpoints"]["best_val_path"]).exists()
    assert Path(summary["checkpoints"]["final_path"]).exists()
    assert len(summary["checkpoints"]["best_val_sha256"]) == 64
    assert summary["validation_metrics"]["n_val_cells"] == 39290

    # Non-overwriting guard rejects running same experiment_id twice
    with pytest.raises(FileExistsError):
        run_task19_experiment(sealed, cfg, root_dir=tmp_path)
