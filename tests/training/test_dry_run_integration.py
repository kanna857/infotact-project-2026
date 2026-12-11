"""End-to-end dry-run integration tests against the verified Stage 1 CFD baseline bundle.

Strictly forbidden: calling optimizer.step(), running epochs, or saving model checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.training.config import Stage1TrainingConfig
from src.training.dry_run import run_training_infrastructure_dry_run
from src.training.experiment_tracking import ExperimentTracker
from src.training.samplers import IsolatedSplitDataProvider


def test_split_isolation_and_empty_val_intrados_handling(baseline_bundle: BaselinePipelineBundle) -> None:
    provider_a = IsolatedSplitDataProvider(baseline_bundle, seed=42)
    provider_b = IsolatedSplitDataProvider(baseline_bundle, seed=42)

    counts = provider_a.split_counts()
    assert counts["train"]["interior_cells"] == 491506
    assert counts["val"]["interior_cells"] == 39290
    assert counts["test"]["interior_cells"] == 50905
    assert counts["val"]["wall_intrados"] == 0
    assert counts["val"]["wall_extrados"] == 50
    assert counts["val"]["wall_total"] == 50

    b_train_a = provider_a.sample_interior_batch("train", batch_size=64)
    b_train_b = provider_b.sample_interior_batch("train", batch_size=64)
    assert torch.equal(b_train_a["cell_id"], b_train_b["cell_id"])

    b_val = provider_a.sample_interior_batch("val", batch_size=64)
    b_test = provider_a.sample_interior_batch("test", batch_size=64)

    train_ids = set(b_train_a["cell_id"].tolist())
    val_ids = set(b_val["cell_id"].tolist())
    test_ids = set(b_test["cell_id"].tolist())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Validation boundary sampling must handle wall_intrados == 0 cleanly
    bc_val = provider_a.sample_boundary_batches("val", requires_grad_coords=True)
    assert bc_val["wall"]["coords_nd"].shape[0] == 50
    assert bc_val["inflow"]["coords_nd"].shape[0] > 0
    assert bc_val["outflow"]["coords_nd"].shape[0] > 0


def test_single_step_dry_run_without_optimizer_step(
    baseline_bundle: BaselinePipelineBundle,
    tmp_path: Path,
) -> None:
    cfg = Stage1TrainingConfig()
    tracker = ExperimentTracker(base_dir=tmp_path, run_id="dryrun_integration_test")

    with patch.object(torch.optim.Adam, "step", wraps=torch.optim.Adam.step) as adam_step_spy:
        result = run_training_infrastructure_dry_run(
            baseline_bundle,
            config=cfg,
            tracker=tracker,
            collocation_points_override=256,
        )
        assert adam_step_spy.call_count == 0

    assert result["max_param_delta"] == 0.0
    assert result["grad_stats"]["params_with_grad"] > 0
    assert result["grad_stats"]["nonfinite_params"] == []
    assert result["grad_stats"]["clip_applied_in_dry_run"] is True
    assert result["early_stopping_status"]["step"] == 0
    assert result["outflow_nan_masking"]["total_nan_targets"] > 0
    assert result["outflow_nan_masking"]["nan_counts"]["target_nut"] > 0
    assert result["outflow_nan_masking"]["loss_is_finite"] is True
    assert result["outflow_nan_masking"]["coord_grad_is_finite"] is True
    assert result["trailing_edge_diagnostic"]["samples_discarded"] is False

    for k, v in result["train_losses"].items():
        assert torch.isfinite(torch.tensor(v)), f"Non-finite train loss {k}={v}"
    for k, v in result["val_losses"].items():
        assert torch.isfinite(torch.tensor(v)), f"Non-finite val loss {k}={v}"

    # Verify float64 vs float32 comparison agrees within float32 round-off tolerance
    for k, cmp_vals in result["float64_vs_float32_pde_comparison"].items():
        assert cmp_vals["rel_diff"] < 1e-3, f"Unexpected float64/float32 divergence in {k}: {cmp_vals}"

    # Verify manifest and JSONL logs
    manifest_disk = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_disk["training_executed"] is False
    assert manifest_disk["optimizer_step_called"] is False
    assert manifest_disk["checkpoints_saved"] is False
    assert manifest_disk["environment"]["cuda_available"] is False
    assert manifest_disk["dataset"]["source_checksums_sha256"]["csv"] == "3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328"
    assert manifest_disk["split_metadata"]["labels_sha256"] == "B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B"

    lines = Path(result["metrics_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
