"""Unit tests for stratified collocation sampling, wake-seam diagnostics, and non-overwriting experiment tracking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.physics.nondimensionalization import BASELINE_NACA0012
from src.training.config import CollocationSamplingConfig, TrailingEdgeDiagnosticConfig
from src.training.experiment_tracking import ExperimentTracker
from src.training.safeguards import evaluate_trailing_edge_wake_diagnostic
from src.training.samplers import CollocationSampler, points_inside_closed_segments


def _synthetic_airfoil_box() -> tuple[np.ndarray, np.ndarray]:
    """Simple closed diamond polygon covering chord [0, c] in physical meters."""
    c = BASELINE_NACA0012.c
    verts = np.array(
        [
            [0.0, 0.0],
            [0.3 * c, 0.06 * c],
            [1.0 * c, 0.0],
            [0.3 * c, -0.06 * c],
        ],
        dtype=np.float64,
    )
    seg_a = verts
    seg_b = np.roll(verts, -1, axis=0)
    return seg_a, seg_b


def test_collocation_sampler_stratified_and_excludes_airfoil_interior() -> None:
    seg_a, seg_b = _synthetic_airfoil_box()
    cfg = CollocationSamplingConfig(total_points=400)
    sampler_a = CollocationSampler(seg_a, seg_b, config=cfg, ref=BASELINE_NACA0012, seed=77)
    sampler_b = CollocationSampler(seg_a, seg_b, config=cfg, ref=BASELINE_NACA0012, seed=77)

    batch_a = sampler_a.sample(dtype=torch.float64, requires_grad_coords=True)
    batch_b = sampler_b.sample(dtype=torch.float64, requires_grad_coords=True)

    assert batch_a["coords_nd"].shape == (400, 2)
    assert batch_a["coords_nd"].requires_grad is True
    assert batch_a["coords_nd"].dtype == torch.float64
    assert torch.equal(batch_a["coords_nd"].detach(), batch_b["coords_nd"].detach())

    # All points must be strictly outside airfoil interior and >= min_wall_dist_nd
    inside = points_inside_closed_segments(batch_a["coords_si"].numpy(), seg_a, seg_b)
    assert not np.any(inside)
    assert float(batch_a["wall_dist_nd"].min().item()) >= cfg.min_wall_dist_nd

    z = batch_a["zone_ids"].numpy()
    assert np.sum(z == CollocationSampler.ZONE_BOUNDARY_LAYER) == 200
    assert np.sum(z == CollocationSampler.ZONE_WAKE) == 120
    assert np.sum(z == CollocationSampler.ZONE_FAR_FIELD) == 80


def test_trailing_edge_wake_diagnostic_preserves_all_samples() -> None:
    coords_nd = torch.tensor(
        [
            [1.02, 0.005],  # inside trailing-edge wake-seam slice
            [1.10, -0.01],  # inside trailing-edge wake-seam slice
            [0.50, 0.20],   # outside slice
            [5.00, 2.00],   # outside slice
        ],
        dtype=torch.float64,
    )
    residuals = {
        "continuity": torch.tensor([10.0, 2.0, 0.5, 0.5], dtype=torch.float64),
        "momentum_x": torch.tensor([4.0, 0.0, 1.0, 1.0], dtype=torch.float64),
    }
    diag = evaluate_trailing_edge_wake_diagnostic(coords_nd, residuals, TrailingEdgeDiagnosticConfig())
    assert diag["samples_discarded"] is False
    assert diag["n_total"] == 4
    assert diag["n_trailing_edge_slice"] == 2
    assert diag["residuals_slice_max_abs"]["continuity"] == pytest.approx(10.0)
    assert diag["residuals_slice_rmse"]["continuity"] == pytest.approx(np.sqrt((100.0 + 4.0) / 2.0))


def test_experiment_tracker_non_overwriting_and_checkpoints_empty(tmp_path: Path) -> None:
    tracker = ExperimentTracker(base_dir=tmp_path, run_id="dryrun_fixed_id")
    manifest = {"run_id": "dryrun_fixed_id", "optimizer_step_called": False}
    m_path = tracker.write_manifest(manifest)
    assert m_path.exists()

    # Refuses overwriting existing run directory or existing manifest
    with pytest.raises(FileExistsError):
        tracker.write_manifest(manifest)
    with pytest.raises(FileExistsError):
        ExperimentTracker(base_dir=tmp_path, run_id="dryrun_fixed_id")

    tracker.log_metrics(step=0, phase="dry_run_train", loss_components={"total_loss": 1.25})
    tracker.log_metrics(step=0, phase="dry_run_val", loss_components={"val_total_loss": 0.95})

    lines = tracker.metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["phase"] == "dry_run_train"
    assert json.loads(lines[1])["phase"] == "dry_run_val"

    # Confirm results/checkpoints/ remains strictly empty
    ckpt_dir = Path("results/checkpoints")
    if ckpt_dir.exists():
        assert list(ckpt_dir.iterdir()) == []
