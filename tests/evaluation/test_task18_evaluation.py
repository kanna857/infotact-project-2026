"""Automated read-only evaluation tests for Task 18 (pilot evaluation & aerodynamic validation)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle, build_baseline_pipeline
from src.evaluation.pilot_validation import (
    compute_model_weights_sha256,
    compute_pressure_coefficient,
    compute_regression_metrics,
    evaluate_model_predictions_batched,
    evaluate_physics_residuals_batched,
    load_frozen_pilot_checkpoint,
    verify_task17_split_integrity,
)
from src.physics.nondimensionalization import BASELINE_NACA0012
from src.visualization.eda_naca0012 import CAS_PATH, DAT_PATH, build_masked_triangulation, load_airfoil_wall_geometry


TASK17_DIR = Path("results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5")
TASK17_CKPT = TASK17_DIR / "checkpoints" / "best_val_model.pt"
TASK17_MANIFEST = TASK17_DIR / "experiment_manifest.json"
TASK18_DIR = Path("results/experiments/task18_evaluation")


@pytest.fixture(scope="module")
def baseline_bundle() -> BaselinePipelineBundle:
    return build_baseline_pipeline()


def test_checkpoint_loading_and_parameter_freezing() -> None:
    loaded = load_frozen_pilot_checkpoint(TASK17_CKPT, TASK17_MANIFEST, ref=BASELINE_NACA0012)
    model = loaded["model"]
    meta = loaded["checkpoint_metadata"]

    assert meta["checkpoint_label"] == "best_val"
    assert meta["epoch"] == 5
    assert meta["dtype"] == "torch.float64"
    assert meta["device"] == "cpu"
    assert model.training is False
    for p in model.parameters():
        assert p.requires_grad is False
        assert p.dtype == torch.float64


def test_split_integrity_and_test_partition_untouched_in_task17(baseline_bundle: BaselinePipelineBundle) -> None:
    audit = verify_task17_split_integrity(baseline_bundle, TASK17_DIR)
    assert audit["task17_test_partition_accessed"] is False
    assert audit["test_count"] == 50905
    assert audit["labels_sha256"] == "B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B"
    assert all(v == 0 for v in audit["overlap_checks"].values())


def test_cp_and_regression_metric_formulas() -> None:
    q_inf = 0.5 * BASELINE_NACA0012.rho_inf * (BASELINE_NACA0012.u_inf ** 2)
    p = np.array([BASELINE_NACA0012.p_inf, BASELINE_NACA0012.p_inf + q_inf, BASELINE_NACA0012.p_inf - 0.5 * q_inf])
    cp = compute_pressure_coefficient(p, ref=BASELINE_NACA0012)
    assert np.allclose(cp, np.array([0.0, 1.0, -0.5]), atol=1e-12)

    pred = np.array([1.0, 3.0, 5.0])
    ref = np.array([1.0, 2.0, 7.0])
    m = compute_regression_metrics(pred, ref, name="dummy", unit="u")
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(np.sqrt((0.0 + 1.0 + 4.0) / 3.0))
    assert m["max_absolute_error"] == pytest.approx(2.0)

    m_zero = compute_regression_metrics(np.array([0.1, 0.2]), np.array([0.0, 0.0]), name="zero_ref", unit="-")
    assert m_zero["relative_l2_error"] is None
    assert m_zero["note"] is not None


def test_read_only_inference_residuals_and_weight_immutability(baseline_bundle: BaselinePipelineBundle) -> None:
    loaded = load_frozen_pilot_checkpoint(TASK17_CKPT, TASK17_MANIFEST, ref=BASELINE_NACA0012)
    model = loaded["model"]
    sha_before = compute_model_weights_sha256(model)

    test_tensors = baseline_bundle.get_interior_tensors("test", dtype=torch.float64, requires_grad_coords=False)
    coords_slice = test_tensors["coords_nd"][:256]
    wd_slice = test_tensors["wall_dist_star"][:256]

    with patch.object(torch.optim.Adam, "step", wraps=torch.optim.Adam.step) as step_spy:
        pred = evaluate_model_predictions_batched(model, coords_slice, wd_slice, ref=BASELINE_NACA0012, batch_size=128)
        res = evaluate_physics_residuals_batched(model, coords_slice, wd_slice, ref=BASELINE_NACA0012, batch_size=128)
        assert step_spy.call_count == 0

    for k in ("p", "u", "v", "T", "rho", "mu_lam", "mu_t", "v_mag", "cp"):
        assert pred[k].shape == (256,)
        assert np.all(np.isfinite(pred[k]))
    for k in ("continuity", "momentum_x", "momentum_y", "energy"):
        assert res[k].shape == (256,)
        assert np.all(np.isfinite(res[k]))

    sha_after = compute_model_weights_sha256(model)
    assert sha_before == sha_after


def test_saved_task18_outputs_metrics_and_visualization_validity(baseline_bundle: BaselinePipelineBundle) -> None:
    meta = json.loads((TASK18_DIR / "evaluation_metadata.json").read_text(encoding="utf-8"))
    assert meta["training_executed"] is False
    assert meta["optimizer_steps_executed"] == 0
    assert meta["max_parameter_delta"] == 0.0
    assert meta["weights_sha256_before"] == meta["weights_sha256_after"]
    assert meta["split_audit"]["test_count"] == 50905

    pred_metrics = json.loads((TASK18_DIR / "metrics" / "test_prediction_metrics.json").read_text(encoding="utf-8"))
    res_metrics = json.loads((TASK18_DIR / "metrics" / "test_physics_residuals.json").read_text(encoding="utf-8"))
    te_metrics = json.loads((TASK18_DIR / "metrics" / "trailing_edge_wake_metrics.json").read_text(encoding="utf-8"))

    assert pred_metrics["n_test_cells"] == 50905
    assert res_metrics["n_test_cells"] == 50905
    assert res_metrics["sa_transport_status"] == "PROVISIONAL_INCONCLUSIVE_DISABLED"
    assert res_metrics["overall"]["energy"]["status"] == "PROVISIONAL_ENERGY_FORMULATION"
    assert te_metrics["full_roi_trailing_edge_visual_slice"]["n_cells"] > 0

    # Verify triangulation mask validity on ROI
    geom = load_airfoil_wall_geometry(CAS_PATH, DAT_PATH)
    df = baseline_bundle.interior_df
    tri, idx = build_masked_triangulation(
        df["x"].to_numpy(dtype=np.float64),
        df["y"].to_numpy(dtype=np.float64),
        geom["airfoil_poly"],
        xlim=(-0.30, 0.90),
        ylim=(-0.35, 0.40),
        max_edge_len=0.12,
    )
    assert len(idx) == 372070
    assert tri.triangles.shape[0] == 735926
    assert int(np.sum(tri.mask)) == 2433

    # Verify all 12 figures exist and are non-empty
    expected_figs = [
        "01_cfd_pressure_contour.png",
        "02_pred_pressure_contour.png",
        "03_abs_pressure_error_contour.png",
        "04_cfd_x_velocity_contour.png",
        "05_pred_x_velocity_contour.png",
        "06_abs_x_velocity_error_contour.png",
        "07_cfd_y_velocity_contour.png",
        "08_pred_y_velocity_contour.png",
        "09_abs_y_velocity_error_contour.png",
        "10_cp_validation.png",
        "11_physics_residual_distributions.png",
        "12_trailing_edge_wake_comparison.png",
    ]
    for fname in expected_figs:
        fpath = TASK18_DIR / "figures" / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 10000, f"Figure too small/empty: {fpath}"
