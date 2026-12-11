"""Read-only evaluation, Cp validation, residual analysis, and triangulated visualization for Task 18.

Strict guarantees:
- Zero training, zero optimizer.step(), zero weight modifications.
- Verifies parameter SHA-256 bit-identity before and after evaluation.
- Quantitative metrics and residuals are computed strictly on the untouched Tier 1 test split (50,905 cells).
- ROI contour plots use Matplotlib cell-centroid Delaunay triangulation and are explicitly labeled as
  interpolated visualizations (not native Fluent cell-wise renderings).
- Spalart-Allmaras transport equation remains disabled (PROVISIONAL_INCONCLUSIVE).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.baseline_pipeline import BaselinePipelineBundle
from src.data.spatial_split import SPLIT_IDS
from src.data.split_metadata import compute_file_sha256
from src.models.pinn_baseline import Stage1BaselinePINN, Stage1PINNConfig
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.training.dry_run import compute_pointwise_nondim_pde_residuals
from src.visualization.eda_naca0012 import (
    CAS_PATH,
    DAT_PATH,
    build_masked_triangulation,
    load_airfoil_wall_geometry,
)


def compute_model_weights_sha256(model: torch.nn.Module) -> str:
    """Compute canonical uppercase SHA-256 over all model parameter bytes."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        arr = np.ascontiguousarray(param.detach().cpu().numpy())
        h.update(arr.tobytes())
    return h.hexdigest().upper()


def load_frozen_pilot_checkpoint(
    checkpoint_path: Path,
    manifest_path: Path,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Dict[str, Any]:
    """Load Task 17 best validation checkpoint in read-only eval mode with frozen parameters."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Task 17 manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_cfg_dict = dict(manifest["model"]["config"])
    dtype_str = str(model_cfg_dict.pop("dtype", "torch.float64"))
    if dtype_str != "torch.float64":
        raise ValueError(f"Unexpected checkpoint dtype in manifest: {dtype_str}")

    model_cfg = Stage1PINNConfig(**model_cfg_dict, dtype=torch.float64)
    model = Stage1BaselinePINN(config=model_cfg, ref=ref).to(device="cpu", dtype=torch.float64)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    weights_sha = compute_model_weights_sha256(model)
    return {
        "model": model,
        "model_config": model_cfg,
        "manifest": manifest,
        "checkpoint_metadata": {
            "path": str(checkpoint_path),
            "sha256": compute_file_sha256(checkpoint_path),
            "experiment_id": ckpt.get("experiment_id"),
            "checkpoint_label": ckpt.get("checkpoint_label"),
            "epoch": int(ckpt.get("epoch", -1)),
            "dtype": str(ckpt.get("dtype")),
            "device": str(ckpt.get("device")),
            "saved_utc": str(ckpt.get("saved_utc")),
            "logged_metrics": ckpt.get("metrics"),
            "model_weights_sha256": weights_sha,
            "parameter_summary": model.parameter_summary(),
        },
    }


def verify_task17_split_integrity(
    bundle: BaselinePipelineBundle,
    task17_dir: Path,
) -> Dict[str, Any]:
    """Verify Task 17 never accessed the test partition and validate saved Tier 1 split integrity."""
    manifest = json.loads((task17_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
    post_eval = json.loads((task17_dir / "post_training_evaluation.json").read_text(encoding="utf-8"))
    metrics_lines = (task17_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()

    if post_eval.get("test_partition_accessed") is not False:
        raise AssertionError("Task 17 post_training_evaluation.json does not confirm test_partition_accessed=False.")
    extra_meta = manifest.get("extra_metadata", {})
    if extra_meta.get("test_partition_accessed") is not False:
        raise AssertionError("Task 17 manifest does not confirm test_partition_accessed=False.")

    phases = [json.loads(line).get("phase", "") for line in metrics_lines]
    if any("test" in str(ph).lower() for ph in phases):
        raise AssertionError(f"Unexpected test phase found in Task 17 metrics.jsonl: {phases}")

    split_hash_expected = manifest["split_metadata"]["labels_sha256"]
    split_hash_bundle = bundle.manifest["split_parameters"]["labels_sha256"]
    if split_hash_expected != split_hash_bundle:
        raise AssertionError(f"Split hash mismatch: Task17={split_hash_expected}, bundle={split_hash_bundle}")

    labels = bundle.split_result.labels
    train_mask = labels == SPLIT_IDS["train"]
    val_mask = labels == SPLIT_IDS["val"]
    test_mask = labels == SPLIT_IDS["test"]
    buf_mask = labels == SPLIT_IDS["buffer"]

    overlap_checks = {
        "train_val": int(np.sum(train_mask & val_mask)),
        "train_test": int(np.sum(train_mask & test_mask)),
        "val_test": int(np.sum(val_mask & test_mask)),
        "train_buffer": int(np.sum(train_mask & buf_mask)),
        "val_buffer": int(np.sum(val_mask & buf_mask)),
        "test_buffer": int(np.sum(test_mask & buf_mask)),
    }
    if any(v != 0 for v in overlap_checks.values()):
        raise AssertionError(f"Split overlap detected: {overlap_checks}")

    test_count = int(np.sum(test_mask))
    if test_count != int(manifest["split_metadata"]["counts"]["test"]):
        raise AssertionError("Test count mismatch against Task 17 manifest.")

    return {
        "task17_experiment_id": manifest["run_id"],
        "task17_test_partition_accessed": False,
        "task17_logged_phases": sorted(set(phases)),
        "labels_sha256": split_hash_bundle,
        "total_cells": int(len(labels)),
        "counts": dict(bundle.split_result.counts),
        "percentages": dict(bundle.split_result.percentages),
        "test_count": test_count,
        "overlap_checks": overlap_checks,
        "test_regime_counts": {
            reg: int(np.sum(test_mask & (bundle.split_result.regime_labels == reg)))
            for reg in sorted(set(bundle.split_result.regime_labels.tolist()))
        },
    }


def compute_pressure_coefficient(
    p_pa: np.ndarray,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> np.ndarray:
    """Compute nondimensional pressure coefficient Cp = (p - p_inf) / (0.5 * rho_inf * U_inf^2)."""
    q_inf = 0.5 * ref.rho_inf * (ref.u_inf ** 2)
    return (np.asarray(p_pa, dtype=np.float64) - ref.p_inf) / q_inf


def compute_regression_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    name: str,
    unit: str,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute MAE, RMSE, relative L2 error, max abs error, and summary ranges."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    if p.shape != r.shape:
        raise ValueError(f"Shape mismatch for {name}: pred={p.shape}, ref={r.shape}")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(r))):
        raise ValueError(f"Non-finite values detected in {name} evaluation.")

    err = p - r
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(abs_err))

    denom = float(np.linalg.norm(r))
    if denom < 1e-12:
        rel_l2: Optional[float] = None
        rel_note = "Undefined/unstable because ||ref||_2 is near zero."
    else:
        rel_l2 = float(np.linalg.norm(err) / denom)
        rel_note = None

    return {
        "variable": name,
        "unit": unit,
        "n_samples": int(r.size),
        "mae": mae,
        "mean_absolute_error": mae,
        "rmse": rmse,
        "relative_l2_error": rel_l2,
        "max_absolute_error": max_abs,
        "ref_min": float(np.min(r)),
        "ref_max": float(np.max(r)),
        "ref_mean": float(np.mean(r)),
        "pred_min": float(np.min(p)),
        "pred_max": float(np.max(p)),
        "pred_mean": float(np.mean(p)),
        "note": note or rel_note,
    }


def summarize_residual_array(values: np.ndarray, *, name: str, status: str) -> Dict[str, Any]:
    """Summarize absolute nondimensional physics residual statistics."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite residual values encountered in {name}.")
    abs_arr = np.abs(arr)
    return {
        "residual": name,
        "status": status,
        "n_samples": int(arr.size),
        "mean_abs": float(np.mean(abs_arr)),
        "median_abs": float(np.median(abs_arr)),
        "p95_abs": float(np.percentile(abs_arr, 95.0)),
        "max_abs": float(np.max(abs_arr)),
        "rmse": float(np.sqrt(np.mean(arr ** 2))),
    }


def evaluate_model_predictions_batched(
    model: Stage1BaselinePINN,
    coords_nd: torch.Tensor,
    wall_dist_nd: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    batch_size: int = 16384,
) -> Dict[str, np.ndarray]:
    """Run read-only batched inference (torch.no_grad) returning SI fields and Cp."""
    n = int(coords_nd.shape[0])
    out_lists: Dict[str, list[np.ndarray]] = {k: [] for k in ("p", "u", "v", "T", "rho", "mu_lam", "mu_t")}
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            pred = model(coords_nd[start:end], wall_dist_nd=wall_dist_nd[start:end])
            for k in out_lists:
                out_lists[k].append(pred[k].detach().cpu().numpy().reshape(-1))
    result = {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}
    result["v_mag"] = np.hypot(result["u"], result["v"])
    result["cp"] = compute_pressure_coefficient(result["p"], ref=ref)
    return result


def evaluate_physics_residuals_batched(
    model: Stage1BaselinePINN,
    coords_nd: torch.Tensor,
    wall_dist_nd: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    batch_size: int = 2048,
) -> Dict[str, np.ndarray]:
    """Compute pointwise nondimensional PDE residuals over coordinates with frozen weights."""
    n = int(coords_nd.shape[0])
    res_lists: Dict[str, list[np.ndarray]] = {
        k: [] for k in ("continuity", "momentum_x", "momentum_y", "energy")
    }
    model.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        c_chunk = coords_nd[start:end].detach().clone().to(torch.float64).requires_grad_(True)
        wd_chunk = wall_dist_nd[start:end].detach().to(torch.float64)
        pred_chunk = model(c_chunk, wall_dist_nd=wd_chunk)
        r_dict = compute_pointwise_nondim_pde_residuals(c_chunk, pred_chunk, ref=ref)
        for k in res_lists:
            res_lists[k].append(r_dict[k].detach().cpu().numpy().reshape(-1))
    return {k: np.concatenate(v, axis=0) for k, v in res_lists.items()}


def _plot_roi_tricontour_single(
    tri,
    values: np.ndarray,
    airfoil_poly: np.ndarray,
    *,
    title: str,
    cbar_label: str,
    cmap: str,
    out_path: Path,
    vmin: float,
    vmax: float,
    levels: int = 64,
) -> None:
    """Render shared-scale dual-panel interpolated cell-centroid contour figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=200, constrained_layout=True)
    lvl_arr = np.linspace(vmin, vmax, levels) if vmax > vmin else 16

    cs = axes[0].tricontourf(tri, values, levels=lvl_arr, cmap=cmap, extend="both")
    axes[0].fill(airfoil_poly[:, 0], airfoil_poly[:, 1], facecolor="#262626", edgecolor="black", linewidth=0.8, zorder=5)
    axes[0].set_xlim(-0.25, 0.85)
    axes[0].set_ylim(-0.30, 0.35)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"{title} — Near Field")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")

    axes[1].tricontourf(tri, values, levels=lvl_arr, cmap=cmap, extend="both")
    axes[1].fill(airfoil_poly[:, 0], airfoil_poly[:, 1], facecolor="#262626", edgecolor="black", linewidth=0.8, zorder=5)
    axes[1].set_xlim(-0.06, 0.22)
    axes[1].set_ylim(-0.08, 0.12)
    axes[1].set_aspect("equal")
    axes[1].set_title(f"{title} — Leading-Edge Zoom")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")

    cbar = fig.colorbar(cs, ax=axes, shrink=0.92, pad=0.02)
    cbar.set_label(cbar_label)
    fig.suptitle(
        f"{title}\n(Interpolated Cell-Centroid Delaunay Triangulation — Not Native Fluent Cell-Wise Output)",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _generate_all_task18_figures(
    *,
    fig_dir: Path,
    bundle: BaselinePipelineBundle,
    airfoil_geom: Mapping[str, Any],
    roi_tri,
    roi_idx: np.ndarray,
    roi_pred: Mapping[str, np.ndarray],
    test_df_subset,
    test_pred: Mapping[str, np.ndarray],
    test_residuals: Mapping[str, np.ndarray],
    te_roi_tri,
    te_roi_idx: np.ndarray,
    te_roi_pred: Mapping[str, np.ndarray],
    te_roi_res: Mapping[str, np.ndarray],
    ref: ReferenceConditions,
) -> Dict[str, str]:
    """Create all 12 required publication-quality figures for Task 18."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    poly = airfoil_geom["airfoil_poly"]
    df = bundle.interior_df

    cfd_p_roi = df["p"].to_numpy(dtype=np.float64)[roi_idx]
    cfd_u_roi = df["u"].to_numpy(dtype=np.float64)[roi_idx]
    cfd_v_roi = df["v"].to_numpy(dtype=np.float64)[roi_idx]
    cfd_cp_roi = compute_pressure_coefficient(cfd_p_roi, ref=ref)

    pred_p_roi = roi_pred["p"]
    pred_u_roi = roi_pred["u"]
    pred_v_roi = roi_pred["v"]
    pred_cp_roi = roi_pred["cp"]

    saved: Dict[str, str] = {}

    # 01–03 Pressure
    p_vmin = float(min(cfd_p_roi.min(), pred_p_roi.min()))
    p_vmax = float(max(cfd_p_roi.max(), pred_p_roi.max()))
    _plot_roi_tricontour_single(
        roi_tri, cfd_p_roi, poly, title="01. CFD Reference Static Pressure", cbar_label="Static Pressure p [Pa]",
        cmap="coolwarm", out_path=fig_dir / "01_cfd_pressure_contour.png", vmin=p_vmin, vmax=p_vmax,
    )
    saved["01_cfd_pressure_contour"] = str(fig_dir / "01_cfd_pressure_contour.png")

    _plot_roi_tricontour_single(
        roi_tri, pred_p_roi, poly, title="02. Task 17 Pilot Predicted Static Pressure", cbar_label="Static Pressure p [Pa]",
        cmap="coolwarm", out_path=fig_dir / "02_pred_pressure_contour.png", vmin=p_vmin, vmax=p_vmax,
    )
    saved["02_pred_pressure_contour"] = str(fig_dir / "02_pred_pressure_contour.png")

    err_p_roi = np.abs(pred_p_roi - cfd_p_roi)
    _plot_roi_tricontour_single(
        roi_tri, err_p_roi, poly, title="03. Absolute Static Pressure Error |p_pred - p_CFD|", cbar_label="|Δp| [Pa]",
        cmap="inferno", out_path=fig_dir / "03_abs_pressure_error_contour.png", vmin=0.0, vmax=float(np.percentile(err_p_roi, 99.5)),
    )
    saved["03_abs_pressure_error_contour"] = str(fig_dir / "03_abs_pressure_error_contour.png")

    # 04–06 X-velocity
    u_vmin = float(min(cfd_u_roi.min(), pred_u_roi.min()))
    u_vmax = float(max(cfd_u_roi.max(), pred_u_roi.max()))
    _plot_roi_tricontour_single(
        roi_tri, cfd_u_roi, poly, title="04. CFD Reference X-Velocity", cbar_label="X-Velocity u [m/s]",
        cmap="viridis", out_path=fig_dir / "04_cfd_x_velocity_contour.png", vmin=u_vmin, vmax=u_vmax,
    )
    saved["04_cfd_x_velocity_contour"] = str(fig_dir / "04_cfd_x_velocity_contour.png")

    _plot_roi_tricontour_single(
        roi_tri, pred_u_roi, poly, title="05. Task 17 Pilot Predicted X-Velocity", cbar_label="X-Velocity u [m/s]",
        cmap="viridis", out_path=fig_dir / "05_pred_x_velocity_contour.png", vmin=u_vmin, vmax=u_vmax,
    )
    saved["05_pred_x_velocity_contour"] = str(fig_dir / "05_pred_x_velocity_contour.png")

    err_u_roi = np.abs(pred_u_roi - cfd_u_roi)
    _plot_roi_tricontour_single(
        roi_tri, err_u_roi, poly, title="06. Absolute X-Velocity Error |u_pred - u_CFD|", cbar_label="|Δu| [m/s]",
        cmap="inferno", out_path=fig_dir / "06_abs_x_velocity_error_contour.png", vmin=0.0, vmax=float(np.percentile(err_u_roi, 99.5)),
    )
    saved["06_abs_x_velocity_error_contour"] = str(fig_dir / "06_abs_x_velocity_error_contour.png")

    # 07–09 Y-velocity
    v_vmin = float(min(cfd_v_roi.min(), pred_v_roi.min()))
    v_vmax = float(max(cfd_v_roi.max(), pred_v_roi.max()))
    _plot_roi_tricontour_single(
        roi_tri, cfd_v_roi, poly, title="07. CFD Reference Y-Velocity", cbar_label="Y-Velocity v [m/s]",
        cmap="RdBu_r", out_path=fig_dir / "07_cfd_y_velocity_contour.png", vmin=v_vmin, vmax=v_vmax,
    )
    saved["07_cfd_y_velocity_contour"] = str(fig_dir / "07_cfd_y_velocity_contour.png")

    _plot_roi_tricontour_single(
        roi_tri, pred_v_roi, poly, title="08. Task 17 Pilot Predicted Y-Velocity", cbar_label="Y-Velocity v [m/s]",
        cmap="RdBu_r", out_path=fig_dir / "08_pred_y_velocity_contour.png", vmin=v_vmin, vmax=v_vmax,
    )
    saved["08_pred_y_velocity_contour"] = str(fig_dir / "08_pred_y_velocity_contour.png")

    err_v_roi = np.abs(pred_v_roi - cfd_v_roi)
    _plot_roi_tricontour_single(
        roi_tri, err_v_roi, poly, title="09. Absolute Y-Velocity Error |v_pred - v_CFD|", cbar_label="|Δv| [m/s]",
        cmap="inferno", out_path=fig_dir / "09_abs_y_velocity_error_contour.png", vmin=0.0, vmax=float(np.percentile(err_v_roi, 99.5)),
    )
    saved["09_abs_y_velocity_error_contour"] = str(fig_dir / "09_abs_y_velocity_error_contour.png")

    # 10. Cp validation (test scatter, test error dist, ROI Cp contour comparison)
    test_cfd_cp = compute_pressure_coefficient(test_df_subset["p"].to_numpy(dtype=np.float64), ref=ref)
    test_pred_cp = test_pred["cp"]
    cp_err = test_pred_cp - test_cfd_cp

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200, constrained_layout=True)
    # Scatter subsample for clean visualization
    rng = np.random.default_rng(42)
    sc_idx = rng.choice(len(test_cfd_cp), size=min(12000, len(test_cfd_cp)), replace=False)
    axes[0, 0].scatter(test_cfd_cp[sc_idx], test_pred_cp[sc_idx], s=4, alpha=0.35, color="#1f77b4")
    cp_lim_min = float(min(test_cfd_cp.min(), test_pred_cp.min()))
    cp_lim_max = float(max(test_cfd_cp.max(), test_pred_cp.max()))
    axes[0, 0].plot([cp_lim_min, cp_lim_max], [cp_lim_min, cp_lim_max], "r--", linewidth=1.4, label="Ideal y = x")
    axes[0, 0].set_title(f"Test Partition (N={len(test_cfd_cp):,}): CFD Cp vs Predicted Cp")
    axes[0, 0].set_xlabel("CFD Cp [-]")
    axes[0, 0].set_ylabel("Predicted Cp [-]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].hist(cp_err, bins=80, color="#ff7f0e", edgecolor="black", linewidth=0.3, alpha=0.85)
    axes[0, 1].axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[0, 1].set_title("Test Partition Cp Error Distribution (Cp_pred - Cp_CFD)")
    axes[0, 1].set_xlabel("Cp Error [-]")
    axes[0, 1].set_ylabel("Cell Count")
    axes[0, 1].grid(True, alpha=0.3)

    cp_vmin = float(min(cfd_cp_roi.min(), pred_cp_roi.min()))
    cp_vmax = float(max(cfd_cp_roi.max(), pred_cp_roi.max()))
    cp_lvls = np.linspace(cp_vmin, cp_vmax, 64)
    cs_cp = axes[1, 0].tricontourf(roi_tri, cfd_cp_roi, levels=cp_lvls, cmap="coolwarm", extend="both")
    axes[1, 0].fill(poly[:, 0], poly[:, 1], facecolor="#262626", edgecolor="black", linewidth=0.8, zorder=5)
    axes[1, 0].set_xlim(-0.20, 0.75)
    axes[1, 0].set_ylim(-0.25, 0.30)
    axes[1, 0].set_aspect("equal")
    axes[1, 0].set_title("CFD Cp Contour (Interpolated Triangulation)")
    axes[1, 0].set_xlabel("x [m]")
    axes[1, 0].set_ylabel("y [m]")

    axes[1, 1].tricontourf(roi_tri, pred_cp_roi, levels=cp_lvls, cmap="coolwarm", extend="both")
    axes[1, 1].fill(poly[:, 0], poly[:, 1], facecolor="#262626", edgecolor="black", linewidth=0.8, zorder=5)
    axes[1, 1].set_xlim(-0.20, 0.75)
    axes[1, 1].set_ylim(-0.25, 0.30)
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_title("Predicted Cp Contour (Interpolated Triangulation)")
    axes[1, 1].set_xlabel("x [m]")
    axes[1, 1].set_ylabel("y [m]")

    cbar_cp = fig.colorbar(cs_cp, ax=axes[1, :], shrink=0.92, pad=0.02)
    cbar_cp.set_label("Pressure Coefficient Cp [-]")
    fig.suptitle(
        "10. Pressure Coefficient (Cp) Validation vs. CFD Reference\n"
        "(Test Partition Quantitative Comparison + Interpolated ROI Contours — Not Experimental Data)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "10_cp_validation.png", bbox_inches="tight")
    plt.close(fig)
    saved["10_cp_validation"] = str(fig_dir / "10_cp_validation.png")

    # 11. Physics residual distributions on Test partition
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=200, constrained_layout=True)
    res_keys = [
        ("continuity", "Continuity |R_c|"),
        ("momentum_x", "X-Momentum |R_mx|"),
        ("momentum_y", "Y-Momentum |R_my|"),
        ("energy", "Energy [PROVISIONAL] |R_E|"),
    ]
    for ax, (k, label) in zip(axes.flat, res_keys):
        vals = np.log10(np.maximum(np.abs(test_residuals[k]), 1e-16))
        ax.hist(vals, bins=75, color="#2ca02c" if k != "energy" else "#9467bd", alpha=0.85, edgecolor="black", linewidth=0.25)
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95.0))
        ax.axvline(med, color="navy", linestyle="-", linewidth=1.4, label=f"Median: {10**med:.2e}")
        ax.axvline(p95, color="crimson", linestyle="--", linewidth=1.4, label=f"95th pct: {10**p95:.2e}")
        ax.set_title(f"Test Partition (N={len(vals):,}): {label}")
        ax.set_xlabel("log10(|Nondimensional Residual|)")
        ax.set_ylabel("Cell Count")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        "11. Stage 1 Pilot Nondimensional Physics Residual Distributions (Test Partition)\n"
        "(SA Transport Equation Remains Disabled / Energy Residual Marked Provisional)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "11_physics_residual_distributions.png", bbox_inches="tight")
    plt.close(fig)
    saved["11_physics_residual_distributions"] = str(fig_dir / "11_physics_residual_distributions.png")

    # 12. Trailing-edge wake analysis (x in [0.40, 0.55] m, y in [-0.04, 0.04] m)
    cfd_vmag_te = np.hypot(
        df["u"].to_numpy(dtype=np.float64)[te_roi_idx],
        df["v"].to_numpy(dtype=np.float64)[te_roi_idx],
    )
    pred_vmag_te = te_roi_pred["v_mag"]
    err_vmag_te = np.abs(pred_vmag_te - cfd_vmag_te)
    cfd_p_te = df["p"].to_numpy(dtype=np.float64)[te_roi_idx]
    pred_p_te = te_roi_pred["p"]
    res_cont_te = np.log10(np.maximum(np.abs(te_roi_res["continuity"]), 1e-16))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=200, constrained_layout=True)
    vmag_min = float(min(cfd_vmag_te.min(), pred_vmag_te.min()))
    vmag_max = float(max(cfd_vmag_te.max(), pred_vmag_te.max()))
    vmag_lvls = np.linspace(vmag_min, vmag_max, 56)

    panels = [
        (axes[0, 0], cfd_vmag_te, vmag_lvls, "viridis", "CFD Velocity Magnitude [m/s]"),
        (axes[0, 1], pred_vmag_te, vmag_lvls, "viridis", "Predicted Velocity Magnitude [m/s]"),
        (axes[0, 2], err_vmag_te, 48, "inferno", "Abs Velocity Error |V_pred - V_CFD| [m/s]"),
        (axes[1, 0], cfd_p_te, 48, "coolwarm", "CFD Local Pressure p [Pa]"),
        (axes[1, 1], pred_p_te, 48, "coolwarm", "Predicted Local Pressure p [Pa]"),
        (axes[1, 2], res_cont_te, 48, "magma", "Local log10(|Continuity Residual|)"),
    ]
    for ax, arr, lvls, cmap, p_title in panels:
        cs = ax.tricontourf(te_roi_tri, arr, levels=lvls, cmap=cmap, extend="both")
        ax.fill(poly[:, 0], poly[:, 1], facecolor="#262626", edgecolor="black", linewidth=0.8, zorder=5)
        ax.axvline(0.435, color="white", linestyle=":", linewidth=0.9, alpha=0.85, label="TE x=0.435 m")
        ax.set_xlim(0.40, 0.55)
        ax.set_ylim(-0.04, 0.04)
        ax.set_aspect("equal")
        ax.set_title(p_title)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.colorbar(cs, ax=ax, shrink=0.88, pad=0.02)

    fig.suptitle(
        "12. Trailing-Edge & Near-Wake Comparison (C-Grid Seam Region x ∈ [0.40, 0.55] m)\n"
        "(Interpolated Cell-Centroid Triangulation; Difficult Trailing-Edge Seam Cells Preserved)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "12_trailing_edge_wake_comparison.png", bbox_inches="tight")
    plt.close(fig)
    saved["12_trailing_edge_wake_comparison"] = str(fig_dir / "12_trailing_edge_wake_comparison.png")

    return saved


def run_task18_evaluation(
    bundle: BaselinePipelineBundle,
    *,
    checkpoint_path: Path = Path(
        "results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5/checkpoints/best_val_model.pt"
    ),
    task17_dir: Path = Path("results/experiments/task17_pilot_m03_aoa10_20261211T054209Z_34ef94f5"),
    out_dir: Path = Path("results/experiments/task18_evaluation"),
) -> Dict[str, Any]:
    """Execute complete read-only Task 18 evaluation and write outputs under out_dir."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Task 17 split integrity & load frozen checkpoint
    split_audit = verify_task17_split_integrity(bundle, task17_dir)
    ckpt_bundle = load_frozen_pilot_checkpoint(
        checkpoint_path,
        task17_dir / "experiment_manifest.json",
        ref=bundle.ref,
    )
    model: Stage1BaselinePINN = ckpt_bundle["model"]
    weights_sha_before = ckpt_bundle["checkpoint_metadata"]["model_weights_sha256"]
    initial_param_copy = {name: p.detach().clone() for name, p in model.named_parameters()}

    # 2. Load untouched TEST partition ONLY for quantitative evaluation
    test_tensors = bundle.get_interior_tensors("test", dtype=torch.float64, requires_grad_coords=False)
    test_mask = bundle.split_result.labels == SPLIT_IDS["test"]
    test_df_subset = bundle.interior_df.loc[test_mask]
    test_regimes = bundle.split_result.regime_labels[test_mask]

    test_pred = evaluate_model_predictions_batched(
        model,
        test_tensors["coords_nd"],
        test_tensors["wall_dist_star"],
        ref=bundle.ref,
    )
    test_residuals = evaluate_physics_residuals_batched(
        model,
        test_tensors["coords_nd"],
        test_tensors["wall_dist_star"],
        ref=bundle.ref,
        batch_size=2048,
    )

    cfd_p = test_df_subset["p"].to_numpy(dtype=np.float64)
    cfd_u = test_df_subset["u"].to_numpy(dtype=np.float64)
    cfd_v = test_df_subset["v"].to_numpy(dtype=np.float64)
    cfd_vmag = np.hypot(cfd_u, cfd_v)
    cfd_cp = compute_pressure_coefficient(cfd_p, ref=bundle.ref)

    p_gauge_cfd = cfd_p - bundle.ref.p_inf
    p_gauge_pred = test_pred["p"] - bundle.ref.p_inf

    prediction_metrics: Dict[str, Any] = {
        "evaluation_split": "test",
        "n_test_cells": int(len(cfd_p)),
        "pressure_static_pa": compute_regression_metrics(
            test_pred["p"],
            cfd_p,
            name="static_pressure",
            unit="Pa",
            note=(
                "Relative L2 on absolute static pressure is dominated by the ~101,325 Pa freestream baseline; "
                "inspect pressure_gauge_pa and Cp for true aerodynamic perturbation relative error."
            ),
        ),
        "pressure_gauge_pa": compute_regression_metrics(
            p_gauge_pred,
            p_gauge_cfd,
            name="gauge_pressure_p_minus_pinf",
            unit="Pa",
            note="Aerodynamic pressure perturbation p - p_inf; excludes constant p_inf offset from L2 denominator.",
        ),
        "x_velocity_ms": compute_regression_metrics(test_pred["u"], cfd_u, name="x_velocity", unit="m/s"),
        "y_velocity_ms": compute_regression_metrics(test_pred["v"], cfd_v, name="y_velocity", unit="m/s"),
        "velocity_magnitude_ms": compute_regression_metrics(
            test_pred["v_mag"], cfd_vmag, name="velocity_magnitude", unit="m/s"
        ),
        "pressure_coefficient_cp": compute_regression_metrics(
            test_pred["cp"],
            cfd_cp,
            name="pressure_coefficient_cp",
            unit="dimensionless",
            note="Evaluated against CFD-derived Cp (not experimental wind-tunnel measurements).",
        ),
        "by_flow_regime": {},
    }

    for reg in sorted(set(test_regimes.tolist())):
        rm = test_regimes == reg
        prediction_metrics["by_flow_regime"][reg] = {
            "n_cells": int(np.sum(rm)),
            "pressure_pa": compute_regression_metrics(test_pred["p"][rm], cfd_p[rm], name="p", unit="Pa"),
            "x_velocity_ms": compute_regression_metrics(test_pred["u"][rm], cfd_u[rm], name="u", unit="m/s"),
            "y_velocity_ms": compute_regression_metrics(test_pred["v"][rm], cfd_v[rm], name="v", unit="m/s"),
            "cp": compute_regression_metrics(test_pred["cp"][rm], cfd_cp[rm], name="Cp", unit="-"),
        }

    residual_statuses = {
        "continuity": "VERIFIED_OPERATOR",
        "momentum_x": "VERIFIED_OPERATOR",
        "momentum_y": "VERIFIED_OPERATOR",
        "energy": "PROVISIONAL_ENERGY_FORMULATION",
    }
    physics_residual_metrics: Dict[str, Any] = {
        "evaluation_split": "test",
        "n_test_cells": int(len(cfd_p)),
        "sa_transport_status": "PROVISIONAL_INCONCLUSIVE_DISABLED",
        "overall": {
            k: summarize_residual_array(test_residuals[k], name=k, status=residual_statuses[k])
            for k in ("continuity", "momentum_x", "momentum_y", "energy")
        },
        "by_flow_regime": {},
    }
    for reg in sorted(set(test_regimes.tolist())):
        rm = test_regimes == reg
        physics_residual_metrics["by_flow_regime"][reg] = {
            "n_cells": int(np.sum(rm)),
            **{
                k: summarize_residual_array(test_residuals[k][rm], name=k, status=residual_statuses[k])
                for k in ("continuity", "momentum_x", "momentum_y", "energy")
            },
        }

    # 3. Trailing-edge & wake metrics (both strictly inside TEST split + full ROI local window)
    df = bundle.interior_df
    x_test = test_df_subset["x"].to_numpy(dtype=np.float64)
    y_test = test_df_subset["y"].to_numpy(dtype=np.float64)
    te_test_mask = (x_test >= 0.40) & (x_test <= 0.55) & (np.abs(y_test) <= 0.04)
    seam_test_mask = (x_test >= 0.425) & (x_test <= 0.480) & (np.abs(y_test) <= 0.011)

    # ROI geometry + triangulation for Sections 8 & 9 visualizations
    airfoil_geom = load_airfoil_wall_geometry(CAS_PATH, DAT_PATH)
    poly = airfoil_geom["airfoil_poly"]
    roi_tri, roi_idx = build_masked_triangulation(
        df["x"].to_numpy(dtype=np.float64),
        df["y"].to_numpy(dtype=np.float64),
        poly,
        xlim=(-0.30, 0.90),
        ylim=(-0.35, 0.40),
        max_edge_len=0.12,
    )
    roi_coords_nd = torch.tensor(df[["x_star", "y_star"]].to_numpy(dtype=np.float64)[roi_idx], dtype=torch.float64)
    roi_wd_nd = torch.tensor(df["wall_dist_star"].to_numpy(dtype=np.float64)[roi_idx], dtype=torch.float64).unsqueeze(1)
    roi_pred = evaluate_model_predictions_batched(model, roi_coords_nd, roi_wd_nd, ref=bundle.ref)

    te_roi_tri, te_roi_idx = build_masked_triangulation(
        df["x"].to_numpy(dtype=np.float64),
        df["y"].to_numpy(dtype=np.float64),
        poly,
        xlim=(0.39, 0.56),
        ylim=(-0.05, 0.05),
        max_edge_len=0.03,
    )
    te_coords_nd = torch.tensor(df[["x_star", "y_star"]].to_numpy(dtype=np.float64)[te_roi_idx], dtype=torch.float64)
    te_wd_nd = torch.tensor(df["wall_dist_star"].to_numpy(dtype=np.float64)[te_roi_idx], dtype=torch.float64).unsqueeze(1)
    te_roi_pred = evaluate_model_predictions_batched(model, te_coords_nd, te_wd_nd, ref=bundle.ref)
    te_roi_res = evaluate_physics_residuals_batched(model, te_coords_nd, te_wd_nd, ref=bundle.ref, batch_size=2048)

    te_cfd_vmag_roi = np.hypot(
        df["u"].to_numpy(dtype=np.float64)[te_roi_idx],
        df["v"].to_numpy(dtype=np.float64)[te_roi_idx],
    )
    trailing_edge_metrics: Dict[str, Any] = {
        "window_definition_m": {"x_range": [0.40, 0.55], "y_range": [-0.04, 0.04]},
        "c_grid_seam_window_m": {"x_range": [0.425, 0.480], "y_range": [-0.011, 0.011]},
        "test_partition_trailing_edge_subset": {
            "n_cells": int(np.sum(te_test_mask)),
            "pressure_pa": compute_regression_metrics(
                test_pred["p"][te_test_mask], cfd_p[te_test_mask], name="te_test_p", unit="Pa"
            ) if np.any(te_test_mask) else None,
            "velocity_magnitude_ms": compute_regression_metrics(
                test_pred["v_mag"][te_test_mask], cfd_vmag[te_test_mask], name="te_test_vmag", unit="m/s"
            ) if np.any(te_test_mask) else None,
            "residuals": {
                k: summarize_residual_array(test_residuals[k][te_test_mask], name=k, status=residual_statuses[k])
                for k in ("continuity", "momentum_x", "momentum_y", "energy")
            } if np.any(te_test_mask) else None,
        },
        "test_partition_seam_subset": {
            "n_cells": int(np.sum(seam_test_mask)),
            "velocity_magnitude_ms": compute_regression_metrics(
                test_pred["v_mag"][seam_test_mask], cfd_vmag[seam_test_mask], name="seam_test_vmag", unit="m/s"
            ) if np.any(seam_test_mask) else None,
        },
        "full_roi_trailing_edge_visual_slice": {
            "n_cells": int(len(te_roi_idx)),
            "velocity_magnitude_ms": compute_regression_metrics(
                te_roi_pred["v_mag"], te_cfd_vmag_roi, name="roi_te_vmag", unit="m/s"
            ),
            "pressure_pa": compute_regression_metrics(
                te_roi_pred["p"], df["p"].to_numpy(dtype=np.float64)[te_roi_idx], name="roi_te_p", unit="Pa"
            ),
            "continuity_residual": summarize_residual_array(
                te_roi_res["continuity"], name="roi_te_continuity", status="VERIFIED_OPERATOR"
            ),
        },
    }

    figures = _generate_all_task18_figures(
        fig_dir=fig_dir,
        bundle=bundle,
        airfoil_geom=airfoil_geom,
        roi_tri=roi_tri,
        roi_idx=roi_idx,
        roi_pred=roi_pred,
        test_df_subset=test_df_subset,
        test_pred=test_pred,
        test_residuals=test_residuals,
        te_roi_tri=te_roi_tri,
        te_roi_idx=te_roi_idx,
        te_roi_pred=te_roi_pred,
        te_roi_res=te_roi_res,
        ref=bundle.ref,
    )

    # Verify strict read-only weight immutability
    weights_sha_after = compute_model_weights_sha256(model)
    max_param_delta = max(
        float(torch.max(torch.abs(p.detach() - initial_param_copy[name])).cpu().item())
        for name, p in model.named_parameters()
    )
    if weights_sha_before != weights_sha_after or max_param_delta != 0.0:
        raise RuntimeError(f"Model weights changed during read-only evaluation! delta={max_param_delta}")

    runtime_s = float(time.perf_counter() - t0)
    eval_metadata: Dict[str, Any] = {
        "task": "Task 18 Pilot Evaluation and Aerodynamic Validation",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": runtime_s,
        "device": "cpu",
        "dtype": "float64",
        "training_executed": False,
        "optimizer_steps_executed": 0,
        "weights_sha256_before": weights_sha_before,
        "weights_sha256_after": weights_sha_after,
        "max_parameter_delta": max_param_delta,
        "checkpoint": ckpt_bundle["checkpoint_metadata"],
        "split_audit": split_audit,
        "roi_visualization_info": {
            "n_roi_cells": int(len(roi_idx)),
            "n_triangles": int(roi_tri.triangles.shape[0]),
            "n_masked_triangles": int(np.sum(roi_tri.mask)),
            "method": "matplotlib.tri.Triangulation on cell centroids (interpolated visualization, not native Fluent contour)",
        },
        "limitations": [
            "Only one CFD operating condition is currently available (NACA 0012, M=0.3, AoA=10 deg).",
            "Task 17 used only a five-epoch pilot (100 optimizer steps total).",
            "The current execution environment is CPU-only (CUDA unavailable).",
            "The total-energy formulation remains provisional pending native Fluent flag confirmation.",
            "The full Spalart-Allmaras transport PDE remains disabled (PROVISIONAL_INCONCLUSIVE).",
            "The evaluation compares against CFD reference data, not experimental wind-tunnel measurements.",
            "A single-condition test evaluation does not establish generalization to unseen Mach numbers or angles of attack.",
        ],
        "figures": figures,
    }

    (metrics_dir / "test_prediction_metrics.json").write_text(json.dumps(prediction_metrics, indent=2), encoding="utf-8")
    (metrics_dir / "test_physics_residuals.json").write_text(
        json.dumps(physics_residual_metrics, indent=2), encoding="utf-8"
    )
    (metrics_dir / "trailing_edge_wake_metrics.json").write_text(
        json.dumps(trailing_edge_metrics, indent=2), encoding="utf-8"
    )
    (out_dir / "evaluation_metadata.json").write_text(json.dumps(eval_metadata, indent=2), encoding="utf-8")

    return {
        "metadata": eval_metadata,
        "prediction_metrics": prediction_metrics,
        "physics_residual_metrics": physics_residual_metrics,
        "trailing_edge_metrics": trailing_edge_metrics,
        "figures": figures,
    }
