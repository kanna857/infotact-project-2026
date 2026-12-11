"""Numerical safeguards, gradient monitoring, precision checks, and wake-seam diagnostics.

All diagnostics preserve difficult samples (e.g., trailing-edge wake seam) and strictly avoid
updating model weights or suppressing NaN/Inf bugs.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch

from src.models.losses import Stage1PINNLoss
from src.models.pinn_baseline import Stage1BaselinePINN
from src.training.config import GradClipConfig, TrailingEdgeDiagnosticConfig


def check_losses_finite(loss_components: Mapping[str, torch.Tensor]) -> Dict[str, float]:
    """Convert scalar loss tensors to floats and raise FloatingPointError on any NaN or Inf."""
    scalar_map: Dict[str, float] = {}
    bad: Dict[str, float] = {}
    for name, tensor in loss_components.items():
        val = float(tensor.detach().cpu().item())
        scalar_map[name] = val
        if not torch.isfinite(tensor.detach()).all():
            bad[name] = val
    if bad:
        raise FloatingPointError(f"Non-finite loss component(s) detected: {bad}")
    return scalar_map


def inspect_gradients(
    model: torch.nn.Module,
    clip_cfg: GradClipConfig = GradClipConfig(),
    *,
    apply_dry_clip: bool = False,
) -> Dict[str, Any]:
    """Inspect gradient norms and finiteness without executing optimizer.step()."""
    sq_sum = 0.0
    max_abs = 0.0
    nonfinite_params = []
    param_count_with_grad = 0

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        param_count_with_grad += 1
        g = param.grad.detach()
        if not torch.isfinite(g).all():
            nonfinite_params.append(name)
            continue
        p_norm = float(torch.linalg.vector_norm(g, ord=clip_cfg.norm_type).cpu().item())
        sq_sum += p_norm ** clip_cfg.norm_type
        max_abs = max(max_abs, float(g.abs().max().cpu().item()))

    if nonfinite_params and clip_cfg.error_on_nonfinite:
        raise FloatingPointError(f"Non-finite gradients detected in parameters: {nonfinite_params}")

    total_norm_before = sq_sum ** (1.0 / clip_cfg.norm_type)
    total_norm_after = total_norm_before
    was_clipped = False

    if apply_dry_clip and clip_cfg.enabled and param_count_with_grad > 0 and not nonfinite_params:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None],
            max_norm=clip_cfg.max_norm,
            norm_type=clip_cfg.norm_type,
        )
        sq_after = 0.0
        for p in model.parameters():
            if p.grad is not None:
                pn = float(torch.linalg.vector_norm(p.grad.detach(), ord=clip_cfg.norm_type).cpu().item())
                sq_after += pn ** clip_cfg.norm_type
        total_norm_after = sq_after ** (1.0 / clip_cfg.norm_type)
        was_clipped = total_norm_before > clip_cfg.max_norm

    return {
        "params_with_grad": param_count_with_grad,
        "nonfinite_params": nonfinite_params,
        "total_norm_before_clip": float(total_norm_before),
        "total_norm_after_clip": float(total_norm_after),
        "max_abs_grad": float(max_abs),
        "exceeds_warn_threshold": bool(total_norm_before > clip_cfg.warn_norm_threshold),
        "clip_applied_in_dry_run": bool(apply_dry_clip and clip_cfg.enabled),
        "was_clipped": bool(was_clipped),
    }


def verify_outflow_nan_masking(
    coords_nd: torch.Tensor,
    model: Stage1BaselinePINN,
    loss_fn: Stage1PINNLoss,
    outflow_batch: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    """Verify outflow targets contain NaN, masked loss is finite, and gradients do not turn NaN."""
    n_faces = int(coords_nd.shape[0])
    if n_faces == 0:
        return {
            "n_faces": 0,
            "nan_counts": {k: 0 for k in ("target_p", "target_u", "target_v", "target_T", "target_nut")},
            "total_nan_targets": 0,
            "masked_outflow_loss": 0.0,
            "loss_is_finite": True,
            "coord_grad_is_finite": True,
        }

    nan_counts = {
        k: int(torch.isnan(outflow_batch[k]).sum().item())
        for k in ("target_p", "target_u", "target_v", "target_T", "target_nut")
    }
    total_nans = sum(nan_counts.values())
    if total_nans == 0:
        raise AssertionError(
            "Expected documented NaN outflow targets on extrapolated far-field outflow faces; "
            f"observed nan_counts={nan_counts}."
        )

    pred = model(coords_nd)
    out_loss = loss_fn.outflow_bc_loss(
        coords_nd=coords_nd,
        pred=pred,
        outward_normals=outflow_batch["outward_normals"],
        target_p=outflow_batch["target_p"],
        target_u=outflow_batch["target_u"],
        target_v=outflow_batch["target_v"],
        target_T=outflow_batch["target_T"],
        target_nut=outflow_batch["target_nut"],
    )
    loss_finite = bool(torch.isfinite(out_loss).all().item())
    if not loss_finite:
        raise FloatingPointError(f"Outflow loss became non-finite under NaN masking: {out_loss.item()}")

    grad_coords = torch.autograd.grad(out_loss, coords_nd, retain_graph=True, allow_unused=True)[0]
    coord_grad_finite = True if grad_coords is None else bool(torch.isfinite(grad_coords).all().item())
    if not coord_grad_finite:
        raise FloatingPointError("NaN/Inf propagated from outflow targets into coordinate gradients!")

    return {
        "n_faces": n_faces,
        "nan_counts": nan_counts,
        "total_nan_targets": total_nans,
        "masked_outflow_loss": float(out_loss.detach().cpu().item()),
        "loss_is_finite": loss_finite,
        "coord_grad_is_finite": coord_grad_finite,
    }


def evaluate_trailing_edge_wake_diagnostic(
    coords_nd: torch.Tensor,
    pde_residuals: Mapping[str, torch.Tensor],
    diag_cfg: TrailingEdgeDiagnosticConfig = TrailingEdgeDiagnosticConfig(),
) -> Dict[str, Any]:
    """Compute separate diagnostic statistics for trailing-edge wake-seam samples without discarding them."""
    with torch.no_grad():
        x = coords_nd[:, 0]
        y = coords_nd[:, 1]
        mask = (x >= diag_cfg.x_nd_min) & (x <= diag_cfg.x_nd_max) & (y.abs() <= diag_cfg.abs_y_nd_max)
        n_total = int(coords_nd.shape[0])
        n_slice = int(mask.sum().item())

        stats: Dict[str, Any] = {
            "slice_bounds_nd": {
                "x_nd_min": diag_cfg.x_nd_min,
                "x_nd_max": diag_cfg.x_nd_max,
                "abs_y_nd_max": diag_cfg.abs_y_nd_max,
            },
            "samples_discarded": False,
            "n_total": n_total,
            "n_trailing_edge_slice": n_slice,
            "residuals_full_rmse": {},
            "residuals_slice_rmse": {},
            "residuals_slice_max_abs": {},
        }
        for key, res in pde_residuals.items():
            r = res.detach().reshape(-1)
            stats["residuals_full_rmse"][key] = float(torch.sqrt(torch.mean(r ** 2)).cpu().item())
            if n_slice > 0:
                r_slice = r[mask]
                stats["residuals_slice_rmse"][key] = float(torch.sqrt(torch.mean(r_slice ** 2)).cpu().item())
                stats["residuals_slice_max_abs"][key] = float(torch.max(torch.abs(r_slice)).cpu().item())
            else:
                stats["residuals_slice_rmse"][key] = None
                stats["residuals_slice_max_abs"][key] = None
        return stats


def compare_float64_vs_float32_losses(
    model_f64: Stage1BaselinePINN,
    loss_fn: Stage1PINNLoss,
    coords_nd_f64: torch.Tensor,
    wall_dist_nd_f64: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compare float64 reference PDE loss components against a float32 model clone on identical coordinates."""
    import copy

    coords_64 = coords_nd_f64.detach().to(torch.float64).requires_grad_(True)
    wd_64 = wall_dist_nd_f64.detach().to(torch.float64) if wall_dist_nd_f64 is not None else None
    pred_64 = model_f64(coords_64, wall_dist_nd=wd_64)
    pde_64 = loss_fn.pde_losses(coords_64, pred_64)

    model_f32 = copy.deepcopy(model_f64).to(torch.float32)
    coords_32 = coords_nd_f64.detach().to(torch.float32).requires_grad_(True)
    wd_32 = wall_dist_nd_f64.detach().to(torch.float32) if wall_dist_nd_f64 is not None else None
    pred_32 = model_f32(coords_32, wall_dist_nd=wd_32)
    pde_32 = loss_fn.pde_losses(coords_32, pred_32)

    comparison: Dict[str, Dict[str, float]] = {}
    for key in pde_64:
        v64 = float(pde_64[key].detach().cpu().item())
        v32 = float(pde_32[key].detach().cpu().item())
        abs_diff = abs(v64 - v32)
        rel_diff = abs_diff / max(abs(v64), 1e-12)
        comparison[key] = {
            "float64": v64,
            "float32": v32,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
        }
    return comparison
