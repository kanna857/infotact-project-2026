"""Initial temperature condition operators and normalized MSE loss."""

from __future__ import annotations

from typing import Dict

import torch


def initial_condition_residual(
    T_pred_t0: torch.Tensor,
    T_target_t0: torch.Tensor,
    *,
    delta_T_ref_K: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Compute initial condition residual (T_pred(x,y,z,t0) - T_0) / delta_T_ref."""
    if delta_T_ref_K <= 0.0:
        raise ValueError("delta_T_ref_K must be strictly positive.")
    p = T_pred_t0.reshape(-1)
    t = T_target_t0.reshape(-1)
    if p.shape != t.shape:
        raise ValueError(f"Initial condition shape mismatch: pred={p.shape}, target={t.shape}")
    if not (torch.isfinite(p).all() and torch.isfinite(t).all()):
        raise FloatingPointError("Non-finite values in initial condition evaluation.")

    res_K = p - t
    res_norm = res_K / float(delta_T_ref_K)
    loss_initial = torch.mean(res_norm * res_norm)
    return {
        "residual_K": res_K,
        "residual_norm": res_norm,
        "loss_initial": loss_initial,
    }
