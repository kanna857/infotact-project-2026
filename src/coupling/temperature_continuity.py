"""Interface temperature continuity operator: T_fluid|_Gamma = T_solid|_Gamma."""

from __future__ import annotations

from typing import Dict

import torch

from src.coupling.config import (
    _validate_positive_finite_float,
    validate_positive_tensor,
)


def temperature_continuity_residual(
    T_fluid: torch.Tensor,
    T_solid: torch.Tensor,
    *,
    delta_T_ref_K: float = 10.0,
    min_temperature_K: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Compute dimensional & normalized temperature continuity residual on interface Gamma.

    R_T [K] = T_fluid|_Gamma - T_solid|_Gamma
    R_T_norm [-] = R_T / delta_T_ref_K
    """
    scale = _validate_positive_finite_float("delta_T_ref_K", delta_T_ref_K)
    t_min = _validate_positive_finite_float("min_temperature_K", min_temperature_K)

    tf = validate_positive_tensor("T_fluid", T_fluid.reshape(-1), min_value=t_min)
    ts = validate_positive_tensor("T_solid", T_solid.reshape(-1), min_value=t_min)
    if tf.shape != ts.shape:
        raise ValueError(
            f"Interface temperature shape mismatch: T_fluid={tuple(tf.shape)}, T_solid={tuple(ts.shape)}."
        )

    residual_K = tf - ts
    residual_norm = residual_K / scale
    loss_temp = torch.mean(residual_norm * residual_norm)
    abs_err = torch.abs(residual_K)
    return {
        "residual_K": residual_K,
        "residual_norm": residual_norm,
        "loss_temperature": loss_temp,
        "mae_K": torch.mean(abs_err),
        "max_abs_K": torch.max(abs_err),
        "rmse_K": torch.sqrt(torch.mean(residual_K * residual_K)),
    }
