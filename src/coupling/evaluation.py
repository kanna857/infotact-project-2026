"""Quantitative verification, conservation metrics, and readiness reporting for M5 coupling."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from src.coupling.config import CouplingConfig


def summarize_coupling_residuals(residuals: Dict[str, Any]) -> Dict[str, Any]:
    """Convert tensor coupling residuals into float64 scalar diagnostic metrics."""
    temp = residuals["temperature_continuity"]
    flux = residuals["heat_flux_continuity"]

    summary: Dict[str, Any] = {
        "stage": residuals["stage"],
        "coupling_status": residuals["coupling_status"],
        "temperature_mae_K": float(temp["mae_K"].detach().cpu().item()),
        "temperature_rmse_K": float(temp["rmse_K"].detach().cpu().item()),
        "temperature_max_abs_K": float(temp["max_abs_K"].detach().cpu().item()),
        "temperature_loss_norm": float(temp["loss_temperature"].detach().cpu().item()),
        "heat_flux_mae_W_m2": float(flux["mae_W_m2"].detach().cpu().item()),
        "heat_flux_rmse_W_m2": float(flux["rmse_W_m2"].detach().cpu().item()),
        "heat_flux_max_abs_W_m2": float(flux["max_abs_W_m2"].detach().cpu().item()),
        "heat_flux_loss_norm": float(flux["loss_heat_flux"].detach().cpu().item()),
    }
    if residuals.get("non_adiabatic_fluid_wall") is not None:
        wall = residuals["non_adiabatic_fluid_wall"]
        wall_abs = torch.abs(wall["residual_W_m2"])
        summary["non_adiabatic_wall_mode"] = wall["mode"]
        summary["non_adiabatic_wall_mae_W_m2"] = float(torch.mean(wall_abs).detach().cpu().item())
        summary["non_adiabatic_wall_max_abs_W_m2"] = float(torch.max(wall_abs).detach().cpu().item())
        summary["non_adiabatic_wall_loss_norm"] = float(
            wall["loss_fluid_wall_non_adiabatic"].detach().cpu().item()
        )
    return summary


def compare_tensor_against_reference(
    pred: torch.Tensor,
    ref: np.ndarray,
    *,
    name: str,
) -> Dict[str, float]:
    """Compute float64 max absolute error and relative L2 error against SymPy NumPy reference."""
    pred_np = pred.detach().cpu().numpy().astype(np.float64).reshape(-1)
    ref_np = np.asarray(ref, dtype=np.float64).reshape(-1)
    if pred_np.shape != ref_np.shape:
        raise ValueError(f"Comparison shape mismatch for '{name}': {pred_np.shape} vs {ref_np.shape}.")
    diff = pred_np - ref_np
    ref_norm = float(np.linalg.norm(ref_np))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0.0 else float("nan")
    return {
        "max_abs_error": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "rel_l2": rel_l2,
    }


def describe_coupling_readiness(config: CouplingConfig = CouplingConfig()) -> Dict[str, Any]:
    """Return honest capability & missing-physical-inputs status for M5 coupling foundation."""
    return {
        "module": "src/coupling",
        "stage_configured": config.stage,
        "normal_convention": config.normal_convention,
        "coupling_status": config.coupling_status,
        "software_ready_one_way_stage_b": True,
        "software_ready_two_way_stage_c": True,
        "physically_validated_turbine_cht": False,
        "missing_physical_inputs": [
            "Real 3D turbine blade CAD / conformal or mapped fluid-solid interface mesh",
            "Verified solid blade superalloy properties (rho_s, cp_s, k_s(T))",
            "Physical thermal initial conditions and internal cooling channel BCs (h_c, T_coolant)",
            "Non-adiabatic 3D aerodynamic / conjugate heat transfer (CHT) CFD or rig reference data",
        ],
    }
