"""Dirichlet, Neumann, and Robin convective boundary condition operators for 3D thermal PINN.

Sign & Normal Convention:
- `outward_normals` n = (nx, ny, nz) always point OUTWARD from the solid domain Omega_solid.
- Outward Fourier conductive heat flux leaving the solid is: q_out = -k_s * (grad(T) . n) [W/m^2].
- Dirichlet:  T - T_target = 0
- Neumann:    -k_s * (grad(T) . n) = q_out_target  (insulated adiabatic wall: q_out_target = 0)
- Robin cooling (per M2 specification):
      -k_s * (grad(T) . n) = h * (T - T_infinity)
  with h >= 0 [W/(m^2*K)] and ambient temperature T_infinity [K].
"""

from __future__ import annotations

from typing import Dict

import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.physics.heat_equation import temperature_first_derivatives
from src.thermal.physics.material_properties import ThermalMaterialConfig, evaluate_thermal_conductivity


def compute_boundary_flux_scale(
    material: ThermalMaterialConfig,
    domain: ThermalDomainConfig,
    h_conv: float = 0.0,
) -> float:
    """Characteristic heat-flux scale [W/m^2] for normalizing Neumann/Robin boundary residuals."""
    cond_flux = material.k_s * domain.delta_T_ref_K / domain.length_scale_m
    conv_flux = max(0.0, float(h_conv)) * domain.delta_T_ref_K
    return float(max(cond_flux, conv_flux, 1e-12))


def dirichlet_bc_residual(
    T_pred: torch.Tensor,
    T_target: torch.Tensor,
    *,
    delta_T_ref_K: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Dirichlet boundary condition residual: (T_pred - T_target) / delta_T_ref."""
    if delta_T_ref_K <= 0.0:
        raise ValueError("delta_T_ref_K must be strictly positive.")
    p = T_pred.reshape(-1)
    t = T_target.reshape(-1)
    if p.shape != t.shape:
        raise ValueError(f"Dirichlet BC shape mismatch: pred={p.shape}, target={t.shape}")
    if not (torch.isfinite(p).all() and torch.isfinite(t).all()):
        raise FloatingPointError("Non-finite values in Dirichlet BC evaluation.")
    res_K = p - t
    res_norm = res_K / float(delta_T_ref_K)
    return {
        "residual_K": res_K,
        "residual_norm": res_norm,
        "loss_dirichlet": torch.mean(res_norm * res_norm),
    }


def _normal_conductive_flux(
    coords_xyzt: torch.Tensor,
    T_pred: torch.Tensor,
    outward_normals: torch.Tensor,
    material: ThermalMaterialConfig,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute outward conductive flux q_out = -k_s * (grad_xyz(T) . n)."""
    if outward_normals.ndim != 2 or outward_normals.shape[1] != 3:
        raise ValueError(f"Expected outward_normals shape (N, 3), got {tuple(outward_normals.shape)}")
    if outward_normals.shape[0] != coords_xyzt.shape[0]:
        raise ValueError("Mismatch between boundary coords and outward_normals length.")

    dT_dx, dT_dy, dT_dz, _ = temperature_first_derivatives(T_pred, coords_xyzt, create_graph=create_graph)
    k_field = evaluate_thermal_conductivity(coords_xyzt, T_pred, material)
    dT_dn = (
        dT_dx * outward_normals[:, 0]
        + dT_dy * outward_normals[:, 1]
        + dT_dz * outward_normals[:, 2]
    )
    return -k_field * dT_dn


def neumann_bc_residual(
    coords_xyzt: torch.Tensor,
    T_pred: torch.Tensor,
    outward_normals: torch.Tensor,
    material: ThermalMaterialConfig,
    q_out_target: torch.Tensor,
    domain: ThermalDomainConfig = ThermalDomainConfig(),
    *,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Neumann flux BC: -k_s * (grad(T) . n) = q_out_target [W/m^2]."""
    q_out = _normal_conductive_flux(
        coords_xyzt, T_pred, outward_normals, material, create_graph=create_graph
    )
    q_tgt = q_out_target.reshape(-1)
    if q_out.shape != q_tgt.shape:
        raise ValueError(f"Neumann target shape mismatch: flux={q_out.shape}, target={q_tgt.shape}")
    scale = max(
        compute_boundary_flux_scale(material, domain),
        float(torch.max(torch.abs(q_tgt.detach())).cpu().item()) if q_tgt.numel() > 0 else 0.0,
    )
    res_dim = q_out - q_tgt
    res_norm = res_dim / scale
    return {
        "flux_out_W_m2": q_out,
        "residual_dim": res_dim,
        "residual_norm": res_norm,
        "loss_neumann": torch.mean(res_norm * res_norm),
    }


def robin_bc_residual(
    coords_xyzt: torch.Tensor,
    T_pred: torch.Tensor,
    outward_normals: torch.Tensor,
    material: ThermalMaterialConfig,
    *,
    h_conv: float,
    T_infinity: torch.Tensor | float,
    domain: ThermalDomainConfig = ThermalDomainConfig(),
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Robin convective cooling BC: -k_s * (grad(T) . n) - h * (T - T_infinity) = 0."""
    if h_conv is None or float(h_conv) < 0.0:
        raise ValueError(f"Robin heat-transfer coefficient h_conv must be >= 0, got {h_conv!r}")

    q_out = _normal_conductive_flux(
        coords_xyzt, T_pred, outward_normals, material, create_graph=create_graph
    )
    t_flat = T_pred.reshape(-1)
    t_inf = (
        torch.full_like(t_flat, float(T_infinity))
        if isinstance(T_infinity, (int, float))
        else T_infinity.reshape(-1)
    )
    q_conv = float(h_conv) * (t_flat - t_inf)
    res_dim = q_out - q_conv
    scale = compute_boundary_flux_scale(material, domain, h_conv=float(h_conv))
    res_norm = res_dim / scale
    return {
        "flux_out_W_m2": q_out,
        "convective_flux_W_m2": q_conv,
        "residual_dim": res_dim,
        "residual_norm": res_norm,
        "loss_robin": torch.mean(res_norm * res_norm),
    }
