"""3D transient solid heat conduction autograd operators and normalized residual.

Governing equation:
    rho_s * cp_s * dT/dt = div(k_s * grad(T)) + Q

where:
    div(k_s * grad(T)) = d/dx(k_s * dT/dx) + d/dy(k_s * dT/dy) + d/dz(k_s * dT/dz)

Explicitly preserves spatial and temperature-dependent conductivity chain-rule terms
when k_s varies (never incorrectly simplified to k_s * Laplacian(T)).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.physics.material_properties import ThermalMaterialConfig, evaluate_thermal_conductivity


def temperature_first_derivatives(
    T: torch.Tensor,
    coords_xyzt: torch.Tensor,
    *,
    create_graph: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (dT/dx, dT/dy, dT/dz, dT/dt) via PyTorch autograd wrt (x, y, z, t)."""
    if not coords_xyzt.requires_grad:
        raise ValueError("coords_xyzt must have requires_grad=True for thermal AD derivatives.")
    if coords_xyzt.ndim != 2 or coords_xyzt.shape[1] != 4:
        raise ValueError(f"Expected coords_xyzt shape (N, 4), got {tuple(coords_xyzt.shape)}")
    t_flat = T.reshape(-1)
    grads = torch.autograd.grad(
        t_flat,
        coords_xyzt,
        grad_outputs=torch.ones_like(t_flat),
        create_graph=create_graph,
        retain_graph=True,
        allow_unused=False,
    )[0]
    if not torch.isfinite(grads).all():
        raise FloatingPointError("Non-finite first-order temperature derivatives encountered.")
    return grads[:, 0], grads[:, 1], grads[:, 2], grads[:, 3]


def heat_flux_divergence_3d(
    coords_xyzt: torch.Tensor,
    dT_dx: torch.Tensor,
    dT_dy: torch.Tensor,
    dT_dz: torch.Tensor,
    k_field: torch.Tensor,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute div(k_s * grad(T)) = d/dx(k*dT/dx) + d/dy(k*dT/dy) + d/dz(k*dT/dz)."""
    qx = k_field * dT_dx
    qy = k_field * dT_dy
    qz = k_field * dT_dz

    dqx = torch.autograd.grad(
        qx, coords_xyzt, grad_outputs=torch.ones_like(qx), create_graph=create_graph, retain_graph=True
    )[0][:, 0]
    dqy = torch.autograd.grad(
        qy, coords_xyzt, grad_outputs=torch.ones_like(qy), create_graph=create_graph, retain_graph=True
    )[0][:, 1]
    dqz = torch.autograd.grad(
        qz, coords_xyzt, grad_outputs=torch.ones_like(qz), create_graph=create_graph, retain_graph=True
    )[0][:, 2]

    div_q = dqx + dqy + dqz
    if not torch.isfinite(div_q).all():
        raise FloatingPointError("Non-finite heat-flux divergence div(k * grad(T)) encountered.")
    return div_q


def constant_k_laplacian_3d(
    coords_xyzt: torch.Tensor,
    dT_dx: torch.Tensor,
    dT_dy: torch.Tensor,
    dT_dz: torch.Tensor,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute Laplacian(T) = d2T/dx2 + d2T/dy2 + d2T/dz2 for constant-k equivalence checks."""
    d2x = torch.autograd.grad(
        dT_dx, coords_xyzt, grad_outputs=torch.ones_like(dT_dx), create_graph=create_graph, retain_graph=True
    )[0][:, 0]
    d2y = torch.autograd.grad(
        dT_dy, coords_xyzt, grad_outputs=torch.ones_like(dT_dy), create_graph=create_graph, retain_graph=True
    )[0][:, 1]
    d2z = torch.autograd.grad(
        dT_dz, coords_xyzt, grad_outputs=torch.ones_like(dT_dz), create_graph=create_graph, retain_graph=True
    )[0][:, 2]
    return d2x + d2y + d2z


def compute_heat_residual_scale(
    material: ThermalMaterialConfig,
    domain: ThermalDomainConfig,
) -> float:
    """Characteristic heat-equation volumetric power density scale [W/m^3] for consistent normalization.

    R_scale = max(k_s * delta_T_ref / L_ref^2, rho_s * cp_s * delta_T_ref / t_ref, |q_vol|, 1e-12)
    """
    diffusive_scale = material.k_s * domain.delta_T_ref_K / (domain.length_scale_m ** 2)
    transient_scale = material.rho_s * material.cp_s * domain.delta_T_ref_K / domain.time_scale_s
    return float(max(diffusive_scale, transient_scale, abs(material.q_vol), 1e-12))


def heat_conduction_residual(
    coords_xyzt: torch.Tensor,
    T: torch.Tensor,
    material: ThermalMaterialConfig,
    domain: ThermalDomainConfig = ThermalDomainConfig(),
    *,
    q_field: Optional[torch.Tensor] = None,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute dimensional & consistently normalized 3D transient heat conduction PDE residuals.

    R_T [W/m^3] = rho_s * cp_s * dT/dt - div(k_s * grad(T)) - Q
    R_T_norm [-] = R_T / R_scale
    """
    t_flat = T.reshape(-1)
    if not torch.isfinite(t_flat).all():
        raise FloatingPointError("Non-finite temperature tensor passed into heat_conduction_residual.")

    dT_dx, dT_dy, dT_dz, dT_dt = temperature_first_derivatives(
        t_flat, coords_xyzt, create_graph=create_graph
    )
    k_field = evaluate_thermal_conductivity(coords_xyzt, t_flat, material)
    flux_div = heat_flux_divergence_3d(
        coords_xyzt, dT_dx, dT_dy, dT_dz, k_field, create_graph=create_graph
    )

    q_src = (
        torch.full_like(t_flat, float(material.q_vol))
        if q_field is None
        else q_field.reshape(-1)
    )
    residual_dim = float(material.rho_s * material.cp_s) * dT_dt - flux_div - q_src
    scale = compute_heat_residual_scale(material, domain)
    residual_norm = residual_dim / scale
    loss_pde = torch.mean(residual_norm * residual_norm)

    if not torch.isfinite(residual_dim).all() or not torch.isfinite(loss_pde).all():
        raise FloatingPointError("Non-finite heat conduction residual encountered.")

    return {
        "residual_dim": residual_dim,
        "residual_norm": residual_norm,
        "loss_pde": loss_pde,
        "scale_W_m3": torch.tensor(scale, dtype=t_flat.dtype, device=t_flat.device),
        "dT_dx": dT_dx,
        "dT_dy": dT_dy,
        "dT_dz": dT_dz,
        "dT_dt": dT_dt,
        "k_field": k_field,
        "flux_div": flux_div,
    }
