"""Unified fluid-solid interface coupling residuals (Stage B / Stage C foundations)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from src.coupling.config import (
    CouplingConfig,
    _validate_positive_finite_float,
    validate_finite_tensor,
)
from src.coupling.heat_flux import (
    ScalarOrTensor,
    compute_normal_heat_flux,
    non_adiabatic_fluid_wall_residual,
    resolve_fluid_conductivity,
    resolve_solid_conductivity,
)
from src.coupling.temperature_continuity import temperature_continuity_residual
from src.thermal.physics.material_properties import ThermalMaterialConfig


def heat_flux_continuity_residual(
    q_fluid_n: torch.Tensor,
    q_solid_n: torch.Tensor,
    *,
    q_ref_W_m2: float = 1000.0,
) -> Dict[str, torch.Tensor]:
    """Compute interface heat-flux conservation residual along canonical solid->fluid normal.

    R_q [W/m^2] = q_fluid . n_gamma - q_solid . n_gamma
    R_q_norm [-] = R_q / q_ref_W_m2
    """
    q_scale = _validate_positive_finite_float("q_ref_W_m2", q_ref_W_m2)
    qf = validate_finite_tensor("q_fluid_n", q_fluid_n.reshape(-1))
    qs = validate_finite_tensor("q_solid_n", q_solid_n.reshape(-1))
    if qf.shape != qs.shape:
        raise ValueError(
            f"Interface heat-flux shape mismatch: q_fluid_n={tuple(qf.shape)}, q_solid_n={tuple(qs.shape)}."
        )

    residual_W_m2 = qf - qs
    residual_norm = residual_W_m2 / q_scale
    abs_err = torch.abs(residual_W_m2)
    return {
        "q_fluid_normal_W_m2": qf,
        "q_solid_normal_W_m2": qs,
        "residual_W_m2": residual_W_m2,
        "residual_norm": residual_norm,
        "conservation_error_W_m2": abs_err,
        "loss_heat_flux": torch.mean(residual_norm * residual_norm),
        "mae_W_m2": torch.mean(abs_err),
        "max_abs_W_m2": torch.max(abs_err),
        "rmse_W_m2": torch.sqrt(torch.mean(residual_W_m2 * residual_W_m2)),
    }


def compute_interface_coupling_residuals(
    *,
    T_fluid: torch.Tensor,
    T_solid: torch.Tensor,
    coords_fluid: Optional[torch.Tensor] = None,
    coords_solid: Optional[torch.Tensor] = None,
    interface_normals: Optional[torch.Tensor] = None,
    fluid_normals: Optional[torch.Tensor] = None,
    solid_normals: Optional[torch.Tensor] = None,
    q_fluid_n: Optional[torch.Tensor] = None,
    q_solid_n: Optional[torch.Tensor] = None,
    k_fluid: Optional[ScalarOrTensor] = None,
    mu_t: Optional[torch.Tensor] = None,
    k_lam: Optional[float] = None,
    cp: Optional[float] = None,
    pr_t: Optional[float] = None,
    k_solid: Optional[ScalarOrTensor] = None,
    solid_material: Optional[ThermalMaterialConfig] = None,
    include_non_adiabatic_fluid_wall: bool = False,
    h_conv_W_m2K: Optional[float] = None,
    T_conv_ref_K: Optional[ScalarOrTensor] = None,
    config: CouplingConfig = CouplingConfig(),
    create_graph: bool = True,
) -> Dict[str, Any]:
    """Evaluate complete temperature + heat-flux continuity residuals on interface Gamma.

    Supports either:
    1. Autograd field evaluation on `(T_fluid, coords_fluid)` and `(T_solid, coords_solid)`
       with explicit conductivities and verified interface normals; OR
    2. Pre-evaluated normal heat fluxes `(q_fluid_n, q_solid_n)` when callers provide fluxes directly.

    Normal orientation handling:
    - Provide `interface_normals` using `config.normal_convention` (`solid_to_fluid` or
      `fluid_outward_opposing`), OR provide separate `fluid_normals` (`fluid_outward_opposing`)
      and `solid_normals` (`solid_to_fluid`), which are cross-checked for anti-parallel alignment.
    """
    scales = config.scales
    temp_out = temperature_continuity_residual(
        T_fluid,
        T_solid,
        delta_T_ref_K=scales.delta_T_ref_K,
        min_temperature_K=scales.min_temperature_K,
    )

    if q_fluid_n is not None and q_solid_n is not None:
        flux_out = heat_flux_continuity_residual(
            q_fluid_n,
            q_solid_n,
            q_ref_W_m2=scales.q_ref_W_m2,
        )
        canonical_normals = interface_normals
        fluid_flux_details: Optional[Dict[str, torch.Tensor]] = None
        solid_flux_details: Optional[Dict[str, torch.Tensor]] = None
    else:
        if coords_fluid is None or coords_solid is None:
            raise ValueError(
                "coords_fluid and coords_solid are required to compute AD interface heat fluxes "
                "when q_fluid_n and q_solid_n are not directly supplied."
            )

        if fluid_normals is not None and solid_normals is not None:
            from src.coupling.interface import verify_opposing_normals

            align = verify_opposing_normals(
                fluid_normals,
                solid_normals,
                spatial_dim=config.spatial_dim,
                unit_tol=scales.normal_unit_tol,
                opposing_dot_max=scales.opposing_dot_max,
            )
            n_gamma = align["canonical_solid_to_fluid_normals"]
            n_conv_for_both = "solid_to_fluid"
        elif interface_normals is not None:
            n_gamma = interface_normals
            n_conv_for_both = config.normal_convention
        else:
            raise ValueError(
                "Provide `interface_normals` (or both `fluid_normals` and `solid_normals`) "
                "for interface heat-flux continuity."
            )

        k_eff = resolve_fluid_conductivity(
            T_fluid,
            k_fluid=k_fluid,
            mu_t=mu_t,
            k_lam=k_lam,
            cp=cp,
            pr_t=pr_t,
            min_k=scales.min_conductivity_W_mK,
        )
        k_sol = resolve_solid_conductivity(
            coords_solid,
            T_solid,
            k_solid=k_solid,
            material=solid_material,
            min_k=scales.min_conductivity_W_mK,
        )

        fluid_flux_details = compute_normal_heat_flux(
            T_fluid,
            coords_fluid,
            n_gamma,
            k_eff,
            spatial_dim=config.spatial_dim,
            normal_convention=n_conv_for_both,
            unit_tol=scales.normal_unit_tol,
            min_temperature_K=scales.min_temperature_K,
            min_conductivity_W_mK=scales.min_conductivity_W_mK,
            create_graph=create_graph,
        )
        solid_flux_details = compute_normal_heat_flux(
            T_solid,
            coords_solid,
            n_gamma,
            k_sol,
            spatial_dim=config.spatial_dim,
            normal_convention=n_conv_for_both,
            unit_tol=scales.normal_unit_tol,
            min_temperature_K=scales.min_temperature_K,
            min_conductivity_W_mK=scales.min_conductivity_W_mK,
            create_graph=create_graph,
        )
        canonical_normals = fluid_flux_details["normals_solid_to_fluid"]
        flux_out = heat_flux_continuity_residual(
            fluid_flux_details["q_normal_W_m2"],
            solid_flux_details["q_normal_W_m2"],
            q_ref_W_m2=scales.q_ref_W_m2,
        )

    non_adiabatic_out: Optional[Dict[str, torch.Tensor]] = None
    if include_non_adiabatic_fluid_wall:
        if coords_fluid is None or canonical_normals is None:
            raise ValueError(
                "Non-adiabatic fluid-wall evaluation requires `coords_fluid` and verified normals."
            )
        if h_conv_W_m2K is not None or T_conv_ref_K is not None:
            non_adiabatic_out = non_adiabatic_fluid_wall_residual(
                T_fluid,
                coords_fluid,
                canonical_normals,
                spatial_dim=config.spatial_dim,
                normal_convention="solid_to_fluid",
                k_fluid=k_fluid,
                mu_t=mu_t,
                k_lam=k_lam,
                cp=cp,
                pr_t=pr_t,
                h_conv_W_m2K=h_conv_W_m2K,
                T_conv_ref_K=T_conv_ref_K,
                q_ref_W_m2=scales.q_ref_W_m2,
                unit_tol=scales.normal_unit_tol,
                min_temperature_K=scales.min_temperature_K,
                min_conductivity_W_mK=scales.min_conductivity_W_mK,
                create_graph=create_graph,
            )
        else:
            non_adiabatic_out = non_adiabatic_fluid_wall_residual(
                T_fluid,
                coords_fluid,
                canonical_normals,
                spatial_dim=config.spatial_dim,
                normal_convention="solid_to_fluid",
                k_fluid=k_fluid,
                mu_t=mu_t,
                k_lam=k_lam,
                cp=cp,
                pr_t=pr_t,
                q_target_W_m2=flux_out["q_solid_normal_W_m2"],
                q_ref_W_m2=scales.q_ref_W_m2,
                unit_tol=scales.normal_unit_tol,
                min_temperature_K=scales.min_temperature_K,
                min_conductivity_W_mK=scales.min_conductivity_W_mK,
                create_graph=create_graph,
            )

    return {
        "stage": config.stage,
        "coupling_status": config.coupling_status,
        "temperature_continuity": temp_out,
        "heat_flux_continuity": flux_out,
        "fluid_flux_details": fluid_flux_details,
        "solid_flux_details": solid_flux_details,
        "non_adiabatic_fluid_wall": non_adiabatic_out,
    }
