"""Fourier heat-flux operators and non-adiabatic fluid-wall thermal interface residuals.

Sign & Normal Convention (Canonical `solid_to_fluid` normal `n_gamma`):
- `n_gamma` points from SOLID into FLUID (`||n_gamma||_2 = 1`).
- Fourier heat flux vector is `q_vec = -k * grad(T) [W/m^2]`.
- Normal heat flux along `n_gamma`:
      q_n = q_vec . n_gamma = -k * (grad(T) . n_gamma) [W/m^2]
  * Solid side: `q_solid_n = -k_solid * (grad(T_solid) . n_gamma)` (positive = heat leaving solid into fluid).
  * Fluid side: `q_fluid_n = -k_fluid * (grad(T_fluid) . n_gamma)` (positive = heat entering fluid from solid).
  * Conservation at Gamma requires `q_fluid_n == q_solid_n`.
- Note on `normal_convention="fluid_outward_opposing"`:
  If fluid-side normals point OUTWARD from the fluid domain (`n_fluid_out = -n_gamma`),
  `orient_normals_solid_to_fluid` flips their sign to `n_gamma` so both fluxes are projected
  onto the exact same interface orientation.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch

from src.coupling.config import (
    _validate_non_negative_finite_float,
    _validate_positive_finite_float,
    validate_finite_tensor,
    validate_positive_tensor,
)
from src.coupling.interface import orient_normals_solid_to_fluid
from src.physics.transport_properties import effective_thermal_conductivity
from src.thermal.physics.material_properties import (
    ThermalMaterialConfig,
    evaluate_thermal_conductivity,
)

ScalarOrTensor = Union[float, torch.Tensor]


def compute_spatial_temperature_gradient(
    T: torch.Tensor,
    coords: torch.Tensor,
    *,
    spatial_dim: int = 3,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute spatial gradient grad_x(T) of shape (N, spatial_dim) via PyTorch autograd."""
    if spatial_dim not in (2, 3):
        raise ValueError(f"spatial_dim must be 2 or 3, got {spatial_dim!r}.")
    if not coords.requires_grad:
        raise ValueError("coords tensor must have requires_grad=True for interface heat-flux AD gradients.")
    validate_finite_tensor("coords", coords)
    if coords.ndim != 2 or coords.shape[1] < spatial_dim:
        raise ValueError(
            f"Expected coords shape (N, >= {spatial_dim}), got {tuple(coords.shape)}."
        )

    t_flat = T.reshape(-1)
    validate_finite_tensor("T", t_flat)
    if t_flat.shape[0] != coords.shape[0]:
        raise ValueError(
            f"Temperature length ({t_flat.shape[0]}) does not match coords length ({coords.shape[0]})."
        )
    if not t_flat.requires_grad:
        raise ValueError("Temperature tensor T must depend differentiably on coords for heat-flux evaluation.")

    grads = torch.autograd.grad(
        t_flat,
        coords,
        grad_outputs=torch.ones_like(t_flat),
        create_graph=create_graph,
        retain_graph=True,
        allow_unused=False,
    )[0]
    spatial_grad = grads[:, :spatial_dim]
    validate_finite_tensor("grad_T", spatial_grad)
    return spatial_grad


def _coerce_conductivity_tensor(
    value: ScalarOrTensor,
    reference: torch.Tensor,
    *,
    name: str,
    min_k: float = 1e-9,
) -> torch.Tensor:
    if isinstance(value, bool):
        raise ValueError(f"Conductivity '{name}' cannot be boolean.")
    if isinstance(value, (int, float)):
        k_val = _validate_positive_finite_float(name, float(value))
        if k_val <= min_k:
            raise ValueError(f"Conductivity '{name}={k_val}' must exceed min_k={min_k}.")
        return torch.full_like(reference, k_val)
    if isinstance(value, torch.Tensor):
        k_tensor = value.reshape(-1)
        if k_tensor.shape != reference.shape:
            raise ValueError(
                f"Conductivity '{name}' shape {tuple(k_tensor.shape)} does not match reference {tuple(reference.shape)}."
            )
        return validate_positive_tensor(name, k_tensor, min_value=min_k)
    raise TypeError(f"Conductivity '{name}' must be float or torch.Tensor, got {type(value).__name__}.")


def resolve_fluid_conductivity(
    reference: torch.Tensor,
    *,
    k_fluid: Optional[ScalarOrTensor] = None,
    mu_t: Optional[torch.Tensor] = None,
    k_lam: Optional[float] = None,
    cp: Optional[float] = None,
    pr_t: Optional[float] = None,
    min_k: float = 1e-9,
) -> torch.Tensor:
    """Resolve fluid effective thermal conductivity [W/(m*K)] strictly from explicit inputs.

    Either `k_fluid` is given directly (constant or spatially varying field), OR all four
    aerodynamic transport parameters (`mu_t`, `k_lam`, `cp`, `pr_t`) are explicitly supplied
    to reuse `src.physics.transport_properties.effective_thermal_conductivity`.
    """
    ref_flat = reference.reshape(-1)
    if k_fluid is not None:
        return _coerce_conductivity_tensor(k_fluid, ref_flat, name="k_fluid", min_k=min_k)

    if None in (mu_t, k_lam, cp, pr_t):
        raise ValueError(
            "Explicit fluid thermal conductivity is required: provide either `k_fluid` "
            "or all of (`mu_t`, `k_lam`, `cp`, `pr_t`). No missing values are fabricated."
        )
    assert mu_t is not None and k_lam is not None and cp is not None and pr_t is not None
    k_lam_f = _validate_positive_finite_float("k_lam", float(k_lam))
    cp_f = _validate_positive_finite_float("cp", float(cp))
    pr_t_f = _validate_positive_finite_float("pr_t", float(pr_t))
    mu_t_flat = mu_t.reshape(-1)
    if mu_t_flat.shape != ref_flat.shape:
        raise ValueError(f"mu_t shape {tuple(mu_t_flat.shape)} must match interface count {tuple(ref_flat.shape)}.")
    validate_finite_tensor("mu_t", mu_t_flat)
    if torch.any(mu_t_flat < 0.0):
        raise ValueError("Turbulent eddy viscosity mu_t must be >= 0.")
    k_eff = effective_thermal_conductivity(mu_t_flat, k_lam=k_lam_f, cp=cp_f, pr_t=pr_t_f)
    return validate_positive_tensor("k_eff", k_eff, min_value=min_k)


def resolve_solid_conductivity(
    coords: torch.Tensor,
    T_solid: torch.Tensor,
    *,
    k_solid: Optional[ScalarOrTensor] = None,
    material: Optional[ThermalMaterialConfig] = None,
    min_k: float = 1e-9,
) -> torch.Tensor:
    """Resolve solid thermal conductivity [W/(m*K)] strictly from explicit inputs or `ThermalMaterialConfig`."""
    t_flat = T_solid.reshape(-1)
    if k_solid is not None:
        return _coerce_conductivity_tensor(k_solid, t_flat, name="k_solid", min_k=min_k)
    if material is None:
        raise ValueError(
            "Explicit solid thermal conductivity is required: provide either `k_solid` or `material` "
            "(ThermalMaterialConfig). Real turbine alloy properties are never guessed."
        )
    coords_4d = (
        coords
        if coords.shape[1] == 4
        else torch.cat([coords, torch.zeros((coords.shape[0], 4 - coords.shape[1]), dtype=coords.dtype, device=coords.device)], dim=1)
    )
    k_eval = evaluate_thermal_conductivity(coords_4d, t_flat, material)
    return validate_positive_tensor("k_solid", k_eval, min_value=min_k)


def compute_normal_heat_flux(
    T: torch.Tensor,
    coords: torch.Tensor,
    normals: torch.Tensor,
    k_field: torch.Tensor,
    *,
    spatial_dim: int = 3,
    normal_convention: str = "solid_to_fluid",
    unit_tol: float = 1e-6,
    min_temperature_K: float = 1e-6,
    min_conductivity_W_mK: float = 1e-9,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute Fourier flux vector `q_vec = -k * grad(T)` and normal projection `q_n = q_vec . n_gamma`."""
    t_flat = validate_positive_tensor("T", T.reshape(-1), min_value=min_temperature_K)
    n_gamma = orient_normals_solid_to_fluid(
        normals, normal_convention=normal_convention, spatial_dim=spatial_dim, tol=unit_tol
    )
    if n_gamma.shape[0] != t_flat.shape[0]:
        raise ValueError(f"Normals count ({n_gamma.shape[0]}) does not match T count ({t_flat.shape[0]}).")

    k_valid = validate_positive_tensor("k_field", k_field.reshape(-1), min_value=min_conductivity_W_mK)
    if k_valid.shape != t_flat.shape:
        raise ValueError(f"k_field shape {tuple(k_valid.shape)} does not match T {tuple(t_flat.shape)}.")

    grad_T = compute_spatial_temperature_gradient(
        t_flat, coords, spatial_dim=spatial_dim, create_graph=create_graph
    )
    flux_vector = -k_valid[:, None] * grad_T
    dT_dn = torch.sum(grad_T * n_gamma, dim=-1)
    q_normal = -k_valid * dT_dn
    validate_finite_tensor("q_normal", q_normal)
    return {
        "q_normal_W_m2": q_normal,
        "flux_vector_W_m2": flux_vector,
        "grad_T_K_m": grad_T,
        "dT_dn_K_m": dT_dn,
        "k_field_W_mK": k_valid,
        "normals_solid_to_fluid": n_gamma,
    }


def non_adiabatic_fluid_wall_residual(
    T_fluid: torch.Tensor,
    coords_fluid: torch.Tensor,
    normals: torch.Tensor,
    *,
    spatial_dim: int = 3,
    normal_convention: str = "solid_to_fluid",
    k_fluid: Optional[ScalarOrTensor] = None,
    mu_t: Optional[torch.Tensor] = None,
    k_lam: Optional[float] = None,
    cp: Optional[float] = None,
    pr_t: Optional[float] = None,
    q_target_W_m2: Optional[ScalarOrTensor] = None,
    h_conv_W_m2K: Optional[float] = None,
    T_conv_ref_K: Optional[ScalarOrTensor] = None,
    q_ref_W_m2: float = 1000.0,
    unit_tol: float = 1e-6,
    min_temperature_K: float = 1e-6,
    min_conductivity_W_mK: float = 1e-9,
    create_graph: bool = True,
) -> Dict[str, torch.Tensor]:
    """Evaluate non-adiabatic fluid-wall heat-transfer boundary condition on Gamma.

    Supports exactly two explicitly configured non-adiabatic modes:
    1. Prescribed or solid-coupled normal heat flux `q_target_W_m2` (along `n_gamma`):
           R_wall = (-k_eff * grad(T_f) . n_gamma) - q_target_W_m2 = 0
    2. Convective fluid-wall transfer with explicit `h_conv_W_m2K >= 0` and `T_conv_ref_K > 0`:
           R_wall = (-k_eff * grad(T_f) . n_gamma) - h_conv * (T_f - T_conv_ref_K) = 0
       (Along canonical solid->fluid normal `n_gamma`: when wall `T_f > T_conv_ref_K`, heat flows
        from solid into cooler fluid -> q_n > 0; when `T_conv_ref_K > T_f`, heat flows from hotter
        fluid into cooler solid -> q_n < 0.)
    """
    q_scale = _validate_positive_finite_float("q_ref_W_m2", q_ref_W_m2)
    t_flat = validate_positive_tensor("T_fluid", T_fluid.reshape(-1), min_value=min_temperature_K)
    k_eff = resolve_fluid_conductivity(
        t_flat,
        k_fluid=k_fluid,
        mu_t=mu_t,
        k_lam=k_lam,
        cp=cp,
        pr_t=pr_t,
        min_k=min_conductivity_W_mK,
    )
    fluid_flux = compute_normal_heat_flux(
        t_flat,
        coords_fluid,
        normals,
        k_eff,
        spatial_dim=spatial_dim,
        normal_convention=normal_convention,
        unit_tol=unit_tol,
        min_temperature_K=min_temperature_K,
        min_conductivity_W_mK=min_conductivity_W_mK,
        create_graph=create_graph,
    )
    q_fluid_n = fluid_flux["q_normal_W_m2"]

    has_flux_target = q_target_W_m2 is not None
    has_conv_target = h_conv_W_m2K is not None or T_conv_ref_K is not None
    if has_flux_target and has_conv_target:
        raise ValueError("Specify either `q_target_W_m2` OR (`h_conv_W_m2`, `T_conv_ref_K`), not both.")
    if not has_flux_target and not has_conv_target:
        raise ValueError(
            "Non-adiabatic fluid-wall BC requires explicit physical target inputs: "
            "provide `q_target_W_m2` or both `h_conv_W_m2` and `T_conv_ref_K`."
        )

    if has_flux_target:
        if isinstance(q_target_W_m2, bool):
            raise ValueError("q_target_W_m2 cannot be boolean.")
        if isinstance(q_target_W_m2, (int, float)):
            if not torch.isfinite(torch.tensor(float(q_target_W_m2))):
                raise ValueError("q_target_W_m2 must be finite.")
            q_target = torch.full_like(q_fluid_n, float(q_target_W_m2))
        elif isinstance(q_target_W_m2, torch.Tensor):
            q_target = validate_finite_tensor("q_target_W_m2", q_target_W_m2.reshape(-1))
            if q_target.shape != q_fluid_n.shape:
                raise ValueError(
                    f"q_target_W_m2 shape {tuple(q_target.shape)} must match fluid points {tuple(q_fluid_n.shape)}."
                )
        else:
            raise TypeError(f"Unsupported type for q_target_W_m2: {type(q_target_W_m2).__name__}.")
        mode = "prescribed_or_coupled_flux"
    else:
        if h_conv_W_m2K is None or T_conv_ref_K is None:
            raise ValueError("Convective non-adiabatic BC requires both `h_conv_W_m2K` and `T_conv_ref_K`.")
        h_val = _validate_non_negative_finite_float("h_conv_W_m2K", h_conv_W_m2K)
        if isinstance(T_conv_ref_K, (int, float)) and not isinstance(T_conv_ref_K, bool):
            t_ref_val = _validate_positive_finite_float("T_conv_ref_K", float(T_conv_ref_K))
            if t_ref_val <= min_temperature_K:
                raise ValueError("T_conv_ref_K must exceed min_temperature_K.")
            t_ref = torch.full_like(t_flat, t_ref_val)
        elif isinstance(T_conv_ref_K, torch.Tensor):
            t_ref = validate_positive_tensor("T_conv_ref_K", T_conv_ref_K.reshape(-1), min_value=min_temperature_K)
            if t_ref.shape != t_flat.shape:
                raise ValueError("T_conv_ref_K shape mismatch.")
        else:
            raise TypeError("T_conv_ref_K must be float or torch.Tensor.")
        q_target = h_val * (t_flat - t_ref)
        mode = "convective_robin"

    residual_W_m2 = q_fluid_n - q_target
    residual_norm = residual_W_m2 / q_scale
    loss = torch.mean(residual_norm * residual_norm)
    return {
        "mode": mode,
        "q_fluid_normal_W_m2": q_fluid_n,
        "q_target_normal_W_m2": q_target,
        "residual_W_m2": residual_W_m2,
        "residual_norm": residual_norm,
        "loss_fluid_wall_non_adiabatic": loss,
        "k_eff_W_mK": k_eff,
    }
