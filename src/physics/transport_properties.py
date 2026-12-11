"""Viscous and thermal transport properties verified against Fluent .cas/.dat."""

from __future__ import annotations

import torch

from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions

SUTHERLAND_MU0: float = 1.716e-5
SUTHERLAND_T0: float = 273.11
SUTHERLAND_S: float = 110.56


def sutherland_viscosity(
    T: torch.Tensor,
    mu0: float = SUTHERLAND_MU0,
    T0: float = SUTHERLAND_T0,
    sutherland_const: float = SUTHERLAND_S,
) -> torch.Tensor:
    """Compute dynamic viscosity [Pa*s] via Fluent's 3-coefficient Sutherland law."""
    if torch.any(T <= 0):
        raise ValueError(f"Temperature must be strictly positive; got min={float(T.min()):.3e}")
    ratio = T / T0
    return mu0 * (ratio ** 1.5) * ((T0 + sutherland_const) / (T + sutherland_const))


def sutherland_viscosity_nondim(
    T_star: torch.Tensor, ref: ReferenceConditions = BASELINE_NACA0012
) -> torch.Tensor:
    """Compute dimensionless laminar viscosity mu_lam / mu_ref from T* = T / T_inf."""
    return sutherland_viscosity(T_star * ref.t_inf) / ref.mu_ref


def effective_viscosity(
    mu_lam: torch.Tensor, mu_t: torch.Tensor
) -> torch.Tensor:
    """Effective dynamic viscosity mu_eff = mu_lam + mu_t [Pa*s or nondim]."""
    return mu_lam + mu_t


def effective_thermal_conductivity(
    mu_t: torch.Tensor,
    k_lam: float = BASELINE_NACA0012.k_lam,
    cp: float = BASELINE_NACA0012.cp,
    pr_t: float = BASELINE_NACA0012.pr_t,
) -> torch.Tensor:
    """Effective thermal conductivity k_eff = k_lam + c_p * mu_t / Pr_t [W/(m*K)].

    Uses verified Fluent constant k_lam = 0.0242 W/(m*K) and Pr_t = 0.85.
    """
    return k_lam + (cp / pr_t) * mu_t


def effective_conductivity_nondim_coeff(
    mu_t_star: torch.Tensor, ref: ReferenceConditions = BASELINE_NACA0012
) -> torch.Tensor:
    """Dimensionless thermal diffusion coefficient (1/Pr_ref + mu_t* / Pr_t) / Re_c."""
    return ((1.0 / ref.pr_ref) + (mu_t_star / ref.pr_t)) / ref.re_c
