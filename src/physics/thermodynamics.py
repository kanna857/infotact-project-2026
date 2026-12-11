"""Ideal-gas thermodynamics, enthalpy, local Mach, and smooth positivity guards."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions


def _require_positive(tensor: torch.Tensor, name: str) -> None:
    if torch.any(tensor <= 0):
        raise ValueError(f"{name} must be strictly positive; got min={float(tensor.min()):.3e}")


def ideal_gas_pressure(
    rho: torch.Tensor,
    T: torch.Tensor,
    r_gas: float = BASELINE_NACA0012.r_gas,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute static pressure p = rho * R * T in Pa."""
    if validate_positive:
        _require_positive(rho, "rho")
        _require_positive(T, "T")
    return rho * r_gas * T


def ideal_gas_density(
    p: torch.Tensor,
    T: torch.Tensor,
    r_gas: float = BASELINE_NACA0012.r_gas,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute density rho = p / (R * T) in kg/m^3."""
    if validate_positive:
        _require_positive(p, "p")
        _require_positive(T, "T")
    return p / (r_gas * T)


def ideal_gas_density_nondim(
    p_abs_star: torch.Tensor,
    T_star: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute dimensionless density rho* = gamma * M_inf^2 * p_abs* / T*."""
    if validate_positive:
        _require_positive(p_abs_star, "p_abs_star")
        _require_positive(T_star, "T_star")
    return (ref.gamma_thermo * (ref.mach_inf ** 2)) * (p_abs_star / T_star)


def ideal_gas_density_from_gauge_nondim(
    p_prime_star: torch.Tensor,
    T_star: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute dimensionless density rho* = (1 + gamma * M_inf^2 * p'*) / T*."""
    p_abs_factor = 1.0 + ref.gamma_thermo * (ref.mach_inf ** 2) * p_prime_star
    if validate_positive:
        _require_positive(p_abs_factor, "1 + gamma * M_inf^2 * p_prime_star")
        _require_positive(T_star, "T_star")
    return p_abs_factor / T_star


def speed_of_sound(
    T: torch.Tensor,
    gamma: float = BASELINE_NACA0012.gamma_thermo,
    r_gas: float = BASELINE_NACA0012.r_gas,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute local speed of sound a = sqrt(gamma * R * T) in m/s."""
    if validate_positive:
        _require_positive(T, "T")
    return torch.sqrt(gamma * r_gas * T)


def local_mach(
    u: torch.Tensor,
    v: torch.Tensor,
    T: torch.Tensor,
    gamma: float = BASELINE_NACA0012.gamma_thermo,
    r_gas: float = BASELINE_NACA0012.r_gas,
    validate_positive: bool = True,
) -> torch.Tensor:
    """Compute local Mach number |u| / sqrt(gamma * R * T)."""
    a = speed_of_sound(T, gamma=gamma, r_gas=r_gas, validate_positive=validate_positive)
    return torch.sqrt(u ** 2 + v ** 2) / a


def static_enthalpy(
    T: torch.Tensor, cp: float = BASELINE_NACA0012.cp
) -> torch.Tensor:
    """Compute calorically perfect static enthalpy h = c_p * T in J/kg."""
    return cp * T


def total_enthalpy(
    u: torch.Tensor,
    v: torch.Tensor,
    T: torch.Tensor,
    cp: float = BASELINE_NACA0012.cp,
) -> torch.Tensor:
    """Compute specific total enthalpy H = c_p * T + 0.5 * (u^2 + v^2) in J/kg."""
    return cp * T + 0.5 * (u ** 2 + v ** 2)


def total_enthalpy_nondim(
    u_star: torch.Tensor,
    v_star: torch.Tensor,
    T_star: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> torch.Tensor:
    """Compute dimensionless total enthalpy H* = H / (c_p T_inf) = T* + 0.5 Ec (u*^2 + v*^2)."""
    return T_star + 0.5 * ref.eckert * (u_star ** 2 + v_star ** 2)


def smooth_positive_floor(
    raw: torch.Tensor, floor: float, beta: float = 1.0
) -> torch.Tensor:
    """C-infinity smooth lower-bounded transform: floor + softplus(raw - floor)."""
    return floor + F.softplus(raw - floor, beta=beta)
