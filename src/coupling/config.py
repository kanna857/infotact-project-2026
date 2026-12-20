"""Configuration, physical scales, and strict validation helpers for AeroTwin M5 coupling.

Normal & Sign Convention:
- Canonical interface unit normal `n_gamma` points from SOLID into FLUID (`solid_to_fluid`).
- Fourier heat flux vector is `q_vec = -k * grad(T) [W/m^2]`.
- Normal heat flux leaving solid / entering fluid along `n_gamma` is `q_n = q_vec . n_gamma = -k * (grad(T) . n_gamma)`.
- Conservation requires `T_fluid|_Gamma = T_solid|_Gamma` and `q_fluid . n_gamma = q_solid . n_gamma`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import torch

CouplingStage = Literal["UNCOUPLED_STAGE_A", "ONE_WAY_STAGE_B", "TWO_WAY_CHT_STAGE_C"]
NormalConvention = Literal["solid_to_fluid", "fluid_outward_opposing"]

VALID_COUPLED_STAGES = ("UNCOUPLED_STAGE_A", "ONE_WAY_STAGE_B", "TWO_WAY_CHT_STAGE_C")
VALID_NORMAL_CONVENTIONS = ("solid_to_fluid", "fluid_outward_opposing")


def _validate_positive_finite_float(name: str, value: float) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Coupling parameter '{name}' must be a finite positive float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Coupling parameter '{name}={value!r}' must be finite and > 0.")
    return val


def _validate_non_negative_finite_float(name: str, value: float) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Coupling parameter '{name}' must be a finite non-negative float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Coupling parameter '{name}={value!r}' must be finite and >= 0.")
    return val


def validate_finite_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """Validate that an input tensor is non-empty and strictly finite (no NaN/Inf)."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for '{name}', got {type(tensor).__name__}.")
    if tensor.numel() == 0:
        raise ValueError(f"Coupling tensor '{name}' must not be empty.")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite (NaN or Inf) values encountered in coupling tensor '{name}'.")
    return tensor


def validate_positive_tensor(name: str, tensor: torch.Tensor, *, min_value: float = 0.0) -> torch.Tensor:
    """Validate that a tensor is finite and strictly greater than `min_value`."""
    validate_finite_tensor(name, tensor)
    if torch.any(tensor <= float(min_value)):
        min_found = float(torch.min(tensor).detach().cpu().item())
        raise ValueError(
            f"Coupling tensor '{name}' must be strictly > {min_value}; found min={min_found:.6e}."
        )
    return tensor


@dataclass(frozen=True)
class CouplingScalesConfig:
    """Reference dimensional scales and geometric tolerances for interface residual normalization."""

    delta_T_ref_K: float = 10.0
    q_ref_W_m2: float = 1000.0
    length_scale_m: float = 1.0
    normal_unit_tol: float = 1e-6
    opposing_dot_max: float = -0.95
    min_conductivity_W_mK: float = 1e-9
    min_temperature_K: float = 1e-6

    def __post_init__(self) -> None:
        _validate_positive_finite_float("delta_T_ref_K", self.delta_T_ref_K)
        _validate_positive_finite_float("q_ref_W_m2", self.q_ref_W_m2)
        _validate_positive_finite_float("length_scale_m", self.length_scale_m)
        _validate_positive_finite_float("normal_unit_tol", self.normal_unit_tol)
        _validate_positive_finite_float("min_conductivity_W_mK", self.min_conductivity_W_mK)
        _validate_positive_finite_float("min_temperature_K", self.min_temperature_K)
        if self.opposing_dot_max is None or isinstance(self.opposing_dot_max, bool):
            raise ValueError("opposing_dot_max must be a finite float in [-1.0, 0.0).")
        dot_val = float(self.opposing_dot_max)
        if not math.isfinite(dot_val) or dot_val >= 0.0 or dot_val < -1.0:
            raise ValueError(f"opposing_dot_max must lie in [-1.0, 0.0), got {self.opposing_dot_max!r}.")


@dataclass(frozen=True)
class CouplingLossWeights:
    """Configurable scalar weights for interface continuity and non-adiabatic fluid-wall terms."""

    temperature: float = 1.0
    heat_flux: float = 1.0
    fluid_wall_non_adiabatic: float = 1.0

    def __post_init__(self) -> None:
        for name, val in asdict(self).items():
            _validate_non_negative_finite_float(name, val)


@dataclass(frozen=True)
class CouplingConfig:
    """Top-level configuration for AeroTwin M5 aero-thermal interface coupling."""

    stage: CouplingStage = "ONE_WAY_STAGE_B"
    normal_convention: NormalConvention = "solid_to_fluid"
    spatial_dim: int = 3
    dtype: str = "float64"
    scales: CouplingScalesConfig = CouplingScalesConfig()
    weights: CouplingLossWeights = CouplingLossWeights()
    coupling_status: str = "FOUNDATION_VERIFIED_REAL_CASE_PENDING"

    def __post_init__(self) -> None:
        if self.stage not in VALID_COUPLED_STAGES:
            raise ValueError(f"Unsupported coupling stage {self.stage!r}; choose from {VALID_COUPLED_STAGES}.")
        if self.normal_convention not in VALID_NORMAL_CONVENTIONS:
            raise ValueError(
                f"Unsupported normal_convention {self.normal_convention!r}; choose from {VALID_NORMAL_CONVENTIONS}."
            )
        if self.spatial_dim not in (2, 3):
            raise ValueError(f"spatial_dim must be 2 or 3, got {self.spatial_dim!r}.")
        if self.dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', got {self.dtype!r}.")

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32
