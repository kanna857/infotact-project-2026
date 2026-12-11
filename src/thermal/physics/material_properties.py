"""Explicit, validated solid thermal material properties configuration.

Strict provenance rules:
- Never fabricate actual turbine alloy properties (e.g., nickel superalloys).
- Reject missing, None, NaN, Inf, or non-positive physical constants.
- Clearly distinguish synthetic analytical benchmark parameters from physical material datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, Optional

import torch


ConductivityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ThermalMaterialConfig:
    """Explicitly specified solid material properties for 3D transient heat conduction."""

    material_name: str
    rho_s: float  # Solid density [kg/m^3]
    cp_s: float  # Solid specific heat capacity [J/(kg*K)]
    k_s: float  # Reference/constant thermal conductivity [W/(m*K)]
    q_vol: float  # Volumetric heat generation Q [W/m^3]
    source: str
    is_synthetic: bool
    validation_status: str
    k_temp_coeff: float = 0.0  # Optional linear thermal conductivity slope d(k)/dT [W/(m*K^2)]
    k_ref_T_K: float = 300.0
    k_min_W_mK: float = 1e-6
    custom_k_fn: Optional[ConductivityFn] = None
    units: Dict[str, str] = field(
        default_factory=lambda: {
            "rho_s": "kg/m^3",
            "cp_s": "J/(kg*K)",
            "k_s": "W/(m*K)",
            "q_vol": "W/m^3",
            "T": "K",
            "x_y_z": "m",
            "t": "s",
        }
    )

    def __post_init__(self) -> None:
        if not isinstance(self.material_name, str) or not self.material_name.strip():
            raise ValueError("material_name must be a non-empty string.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must explicitly document parameter provenance.")
        if not isinstance(self.validation_status, str) or not self.validation_status.strip():
            raise ValueError("validation_status must be explicitly documented.")

        for field_name, val in (("rho_s", self.rho_s), ("cp_s", self.cp_s), ("k_s", self.k_s)):
            if val is None or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(
                    f"Invalid or missing physical material parameter '{field_name}={val!r}': "
                    "must be a finite strictly positive float (never guessed)."
                )
        for field_name, val in (("q_vol", self.q_vol), ("k_temp_coeff", self.k_temp_coeff), ("k_ref_T_K", self.k_ref_T_K)):
            if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"Invalid material parameter '{field_name}={val!r}': must be finite.")
        if self.k_min_W_mK <= 0.0 or not math.isfinite(self.k_min_W_mK):
            raise ValueError("k_min_W_mK must be finite and > 0.")

    @property
    def thermal_diffusivity(self) -> float:
        """Constant-property thermal diffusivity alpha = k_s / (rho_s * cp_s) [m^2/s]."""
        return float(self.k_s / (self.rho_s * self.cp_s))


def synthetic_benchmark_material(
    *,
    rho_s: float = 2.0,
    cp_s: float = 0.5,
    k_s: float = 0.1,
    q_vol: float = 0.0,
    k_temp_coeff: float = 0.0,
    custom_k_fn: Optional[ConductivityFn] = None,
    name: str = "Synthetic_Analytical_Solid_Benchmark",
) -> ThermalMaterialConfig:
    """Construct explicitly labeled synthetic parameters for analytical PDE verification."""
    return ThermalMaterialConfig(
        material_name=name,
        rho_s=rho_s,
        cp_s=cp_s,
        k_s=k_s,
        q_vol=q_vol,
        k_temp_coeff=k_temp_coeff,
        custom_k_fn=custom_k_fn,
        source="Synthetic analytical benchmark constants selected for mathematical verification (NOT turbine alloy data).",
        is_synthetic=True,
        validation_status="SYNTHETIC_MATHEMATICAL_BENCHMARK_ONLY",
    )


def evaluate_thermal_conductivity(
    coords_xyzt: torch.Tensor,
    T: torch.Tensor,
    material: ThermalMaterialConfig,
) -> torch.Tensor:
    """Evaluate k_s(x, y, z, T) cleanly inside the PyTorch autograd graph with positivity checks."""
    T_flat = T.reshape(-1)
    if material.custom_k_fn is not None:
        k = material.custom_k_fn(coords_xyzt, T_flat).reshape(-1)
    elif material.k_temp_coeff != 0.0:
        k = material.k_s + material.k_temp_coeff * (T_flat - material.k_ref_T_K)
    else:
        k = torch.full_like(T_flat, float(material.k_s))

    if not torch.isfinite(k).all():
        raise FloatingPointError("Non-finite thermal conductivity encountered.")
    if torch.any(k <= material.k_min_W_mK):
        raise ValueError(
            f"Thermal conductivity dropped below physical minimum {material.k_min_W_mK} W/(m*K)."
        )
    return k
