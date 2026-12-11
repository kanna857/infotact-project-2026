"""Configuration dataclasses and reproducible seeding for M2 3D transient thermal PINN.

Strictly decoupled from the aerodynamic Stage 1 modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any, Dict, Literal

import numpy as np
import torch


DEEPXDE_AVAILABLE: bool = False
DEEPXDE_STATUS: str = "PENDING_NOT_INSTALLED"
try:  # pragma: no cover - verified unavailable on current Python 3.14 host
    import deepxde as _deepxde  # type: ignore  # noqa: F401

    DEEPXDE_AVAILABLE = True
    DEEPXDE_STATUS = f"INSTALLED_{getattr(_deepxde, '__version__', 'unknown')}"
except ModuleNotFoundError:
    DEEPXDE_AVAILABLE = False
    DEEPXDE_STATUS = "PENDING_NOT_INSTALLED"


def set_thermal_seed(seed: int = 42, *, deterministic: bool = True, warn_only: bool = True) -> Dict[str, Any]:
    """Set deterministic seeds for standalone thermal PINN computations."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=bool(warn_only))
    return {
        "seed": int(seed),
        "deterministic": bool(deterministic),
        "cuda_available": bool(torch.cuda.is_available()),
        "deepxde_available": DEEPXDE_AVAILABLE,
        "deepxde_status": DEEPXDE_STATUS,
    }


@dataclass(frozen=True)
class ThermalDomainConfig:
    """Normalized/rectangular 3D spatial + transient time domain specification."""

    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    z_min: float = 0.0
    z_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0
    T_ref_K: float = 300.0
    delta_T_ref_K: float = 10.0

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min or self.z_max <= self.z_min:
            raise ValueError("Spatial domain upper bounds must strictly exceed lower bounds.")
        if self.t_max <= self.t_min:
            raise ValueError("Time upper bound t_max must strictly exceed t_min.")
        if self.T_ref_K <= 0.0 or self.delta_T_ref_K <= 0.0:
            raise ValueError("T_ref_K and delta_T_ref_K must be strictly positive.")

    @property
    def lx(self) -> float:
        return self.x_max - self.x_min

    @property
    def ly(self) -> float:
        return self.y_max - self.y_min

    @property
    def lz(self) -> float:
        return self.z_max - self.z_min

    @property
    def length_scale_m(self) -> float:
        return float(min(self.lx, self.ly, self.lz))

    @property
    def time_scale_s(self) -> float:
        return float(self.t_max - self.t_min)


@dataclass(frozen=True)
class ThermalLossWeights:
    """Separate configurable weights for PDE, IC, and boundary-condition losses."""

    pde: float = 1.0
    initial: float = 1.0
    dirichlet: float = 1.0
    neumann: float = 1.0
    robin: float = 1.0

    def __post_init__(self) -> None:
        for name, val in asdict(self).items():
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Loss weight '{name}' must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class ThermalModelConfig:
    """Standalone neural architecture configuration for 3D transient thermal PINN."""

    hidden_width: int = 64
    hidden_depth: int = 4
    activation: Literal["tanh", "silu", "gelu"] = "tanh"
    dtype: Literal["float64", "float32"] = "float64"
    seed: int = 42
    output_scale_K: float = 1.0
    t_min_positive_K: float = 1.0
    enforce_positivity: bool = True

    def __post_init__(self) -> None:
        if self.hidden_width < 4 or self.hidden_depth < 1:
            raise ValueError("hidden_width >= 4 and hidden_depth >= 1 required.")
        if self.output_scale_K <= 0.0 or self.t_min_positive_K <= 0.0:
            raise ValueError("output_scale_K and t_min_positive_K must be strictly positive.")

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32


@dataclass(frozen=True)
class ThermalSmokeTestConfig:
    """Short controlled smoke-test configuration (isolated from aerodynamic checkpoints)."""

    steps: int = 5
    lr: float = 1e-3
    n_interior: int = 128
    n_initial: int = 64
    n_boundary_per_face: int = 32
    grad_clip_max_norm: float = 5.0
    seed: int = 42
    output_dir: str = "results/experiments/m2_thermal_smoke"

    def __post_init__(self) -> None:
        if not (1 <= self.steps <= 20):
            raise ValueError("Smoke test steps must be tightly bounded in [1, 20].")
        if self.lr <= 0.0 or self.grad_clip_max_norm <= 0.0:
            raise ValueError("lr and grad_clip_max_norm must be strictly positive.")
