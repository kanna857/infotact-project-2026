"""Synthetic rectangular analytical benchmarks for 3D transient heat conduction verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import numpy as np
import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.physics.material_properties import ThermalMaterialConfig, synthetic_benchmark_material


@dataclass(frozen=True)
class SeparableTransientBenchmark:
    """Separable 3D transient eigenmode solution with exact Q=0 heat-equation decay rate.

    T(x,y,z,t) = T_ref + A * sin(pi*(x-x_min)/Lx) * sin(pi*(y-y_min)/Ly) * sin(pi*(z-z_min)/Lz)
                        * exp(-lambda_rate * (t - t_min))
    where:
        lambda_rate = (k_s / (rho_s * cp_s)) * (pi^2/Lx^2 + pi^2/Ly^2 + pi^2/Lz^2)
    """

    domain: ThermalDomainConfig = ThermalDomainConfig()
    material: ThermalMaterialConfig = synthetic_benchmark_material()
    amplitude_K: float = 10.0

    @property
    def lambda_decay(self) -> float:
        alpha = self.material.thermal_diffusivity
        k_sq = (math.pi / self.domain.lx) ** 2 + (math.pi / self.domain.ly) ** 2 + (math.pi / self.domain.lz) ** 2
        return float(alpha * k_sq)

    def evaluate_numpy(self, xyzt: np.ndarray) -> Dict[str, np.ndarray]:
        """Exact closed-form float64 evaluation (no PyTorch autograd)."""
        arr = np.asarray(xyzt, dtype=np.float64)
        x, y, z, t = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        kx = math.pi / self.domain.lx
        ky = math.pi / self.domain.ly
        kz = math.pi / self.domain.lz

        sx = np.sin(kx * (x - self.domain.x_min))
        cx = np.cos(kx * (x - self.domain.x_min))
        sy = np.sin(ky * (y - self.domain.y_min))
        cy = np.cos(ky * (y - self.domain.y_min))
        sz = np.sin(kz * (z - self.domain.z_min))
        cz = np.cos(kz * (z - self.domain.z_min))
        decay = np.exp(-self.lambda_decay * (t - self.domain.t_min))

        theta = self.amplitude_K * sx * sy * sz * decay
        T = self.domain.T_ref_K + theta
        dT_dx = self.amplitude_K * kx * cx * sy * sz * decay
        dT_dy = self.amplitude_K * ky * sx * cy * sz * decay
        dT_dz = self.amplitude_K * kz * sx * sy * cz * decay
        dT_dt = -self.lambda_decay * theta
        laplacian_T = -(kx ** 2 + ky ** 2 + kz ** 2) * theta
        return {
            "T": T,
            "dT_dx": dT_dx,
            "dT_dy": dT_dy,
            "dT_dz": dT_dz,
            "dT_dt": dT_dt,
            "laplacian_T": laplacian_T,
        }

    def evaluate_torch(self, coords_xyzt: torch.Tensor) -> Dict[str, torch.Tensor]:
        np_out = self.evaluate_numpy(coords_xyzt.detach().cpu().numpy())
        return {
            k: torch.tensor(v, dtype=coords_xyzt.dtype, device=coords_xyzt.device)
            for k, v in np_out.items()
        }
