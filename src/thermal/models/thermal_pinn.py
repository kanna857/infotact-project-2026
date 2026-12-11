"""Standalone 3D transient thermal PINN architecture using native PyTorch autograd.

Completely independent of aerodynamic Stage1BaselinePINN.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.thermal.config import (
    DEEPXDE_AVAILABLE,
    DEEPXDE_STATUS,
    ThermalDomainConfig,
    ThermalModelConfig,
    set_thermal_seed,
)


def _activation_factory(name: str) -> nn.Module:
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'; choose smooth 'tanh', 'silu', or 'gelu'.")


class ThermalConductionPINN(nn.Module):
    """Fully connected PINN mapping (x, y, z, t) -> solid temperature T [K]."""

    def __init__(
        self,
        model_cfg: ThermalModelConfig = ThermalModelConfig(),
        domain_cfg: ThermalDomainConfig = ThermalDomainConfig(),
    ) -> None:
        super().__init__()
        set_thermal_seed(model_cfg.seed, deterministic=True, warn_only=True)
        self.model_cfg = model_cfg
        self.domain_cfg = domain_cfg
        self.deepxde_available = DEEPXDE_AVAILABLE
        self.deepxde_status = DEEPXDE_STATUS

        dtype = model_cfg.torch_dtype
        c_min = torch.tensor(
            [[domain_cfg.x_min, domain_cfg.y_min, domain_cfg.z_min, domain_cfg.t_min]],
            dtype=dtype,
        )
        c_max = torch.tensor(
            [[domain_cfg.x_max, domain_cfg.y_max, domain_cfg.z_max, domain_cfg.t_max]],
            dtype=dtype,
        )
        self.register_buffer("coord_min", c_min)
        self.register_buffer("coord_span", c_max - c_min)

        layers = []
        in_dim = 4
        for _ in range(model_cfg.hidden_depth):
            lin = nn.Linear(in_dim, model_cfg.hidden_width, dtype=dtype)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(_activation_factory(model_cfg.activation))
            in_dim = model_cfg.hidden_width

        self.backbone = nn.Sequential(*layers)
        self.output_head = nn.Linear(model_cfg.hidden_width, 1, dtype=dtype)
        nn.init.xavier_normal_(self.output_head.weight, gain=0.1)
        nn.init.zeros_(self.output_head.bias)

        self._softplus_offset = math.log(
            math.expm1(max(domain_cfg.T_ref_K - model_cfg.t_min_positive_K, 1e-3))
        )

    def normalize_inputs(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        """Affine normalization of (x, y, z, t) onto [-1, 1]^4 preserving autograd graph."""
        if coords_xyzt.ndim != 2 or coords_xyzt.shape[1] != 4:
            raise ValueError(f"Expected coords_xyzt shape (N, 4), got {tuple(coords_xyzt.shape)}")
        c_min = self.coord_min.to(device=coords_xyzt.device, dtype=coords_xyzt.dtype)
        c_span = self.coord_span.to(device=coords_xyzt.device, dtype=coords_xyzt.dtype)
        return 2.0 * (coords_xyzt - c_min) / c_span - 1.0

    def forward(self, coords_xyzt: torch.Tensor) -> torch.Tensor:
        """Predict solid temperature T(x, y, z, t) of shape (N, 1) [K]."""
        x_norm = self.normalize_inputs(coords_xyzt)
        raw = self.output_head(self.backbone(x_norm))
        if self.model_cfg.enforce_positivity:
            temp = self.model_cfg.t_min_positive_K + F.softplus(
                self._softplus_offset + self.model_cfg.output_scale_K * raw
            )
        else:
            temp = self.domain_cfg.T_ref_K + self.model_cfg.output_scale_K * raw

        if not torch.isfinite(temp).all():
            raise FloatingPointError("ThermalConductionPINN produced non-finite temperature output.")
        return temp

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        bytes_per = 8 if self.model_cfg.dtype == "float64" else 4
        return {
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "weight_bytes": int(total * bytes_per),
        }
