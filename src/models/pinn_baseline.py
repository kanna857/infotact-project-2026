"""Stage 1 baseline coordinate PINN architecture for AeroTwin (NACA 0012 M=0.3 AoA=10).

Design scope ONLY (no training/optimizer logic):
- Inputs: differentiable nondimensional coordinates (x*, y*) + baseline operating
  condition representation [M_inf, cos(aoa), sin(aoa)] + optional precomputed wall_dist*.
- Outputs: 5 constrained dimensionless state outputs (u*, v*, p_abs*, T*, nut_ff*)
  with smooth C^inf positivity/wall-damping guards.
- Physics-derived closures (density via EOS, mu_lam via Sutherland, mu_t via verified SA
  algebraic closure, k_eff via constant k_lam + Pr_t) computed strictly inside the graph.
- Full SA transport PDE remains disabled (PROVISIONAL_INCONCLUSIVE).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    ReferenceConditions,
    dimensionalize_nut,
    dimensionalize_pressure_from_abs,
    dimensionalize_temperature,
    dimensionalize_velocity,
)
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.thermodynamics import (
    ideal_gas_density,
    ideal_gas_density_nondim,
    total_enthalpy,
    total_enthalpy_nondim,
)
from src.physics.transport_properties import (
    effective_thermal_conductivity,
    effective_viscosity,
    sutherland_viscosity,
)


def _get_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "silu":
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'; choose smooth C^inf 'silu', 'tanh', or 'gelu'.")


@dataclass(frozen=True)
class Stage1PINNConfig:
    """Architecture hyperparameters and physical baseline constraints (Stage 1 design)."""

    hidden_width: int = 128
    hidden_depth: int = 6
    activation: str = "silu"
    coord_far_scale: float = 150.0
    t_min_nd: float = 0.1
    p_min_nd: float = 0.1
    wall_damping_d0_nd: float = 0.01
    dtype: torch.dtype = torch.float64
    output_init_gain: float = 0.1


class MultiScaleCoordinateEncoder(nn.Module):
    """Smooth C^inf coordinate compression from [-150c, +150c] + operating condition features.

    Maps (x*, y*) -> [x*/S, y*/S, asinh(x*), asinh(y*), asinh(10*x*), asinh(10*y*)] (6 dims)
    concatenated with baseline operating parameters [M_inf, cos(alpha), sin(alpha)] (3 dims)
    = 9 smooth inputs, preserving exact AD derivatives wrt raw coords (x*, y*).
    """

    def __init__(self, coord_far_scale: float = 150.0) -> None:
        super().__init__()
        self.coord_far_scale = float(coord_far_scale)
        self.out_features = 9

    def forward(
        self, coords_nd: torch.Tensor, op_cond: torch.Tensor
    ) -> torch.Tensor:
        if coords_nd.ndim != 2 or coords_nd.shape[1] != 2:
            raise ValueError(f"Expected coords_nd shape (N, 2), got {tuple(coords_nd.shape)}")
        if op_cond.ndim != 2 or op_cond.shape[1] != 3 or op_cond.shape[0] != coords_nd.shape[0]:
            raise ValueError(
                f"Expected op_cond shape ({coords_nd.shape[0]}, 3), got {tuple(op_cond.shape)}"
            )
        x_s = coords_nd[:, 0:1]
        y_s = coords_nd[:, 1:2]
        return torch.cat(
            [
                x_s / self.coord_far_scale,
                y_s / self.coord_far_scale,
                torch.asinh(x_s),
                torch.asinh(y_s),
                torch.asinh(10.0 * x_s),
                torch.asinh(10.0 * y_s),
                op_cond,
            ],
            dim=-1,
        )


class Stage1BaselinePINN(nn.Module):
    """Stage 1 coordinate-based compressible RANS + SA closure PINN."""

    def __init__(
        self,
        config: Stage1PINNConfig = Stage1PINNConfig(),
        ref: ReferenceConditions = BASELINE_NACA0012,
    ) -> None:
        super().__init__()
        self.config = config
        self.ref = ref
        self.encoder = MultiScaleCoordinateEncoder(coord_far_scale=config.coord_far_scale)

        layers = []
        in_dim = self.encoder.out_features
        for _ in range(config.hidden_depth):
            lin = nn.Linear(in_dim, config.hidden_width, dtype=config.dtype)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(_get_activation(config.activation))
            in_dim = config.hidden_width

        self.backbone = nn.Sequential(*layers)
        self.output_head = nn.Linear(config.hidden_width, 5, dtype=config.dtype)
        nn.init.xavier_normal_(self.output_head.weight, gain=config.output_init_gain)
        nn.init.zeros_(self.output_head.bias)

        # Register immutable baseline operating-condition anchor [M_inf, cos(alpha), sin(alpha)]
        ca, sa = ref.freestream_direction
        self.register_buffer(
            "baseline_op_cond",
            torch.tensor([[ref.mach_inf, ca, sa]], dtype=config.dtype),
        )
        # Softplus bias offsets ensuring zero head output reproduces exact freestream targets
        self._bias_p_abs = math.log(math.expm1(max(ref.p_inf_nd - config.p_min_nd, 1e-3)))
        self._bias_t = math.log(math.expm1(max(1.0 - config.t_min_nd, 1e-3)))
        self._bias_nut = math.log(math.expm1(1.0))

    def default_op_cond(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.baseline_op_cond.to(device=device, dtype=dtype).expand(batch_size, 3)

    def forward_raw(
        self,
        coords_nd: torch.Tensor,
        op_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if op_cond is None:
            op_cond = self.default_op_cond(coords_nd.shape[0], coords_nd.device, coords_nd.dtype)
        encoded = self.encoder(coords_nd, op_cond)
        return self.output_head(self.backbone(encoded))

    def forward(
        self,
        coords_nd: torch.Tensor,
        wall_dist_nd: Optional[torch.Tensor] = None,
        op_cond: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict dimensionless primitive/turbulence state & derive physical closures.

        Returns both dimensionless and SI fields inside a continuous autograd graph
        differentiable wrt coords_nd.
        """
        raw = self.forward_raw(coords_nd, op_cond=op_cond)
        eta_u, eta_v, eta_p, eta_t, eta_nut = (
            raw[:, 0],
            raw[:, 1],
            raw[:, 2],
            raw[:, 3],
            raw[:, 4],
        )

        ca, sa = self.ref.freestream_direction
        u_star = ca + eta_u
        v_star = sa + eta_v

        p_abs_star = self.config.p_min_nd + F.softplus(self._bias_p_abs + eta_p)
        p_prime_star = p_abs_star - self.ref.p_inf_nd
        T_star = self.config.t_min_nd + F.softplus(self._bias_t + (self.ref.mach_inf ** 2) * eta_t)
        T_dev_star = (T_star - 1.0) / (self.ref.mach_inf ** 2)

        nut_pos_ff = F.softplus(self._bias_nut + eta_nut)
        if wall_dist_nd is not None:
            d_nonneg = torch.clamp(wall_dist_nd.reshape(-1), min=0.0)
            damp = d_nonneg / (d_nonneg + self.config.wall_damping_d0_nd)
            nut_ff_star = damp * nut_pos_ff
        else:
            nut_ff_star = nut_pos_ff

        # Derived nondimensional density via Ideal Gas EOS
        rho_star = ideal_gas_density_nondim(p_abs_star, T_star, self.ref, validate_positive=False)

        # Recover consistent SI quantities inside autograd graph
        u, v = dimensionalize_velocity(u_star, v_star, self.ref)
        p = dimensionalize_pressure_from_abs(p_abs_star, self.ref)
        T = dimensionalize_temperature(T_star, self.ref)
        rho = ideal_gas_density(p, T, r_gas=self.ref.r_gas, validate_positive=False)
        nut = dimensionalize_nut(nut_ff_star, self.ref, use_freestream_inflow=True)

        # Verified constitutive closures (Sutherland + SA mu_t closure + constant k_lam)
        mu_lam = sutherland_viscosity(T)
        mu_t = sa_eddy_viscosity(rho, nut, mu_lam)
        mu_eff = effective_viscosity(mu_lam, mu_t)
        k_eff = effective_thermal_conductivity(
            mu_t, k_lam=self.ref.k_lam, cp=self.ref.cp, pr_t=self.ref.pr_t
        )
        H_si = total_enthalpy(u, v, T, cp=self.ref.cp)
        H_star = total_enthalpy_nondim(u_star, v_star, T_star, self.ref)

        return {
            "u_star": u_star,
            "v_star": v_star,
            "p_abs_star": p_abs_star,
            "p_prime_star": p_prime_star,
            "T_star": T_star,
            "T_dev_star": T_dev_star,
            "rho_star": rho_star,
            "nut_ff_star": nut_ff_star,
            "H_star": H_star,
            "u": u,
            "v": v,
            "p": p,
            "T": T,
            "rho": rho,
            "nut": nut,
            "mu_lam": mu_lam,
            "mu_t": mu_t,
            "mu_eff": mu_eff,
            "k_eff": k_eff,
            "H_si": H_si,
        }

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        bytes_per_param = 8 if self.config.dtype == torch.float64 else 4
        return {
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "weight_bytes": int(total * bytes_per_param),
        }
