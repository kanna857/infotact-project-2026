"""Stage 1 PINN modular loss components (design specification only; no training loop).

Includes separated terms for:
- continuity, momentum_x, momentum_y, total_energy (provisional caveat preserved)
- wall BCs, inflow BCs, outflow BCs (strict NaN masking prior to loss reduction)
- optional supervised CFD field data
Explicitly keeps Spalart-Allmaras transport PDE loss disabled (PROVISIONAL_INCONCLUSIVE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import torch

from src.physics.boundary_conditions import (
    adiabatic_wall_heat_flux_residual,
    far_field_inflow_residual,
    no_slip_wall_residual,
    wall_sa_dirichlet_residual,
)
from src.physics.compressible_rans import continuity_residual, grad_2d, momentum_residuals
from src.physics.energy_equation import energy_residual
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions
from src.physics.spalart_allmaras import SA_TRANSPORT_STATUS


@dataclass(frozen=True)
class Stage1LossWeights:
    """Baseline design weights (nominal 1.0 starting balance; NOT experimentally tuned)."""

    continuity: float = 1.0
    momentum_x: float = 1.0
    momentum_y: float = 1.0
    energy: float = 1.0
    wall_bc: float = 1.0
    inflow_bc: float = 1.0
    outflow_bc: float = 1.0
    data: float = 1.0
    enable_sa_transport: bool = False


def masked_mse(pred: torch.Tensor, target: torch.Tensor, scale: float) -> Optional[torch.Tensor]:
    """Compute MSE strictly over finite targets so NaNs never enter backward gradients.

    Returns None when zero finite entries exist.
    """
    valid = torch.isfinite(target)
    if not torch.any(valid):
        return None
    diff = (pred[valid] - target[valid]) / scale
    return torch.mean(diff * diff)


class Stage1PINNLoss:
    """Composite Stage 1 PINN loss evaluator combining PDE, BC, and optional CFD data terms."""

    def __init__(
        self,
        weights: Stage1LossWeights = Stage1LossWeights(),
        ref: ReferenceConditions = BASELINE_NACA0012,
    ) -> None:
        if weights.enable_sa_transport:
            raise NotImplementedError(
                f"SA transport loss cannot be enabled in Stage 1 ({SA_TRANSPORT_STATUS})."
            )
        self.weights = weights
        self.ref = ref

    def pde_losses(
        self,
        coords_nd: torch.Tensor,
        pred: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute normalized continuity, X-momentum, Y-momentum, and total-energy PDE losses."""
        if not coords_nd.requires_grad:
            raise ValueError("coords_nd must have requires_grad=True for PDE AD residuals.")

        # Evaluate nondimensional residuals directly wrt coords_nd = (x*, y*)
        r_cont = continuity_residual(coords_nd, pred["rho_star"], pred["u_star"], pred["v_star"])
        mu_eff_star = pred["mu_eff"] / self.ref.mu_ref
        r_mx, r_my = momentum_residuals(
            coords_nd,
            pred["rho_star"],
            pred["u_star"],
            pred["v_star"],
            pred["p_prime_star"],
            mu_eff_star,
            nondim=True,
            ref=self.ref,
        )
        k_eff_nd = pred["k_eff"] / (self.ref.rho_inf * self.ref.u_inf * self.ref.c * self.ref.cp)
        r_ener = energy_residual(
            coords_nd,
            pred["rho_star"],
            pred["u_star"],
            pred["v_star"],
            pred["T_star"],
            mu_eff_star,
            k_eff_nd,
            nondim=True,
            ref=self.ref,
        )
        return {
            "continuity": torch.mean(r_cont * r_cont),
            "momentum_x": torch.mean(r_mx * r_mx),
            "momentum_y": torch.mean(r_my * r_my),
            "energy": torch.mean(r_ener * r_ener),
        }

    def wall_bc_loss(
        self,
        coords_nd: torch.Tensor,
        pred: Mapping[str, torch.Tensor],
        outward_normals: torch.Tensor,
    ) -> torch.Tensor:
        """No-slip (u, v = 0), wall nut = 0, and adiabatic dT*/dn* = 0 thermal condition."""
        ru, rv = no_slip_wall_residual(pred["u_star"], pred["v_star"], nondim=True, ref=self.ref)
        rnut = wall_sa_dirichlet_residual(pred["nut_ff_star"])
        dTdn_nd, _ = adiabatic_wall_heat_flux_residual(
            coords_nd, pred["T_star"], outward_normals, nondim=True, ref=self.ref
        )
        return torch.mean(ru * ru + rv * rv + rnut * rnut + dTdn_nd * dTdn_nd)

    def inflow_bc_loss(self, pred: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Enforce verified far-field Dirichlet targets (including nut_ff_inflow = 4.7907e-4)."""
        res = far_field_inflow_residual(
            u=pred["u"],
            v=pred["v"],
            p=pred["p"],
            T=pred["T"],
            nut=pred["nut"],
            ref=self.ref,
        )
        return sum(torch.mean(v * v) for v in res.values()) / len(res)

    def outflow_bc_loss(
        self,
        coords_nd: torch.Tensor,
        pred: Mapping[str, torch.Tensor],
        outward_normals: torch.Tensor,
        target_p: Optional[torch.Tensor] = None,
        target_u: Optional[torch.Tensor] = None,
        target_v: Optional[torch.Tensor] = None,
        target_T: Optional[torch.Tensor] = None,
        target_nut: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Wake-preserving outflow loss with strict NaN masking + weak zero-normal-gradient."""
        terms = []
        # 1. Masked boundary target terms (finite entries only; NaN excluded prior to arithmetic)
        if target_p is not None:
            m = masked_mse(pred["p"], target_p, self.ref.p_scale)
            if m is not None:
                terms.append(m)
        for p_fld, t_fld, sc in [
            (pred["u"], target_u, self.ref.u_inf),
            (pred["v"], target_v, self.ref.u_inf),
            (pred["T"], target_T, self.ref.t_inf),
            (pred["nut"], target_nut, self.ref.nut_ff_inflow),
        ]:
            if t_fld is not None:
                m = masked_mse(p_fld, t_fld, sc)
                if m is not None:
                    terms.append(m)

        # 2. Zero-normal-gradient Neumann terms wrt nondimensional coordinates for wake outflow
        from src.physics.compressible_rans import grad_2d

        for fld in (pred["u_star"], pred["v_star"], pred["T_star"], pred["nut_ff_star"]):
            gx, gy = grad_2d(fld, coords_nd)
            dn = gx * outward_normals[:, 0] + gy * outward_normals[:, 1]
            terms.append(torch.mean(dn * dn))

        return sum(terms) / max(len(terms), 1)

    def data_loss(
        self,
        pred: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
        field_scales: Optional[Mapping[str, float]] = None,
    ) -> torch.Tensor:
        """Supervised normalized CFD cell-data MSE over available training targets.

        Optional field_scales can normalize per-field magnitudes (fitted strictly on train)
        without altering default behavior when field_scales is None.
        """
        pairs = [
            ("u_star", 1.0),
            ("v_star", 1.0),
            ("p_prime_star", 1.0),
            ("T_dev_star", 1.0),
            ("nut_ff_star", 1.0),
        ]
        terms = []
        for key, default_sc in pairs:
            if key in targets:
                sc = float(field_scales[key]) if (field_scales is not None and key in field_scales) else default_sc
                m = masked_mse(pred[key], targets[key], sc)
                if m is not None:
                    terms.append(m)
        if not terms:
            raise ValueError("No valid data target fields provided to data_loss.")
        return sum(terms) / len(terms)

    def total_loss(
        self,
        components: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Weighted sum over computed loss components."""
        w_map = {
            "continuity": self.weights.continuity,
            "momentum_x": self.weights.momentum_x,
            "momentum_y": self.weights.momentum_y,
            "energy": self.weights.energy,
            "wall_bc": self.weights.wall_bc,
            "inflow_bc": self.weights.inflow_bc,
            "outflow_bc": self.weights.outflow_bc,
            "data": self.weights.data,
        }
        first = next(iter(components.values()))
        total = torch.zeros((), dtype=first.dtype, device=first.device)
        for name, val in components.items():
            if name not in w_map:
                raise KeyError(f"Unknown loss component '{name}'")
            total = total + w_map[name] * val
        return total
