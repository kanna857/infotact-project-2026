"""Weighted differentiable coupling loss assembly (ready for future Stage B / C training)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from src.coupling.config import CouplingConfig
from src.coupling.coupling_residuals import compute_interface_coupling_residuals
from src.coupling.heat_flux import ScalarOrTensor
from src.thermal.physics.material_properties import ThermalMaterialConfig


class CouplingLossEvaluator:
    """Separable, differentiable interface coupling loss evaluator for future aero-thermal training."""

    def __init__(self, config: CouplingConfig = CouplingConfig()) -> None:
        self.config = config

    def compute_losses(
        self,
        *,
        T_fluid: torch.Tensor,
        T_solid: torch.Tensor,
        coords_fluid: Optional[torch.Tensor] = None,
        coords_solid: Optional[torch.Tensor] = None,
        interface_normals: Optional[torch.Tensor] = None,
        fluid_normals: Optional[torch.Tensor] = None,
        solid_normals: Optional[torch.Tensor] = None,
        q_fluid_n: Optional[torch.Tensor] = None,
        q_solid_n: Optional[torch.Tensor] = None,
        k_fluid: Optional[ScalarOrTensor] = None,
        mu_t: Optional[torch.Tensor] = None,
        k_lam: Optional[float] = None,
        cp: Optional[float] = None,
        pr_t: Optional[float] = None,
        k_solid: Optional[ScalarOrTensor] = None,
        solid_material: Optional[ThermalMaterialConfig] = None,
        include_non_adiabatic_fluid_wall: bool = False,
        h_conv_W_m2K: Optional[float] = None,
        T_conv_ref_K: Optional[ScalarOrTensor] = None,
        create_graph: bool = True,
    ) -> Dict[str, Any]:
        """Compute separated interface loss terms and weighted `total_coupling_loss`."""
        res = compute_interface_coupling_residuals(
            T_fluid=T_fluid,
            T_solid=T_solid,
            coords_fluid=coords_fluid,
            coords_solid=coords_solid,
            interface_normals=interface_normals,
            fluid_normals=fluid_normals,
            solid_normals=solid_normals,
            q_fluid_n=q_fluid_n,
            q_solid_n=q_solid_n,
            k_fluid=k_fluid,
            mu_t=mu_t,
            k_lam=k_lam,
            cp=cp,
            pr_t=pr_t,
            k_solid=k_solid,
            solid_material=solid_material,
            include_non_adiabatic_fluid_wall=include_non_adiabatic_fluid_wall,
            h_conv_W_m2K=h_conv_W_m2K,
            T_conv_ref_K=T_conv_ref_K,
            config=self.config,
            create_graph=create_graph,
        )

        w = self.config.weights
        loss_T = res["temperature_continuity"]["loss_temperature"]
        loss_q = res["heat_flux_continuity"]["loss_heat_flux"]
        total = float(w.temperature) * loss_T + float(w.heat_flux) * loss_q

        loss_wall = torch.zeros_like(loss_T)
        if res["non_adiabatic_fluid_wall"] is not None:
            loss_wall = res["non_adiabatic_fluid_wall"]["loss_fluid_wall_non_adiabatic"]
            total = total + float(w.fluid_wall_non_adiabatic) * loss_wall

        return {
            "total_coupling_loss": total,
            "loss_temperature": loss_T,
            "loss_heat_flux": loss_q,
            "loss_fluid_wall_non_adiabatic": loss_wall,
            "residuals": res,
        }
