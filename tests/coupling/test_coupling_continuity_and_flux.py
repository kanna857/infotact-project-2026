"""Unit tests for temperature continuity, conductivities, non-adiabatic fluid wall, and loss graph."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.coupling import (
    CouplingConfig,
    CouplingLossEvaluator,
    compute_interface_coupling_residuals,
    describe_coupling_readiness,
    non_adiabatic_fluid_wall_residual,
    resolve_fluid_conductivity,
    resolve_solid_conductivity,
    temperature_continuity_residual,
)
from src.physics.nondimensionalization import BASELINE_NACA0012
from src.thermal.config import ThermalDomainConfig, ThermalModelConfig
from src.thermal.models.thermal_pinn import ThermalConductionPINN
from src.thermal.physics.material_properties import synthetic_benchmark_material


def test_temperature_continuity_and_invalid_temperature_rejection() -> None:
    tf = torch.tensor([310.0, 320.0, 330.0], dtype=torch.float64)
    ts = torch.tensor([310.0, 318.0, 334.0], dtype=torch.float64)
    out = temperature_continuity_residual(tf, ts, delta_T_ref_K=10.0)
    assert float(out["mae_K"]) == pytest.approx(2.0)
    assert float(out["max_abs_K"]) == pytest.approx(4.0)
    assert float(out["loss_temperature"]) == pytest.approx((0.0 + 0.04 + 0.16) / 3.0)

    with pytest.raises(ValueError, match="strictly >"):
        temperature_continuity_residual(
            torch.tensor([0.0, 300.0], dtype=torch.float64),
            torch.tensor([300.0, 300.0], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="Non-finite"):
        temperature_continuity_residual(
            torch.tensor([300.0, float("nan")], dtype=torch.float64),
            torch.tensor([300.0, 300.0], dtype=torch.float64),
        )


def test_conductivity_resolution_requires_explicit_inputs() -> None:
    coords = torch.zeros((4, 4), dtype=torch.float64, requires_grad=True)
    T = torch.full((4,), 310.0, dtype=torch.float64)

    with pytest.raises(ValueError, match="Explicit fluid thermal conductivity is required"):
        resolve_fluid_conductivity(T)

    mu_t = torch.tensor([0.0, 1e-4, 2e-4, 3e-4], dtype=torch.float64)
    k_eff = resolve_fluid_conductivity(
        T,
        mu_t=mu_t,
        k_lam=BASELINE_NACA0012.k_lam,
        cp=BASELINE_NACA0012.cp,
        pr_t=BASELINE_NACA0012.pr_t,
    )
    expected_0 = BASELINE_NACA0012.k_lam
    expected_1 = BASELINE_NACA0012.k_lam + (BASELINE_NACA0012.cp / BASELINE_NACA0012.pr_t) * 1e-4
    assert float(k_eff[0]) == pytest.approx(expected_0, rel=1e-12)
    assert float(k_eff[1]) == pytest.approx(expected_1, rel=1e-12)

    with pytest.raises(ValueError, match="Explicit solid thermal conductivity is required"):
        resolve_solid_conductivity(coords, T)

    mat = synthetic_benchmark_material(k_s=2.5)
    k_sol = resolve_solid_conductivity(coords, T, material=mat)
    assert torch.allclose(k_sol, torch.full_like(T, 2.5))


def test_non_adiabatic_fluid_wall_requires_explicit_target_and_matches_robin() -> None:
    coords = torch.tensor([[0.1, 0.2, 0.25], [0.4, 0.5, 0.25]], dtype=torch.float64, requires_grad=True)
    normals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    # T_fluid = 310 - 50 * (z - 0.25) -> dT/dz = -50 -> q_fluid_n = -0.05 * (-50) = +2.5 W/m^2
    T_fluid = 310.0 - 50.0 * (coords[:, 2] - 0.25)

    with pytest.raises(ValueError, match="requires explicit physical target inputs"):
        non_adiabatic_fluid_wall_residual(T_fluid, coords, normals, k_fluid=0.05)

    # Prescribed heat flux = 2.5 W/m^2 -> exact 0 residual
    res_flux = non_adiabatic_fluid_wall_residual(
        T_fluid, coords, normals, k_fluid=0.05, q_target_W_m2=2.5
    )
    assert float(torch.max(torch.abs(res_flux["residual_W_m2"].detach()))) == pytest.approx(0.0, abs=1e-13)

    # Convective Robin: wall T_f=310 K hotter than ambient fluid T_conv_ref=305 K -> q_s2f = 0.5*(310 - 305) = +2.5 W/m^2
    res_robin = non_adiabatic_fluid_wall_residual(
        T_fluid, coords, normals, k_fluid=0.05, h_conv_W_m2K=0.5, T_conv_ref_K=305.0
    )
    assert float(torch.max(torch.abs(res_robin["residual_W_m2"].detach()))) == pytest.approx(0.0, abs=1e-13)


def test_coupling_loss_backpropagates_cleanly_to_both_networks() -> None:
    torch.manual_seed(42)
    solid_net = ThermalConductionPINN(
        ThermalModelConfig(hidden_width=16, hidden_depth=2, dtype="float64"),
        ThermalDomainConfig(),
    )
    # Simple local test fluid scalar head (does not modify any existing aerodynamic model)
    fluid_net = nn.Sequential(
        nn.Linear(4, 16, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(16, 1, dtype=torch.float64),
    )

    coords_f = torch.rand((8, 4), dtype=torch.float64, requires_grad=True)
    coords_s = coords_f.detach().clone().requires_grad_(True)
    normals = torch.tensor([[0.0, 0.0, 1.0]] * 8, dtype=torch.float64)

    T_f = 300.0 + fluid_net(coords_f).squeeze(-1)
    T_s = solid_net(coords_s).squeeze(-1)

    evaluator = CouplingLossEvaluator(CouplingConfig(stage="TWO_WAY_CHT_STAGE_C", spatial_dim=3))
    out = evaluator.compute_losses(
        T_fluid=T_f,
        T_solid=T_s,
        coords_fluid=coords_f,
        coords_solid=coords_s,
        interface_normals=normals,
        k_fluid=0.05,
        solid_material=None,
        k_solid=1.5,
        include_non_adiabatic_fluid_wall=True,
    )
    loss = out["total_coupling_loss"]
    assert torch.isfinite(loss)
    loss.backward()

    solid_grads = [p.grad for p in solid_net.parameters() if p.grad is not None]
    fluid_grads = [p.grad for p in fluid_net.parameters() if p.grad is not None]
    assert len(solid_grads) > 0 and all(torch.isfinite(g).all() for g in solid_grads)
    assert len(fluid_grads) > 0 and all(torch.isfinite(g).all() for g in fluid_grads)


def test_readiness_report_discloses_missing_physical_inputs() -> None:
    status = describe_coupling_readiness()
    assert status["physically_validated_turbine_cht"] is False
    assert status["software_ready_one_way_stage_b"] is True
    assert status["software_ready_two_way_stage_c"] is True
    assert len(status["missing_physical_inputs"]) >= 4


def test_direct_precomputed_flux_mode() -> None:
    tf = torch.tensor([300.0, 305.0], dtype=torch.float64)
    ts = torch.tensor([300.0, 305.0], dtype=torch.float64)
    qf = torch.tensor([120.0, 250.0], dtype=torch.float64)
    qs = torch.tensor([120.0, 250.0], dtype=torch.float64)
    res = compute_interface_coupling_residuals(T_fluid=tf, T_solid=ts, q_fluid_n=qf, q_solid_n=qs)
    assert float(res["temperature_continuity"]["max_abs_K"]) == 0.0
    assert float(res["heat_flux_continuity"]["max_abs_W_m2"]) == 0.0
