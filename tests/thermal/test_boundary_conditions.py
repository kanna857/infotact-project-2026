"""Tests for Dirichlet, Neumann, and Robin convective thermal boundary condition operators."""

from __future__ import annotations

import pytest
import torch

from src.thermal.config import ThermalDomainConfig
from src.thermal.physics.boundary_conditions import (
    dirichlet_bc_residual,
    neumann_bc_residual,
    robin_bc_residual,
)
from src.thermal.physics.material_properties import synthetic_benchmark_material


def test_dirichlet_bc_residual_and_loss() -> None:
    T_pred = torch.tensor([310.0, 300.0, 290.0], dtype=torch.float64)
    T_tgt = torch.tensor([310.0, 300.0, 290.0], dtype=torch.float64)
    exact = dirichlet_bc_residual(T_pred, T_tgt, delta_T_ref_K=10.0)
    assert float(exact["loss_dirichlet"].item()) == 0.0

    perturbed = dirichlet_bc_residual(T_pred + 5.0, T_tgt, delta_T_ref_K=10.0)
    assert float(perturbed["loss_dirichlet"].item()) == pytest.approx(0.25)


def test_neumann_flux_sign_convention_on_analytical_field() -> None:
    # Linear field T(x, y, z, t) = 300 + 20*x - 10*y + 5*z -> grad(T) = (20, -10, 5)
    # With k_s = 2.0:
    #   at x_max face (n = +1, 0, 0): q_out = -k * dT/dx = -40 W/m^2
    #   at x_min face (n = -1, 0, 0): q_out = -k * (-dT/dx) = +40 W/m^2
    domain = ThermalDomainConfig()
    mat = synthetic_benchmark_material(k_s=2.0)
    coords = torch.tensor([[1.0, 0.5, 0.5, 0.2], [0.0, 0.5, 0.5, 0.2]], dtype=torch.float64, requires_grad=True)
    T = 300.0 + 20.0 * coords[:, 0] - 10.0 * coords[:, 1] + 5.0 * coords[:, 2]
    normals = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    q_target = torch.tensor([-40.0, 40.0], dtype=torch.float64)

    out = neumann_bc_residual(coords, T, normals, mat, q_target, domain)
    assert torch.allclose(out["flux_out_W_m2"], q_target, atol=1e-13)
    assert float(out["loss_neumann"].item()) < 1e-26


def test_robin_convective_cooling_sign_and_validation() -> None:
    # T(x,y,z,t) = 320 - 15 * x -> at x = 1.0 (n = +1, 0, 0): T = 305, dT/dx = -15
    # q_out = -k * dT/dn = -2.0 * (-15) = +30 W/m^2.
    # For h = 10 W/(m^2*K), Robin -k*grad(T).n = h*(T - T_inf) holds when 30 = 10*(305 - T_inf) -> T_inf = 302 K.
    domain = ThermalDomainConfig()
    mat = synthetic_benchmark_material(k_s=2.0)
    coords = torch.tensor([[1.0, 0.2, 0.8, 0.4], [1.0, 0.7, 0.1, 0.9]], dtype=torch.float64, requires_grad=True)
    T = 320.0 - 15.0 * coords[:, 0]
    normals = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)

    out = robin_bc_residual(coords, T, normals, mat, h_conv=10.0, T_infinity=302.0, domain=domain)
    assert torch.allclose(out["flux_out_W_m2"], torch.tensor([30.0, 30.0], dtype=torch.float64), atol=1e-13)
    assert float(out["loss_robin"].item()) < 1e-26

    with pytest.raises(ValueError):
        robin_bc_residual(coords, T, normals, mat, h_conv=-5.0, T_infinity=300.0, domain=domain)
