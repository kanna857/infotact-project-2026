"""Unit tests for 2D steady compressible RANS momentum residuals and autograd."""

from __future__ import annotations

import torch

from src.physics.compressible_rans import momentum_residuals, viscous_stress_tensor_2d
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_pressure_gauge,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
)


def test_viscous_stress_tensor_dilatation_terms() -> None:
    """Verify Stokes-hypothesis 2D viscous stresses including -(2/3) mu_eff div(u).

    Inputs: du_dx=3.0, du_dy=1.0, dv_dx=-0.5, dv_dy=-1.5 [1/s], mu_eff=2.0 [Pa*s].
    div_u = 1.5 => (2/3)*div_u = 1.0; tau_xx = 2*(6-1)=10, tau_yy = 2*(-3-1)=-8, tau_xy = 2*0.5=1 [Pa].
    """
    t_xx, t_xy, t_yy = viscous_stress_tensor_2d(
        torch.tensor([3.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([-0.5], dtype=torch.float64),
        torch.tensor([-1.5], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
    )
    assert torch.allclose(t_xx, torch.tensor([10.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(t_xy, torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(t_yy, torch.tensor([-8.0], dtype=torch.float64), atol=1e-14)


def test_momentum_variable_viscosity_couette_analytical() -> None:
    """Verify first & second derivatives and variable-mu_eff shear gradient in X/Y momentum.

    Analytical field:
      rho(x, y) = 1.0 + 0.1 * x,  u = 10.0 * y,  v = 0.0,
      p = 1e5 - 20.0 * x,         mu_eff = 2.0 + 0.5 * y.
    div(u) = 0 => tau_xx = tau_yy = 0, tau_xy = 10*(2 + 0.5*y) = 20 + 5*y.
    Exact X-momentum residual: d(rho*u^2 + p)/dx + d(-tau_xy)/dy = (10*y^2 - 20) - 5 = 10*y^2 - 25 [N/m^3].
    Exact Y-momentum residual: 0 [N/m^3].
    Tolerance: atol=1e-11, rtol=1e-12.
    """
    coords = torch.tensor(
        [[0.2, 0.5], [1.0, -0.4], [-0.5, 1.2]], dtype=torch.float64, requires_grad=True
    )
    x, y = coords[:, 0], coords[:, 1]
    rho = 1.0 + 0.1 * x
    u = 10.0 * y
    v = torch.zeros_like(x)
    p = 1e5 - 20.0 * x
    mu_eff = 2.0 + 0.5 * y

    rx, ry = momentum_residuals(coords, rho, u, v, p, mu_eff)
    assert rx.shape == (3,) and ry.shape == (3,)
    expected_rx = 10.0 * (y ** 2) - 25.0
    assert torch.allclose(rx, expected_rx, rtol=1e-12, atol=1e-11)
    assert torch.allclose(ry, torch.zeros_like(ry), atol=1e-12)


def test_momentum_compressible_second_order_and_nondim_equivalence() -> None:
    """Verify second-order dilatation terms and exact SI vs nondim momentum residual scaling.

    Analytical field (SI):
      rho = 1.0, u = x^2 + 0.5*x*y, v = 0.5*y^2, p = 1e5, mu_eff = 1.5.
      tau_xx = 4*x, tau_yy = -2*x + 1.5*y, tau_xy = 0.75*x.
      Exact Y-mom residual = x*y^2 + 1.25*y^3 - 2.25 [N/m^3].
    Verify momentum_residuals(nondim=True) == momentum_residuals(scale_si_to_nondim=True)
    to rtol=1e-11.
    """
    ref = BASELINE_NACA0012
    coords = torch.tensor([[0.3, 0.2], [0.5, -0.4]], dtype=torch.float64, requires_grad=True)
    x, y = coords[:, 0], coords[:, 1]
    rho = torch.ones_like(x)
    u = x ** 2 + 0.5 * x * y
    v = 0.5 * (y ** 2)
    p = torch.full_like(x, 1.0e5)
    mu_eff = torch.full_like(x, 1.5)

    rx_si, ry_si = momentum_residuals(coords, rho, u, v, p, mu_eff)
    expected_ry = x * (y ** 2) + 1.25 * (y ** 3) - 2.25
    assert torch.allclose(ry_si, expected_ry, rtol=1e-12, atol=1e-12)

    rx_sc, ry_sc = momentum_residuals(coords, rho, u, v, p, mu_eff, scale_si_to_nondim=True, ref=ref)

    xs, ys = nondimensionalize_coords(coords[:, 0].detach(), coords[:, 1].detach(), ref)
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    x_si = coords_nd[:, 0] * ref.c
    y_si = coords_nd[:, 1] * ref.c
    rho_nd = nondimensionalize_density(torch.ones_like(x_si), ref)
    u_nd, v_nd = nondimensionalize_velocity(x_si ** 2 + 0.5 * x_si * y_si, 0.5 * (y_si ** 2), ref)
    p_nd = nondimensionalize_pressure_gauge(torch.full_like(x_si, 1.0e5), ref)
    mu_nd = nondimensionalize_viscosity(torch.full_like(x_si, 1.5), ref)

    rx_nd, ry_nd = momentum_residuals(coords_nd, rho_nd, u_nd, v_nd, p_nd, mu_nd, nondim=True, ref=ref)
    assert torch.allclose(rx_nd, rx_sc.detach(), rtol=1e-11, atol=1e-11)
    assert torch.allclose(ry_nd, ry_sc.detach(), rtol=1e-11, atol=1e-11)


def test_momentum_autograd_gradient_propagation() -> None:
    """Verify backward() propagates non-None finite gradients through 2nd-order viscous AD."""
    coords = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([3.0, -1.5], dtype=torch.float64, requires_grad=True)
    u = w[0] * (coords[:, 1] ** 2)
    v = w[1] * (coords[:, 0] ** 2)
    rho = torch.ones_like(u)
    p = torch.zeros_like(u)
    mu_eff = torch.ones_like(u) * 0.5

    rx, ry = momentum_residuals(coords, rho, u, v, p, mu_eff)
    loss = torch.mean(rx ** 2 + ry ** 2)
    loss.backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()
    assert torch.all(torch.abs(w.grad) > 0.0)
