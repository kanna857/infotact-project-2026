"""Unit tests for 2D steady compressible continuity residual via PyTorch autograd."""

from __future__ import annotations

import torch

from src.physics.compressible_rans import continuity_flux, continuity_residual
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_velocity,
)


def test_continuity_zero_on_divergence_free_compressible_field() -> None:
    """Verify exact zero continuity residual when mass flux (rho*u, rho*v) is divergence-free.

    Analytical field:
      rho(x, y) = 1.2 + 0.05 * x
      u(x, y)   = (100.0 + 2.0 * y) / rho(x, y)
      v(x, y)   = (-10.0 + 3.0 * x) / rho(x, y)
    So rho*u depends only on y and rho*v depends only on x => div(rho*u) == 0 identically.
    Units: kg/(m^3*s). Tolerance: atol=1e-12.
    """
    coords = torch.tensor(
        [[0.1, 0.2], [0.5, -0.3], [1.2, 0.8], [-0.4, 0.6]],
        dtype=torch.float64,
        requires_grad=True,
    )
    x, y = coords[:, 0], coords[:, 1]
    rho = 1.2 + 0.05 * x
    u = (100.0 + 2.0 * y) / rho
    v = (-10.0 + 3.0 * x) / rho

    fx, fy = continuity_flux(rho, u, v)
    assert fx.shape == (4,) and fy.shape == (4,)

    res = continuity_residual(coords, rho, u, v)
    assert res.shape == (4,)
    assert torch.allclose(res, torch.zeros_like(res), atol=1e-12)


def test_continuity_nonzero_analytical_value_and_scaling_equivalence() -> None:
    """Verify analytical residual d(rho*u)/dx + d(rho*v)/dy and SI vs nondim consistency.

    Analytical field:
      rho = 1.0 + 0.2 * x^2,  u = 50.0 * x,  v = 30.0 * y
      rho*u = 50*x + 10*x^3  => d/dx = 50 + 30*x^2
      rho*v = 30*y + 6*x^2*y => d/dy = 30 + 6*x^2
      Exact divergence = 80 + 36 * x^2 [kg/(m^3*s)].
    Verify SI residual / (rho_inf * u_inf / c) == nondim residual within rtol=1e-12.
    """
    coords = torch.tensor(
        [[0.2, 0.1], [0.4, -0.2], [0.9, 0.5]],
        dtype=torch.float64,
        requires_grad=True,
    )
    x, y = coords[:, 0], coords[:, 1]
    rho = 1.0 + 0.2 * (x ** 2)
    u = 50.0 * x
    v = 30.0 * y

    res_si = continuity_residual(coords, rho, u, v)
    expected_si = 80.0 + 36.0 * (x ** 2)
    assert torch.allclose(res_si, expected_si, rtol=1e-13, atol=1e-13)

    res_scaled = continuity_residual(coords, rho, u, v, scale_si_to_nondim=True)
    assert torch.allclose(
        res_scaled, expected_si / BASELINE_NACA0012.mass_residual_scale, rtol=1e-13
    )

    # Independent dimensionless computation via x*, y*, rho*, u*, v*
    xs, ys = nondimensionalize_coords(coords[:, 0].detach(), coords[:, 1].detach())
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    x_nd, y_nd = coords_nd[:, 0], coords_nd[:, 1]
    x_si, y_si = x_nd * BASELINE_NACA0012.c, y_nd * BASELINE_NACA0012.c
    rho_nd = nondimensionalize_density(1.0 + 0.2 * (x_si ** 2))
    u_nd, v_nd = nondimensionalize_velocity(50.0 * x_si, 30.0 * y_si)

    res_nd = continuity_residual(coords_nd, rho_nd, u_nd, v_nd)
    assert torch.allclose(res_nd, res_scaled.detach(), rtol=1e-12, atol=1e-12)


def test_continuity_autograd_gradient_propagation() -> None:
    """Verify backward() propagates non-zero gradients to trainable parameters."""
    coords = torch.tensor([[0.2, 0.3], [0.4, -0.1]], dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    rho = torch.ones_like(coords[:, 0]) * 1.2
    u = alpha * (coords[:, 0] ** 2)
    v = torch.zeros_like(u)

    res = continuity_residual(coords, rho, u, v)  # = 2.4 * alpha * x
    loss = torch.mean(res ** 2)
    loss.backward()
    # Expected d(loss)/d(alpha) = mean(2 * (2.4*alpha*x) * (2.4*x)) = mean(11.52*alpha*x^2)
    expected_grad = torch.mean(11.52 * 2.5 * (coords[:, 0].detach() ** 2))
    assert alpha.grad is not None
    assert torch.allclose(alpha.grad, expected_grad, rtol=1e-13, atol=1e-13)
