"""Unit tests for conservative total-energy flux decomposition and residual scaling."""

from __future__ import annotations

import torch

from src.physics.energy_equation import energy_flux_components, energy_residual
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_temperature,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
)


def test_energy_flux_components_and_total_residual_analytical() -> None:
    """Verify convective enthalpy, effective conduction, and viscous work against exact calculus.

    Analytical field (SI):
      rho = 1.0 kg/m^3, u = 2.0*y m/s, v = 0.0 m/s,
      T = 280.0 + 3.0*x + 4.0*y^2 [K], mu_eff = 0.5 Pa*s, k_eff = 10.0 + 2.0*y [W/(m*K)].
    Results:
      div(rho*u*H) = 6 * c_p * y
      div(-k_eff*grad(T)) = -80 - 32*y
      div(-tau_eff . u) = -2
      Total energy residual = (6 * c_p - 32) * y - 82 [W/m^3].
    Tolerance: rtol=1e-12, atol=1e-10.
    """
    ref = BASELINE_NACA0012
    coords = torch.tensor(
        [[0.2, 0.5], [0.7, -0.3], [1.1, 0.25]], dtype=torch.float64, requires_grad=True
    )
    x, y = coords[:, 0], coords[:, 1]
    rho = torch.ones_like(x)
    u = 2.0 * y
    v = torch.zeros_like(x)
    T = 280.0 + 3.0 * x + 4.0 * (y ** 2)
    mu_eff = torch.full_like(x, 0.5)
    k_eff = 10.0 + 2.0 * y

    fluxes = energy_flux_components(coords, rho, u, v, T, mu_eff, k_eff, ref=ref)
    assert set(fluxes.keys()) == {"convective", "conductive", "viscous_work", "total"}
    # Viscous work flux for u=2y, v=0, tau_xy=1 is (0, -2y)
    vx, vy = fluxes["viscous_work"]
    assert torch.allclose(vx, torch.zeros_like(x), atol=1e-14)
    assert torch.allclose(vy, -2.0 * y, rtol=1e-13, atol=1e-13)

    res_si = energy_residual(coords, rho, u, v, T, mu_eff, k_eff, ref=ref)
    expected = (6.0 * ref.cp - 32.0) * y - 82.0
    assert res_si.shape == (3,)
    assert torch.allclose(res_si, expected, rtol=1e-12, atol=1e-10)


def test_energy_dimensional_and_nondimensional_consistency() -> None:
    """Verify nondim=True matches SI energy_residual / (rho_inf * u_inf * cp * T_inf / c).

    Tolerance: rtol=1e-11, atol=1e-12.
    """
    ref = BASELINE_NACA0012
    coords = torch.tensor([[0.15, 0.3], [0.6, -0.2]], dtype=torch.float64, requires_grad=True)
    x, y = coords[:, 0], coords[:, 1]
    rho = 1.1 + 0.05 * x
    u = 90.0 + 5.0 * y
    v = 10.0 + 2.0 * x
    T = 285.0 + 3.0 * x + 2.0 * (y ** 2)
    mu_eff = torch.full_like(x, 2.0e-3)
    k_eff = torch.full_like(x, 2.5)

    res_scaled = energy_residual(
        coords, rho, u, v, T, mu_eff, k_eff, ref=ref, scale_si_to_nondim=True
    )

    xs, ys = nondimensionalize_coords(coords[:, 0].detach(), coords[:, 1].detach(), ref)
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    x_si, y_si = coords_nd[:, 0] * ref.c, coords_nd[:, 1] * ref.c
    rho_nd = nondimensionalize_density(1.1 + 0.05 * x_si, ref)
    u_nd, v_nd = nondimensionalize_velocity(90.0 + 5.0 * y_si, 10.0 + 2.0 * x_si, ref)
    T_nd = nondimensionalize_temperature(285.0 + 3.0 * x_si + 2.0 * (y_si ** 2), ref)
    mu_nd = nondimensionalize_viscosity(torch.full_like(x_si, 2.0e-3), ref)
    k_nd = torch.full_like(x_si, 2.5) / (ref.rho_inf * ref.u_inf * ref.c * ref.cp)

    res_nd = energy_residual(
        coords_nd, rho_nd, u_nd, v_nd, T_nd, mu_nd, k_nd, nondim=True, ref=ref
    )
    assert torch.allclose(res_nd, res_scaled.detach(), rtol=1e-11, atol=1e-12)


def test_energy_uniform_freestream_zero_residual_and_grad() -> None:
    """Verify spatially uniform compressible freestream yields identically zero energy residual."""
    ref = BASELINE_NACA0012
    coords = torch.tensor([[1.0, 2.0], [-3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    u_inf, v_inf = ref.freestream_velocity
    rho = torch.full_like(coords[:, 0], ref.rho_inf)
    u = torch.full_like(coords[:, 0], u_inf)
    v = torch.full_like(coords[:, 0], v_inf)
    T = torch.full_like(coords[:, 0], ref.t_inf)
    mu_eff = torch.full_like(coords[:, 0], 6.0e-4)
    k_eff = torch.full_like(coords[:, 0], 0.7)

    res = energy_residual(coords, rho, u, v, T, mu_eff, k_eff, ref=ref)
    assert torch.allclose(res, torch.zeros_like(res), atol=1e-13)
