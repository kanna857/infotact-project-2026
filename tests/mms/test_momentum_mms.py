"""Component-wise MMS verification of 2D compressible RANS momentum residuals."""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import (
    divergence_2d,
    grad_2d,
    momentum_fluxes,
    momentum_residuals,
    viscous_stress_tensor_2d,
)
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_pressure_gauge,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
)
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.transport_properties import effective_viscosity, sutherland_viscosity


def test_momentum_mms_decomposed_terms_and_totals() -> None:
    """Verify convective, pressure-gradient, viscous stress, and total momentum residuals vs SymPy."""
    x_np, y_np = make_grid(33, 33)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    mu_lam = sutherland_viscosity(flds["T"])
    mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
    mu_eff = effective_viscosity(mu_lam, mu_t)

    du_dx, du_dy = grad_2d(flds["u"], coords)
    dv_dx, dv_dy = grad_2d(flds["v"], coords)
    tau_xx, tau_xy, tau_yy = viscous_stress_tensor_2d(du_dx, du_dy, dv_dx, dv_dy, mu_eff)

    # 1. Viscous stress tensor components (including Stokes dilatation & SA eddy viscosity)
    for name, ten in [("tau_xx", tau_xx), ("tau_xy", tau_xy), ("tau_yy", tau_yy)]:
        assert np.allclose(ten.detach().numpy(), oracle.eval_scalar(name, x_np, y_np), rtol=1e-12, atol=1e-11)

    # 2. Convective divergence & pressure gradient separately
    div_conv_mx = divergence_2d(flds["rho"] * (flds["u"] ** 2), flds["rho"] * flds["u"] * flds["v"], coords)
    div_conv_my = divergence_2d(flds["rho"] * flds["u"] * flds["v"], flds["rho"] * (flds["v"] ** 2), coords)
    dp_dx, dp_dy = grad_2d(flds["p"], coords)
    div_tau_x = divergence_2d(tau_xx, tau_xy, coords)
    div_tau_y = divergence_2d(tau_xy, tau_yy, coords)

    assert np.allclose(div_conv_mx.detach().numpy(), oracle.eval_scalar("div_conv_mx", x_np, y_np), rtol=1e-12)
    assert np.allclose(div_conv_my.detach().numpy(), oracle.eval_scalar("div_conv_my", x_np, y_np), rtol=1e-12)
    assert np.allclose(dp_dx.detach().numpy(), oracle.eval_scalar("dp_dx", x_np, y_np), rtol=1e-13)
    assert np.allclose(dp_dy.detach().numpy(), oracle.eval_scalar("dp_dy", x_np, y_np), rtol=1e-13)
    assert np.allclose(div_tau_x.detach().numpy(), oracle.eval_scalar("div_tau_x", x_np, y_np), rtol=1e-11, atol=1e-10)
    assert np.allclose(div_tau_y.detach().numpy(), oracle.eval_scalar("div_tau_y", x_np, y_np), rtol=1e-11, atol=1e-10)

    # 3. Full momentum_residuals API
    rx, ry = momentum_residuals(coords, flds["rho"], flds["u"], flds["v"], flds["p"], mu_eff)
    assert np.allclose(rx.detach().numpy(), oracle.eval_scalar("res_momx", x_np, y_np), rtol=1e-12, atol=1e-10)
    assert np.allclose(ry.detach().numpy(), oracle.eval_scalar("res_momy", x_np, y_np), rtol=1e-12, atol=1e-10)

    # Verify conservative fluxes combine cleanly
    (fx_mx, fy_mx), (fx_my, fy_my) = momentum_fluxes(
        flds["rho"], flds["u"], flds["v"], flds["p"], tau_xx, tau_xy, tau_yy
    )
    assert torch.allclose(divergence_2d(fx_mx, fy_mx, coords), rx, rtol=1e-13, atol=1e-12)
    assert torch.allclose(divergence_2d(fx_my, fy_my, coords), ry, rtol=1e-13, atol=1e-12)


def test_momentum_mms_nondimensional_equivalence() -> None:
    """Verify dimensionless momentum residuals match scaled SI residuals on manufactured fields."""
    ref = BASELINE_NACA0012
    x_np, y_np = make_grid(21, 21)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    mu_lam = sutherland_viscosity(flds["T"])
    mu_eff = effective_viscosity(mu_lam, sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam))
    rx_sc, ry_sc = momentum_residuals(
        coords, flds["rho"], flds["u"], flds["v"], flds["p"], mu_eff,
        ref=ref, scale_si_to_nondim=True,
    )

    xs, ys = nondimensionalize_coords(
        torch.tensor(x_np, dtype=torch.float64), torch.tensor(y_np, dtype=torch.float64), ref
    )
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    f_nd = eval_torch_fields(coords_nd * ref.c)
    mu_lam_nd = sutherland_viscosity(f_nd["T"])
    mu_eff_nd = nondimensionalize_viscosity(
        effective_viscosity(mu_lam_nd, sa_eddy_viscosity(f_nd["rho"], f_nd["nut"], mu_lam_nd)), ref
    )
    rx_nd, ry_nd = momentum_residuals(
        coords_nd,
        nondimensionalize_density(f_nd["rho"], ref),
        *nondimensionalize_velocity(f_nd["u"], f_nd["v"], ref),
        nondimensionalize_pressure_gauge(f_nd["p"], ref),
        mu_eff_nd,
        nondim=True,
        ref=ref,
    )
    assert torch.allclose(rx_nd, rx_sc.detach(), rtol=1e-11, atol=1e-11)
    assert torch.allclose(ry_nd, ry_sc.detach(), rtol=1e-11, atol=1e-11)
