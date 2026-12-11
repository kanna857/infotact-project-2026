"""Component-wise MMS verification of 2D compressible total-energy operator.

Note: Verifies the implemented conservative total-energy formulation; preserves the
documented Fluent .cas flags caveat (energy/kinetic? #f, energy/pressure-work? #f).
"""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import divergence_2d
from src.physics.energy_equation import energy_flux_components, energy_residual
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_temperature,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
)
from src.physics.spalart_allmaras import sa_eddy_viscosity
from src.physics.thermodynamics import total_enthalpy
from src.physics.transport_properties import (
    effective_conductivity_nondim_coeff,
    effective_thermal_conductivity,
    effective_viscosity,
    sutherland_viscosity,
)


def test_energy_mms_fluxes_and_residual() -> None:
    """Verify H, convective, conductive, viscous-work fluxes & divergences vs SymPy oracle."""
    ref = BASELINE_NACA0012
    x_np, y_np = make_grid(33, 33)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    mu_lam = sutherland_viscosity(flds["T"])
    mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
    mu_eff = effective_viscosity(mu_lam, mu_t)
    k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)

    H = total_enthalpy(flds["u"], flds["v"], flds["T"], cp=ref.cp)
    assert np.allclose(H.detach().numpy(), oracle.eval_scalar("H", x_np, y_np), rtol=1e-13)

    fluxes = energy_flux_components(
        coords, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff, ref=ref
    )
    for k_name, sym_x, sym_y in [
        ("convective", "e_conv_x", "e_conv_y"),
        ("conductive", "e_cond_x", "e_cond_y"),
        ("viscous_work", "e_visc_x", "e_visc_y"),
    ]:
        fx, fy = fluxes[k_name]
        assert np.allclose(fx.detach().numpy(), oracle.eval_scalar(sym_x, x_np, y_np), rtol=1e-12, atol=1e-11)
        assert np.allclose(fy.detach().numpy(), oracle.eval_scalar(sym_y, x_np, y_np), rtol=1e-12, atol=1e-11)

    for div_t, sym_div in [
        (divergence_2d(*fluxes["convective"], coords), "div_e_conv"),
        (divergence_2d(*fluxes["conductive"], coords), "div_e_cond"),
        (divergence_2d(*fluxes["viscous_work"], coords), "div_e_visc"),
    ]:
        assert np.allclose(div_t.detach().numpy(), oracle.eval_scalar(sym_div, x_np, y_np), rtol=1e-11, atol=1e-9)

    res_e = energy_residual(coords, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff, ref=ref)
    assert np.allclose(res_e.detach().numpy(), oracle.eval_scalar("res_energy", x_np, y_np), rtol=1e-12, atol=1e-9)


def test_energy_mms_nondimensional_equivalence() -> None:
    """Verify dimensionless energy_residual matches scaled SI energy_residual."""
    ref = BASELINE_NACA0012
    x_np, y_np = make_grid(21, 21)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    mu_lam = sutherland_viscosity(flds["T"])
    mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam)
    mu_eff = effective_viscosity(mu_lam, mu_t)
    k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)

    res_sc = energy_residual(
        coords, flds["rho"], flds["u"], flds["v"], flds["T"], mu_eff, k_eff,
        ref=ref, scale_si_to_nondim=True,
    )

    xs, ys = nondimensionalize_coords(
        torch.tensor(x_np, dtype=torch.float64), torch.tensor(y_np, dtype=torch.float64), ref
    )
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    f_nd = eval_torch_fields(coords_nd * ref.c)
    mu_lam_nd = sutherland_viscosity(f_nd["T"])
    mu_t_nd = sa_eddy_viscosity(f_nd["rho"], f_nd["nut"], mu_lam_nd)
    mu_eff_star = nondimensionalize_viscosity(effective_viscosity(mu_lam_nd, mu_t_nd), ref)
    k_coeff_nd = effective_conductivity_nondim_coeff(nondimensionalize_viscosity(mu_t_nd, ref), ref)

    res_nd = energy_residual(
        coords_nd,
        nondimensionalize_density(f_nd["rho"], ref),
        *nondimensionalize_velocity(f_nd["u"], f_nd["v"], ref),
        nondimensionalize_temperature(f_nd["T"], ref),
        mu_eff_star,
        k_coeff_nd,
        nondim=True,
        ref=ref,
    )
    assert torch.allclose(res_nd, res_sc.detach(), rtol=1e-11, atol=1e-11)
