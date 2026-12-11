"""Unit tests for AeroTwin non-dimensionalization scales and reversible transforms."""

from __future__ import annotations

import math
import torch

from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    ReferenceConditions,
    dimensionalize_coords,
    dimensionalize_density,
    dimensionalize_nut,
    dimensionalize_pressure_from_abs,
    dimensionalize_pressure_from_gauge,
    dimensionalize_temperature,
    dimensionalize_temperature_from_dev,
    dimensionalize_velocity,
    dimensionalize_viscosity,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_nut,
    nondimensionalize_pressure_abs,
    nondimensionalize_pressure_gauge,
    nondimensionalize_temperature,
    nondimensionalize_temperature_dev,
    nondimensionalize_velocity,
    nondimensionalize_viscosity,
    pressure_gauge_to_abs_nd,
)


def test_verified_baseline_reference_numbers() -> None:
    """Verify Baseline .cas derived numbers (Mach, Re_c, gamma, Pr_ref, Ec) within tight tolerances.

    Units: c [m], u_inf [m/s], rho_inf [kg/m^3], p_inf [Pa], T_inf [K], mu_ref [Pa*s].
    Tolerance: rel <= 1e-12 for Mach/Reynolds/Prandtl/Eckert against exact formulas.
    """
    ref = BASELINE_NACA0012
    assert math.isclose(ref.gamma_thermo, 1.399000638016989, rel_tol=1e-12)
    assert math.isclose(ref.mach_inf, 0.3, rel_tol=1e-12)
    assert math.isclose(ref.re_c, 3039924.3891055346, rel_tol=1e-12)
    assert math.isclose(ref.pr_ref, 0.744175966385305, rel_tol=1e-12)
    assert math.isclose(ref.p_inf_nd, 1.0 / (ref.gamma_thermo * (ref.mach_inf ** 2)), rel_tol=1e-12)
    expected_ec = (ref.gamma_thermo - 1.0) * (ref.mach_inf ** 2)
    assert math.isclose(ref.eckert, expected_ec, rel_tol=1e-12)


def test_forward_and_inverse_si_roundtrip_float64_and_float32() -> None:
    """Verify exact float64 roundtrip (<1e-14 rel) and float32 precision (<1e-6 rel) on deterministic inputs.

    Units: SI coordinates [m], velocity [m/s], pressure [Pa], temperature [K], density [kg/m^3],
    dynamic viscosity [Pa*s], SA nu_tilde [m^2/s].
    """
    torch.manual_seed(42)
    x = torch.linspace(-60.0, 60.0, 16, dtype=torch.float64)
    y = torch.linspace(-25.0, 25.0, 16, dtype=torch.float64)
    u = torch.linspace(-50.0, 200.0, 16, dtype=torch.float64)
    v = torch.linspace(-10.0, 250.0, 16, dtype=torch.float64)
    p = torch.linspace(56000.0, 107800.0, 16, dtype=torch.float64)
    T = torch.linspace(247.0, 293.0, 16, dtype=torch.float64)
    rho = p / (BASELINE_NACA0012.r_gas * T)
    mu = torch.linspace(1.58e-5, 1.81e-5, 16, dtype=torch.float64)
    nut = torch.logspace(-9, -2, 16, dtype=torch.float64)

    xs, ys = nondimensionalize_coords(x, y)
    us, vs = nondimensionalize_velocity(u, v)
    pg = nondimensionalize_pressure_gauge(p)
    pa = nondimensionalize_pressure_abs(p)
    Ts = nondimensionalize_temperature(T)
    Td = nondimensionalize_temperature_dev(T)
    rhos = nondimensionalize_density(rho)
    mus = nondimensionalize_viscosity(mu)
    nuts_nu = nondimensionalize_nut(nut, use_freestream_inflow=False)
    nuts_ff = nondimensionalize_nut(nut, use_freestream_inflow=True)

    assert torch.allclose(pressure_gauge_to_abs_nd(pg), pa, atol=1e-12, rtol=1e-12)

    x_r, y_r = dimensionalize_coords(xs, ys)
    u_r, v_r = dimensionalize_velocity(us, vs)
    p_rg = dimensionalize_pressure_from_gauge(pg)
    p_ra = dimensionalize_pressure_from_abs(pa)
    T_r = dimensionalize_temperature(Ts)
    T_rd = dimensionalize_temperature_from_dev(Td)
    rho_r = dimensionalize_density(rhos)
    mu_r = dimensionalize_viscosity(mus)
    nut_rn = dimensionalize_nut(nuts_nu, use_freestream_inflow=False)
    nut_rf = dimensionalize_nut(nuts_ff, use_freestream_inflow=True)

    for rec, orig in [
        (x_r, x), (y_r, y), (u_r, u), (v_r, v),
        (p_rg, p), (p_ra, p), (T_r, T), (T_rd, T),
        (rho_r, rho), (mu_r, mu), (nut_rn, nut), (nut_rf, nut),
    ]:
        assert torch.allclose(rec, orig, rtol=1e-14, atol=1e-14)

    # Check float32 shifted gauge pressure beats unshifted abs pressure precision
    err_g32 = torch.max(torch.abs(dimensionalize_pressure_from_gauge(pg.float()).double() - p))
    err_a32 = torch.max(torch.abs(dimensionalize_pressure_from_abs(pa.float()).double() - p))
    assert err_g32 <= err_a32
    assert float(err_g32) < 1e-2


def test_freestream_maps_to_unity_or_zero_in_nondim() -> None:
    """Verify freestream quantities map exactly to expected O(1)/zero dimensionless anchors.

    Expected: p'*=0, T*=1, rho*=1, u*^2+v*^2=1, nut_ff*=1. Tolerance: 1e-14.
    """
    ref = ReferenceConditions()
    u_inf, v_inf = ref.freestream_velocity
    us, vs = nondimensionalize_velocity(
        torch.tensor([u_inf], dtype=torch.float64),
        torch.tensor([v_inf], dtype=torch.float64),
        ref,
    )
    assert torch.allclose(us ** 2 + vs ** 2, torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(nondimensionalize_pressure_gauge(torch.tensor([ref.p_inf], dtype=torch.float64), ref), torch.tensor([0.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(nondimensionalize_temperature(torch.tensor([ref.t_inf], dtype=torch.float64), ref), torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(nondimensionalize_density(torch.tensor([ref.rho_inf], dtype=torch.float64), ref), torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
    assert torch.allclose(nondimensionalize_nut(torch.tensor([ref.nut_ff_inflow], dtype=torch.float64), ref, use_freestream_inflow=True), torch.tensor([1.0], dtype=torch.float64), atol=1e-14)
