"""Unit tests for compressible ideal-gas thermodynamics, enthalpy, and positivity guards."""

from __future__ import annotations

import math
import pytest
import torch

from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.thermodynamics import (
    ideal_gas_density,
    ideal_gas_density_from_gauge_nondim,
    ideal_gas_density_nondim,
    ideal_gas_pressure,
    local_mach,
    smooth_positive_floor,
    speed_of_sound,
    static_enthalpy,
    total_enthalpy,
    total_enthalpy_nondim,
)


def test_ideal_gas_baseline_eos_and_shapes() -> None:
    """Verify p = rho * R * T at baseline freestream and batch shape preservation.

    Inputs: rho_inf = 1.225701948054398 kg/m^3, T_inf = 288.0 K, R = 287.03790283203125 J/(kg*K).
    Expected: p = 101325.0 Pa within 1e-10 relative error.
    """
    ref = BASELINE_NACA0012
    rho = torch.full((4, 3), ref.rho_inf, dtype=torch.float64)
    T = torch.full((4, 3), ref.t_inf, dtype=torch.float64)
    p = ideal_gas_pressure(rho, T, r_gas=ref.r_gas)
    assert p.shape == (4, 3)
    assert torch.allclose(p, torch.full_like(p, ref.p_inf), rtol=1e-11, atol=1e-9)

    rho_inv = ideal_gas_density(p, T, r_gas=ref.r_gas)
    assert torch.allclose(rho_inv, rho, rtol=1e-14, atol=1e-15)


def test_dimensional_and_nondimensional_eos_consistency() -> None:
    """Verify rho / rho_inf == rho*(p_abs*, T*) == (1 + gamma*M^2*p'*)/T*.

    Units: p [Pa], T [K], rho [kg/m^3]; tolerance rtol=1e-13, atol=1e-15.
    """
    ref = BASELINE_NACA0012
    p = torch.tensor([55902.16, 101325.0, 107853.87], dtype=torch.float64)
    T = torch.tensor([246.98, 288.0, 293.35], dtype=torch.float64)

    rho_si = ideal_gas_density(p, T, r_gas=ref.r_gas)
    rho_star_expected = rho_si / ref.rho_inf

    p_abs_star = p / ref.p_scale
    p_prime_star = (p - ref.p_inf) / ref.p_scale
    T_star = T / ref.t_inf

    rho_nd_abs = ideal_gas_density_nondim(p_abs_star, T_star, ref)
    rho_nd_gauge = ideal_gas_density_from_gauge_nondim(p_prime_star, T_star, ref)

    assert torch.allclose(rho_nd_abs, rho_star_expected, rtol=1e-13, atol=1e-15)
    assert torch.allclose(rho_nd_gauge, rho_star_expected, rtol=1e-13, atol=1e-15)


def test_positivity_validation_rejects_nonpositive_thermo_states() -> None:
    """Verify negative/zero density or temperature raises ValueError when validation is active."""
    rho_bad = torch.tensor([1.2, 0.0], dtype=torch.float64)
    T_ok = torch.tensor([288.0, 288.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="rho"):
        ideal_gas_pressure(rho_bad, T_ok)

    T_bad = torch.tensor([288.0, -5.0], dtype=torch.float64)
    rho_ok = torch.tensor([1.2, 1.2], dtype=torch.float64)
    with pytest.raises(ValueError, match="T"):
        ideal_gas_density(torch.tensor([1e5, 1e5], dtype=torch.float64), T_bad)
    with pytest.raises(ValueError, match="T"):
        speed_of_sound(T_bad)
    with pytest.raises(ValueError, match="T"):
        ideal_gas_pressure(rho_ok, T_bad)


def test_enthalpy_speed_of_sound_mach_and_smooth_floor() -> None:
    """Verify static/total enthalpy, Mach=0.3 at freestream, and C-inf smooth floor gradients.

    Expected freestream: H = 295056.136 J/kg, Ma = 0.3; tolerance rtol=1e-12.
    """
    ref = BASELINE_NACA0012
    u = torch.tensor([ref.freestream_velocity[0]], dtype=torch.float64)
    v = torch.tensor([ref.freestream_velocity[1]], dtype=torch.float64)
    T = torch.tensor([ref.t_inf], dtype=torch.float64)

    h = static_enthalpy(T, cp=ref.cp)
    H = total_enthalpy(u, v, T, cp=ref.cp)
    H_nd = total_enthalpy_nondim(u / ref.u_inf, v / ref.u_inf, T / ref.t_inf, ref)
    ma = local_mach(u, v, T, gamma=ref.gamma_thermo, r_gas=ref.r_gas)

    assert math.isclose(float(h.item()), ref.cp * ref.t_inf, rel_tol=1e-14)
    assert math.isclose(float(H.item()), ref.h_ref, rel_tol=1e-12)
    assert math.isclose(float(H_nd.item() * ref.cp * ref.t_inf), float(H.item()), rel_tol=1e-13)
    assert math.isclose(float(ma.item()), 0.3, rel_tol=1e-12)

    raw = torch.tensor([-10.0, 0.0, 5.0], dtype=torch.float64, requires_grad=True)
    guarded = smooth_positive_floor(raw, floor=0.1, beta=1.0)
    assert torch.all(guarded > 0.1)
    loss = guarded.sum()
    loss.backward()
    assert raw.grad is not None and torch.all(raw.grad > 0.0)

    extreme_neg = torch.tensor([-100.0], dtype=torch.float64, requires_grad=True)
    guarded_ext = smooth_positive_floor(extreme_neg, floor=0.1, beta=1.0)
    assert torch.all(guarded_ext >= 0.1) and torch.isfinite(guarded_ext).all()
