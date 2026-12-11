"""Unit tests for Sutherland viscosity and effective thermal conductivity."""

from __future__ import annotations

import math
import pytest
import torch

from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.transport_properties import (
    SUTHERLAND_MU0,
    SUTHERLAND_S,
    SUTHERLAND_T0,
    effective_conductivity_nondim_coeff,
    effective_thermal_conductivity,
    effective_viscosity,
    sutherland_viscosity,
    sutherland_viscosity_nondim,
)


def test_sutherland_viscosity_analytical_float64() -> None:
    """Verify Sutherland viscosity at T0=273.11 K and suction/far-field T against closed form.

    Input: T = [246.98, 273.11, 288.0, 293.35] K.
    At T = 273.11 K, formula reduces identically to mu0 = 1.716e-5 Pa*s.
    Tolerance: rtol=1e-14, atol=1e-19 Pa*s.
    """
    T = torch.tensor([246.98, SUTHERLAND_T0, 288.0, 293.35], dtype=torch.float64)
    mu = sutherland_viscosity(T)
    assert math.isclose(float(mu[1].item()), SUTHERLAND_MU0, rel_tol=1e-15, abs_tol=1e-20)

    expected = torch.tensor(
        [
            SUTHERLAND_MU0
            * ((val / SUTHERLAND_T0) ** 1.5)
            * ((SUTHERLAND_T0 + SUTHERLAND_S) / (val + SUTHERLAND_S))
            for val in [246.98, SUTHERLAND_T0, 288.0, 293.35]
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(mu, expected, rtol=1e-14, atol=1e-19)

    mu_nd = sutherland_viscosity_nondim(T / BASELINE_NACA0012.t_inf)
    assert torch.allclose(mu_nd * BASELINE_NACA0012.mu_ref, mu, rtol=1e-14, atol=1e-19)


def test_effective_viscosity_and_conductivity_consistency() -> None:
    """Verify mu_eff and k_eff = k_lam + cp*mu_t/Pr_t match both SI and dimensionless scales.

    Inputs: mu_lam = 1.7894e-5 Pa*s, mu_t = [0.0, 5.813e-4, 1.85e-2] Pa*s.
    Expected laminar k_eff(mu_t=0) = 0.0242 W/(m*K). Tolerance: rtol=1e-13.
    """
    ref = BASELINE_NACA0012
    mu_lam = torch.full((3,), ref.mu_ref, dtype=torch.float64)
    mu_t = torch.tensor([0.0, 5.813e-4, 1.85e-2], dtype=torch.float64)

    mu_eff = effective_viscosity(mu_lam, mu_t)
    assert torch.allclose(mu_eff, mu_lam + mu_t, rtol=1e-15)

    k_eff = effective_thermal_conductivity(mu_t, k_lam=ref.k_lam, cp=ref.cp, pr_t=ref.pr_t)
    assert math.isclose(float(k_eff[0].item()), ref.k_lam, rel_tol=1e-15)
    expected_k2 = ref.k_lam + ref.cp * 1.85e-2 / ref.pr_t
    assert math.isclose(float(k_eff[2].item()), expected_k2, rel_tol=1e-14)

    # Check exact dimensionless equivalence: k_eff / (rho_inf * u_inf * c * cp) == coeff_nd
    k_nd_from_si = k_eff / (ref.rho_inf * ref.u_inf * ref.c * ref.cp)
    k_nd_coeff = effective_conductivity_nondim_coeff(mu_t / ref.mu_ref, ref)
    assert torch.allclose(k_nd_from_si, k_nd_coeff, rtol=1e-13, atol=1e-18)


def test_sutherland_rejects_nonpositive_temperature() -> None:
    """Ensure non-positive temperatures fail loudly instead of producing NaN fractional powers."""
    with pytest.raises(ValueError, match="Temperature"):
        sutherland_viscosity(torch.tensor([288.0, 0.0], dtype=torch.float64))
