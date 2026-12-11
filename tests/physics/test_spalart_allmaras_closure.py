"""Unit tests for verified Spalart-Allmaras constants and eddy-viscosity closure."""

from __future__ import annotations

import math
import pytest
import torch

from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.spalart_allmaras import (
    SA_CLOSURE_VERIFIED,
    SA_DEFAULTS,
    SA_TRANSPORT_STATUS,
    SA_UNRESOLVED_TERMS,
    sa_chi,
    sa_eddy_viscosity,
    sa_fv1,
    sa_wall_damping_ansatz,
)


def test_sa_constants_and_provisional_transport_metadata() -> None:
    """Verify Fluent .cas SA constants and confirm unresolved transport flags stay explicit."""
    assert SA_CLOSURE_VERIFIED is True
    assert SA_TRANSPORT_STATUS == "PROVISIONAL_INCONCLUSIVE"
    assert "curvature_correction_fr1" in SA_UNRESOLVED_TERMS
    assert SA_DEFAULTS.cv1 == 7.1
    assert SA_DEFAULTS.cb1 == 0.1355
    assert SA_DEFAULTS.cb2 == 0.622
    assert SA_DEFAULTS.sigma == 0.667
    expected_cw1 = 0.1355 / (0.41 ** 2) + (1.0 + 0.622) / 0.667
    assert math.isclose(SA_DEFAULTS.cw1, expected_cw1, rel_tol=1e-14)
    assert math.isclose(SA_DEFAULTS.cw1, 3.2378519247217556, rel_tol=1e-12)


def test_sa_closure_zero_small_half_and_baseline_values() -> None:
    """Verify chi, fv1, mu_t at nut=0, chi=C_v1 (fv1=0.5), small chi, and baseline far-field.

    Baseline far-field inputs: rho=1.22570195 kg/m^3, mu_lam=1.7894e-5 Pa*s, nut=4.79070463e-4 m^2/s.
    Expected: chi ~= 32.81533, mu_t ~= 5.813e-4 Pa*s; tolerance rtol=1e-13.
    """
    ref = BASELINE_NACA0012
    rho = torch.full((4,), ref.rho_inf, dtype=torch.float64)
    mu_lam = torch.full((4,), ref.mu_ref, dtype=torch.float64)
    nut_at_cv1 = SA_DEFAULTS.cv1 * ref.mu_ref / ref.rho_inf
    nut = torch.tensor([0.0, 1e-10, nut_at_cv1, ref.nut_ff_inflow], dtype=torch.float64)

    chi = sa_chi(rho, nut, mu_lam)
    fv1 = sa_fv1(chi, cv1=SA_DEFAULTS.cv1)
    mu_t = sa_eddy_viscosity(rho, nut, mu_lam, cv1=SA_DEFAULTS.cv1)

    assert float(chi[0].item()) == 0.0
    assert float(fv1[0].item()) == 0.0
    assert float(mu_t[0].item()) == 0.0
    # At chi = C_v1, fv1 must equal 0.5 identically
    assert math.isclose(float(fv1[2].item()), 0.5, rel_tol=1e-14)
    assert math.isclose(float(chi[3].item()), 32.81533472692884, rel_tol=1e-12)
    expected_mu_t = (chi ** 3 / (chi ** 3 + SA_DEFAULTS.cv1 ** 3)) * rho * nut
    assert torch.allclose(mu_t, expected_mu_t, rtol=1e-13, atol=1e-24)


def test_sa_fv1_extreme_large_chi_float32_stability_and_autograd() -> None:
    """Verify large-chi float32 stability (no Inf/NaN overflow) and finite backward gradients."""
    chi_large = torch.tensor([1e4, 1e10, 1e12], dtype=torch.float32)
    fv1_large = sa_fv1(chi_large, cv1=SA_DEFAULTS.cv1)
    assert torch.isfinite(fv1_large).all()
    assert torch.allclose(fv1_large, torch.ones_like(fv1_large), atol=1e-6)

    nut = torch.tensor([1e-6, 4.8e-4, 5.0e-3], dtype=torch.float64, requires_grad=True)
    rho = torch.full_like(nut, 1.2)
    mu_lam = torch.full_like(nut, 1.8e-5)
    mu_t = sa_eddy_viscosity(rho, nut, mu_lam)
    loss = mu_t.sum()
    loss.backward()
    assert nut.grad is not None and torch.isfinite(nut.grad).all() and torch.all(nut.grad > 0.0)


def test_sa_rejects_negative_nut_and_wall_ansatz_vanishes_at_wall() -> None:
    """Verify negative nu_tilde fails loudly and wall ansatz yields exact 0 at d=0, >0 at d>0."""
    with pytest.raises(ValueError, match="nut"):
        sa_chi(
            torch.tensor([1.2], dtype=torch.float64),
            torch.tensor([-1e-7], dtype=torch.float64),
            torch.tensor([1.8e-5], dtype=torch.float64),
        )

    d = torch.tensor([0.0, 1e-6, 0.1], dtype=torch.float64)
    raw = torch.tensor([2.0, 2.0, -3.0], dtype=torch.float64)
    out = sa_wall_damping_ansatz(d, raw, d0=0.01)
    assert float(out[0].item()) == 0.0
    assert torch.all(out[1:] > 0.0)
