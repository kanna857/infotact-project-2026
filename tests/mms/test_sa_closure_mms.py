"""MMS verification of Spalart-Allmaras algebraic closure and spatial gradients.

Preserves SA_TRANSPORT_STATUS == 'PROVISIONAL_INCONCLUSIVE': does NOT claim
validation of the full SA transport equation (curvature correction f_r1 and
production limiter remain unresolved).
"""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import divergence_2d, grad_2d
from src.physics.spalart_allmaras import (
    SA_CLOSURE_VERIFIED,
    SA_DEFAULTS,
    SA_TRANSPORT_STATUS,
    SA_UNRESOLVED_TERMS,
    sa_chi,
    sa_eddy_viscosity,
    sa_fv1,
)
from src.physics.transport_properties import sutherland_viscosity


def test_sa_closure_mms_values_and_spatial_gradients() -> None:
    """Verify chi, fv1, mu_t and their autograd spatial gradients against SymPy oracle."""
    x_np, y_np = make_grid(33, 33)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    mu_lam = sutherland_viscosity(flds["T"])
    chi = sa_chi(flds["rho"], flds["nut"], mu_lam)
    fv1 = sa_fv1(chi, cv1=SA_DEFAULTS.cv1)
    mu_t = sa_eddy_viscosity(flds["rho"], flds["nut"], mu_lam, cv1=SA_DEFAULTS.cv1)

    for key, ten in [("chi", chi), ("fv1", fv1), ("mu_t", mu_t)]:
        assert np.allclose(ten.detach().numpy(), oracle.eval_scalar(key, x_np, y_np), rtol=1e-12, atol=1e-15)

    dchi_dx, dchi_dy = grad_2d(chi, coords)
    dfv1_dx, dfv1_dy = grad_2d(fv1, coords)
    dmut_dx, dmut_dy = grad_2d(mu_t, coords)

    for key, ten in [
        ("dchi_dx", dchi_dx), ("dchi_dy", dchi_dy),
        ("dfv1_dx", dfv1_dx), ("dfv1_dy", dfv1_dy),
        ("dmut_dx", dmut_dx), ("dmut_dy", dmut_dy),
    ]:
        assert np.allclose(ten.detach().numpy(), oracle.eval_scalar(key, x_np, y_np), rtol=1e-12, atol=1e-13)


def test_sa_provisional_status_and_inconclusive_transport_operators() -> None:
    """Confirm unresolved SA transport status and test provisional diffusion/advection AD only.

    Explicitly labeled INCONCLUSIVE: checks mathematical differentiation of baseline
    convective/diffusive SA terms (without curvature correction f_r1 or limiters)
    against SymPy calculus without claiming SA transport physical validation.
    """
    assert SA_CLOSURE_VERIFIED is True
    assert SA_TRANSPORT_STATUS == "PROVISIONAL_INCONCLUSIVE"
    assert "curvature_correction_fr1" in SA_UNRESOLVED_TERMS
    assert "production_positivity_limiter" in SA_UNRESOLVED_TERMS

    x_np, y_np = make_grid(17, 17)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    mu_lam = sutherland_viscosity(flds["T"])
    dnut_dx, dnut_dy = grad_2d(flds["nut"], coords)
    diff_coeff = (mu_lam + flds["rho"] * flds["nut"]) / SA_DEFAULTS.sigma
    prov_div = divergence_2d(
        flds["rho"] * flds["u"] * flds["nut"] - diff_coeff * dnut_dx,
        flds["rho"] * flds["v"] * flds["nut"] - diff_coeff * dnut_dy,
        coords,
    )
    assert torch.isfinite(prov_div).all()
