"""MMS verification of 2D steady compressible continuity operator."""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import continuity_flux, continuity_residual
from src.physics.nondimensionalization import (
    BASELINE_NACA0012,
    nondimensionalize_coords,
    nondimensionalize_density,
    nondimensionalize_velocity,
)


def test_continuity_mms_flux_and_residual() -> None:
    """Verify continuity flux components and residual R_c = div(rho*u) vs SymPy oracle."""
    x_np, y_np = make_grid(33, 33)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    fx, fy = continuity_flux(flds["rho"], flds["u"], flds["v"])
    res = continuity_residual(coords, flds["rho"], flds["u"], flds["v"])

    assert res.shape == (33 * 33,)
    assert np.allclose(fx.detach().numpy(), oracle.eval_scalar("cont_fx", x_np, y_np), rtol=1e-14)
    assert np.allclose(fy.detach().numpy(), oracle.eval_scalar("cont_fy", x_np, y_np), rtol=1e-14)

    ref_rc = oracle.eval_scalar("res_cont", x_np, y_np)
    assert np.allclose(res.detach().numpy(), ref_rc, rtol=1e-13, atol=1e-12)


def test_continuity_mms_nondimensional_consistency() -> None:
    """Verify dimensionless continuity residual equals SI residual / mass_residual_scale."""
    ref = BASELINE_NACA0012
    x_np, y_np = make_grid(25, 25)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    rc_scaled = continuity_residual(
        coords, flds["rho"], flds["u"], flds["v"], ref=ref, scale_si_to_nondim=True
    )

    xs, ys = nondimensionalize_coords(
        torch.tensor(x_np, dtype=torch.float64), torch.tensor(y_np, dtype=torch.float64), ref
    )
    coords_nd = torch.stack([xs, ys], dim=1).requires_grad_(True)
    f_nd = eval_torch_fields(coords_nd * ref.c)
    rho_nd = nondimensionalize_density(f_nd["rho"], ref)
    u_nd, v_nd = nondimensionalize_velocity(f_nd["u"], f_nd["v"], ref)
    rc_nd = continuity_residual(coords_nd, rho_nd, u_nd, v_nd)

    assert torch.allclose(rc_nd, rc_scaled.detach(), rtol=1e-12, atol=1e-12)
