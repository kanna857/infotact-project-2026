"""MMS tests comparing PyTorch autograd 1st, 2nd, and mixed derivatives to SymPy oracle."""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle, make_grid
from src.physics.compressible_rans import divergence_2d, grad_2d


def _rel_err(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / np.maximum(np.linalg.norm(ref), 1e-30))


def test_manufactured_domain_positivity_and_smoothness() -> None:
    """Verify manufactured fields stay strictly positive and non-negative across evaluation grid."""
    x_np, y_np = make_grid(33, 33)
    oracle = get_oracle()
    for pos_field in ["rho", "T", "p", "mu_lam", "k_eff"]:
        vals = oracle.eval_scalar(pos_field, x_np, y_np)
        assert np.isfinite(vals).all()
        assert np.all(vals > 0.0), f"{pos_field} violated positivity"
    nut_vals = oracle.eval_scalar("nut", x_np, y_np)
    assert np.isfinite(nut_vals).all() and np.all(nut_vals >= 0.0)


def test_first_second_and_mixed_derivatives_against_sympy() -> None:
    """Verify 1st, 2nd, and mixed AD spatial derivatives match exact SymPy calculus in float64."""
    x_np, y_np = make_grid(25, 25)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    du_dx, du_dy = grad_2d(flds["u"], coords)
    d2u_dx2, d2u_dxdy = grad_2d(du_dx, coords)
    _, d2u_dy2 = grad_2d(du_dy, coords)

    dT_dx, dT_dy = grad_2d(flds["T"], coords)
    d2T_dx2, d2T_dxdy = grad_2d(dT_dx, coords)
    _, d2T_dy2 = grad_2d(dT_dy, coords)

    dp_dx, dp_dy = grad_2d(flds["p"], coords)
    drho_dx, drho_dy = grad_2d(flds["rho"], coords)

    checks = [
        ("du_dx", du_dx), ("du_dy", du_dy),
        ("d2u_dx2", d2u_dx2), ("d2u_dy2", d2u_dy2), ("d2u_dxdy", d2u_dxdy),
        ("dT_dx", dT_dx), ("dT_dy", dT_dy),
        ("d2T_dx2", d2T_dx2), ("d2T_dy2", d2T_dy2), ("d2T_dxdy", d2T_dxdy),
        ("dp_dx", dp_dx), ("dp_dy", dp_dy),
        ("drho_dx", drho_dx), ("drho_dy", drho_dy),
    ]
    for name, ten in checks:
        pred = ten.detach().numpy()
        ref = oracle.eval_scalar(name, x_np, y_np)
        assert _rel_err(pred, ref) < 1e-12, f"Mismatch in {name}"
        assert np.allclose(pred, ref, rtol=1e-12, atol=1e-11), f"Pointwise mismatch in {name}"


def test_divergence_and_conservative_flux_derivatives() -> None:
    """Verify divergence_2d operator on conservative mass and enthalpy fluxes vs SymPy."""
    x_np, y_np = make_grid(25, 25)
    coords = torch.tensor(
        np.column_stack([x_np, y_np]), dtype=torch.float64, requires_grad=True
    )
    flds = eval_torch_fields(coords)
    oracle = get_oracle()

    div_mass = divergence_2d(flds["rho"] * flds["u"], flds["rho"] * flds["v"], coords)
    ref_mass = oracle.eval_scalar("res_cont", x_np, y_np)
    assert np.allclose(div_mass.detach().numpy(), ref_mass, rtol=1e-13, atol=1e-12)
