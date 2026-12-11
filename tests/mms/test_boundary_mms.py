"""MMS verification of wall and far-field boundary-condition operators.

Note: Tests manufactured rectangular boundaries ([0.1, 1.1] x [0.0, 0.8]) with
analytical fields; do not confuse with the actual NACA 0012 baseline CFD BCs.
"""

from __future__ import annotations

import numpy as np
import torch

from manufactured_oracle import eval_torch_fields, get_oracle
from src.physics.boundary_conditions import (
    adiabatic_wall_heat_flux_residual,
    classify_far_field_faces,
    far_field_inflow_residual,
    far_field_outflow_residual,
    no_slip_wall_residual,
    wall_sa_dirichlet_residual,
)
from src.physics.nondimensionalization import BASELINE_NACA0012


def test_manufactured_wall_noslip_adiabatic_and_sa_bc() -> None:
    """Verify wall BCs on y=0 and exact normal derivative dT/dy vs SymPy off-wall."""
    oracle = get_oracle()
    ref = BASELINE_NACA0012

    # 1. Exact wall points at y = 0.0 (normal pointing into fluid +y or outward -y)
    xs = np.linspace(0.1, 1.1, 21, dtype=np.float64)
    ys_wall = np.zeros_like(xs)
    coords_w = torch.tensor(
        np.column_stack([xs, ys_wall]), dtype=torch.float64, requires_grad=True
    )
    x_w, y_w = coords_w[:, 0], coords_w[:, 1]
    u_w = y_w * (50.0 + 5.0 * torch.sin(2.0 * x_w))
    v_w = (y_w ** 2) * (3.0 + torch.cos(x_w))
    T_w = 290.0 + 3.0 * torch.cos(2.0 * x_w) + 4.0 * (y_w ** 2)
    nut_w = 1.0e-3 * y_w * (1.0 + 0.3 * torch.sin(x_w))
    normals_w = torch.tensor(np.column_stack([np.zeros_like(xs), np.ones_like(xs)]), dtype=torch.float64)

    ru, rv = no_slip_wall_residual(u_w, v_w, ref=ref)
    dTdn_w, qn_w = adiabatic_wall_heat_flux_residual(coords_w, T_w, normals_w, k_lam=ref.k_lam)
    r_nut_w = wall_sa_dirichlet_residual(nut_w)

    assert torch.allclose(ru, torch.zeros_like(ru), atol=1e-15)
    assert torch.allclose(rv, torch.zeros_like(rv), atol=1e-15)
    assert torch.allclose(dTdn_w, torch.zeros_like(dTdn_w), atol=1e-15)
    assert torch.allclose(qn_w, torch.zeros_like(qn_w), atol=1e-15)
    assert torch.allclose(r_nut_w, torch.zeros_like(r_nut_w), atol=1e-15)

    # 2. Non-zero off-wall probe line y = 0.25 to verify dT/dy sign and magnitude vs SymPy
    ys_off = np.full_like(xs, 0.25)
    coords_off = torch.tensor(
        np.column_stack([xs, ys_off]), dtype=torch.float64, requires_grad=True
    )
    T_off = 290.0 + 3.0 * torch.cos(2.0 * coords_off[:, 0]) + 4.0 * (coords_off[:, 1] ** 2)
    dTdn_off, qn_off = adiabatic_wall_heat_flux_residual(coords_off, T_off, normals_w, k_lam=ref.k_lam)
    ref_dTdy = oracle.eval_scalar("dT_wall_dy", xs, ys_off)
    assert np.allclose(dTdn_off.detach().numpy(), ref_dTdy, rtol=1e-13, atol=1e-13)
    assert np.allclose(qn_off.detach().numpy(), -ref.k_lam * ref_dTdy, rtol=1e-13, atol=1e-13)


def test_manufactured_farfield_inflow_and_outflow_operators() -> None:
    """Verify face classification and exact normal-gradient outflow operators vs SymPy."""
    ref = BASELINE_NACA0012
    oracle = get_oracle()

    # Rectangle boundaries: left (x=0.1, n=-x), bottom (y=0.0, n=-y), right (x=1.1, n=+x), top (y=0.8, n=+y)
    pts = np.array(
        [[0.1, 0.4], [0.6, 0.0], [1.1, 0.4], [0.6, 0.8]], dtype=np.float64
    )
    norms = np.array(
        [[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64
    )
    normals_t = torch.tensor(norms, dtype=torch.float64)
    inflow, outflow = classify_far_field_faces(normals_t, ref.freestream_direction)
    assert inflow.tolist() == [True, True, False, False]
    assert outflow.tolist() == [False, False, True, True]

    # Verify inflow residual operator against exact uniform target values on inflow faces
    u_inf, v_inf = ref.freestream_velocity
    in_res = far_field_inflow_residual(
        u=torch.full((2,), u_inf, dtype=torch.float64),
        v=torch.full((2,), v_inf, dtype=torch.float64),
        p=torch.full((2,), ref.p_inf, dtype=torch.float64),
        T=torch.full((2,), ref.t_inf, dtype=torch.float64),
        nut=torch.full((2,), ref.nut_ff_inflow, dtype=torch.float64),
        ref=ref,
    )
    for val in in_res.values():
        assert torch.allclose(val, torch.zeros_like(val), atol=1e-14)

    # Verify outflow normal-gradient AD operator on manufactured fields at outflow points
    coords_out = torch.tensor(pts[outflow.numpy()], dtype=torch.float64, requires_grad=True)
    norms_out = normals_t[outflow]
    flds_out = eval_torch_fields(coords_out)
    out_res = far_field_outflow_residual(
        p=flds_out["p"],
        ref=ref,
        coords=coords_out,
        outward_normals=norms_out,
        u=flds_out["u"],
        v=flds_out["v"],
        T=flds_out["T"],
    )

    xo, yo = pts[outflow.numpy(), 0], pts[outflow.numpy(), 1]
    nx_o, ny_o = norms[outflow.numpy(), 0], norms[outflow.numpy(), 1]
    exp_dudn = (oracle.eval_scalar("du_dx", xo, yo) * nx_o + oracle.eval_scalar("du_dy", xo, yo) * ny_o) / (ref.u_inf / ref.c)
    exp_dvdn = (oracle.eval_scalar("dv_dx", xo, yo) * nx_o + oracle.eval_scalar("dv_dy", xo, yo) * ny_o) / (ref.u_inf / ref.c)
    exp_dTdn = (oracle.eval_scalar("dT_dx", xo, yo) * nx_o + oracle.eval_scalar("dT_dy", xo, yo) * ny_o) / (ref.t_inf / ref.c)

    assert np.allclose(out_res["dudn"].detach().numpy(), exp_dudn, rtol=1e-12, atol=1e-12)
    assert np.allclose(out_res["dvdn"].detach().numpy(), exp_dvdn, rtol=1e-12, atol=1e-12)
    assert np.allclose(out_res["dTdn"].detach().numpy(), exp_dTdn, rtol=1e-12, atol=1e-12)
