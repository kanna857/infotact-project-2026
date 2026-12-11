"""Unit tests for wall-distance geometry (independent of SA) and boundary conditions."""

from __future__ import annotations

import math
import torch

from src.physics.boundary_conditions import (
    adiabatic_wall_heat_flux_residual,
    classify_far_field_faces,
    compute_point_to_segment_distance,
    far_field_inflow_residual,
    far_field_outflow_residual,
    no_slip_wall_residual,
    wall_sa_dirichlet_residual,
)
from src.physics.nondimensionalization import BASELINE_NACA0012


def test_geometric_wall_distance_on_wall_and_off_wall() -> None:
    """Verify geometric point-to-segment distance gives 0 on wall and exact d > 0 off wall.

    Wall segments: [(0,0)->(1,0)] and [(1,0)->(2,1)].
    Test points:
      (0.5, 0.0)   -> 0.0 m (on wall)
      (0.5, 0.25)  -> 0.25 m (perpendicular above horizontal wall)
      (-0.3, 0.4)  -> 0.5 m (distance to endpoint (0,0))
    Tolerance: atol=1e-14 m.
    """
    seg_a = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    seg_b = torch.tensor([[1.0, 0.0], [2.0, 1.0]], dtype=torch.float64)
    pts = torch.tensor([[0.5, 0.0], [0.5, 0.25], [-0.3, 0.4]], dtype=torch.float64)

    dists = compute_point_to_segment_distance(pts, seg_a, seg_b)
    expected = torch.tensor([0.0, 0.25, 0.5], dtype=torch.float64)
    assert dists[0].item() == 0.0
    assert torch.all(dists[1:] > 0.0)
    assert torch.allclose(dists, expected, rtol=1e-13, atol=1e-14)


def test_no_slip_adiabatic_and_sa_wall_boundary_conditions() -> None:
    """Verify no-slip u=v=0, adiabatic q_n=-k_lam*dT/dn=0, and wall nu_tilde=0 residuals.

    Case A: T = 290 + 5*x^2 on horizontal wall n=(0, 1) => dT/dn = 0, q_n = 0 [W/m^2].
    Case B: T = 290 + 10*y on horizontal wall n=(0, 1) => dT/dn = 10 K/m, q_n = -10*k_lam W/m^2.
    """
    ref = BASELINE_NACA0012
    ru, rv = no_slip_wall_residual(
        torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64), ref=ref
    )
    assert torch.allclose(ru, torch.zeros(2, dtype=torch.float64), atol=1e-15)
    assert torch.allclose(rv, torch.zeros(2, dtype=torch.float64), atol=1e-15)
    assert torch.allclose(
        wall_sa_dirichlet_residual(torch.zeros(2, dtype=torch.float64)),
        torch.zeros(2, dtype=torch.float64),
        atol=1e-15,
    )

    coords = torch.tensor([[0.1, 0.0], [0.3, 0.0]], dtype=torch.float64, requires_grad=True)
    normals = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)

    T_adiab = 290.0 + 5.0 * (coords[:, 0] ** 2)
    dTdn_a, qn_a = adiabatic_wall_heat_flux_residual(coords, T_adiab, normals, k_lam=ref.k_lam)
    assert torch.allclose(dTdn_a, torch.zeros_like(dTdn_a), atol=1e-14)
    assert torch.allclose(qn_a, torch.zeros_like(qn_a), atol=1e-14)

    T_flux = 290.0 + 10.0 * coords[:, 1]
    dTdn_b, qn_b = adiabatic_wall_heat_flux_residual(coords, T_flux, normals, k_lam=ref.k_lam)
    assert torch.allclose(dTdn_b, torch.full_like(dTdn_b, 10.0), rtol=1e-13)
    assert torch.allclose(qn_b, torch.full_like(qn_b, -10.0 * ref.k_lam), rtol=1e-13)


def test_far_field_inflow_vs_outflow_classification_and_turbulence_targets() -> None:
    """Verify inflow/outflow separation at AoA=10 deg and verified inflow nut target.

    Face 0 outward normal (-cos10, -sin10): inflow (dot = -1 < 0).
    Face 1 outward normal (+cos10, +sin10): outflow (dot = +1 > 0).
    On inflow face, nut_ff = 4.790704628770029e-4 m^2/s must yield zero residual (not 1e-4!).
    On outflow face, wake nut = 1.48e-2 m^2/s must NOT be penalized toward freestream nut.
    """
    ref = BASELINE_NACA0012
    ca, sa = ref.freestream_direction
    normals = torch.tensor([[-ca, -sa], [ca, sa]], dtype=torch.float64)
    inflow, outflow = classify_far_field_faces(normals, ref.freestream_direction)
    assert inflow.tolist() == [True, False]
    assert outflow.tolist() == [False, True]

    u_inf, v_inf = ref.freestream_velocity
    res_in = far_field_inflow_residual(
        u=torch.tensor([u_inf], dtype=torch.float64),
        v=torch.tensor([v_inf], dtype=torch.float64),
        p=torch.tensor([ref.p_inf], dtype=torch.float64),
        T=torch.tensor([ref.t_inf], dtype=torch.float64),
        nut=torch.tensor([ref.nut_ff_inflow], dtype=torch.float64),
        ref=ref,
    )
    for k, val in res_in.items():
        assert torch.allclose(val, torch.zeros_like(val), atol=1e-14), f"inflow {k} failed"

    # Confirm .cas placeholder 1e-4 gives large ~0.79 relative discrepancy on inflow
    res_in_wrong = far_field_inflow_residual(
        u=torch.tensor([u_inf], dtype=torch.float64),
        v=torch.tensor([v_inf], dtype=torch.float64),
        p=torch.tensor([ref.p_inf], dtype=torch.float64),
        T=torch.tensor([ref.t_inf], dtype=torch.float64),
        nut=torch.tensor([1e-4], dtype=torch.float64),
        ref=ref,
    )
    assert math.isclose(float(torch.abs(res_in_wrong["nut"]).item()), 0.79126, rel_tol=1e-3)

    # Outflow face: wake nu_tilde = 0.0148 m^2/s passes cleanly with d(nut)/dn = 0 & p = p_inf
    coords_out = torch.tensor([[65.0, 10.0]], dtype=torch.float64, requires_grad=True)
    n_out = torch.tensor([[ca, sa]], dtype=torch.float64)
    nut_wake = torch.full_like(coords_out[:, 0], 0.0148)
    p_out = torch.full_like(coords_out[:, 0], ref.p_inf)
    res_out = far_field_outflow_residual(
        p=p_out, ref=ref, coords=coords_out, outward_normals=n_out, nut=nut_wake
    )
    assert torch.allclose(res_out["p"], torch.zeros_like(p_out), atol=1e-14)
    assert torch.allclose(res_out["dnutdn"], torch.zeros_like(p_out), atol=1e-14)
