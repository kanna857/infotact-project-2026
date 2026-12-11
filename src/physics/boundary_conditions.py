"""Geometric wall-distance calculation and verified boundary-condition residuals.

Kept strictly independent from the Spalart-Allmaras transport equation.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from src.physics.compressible_rans import grad_2d
from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions


def compute_point_to_segment_distance(
    points: torch.Tensor, seg_a: torch.Tensor, seg_b: torch.Tensor
) -> torch.Tensor:
    """Exact Euclidean distance from points (N, 2) to wall line segments (M, 2)."""
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected points (N, 2), got {tuple(points.shape)}")
    if seg_a.shape != seg_b.shape or seg_a.ndim != 2 or seg_a.shape[1] != 2:
        raise ValueError("seg_a and seg_b must both have shape (M, 2)")

    ab = seg_b - seg_a  # (M, 2)
    ab_len_sq = torch.sum(ab * ab, dim=-1, keepdim=True).T.clamp_min(1e-30)  # (1, M)
    ap = points[:, None, :] - seg_a[None, :, :]  # (N, M, 2)
    t = torch.sum(ap * ab[None, :, :], dim=-1) / ab_len_sq  # (N, M)
    t = torch.clamp(t, 0.0, 1.0)
    proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]  # (N, M, 2)
    diff = points[:, None, :] - proj
    dist_sq = torch.sum(diff * diff, dim=-1)
    return torch.sqrt(torch.min(dist_sq, dim=1).values.clamp_min(0.0))


def no_slip_wall_residual(
    u: torch.Tensor,
    v: torch.Tensor,
    nondim: bool = False,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """No-slip stationary wall velocity residual (u, v) = (0, 0)."""
    if nondim:
        return u, v
    return u / ref.u_inf, v / ref.u_inf


def adiabatic_wall_heat_flux_residual(
    coords: torch.Tensor,
    T: torch.Tensor,
    wall_normals: torch.Tensor,
    k_lam: float = BASELINE_NACA0012.k_lam,
    nondim: bool = False,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Adiabatic wall thermal BC: q_n = -k_lam * (grad(T) . n) = 0.

    Returns (dT_dn, q_n) in SI [K/m, W/m^2] if nondim=False, or dimensionless
    (dT*/dn*, q_n*) if nondim=True.
    """
    if wall_normals.shape != coords.shape:
        raise ValueError("wall_normals must match coords shape (N, 2)")
    dT_dx, dT_dy = grad_2d(T, coords)
    dT_dn = dT_dx * wall_normals[:, 0] + dT_dy * wall_normals[:, 1]
    if nondim:
        return dT_dn, -dT_dn / (ref.re_c * ref.pr_ref)
    return dT_dn, -k_lam * dT_dn


def wall_sa_dirichlet_residual(nut: torch.Tensor) -> torch.Tensor:
    """Airfoil wall SA Dirichlet condition: nu_tilde = 0."""
    return nut


def classify_far_field_faces(
    outward_normals: torch.Tensor,
    freestream_dir: Tuple[float, float] = BASELINE_NACA0012.freestream_direction,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Classify zone 14 far-field faces into inflow (d_inf . n < 0) and outflow (d_inf . n >= 0)."""
    if outward_normals.ndim != 2 or outward_normals.shape[1] != 2:
        raise ValueError(f"Expected outward_normals (M, 2), got {tuple(outward_normals.shape)}")
    d_vec = torch.tensor(
        freestream_dir, dtype=outward_normals.dtype, device=outward_normals.device
    )
    dot = torch.sum(outward_normals * d_vec[None, :], dim=-1)
    inflow_mask = dot < 0.0
    outflow_mask = ~inflow_mask
    return inflow_mask, outflow_mask


def far_field_inflow_residual(
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    T: torch.Tensor,
    nut: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
) -> Dict[str, torch.Tensor]:
    """Normalized residuals on far-field inflow faces enforcing verified freestream targets.

    Uses verified Zone 14 inflow nut_ff_inflow = 4.7907e-4 m^2/s (not .cas 1e-4 placeholder).
    """
    u_inf, v_inf = ref.freestream_velocity
    return {
        "u": (u - u_inf) / ref.u_inf,
        "v": (v - v_inf) / ref.u_inf,
        "p": (p - ref.p_inf) / ref.p_scale,
        "T": (T - ref.t_inf) / ref.t_inf,
        "nut": (nut - ref.nut_ff_inflow) / ref.nut_ff_inflow,
    }


def far_field_outflow_residual(
    p: torch.Tensor,
    ref: ReferenceConditions = BASELINE_NACA0012,
    coords: Optional[torch.Tensor] = None,
    outward_normals: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    T: Optional[torch.Tensor] = None,
    nut: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Far-field outflow BC residuals preserving wake extrapolation.

    Unlike inflow faces, outflow faces enforce weak static pressure recovery
    and optional zero-normal-gradient conditions for advected wake variables
    (do NOT clamp outflow nut to freestream nut_ff_inflow).
    """
    out: Dict[str, torch.Tensor] = {"p": (p - ref.p_inf) / ref.p_scale}
    if coords is not None and outward_normals is not None:
        for name, fld, scale in [
            ("dudn", u, ref.u_inf / ref.c),
            ("dvdn", v, ref.u_inf / ref.c),
            ("dTdn", T, ref.t_inf / ref.c),
            ("dnutdn", nut, ref.nut_ff_inflow / ref.c),
        ]:
            if fld is not None:
                gx, gy = grad_2d(fld, coords)
                dn = gx * outward_normals[:, 0] + gy * outward_normals[:, 1]
                out[name] = dn / scale
    return out
