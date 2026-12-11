"""2D steady compressible RANS continuity and momentum autograd operators."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from src.physics.nondimensionalization import BASELINE_NACA0012, ReferenceConditions


def grad_2d(field: torch.Tensor, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute first-order spatial derivatives (df/dx, df/dy) with create_graph=True."""
    if not coords.requires_grad:
        raise ValueError("coords tensor must have requires_grad=True for AD derivatives.")
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected coords shape (N, 2), got {tuple(coords.shape)}")
    f = field.reshape(-1)
    if not f.requires_grad:
        zeros = torch.zeros_like(coords[:, 0])
        return zeros, zeros
    grads = torch.autograd.grad(
        f,
        coords,
        grad_outputs=torch.ones_like(f),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grads is None:
        zeros = torch.zeros_like(coords[:, 0])
        return zeros, zeros
    return grads[:, 0], grads[:, 1]


def divergence_2d(
    fx: torch.Tensor, fy: torch.Tensor, coords: torch.Tensor
) -> torch.Tensor:
    """Compute 2D divergence d(fx)/dx + d(fy)/dy via PyTorch autograd."""
    dfx_dx, _ = grad_2d(fx, coords)
    _, dfy_dy = grad_2d(fy, coords)
    return dfx_dx + dfy_dy


def viscous_stress_tensor_2d(
    du_dx: torch.Tensor,
    du_dy: torch.Tensor,
    dv_dx: torch.Tensor,
    dv_dy: torch.Tensor,
    mu_eff: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2D compressible Stokes-hypothesis viscous stresses (tau_xx, tau_xy, tau_yy)."""
    div_u = du_dx + dv_dy
    two_thirds_div = (2.0 / 3.0) * div_u
    tau_xx = mu_eff * (2.0 * du_dx - two_thirds_div)
    tau_yy = mu_eff * (2.0 * dv_dy - two_thirds_div)
    tau_xy = mu_eff * (du_dy + dv_dx)
    return tau_xx, tau_xy, tau_yy


def continuity_flux(
    rho: torch.Tensor, u: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Conservative mass flux vector (rho*u, rho*v)."""
    return rho * u, rho * v


def momentum_fluxes(
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    tau_xx: torch.Tensor,
    tau_xy: torch.Tensor,
    tau_yy: torch.Tensor,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Conservative X- and Y-momentum total flux vectors."""
    fx_mx = rho * (u ** 2) + p - tau_xx
    fy_mx = rho * u * v - tau_xy
    fx_my = rho * u * v - tau_xy
    fy_my = rho * (v ** 2) + p - tau_yy
    return (fx_mx, fy_mx), (fx_my, fy_my)


def continuity_residual(
    coords: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    ref: Optional[ReferenceConditions] = None,
    scale_si_to_nondim: bool = False,
) -> torch.Tensor:
    """Steady compressible continuity residual div(rho * u) = 0."""
    fx, fy = continuity_flux(rho, u, v)
    res = divergence_2d(fx, fy, coords)
    if scale_si_to_nondim:
        r = BASELINE_NACA0012 if ref is None else ref
        return res / r.mass_residual_scale
    return res


def momentum_residuals(
    coords: torch.Tensor,
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    mu_eff: torch.Tensor,
    nondim: bool = False,
    ref: ReferenceConditions = BASELINE_NACA0012,
    scale_si_to_nondim: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Steady 2D compressible RANS X- and Y-momentum conservative residuals.

    If nondim=True, inputs are dimensionless (coords=(x*,y*), rho*, u*, v*, p'*, mu_eff*),
    and viscous stress is divided by Re_c cleanly.
    """
    du_dx, du_dy = grad_2d(u, coords)
    dv_dx, dv_dy = grad_2d(v, coords)
    mu_factor = (mu_eff / ref.re_c) if nondim else mu_eff
    tau_xx, tau_xy, tau_yy = viscous_stress_tensor_2d(
        du_dx, du_dy, dv_dx, dv_dy, mu_factor
    )
    (fx_mx, fy_mx), (fx_my, fy_my) = momentum_fluxes(
        rho, u, v, p, tau_xx, tau_xy, tau_yy
    )
    r_x = divergence_2d(fx_mx, fy_mx, coords)
    r_y = divergence_2d(fx_my, fy_my, coords)
    if (not nondim) and scale_si_to_nondim:
        return r_x / ref.momentum_residual_scale, r_y / ref.momentum_residual_scale
    return r_x, r_y
