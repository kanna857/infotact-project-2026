"""Independent SymPy + NumPy (non-PyTorch) Method of Manufactured Solutions oracle.

All analytical fields, first/second/mixed spatial derivatives, constitutive laws,
conservative fluxes, and PDE residuals here are computed purely via SymPy
symbolic differentiation and evaluated in NumPy float64—completely independent
of PyTorch autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import sympy as sp
import torch

from src.physics.nondimensionalization import BASELINE_NACA0012
from src.physics.spalart_allmaras import SA_DEFAULTS
from src.physics.transport_properties import SUTHERLAND_MU0, SUTHERLAND_S, SUTHERLAND_T0

DOMAIN_X = (0.1, 1.1)
DOMAIN_Y = (0.0, 0.8)


@dataclass
class ManufacturedSymbolicSystem:
    """Compiled NumPy float64 evaluators for smooth analytical fields & exact derivatives."""

    x_sym: sp.Symbol
    y_sym: sp.Symbol
    exprs: Dict[str, sp.Expr]
    funcs: Dict[str, object]

    def eval_scalar(self, key: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        val = self.funcs[key](x, y)
        return np.broadcast_to(np.asarray(val, dtype=np.float64), x.shape).copy()


def _build_symbolic_system() -> ManufacturedSymbolicSystem:
    x, y = sp.symbols("x y", real=True)
    ref = BASELINE_NACA0012

    # Smooth strictly positive manufactured interior fields over [0.1, 1.1] x [0.0, 0.8]
    rho = 1.15 + 0.12 * sp.sin(2 * x) * sp.cos(sp.Rational(3, 2) * y) + sp.Rational(1, 20) * sp.exp(-sp.Rational(2, 5) * x)
    u = 85.0 + 12.0 * sp.sin(sp.Rational(9, 5) * x + sp.Rational(3, 10)) * sp.cos(sp.Rational(21, 10) * y) + 4.0 * x * y
    v = 14.0 + 6.0 * sp.cos(sp.Rational(3, 2) * x) * sp.sin(sp.Rational(11, 5) * y - sp.Rational(1, 5)) + sp.Rational(5, 2) * (y ** 2)
    p = 101325.0 + 3200.0 * sp.cos(sp.Rational(17, 10) * x) * sp.sin(sp.Rational(19, 10) * y + sp.Rational(2, 5)) - 450.0 * (x ** 2)
    T = 285.0 + 9.5 * sp.sin(sp.Rational(8, 5) * x - sp.Rational(1, 10)) * sp.cos(sp.Rational(7, 5) * y) + 3.0 * sp.exp(-sp.Rational(1, 2) * y)
    nut = 4.5e-4 * (1.0 + 0.55 * sp.sin(2 * x) * sp.sin(sp.Rational(5, 2) * y + sp.Rational(3, 10)) + 0.25 * (x ** 2) * sp.exp(-sp.Rational(3, 10) * y))

    # Constitutive transport laws (Sutherland, SA closure, effective viscosity & conductivity)
    mu0 = sp.Float(SUTHERLAND_MU0)
    T0 = sp.Float(SUTHERLAND_T0)
    S_suth = sp.Float(SUTHERLAND_S)
    mu_lam = mu0 * ((T / T0) ** sp.Rational(3, 2)) * ((T0 + S_suth) / (T + S_suth))

    chi = (rho * nut) / mu_lam
    cv1_3 = sp.Float(SA_DEFAULTS.cv1 ** 3)
    fv1 = (chi ** 3) / (chi ** 3 + cv1_3)
    mu_t = rho * nut * fv1
    mu_eff = mu_lam + mu_t
    k_eff = sp.Float(ref.k_lam) + (sp.Float(ref.cp) / sp.Float(ref.pr_t)) * mu_t

    # Exact first, second, mixed derivatives
    du_dx, du_dy = sp.diff(u, x), sp.diff(u, y)
    dv_dx, dv_dy = sp.diff(v, x), sp.diff(v, y)
    dT_dx, dT_dy = sp.diff(T, x), sp.diff(T, y)
    dp_dx, dp_dy = sp.diff(p, x), sp.diff(p, y)
    drho_dx, drho_dy = sp.diff(rho, x), sp.diff(rho, y)

    d2u_dx2, d2u_dy2, d2u_dxdy = sp.diff(du_dx, x), sp.diff(du_dy, y), sp.diff(du_dx, y)
    d2T_dx2, d2T_dy2, d2T_dxdy = sp.diff(dT_dx, x), sp.diff(dT_dy, y), sp.diff(dT_dx, y)

    # Continuity residual
    cont_fx = rho * u
    cont_fy = rho * v
    res_cont = sp.diff(cont_fx, x) + sp.diff(cont_fy, y)

    # Compressible viscous stress tensor
    div_u = du_dx + dv_dy
    tau_xx = mu_eff * (2 * du_dx - sp.Rational(2, 3) * div_u)
    tau_yy = mu_eff * (2 * dv_dy - sp.Rational(2, 3) * div_u)
    tau_xy = mu_eff * (du_dy + dv_dx)

    # Momentum fluxes & decomposed terms
    conv_mx_x, conv_mx_y = rho * (u ** 2), rho * u * v
    conv_my_x, conv_my_y = rho * u * v, rho * (v ** 2)
    div_conv_mx = sp.diff(conv_mx_x, x) + sp.diff(conv_mx_y, y)
    div_conv_my = sp.diff(conv_my_x, x) + sp.diff(conv_my_y, y)
    div_tau_x = sp.diff(tau_xx, x) + sp.diff(tau_xy, y)
    div_tau_y = sp.diff(tau_xy, x) + sp.diff(tau_yy, y)
    res_momx = div_conv_mx + dp_dx - div_tau_x
    res_momy = div_conv_my + dp_dy - div_tau_y

    # Total Energy fluxes & residual
    H = sp.Float(ref.cp) * T + sp.Rational(1, 2) * (u ** 2 + v ** 2)
    e_conv_x, e_conv_y = rho * u * H, rho * v * H
    e_cond_x, e_cond_y = -k_eff * dT_dx, -k_eff * dT_dy
    e_visc_x, e_visc_y = -(u * tau_xx + v * tau_xy), -(u * tau_xy + v * tau_yy)

    div_e_conv = sp.diff(e_conv_x, x) + sp.diff(e_conv_y, y)
    div_e_cond = sp.diff(e_cond_x, x) + sp.diff(e_cond_y, y)
    div_e_visc = sp.diff(e_visc_x, x) + sp.diff(e_visc_y, y)
    res_energy = div_e_conv + div_e_cond + div_e_visc

    # SA closure derivatives
    dmut_dx, dmut_dy = sp.diff(mu_t, x), sp.diff(mu_t, y)
    dchi_dx, dchi_dy = sp.diff(chi, x), sp.diff(chi, y)
    dfv1_dx, dfv1_dy = sp.diff(fv1, x), sp.diff(fv1, y)

    # Manufactured wall-compatible fields (y = 0 wall, y > 0 interior)
    u_wall = y * (50.0 + 5.0 * sp.sin(2 * x))
    v_wall = (y ** 2) * (3.0 + sp.cos(x))
    T_wall = 290.0 + 3.0 * sp.cos(2 * x) + 4.0 * (y ** 2)
    nut_wall = 1.0e-3 * y * (1.0 + 0.3 * sp.sin(x))
    dT_wall_dy = sp.diff(T_wall, y)

    exprs = {
        "rho": rho, "u": u, "v": v, "p": p, "T": T, "nut": nut,
        "mu_lam": mu_lam, "chi": chi, "fv1": fv1, "mu_t": mu_t, "mu_eff": mu_eff, "k_eff": k_eff,
        "du_dx": du_dx, "du_dy": du_dy, "dv_dx": dv_dx, "dv_dy": dv_dy,
        "dT_dx": dT_dx, "dT_dy": dT_dy, "dp_dx": dp_dx, "dp_dy": dp_dy,
        "drho_dx": drho_dx, "drho_dy": drho_dy,
        "d2u_dx2": d2u_dx2, "d2u_dy2": d2u_dy2, "d2u_dxdy": d2u_dxdy,
        "d2T_dx2": d2T_dx2, "d2T_dy2": d2T_dy2, "d2T_dxdy": d2T_dxdy,
        "tau_xx": tau_xx, "tau_xy": tau_xy, "tau_yy": tau_yy,
        "cont_fx": cont_fx, "cont_fy": cont_fy, "res_cont": res_cont,
        "div_conv_mx": div_conv_mx, "div_conv_my": div_conv_my,
        "div_tau_x": div_tau_x, "div_tau_y": div_tau_y,
        "res_momx": res_momx, "res_momy": res_momy,
        "H": H,
        "e_conv_x": e_conv_x, "e_conv_y": e_conv_y,
        "e_cond_x": e_cond_x, "e_cond_y": e_cond_y,
        "e_visc_x": e_visc_x, "e_visc_y": e_visc_y,
        "div_e_conv": div_e_conv, "div_e_cond": div_e_cond, "div_e_visc": div_e_visc,
        "res_energy": res_energy,
        "dmut_dx": dmut_dx, "dmut_dy": dmut_dy,
        "dchi_dx": dchi_dx, "dchi_dy": dchi_dy,
        "dfv1_dx": dfv1_dx, "dfv1_dy": dfv1_dy,
        "u_wall": u_wall, "v_wall": v_wall, "T_wall": T_wall, "nut_wall": nut_wall,
        "dT_wall_dy": dT_wall_dy,
    }
    funcs = {name: sp.lambdify((x, y), expr, modules="numpy") for name, expr in exprs.items()}
    return ManufacturedSymbolicSystem(x_sym=x, y_sym=y, exprs=exprs, funcs=funcs)


_ORACLE: ManufacturedSymbolicSystem | None = None


def get_oracle() -> ManufacturedSymbolicSystem:
    global _ORACLE
    if _ORACLE is None:
        _ORACLE = _build_symbolic_system()
    return _ORACLE


def make_grid(nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic uniform 2D grid over [0.1, 1.1] x [0.0, 0.8] m."""
    xs = np.linspace(DOMAIN_X[0], DOMAIN_X[1], nx, dtype=np.float64)
    ys = np.linspace(DOMAIN_Y[0], DOMAIN_Y[1], ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return xx.ravel(), yy.ravel()


def eval_torch_fields(
    coords: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Construct differentiable PyTorch manufactured fields from coords (N, 2) in float64."""
    x, y = coords[:, 0], coords[:, 1]
    rho = 1.15 + 0.12 * torch.sin(2.0 * x) * torch.cos(1.5 * y) + 0.05 * torch.exp(-0.4 * x)
    u = 85.0 + 12.0 * torch.sin(1.8 * x + 0.3) * torch.cos(2.1 * y) + 4.0 * x * y
    v = 14.0 + 6.0 * torch.cos(1.5 * x) * torch.sin(2.2 * y - 0.2) + 2.5 * (y ** 2)
    p = 101325.0 + 3200.0 * torch.cos(1.7 * x) * torch.sin(1.9 * y + 0.4) - 450.0 * (x ** 2)
    T = 285.0 + 9.5 * torch.sin(1.6 * x - 0.1) * torch.cos(1.4 * y) + 3.0 * torch.exp(-0.5 * y)
    nut = 4.5e-4 * (
        1.0
        + 0.55 * torch.sin(2.0 * x) * torch.sin(2.5 * y + 0.3)
        + 0.25 * (x ** 2) * torch.exp(-0.3 * y)
    )
    return {"rho": rho, "u": u, "v": v, "p": p, "T": T, "nut": nut}
