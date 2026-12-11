"""Independent SymPy analytical reference oracles (zero PyTorch autograd used).

Provides symbolic derivations and compiled float64 NumPy reference evaluators for:
1. Separable transient 3D constant-conductivity decay (Q = 0)
2. Spatially varying k(x, y, z) + nonzero Q(x, y, z, t) verifying div(k * grad(T)) != k * Laplacian(T)
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import sympy as sp

from src.thermal.config import ThermalDomainConfig
from src.thermal.physics.material_properties import ThermalMaterialConfig


def build_sympy_separable_oracle(
    domain: ThermalDomainConfig,
    material: ThermalMaterialConfig,
    amplitude_K: float = 10.0,
) -> Dict[str, Any]:
    """Symbolically derive and lambdify exact separable 3D transient heat conduction oracle."""
    x, y, z, t = sp.symbols("x y z t", real=True)
    Lx = sp.Float(domain.lx)
    Ly = sp.Float(domain.ly)
    Lz = sp.Float(domain.lz)
    x0, y0, z0, t0 = sp.Float(domain.x_min), sp.Float(domain.y_min), sp.Float(domain.z_min), sp.Float(domain.t_min)
    T_ref = sp.Float(domain.T_ref_K)
    A = sp.Float(amplitude_K)
    rho = sp.Float(material.rho_s)
    cp = sp.Float(material.cp_s)
    k = sp.Float(material.k_s)

    # Exact decay eigenvalue derived from PDE
    lam_expr = (k / (rho * cp)) * ((sp.pi / Lx) ** 2 + (sp.pi / Ly) ** 2 + (sp.pi / Lz) ** 2)
    T_expr = (
        T_ref
        + A
        * sp.sin(sp.pi * (x - x0) / Lx)
        * sp.sin(sp.pi * (y - y0) / Ly)
        * sp.sin(sp.pi * (z - z0) / Lz)
        * sp.exp(-lam_expr * (t - t0))
    )

    dT_dx_expr = sp.diff(T_expr, x)
    dT_dy_expr = sp.diff(T_expr, y)
    dT_dz_expr = sp.diff(T_expr, z)
    dT_dt_expr = sp.diff(T_expr, t)
    d2T_dx2_expr = sp.diff(dT_dx_expr, x)
    d2T_dy2_expr = sp.diff(dT_dy_expr, y)
    d2T_dz2_expr = sp.diff(dT_dz_expr, z)
    div_q_expr = k * (d2T_dx2_expr + d2T_dy2_expr + d2T_dz2_expr)
    res_expr = sp.simplify(rho * cp * dT_dt_expr - div_q_expr)

    vars_tuple = (x, y, z, t)
    return {
        "lambda_numeric": float(lam_expr.evalf()),
        "symbolic_residual": res_expr,
        "T": sp.lambdify(vars_tuple, T_expr, "numpy"),
        "dT_dx": sp.lambdify(vars_tuple, dT_dx_expr, "numpy"),
        "dT_dy": sp.lambdify(vars_tuple, dT_dy_expr, "numpy"),
        "dT_dz": sp.lambdify(vars_tuple, dT_dz_expr, "numpy"),
        "dT_dt": sp.lambdify(vars_tuple, dT_dt_expr, "numpy"),
        "d2T_dx2": sp.lambdify(vars_tuple, d2T_dx2_expr, "numpy"),
        "d2T_dy2": sp.lambdify(vars_tuple, d2T_dy2_expr, "numpy"),
        "d2T_dz2": sp.lambdify(vars_tuple, d2T_dz2_expr, "numpy"),
        "div_k_grad_T": sp.lambdify(vars_tuple, div_q_expr, "numpy"),
        "residual_dim": sp.lambdify(vars_tuple, res_expr, "numpy"),
    }


def build_sympy_varying_k_oracle(
    domain: ThermalDomainConfig,
    rho_s: float = 2.0,
    cp_s: float = 0.5,
    k0: float = 0.4,
) -> Dict[str, Any]:
    """Symbolically construct spatially varying k(x,y,z) manufactured solution with nonzero Q(x,y,z,t).

    Ensures div(k*grad(T)) includes grad(k).grad(T) and differs strongly from naive k*Laplacian(T).
    """
    x, y, z, t = sp.symbols("x y z t", real=True)
    Lx, Ly, Lz = sp.Float(domain.lx), sp.Float(domain.ly), sp.Float(domain.lz)
    x0, y0, z0, t0 = sp.Float(domain.x_min), sp.Float(domain.y_min), sp.Float(domain.z_min), sp.Float(domain.t_min)

    T_expr = (
        sp.Float(300.0)
        + sp.Float(12.0)
        * sp.exp(-sp.Float(0.4) * (t - t0))
        * sp.cos(sp.Float(1.3) * (x - x0) / Lx + sp.Float(0.2))
        * sp.sin(sp.Float(1.1) * (y - y0) / Ly + sp.Float(0.3))
        * (sp.Integer(1) + sp.Float(0.5) * ((z - z0) / Lz) ** 2)
    )
    k_expr = sp.Float(k0) * (
        sp.Integer(1)
        + sp.Float(0.35) * sp.sin(sp.pi * (x - x0) / Lx)
        + sp.Float(0.25) * ((y - y0) / Ly)
        + sp.Float(0.15) * sp.cos(sp.pi * (z - z0) / Lz)
    )

    dT_dx = sp.diff(T_expr, x)
    dT_dy = sp.diff(T_expr, y)
    dT_dz = sp.diff(T_expr, z)
    dT_dt = sp.diff(T_expr, t)

    div_k_grad_T = sp.diff(k_expr * dT_dx, x) + sp.diff(k_expr * dT_dy, y) + sp.diff(k_expr * dT_dz, z)
    naive_k_lap_T = k_expr * (sp.diff(dT_dx, x) + sp.diff(dT_dy, y) + sp.diff(dT_dz, z))
    Q_exact = sp.Float(rho_s * cp_s) * dT_dt - div_k_grad_T

    vars_tuple = (x, y, z, t)
    return {
        "T": sp.lambdify(vars_tuple, T_expr, "numpy"),
        "k": sp.lambdify(vars_tuple, k_expr, "numpy"),
        "dT_dx": sp.lambdify(vars_tuple, dT_dx, "numpy"),
        "dT_dy": sp.lambdify(vars_tuple, dT_dy, "numpy"),
        "dT_dz": sp.lambdify(vars_tuple, dT_dz, "numpy"),
        "dT_dt": sp.lambdify(vars_tuple, dT_dt, "numpy"),
        "div_k_grad_T": sp.lambdify(vars_tuple, div_k_grad_T, "numpy"),
        "naive_k_lap_T": sp.lambdify(vars_tuple, naive_k_lap_T, "numpy"),
        "Q_exact": sp.lambdify(vars_tuple, Q_exact, "numpy"),
    }


def evaluate_oracle_array(oracle: Dict[str, Any], xyzt: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized float64 evaluation of all callable SymPy oracle fields on (N, 4) points."""
    arr = np.asarray(xyzt, dtype=np.float64)
    x, y, z, t = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    out: Dict[str, np.ndarray] = {}
    for key, fn in oracle.items():
        if callable(fn):
            val = np.asarray(fn(x, y, z, t), dtype=np.float64)
            if val.ndim == 0:
                val = np.full_like(x, float(val))
            out[key] = val
    return out
