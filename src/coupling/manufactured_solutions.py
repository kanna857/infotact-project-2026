"""Independent SymPy manufactured analytical solutions for M5 aero-thermal interface coupling.

Zero PyTorch autograd is used inside any oracle builder. Provides exact symbolic proofs
that T_fluid|_Gamma == T_solid|_Gamma and q_fluid . n == q_solid . n across:
1. Planar 3D+t conjugate interface (constant k_f != k_s).
2. Tilted 3D+t non-axis-aligned interface with spatially varying k_f(x, y, z) != k_s(x, y, z).
3. Planar 2D conjugate interface matching 2D aerodynamic wall-normal conventions.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import sympy as sp


def build_sympy_planar_conjugate_oracle(
    *,
    z_gamma: float = 0.25,
    k_fluid: float = 0.04,
    k_solid: float = 1.60,
) -> Dict[str, Any]:
    """Construct exact SymPy 3D+t planar conjugate interface (z = z_gamma, n = (0, 0, +1)).

    Fluid and solid have distinct conductivities (k_fluid != k_solid), so dT/dz jumps across Gamma
    while temperature and normal conductive heat flux remain strictly continuous.
    """
    if k_fluid <= 0.0 or k_solid <= 0.0:
        raise ValueError("Conductivities k_fluid and k_solid must be strictly positive.")

    x, y, z, t = sp.symbols("x y z t", real=True)
    zg = sp.Float(z_gamma)
    kf = sp.Float(k_fluid)
    ks = sp.Float(k_solid)

    T_gamma = sp.Float(320.0) + sp.Float(15.0) * sp.exp(-sp.Float(0.3) * t) * sp.cos(
        sp.Float(1.2) * x + sp.Float(0.1)
    ) * sp.sin(sp.Float(1.4) * y + sp.Float(0.2))

    # Prescribed continuous normal flux g(x, y, t) along n_gamma = (0, 0, +1)
    g_flux = sp.Float(450.0) * sp.exp(-sp.Float(0.2) * t) * (
        sp.Integer(1) + sp.Float(0.3) * sp.sin(sp.Float(1.1) * x) * sp.cos(sp.Float(0.9) * y)
    )

    dz = z - zg
    T_solid_expr = T_gamma - (g_flux / ks) * dz + sp.Float(8.0) * (dz ** 2)
    T_fluid_expr = T_gamma - (g_flux / kf) * dz - sp.Float(5.0) * (dz ** 2)

    grad_Ts = [sp.diff(T_solid_expr, v) for v in (x, y, z)]
    grad_Tf = [sp.diff(T_fluid_expr, v) for v in (x, y, z)]

    qs_n_expr = -ks * grad_Ts[2]
    qf_n_expr = -kf * grad_Tf[2]

    temp_jump_gamma = sp.simplify(T_fluid_expr.subs(z, zg) - T_solid_expr.subs(z, zg))
    flux_jump_gamma = sp.simplify(qf_n_expr.subs(z, zg) - qs_n_expr.subs(z, zg))

    vars_tuple = (x, y, z, t)
    return {
        "name": "planar_3d_constant_k_conjugate",
        "z_gamma": float(z_gamma),
        "k_fluid_val": float(k_fluid),
        "k_solid_val": float(k_solid),
        "normal_solid_to_fluid": (0.0, 0.0, 1.0),
        "symbolic_temp_jump_gamma": temp_jump_gamma,
        "symbolic_flux_jump_gamma": flux_jump_gamma,
        "T_fluid": sp.lambdify(vars_tuple, T_fluid_expr, "numpy"),
        "T_solid": sp.lambdify(vars_tuple, T_solid_expr, "numpy"),
        "grad_T_fluid_x": sp.lambdify(vars_tuple, grad_Tf[0], "numpy"),
        "grad_T_fluid_y": sp.lambdify(vars_tuple, grad_Tf[1], "numpy"),
        "grad_T_fluid_z": sp.lambdify(vars_tuple, grad_Tf[2], "numpy"),
        "grad_T_solid_x": sp.lambdify(vars_tuple, grad_Ts[0], "numpy"),
        "grad_T_solid_y": sp.lambdify(vars_tuple, grad_Ts[1], "numpy"),
        "grad_T_solid_z": sp.lambdify(vars_tuple, grad_Ts[2], "numpy"),
        "q_fluid_n": sp.lambdify(vars_tuple, qf_n_expr, "numpy"),
        "q_solid_n": sp.lambdify(vars_tuple, qs_n_expr, "numpy"),
        "g_flux_gamma": sp.lambdify(vars_tuple, g_flux, "numpy"),
    }


def build_sympy_tilted_varying_k_oracle(
    *,
    k_fluid_0: float = 0.06,
    k_solid_0: float = 2.40,
) -> Dict[str, Any]:
    """Construct exact SymPy 3D+t oblique-plane conjugate interface with spatially varying k(x, y, z).

    Interface plane:
        phi(x, y, z) = (x - 0.1)/3 - 2*(y - 0.2)/3 + 2*(z - 0.3)/3 = 0
    Exact rational unit normal:
        n_gamma = (1/3, -2/3, 2/3), ||n_gamma||_2 = 1 exactly.
    """
    if k_fluid_0 <= 0.0 or k_solid_0 <= 0.0:
        raise ValueError("Reference conductivities must be strictly positive.")

    x, y, z, t = sp.symbols("x y z t", real=True)
    nx, ny, nz = sp.Rational(1, 3), sp.Rational(-2, 3), sp.Rational(2, 3)
    x0, y0, z0 = sp.Rational(1, 10), sp.Rational(1, 5), sp.Rational(3, 10)
    dx, dy, dz = x - x0, y - y0, z - z0
    phi = nx * dx + ny * dy + nz * dz

    # Tangential coordinates orthogonal to n_gamma = (1/3, -2/3, 2/3):
    # t1 = (2, 1, 0) / sqrt(5), t2 = n x t1 = (-2, 4, 5) / (3*sqrt(5))
    s1 = (sp.Integer(2) * dx + dy) / sp.sqrt(5)
    s2 = (-sp.Integer(2) * dx + sp.Integer(4) * dy + sp.Integer(5) * dz) / (sp.Integer(3) * sp.sqrt(5))

    T_gamma = sp.Integer(310) + sp.Integer(12) * sp.exp(-sp.Rational(1, 4) * t) * (
        sp.cos(sp.Rational(11, 10) * s1 + sp.Rational(3, 10))
        + sp.Rational(1, 2) * sp.sin(sp.Rational(9, 10) * s2)
    )
    g_flux = sp.Integer(600) * sp.exp(-sp.Rational(3, 20) * t) * (
        sp.Integer(1)
        + sp.Rational(1, 4) * sp.cos(sp.Rational(13, 10) * s1) * sp.sin(sp.Rational(4, 5) * s2 + sp.Rational(2, 5))
    )

    ks_expr = sp.nsimplify(k_solid_0, rational=True) * (
        sp.Integer(1)
        + sp.Rational(7, 20) * sp.sin(sp.Rational(6, 5) * x)
        + sp.Rational(1, 5) * sp.cos(sp.Rational(9, 10) * y)
        + sp.Rational(3, 20) * (z - z0)
    )
    kf_expr = sp.nsimplify(k_fluid_0, rational=True) * (
        sp.Integer(1)
        + sp.Rational(1, 4) * sp.cos(sp.Rational(3, 2) * x)
        + sp.Rational(3, 10) * sp.sin(sp.Rational(11, 10) * z)
    )

    T_solid_expr = T_gamma - (g_flux / ks_expr) * phi + sp.Integer(4) * (phi ** 2)
    T_fluid_expr = T_gamma - (g_flux / kf_expr) * phi - sp.Integer(3) * (phi ** 2)

    grad_Ts = [sp.diff(T_solid_expr, v) for v in (x, y, z)]
    grad_Tf = [sp.diff(T_fluid_expr, v) for v in (x, y, z)]

    qs_n_expr = -ks_expr * (nx * grad_Ts[0] + ny * grad_Ts[1] + nz * grad_Ts[2])
    qf_n_expr = -kf_expr * (nx * grad_Tf[0] + ny * grad_Tf[1] + nz * grad_Tf[2])

    # Substitute z on the plane phi = 0 -> z = z0 - (1/2)*dx + dy
    z_on_plane = z0 - sp.Rational(1, 2) * dx + dy
    temp_jump_gamma = sp.simplify((T_fluid_expr - T_solid_expr).subs(z, z_on_plane))
    flux_jump_gamma = sp.simplify((qf_n_expr - qs_n_expr).subs(z, z_on_plane))

    vars_tuple = (x, y, z, t)
    return {
        "name": "tilted_3d_varying_k_conjugate",
        "normal_solid_to_fluid": (1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0),
        "symbolic_temp_jump_gamma": temp_jump_gamma,
        "symbolic_flux_jump_gamma": flux_jump_gamma,
        "T_fluid": sp.lambdify(vars_tuple, T_fluid_expr, "numpy"),
        "T_solid": sp.lambdify(vars_tuple, T_solid_expr, "numpy"),
        "k_fluid": sp.lambdify(vars_tuple, kf_expr, "numpy"),
        "k_solid": sp.lambdify(vars_tuple, ks_expr, "numpy"),
        "grad_T_fluid_x": sp.lambdify(vars_tuple, grad_Tf[0], "numpy"),
        "grad_T_fluid_y": sp.lambdify(vars_tuple, grad_Tf[1], "numpy"),
        "grad_T_fluid_z": sp.lambdify(vars_tuple, grad_Tf[2], "numpy"),
        "grad_T_solid_x": sp.lambdify(vars_tuple, grad_Ts[0], "numpy"),
        "grad_T_solid_y": sp.lambdify(vars_tuple, grad_Ts[1], "numpy"),
        "grad_T_solid_z": sp.lambdify(vars_tuple, grad_Ts[2], "numpy"),
        "q_fluid_n": sp.lambdify(vars_tuple, qf_n_expr, "numpy"),
        "q_solid_n": sp.lambdify(vars_tuple, qs_n_expr, "numpy"),
        "g_flux_gamma": sp.lambdify(vars_tuple, g_flux, "numpy"),
        "z_on_plane_fn": lambda xv, yv: 0.3 - 0.5 * (xv - 0.1) + (yv - 0.2),
    }


def build_sympy_2d_conjugate_oracle(
    *,
    y_gamma: float = 0.0,
    k_fluid: float = 0.03,
    k_solid: float = 1.20,
) -> Dict[str, Any]:
    """Construct exact SymPy 2D conjugate interface (y = y_gamma, n_gamma = (0, +1))."""
    if k_fluid <= 0.0 or k_solid <= 0.0:
        raise ValueError("Conductivities k_fluid and k_solid must be strictly positive.")

    x, y = sp.symbols("x y", real=True)
    yg = sp.nsimplify(y_gamma, rational=True)
    kf = sp.nsimplify(k_fluid, rational=True)
    ks = sp.nsimplify(k_solid, rational=True)

    T_gamma = sp.Integer(300) + sp.Integer(10) * sp.cos(sp.Integer(2) * x + sp.Rational(1, 4))
    g_flux = sp.Integer(300) * (sp.Integer(1) + sp.Rational(2, 5) * sp.sin(sp.Rational(17, 10) * x))

    dy = y - yg
    T_solid_expr = T_gamma - (g_flux / ks) * dy + sp.Integer(6) * (dy ** 2)
    T_fluid_expr = T_gamma - (g_flux / kf) * dy - sp.Rational(5, 2) * (dy ** 2)

    grad_Ts = [sp.diff(T_solid_expr, v) for v in (x, y)]
    grad_Tf = [sp.diff(T_fluid_expr, v) for v in (x, y)]
    qs_n_expr = -ks * grad_Ts[1]
    qf_n_expr = -kf * grad_Tf[1]

    temp_jump_gamma = sp.simplify(T_fluid_expr.subs(y, yg) - T_solid_expr.subs(y, yg))
    flux_jump_gamma = sp.simplify(qf_n_expr.subs(y, yg) - qs_n_expr.subs(y, yg))

    vars_tuple = (x, y)
    return {
        "name": "planar_2d_constant_k_conjugate",
        "y_gamma": float(y_gamma),
        "k_fluid_val": float(k_fluid),
        "k_solid_val": float(k_solid),
        "normal_solid_to_fluid": (0.0, 1.0),
        "symbolic_temp_jump_gamma": temp_jump_gamma,
        "symbolic_flux_jump_gamma": flux_jump_gamma,
        "T_fluid": sp.lambdify(vars_tuple, T_fluid_expr, "numpy"),
        "T_solid": sp.lambdify(vars_tuple, T_solid_expr, "numpy"),
        "grad_T_fluid_x": sp.lambdify(vars_tuple, grad_Tf[0], "numpy"),
        "grad_T_fluid_y": sp.lambdify(vars_tuple, grad_Tf[1], "numpy"),
        "grad_T_solid_x": sp.lambdify(vars_tuple, grad_Ts[0], "numpy"),
        "grad_T_solid_y": sp.lambdify(vars_tuple, grad_Ts[1], "numpy"),
        "q_fluid_n": sp.lambdify(vars_tuple, qf_n_expr, "numpy"),
        "q_solid_n": sp.lambdify(vars_tuple, qs_n_expr, "numpy"),
    }


def evaluate_coupling_oracle(oracle: Dict[str, Any], coords: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized float64 evaluation of all callable SymPy oracle fields on (N, D) points."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coords array, got {arr.shape}.")
    cols = [arr[:, i] for i in range(arr.shape[1])]
    out: Dict[str, np.ndarray] = {}
    for key, fn in oracle.items():
        if key == "z_on_plane_fn" or not callable(fn):
            continue
        val = np.asarray(fn(*cols), dtype=np.float64)
        if val.ndim == 0:
            val = np.full_like(cols[0], float(val))
        out[key] = val
    return out
