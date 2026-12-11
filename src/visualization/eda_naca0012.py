"""Exploratory data analysis and mesh-aware visualization for NACA 0012 CFD data."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MplPath
from matplotlib.tri import Triangulation
import numpy as np
import pandas as pd

from src.data.fluent_reader import read_case_nodes_and_faces, read_face_zone_fields


CSV_PATH = Path("datasets/processed/naca0012_cell_data.csv")
CAS_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas")
DAT_PATH = Path("datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat")
FIG_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")

# Exact reference values from NACA_0012_M03_AoA10_static_C0435.cas
CHORD_M = 0.4350000023841858
P_REF_PA = 101325.0000000004
T_REF_K = 288.0000000000019
RHO_REF = 1.225701948054398
V_REF = 102.0225276220302
MU_REF = 1.7894e-05
GAMMA = 1.4
Q_REF = 0.5 * RHO_REF * (V_REF ** 2)


def load_airfoil_wall_geometry(cas_path: Path, dat_path: Path) -> Dict[str, object]:
    """Read exact airfoil wall nodes, surface face centroids, and wall fields (zones 12 & 13)."""
    with open(cas_path, "rb") as f:
        cas = f.read()

    nodes, _ = read_case_nodes_and_faces(cas_path)
    wall_edges = {}
    for m in re.finditer(
        rb"\(3013\s+\(([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\d+)\s+(\d+)\)\r?\n\(",
        cas,
    ):
        zid = int(m.group(1), 16)
        if zid not in (12, 13):
            continue
        nfaces = int(m.group(3), 16) - int(m.group(2), 16) + 1
        farr = np.frombuffer(cas[m.end() : m.end() + 16 * nfaces], dtype="<i4").reshape(nfaces, 4)
        wall_edges[zid] = farr[:, :2] - 1  # 0-based node indices

    # Sort extrados (12) and intrados (13) face data by x coordinate
    ext_fields = read_face_zone_fields(dat_path, 12)
    int_fields = read_face_zone_fields(dat_path, 13)

    ext_xy = ext_fields["SV_CENTROID_SLIDE"]
    int_xy = int_fields["SV_CENTROID_SLIDE"]
    ext_order = np.argsort(ext_xy[:, 0])
    int_order = np.argsort(int_xy[:, 0])

    # Build closed airfoil polygon from wall nodes for triangle masking
    ext_nodes_idx = np.unique(wall_edges[12])
    int_nodes_idx = np.unique(wall_edges[13])
    ext_pts = nodes[ext_nodes_idx]
    int_pts = nodes[int_nodes_idx]
    ext_pts = ext_pts[np.argsort(ext_pts[:, 0])]
    int_pts = int_pts[np.argsort(int_pts[:, 0])[::-1]]
    airfoil_poly = np.vstack([ext_pts, int_pts, ext_pts[:1]])

    return {
        "nodes": nodes,
        "wall_edges": wall_edges,
        "airfoil_poly": airfoil_poly,
        "extrados": {
            "x": ext_xy[ext_order, 0],
            "y": ext_xy[ext_order, 1],
            "p": ext_fields["SV_P"][ext_order],
            "T": ext_fields["SV_T"][ext_order],
            "shear_x": ext_fields["SV_WALL_SHEAR"][ext_order, 0],
            "shear_y": ext_fields["SV_WALL_SHEAR"][ext_order, 1],
        },
        "intrados": {
            "x": int_xy[int_order, 0],
            "y": int_xy[int_order, 1],
            "p": int_fields["SV_P"][int_order],
            "T": int_fields["SV_T"][int_order],
            "shear_x": int_fields["SV_WALL_SHEAR"][int_order, 0],
            "shear_y": int_fields["SV_WALL_SHEAR"][int_order, 1],
        },
    }


def build_masked_triangulation(
    x: np.ndarray,
    y: np.ndarray,
    airfoil_poly: np.ndarray,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    max_edge_len: float | None = None,
) -> Tuple[Triangulation, np.ndarray]:
    """Create Delaunay triangulation on ROI cell centroids, masking airfoil interior triangles."""
    in_roi = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    idx = np.where(in_roi)[0]
    xr = x[idx]
    yr = y[idx]

    tri = Triangulation(xr, yr)
    tris = tri.triangles
    cx = xr[tris].mean(axis=1)
    cy = yr[tris].mean(axis=1)

    poly_path = MplPath(airfoil_poly)
    inside_airfoil = poly_path.contains_points(np.column_stack([cx, cy]))

    # Also mask overly stretched boundary-wrapping triangles if max_edge_len is set
    mask = inside_airfoil
    if max_edge_len is not None:
        x0, x1, x2 = xr[tris[:, 0]], xr[tris[:, 1]], xr[tris[:, 2]]
        y0, y1, y2 = yr[tris[:, 0]], yr[tris[:, 1]], yr[tris[:, 2]]
        e0 = np.hypot(x1 - x0, y1 - y0)
        e1 = np.hypot(x2 - x1, y2 - y1)
        e2 = np.hypot(x0 - x2, y0 - y2)
        mask = mask | (np.maximum(e0, np.maximum(e1, e2)) > max_edge_len)

    tri.set_mask(mask)
    return tri, idx


def plot_tricontour_field(
    tri: Triangulation,
    values: np.ndarray,
    airfoil_poly: np.ndarray,
    title: str,
    cbar_label: str,
    cmap: str,
    out_path: Path,
    xlim: Tuple[float, float] = (-0.25, 0.85),
    ylim: Tuple[float, float] = (-0.30, 0.35),
    levels: int = 80,
) -> None:
    """Render a dual-panel (near-field + leading-edge zoom) unstructured contour plot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=220, constrained_layout=True)

    vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    # Use full ROI range for colorbar consistency
    cs = axes[0].tricontourf(tri, values, levels=levels, cmap=cmap)
    axes[0].fill(airfoil_poly[:, 0], airfoil_poly[:, 1], facecolor="#2b2b2b", edgecolor="black", linewidth=0.8, zorder=5)
    axes[0].set_xlim(xlim)
    axes[0].set_ylim(ylim)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"{title} — Near Field")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")

    axes[1].tricontourf(tri, values, levels=levels, cmap=cmap)
    axes[1].fill(airfoil_poly[:, 0], airfoil_poly[:, 1], facecolor="#2b2b2b", edgecolor="black", linewidth=0.8, zorder=5)
    axes[1].set_xlim(-0.06, 0.22)
    axes[1].set_ylim(-0.08, 0.12)
    axes[1].set_aspect("equal")
    axes[1].set_title(f"{title} — Leading-Edge Zoom")
    axes[1].set_xlabel("x [m]")
    axes[1].set_ylabel("y [m]")

    cbar = fig.colorbar(cs, ax=axes, shrink=0.92, pad=0.02)
    cbar.set_label(cbar_label)
    fig.suptitle(f"NACA 0012 (M = 0.3, AoA = 10 deg, Steady Compressible RANS): {title}", fontsize=12)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_mesh_and_geometry(cas_path: Path, wall_info: Dict[str, object], out_path: Path) -> None:
    """Plot exact computational mesh edges from .cas and airfoil geometry."""
    nodes = wall_info["nodes"]
    airfoil_poly = wall_info["airfoil_poly"]

    with open(cas_path, "rb") as f:
        cas = f.read()

    # Collect interior & boundary face edges in regions of interest directly from section 3013
    segs_far = []
    segs_near = []
    segs_le = []
    segs_te = []

    for m in re.finditer(
        rb"\(3013\s+\(([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\d+)\s+(\d+)\)\r?\n\(",
        cas,
    ):
        nfaces = int(m.group(3), 16) - int(m.group(2), 16) + 1
        farr = np.frombuffer(cas[m.end() : m.end() + 16 * nfaces], dtype="<i4").reshape(nfaces, 4)
        n0 = farr[:, 0] - 1
        n1 = farr[:, 1] - 1
        p0 = nodes[n0]
        p1 = nodes[n1]
        xm = 0.5 * (p0[:, 0] + p1[:, 0])
        ym = 0.5 * (p0[:, 1] + p1[:, 1])

        # Far-field decimated sample (every 12th face so line rendering stays crisp)
        idx_far = np.arange(0, nfaces, 12)
        segs_far.append(np.stack([p0[idx_far], p1[idx_far]], axis=1))

        # Near-field (decimated by 2 for readability)
        mask_near = (xm >= -0.25) & (xm <= 0.75) & (ym >= -0.30) & (ym <= 0.30)
        idx_near = np.where(mask_near)[0][::2]
        if len(idx_near):
            segs_near.append(np.stack([p0[idx_near], p1[idx_near]], axis=1))

        # Leading-edge full-resolution mesh
        mask_le = (xm >= -0.025) & (xm <= 0.055) & (ym >= -0.035) & (ym <= 0.035)
        if np.any(mask_le):
            segs_le.append(np.stack([p0[mask_le], p1[mask_le]], axis=1))

        # Trailing-edge full-resolution mesh
        mask_te = (xm >= 0.40) & (xm <= 0.46) & (ym >= -0.025) & (ym <= 0.025)
        if np.any(mask_te):
            segs_te.append(np.stack([p0[mask_te], p1[mask_te]], axis=1))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=220, constrained_layout=True)

    # Panel 1: Full domain
    axes[0, 0].add_collection(LineCollection(np.vstack(segs_far), colors="#4a6fa5", linewidths=0.25, alpha=0.6))
    axes[0, 0].plot(airfoil_poly[:, 0], airfoil_poly[:, 1], color="crimson", linewidth=1.2)
    axes[0, 0].set_xlim(-66, 66)
    axes[0, 0].set_ylim(-66, 66)
    axes[0, 0].set_aspect("equal")
    axes[0, 0].set_title("Full Computational Domain (593,208 Quad Cells, 150c Far Field)")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")

    # Panel 2: Near-field airfoil & grid
    axes[0, 1].add_collection(LineCollection(np.vstack(segs_near), colors="#3b5b8c", linewidths=0.2, alpha=0.55))
    axes[0, 1].plot(airfoil_poly[:, 0], airfoil_poly[:, 1], color="crimson", linewidth=1.4, label="NACA 0012 Wall")
    axes[0, 1].set_xlim(-0.20, 0.70)
    axes[0, 1].set_ylim(-0.25, 0.25)
    axes[0, 1].set_aspect("equal")
    axes[0, 1].set_title("Near-Field Mesh Around NACA 0012 (c = 0.435 m)")
    axes[0, 1].set_xlabel("x [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[0, 1].legend(loc="upper right", fontsize=8)

    # Panel 3: Leading edge zoom
    axes[1, 0].add_collection(LineCollection(np.vstack(segs_le), colors="#2c4a75", linewidths=0.25, alpha=0.65))
    axes[1, 0].plot(airfoil_poly[:, 0], airfoil_poly[:, 1], color="crimson", linewidth=1.5)
    axes[1, 0].set_xlim(-0.02, 0.05)
    axes[1, 0].set_ylim(-0.03, 0.03)
    axes[1, 0].set_aspect("equal")
    axes[1, 0].set_title("Leading-Edge Boundary-Layer Mesh Resolution")
    axes[1, 0].set_xlabel("x [m]")
    axes[1, 0].set_ylabel("y [m]")

    # Panel 4: Trailing edge zoom
    axes[1, 1].add_collection(LineCollection(np.vstack(segs_te), colors="#2c4a75", linewidths=0.25, alpha=0.65))
    axes[1, 1].plot(airfoil_poly[:, 0], airfoil_poly[:, 1], color="crimson", linewidth=1.5)
    axes[1, 1].set_xlim(0.405, 0.455)
    axes[1, 1].set_ylim(-0.02, 0.02)
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_title("Trailing-Edge & Wake Mesh Resolution")
    axes[1, 1].set_xlabel("x [m]")
    axes[1, 1].set_ylabel("y [m]")

    fig.suptitle("NACA 0012 Geometry and ANSYS Fluent Quadrilateral Mesh", fontsize=13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Plot log-density histograms of key aerodynamic and turbulence variables."""
    cols = [
        ("p", "Static Pressure p [Pa]"),
        ("V_mag", "Velocity Magnitude |V| [m/s]"),
        ("Mach", "Local Mach Number [-]"),
        ("T", "Static Temperature T [K]"),
        ("rho", "Density rho [kg/m^3]"),
        ("mu_t", "Turbulent Eddy Viscosity mu_t [Pa*s]"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=200, constrained_layout=True)
    for ax, (col, label) in zip(axes.ravel(), cols):
        vals = df[col].to_numpy()
        ax.hist(vals, bins=80, color="#2e6f95", edgecolor="none", log=True)
        ax.axvline(np.mean(vals), color="crimson", linestyle="--", linewidth=1.2, label=f"Mean={np.mean(vals):.4g}")
        ax.axvline(np.median(vals), color="darkorange", linestyle=":", linewidth=1.2, label=f"Median={np.median(vals):.4g}")
        ax.set_xlabel(label)
        ax.set_ylabel("Cell Count (log)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Cell-Zone Variable Distributions (593,208 Cells, Log Scale)", fontsize=13)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_surface_cp_and_shear(wall_info: Dict[str, object], out_path: Path) -> Dict[str, object]:
    """Plot upper (extrados) vs. lower (intrados) surface Cp and wall shear."""
    ext = wall_info["extrados"]
    intr = wall_info["intrados"]

    cp_ext = (ext["p"] - P_REF_PA) / Q_REF
    cp_int = (intr["p"] - P_REF_PA) / Q_REF
    xc_ext = ext["x"] / CHORD_M
    xc_int = intr["x"] / CHORD_M

    tau_ext = np.hypot(ext["shear_x"], ext["shear_y"])
    tau_int = np.hypot(intr["shear_x"], intr["shear_y"])

    # Stagnation point (maximum pressure on wall) & suction peak (minimum pressure on wall)
    stag_idx = int(np.argmax(intr["p"]))
    suck_idx = int(np.argmin(ext["p"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=220, constrained_layout=True)

    axes[0].plot(xc_ext, cp_ext, color="#1f77b4", linewidth=1.6, label="Upper Surface (extrados)")
    axes[0].plot(xc_int, cp_int, color="#d62728", linewidth=1.6, label="Lower Surface (intrados)")
    axes[0].scatter([xc_int[stag_idx]], [cp_int[stag_idx]], color="black", zorder=5, s=35,
                    label=f"Stagnation: x/c={xc_int[stag_idx]:.4f}, Cp={cp_int[stag_idx]:.3f}")
    axes[0].scatter([xc_ext[suck_idx]], [cp_ext[suck_idx]], color="darkgreen", zorder=5, s=35,
                    label=f"Suction Peak: x/c={xc_ext[suck_idx]:.4f}, Cp={cp_ext[suck_idx]:.3f}")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("x / c [-]")
    axes[0].set_ylabel("Pressure Coefficient Cp [-]")
    axes[0].set_title("Surface Pressure Coefficient (Upper vs. Lower)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(xc_ext, tau_ext, color="#1f77b4", linewidth=1.4, label="Upper Wall Shear |tau_w|")
    axes[1].plot(xc_int, tau_int, color="#d62728", linewidth=1.4, label="Lower Wall Shear |tau_w|")
    axes[1].set_xlabel("x / c [-]")
    axes[1].set_ylabel("Wall Shear Stress Magnitude |tau_w| [Pa]")
    axes[1].set_title("Airfoil Surface Shear Magnitude (zones 12 & 13)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("NACA 0012 Surface Aerodynamic Profiles (M = 0.3, AoA = 10 deg)", fontsize=12)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    # Approximate sectional Cl, Cd from surface pressure integration (normal & axial force)
    # Using trapezoidal integration along ordered surface points
    # Upper surface normal points outward (+y), so pressure pushes -y on upper, +y on lower
    cn_pressure = float(np.trapezoid(cp_int, xc_int) - np.trapezoid(cp_ext, xc_ext))
    return {
        "stagnation": {
            "surface": "intrados (lower)",
            "x_m": float(intr["x"][stag_idx]),
            "y_m": float(intr["y"][stag_idx]),
            "x_c": float(xc_int[stag_idx]),
            "p_pa": float(intr["p"][stag_idx]),
            "cp": float(cp_int[stag_idx]),
        },
        "suction_peak": {
            "surface": "extrados (upper)",
            "x_m": float(ext["x"][suck_idx]),
            "y_m": float(ext["y"][suck_idx]),
            "x_c": float(xc_ext[suck_idx]),
            "p_pa": float(ext["p"][suck_idx]),
            "cp": float(cp_ext[suck_idx]),
        },
        "trailing_edge_upper": {
            "x_c": float(xc_ext[-1]),
            "p_pa": float(ext["p"][-1]),
            "cp": float(cp_ext[-1]),
        },
        "trailing_edge_lower": {
            "x_c": float(xc_int[-1]),
            "p_pa": float(intr["p"][-1]),
            "cp": float(cp_int[-1]),
        },
        "normal_force_coeff_pressure_only": cn_pressure,
    }


def compute_descriptive_and_spatial_stats(df: pd.DataFrame) -> Dict[str, object]:
    """Compute descriptive stats, IQR/Z-score outliers, and spatial region comparisons."""
    cols = ["x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t", "V_mag", "Mach", "Cp"]
    desc = {}
    outliers = {}

    for col in cols:
        s = df[col]
        q01, q25, q50, q75, q99 = np.quantile(s, [0.01, 0.25, 0.50, 0.75, 0.99])
        iqr = q75 - q25
        mean_v = float(s.mean())
        std_v = float(s.std())
        iqr_mask = (s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)
        z_mask = np.abs((s - mean_v) / std_v) > 3.0 if std_v > 0 else np.zeros(len(s), dtype=bool)
        desc[col] = {
            "min": float(s.min()),
            "p01": float(q01),
            "q25": float(q25),
            "median": float(q50),
            "mean": mean_v,
            "q75": float(q75),
            "p99": float(q99),
            "max": float(s.max()),
            "std": std_v,
            "skewness": float(s.skew()),
        }
        outliers[col] = {
            "iqr_1_5_count": int(iqr_mask.sum()),
            "iqr_1_5_pct": float(100.0 * iqr_mask.mean()),
            "abs_z_gt_3_count": int(z_mask.sum()),
            "abs_z_gt_3_pct": float(100.0 * z_mask.mean()),
        }

    # Spatial zone masks
    r = np.hypot(df["x"], df["y"])
    near_airfoil = (df["x"] >= -0.2 * CHORD_M) & (df["x"] <= 1.5 * CHORD_M) & (np.abs(df["y"]) <= 0.6 * CHORD_M)
    wake = (df["x"] > CHORD_M) & (df["x"] <= 5.0 * CHORD_M) & (df["y"] >= -0.25 * CHORD_M) & (df["y"] <= 0.8 * CHORD_M) & (df["V_mag"] < 0.95 * V_REF)
    far_field = r > 20.0 * CHORD_M
    accel_zone = df["Mach"] > 0.35
    recirc_zone = df["u"] < 0.0

    regions = {}
    for name, mask in [
        ("near_airfoil_roi", near_airfoil),
        ("wake_deficit", wake),
        ("far_field_gt_20c", far_field),
        ("accelerated_M_gt_035", accel_zone),
        ("reversed_u_lt_0", recirc_zone),
    ]:
        sub = df[mask]
        regions[name] = {
            "cell_count": int(len(sub)),
            "pct_of_cells": float(100.0 * len(sub) / len(df)),
            "p_min": float(sub["p"].min()) if len(sub) else None,
            "p_max": float(sub["p"].max()) if len(sub) else None,
            "V_mag_max": float(sub["V_mag"].max()) if len(sub) else None,
            "Mach_max": float(sub["Mach"].max()) if len(sub) else None,
            "rho_min": float(sub["rho"].min()) if len(sub) else None,
            "rho_max": float(sub["rho"].max()) if len(sub) else None,
            "mu_t_max": float(sub["mu_t"].max()) if len(sub) else None,
        }

    # Global extrema locations
    extrema = {}
    for label, idx in [
        ("max_pressure_cell", int(df["p"].idxmax())),
        ("min_pressure_cell", int(df["p"].idxmin())),
        ("max_velocity_cell", int(df["V_mag"].idxmax())),
        ("max_mach_cell", int(df["Mach"].idxmax())),
        ("min_u_cell", int(df["u"].idxmin())),
        ("max_mu_t_cell", int(df["mu_t"].idxmax())),
    ]:
        row = df.iloc[idx]
        extrema[label] = {
            "x_m": float(row["x"]),
            "y_m": float(row["y"]),
            "p_pa": float(row["p"]),
            "u_ms": float(row["u"]),
            "v_ms": float(row["v"]),
            "V_mag_ms": float(row["V_mag"]),
            "Mach": float(row["Mach"]),
            "T_K": float(row["T"]),
            "rho_kgm3": float(row["rho"]),
            "mu_t_Pas": float(row["mu_t"]),
        }

    return {
        "descriptive_statistics": desc,
        "outlier_analysis": outliers,
        "spatial_regions": regions,
        "cell_extrema": extrema,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    assert len(df) == 593208

    # Task 2: Aerodynamic calculations in original SI units
    df["V_mag"] = np.sqrt(df["u"] ** 2 + df["v"] ** 2)
    # Exact local speed of sound a = sqrt(gamma * p / rho) (= sqrt(gamma * R * T) for ideal gas)
    df["a_local"] = np.sqrt(GAMMA * df["p"] / df["rho"])
    df["Mach"] = df["V_mag"] / df["a_local"]
    df["Cp"] = (df["p"] - P_REF_PA) / Q_REF

    wall_info = load_airfoil_wall_geometry(CAS_PATH, DAT_PATH)
    stats = compute_descriptive_and_spatial_stats(df)
    surface_summary = plot_surface_cp_and_shear(wall_info, FIG_DIR / "10_surface_cp_and_stagnation.png")

    # Save verified EDA metrics JSON
    eda_summary = {
        "row_count": int(len(df)),
        "reference_conditions": {
            "chord_m": CHORD_M,
            "p_ref_pa": P_REF_PA,
            "T_ref_K": T_REF_K,
            "rho_ref_kgm3": RHO_REF,
            "V_ref_ms": V_REF,
            "q_ref_pa": Q_REF,
            "gamma": GAMMA,
        },
        **stats,
        "surface_aerodynamics": surface_summary,
    }
    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # Distributions plot
    plot_distributions(df, FIG_DIR / "09_variable_distributions.png")

    # Mesh & geometry plot (Figure 8)
    plot_mesh_and_geometry(CAS_PATH, wall_info, FIG_DIR / "08_airfoil_geometry_and_mesh.png")

    # Unstructured triangulation on near-field ROI (Figures 1 - 7)
    roi_xlim = (-0.30, 0.90)
    roi_ylim = (-0.35, 0.40)
    tri, roi_idx = build_masked_triangulation(
        df["x"].to_numpy(),
        df["y"].to_numpy(),
        wall_info["airfoil_poly"],
        xlim=roi_xlim,
        ylim=roi_ylim,
        max_edge_len=0.12,
    )
    sub = df.iloc[roi_idx]
    print(f"ROI triangulation: {len(roi_idx):,} cells, {tri.triangles.shape[0]:,} triangles ({int(tri.mask.sum()):,} masked)")

    contour_specs = [
        ("p", "Static Pressure p", "Static Pressure p [Pa]", "coolwarm", "01_pressure_contour.png"),
        ("V_mag", "Velocity Magnitude |V|", "Velocity Magnitude |V| [m/s]", "viridis", "02_velocity_magnitude_contour.png"),
        ("u", "X-Velocity u", "X-Velocity u [m/s]", "RdBu_r", "03_u_velocity_contour.png"),
        ("v", "Y-Velocity v", "Y-Velocity v [m/s]", "RdBu_r", "04_v_velocity_contour.png"),
        ("T", "Static Temperature T", "Static Temperature T [K]", "inferno", "05_temperature_contour.png"),
        ("rho", "Air Density rho", "Density rho [kg/m^3]", "plasma", "06_density_contour.png"),
        ("mu_t", "Turbulent Eddy Viscosity mu_t", "Turbulent Eddy Viscosity mu_t [Pa*s]", "magma", "07_turbulent_viscosity_contour.png"),
    ]
    for col, title, cbar_lbl, cmap, fname in contour_specs:
        plot_tricontour_field(
            tri=tri,
            values=sub[col].to_numpy(),
            airfoil_poly=wall_info["airfoil_poly"],
            title=title,
            cbar_label=cbar_lbl,
            cmap=cmap,
            out_path=FIG_DIR / fname,
            xlim=(-0.25, 0.85),
            ylim=(-0.30, 0.35),
        )
        print("Saved:", FIG_DIR / fname)


if __name__ == "__main__":
    main()
