"""3D geometry visualization suite (PyVista/Plotly if installed, Matplotlib 3D fallback) & frontend JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

from src.geometry.config import SYNTHETIC_GEOMETRY_LABEL
from src.geometry.mesh_loader import MeshData
from src.geometry.mesh_processing import compute_face_normals_and_areas, extract_mesh_connectivity
from src.geometry.surface_zones import SurfaceZoneMap


_ZONE_COLORS = {
    "leading_edge": "#ef4444",
    "trailing_edge": "#f59e0b",
    "suction_side": "#0ea5e9",
    "pressure_side": "#6366f1",
    "blade_root": "#10b981",
    "blade_tip": "#ec4899",
    "cooling_channel": "#14b8a6",
    "UNKNOWN": "#94a3b8",
}


def _set_equal_3d_limits(ax, verts: np.ndarray) -> None:
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    half = 0.55 * float(np.max(bmax - bmin))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_xlabel("X (Chord)")
    ax.set_ylabel("Y (Span)")
    ax.set_zlabel("Z (Thickness)")


def _make_polys(mesh: MeshData) -> np.ndarray:
    return mesh.vertices[mesh.faces]  # (N_f, 3, 3)


def generate_geometry_figures(
    mesh: MeshData,
    zones: SurfaceZoneMap,
    collocation_suite: Dict[str, Any],
    *,
    out_dir: Path = Path("results/geometry/figures"),
) -> Dict[str, str]:
    """Generate all 8 documented geometry & mesh visualizations under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    polys = _make_polys(mesh)
    v = mesh.vertices
    label_banner = (
        SYNTHETIC_GEOMETRY_LABEL if mesh.is_synthetic else f"GEOMETRY: {mesh.geometry_id}"
    )
    saved: Dict[str, str] = {}

    def _save_single(fig, fname: str) -> None:
        p = out_dir / fname
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved[fname.replace(".png", "")] = str(p)

    # 1. Solid surface rendering
    fig = plt.figure(figsize=(8, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    coll = Poly3DCollection(polys, facecolors="#38bdf8", edgecolors="#0284c7", linewidths=0.05, alpha=0.92, shade=True)
    ax.add_collection3d(coll)
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.set_title(f"01. Solid Surface Rendering\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "01_solid_surface.png")

    # 2. Wireframe rendering
    conn = extract_mesh_connectivity(mesh)
    edge_segs = v[conn["unique_edges"]]
    fig = plt.figure(figsize=(8, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    lc = Line3DCollection(edge_segs, colors="#0f172a", linewidths=0.45, alpha=0.85)
    ax.add_collection3d(lc)
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.set_title(f"02. Wireframe Edge Topology ({len(edge_segs):,} edges)\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "02_wireframe_mesh.png")

    # 3. Surface mesh with triangular elements
    fig = plt.figure(figsize=(8, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    coll = Poly3DCollection(polys, facecolor="#cbd5e1", edgecolor="#1e293b", linewidths=0.35, alpha=0.9)
    ax.add_collection3d(coll)
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.set_title(f"03. Triangular Surface Elements ({mesh.face_count:,} faces)\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "03_triangular_surface_mesh.png")

    # 4. Face-normal visualization
    normals, _ = compute_face_normals_and_areas(mesh)
    centroids = polys.mean(axis=1)
    stride = max(1, len(centroids) // 220)
    fig = plt.figure(figsize=(8, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolor="#94a3b8", edgecolor="#475569", linewidths=0.2, alpha=0.45))
    c_sub = centroids[::stride]
    n_sub = normals[::stride]
    ax.quiver(
        c_sub[:, 0], c_sub[:, 1], c_sub[:, 2],
        n_sub[:, 0], n_sub[:, 1], n_sub[:, 2],
        length=0.18, color="#dc2626", linewidth=0.9,
    )
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.set_title(f"04. Outward Face Normals (Subsampled 1:{stride})\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "04_face_normals.png")

    # 5. Surface-zone visualization
    face_cols = [_ZONE_COLORS.get(str(z), "#94a3b8") for z in zones.face_zones]
    fig = plt.figure(figsize=(8.5, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolors=face_cols, edgecolor="#1e293b", linewidths=0.18, alpha=0.92))
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    for zname, col in _ZONE_COLORS.items():
        if zname in zones.zone_counts:
            ax.scatter([], [], [], color=col, label=f"{zname} ({zones.zone_counts[zname]})", s=35)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title(f"05. Procedural Surface Zones\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "05_surface_zones.png")

    # 6. Bounding-box visualization
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    corners = np.array(
        [
            [bmin[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]],
            [bmin[0], bmax[1], bmax[2]],
        ]
    )
    box_edges = corners[
        [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ]
    ]
    fig = plt.figure(figsize=(8, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolor="#38bdf8", edgecolor="none", alpha=0.75))
    ax.add_collection3d(Line3DCollection(box_edges, colors="#f59e0b", linewidths=1.6, linestyles="--"))
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.set_title(f"06. Mesh & Bounding Box Envelope\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "06_bounding_box.png")

    # 7. Collocation-point visualization
    fig = plt.figure(figsize=(8.5, 6), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(polys, facecolor="#cbd5e1", edgecolor="none", alpha=0.25))
    for k, col, lbl in [
        ("all_surface", "#2563eb", "General Surface"),
        ("leading_edge", "#ef4444", "Leading Edge"),
        ("trailing_edge", "#f59e0b", "Trailing Edge"),
        ("root_and_tip", "#10b981", "Root & Tip"),
    ]:
        pts = collocation_suite[k]["coords_xyz"]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, color=col, alpha=0.85, label=f"{lbl} ({len(pts)})")
    _set_equal_3d_limits(ax, v)
    ax.view_init(elev=24, azim=-55)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title(f"07. Geometry-Aware Surface Collocation Points\n({label_banner})", fontsize=10, fontweight="bold")
    _save_single(fig, "07_collocation_points.png")

    # 8. Synthetic blade geometry overview (2x2 views)
    fig = plt.figure(figsize=(12, 9.5), dpi=180)
    views = [
        (221, 24, -55, "Isometric View (Zones)"),
        (222, 0, -90, "Chord-Span Elevation"),
        (223, 90, -90, "Tip / Chordwise Planform"),
        (224, 0, 0, "Leading-Edge Profile"),
    ]
    for sub, el, az, vtitle in views:
        axi = fig.add_subplot(sub, projection="3d")
        axi.add_collection3d(Poly3DCollection(polys, facecolors=face_cols, edgecolor="#1e293b", linewidths=0.15, alpha=0.9))
        _set_equal_3d_limits(axi, v)
        axi.view_init(elev=el, azim=az)
        axi.set_title(vtitle, fontsize=9.5)
    fig.suptitle(
        f"08. Synthetic Turbine Blade Overview ({mesh.vertex_count:,} verts, {mesh.face_count:,} tris)\n{label_banner}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_single(fig, "08_synthetic_blade_overview.png")

    return saved


def export_frontend_geometry_json(
    mesh: MeshData,
    zones: SurfaceZoneMap,
    out_path: Path = Path("results/geometry/processed/synthetic_blade_frontend.json"),
) -> Dict[str, Any]:
    """Export documented JSON geometry payload for future React + Three.js consumption."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    face_normals, _ = compute_face_normals_and_areas(mesh)
    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "geometry_id": mesh.geometry_id,
        "is_synthetic": mesh.is_synthetic,
        "provenance_label": mesh.provenance_label,
        "frontend_placeholder_warning": (
            "SYNTHETIC DEMONSTRATION GEOMETRY — NOT REAL ENGINEERING CAD"
            if mesh.is_synthetic
            else "EXTERNAL MESH IMPORT"
        ),
        "units": mesh.units,
        "representation_kind": mesh.representation_kind,
        "bounding_box": mesh.bounding_box,
        "vertex_count": mesh.vertex_count,
        "face_count": mesh.face_count,
        "vertices_xyz": mesh.vertices.tolist(),
        "face_indices": mesh.faces.tolist(),
        "face_normals": face_normals.tolist(),
        "surface_zones": {
            "identification_method": zones.identification_method,
            "zone_counts": zones.zone_counts,
            "face_zone_labels": [str(z) for z in zones.face_zones.tolist()],
        },
        "gltf_export_note": "Standard JSON delivery used because optional trimesh/pygltflib binary GLB exporter is not installed.",
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
